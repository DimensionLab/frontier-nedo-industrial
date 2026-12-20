# SPDX-License-Identifier: Apache-2.0
"""Learned solvers for structures, magnetics and coupled loads: energies, scenarios, loops."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from frontier.solvers import Report, State, Step, reference, solve
from frontier_nedo import NeDO, Problem
from frontier_nedo.energy import SolidHyperelastic, StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.newton import element_tangents
from frontier_nedo.shapes import box_tets, polyline

from frontier_nedo_industrial import scenarios
from frontier_nedo_industrial.coupling import coupled_rollout
from frontier_nedo_industrial.magnetics import (
    MU0,
    ConductorPairForce,
    FixedDipoleField,
    GapReluctance,
    LorentzUniformField,
    RodDipoles,
    SolidDipoles,
    dipole_pair_energy,
    polar_rotation,
)
from frontier_nedo_industrial.simp import (
    compliance,
    element_energy0,
    newton_equilibrium,
    oc_update,
    run_design_loop,
    static_context,
    static_gradient,
)

F64 = torch.float64


def begin(problem: Problem, state: State | None = None) -> tuple[Step, StepContext, torch.Tensor]:
    step = problem.begin(problem.initial() if state is None else state)
    return step, problem.context(step), step.start


def gradient_and_value(
    problem: Problem, x: torch.Tensor, step: Step
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.enable_grad():
        xr = x.detach().requires_grad_(True)
        value = problem.energy(xr, step)
        (g,) = torch.autograd.grad(value, xr)
    return g.masked_fill(~problem.free[:, None], 0.0), value.detach()


def learned_step(problem: Problem, state: State, iterations: int = 2) -> tuple[State, Report]:
    torch.manual_seed(0)
    return solve(NeDO().eval(), problem, state, iterations=iterations)


def end_context(problem: Problem, state: State) -> StepContext:
    """The context at the end of a step (what signals and fields read)."""
    return problem._context_at(Step(state, state.x, problem.dt, state.t))


def ctx_for(x: torch.Tensor, controls: dict | None = None) -> StepContext:
    return StepContext(x, torch.zeros_like(x), x.clone(), 1.0, 1.0, dict(controls or {}))


def check_gradient(
    energy: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, rtol: float = 1e-5
) -> None:
    xr = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(energy(xr), xr)
    assert torch.isfinite(grad).all()
    assert float(grad.abs().max()) > 0
    gen = torch.Generator().manual_seed(5)
    for _ in range(4):
        d = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        h = 1e-6 * float(x.abs().max().clamp_min(1e-3))
        fd = (energy(x + h * d) - energy(x - h * d)) / (2 * h)
        an = (grad * d).sum()
        assert abs(float(fd - an)) <= rtol * max(1.0, abs(float(an))) + 1e-9 * float(
            grad.abs().sum() * d.abs().max()
        )


def perturbed(x: torch.Tensor, scale: float, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return x + scale * torch.randn(x.shape, generator=gen, dtype=x.dtype)


def small_block() -> Scene:
    pts, tets = box_tets(4, 3, 3, (0.02, 0.01, 0.01), dtype=F64)
    return Scene([Body("b", pts, tets=tets)])


def test_polar_rotation_matches_svd() -> None:
    f = torch.eye(3, dtype=F64) + 0.3 * torch.randn(
        5, 3, 3, generator=torch.Generator().manual_seed(1), dtype=F64
    )
    u, _, vh = torch.linalg.svd(f)
    r_svd = u @ vh
    assert torch.allclose(polar_rotation(f), r_svd, atol=1e-10)


@pytest.mark.parametrize("kinematics", ["rotation", "affine"])
def test_solid_dipoles_gradient_and_rest(kinematics: str) -> None:
    scene = small_block()
    term = SolidDipoles(
        scene, scene.tets, torch.tensor([1e5, 0.0, 0.0], dtype=F64), kinematics=kinematics
    )
    b = torch.tensor([0.0, 0.0, 0.02], dtype=F64)
    x = perturbed(scene.rest, 5e-4)
    check_gradient(lambda y: term.energy(y, ctx_for(y, {"field_B": b})), x)
    # field parallel to the magnetisation: with rotation kinematics the rest state is an
    # equilibrium (the affine model of Zhao et al. stretches the solid along the field)
    rest = scene.rest.clone().requires_grad_(True)
    e = term.energy(rest, ctx_for(rest, {"field_B": torch.tensor([0.02, 0, 0], dtype=F64)}))
    (g,) = torch.autograd.grad(e, rest)
    if kinematics == "rotation":
        assert float(g.abs().max()) < 1e-12
    # a uniform field exerts no net force, only a torque
    xr = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(term.energy(xr, ctx_for(xr, {"field_B": b})), xr)
    assert float(g.sum(0).norm()) < 1e-9 * float(g.abs().sum())


def test_solid_dipoles_torque_is_m_cross_b() -> None:
    scene = small_block()
    mag = torch.tensor([1e5, 0.0, 0.0], dtype=F64)
    term = SolidDipoles(scene, scene.tets, mag)
    b = torch.tensor([0.0, 0.0, 0.01], dtype=F64)
    xr = scene.rest.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(term.energy(xr, ctx_for(xr, {"field_B": b})), xr)
    force = -g
    c = scene.rest.mean(0)
    torque = torch.linalg.cross(scene.rest - c, force).sum(0)
    volume = 0.02 * 0.01 * 0.01
    expected = torch.linalg.cross(volume * mag, b)
    assert torch.allclose(torque, expected, rtol=1e-6, atol=1e-12)


def test_rod_dipoles_and_interaction_gradient() -> None:
    pts = torch.stack(
        [
            torch.linspace(0, 0.03, 12, dtype=F64),
            torch.zeros(12, dtype=F64),
            torch.zeros(12, dtype=F64),
        ],
        -1,
    )
    scene = Scene([Body("r", pts, segments=polyline(pts))])
    term = RodDipoles(scene, scene.segments, 0.02, interaction=True, core_radius=1e-3)
    x = perturbed(pts, 1e-3)
    b = torch.tensor([0.0, 0.01, 0.0], dtype=F64)
    check_gradient(lambda y: term.energy(y, ctx_for(y, {"field_B": b})), x)


def test_dipole_pair_force_matches_coaxial_formula() -> None:
    m = 0.1  # A m^2
    r = torch.tensor(0.05, dtype=F64, requires_grad=True)
    m1 = torch.tensor([m, 0.0, 0.0], dtype=F64)
    e = dipole_pair_energy(m1, m1, torch.stack((r, torch.zeros_like(r), torch.zeros_like(r))))
    (de,) = torch.autograd.grad(e, r)
    # coaxial dipoles attract with F = 3 mu0 m^2 / (2 pi r^4)
    expected = 3 * MU0 * m * m / (2 * math.pi * 0.05**4)
    assert math.isclose(float(de), expected, rel_tol=1e-10)


def test_fixed_dipole_field_gradient() -> None:
    x = torch.tensor([[0.01, 0.0, 0.02], [0.0, 0.01, 0.03]], dtype=F64)
    term = FixedDipoleField(
        torch.tensor([0, 1]),
        torch.tensor([[0.0, 0.0, 0.05], [0.0, 0.05, 0.0]], dtype=F64),
        torch.tensor([[0.0, 0.0, 0.0]], dtype=F64),
        torch.tensor([[0.0, 0.0, 1.0]], dtype=F64),
        core_radius=1e-3,
    )
    check_gradient(lambda y: term.energy(y, ctx_for(y, {"source_scale": 0.5})), x)


def test_lorentz_force_is_i_dl_cross_b() -> None:
    n = 9
    pts = torch.stack(
        [torch.linspace(0, 1, n, dtype=F64), torch.zeros(n, dtype=F64), torch.zeros(n, dtype=F64)],
        -1,
    )
    term = LorentzUniformField(torch.arange(n), "bar")
    b = torch.tensor([0.0, 0.0, 0.5], dtype=F64)
    ctrl = {"current/bar": 100.0, "field_B": b}
    xr = pts.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(term.energy(xr, ctx_for(xr, ctrl)), xr)
    dl = torch.tensor([1.0 / (n - 1), 0, 0], dtype=F64)
    expected = 100.0 * torch.linalg.cross(dl, b)
    assert torch.allclose(-g[1:-1], expected.expand(n - 2, 3), atol=1e-12)
    check_gradient(lambda y: term.energy(y, ctx_for(y, ctrl)), perturbed(pts, 0.01))


def test_parallel_conductors_match_ampere() -> None:
    span, d, n = 40.0, 0.1, 801
    s = torch.linspace(0, span, n, dtype=F64)
    a = torch.stack((s, torch.zeros_like(s), torch.zeros_like(s)), -1)
    b = torch.stack((s, torch.full_like(s, d), torch.zeros_like(s)), -1)
    x = torch.cat((a, b)).requires_grad_(True)
    term = ConductorPairForce(torch.arange(n), torch.arange(n, 2 * n), ("a", "b"))
    ctrl = {"current/a": 1000.0, "current/b": 1000.0}
    (g,) = torch.autograd.grad(term.energy(x, ctx_for(x, ctrl)), x)
    mid = n // 2
    per_length = float(-g[mid, 1]) / (span / (n - 1))
    expected = MU0 * 1000.0 * 1000.0 / (2 * math.pi * d)  # attraction toward +y
    assert math.isclose(per_length, expected, rel_tol=2e-3)
    xs = perturbed(torch.cat((a, b))[::40], 1e-3)
    m = xs.shape[0] // 2
    t2 = ConductorPairForce(torch.arange(m), torch.arange(m, 2 * m), ("a", "b"), core_radius=0.01)
    check_gradient(lambda y: t2.energy(y, ctx_for(y, ctrl)), xs)


def test_gap_reluctance_pull_and_gradient() -> None:
    x = torch.tensor([[0.0, 0.0, 5e-4], [1e-3, 0.0, 5e-4]], dtype=F64, requires_grad=True)
    term = GapReluctance(
        torch.tensor([0, 1]),
        torch.zeros(3, dtype=F64),
        torch.tensor([0.0, 0.0, 1.0], dtype=F64),
        coil="c",
        turns=1000,
        pole_area=1e-4,
        iron_gap=1e-4,
    )
    ctx = ctx_for(x, {"current/c": 0.1})
    (g,) = torch.autograd.grad(term.energy(x, ctx), x)
    assert math.isclose(float(g[:, 2].sum()), term.force(x, ctx), rel_tol=1e-10)
    check_gradient(lambda y: term.energy(y, ctx), x.detach())


def test_newton_matches_tangent_and_cantilever_beam() -> None:
    p = scenarios.build(
        "simp_cantilever",
        {
            "length": 0.1,
            "aspect": 0.25,
            "depth": 0.25,
            "resolution": 13,
            "young": 3.5e9,
            "poisson": 0.3,
            "load_y": 0.5,
            "load_angle": 0.0,
            "load": 50.0,
            "ramp": False,
            "density_field": [1.0] * (12 * 3 * 3),
        },
    )
    solid = next(t for t in p.terms if isinstance(t, SolidHyperelastic))
    x = perturbed(p.scene.rest.double(), 1e-5)
    k = element_tangents(solid, x)
    assert torch.allclose(k, k.transpose(1, 2), atol=1e-6 * float(k.abs().max()))
    xs, rep = newton_equilibrium(p, p.scene.rest, 1.0)
    assert rep.residual < 1e-9
    ctx = static_context(p, xs, 1.0)
    assert float(static_gradient(p, xs, ctx).norm()) < 1e-6
    # Euler-Bernoulli cantilever: same order as the coarse tetrahedral mesh (which is stiffer)
    e_i = 3.5e9 * 0.025 * 0.025**3 / 12
    eb = 50.0 * 0.1**3 / (3 * e_i)
    tip = float(p.signal_fns["tip_deflection_m"](xs, ctx))
    assert 0.3 * eb < tip < 1.1 * eb
    assert compliance(p, xs, 1.0) > 0
    assert float(element_energy0(solid, p.scene.rest).abs().max()) < 1e-6


def test_oc_update_keeps_volume_and_bounds() -> None:
    rho = torch.full((50,), 0.4, dtype=F64)
    dc = -torch.linspace(1, 10, 50, dtype=F64)
    new = oc_update(rho, dc, 0.4)
    assert abs(float(new.mean()) - 0.4) < 1e-3
    assert float((new - rho).abs().max()) <= 0.2 + 1e-12
    assert float(new[-1]) > float(new[0])


def test_design_loop_newton_reduces_compliance() -> None:
    p = scenarios.build(
        "simp_cantilever",
        {
            "length": 0.1,
            "aspect": 0.3,
            "depth": 0.2,
            "resolution": 11,
            "young": 3.5e9,
            "poisson": 0.3,
            "load_y": 0.0,
            "load_angle": 0.0,
            "load": 50.0,
            "ramp": False,
            "density_field": [0.4] * (10 * 3 * 2),
        },
    )
    h = run_design_loop(p, solver="newton", design_iterations=8, volfrac=0.4)
    assert h.compliance[-1] < 0.8 * h.compliance[0]
    assert abs(h.volume[-1] - 0.4) < 1e-2


MAG_SMALL = {
    "simp_cantilever": {"resolution": 9},
    "mae_beam": {"resolution": 10},
    "magnetic_rod": {"segments": 12},
    "relay_arm": {"segments": 14},
    "busbar_pair": {"segments": 12},
    "membrane_wind": {"resolution": 8},
}


@pytest.mark.parametrize("name", sorted(MAG_SMALL))
def test_scenarios_build_and_step(name: str) -> None:
    for seed in range(2):
        p = scenarios.build(name, MAG_SMALL[name], torch.Generator().manual_seed(seed))
        state = p.initial()
        g = torch.zeros(())
        for _ in range(3):  # past the start of the load ramp
            step, _, x = begin(p, state)
            g, _ = gradient_and_value(p, x, step)
            assert torch.isfinite(g).all()
            state, rep = learned_step(p, state, iterations=3)
            assert torch.isfinite(state.x).all()
            assert math.isfinite(rep.residual)
        assert float(g.norm()) > 0
        ctx = end_context(p, state)
        for fn in p.signal_fns.values():
            assert math.isfinite(fn(state.x, ctx))


def test_coupled_rollout_two_way_converges_with_reference() -> None:
    p = scenarios.build(
        "membrane_wind",
        {
            "resolution": 8,
            "size_x": 1.0,
            "aspect": 1.0,
            "wind_speed": 20.0,
            "incidence_deg": 45.0,
            "tensile_stiffness": 5e5,
            "prestretch": 0.005,
            "ramp_steps": 1,
            "steps": 1,
        },
    )
    res = coupled_rollout(
        p,
        lambda q, st: reference(q, st),
        live=p.meta["live_controls"],
        two_way=True,
        tol=1e-6,
        max_coupling=20,
        dtype=torch.float64,
    )
    s = res.summary()
    assert not res.diverged
    assert 1 < s["coupling_iterations_max"] < 20
    assert s["final_max_deflection_m"] > 0


def test_design_loop_events_move_load_and_supports() -> None:
    from frontier_nedo_industrial.scenarios.structures import patch_load
    from frontier_nedo_industrial.simp import DesignEvent

    p = scenarios.build(
        "simp_cantilever",
        {
            "length": 0.1,
            "aspect": 0.3,
            "depth": 0.2,
            "resolution": 9,
            "young": 3.5e9,
            "poisson": 0.3,
            "load_y": 0.0,
            "load_angle": 0.0,
            "load": 50.0,
            "ramp": False,
            "density_field": [0.4] * (8 * 3 * 2),
        },
    )
    rest = p.scene.rest
    top = patch_load(rest, torch.tensor([0.1, 0.03, 0.01]), 0.013, torch.tensor([0.0, -50.0, 0.0]))
    bolts = (rest[:, 0] < 1e-9) & (rest[:, 1] < 1e-9)
    events = [DesignEvent(1, loads=top, label="load"), DesignEvent(2, pinned=bolts, label="bolts")]
    h = run_design_loop(
        p,
        solver="learned",
        network=NeDO(),
        design_iterations=3,
        events=events,
        learned_iterations=3,
        relax_steps=1,
    )
    assert [e["label"] for e in h.events] == ["load", "bolts"]
    assert int(p.scene.pinned.sum()) == int(bolts.sum())
    assert all(math.isfinite(c) for c in h.compliance)


@pytest.mark.parametrize("kinematics", ["rotation", "affine"])
def test_solid_dipole_element_hessians_match_autograd(kinematics: str) -> None:
    scene = small_block()
    term = SolidDipoles(
        scene, scene.tets, torch.tensor([1e5, 2e4, 0.0], dtype=F64), kinematics=kinematics
    )
    x = perturbed(scene.rest, 5e-4, seed=2)
    ctx = ctx_for(x, {"field_B": torch.tensor([0.01, 0.0, 0.03], dtype=F64)})
    cells, h = term.element_hessians(x, ctx)
    n = x.numel()
    full = torch.zeros(n, n, dtype=F64)
    dof = (cells[:, :, None] * 3 + torch.arange(3)).reshape(-1, 12)
    for e in range(cells.shape[0]):
        full[dof[e][:, None], dof[e][None, :]] += h[e]
    exact = torch.autograd.functional.hessian(
        lambda f: term.energy(f.reshape(x.shape), ctx), x.reshape(-1)
    )
    assert isinstance(exact, torch.Tensor)
    assert torch.allclose(full, exact, atol=1e-9 * float(exact.abs().max()))


@pytest.mark.parametrize(
    "name",
    ["composites", "seals", "fracture", "structures", "magnetics", "membrane", "mixed", "sail"],
)
def test_packaged_configs_name_known_scenarios(name: str) -> None:
    from frontier_nedo_industrial.evaluate import load_config, qualified

    config = load_config(name)
    known = {f"industrial/{k}" for k in scenarios.PROBLEMS} | {
        f"nedo/{k}" for k in ("sheet_drape", "beam_sag", "cable_hang")
    }
    assert config["task"] == "learned_solver"
    names = [qualified(s["name"]) for s in config["scenarios"]]
    names += [qualified(c["scenario"]) for c in config.get("eval", {}).get("cases", [])]
    assert names and set(names) <= known
