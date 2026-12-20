# SPDX-License-Identifier: Apache-2.0
"""Learned solvers for composites forming, elastomer seals and brittle fracture."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from frontier.solvers import Report, State, Step, solve
from frontier_nedo import NeDO, Problem
from frontier_nedo.energy import MembraneNeoHookean, SolidHyperelastic, StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import box_tets, grid_sheet

from frontier_nedo_industrial import scenarios
from frontier_nedo_industrial.composites import (
    BlankHolder,
    WovenFabric,
    rounded_rect_distance,
)
from frontier_nedo_industrial.fracture import (
    TetErosion,
    cauchy_stress,
    components,
    largest_eigenvalue,
    tet_face_neighbours,
)
from frontier_nedo_industrial.seals import AxialHold, SealOutputs, plate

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


def ctx_at(x: torch.Tensor, x_prev: torch.Tensor | None = None) -> StepContext:
    prev = x.clone() if x_prev is None else x_prev
    return StepContext(prev, torch.zeros_like(x), x.clone(), 0.01, 0.01, {})


def check_gradient(energy: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> None:
    xr = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(energy(xr), xr)
    assert torch.isfinite(grad).all()
    scale = float(grad.abs().max())
    assert scale > 0
    gen = torch.Generator().manual_seed(5)
    for _ in range(5):
        d = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        d = d / d.norm()
        h = 1e-7
        with torch.no_grad():
            fd = (energy(x + h * d) - energy(x - h * d)) / (2 * h)
        assert math.isclose(float((grad * d).sum()), float(fd), rel_tol=1e-4, abs_tol=1e-5 * scale)


def rest_gradient(energy: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> float:
    xr = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(energy(xr), xr)
    return float(grad.abs().max())


def perturbed(x: torch.Tensor, amplitude: float) -> torch.Tensor:
    gen = torch.Generator().manual_seed(2)
    return x + amplitude * torch.randn(x.shape, generator=gen, dtype=x.dtype)


def sheet() -> Scene:
    pts, tris = grid_sheet(5, 4, 0.2, 0.15, dtype=F64)
    return Scene([Body("blank", pts, triangles=tris)])


# ---------------------------------------------------------------------------------------
# composites


def woven(scene: Scene, angle: float = 0.3) -> WovenFabric:
    m = MembraneNeoHookean(scene, scene.triangles, 1.0, 1.0)
    return WovenFabric(
        m,
        (math.cos(angle), math.sin(angle), 0.0),
        (-math.sin(angle), math.cos(angle), 0.0),
        k_fibre=1e3,
        k_compress=1.0,
        k_shear=2.0,
        lock_angle=math.radians(10.0),
        k_lock=400.0,
    )


def test_woven_fabric_gradient_and_rest_state():
    scene = sheet()
    fabric = woven(scene)
    ctx = ctx_at(scene.rest)
    # shear well past the locking angle so the locking term is exercised
    x = scene.rest.clone()
    x[:, 0] += 0.5 * x[:, 1]
    check_gradient(lambda y: fabric.energy(y, ctx), perturbed(x, 0.003))
    assert rest_gradient(lambda y: fabric.energy(y, ctx), scene.rest) < 1e-9


def test_woven_fabric_fibres_follow_global_directions():
    scene = sheet()
    fabric = woven(scene, angle=0.0)  # warp along x, weft along y
    x = scene.rest.clone()
    x[:, 0] *= 1.02  # 2 % stretch along x only
    ea, eb, gamma = fabric.kinematics(x)
    assert torch.allclose(ea, torch.full_like(ea, 0.02), atol=1e-9)
    assert torch.allclose(eb, torch.zeros_like(eb), atol=1e-9)
    assert float(gamma.abs().max()) < 1e-6
    x = scene.rest.clone()
    x[:, 0] += 0.2 * x[:, 1]  # simple shear: the shear angle is atan(0.2) in every triangle
    _, _, gamma = fabric.kinematics(x)
    assert torch.allclose(gamma.abs(), torch.full_like(gamma, math.atan(0.2)), atol=1e-6)


def test_rounded_rect_distance():
    p = torch.tensor([[0.0, 0.0], [0.3, 0.0], [0.1, 0.25], [0.0, 0.1]], dtype=F64)
    d = rounded_rect_distance(p, (0.1, 0.0), 0.05)
    assert d.tolist() == pytest.approx([-0.05, 0.15, 0.2, 0.05])


def test_blank_holder_gradient_and_rest_state():
    scene = sheet()
    holder = BlankHolder(
        scene,
        torch.arange(scene.vertex_count),
        opening_half=(0.0, 0.0),
        opening_radius=0.04,
        z_die=0.0,
        pressure=5e3,
        friction=0.2,
        stiffness=1e6,
        blend=0.02,
    )
    assert rest_gradient(lambda y: holder.energy(y, ctx_at(scene.rest)), scene.rest) < 1e-12
    ctx = ctx_at(scene.rest)
    check_gradient(lambda y: holder.energy(y, ctx), perturbed(scene.rest, 0.01))
    assert holder.held_force(scene.rest) > 0


# ---------------------------------------------------------------------------------------
# seals


def block() -> tuple[Scene, SolidHyperelastic]:
    pts, tets = box_tets(4, 4, 3, (0.003, 0.003, 0.002), dtype=F64)
    scene = Scene([Body("seal", pts, tets=tets)])
    solid = SolidHyperelastic(
        scene, scene.tets, model="mooney_rivlin", c10=7e5, c01=1.8e5, kappa=1.8e8
    )
    return scene, solid


def test_axial_hold_gradient_and_rest_state():
    scene, _ = block()
    hold = AxialHold(torch.arange(5), scene.rest, 0, 1e4)
    ctx = ctx_at(scene.rest)
    assert rest_gradient(lambda y: hold.energy(y, ctx), scene.rest) == 0.0
    check_gradient(lambda y: hold.energy(y, ctx), perturbed(scene.rest, 1e-4))


def test_seal_outputs_pressure_force_and_leak_path():
    scene, solid = block()
    top = plate("top", 0.002, True, torch.device("cpu"))
    bottom = plate("bottom", 0.0, False, torch.device("cpu"))
    out = SealOutputs(
        scene,
        solid,
        {"top": top, "bottom": bottom},
        contact_radius=1e-4,
        contact_stiffness=1e9,
        length=0.003,
        slices=3,
        p_fluid=1e5,
    )
    x = scene.rest.clone()
    ctx = ctx_at(x)
    s = out.signals(x, ctx)
    # every vertex on both faces sits at zero distance: penalty pressure on the whole face
    force = 3e9 * (1e-4) ** 2 * 16  # per-vertex force times the 16 top vertices
    assert s["force_n_per_mm"] == pytest.approx(force / 3.0, rel=1e-5)
    assert s["leak_path"] == 0.0 and s["leak_margin"] > 1.0
    assert s["contact_width_mm"] == pytest.approx(3.0)
    assert s["peak_strain"] == pytest.approx(0.0, abs=1e-9)
    out.p_fluid = 1e12
    assert out.signals(x + 0.0, ctx_at(x, x * 1.0))["leak_path"] == 1.0


# ---------------------------------------------------------------------------------------
# fracture


def bar() -> tuple[Scene, SolidHyperelastic, TetErosion]:
    pts, tets = box_tets(5, 2, 2, (0.04, 0.01, 0.01), dtype=F64)
    scene = Scene([Body("bar", pts, tets=tets)])
    young, nu = 7e10, 0.22
    mu, lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
    solid = SolidHyperelastic(scene, scene.tets, mu=mu, lam=lam)
    return scene, solid, TetErosion(solid, strength=5e7)


def test_tet_face_neighbours_and_components():
    pts, tets = box_tets(3, 3, 3, (1.0, 1.0, 1.0), dtype=F64)
    pairs = tet_face_neighbours(tets)
    boundary = 6 * 2 * 2 * 2  # boundary triangles of a 2x2x2-cube box
    assert pairs.shape[0] == (4 * tets.shape[0] - boundary) // 2
    everything = torch.ones(tets.shape[0], dtype=torch.bool)
    assert int(components(tets.shape[0], pairs, everything).max()) == 0
    # two separate tets have no shared face: two components, the rest inactive
    active = torch.zeros(tets.shape[0], dtype=torch.bool)
    active[[0, tets.shape[0] - 1]] = True
    label = components(tets.shape[0], pairs[:0], active)
    assert sorted(label[active].tolist()) == [0, 1] and (label[~active] == -1).all()


def test_erosion_fails_overloaded_tets_once_and_splits_fragments():
    scene, solid, erosion = bar()
    assert float(erosion.principal(scene.rest).abs().max()) < 1.0  # stress free at rest
    ctx = ctx_at(scene.rest)
    assert float(erosion.energy(scene.rest, ctx)) == 0.0 and not bool(erosion.failed.any())
    _, count = erosion.fragments()
    assert count == 1
    # 0.2 % stretch of the middle slice only: 140 MPa there, above the 50 MPa strength
    x = scene.rest.clone()
    x[:, 0] = torch.where(x[:, 0] > 0.015, x[:, 0] + 2e-5, x[:, 0])
    erosion.update(ctx_at(x, x))
    failed = int(erosion.failed.sum())
    assert failed > 0 and erosion.initiation is not None
    assert float(solid.scale[erosion.failed].max()) < 1e-5
    assert float(solid.scale[~erosion.failed].min()) == 1.0
    _, count = erosion.fragments()
    assert count == 2
    erosion.update(ctx_at(x, x))  # the same state fails nothing more
    assert int(erosion.failed.sum()) == failed
    check_gradient(lambda y: solid.energy(y, ctx), perturbed(scene.rest, 1e-6))


# ---------------------------------------------------------------------------------------
# scenarios


SMALL = {
    "drape_hemisphere": {"resolution": 12},
    "drape_double_dome": {"resolution": 12},
    "drape_battery_cover": {"resolution": 12},
    "seal_oring": {"resolution": 6, "layers": 2},
    "seal_lip": {"resolution": 3, "layers": 2},
    "seal_door": {"resolution": 3, "layers": 1},
    "drop_glass": {"resolution": 5, "layers": 2},
    "drop_ceramic": {"resolution": 5, "layers": 2},
    "drop_glass_foam": {"resolution": 5, "layers": 2},
}


@pytest.mark.parametrize("name", sorted(SMALL))
def test_scenario_builds_and_one_learned_step_is_finite(name: str) -> None:
    problem = scenarios.build(name, SMALL[name] | {"steps": 4})
    assert problem.meta["scenario"] == name and problem.meta["domain"]
    step, _, x = begin(problem)
    grad, value = gradient_and_value(problem, x, step)
    assert torch.isfinite(grad).all() and torch.isfinite(value)
    state, report = learned_step(problem, problem.initial())
    assert torch.isfinite(state.x).all() and math.isfinite(report.residual)
    ctx = end_context(problem, state)
    for key, fn in problem.signal_fns.items():
        assert math.isfinite(fn(state.x, ctx)), key
    for key, field in problem.fields(state.x, Step(state, state.x, problem.dt, state.t)).items():
        assert field.shape == (problem.scene.vertex_count,) and torch.isfinite(field).all(), key


def test_fracture_lame_gives_the_stated_young_modulus_and_poisson_ratio() -> None:
    from frontier_nedo_industrial.scenarios.fracture import lame

    young, nu, e = 70e9, 0.22, 1e-6
    mu, lam = lame(young, nu)
    pts, tets = box_tets(2, 2, 2, (1.0, 1.0, 1.0), dtype=torch.float64)
    scene = Scene([Body("b", pts, tets=tets)])
    solid = SolidHyperelastic(scene, scene.tets, mu=mu, lam=lam)
    x = scene.rest.double().clone()
    x[:, 0] *= 1.0 + e  # uniaxial strain
    s = cauchy_stress(solid, x).mean(0)
    c11 = young * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    c12 = young * nu / ((1 + nu) * (1 - 2 * nu))
    assert float(s[0, 0]) / e == pytest.approx(c11, rel=1e-4)
    assert float(s[1, 1]) / e == pytest.approx(c12, rel=1e-4)


def test_largest_eigenvalue_survives_non_finite_elements() -> None:
    m = torch.stack([torch.diag(torch.tensor([1.0, 3.0, 2.0])), torch.full((3, 3), math.nan)])
    out = largest_eigenvalue(m)
    assert out.tolist() == pytest.approx([3.0, 0.0])


def test_bonded_seal_base_carries_no_contact_pressure() -> None:
    p = scenarios.build(
        "seal_door", {"resolution": 3, "layers": 1}, torch.Generator().manual_seed(0)
    )
    s = p.initial()
    _, ctx, _ = begin(p, s)
    assert bool(p.scene.pinned.any())
    signals = {k: f(s.x, ctx) for k, f in p.signal_fns.items()}
    # before the plate arrives nothing presses on the seal: the base on the support is bonded
    assert signals["peak_pressure_mpa"] == 0.0
    assert signals["force_n_per_mm"] == 0.0
