# SPDX-License-Identifier: Apache-2.0
"""Hybrid FSI: panel method, sail scenario, partitioned coupling, surrogate adapter."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest
import torch
from frontier.solvers import reference
from frontier_nedo.pressure import SurfacePressureLoad

from frontier_nedo_industrial.coupling import coupled_rollout
from frontier_nedo_industrial.fsi.dataset import sample
from frontier_nedo_industrial.fsi.panel import helmbold_lift_slope, vortex_lattice
from frontier_nedo_industrial.fsi.sail import PanelPressure, wind_vector
from frontier_nedo_industrial.fsi.surrogate import SurrogatePressure
from frontier_nedo_industrial.scenarios import build

F64 = torch.float64


def flat_grid(chord: float, span: float, nc: int, ns: int, camber: float = 0.0) -> torch.Tensor:
    xs = torch.linspace(-chord / 2, chord / 2, nc + 1, dtype=F64)
    ys = torch.linspace(-span / 2, span / 2, ns + 1, dtype=F64)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    z = -camber * torch.sin(math.pi * (gx / chord + 0.5)) * torch.sin(math.pi * (gy / span + 0.5))
    return torch.stack((gx, gy, z), -1)


def lift(grid: torch.Tensor, incidence_deg: float) -> float:
    a = math.radians(incidence_deg)
    r = vortex_lattice(grid, torch.tensor(wind_vector(incidence_deg), dtype=F64))
    up = torch.tensor([math.sin(a), 0.0, math.cos(a)], dtype=F64)
    span = float(grid[0, -1, 1] - grid[0, 0, 1])
    chord = float(grid[-1, 0, 0] - grid[0, 0, 0])
    return -float(r["force_coefficient"] @ up) / (chord * span)


@pytest.mark.parametrize("aspect", [1.0, 4.0])
def test_panel_method_lift_slope_matches_lifting_surface_theory(aspect: float) -> None:
    cl = lift(flat_grid(1.0, aspect, 8, int(16 * aspect)), 4.0)
    slope = cl / math.radians(4.0)
    # Helmbold's formula is itself within a few % of lifting-surface theory; the lattice
    # comes out 2 to 6 % below it at these resolutions
    assert slope == pytest.approx(helmbold_lift_slope(aspect), rel=0.08)


def test_camber_toward_the_wind_raises_lift() -> None:
    flat = lift(flat_grid(1.0, 1.0, 10, 10), 6.0)
    bulged = lift(flat_grid(1.0, 1.0, 10, 10, camber=0.04), 6.0)
    assert bulged > 1.1 * flat


def test_panel_pressure_maps_quads_to_triangles() -> None:
    p = build("sail_panel", {"resolution": 7, "aspect": 1.0, "chord": 1.0, "incidence_deg": 6.0})
    model = next(t for t in p.terms if isinstance(t, SurfacePressureLoad)).model
    assert isinstance(model, PanelPressure)
    dcp = model.dcp(p.scene.rest)
    assert dcp.shape == (p.scene.triangles.shape[0],)
    assert bool((dcp < 0).all())  # wind from above pushes every panel down (normals +z)
    assert int(model.quad_of_triangle.max()) == (7 - 1) * (7 - 1) - 1


def test_two_way_coupling_converges_and_raises_the_load() -> None:
    params = {
        "chord": 1.0,
        "aspect": 1.0,
        "resolution": 7,
        "tensile_stiffness": 1e5,
        "prestretch": 0.002,
        "wind_speed": 20.0,
        "incidence_deg": 8.0,
        "ramp_steps": 1,
        "steps": 1,
    }
    out = {}
    for two_way in (False, True):
        p = build("sail_panel", params)
        r = coupled_rollout(
            p,
            lambda q, s: reference(q, s),
            live=p.meta["live_controls"],
            two_way=two_way,
            tol=1e-6,
            aitken=True,
            dtype=F64,
        )
        assert not r.diverged
        out[two_way] = r
    two = out[True].steps[-1]
    assert 1 < two.coupling_iterations < 30
    assert two.interface_residuals[-1] < 1e-6
    assert two.signals["lift_coefficient"] > out[False].steps[-1].signals["lift_coefficient"]


def test_surrogate_adapter_scales_the_coefficient_by_dynamic_pressure() -> None:
    seen = {}

    def predict(
        c: np.ndarray, n: np.ndarray, conditions: Sequence[float], areas: np.ndarray | None
    ) -> np.ndarray:
        seen["incidence"] = conditions[0]
        return np.full(c.shape[0], -0.5, dtype=np.float32)

    model = SurrogatePressure(predict)
    p = build(
        "sail_panel",
        {
            "resolution": 6,
            "prestretch": 0.0,
            "wind_speed": 10.0,
            "incidence_deg": 7.0,
            "_pressure_model": model,
        },
    )
    state = p.initial()
    step = p.begin(state)
    load = next(t for t in p.terms if isinstance(t, SurfacePressureLoad))
    p.meta["live_controls"]["load_shape"] = p.scene.rest
    ctx = p.context(step)
    ctx.controls["load_scale"] = 1.0
    f = load.nodal_forces(p.scene.rest, ctx)
    area = float(p.meta["sail"]["chord_m"] * p.meta["sail"]["span_m"])
    assert float(f[:, 2].sum()) == pytest.approx(-0.5 * 0.5 * 1.225 * 100.0 * area, rel=1e-5)
    assert seen["incidence"] == pytest.approx(7.0)
    calls = model.calls
    load.nodal_forces(p.scene.rest, ctx)  # same shape and controls: cached
    assert model.calls == calls


def test_dataset_sample_is_a_consistent_surface() -> None:
    s = sample(np.random.default_rng(3))
    pts, faces, dcp = (np.asarray(s[k]) for k in ("points", "faces", "dcp"))
    assert pts.shape[1] == 3 and faces.shape[1] == 3 and dcp.shape == (faces.shape[0],)
    assert np.isfinite(dcp).all()
    assert 2.0 <= float(s["incidence_deg"]) <= 14.0
    assert float(s["cl"]) > 0


def test_newton_krylov_structure_matches_the_reference_without_fallback() -> None:
    from frontier_nedo_industrial.fsi import hybrid, study

    params = {
        "chord": 2.0,
        "aspect": 1.0,
        "resolution": 7,
        "tensile_stiffness": 1e5,
        "prestretch": 0.002,
        "wind_speed": 20.0,
        "incidence_deg": 8.0,
        "ramp_steps": 1,
        "steps": 1,
    }
    common = {"load": "panel", "two_way": True}
    ref = study.run(params, structure="reference", **common)
    inner = hybrid.newton_krylov("ic0")
    out = study.run(params, structure="krylov", inner=inner, **common)
    assert out["structural_fallbacks"] == 0
    assert out["pcg_iterations"] > 0 and out["newton_iterations"] > 0
    assert float((out["final_x"] - ref["final_x"]).norm(dim=-1).max()) < 1e-6


def test_the_learned_preconditioner_is_asked_for_and_not_replaced(monkeypatch) -> None:
    from frontier_nedo import newton_krylov

    from frontier_nedo_industrial.fsi import hybrid

    monkeypatch.setattr(newton_krylov, "entry_points", lambda group: [])
    with pytest.raises(newton_krylov.MissingPreconditioner, match="hello@dimensionlab.org"):
        hybrid.newton_krylov("factor.pt")
    params = {"resolution": 7, "steps": 1}
    with pytest.raises(newton_krylov.MissingPreconditioner):
        build("sail_panel", {**params, "newton_krylov": {"factor": "factor.pt"}})


def test_tracker_face_pressure_comes_in_as_an_input_field() -> None:
    from frontier.solvers import State

    problem = build("solar_tracker", {"resolution": 7, "stow_deg": 5.0, "steps": 2})
    s = problem.initial()
    assert s.v is not None
    state = State(s.x.double(), s.v.double(), s.t, s.index)
    ((name, shape),) = problem.input_fields().items()
    assert name == "face_pressure" and shape == (int(problem.scene.triangles.shape[0]),)
    dp = problem.input_fields_at(state)[name]
    assert dp.shape == shape and float(dp.abs().max()) > 0
    step = problem.begin(state)
    x = step.start + 1e-3 * torch.randn_like(step.start) * problem.free[:, None]
    own = problem.gradient(x, step)
    # the same pressure given from outside: the same step; another pressure: another step
    given = {k: torch.tensor(v, dtype=torch.float64) for k, v in problem.inputs_at(1.0).items()}
    problem.use_inputs({**given, name: dp})
    assert torch.allclose(problem.gradient(x, problem.begin(state)), own, rtol=1e-12, atol=1e-9)
    problem.use_inputs({**given, name: 2 * dp})
    assert not torch.allclose(problem.gradient(x, problem.begin(state)), own, atol=1e-6)
    problem.use_inputs(None)
