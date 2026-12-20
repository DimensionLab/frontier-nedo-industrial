# SPDX-License-Identifier: Apache-2.0
"""Hybrid FSI pieces: surrogate guards, conformal bounds, surrogate data and fluid checks."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest
import torch
from frontier_nedo.energy import StepContext
from frontier_nedo.pressure import SurfacePressureLoad, face_geometry

from frontier_nedo_industrial.fsi import dataset
from frontier_nedo_industrial.fsi.fluid_check import helmbold, rigid_normal_force
from frontier_nedo_industrial.fsi.gripper import Chamber
from frontier_nedo_industrial.fsi.hybrid import field_error, surrogate_for
from frontier_nedo_industrial.fsi.surrogate import conformal_quantile
from frontier_nedo_industrial.scenarios import build


def _ctx(x: torch.Tensor, **controls: float) -> StepContext:
    return StepContext(x, torch.zeros_like(x), x, 1.0, 1.0, dict(controls))


def test_conformal_quantile() -> None:
    errors = [float(i) for i in range(1, 100)]  # n = 99
    assert conformal_quantile(errors, 0.9) == 90.0  # ceil(100 * 0.9) = 90th smallest
    assert conformal_quantile([1.0, 2.0], 0.9) == math.inf


def test_surrogate_range_guard_and_scale() -> None:
    calls: list[list[float]] = []

    def predict(
        c: np.ndarray, n: np.ndarray, cond: Sequence[float], a: np.ndarray | None
    ) -> np.ndarray:
        assert a is not None and a.shape == (len(c),)
        calls.append(list(cond))
        return np.full(len(c), 2.0)

    p = build(
        "sail_panel",
        {
            "chord": 1.0,
            "aspect": 1.0,
            "resolution": 8,
            "steps": 1,
            "incidence_deg": 8.0,
            "wind_speed": 10.0,
        },
    )
    x = p.scene.rest.double()
    tris = p.scene.triangles
    s = surrogate_for("sail", predict, scale=1.5)
    # the scenario hands the surrogate its condition and its physics fallback
    q = build(
        "sail_panel",
        {
            "chord": 1.0,
            "aspect": 1.0,
            "resolution": 8,
            "steps": 1,
            "incidence_deg": 8.0,
            "wind_speed": 10.0,
            "_pressure_model": s,
        },
    )
    assert s.conditions == {"incidence_deg": 8.0} and s.fallback is not None
    dp = s.pressure_on(x, tris, _ctx(x, wind_speed=10.0))
    assert calls == [[8.0]] and s.fallbacks == 0
    assert torch.allclose(dp, torch.full_like(dp, 1.5 * 2.0 * 0.5 * 1.225 * 100.0))
    # outside the training range: the physics model (the panel method), scaled
    dp = s.pressure_on(x, tris, _ctx(x, wind_speed=10.0, incidence_deg=16.0))
    assert s.fallbacks == 1 and len(calls) == 1
    load = next(t for t in q.terms if isinstance(t, SurfacePressureLoad))
    assert load.model is s
    assert float(dp.abs().max()) > 0


def test_tracker_data_matches_the_scenario_load() -> None:
    rng = np.random.default_rng(3)
    for _ in range(3):
        s = dataset.tracker_sample(rng)
        assert s["target"].shape == (s["faces"].shape[0],)
        assert np.isfinite(s["target"]).all()
        assert 0.0 <= s["conditions"]["stow_deg"] <= 70.0


def test_gripper_data_is_the_gas_law() -> None:
    rng = np.random.default_rng(4)
    s = dataset.gripper_sample(rng)
    p = np.asarray(s["target"])
    assert np.allclose(p, p[0])  # uniform chamber pressure
    c = s["conditions"]
    x = torch.as_tensor(s["points"], dtype=torch.float64)
    tris = torch.as_tensor(s["faces"])
    problem = build(
        "soft_gripper",
        {
            "radius": s["extra"]["radius_m"],
            "slenderness": s["extra"]["slenderness"],
            "pressure_kPa": c["pressure_kPa"],
            "reservoir_ratio": c["reservoir_ratio"],
        },
    )
    chamber = next(t for t in problem.terms if isinstance(t, SurfacePressureLoad)).model
    assert isinstance(chamber, Chamber)
    expected = chamber.gauge(s["extra"]["volume_m3"], _ctx(x, charge=c["charge"])) / 1e3
    assert p[0] == pytest.approx(expected, rel=1e-9)
    _, _, area = face_geometry(x, tris)
    assert field_error(p * 1.1, p, area.numpy()) == pytest.approx(0.1, rel=1e-9)


def test_panel_method_against_helmbold() -> None:
    cn = rigid_normal_force(
        "sail_panel",
        {
            "chord": 2.0,
            "aspect": 1.0,
            "resolution": 13,
            "wind_speed": 20.0,
            "steps": 1,
            "incidence_deg": 8.0,
        },
    )
    assert cn == pytest.approx(helmbold(1.0, 8.0), rel=0.08)
