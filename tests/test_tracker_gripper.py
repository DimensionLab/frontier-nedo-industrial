# SPDX-License-Identifier: Apache-2.0
"""Solar tracker and soft gripper FSI cases: loads, coupling and the Newton reference."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from frontier.solvers import reference
from frontier_nedo.pressure import SurfacePressureLoad

from frontier_nedo_industrial.coupling import coupled_rollout
from frontier_nedo_industrial.fsi.gripper import closed_volume, finger_surface
from frontier_nedo_industrial.fsi.tracker import centre_of_pressure, normal_force_coefficient
from frontier_nedo_industrial.scenarios import build

TRACKER: dict[str, Any] = {
    "chord": 2.0,
    "span": 2.0,
    "resolution": 7,
    "wind_speed": 25.0,
    "torsional_stiffness": 1.0e4,
    "plate_bending_stiffness": 1.0e5,  # nearly rigid: the 1-DOF formulas hold
    "plate_tensile_stiffness": 4.5e8,
    "steps": 1,
    "ramp_steps": 1,
}


def _load(p: Any) -> SurfacePressureLoad:
    return next(t for t in p.terms if isinstance(t, SurfacePressureLoad))


def _moment_on_rest(stow: float, pressure: str) -> tuple[float, float]:
    """Hinge moment and total force of the wind on the undeformed table."""
    p = build("solar_tracker", {**TRACKER, "stow_deg": stow, "pressure": pressure})
    p.meta["live_controls"]["load_shape"] = p.scene.rest.double()
    step = p.begin(p.initial())
    ctx = p.context(step)
    x = p.scene.rest.double()
    f = _load(p).nodal_forces(x, ctx).double()
    return float((x[:, 2] * f[:, 0] - x[:, 0] * f[:, 2]).sum()), float(f.sum(0).norm())


def _rollout(p: Any, two_way: bool, tol: float = 1e-4) -> Any:
    return coupled_rollout(
        p,
        lambda q, s: reference(q, s),
        live=p.meta["live_controls"],
        two_way=two_way,
        omega=0.5,
        aitken=True,
        tol=tol,
        max_coupling=60,
        dtype=torch.float64,
    )


def test_separated_plate_integrates_to_its_coefficients() -> None:
    stow = 40.0
    p = build("solar_tracker", {**TRACKER, "stow_deg": stow, "pressure": "separated"})
    moment, force = _moment_on_rest(stow, "separated")
    q_area = 0.5 * 1.225 * 25.0**2 * TRACKER["chord"] * TRACKER["span"]
    alpha = math.radians(stow)
    assert force / q_area == pytest.approx(normal_force_coefficient(alpha), rel=1e-6)
    # moment about the tube = force x (c/2 - x_cp), the centre of pressure ahead of it; a
    # constant pressure per face on 6 chordwise cells is 2 % off the linear distribution
    arm = moment / force
    assert arm == pytest.approx((0.5 - centre_of_pressure(alpha)) * TRACKER["chord"], rel=0.03)
    assert p.meta["tracker"]["pressure"] == "separated"


def test_tracker_twist_follows_the_one_dof_divergence_formula() -> None:
    stow, k = 6.0, TRACKER["torsional_stiffness"]
    m0, _ = _moment_on_rest(stow, "panel")
    d = 0.5
    dm = (_moment_on_rest(stow + d, "panel")[0] - _moment_on_rest(stow - d, "panel")[0]) / (
        2 * math.radians(d)
    )
    assert m0 > 0 and dm > 0  # the wind raises the tilt, more so at higher tilt
    p1 = build("solar_tracker", {**TRACKER, "stow_deg": stow, "pressure": "panel"})
    one = _rollout(p1, two_way=False).steps[-1]
    p2 = build("solar_tracker", {**TRACKER, "stow_deg": stow, "pressure": "panel"})
    two = _rollout(p2, two_way=True).steps[-1]
    assert math.radians(one.signals["twist_deg"]) == pytest.approx(m0 / k, rel=0.02)
    # theta = M(beta + theta) / k  ->  theta = M0 / (k - dM/dtheta) for a linear moment
    assert math.radians(two.signals["twist_deg"]) == pytest.approx(m0 / (k - dm), rel=0.03)
    assert two.interface_residuals[-1] < 1e-4 < one.interface_residuals[-1]


def test_finger_is_closed_and_outward() -> None:
    radius, length, around, rings = 0.01, 0.1, 12, 9
    pts, tris, n_wall, base, tip = finger_surface(radius, length, around, rings)
    polygon = 0.5 * around * radius**2 * math.sin(2 * math.pi / around)
    assert float(closed_volume(pts.double(), tris)) == pytest.approx(polygon * length, rel=1e-6)
    edges = torch.cat((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    # every directed edge appears once and its reverse once: closed and consistently oriented
    keys = edges[:, 0] * 10_000 + edges[:, 1]
    reverse = edges[:, 1] * 10_000 + edges[:, 0]
    assert keys.unique().numel() == keys.numel()
    assert torch.isin(reverse, keys).all()
    assert n_wall == 2 * around * (rings - 1)
    assert (base, tip) == (rings * around, rings * around + 1)


@pytest.mark.parametrize("supply", ["mass", "pressure"])
def test_partitioned_gripper_converges_to_the_monolithic_solution(supply: str) -> None:
    params = {
        "radius": 0.01,
        "slenderness": 6.0,
        "around": 8,
        "rings": 7,
        "pressure_kPa": 30.0,
        "supply": supply,
        "reservoir_ratio": 1.0,
        "wall_tensile_stiffness": 1200.0,
        "object_radius": 0.01,
        "object_gap": 5.0,  # out of reach: the coupling alone
        "steps": 1,
        "ramp_steps": 1,
    }
    mono = build("soft_gripper", {**params, "coupling": "monolithic"})
    truth = _rollout(mono, two_way=False)
    part = build("soft_gripper", params)
    two = _rollout(part, two_way=True, tol=1e-7)
    one = _rollout(build("soft_gripper", params), two_way=False)
    x_true, x_two, x_one = truth.positions[-1], two.positions[-1], one.positions[-1]
    assert float((x_two - x_true).norm(dim=-1).max()) < 1e-5
    assert float((x_one - x_true).norm(dim=-1).max()) > 1e-3
    s_true, s_two = truth.steps[-1].signals, two.steps[-1].signals
    assert s_two["pressure_kPa"] == pytest.approx(s_true["pressure_kPa"], rel=1e-3)
    assert s_true["bend_deg"] > 5.0
    if supply == "mass":  # the chamber grew, so the gas pressure fell below its charge
        assert s_true["pressure_kPa"] < 30.0
        assert one.steps[-1].signals["pressure_kPa"] == pytest.approx(30.0, rel=1e-6)
