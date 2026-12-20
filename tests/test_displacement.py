# SPDX-License-Identifier: Apache-2.0
"""Industrial terms in the displacement form: the gripper's fibres and chamber gas, the
woven fabric. Same float64 solutions as the absolute form; at a converged float64 state
each displacement-ready term's float32 gradient is within twice its storage limit."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from frontier.solvers import build_problem, registry
from frontier_nedo import Problem
from frontier_nedo.energy import reads_displacements
from frontier_nedo.precision import converged, term_errors

from frontier_nedo_industrial.composites import WovenFabric
from frontier_nedo_industrial.fsi.gripper import ChamberGas, Fibres
from frontier_nedo_industrial.scenarios import PROBLEMS

registry.register(registry.PROBLEMS, "industrial", PROBLEMS)

CASES: dict[str, tuple[str, dict[str, Any]]] = {
    "gripper_mass": (
        "industrial/soft_gripper",
        {"coupling": "monolithic", "supply": "mass", "around": 8, "steps": 1, "ramp_steps": 1},
    ),
    "gripper_pressure": (
        "industrial/soft_gripper",
        {"coupling": "monolithic", "supply": "pressure", "around": 8, "steps": 1, "ramp_steps": 1},
    ),
    "drape": (
        "industrial/drape_hemisphere",
        {"resolution": 12, "steps": 1, "friction": 0.0},  # lagged friction: iterate-dependent
    ),
}


def build(name: str, displacement: bool) -> Problem:
    scenario, params = CASES[name]
    return build_problem(  # type: ignore[return-value]
        scenario, {**params, "displacement": displacement}, torch.Generator().manual_seed(0)
    )


@pytest.fixture(scope="module", params=sorted(CASES))
def pair(request: pytest.FixtureRequest):
    torch.set_num_threads(2)
    absolute, shifted = build(request.param, False), build(request.param, True)
    return request.param, absolute, shifted, converged(absolute), converged(shifted)


def test_the_terms_read_displacements() -> None:
    for kind in (ChamberGas, Fibres, WovenFabric):
        assert vars(kind).get("displacement") is True


def test_float64_solutions_are_the_same_in_both_forms(pair) -> None:
    _, absolute, shifted, ca, cd = pair
    assert shifted.displacement and not absolute.displacement
    moved = float((ca.x - absolute.scene.rest.double()).norm(dim=-1).max())
    assert moved > 1e-5
    assert cd.r0 == pytest.approx(ca.r0, rel=1e-9)
    xd = shifted.positions(cd.x)
    # each form's solution solves the other form's step as well as the other's own does
    # (the frictionless drape slides along a mode almost no stiffness holds, so its
    # positions agree only to the tolerance over that stiffness: 2e-4 of the motion)
    own = float(absolute.gradient(ca.x, ca.step).norm())
    across = float(absolute.gradient(xd, ca.step).norm())
    assert across <= 2.0 * max(own, 1e-10 * ca.r0)
    assert float((ca.x - xd).norm(dim=-1).max()) <= 1e-3 * moved


def test_displacement_terms_are_within_twice_their_float32_storage_limit(pair) -> None:
    name, _, shifted, _, cd = pair
    ready = {t.name for t in shifted.terms if reads_displacements(t)} | {"inertia"}
    checked = 0
    for r in term_errors(shifted, cd):
        if r["term"] in ready:
            checked += 1
            assert r["error"] <= 2.0 * r["storage"] + 1e-6 * r["r0"], (name, r)
    assert checked >= 2


def test_partitioned_gripper_signals_read_positions() -> None:
    from frontier.solvers import reference

    from frontier_nedo_industrial.coupling import coupled_rollout

    params = {"coupling": "partitioned", "around": 8, "steps": 1, "ramp_steps": 1}

    def run(displacement: bool) -> dict[str, float]:
        p: Problem = build_problem(  # type: ignore[assignment]
            "industrial/soft_gripper",
            {**params, "displacement": displacement},
            torch.Generator().manual_seed(0),
        )
        out = coupled_rollout(
            p, lambda q, s: reference(q, s), live=p.meta["live_controls"], dtype=torch.float64
        )
        return out.steps[-1].signals

    a, d = run(False), run(True)
    for k in ("pressure_kPa", "load_pressure_kPa", "volume_ml", "tip_deflection_mm"):
        assert d[k] == pytest.approx(a[k], rel=1e-6, abs=1e-9), k
