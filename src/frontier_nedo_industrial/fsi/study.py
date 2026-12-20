# SPDX-License-Identifier: Apache-2.0
"""Hybrid FSI study: each case coupled one-way and two-way, with every pairing of structural
solver (float64 Newton reference, learned solver) and load model.

Cases (``CASES``): the sail panel (panel method or trained surrogate), the solar tracker at
four stow angles (panel method up to 12 degrees, stalled-plate strips above) and the soft
gripper finger (metered gas charge or regulated pressure; partitioned coupling, and the
monolithic gas energy as the strongly coupled yardstick).

    python -m frontier_nedo_industrial.fsi.study --checkpoint runs/sail/best.pt \\
        --out runs/fsi-study [--cases tracker-stow-5deg,gripper-mass] [--surrogate PACKAGE]

Each run reports per load step the coupling iterations, the interface residual after each
coupling iteration (largest vertex change between the load shape and the structural
solution), the structural residual ratio and the case's outputs. ``summary.json`` compares
each run with the case's truth (``TRUTH``) at the last load step.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from frontier.solvers import Fallback, Solver, reference, solve

from ..coupling import coupled_rollout
from ..scenarios import build

_TRACKER = {
    "chord": 2.0,
    "span": 4.0,
    "resolution": 9,
    "wind_speed": 25.0,
    "torsional_stiffness": 3.0e4,
    "plate_bending_stiffness": 1600.0,
    "plate_tensile_stiffness": 4.5e8,
    "steps": 3,
    "ramp_steps": 3,
}
_GRIPPER = {
    "radius": 0.01,
    "slenderness": 10.0,
    "pressure_kPa": 50.0,
    "reservoir_ratio": 2.0,
    "wall_tensile_stiffness": 1200.0,
    "object_radius": 0.015,
    "object_along": 0.8,
    "object_gap": 0.12,
    "steps": 4,
    "ramp_steps": 4,
    # the closed chamber converges slowly (about 0.8 per coupling iteration): a 10 um
    # interface residual keeps the error well below the finger's millimetre motions
    "coupling_tol": 1e-5,
    "max_coupling": 60,
}

# name: (scenario, parameter that selects the load, load models, params)
CASES: dict[str, tuple[str, str, tuple[str, ...], dict[str, Any]]] = {
    "sail-2m-20ms-8deg": (
        "sail_panel",
        "pressure",
        ("panel", "surrogate"),
        {
            "chord": 2.0,
            "aspect": 1.0,
            "resolution": 13,
            "tensile_stiffness": 2.0e5,
            "prestretch": 0.002,
            "wind_speed": 20.0,
            "incidence_deg": 8.0,
            "steps": 6,
            "ramp_steps": 3,
        },
    ),
    **{
        f"tracker-stow-{a}deg": (
            "solar_tracker",
            "pressure",
            ("panel",) if a <= 12 else ("separated",),
            {**_TRACKER, "stow_deg": float(a)},
        )
        for a in (5, 10, 30, 60)
    },
    "gripper-mass": (
        "soft_gripper",
        "coupling",
        ("partitioned", "monolithic"),
        {**_GRIPPER, "supply": "mass"},
    ),
    "gripper-pressure": (
        "soft_gripper",
        "coupling",
        ("partitioned", "monolithic"),
        {**_GRIPPER, "supply": "pressure"},
    ),
}
# the yardstick of each case: Newton on the coupled problem
TRUTH = {
    "sail-2m-20ms-8deg": "reference+panel+two-way",
    "tracker-stow-5deg": "reference+panel+two-way",
    "tracker-stow-10deg": "reference+panel+two-way",
    "tracker-stow-30deg": "reference+separated+two-way",
    "tracker-stow-60deg": "reference+separated+two-way",
    "gripper-mass": "reference+monolithic",
    "gripper-pressure": "reference+monolithic",
}


def run(
    params: dict[str, Any],
    *,
    scenario: str = "sail_panel",
    load_key: str = "pressure",
    load: str,
    structure: str,
    two_way: bool,
    surrogate: Any = None,
    solver: Solver | None = None,
    iterations: int = 20,
    omega: float = 0.5,
    aitken: bool = True,
    fallback: float | None = None,
    fallback_ratio: float = 1e-2,
    inner: Any = None,
) -> dict[str, Any]:
    """One coupled run. ``structure``: ``"reference"`` (float64 Newton), ``"learned"`` (the
    learned solver, with the SDK's classical fallback at ``fallback``), ``"hybrid"`` (the
    learned solver; a step whose residual ratio stays above ``fallback_ratio``, or that is
    not finite, is solved again by the Newton reference) or ``"krylov"`` (the float64 Newton
    reference with ``inner`` as its inner solve, for example
    ``frontier_nedo.krylov.krylov(IncompleteCholesky())``)."""
    p = dict(params)
    counts: dict[str, Any] = {"solves": 0, "fallbacks": 0, "learned_ratios": [], "inner": []}
    tol = float(p.pop("coupling_tol", 1e-4))  # largest vertex change, m
    max_coupling = int(p.pop("max_coupling", 30))
    if load == "surrogate":
        p["_pressure_model"] = surrogate
    else:
        p[load_key] = load
    problem = build(scenario, p)
    if structure == "reference":

        def stepper(q: Any, s: Any) -> Any:
            return reference(q, s)

        dtype = torch.float64
    elif structure == "krylov":
        assert inner is not None

        def stepper(q: Any, s: Any) -> Any:
            counts["solves"] += 1
            q.newton_inner, q.newton_stats = inner, []
            try:
                return reference(q, s)
            finally:
                counts["inner"].extend(q.newton_stats)
                q.newton_inner, q.newton_stats = None, None

        dtype = torch.float64
    elif structure == "hybrid":
        assert solver is not None
        net = solver

        def stepper(q: Any, s: Any) -> Any:
            counts["solves"] += 1
            new, rep = solve(net, q, s, iterations=iterations)
            counts["learned_ratios"].append(rep.ratio)
            if bool(torch.isfinite(new.x).all()) and rep.ratio <= fallback_ratio:
                return new, rep
            counts["fallbacks"] += 1
            ref, rrep = reference(q, s)
            return ref, dataclasses.replace(
                rrep, iterations=rep.iterations, fallback_iterations=rrep.iterations
            )

        dtype = None
    else:
        assert solver is not None
        fb = Fallback(ratio=fallback) if fallback else None

        def stepper(q: Any, s: Any) -> Any:
            return solve(solver, q, s, iterations=iterations, fallback=fb)

        dtype = None
    t0 = time.perf_counter()
    result = coupled_rollout(
        problem,
        stepper,
        live=problem.meta["live_controls"],
        two_way=two_way,
        omega=omega,
        aitken=aitken,
        tol=tol,
        max_coupling=max_coupling,
        dtype=dtype,
    )
    out = result.summary()
    out["wall_s"] = time.perf_counter() - t0
    if structure == "hybrid":
        out["structural_solves"] = counts["solves"]
        out["structural_fallbacks"] = counts["fallbacks"]
        out["structural_fallback_fraction"] = counts["fallbacks"] / max(counts["solves"], 1)
        ratios = sorted(counts["learned_ratios"])
        out["learned_residual_ratio_median"] = ratios[len(ratios) // 2] if ratios else math.nan
    if structure == "krylov":
        stats = counts["inner"]
        out["structural_solves"] = counts["solves"]
        # a direction the Newton rejects is replaced by its direct solve: that is the fallback
        out["structural_fallbacks"] = sum(bool(r.get("inner_rejected")) for r in stats)
        out["newton_iterations"] = len(stats)
        out["pcg_iterations"] = sum(int(r.get("pcg_iterations") or 0) for r in stats)
        out["hessian_vector_products"] = sum(int(r.get("hvps") or 0) for r in stats)
        out["assemblies"] = sum(int(r.get("assemblies") or 0) for r in stats)
    if surrogate is not None and load == "surrogate":
        out["fluid_calls"] = surrogate.calls
        out["fluid_fallbacks"] = surrogate.fallbacks
        out["fluid_seconds"] = surrogate.seconds
    out["final_x"] = result.positions[-1].double()
    out["per_step"] = [
        {
            "step": r.step,
            "coupling_iterations": r.coupling_iterations,
            "interface_residuals_m": r.interface_residuals,
            "structural_residual_ratio": r.structural_residual_ratio,
            "solver_iterations": r.solver_iterations,
            **r.signals,
        }
        for r in result.steps
    ]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="frontier_nedo_industrial.fsi.study", description=__doc__)
    ap.add_argument(
        "--surrogate",
        default="",
        help="frontier-model package of the surrogate (directory or .tar), run on ONNX Runtime",
    )
    ap.add_argument(
        "--surrogate-loader",
        default="",
        help="MODULE:FUNCTION that loads --surrogate PATH another way and returns"
        " predict(centroids, normals, conditions, areas) -> dcp (optional)",
    )
    ap.add_argument("--checkpoint", default="", help="learned-solver checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--fallback", type=float, default=None)
    ap.add_argument("--runs", default="", help="comma-separated run names (default: all)")
    ap.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    surrogate = None
    if args.surrogate:
        from .surrogate import SurrogatePressure

        if args.surrogate_loader:
            import importlib

            module, _, fn = args.surrogate_loader.partition(":")
            predict = getattr(importlib.import_module(module), fn)(args.surrogate)
            surrogate = SurrogatePressure(predict)
        else:
            surrogate = SurrogatePressure.from_package(args.surrogate)
    solver = None
    if args.checkpoint:
        from ..evaluate import ensure_registered, load_checkpoint

        ensure_registered()
        solver, _ = load_checkpoint(args.checkpoint)
    wanted = {r for r in args.runs.split(",") if r}
    cases = [c for c in args.cases.split(",") if c] or list(CASES)
    summary: dict[str, Any] = {}
    for case in cases:
        scenario, load_key, loads, params = CASES[case]
        plan = []
        for load in loads:
            if load == "surrogate" and surrogate is None:
                continue
            for structure in ("reference", "learned"):
                if structure == "learned" and solver is None:
                    continue
                # the monolithic gas energy has no interface: one run, nothing to iterate
                ways = (False,) if load == "monolithic" else (False, True)
                for two_way in ways:
                    name = f"{structure}+{load}"
                    if load != "monolithic":
                        name += "+two-way" if two_way else "+one-way"
                    plan.append((name, load, structure, two_way))
        runs: dict[str, Any] = {}
        for name, load, structure, two_way in plan:
            if wanted and name not in wanted:
                continue
            r = run(
                params,
                scenario=scenario,
                load_key=load_key,
                load=load,
                structure=structure,
                two_way=two_way,
                surrogate=surrogate,
                solver=solver,
                iterations=args.iterations,
                fallback=args.fallback,
            )
            runs[name] = r
            outputs = ", ".join(
                f"{k[6:]} {v:.4g}"
                for k, v in r.items()
                if k.startswith("final_") and isinstance(v, float) and k != "final_x"
            )
            print(
                f"{case} {name}: {outputs}; coupling"
                f" {r.get('coupling_iterations_mean', math.nan):.2f}, {r['wall_s']:.1f} s",
                flush=True,
            )
        truth = runs.get(TRUTH[case])
        rows = {}
        for name, r in runs.items():
            row = {k: v for k, v in r.items() if k not in ("final_x", "per_step")}
            if truth is not None:
                row["shape_error_vs_truth_m"] = float(
                    (r["final_x"] - truth["final_x"]).norm(dim=-1).max()
                )
                for key, value in r.items():
                    if (
                        key.startswith("final_")
                        and key != "final_interface_residual_m"
                        and isinstance(value, float)
                        and isinstance(truth.get(key), float)
                        and truth[key]
                    ):
                        row[f"{key}_rel_err"] = value / truth[key] - 1.0
            rows[name] = row
            (out / f"{case}__{name}.json").write_text(
                json.dumps({**row, "per_step": r["per_step"]}, indent=2, default=float)
            )
        summary[case] = {"scenario": scenario, "params": params, "truth": TRUTH[case], "runs": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
