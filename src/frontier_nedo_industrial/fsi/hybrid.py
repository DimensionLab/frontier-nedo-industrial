# SPDX-License-Identifier: Apache-2.0
"""Hybrid FSI verification: a trained field surrogate for the fluid and a NeDO structural step,
coupled two-way, checked against the Newton reference with the physics load.

Cases: the sail panel (8 degrees, and 16 degrees outside the surrogate's data), the solar
tracker at four stow angles and the soft gripper with a metered charge. Per case:

- ``truth``: the float64 Newton reference with the physics load (panel method, stalled-plate
  strips; for the gripper the monolithic gas energy), as in :mod:`.study`;
- ``surrogate+reference``: the surrogate's pressure with the Newton structure, so the shape
  error is the fluid model's alone;
- ``surrogate+learned``: the surrogate with the learned solver alone (``--iterations``
  updates per step, no fallback): how far the learned step gets by itself;
- ``surrogate+hybrid``: the surrogate with the learned solver, a step falling back to the
  Newton reference when the learned solver leaves its residual above ``--fallback-ratio``
  (when a learned checkpoint is given for the case's family);
- ``low`` / ``high``: the same coupled run with the surrogate's pressure scaled by
  ``1 -/+ delta``, ``delta`` the split-conformal 90 % quantile of the surrogate's relative
  field error (area-weighted L2) on the held-out tenth of its data (:func:`calibrate`). This
  is a load-scaling bound, not a proof: it covers errors in the load's size, not in its
  distribution, and it says whether the truth falls inside.

The fluid residual of each case is the surrogate's field against the physics model on the
truth's converged shape. The surrogate is not asked outside its training data (``valid`` in
:data:`FAMILIES`): there the physics model is used, counted as a fluid fallback.

    python -m frontier_nedo_industrial.fsi.hybrid --out runs/hybrid \\
        --surrogate sail=sail-surrogate-pkg --surrogate tracker=tracker-surrogate-pkg \\
        --checkpoint tracker=runs/tracker/best.pt
    python -m frontier_nedo_industrial.fsi.hybrid --out runs/hybrid --report
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from frontier.solvers import Solver
from frontier_nedo.energy import StepContext
from frontier_nedo.pressure import SurfacePressureLoad, face_geometry

from ..scenarios import build
from . import dataset, study
from .surrogate import Predict, SurrogatePressure, conformal_quantile

# family: conditions (training order, defaults), unit, validity range of the training data
FAMILIES: dict[str, dict[str, Any]] = {
    "sail": {
        "conditions": {"incidence_deg": 8.0},
        "unit": None,
        "valid": {"incidence_deg": (2.0, 14.0)},
        "outputs": ("max_deflection_m", "lift_coefficient"),
    },
    "tracker": {
        "conditions": {"stow_deg": 30.0},
        "unit": None,
        "valid": {"stow_deg": (0.0, 70.0)},
        "outputs": ("twist_deg", "total_load_N"),
    },
    "gripper": {
        "conditions": {"charge": 1.0, "pressure_kPa": 50.0, "reservoir_ratio": 2.0},
        "unit": 1e3,
        "valid": {
            "charge": (0.2, 1.0),
            "pressure_kPa": (20.0, 80.0),
            "reservoir_ratio": (1.0, 5.0),
        },
        "outputs": ("bend_deg", "contact_force_N", "pressure_kPa"),
    },
}
# case: (family, case of .study it varies, parameter changes)
CASES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "sail-2m-20ms-8deg": ("sail", "sail-2m-20ms-8deg", {}),
    "sail-2m-20ms-16deg": ("sail", "sail-2m-20ms-8deg", {"incidence_deg": 16.0}),
    **{f"tracker-stow-{a}deg": ("tracker", f"tracker-stow-{a}deg", {}) for a in (5, 10, 30, 60)},
    "gripper-mass": ("gripper", "gripper-mass", {}),
}


def surrogate_for(family: str, predict: Predict, scale: float = 1.0) -> SurrogatePressure:
    f = FAMILIES[family]
    return SurrogatePressure(
        predict,
        conditions=dict(f["conditions"]),
        unit=f["unit"],
        valid=dict(f["valid"]),
        scale=scale,
    )


def field_error(pred: np.ndarray, true: np.ndarray, area: np.ndarray) -> float:
    """Area-weighted relative L2 error of a face field."""
    den = float((area * true**2).sum())
    return math.sqrt(float((area * (pred - true) ** 2).sum()) / max(den, 1e-30))


def calibrate(
    family: str, predict: Predict, *, samples: int = 1000, seed: int = 0
) -> dict[str, Any]:
    """The surrogate's field errors on the held-out tenth of its data (regenerated from the
    dataset's seed: the last 10 % of :func:`.dataset.make_dataset`'s samples), and the
    split-conformal 90 % quantile ``delta``."""
    _, sampler, _, _ = dataset.CASES[family]
    names = list(FAMILIES[family]["conditions"])
    rng = np.random.default_rng(seed)
    errors = []
    for i in range(samples):
        s = sampler(rng)
        if i < int(0.9 * samples):
            continue
        x = torch.as_tensor(np.asarray(s["points"]), dtype=torch.float64)
        tris = torch.as_tensor(np.asarray(s["faces"]), dtype=torch.long)
        c, n, a = face_geometry(x, tris)
        pred = np.asarray(
            predict(
                c.float().numpy(),
                n.float().numpy(),
                [s["conditions"][k] for k in names],
                a.float().numpy(),
            )
        ).reshape(-1)
        errors.append(field_error(pred, np.asarray(s["target"]).reshape(-1), a.numpy()))
    return {
        "test_samples": len(errors),
        "field_rel_l2_median": float(np.median(errors)),
        "field_rel_l2_mean": float(np.mean(errors)),
        "delta_90": conformal_quantile(errors, 0.9),
    }


def fluid_residual(
    family: str, case_params: dict[str, Any], scenario: str, predict: Predict, shape: torch.Tensor
) -> dict[str, float]:
    """The surrogate's pressure against the physics model's on one shape (final controls)."""
    drop = ("coupling", "coupling_tol", "max_coupling")
    params = {k: v for k, v in case_params.items() if k not in drop}
    phys = build(scenario, params)
    surr = build(scenario, {**params, "_pressure_model": surrogate_for(family, predict)})
    out = {}
    loads = []
    for problem in (phys, surr):
        load = next(t for t in problem.terms if isinstance(t, SurfacePressureLoad))
        assert problem.controls is not None
        controls = dict(problem.controls(float(problem.steps)))
        s = shape.to(torch.float64)
        ctx = StepContext(s, torch.zeros_like(s), s, 1.0, float(problem.steps), controls)
        loads.append((load.face_pressure(s, ctx).double(), face_geometry(s, load.triangles)))
    (p_true, (_, normals, area)), (p_pred, _) = loads
    out["field_rel_l2"] = field_error(p_pred.numpy(), p_true.numpy(), area.numpy())
    f_true = ((p_true * area)[:, None] * normals).sum(0)
    f_pred = ((p_pred * area)[:, None] * normals).sum(0)
    # over the total pressure force, not the resultant: a closed chamber's is near zero
    scale = (p_true.abs() * area).sum().clamp_min(1e-30)
    out["resultant_rel_err"] = float((f_pred - f_true).norm() / scale)
    return out


def _truth_run(case: str, params: dict[str, Any]) -> dict[str, Any]:
    scenario, load_key, _, _ = study.CASES[case]
    structure, load, *way = study.TRUTH[case].split("+")
    return study.run(
        params,
        scenario=scenario,
        load_key=load_key,
        load=load,
        structure=structure,
        two_way=way == ["two-way"],
    )


def _fluid(r: dict[str, Any]) -> str:
    """Fluid fallbacks over all fluid evaluations (surrogate calls plus fallbacks)."""
    if "fluid_calls" not in r:
        return "-"
    return f"{r['fluid_fallbacks']}/{r['fluid_calls'] + r['fluid_fallbacks']}"


def run_case(
    name: str,
    predict: Predict,
    solver: Solver | None,
    calibration: dict[str, Any],
    *,
    iterations: int = 20,
    fallback_ratio: float = 1e-2,
    krylov: Any = None,
) -> dict[str, Any]:
    family, base, changes = CASES[name]
    scenario, load_key, _, params = study.CASES[base]
    params = {**params, **changes}
    outputs = FAMILIES[family]["outputs"]
    runs: dict[str, dict[str, Any]] = {}

    def record(label: str, r: dict[str, Any]) -> None:
        runs[label] = r
        shown = ", ".join(f"{k} {r.get('final_' + k, math.nan):.4g}" for k in outputs)
        print(
            f"{name} {label}: {shown}; coupling {r.get('coupling_iterations_mean', math.nan):.2f},"
            f" fallbacks {r.get('structural_fallbacks', '-')}/{r.get('structural_solves', '-')}"
            f" fluid {_fluid(r)},"
            f" {r['wall_s']:.1f} s",
            flush=True,
        )

    record("truth", _truth_run(base, params))
    common = {"scenario": scenario, "load_key": load_key, "load": "surrogate", "two_way": True}
    record(
        "surrogate+reference",
        study.run(
            params, structure="reference", surrogate=surrogate_for(family, predict), **common
        ),
    )
    bounded = "surrogate+reference"
    if solver is not None:
        record(
            "surrogate+learned",
            study.run(
                params,
                structure="learned",
                surrogate=surrogate_for(family, predict),
                solver=solver,
                iterations=iterations,
                **common,
            ),
        )
        record(
            "surrogate+hybrid",
            study.run(
                params,
                structure="hybrid",
                surrogate=surrogate_for(family, predict),
                solver=solver,
                iterations=iterations,
                fallback_ratio=fallback_ratio,
                **common,
            ),
        )
        bounded = "surrogate+hybrid"
    if krylov is not None:
        record(
            "surrogate+krylov",
            study.run(
                params,
                structure="krylov",
                surrogate=surrogate_for(family, predict),
                inner=krylov,
                **common,
            ),
        )
        bounded = "surrogate+krylov"
    delta = float(calibration["delta_90"])
    for label, scale in (("low", 1.0 - delta), ("high", 1.0 + delta)):
        kw: dict[str, Any] = {}
        structure = "reference"
        if bounded == "surrogate+krylov":
            kw, structure = {"inner": krylov}, "krylov"
        elif bounded == "surrogate+hybrid":
            kw = {"solver": solver, "iterations": iterations, "fallback_ratio": fallback_ratio}
            structure = "hybrid"
        record(
            label,
            study.run(
                params,
                structure=structure,
                surrogate=surrogate_for(family, predict, scale),
                **kw,
                **common,
            ),
        )
    truth = runs["truth"]
    rows: dict[str, Any] = {}
    for label, r in runs.items():
        row = {k: v for k, v in r.items() if k not in ("final_x", "per_step")}
        row["shape_error_vs_truth_m"] = float((r["final_x"] - truth["final_x"]).norm(dim=-1).max())
        for k in outputs:
            t, v = truth.get(f"final_{k}"), r.get(f"final_{k}")
            if isinstance(t, float) and isinstance(v, float) and t:
                row[f"{k}_rel_err"] = v / t - 1.0
        rows[label] = row
    bounds = {}
    for k in outputs:
        lo, hi = runs["low"].get(f"final_{k}"), runs["high"].get(f"final_{k}")
        t = truth.get(f"final_{k}")
        if isinstance(lo, float) and isinstance(hi, float) and isinstance(t, float):
            a, b = min(lo, hi), max(lo, hi)
            bounds[k] = {"low": a, "high": b, "truth": t, "covers_truth": a <= t <= b}
    return {
        "family": family,
        "scenario": scenario,
        "params": params,
        "bounded_run": bounded,
        "calibration": calibration,
        "fluid_residual_on_truth_shape": fluid_residual(
            family, params, scenario, predict, truth["final_x"]
        ),
        "bounds": bounds,
        "runs": rows,
        "per_step": {label: r["per_step"] for label, r in runs.items()},
    }


def report(out: Path) -> str:
    """A Markdown table of every case's file in ``out``; also writes ``summary.json``."""
    cases = {
        p.stem: json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if p.stem in CASES
    }
    (out / "summary.json").write_text(json.dumps(cases, indent=2, default=float))
    lines = [
        "| Case | Run | Output | Value | vs truth | Shape error | Coupling its | Structural"
        " fallbacks | Fluid fallbacks | Wall |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in cases.items():
        key = FAMILIES[c["family"]]["outputs"][0]
        for label, r in c["runs"].items():
            if label in ("low", "high"):
                continue
            solves = r.get("structural_solves")
            fell = "-" if solves is None else f"{r['structural_fallbacks']}/{solves}"
            ratio = r.get("learned_residual_ratio_median")
            if ratio is None:
                ratio = r.get("structural_residual_ratio_median")
            if label != "truth" and "reference" not in label and isinstance(ratio, float):
                kind = "residual" if label.endswith("krylov") else "learned"
                fell += f" ({kind} ratio {ratio:.2g})"
            if r.get("newton_iterations") is not None:
                fell += f" (Newton {r['newton_iterations']}, PCG {r['pcg_iterations']})"
            lines.append(
                f"| {name} | {label} | {key} | {r.get('final_' + key, math.nan):.4g} |"
                f" {100 * r.get(key + '_rel_err', 0.0):+.1f} % |"
                f" {1e3 * r['shape_error_vs_truth_m']:.2f} mm |"
                f" {r.get('coupling_iterations_mean', math.nan):.1f} |"
                f" {fell} |"
                f" {_fluid(r)} |"
                f" {r['wall_s']:.0f} s |"
            )
    lines += [
        "",
        "| Case | Output | Bound (90 %) | Truth | Covers | delta | Fluid residual |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in cases.items():
        fr = c["fluid_residual_on_truth_shape"]
        for k, b in c["bounds"].items():
            lines.append(
                f"| {name} | {k} | {b['low']:.4g} to {b['high']:.4g} | {b['truth']:.4g} |"
                f" {'yes' if b['covers_truth'] else 'no'} | {c['calibration']['delta_90']:.3f} |"
                f" field {fr['field_rel_l2']:.3f}, resultant {fr['resultant_rel_err']:.3f} |"
            )
    return "\n".join(lines)


def newton_krylov(value: str, setup: str = "step") -> Any:
    """The Newton inner solve by preconditioned conjugate gradients: ``value`` names a classical
    preconditioner (``ic0``), or is the checkpoint of the learned one, which is a separate
    package (:mod:`frontier_nedo.newton_krylov`)."""
    from frontier_nedo.krylov import krylov
    from frontier_nedo.newton_krylov import CLASSICAL, LEARNED, NewtonKrylov, learned

    spec = NewtonKrylov.parse(value)
    is_learned = spec.preconditioner == LEARNED
    pre = learned(spec.options) if is_learned else CLASSICAL[spec.preconditioner]()
    return krylov(pre, matrix_free=is_learned, lagged=setup == "step")


def _pairs(values: list[str]) -> dict[str, str]:
    out = {}
    for v in values:
        family, _, path = v.partition("=")
        if family not in FAMILIES or not path:
            raise SystemExit(f"expected FAMILY=PATH with FAMILY in {sorted(FAMILIES)}: {v!r}")
        out[family] = path
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="frontier_nedo_industrial.fsi.hybrid", description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--surrogate", action="append", default=[], help="FAMILY=PATH")
    ap.add_argument(
        "--surrogate-loader",
        default="",
        help="MODULE:FUNCTION loading a --surrogate PATH into"
        " predict(centroids, normals, conditions, areas) (optional; default: a frontier-model"
        " package)",
    )
    ap.add_argument("--checkpoint", action="append", default=[], help="FAMILY=learned solver")
    ap.add_argument("--cases", default="", help="comma-separated (default: all with a surrogate)")
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--fallback-ratio", type=float, default=1e-2)
    ap.add_argument(
        "--preconditioner",
        action="append",
        default=[],
        help="FAMILY=NAME (ic0, block-jacobi, ...) or FAMILY=PATH of a learned one (a separate"
        " package): the structure is then solved by Newton-Krylov with it",
    )
    ap.add_argument(
        "--setup-every-iteration",
        action="append",
        default=[],
        metavar="FAMILY",
        help="set the preconditioner up at every Newton iteration for FAMILY (default: once"
        " per load step); pays off where the tangent changes a lot within a step",
    )
    ap.add_argument(
        "--calibration-samples",
        type=int,
        default=1000,
        help="samples of the surrogate's dataset (seed 0): its held-out last tenth calibrates"
        " the uncertainty bound",
    )
    ap.add_argument("--report", action="store_true", help="only merge the case files")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.report:
        print(report(out))
        return 0
    surrogates, checkpoints = _pairs(args.surrogate), _pairs(args.checkpoint)
    inners = {
        family: newton_krylov(
            value, setup="iteration" if family in args.setup_every_iteration else "step"
        )
        for family, value in _pairs(args.preconditioner).items()
    }
    loader = None
    if args.surrogate_loader:
        module, _, fn = args.surrogate_loader.partition(":")
        loader = getattr(importlib.import_module(module), fn)
    predicts: dict[str, Predict] = {}
    for family, path in surrogates.items():
        if loader is not None:
            predicts[family] = loader(path)
        else:
            predicts[family] = SurrogatePressure.from_package(
                path, conditions=FAMILIES[family]["conditions"]
            ).predict
    solvers: dict[str, Solver] = {}
    if checkpoints:
        from ..evaluate import ensure_registered, load_checkpoint

        ensure_registered()
        for family, path in checkpoints.items():
            solvers[family], _ = load_checkpoint(path)
    cases = [c for c in args.cases.split(",") if c] or [
        c for c, (family, _, _) in CASES.items() if family in predicts
    ]
    calibrations: dict[str, dict[str, Any]] = {}
    for name in cases:
        family = CASES[name][0]
        if family not in calibrations:
            t0 = time.perf_counter()
            calibrations[family] = calibrate(
                family, predicts[family], samples=args.calibration_samples
            )
            seconds = time.perf_counter() - t0
            print(f"{family} calibration: {calibrations[family]} ({seconds:.0f} s)")
        result = run_case(
            name,
            predicts[family],
            solvers.get(family),
            calibrations[family],
            iterations=args.iterations,
            fallback_ratio=args.fallback_ratio,
            krylov=inners.get(family),
        )
        (out / f"{name}.json").write_text(json.dumps(result, indent=2, default=float))
    print(report(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
