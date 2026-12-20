# SPDX-License-Identifier: Apache-2.0
"""Evaluate a trained solver on the evaluation cases of a config, with domain outputs.

For each case: the learned rollout (``iterations`` updates per step), the classical baseline
at the same budget, the residual ratios of both, the outputs of the last step, and, with
``--reference``, :func:`frontier.solvers.verify` against the converged float64 solution
(Newton where the scenario asks for it) on the first ``--reference-steps`` steps.

    python -m frontier_nedo_industrial.evaluate --checkpoint runs/seals/best.pt \\
        --config seals --out runs/seals/eval --reference --reference-steps 12

``--config`` is a file or the name of a packaged config (``composites``, ``seals``,
``fracture``, ``structures``, ``magnetics``, ``membrane``, ``mixed``). The same cases run as a
Frontier job with ``task: learned_solver``; this script needs only the SDK and the extension.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from frontier.solvers import (
    Fallback,
    Solver,
    baseline,
    build_problem,
    build_solver,
    rollout,
    solve,
    summarise,
    verify,
)

CONFIGS = Path(__file__).parent / "configs"


def load_config(name_or_path: str) -> dict[str, Any]:
    import yaml

    path = Path(name_or_path)
    if not path.is_file():
        path = CONFIGS / f"{name_or_path}.yaml"
    return yaml.safe_load(path.read_text())


def qualified(name: str, collection: str = "nedo") -> str:
    return name if "/" in name else f"{collection}/{name}"


def ensure_registered() -> None:
    """Register NeDO and both collections in this process when the packages are importable
    but not installed (a source checkout); installed packages are found by entry point."""
    from frontier.solvers import registry
    from frontier_nedo import NeDO
    from frontier_nedo.scenarios import PROBLEMS as CORE

    from .scenarios import PROBLEMS

    if "nedo" not in registry.solvers():
        registry.register("frontier.solvers", "nedo", NeDO)
    known = registry.problems()
    if "nedo/beam_sag" not in known:
        registry.register("frontier.problems", "nedo", CORE)
    if not any(k.startswith("industrial/") for k in known):
        registry.register("frontier.problems", "industrial", PROBLEMS)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[Solver, dict[str, Any]]:
    """A learned-solver checkpoint of a Frontier job (``model`` state and model ``card``)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    card = ckpt.get("card", {})
    name = card.get("extra", {}).get("solver", {}).get("name") or card.get("model_name", "nedo")
    if name in ("learned_optimizer", "nedo-legacy"):
        name = "nedo"
    solver = build_solver(name, card.get("model_params", {}))
    solver.load_state_dict(ckpt["model"])
    return solver.to(device).eval(), card


def evaluate_case(
    solver: Solver,
    case: dict[str, Any],
    *,
    reference: bool = False,
    reference_steps: int | None = None,
    compare_baseline: bool = True,
    steps: int | None = None,
) -> dict[str, Any]:
    problem = build_problem(qualified(case["scenario"]), dict(case.get("params", {})))
    n_steps = steps or int(case.get("steps", problem.steps))
    iterations = int(case.get("iterations", 10))
    fallback = Fallback(ratio=case["fallback"]) if case.get("fallback") else None
    t0 = time.perf_counter()
    learned = rollout(
        problem,
        lambda p, s: solve(solver, p, s, iterations=iterations, fallback=fallback),
        steps=n_steps,
    )
    out: dict[str, Any] = {
        "case": case["name"],
        "scenario": case["scenario"],
        "vertices": int(problem.structure().count),
        "iterations": iterations,
        "steps": len(learned.reports),
        "diverged": learned.diverged,
        "seconds": time.perf_counter() - t0,
        "learned": summarise(learned.reports),
        "outputs_last": learned.signals[-1] if learned.signals else {},
        "outputs_peak": _peaks(learned.signals),
        "residual_ratio_per_step": [r.ratio for r in learned.reports],
    }
    if compare_baseline:
        fresh = build_problem(qualified(case["scenario"]), dict(case.get("params", {})))
        base = rollout(fresh, lambda p, s: baseline(p, s, iterations=iterations), steps=n_steps)
        out["baseline"] = summarise(base.reports)
        out["baseline"]["diverged"] = base.diverged
        pairs = list(zip(learned.reports, base.reports, strict=False))
        if pairs:
            out["learned_better_fraction"] = sum(
                a.ratio < b.ratio or not math.isfinite(b.ratio) for a, b in pairs
            ) / len(pairs)
    if reference:
        fresh = build_problem(qualified(case["scenario"]), dict(case.get("params", {})))
        out["verify"] = verify(
            solver,
            fresh,
            iterations=iterations,
            steps=reference_steps or n_steps,
            compare_baseline=False,
            fallback=fallback,
            tolerance=case.get("tolerance"),
        )["summary"]
    return out


def _peaks(signals: list[dict[str, float]]) -> dict[str, float]:
    peaks: dict[str, float] = {}
    for row in signals:
        for k, v in row.items():
            if math.isfinite(v):
                peaks[k] = max(peaks.get(k, -math.inf), v)
    return peaks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="frontier_nedo_industrial.evaluate", description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    ap.add_argument("--steps", type=int, default=None, help="override every case's step count")
    ap.add_argument("--reference", action="store_true", help="verify against float64")
    ap.add_argument("--reference-steps", type=int, default=None)
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args(argv)
    torch.manual_seed(0)
    ensure_registered()
    solver, _ = load_checkpoint(args.checkpoint)
    config = load_config(args.config)
    wanted = {c for c in args.cases.split(",") if c}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for case in config.get("eval", {}).get("cases", []):
        if wanted and case["name"] not in wanted:
            continue
        r = evaluate_case(
            solver,
            case,
            reference=args.reference,
            reference_steps=args.reference_steps,
            compare_baseline=not args.no_baseline,
            steps=args.steps,
        )
        results.append(r)
        (out / f"{case['name']}.json").write_text(json.dumps(r, indent=2, default=float))
        line = f"{r['case']}: learned {r['learned'].get('residual_ratio_median', math.nan):.3g}"
        if "baseline" in r:
            line += f", baseline {r['baseline'].get('residual_ratio_median', math.nan):.3g}"
        if "verify" in r:
            line += f", error p50 {r['verify']['error'].get('p50', math.nan):.3g}"
        print(line, flush=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
