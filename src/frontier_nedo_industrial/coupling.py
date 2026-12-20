# SPDX-License-Identifier: Apache-2.0
"""Partitioned fluid-structure coupling: a pressure model and a structural solver in a loop.

Per load step, the pressure is evaluated on a load shape ``s`` and the structure is solved
with the load frozen (:class:`frontier_nedo.pressure.SurfacePressureLoad` reads ``s`` from
the control ``load_shape``). Two-way coupling repeats this, ``s <- s + omega (x - s)``, until
the largest vertex change ``|x - s|`` (the interface residual) is below ``tol``: a
Gauss-Seidel fixed point with under-relaxation (Kuettler and Wall 2008, Comput. Mech. 43, 61),
with constant ``omega`` or Aitken's dynamic update. One-way coupling evaluates the pressure on
the undeformed shape once.

The structural solve is any :data:`frontier.solvers.run.Stepper`: a learned solver
(``lambda p, s: solve(net, p, s, iterations=20)``), the float64 reference, or the classical
baseline. Which pressure model is used is up to the problem (analytic, a trained surrogate, a
panel method). Steps are quasi-static; each coupling iterate warm-starts the next.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from frontier.solvers import Problem, Report, State, Step

Stepper = Callable[[Problem, State], tuple[State, Report]]


@dataclass
class CouplingStep:
    """One load step: coupling iterations, interface residual after each, solver work."""

    step: int
    coupling_iterations: int
    interface_residuals: list[float]
    solver_iterations: int
    structural_residual_ratio: float
    seconds: float
    signals: dict[str, float] = field(default_factory=dict)

    @property
    def change_m(self) -> float:
        return self.interface_residuals[-1] if self.interface_residuals else float("nan")


@dataclass
class CoupledResult:
    positions: list[torch.Tensor]
    steps: list[CouplingStep]
    diverged: bool = False

    def summary(self) -> dict[str, Any]:
        recs = self.steps
        if not recs:
            return {"steps": 0, "diverged": self.diverged}
        its = [r.coupling_iterations for r in recs]
        return {
            "steps": len(recs),
            "diverged": self.diverged,
            "coupling_iterations_mean": sum(its) / len(its),
            "coupling_iterations_max": max(its),
            "solver_iterations_total": sum(r.solver_iterations for r in recs),
            "seconds_total": sum(r.seconds for r in recs),
            "final_interface_residual_m": recs[-1].change_m,
            "structural_residual_ratio_median": sorted(r.structural_residual_ratio for r in recs)[
                len(recs) // 2
            ],
            **{f"final_{k}": v for k, v in recs[-1].signals.items()},
        }


def coupled_rollout(
    problem: Problem,
    stepper: Stepper,
    *,
    live: dict[str, Any],
    two_way: bool = True,
    max_coupling: int = 30,
    tol: float = 1e-4,
    omega: float = 0.7,
    aitken: bool = False,
    steps: int | None = None,
    dtype: torch.dtype | None = None,
) -> CoupledResult:
    """Run a quasi-static problem whose pressure load reads ``live["load_shape"]``.

    ``live`` is the mutable dict the problem's controls return (scenarios expose it as
    ``problem.meta["live_controls"]``). ``dtype`` sets the precision of the coupled state
    (``torch.float64`` with the reference stepper).
    """
    if not problem.quasi_static:
        raise ValueError("coupled_rollout supports quasi-static problems")
    state = problem.initial()
    if dtype is not None:
        v = None if state.v is None else state.v.to(dtype)
        state = State(state.x.to(dtype), v, state.t, state.index)
    rest = state.x.clone()
    out = CoupledResult([state.x.detach().cpu()], [])
    for k in range(problem.steps if steps is None else steps):
        t0 = time.perf_counter()
        shape = rest.clone() if not two_way else state.x.clone()
        start = state
        used, n, residuals = 0, 0, []
        new_state, report = state, None
        relax, previous_r = omega, None
        for _ in range(max_coupling if two_way else 1):
            n += 1
            live["load_shape"] = shape
            new_state, report = stepper(problem, State(start.x, start.v, state.t, state.index))
            used += report.iterations + report.fallback_iterations
            if not bool(torch.isfinite(new_state.x).all()):
                break
            r = new_state.x.to(shape) - shape
            residuals.append(float(r.norm(dim=-1).max()))
            if not two_way or residuals[-1] < tol:
                break
            if aitken and previous_r is not None:
                dr = (r - previous_r).flatten()
                denom = float(dr @ dr)
                if denom > 0:
                    relax = -relax * float(previous_r.flatten() @ dr) / denom
                    relax = min(max(relax, 0.05), 1.5)
            previous_r = r
            shape = shape + relax * r
            start = State(new_state.x.to(state.x), torch.zeros_like(state.x), state.t, state.index)
            start.memory = new_state.memory
        assert report is not None
        state = State(
            new_state.x.to(state.x), torch.zeros_like(state.x), new_state.t, new_state.index
        )
        live.pop("load_shape", None)
        if problem.diverged(state.x):
            out.diverged = True
            break
        live["load_shape"] = shape  # report the load the structure was solved for
        last = Step(state, state.x, problem.dt, state.t)
        signals = problem.signals(state.x, last)
        live.pop("load_shape", None)
        out.positions.append(state.x.detach().cpu())
        out.steps.append(
            CouplingStep(k + 1, n, residuals, used, report.ratio, time.perf_counter() - t0, signals)
        )
    return out
