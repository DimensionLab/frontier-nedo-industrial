# SPDX-License-Identifier: Apache-2.0
"""SIMP topology optimisation around an equilibrium solve: learned solver or float64 Newton.

The design variables are voxel densities ``rho_v`` in ``[rho_min, 1]``; each voxel is a cube
split into six tetrahedra that share its density. Stiffness follows modified SIMP,
``E(rho) = E0 (e_min + (1 - e_min) rho^p)`` with ``p = 3`` (Bendsoe and Sigmund 2003,
*Topology Optimization*, ch. 1; Sigmund 2007 for the ``e_min`` floor). The solid is the
stable Neo-Hookean material of :class:`SolidHyperelastic`; at the small strains of a stiff
part (1e-3) it matches linear elasticity, so compliance and its sensitivity use the linear
expressions:

    C = f . u,    dC/drho_v = -p rho_v^(p-1) (1 - e_min) sum_{e in v} 2 V_e psi0_e(u)

with ``psi0_e`` the strain energy density of element ``e`` at unit density. Sensitivities
are filtered (Sigmund 1997 mesh-independency filter, radius ``r_min``) and densities are
updated with the optimality-criteria rule (Andreassen et al. 2011, the "88-line" code).

The equilibrium is either the learned solver (quasi-static steps warm-started from the
previous design's displacement) or :func:`newton_equilibrium`, a float64 Newton method with
exact element tangents from autograd and a sparse direct solve.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from frontier.solvers import Solver, State, solve
from frontier_nedo import Problem
from frontier_nedo.energy import PointLoads, SolidHyperelastic, StepContext
from frontier_nedo.newton import element_tangents


def simp_scale(rho: torch.Tensor, penal: float, e_min: float) -> torch.Tensor:
    return e_min + (1.0 - e_min) * rho.clamp(0.0, 1.0) ** penal


def static_context(problem: Problem, x: torch.Tensor, t: float) -> StepContext:
    controls = problem.control_values(t, t)
    return StepContext(x, torch.zeros_like(x), x, problem.dt, t, controls)


def static_potential(problem: Problem, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    """Elastic energy plus load potential, without the inertia of the time step."""
    total = x.new_zeros(())
    for term in problem.terms:
        total = total + term.energy(x, ctx)
    return total


def static_gradient(problem: Problem, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    with torch.enable_grad():
        xr = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(static_potential(problem, xr, ctx), xr)
    return g.masked_fill(problem.scene.pinned[:, None], 0.0)


def applied_forces(problem: Problem, ctx: StepContext) -> torch.Tensor:
    """External vertex forces (N, 3) of every :class:`PointLoads` term."""
    f = problem.scene.rest.new_zeros(problem.scene.rest.shape)
    for term in problem.terms:
        if isinstance(term, PointLoads):
            force = ctx.controls.get("loads", term.force)
            assert isinstance(force, torch.Tensor)
            f = f.to(force.dtype)
            f.index_add_(0, term.vertices, force.to(f))
    return f


def _solid_terms(problem: Problem) -> list[SolidHyperelastic]:
    solids = [t for t in problem.terms if isinstance(t, SolidHyperelastic)]
    others = [t for t in problem.terms if not isinstance(t, SolidHyperelastic | PointLoads)]
    if others:
        names = ", ".join(t.name for t in others)
        raise ValueError(f"Newton reference supports solids and point loads only, not {names}")
    if any(s.model != "neo_hookean" for s in solids):
        raise ValueError("Newton reference supports the Neo-Hookean solid only")
    return solids


@dataclass
class NewtonReport:
    iterations: int
    residual: float  # ||r|| / ||f|| over free vertices
    seconds: float
    history: list[float] = field(default_factory=list)


def newton_equilibrium(
    problem: Problem,
    x0: torch.Tensor,
    t: float,
    *,
    tol: float = 1e-10,
    max_iter: int = 25,
) -> tuple[torch.Tensor, NewtonReport]:
    """Static equilibrium in float64 by Newton's method with a sparse direct solve."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    t0 = time.perf_counter()
    solids = _solid_terms(problem)
    x = x0.detach().double().clone()
    pinned = problem.scene.pinned
    if problem.pinned_targets is not None and pinned.any():
        x[pinned] = problem.pinned_targets(t).double()
    ctx = static_context(problem, x, t)
    n = x.shape[0]
    free = (~pinned).repeat_interleave(3).cpu().numpy()
    f_norm = float(applied_forces(problem, ctx).double().norm().clamp_min(1e-30))
    history: list[float] = []
    it = 0
    for it in range(max_iter + 1):
        g = static_gradient(problem, x, ctx).double()
        res = float(g.norm()) / f_norm
        history.append(res)
        if res < tol or it == max_iter:
            break
        rows, cols, vals = [], [], []
        for s in solids:
            k = element_tangents(s, x).cpu().numpy()
            dof = (s.tets[:, :, None] * 3 + torch.arange(3, device=s.tets.device)).reshape(-1, 12)
            dof = dof.cpu().numpy()
            rows.append(np.repeat(dof, 12, axis=1).ravel())
            cols.append(np.tile(dof, (1, 12)).ravel())
            vals.append(k.ravel())
        kmat = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(3 * n, 3 * n),
        )
        kff = sp.csc_matrix(kmat[free][:, free])
        rhs = -g.reshape(-1).cpu().numpy()[free]
        du = np.zeros(3 * n)
        du[free] = np.asarray(spla.spsolve(kff, rhs))
        step = torch.from_numpy(du).reshape(n, 3).to(x)
        # backtracking on the potential keeps Newton safe far from equilibrium
        e0 = float(static_potential(problem, x, ctx))
        alpha = 1.0
        while alpha > 1e-4:
            trial = x + alpha * step
            if float(static_potential(problem, trial, ctx)) <= e0 + 1e-12 * abs(e0):
                break
            alpha *= 0.5
        x = x + alpha * step
    return x, NewtonReport(it, history[-1], time.perf_counter() - t0, history)


def compliance(problem: Problem, x: torch.Tensor, t: float) -> float:
    """``f . u`` in joule (N m) with ``u = x - rest``."""
    ctx = static_context(problem, x, t)
    f = applied_forces(problem, ctx).double()
    return float((f * (x.double() - problem.scene.rest.double())).sum())


def element_energy0(solid: SolidHyperelastic, x: torch.Tensor) -> torch.Tensor:
    """``2 V_e psi0_e``: twice the strain energy of each element at unit density (J).

    The stable Neo-Hookean density is not zero at rest (``mu^2 / (2 lam)``); that constant
    is removed so only the strain energy enters the sensitivity.
    """
    with torch.no_grad():
        dens = solid.density(x.to(solid.volume.dtype))
        rest = solid.density(solid.scene.rest.to(dens))
        psi0 = (dens - rest) / solid.scale.to(dens).clamp_min(1e-30)
        return 2.0 * solid.volume.to(dens) * psi0


@dataclass
class DesignGrid:
    """Voxel layout of a box design domain meshed by :func:`shapes.box_tets`."""

    cells: tuple[int, int, int]  # cubes along x, y, z
    voxel_of_tet: torch.Tensor  # (T,)
    centres: torch.Tensor  # (V, 3) voxel centres

    @property
    def voxels(self) -> int:
        return int(np.prod(self.cells))

    def filter_matrix(self, r_min: float) -> torch.Tensor:
        d = torch.cdist(self.centres.double(), self.centres.double())
        h = (r_min - d).clamp_min(0.0)
        return h


def design_grid(problem: Problem) -> DesignGrid:
    meta = problem.meta["design"]
    cells = tuple(int(c) for c in meta["cells"])
    n_cubes = cells[0] * cells[1] * cells[2]
    solid = next(t for t in problem.terms if isinstance(t, SolidHyperelastic))
    voxel = torch.arange(solid.tets.shape[0], device=solid.tets.device) % n_cubes
    centres = problem.scene.rest[solid.tets].mean(1)
    vc = centres.new_zeros((n_cubes, 3)).index_add_(0, voxel, centres) / 6.0
    return DesignGrid(cells, voxel, vc)  # type: ignore[arg-type]


def oc_update(
    rho: torch.Tensor,
    dc: torch.Tensor,
    volfrac: float,
    *,
    move: float = 0.2,
    rho_min: float = 1e-3,
) -> torch.Tensor:
    """Optimality criteria with bisection on the volume multiplier (equal voxel volumes)."""
    lo, hi = 1e-9, 1e9
    b = (-dc).clamp_min(1e-30)
    new = rho
    while (hi - lo) / (hi + lo) > 1e-4:
        mid = 0.5 * (lo + hi)
        new = (rho * (b / mid).sqrt()).clamp(rho - move, rho + move).clamp(rho_min, 1.0)
        if float(new.mean()) > volfrac:
            lo = mid
        else:
            hi = mid
    return new


@dataclass
class DesignEvent:
    """A user action during the loop, from ``iteration`` on: a new load ``loads`` (N, 3) in
    newton, and/or new supports ``pinned`` (N,) bool (held at their rest positions)."""

    iteration: int
    loads: torch.Tensor | None = None
    pinned: torch.Tensor | None = None
    label: str = ""


def set_supports(problem: Problem, pinned: torch.Tensor) -> None:
    """Replace the held vertices of a single-body problem (rest positions are kept)."""
    rest = problem.scene.rest
    mask = pinned.to(device=rest.device, dtype=torch.bool)
    problem.scene.pinned = mask
    problem.scene.bodies[0].pinned = mask
    problem.pinned_targets = lambda t: rest[mask]
    for cached in ("_structure", "_nedo_graph"):  # solvers cache which vertices are free
        problem.__dict__.pop(cached, None)


@dataclass
class DesignHistory:
    solver: str
    compliance: list[float] = field(default_factory=list)  # from the solver's displacement
    compliance_check: list[float] = field(default_factory=list)  # Newton on the same design
    volume: list[float] = field(default_factory=list)
    change: list[float] = field(default_factory=list)
    seconds_solve: list[float] = field(default_factory=list)
    seconds_total: list[float] = field(default_factory=list)
    residual: list[float] = field(default_factory=list)  # ||r||/||f|| after the solve
    iterations: list[int] = field(default_factory=list)
    densities: list[np.ndarray] = field(default_factory=list)
    displacements: list[np.ndarray] = field(default_factory=list)
    von_mises: list[np.ndarray] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "solver": self.solver,
            "design_iterations": len(self.compliance),
            "compliance_final_J": self.compliance[-1] if self.compliance else None,
            "compliance_check_final_J": self.compliance_check[-1]
            if self.compliance_check
            else None,
            "volume_final": self.volume[-1] if self.volume else None,
            "ms_per_design_iteration_median": 1000.0 * float(np.median(self.seconds_total)),
            "ms_per_solve_median": 1000.0 * float(np.median(self.seconds_solve)),
            "residual_median": float(np.median(self.residual)),
            "residual_max": float(np.max(self.residual)),
            "events": self.events,
        }


def run_design_loop(
    problem: Problem,
    *,
    solver: str,
    network: Solver | None = None,
    design_iterations: int = 40,
    volfrac: float = 0.4,
    r_min: float | None = None,
    relax_steps: int = 2,
    learned_iterations: int = 20,
    events: list[DesignEvent] | None = None,
    check_every: int = 0,
    keep_every: int = 1,
    load_control: dict[str, Any] | None = None,
) -> DesignHistory:
    """Run ``design_iterations`` OC updates; the equilibrium is ``solver`` 'learned' or 'newton'.

    ``load_control`` is the mutable controls dict the problem reads (scenario
    ``simp_cantilever`` exposes it as ``problem.meta['live_controls']``); events replace its
    ``loads`` entry. With ``check_every`` > 0 a Newton solve on the same design every that
    many iterations records the true compliance next to the solver's estimate.
    """
    meta = problem.meta["design"]
    penal, e_min = float(meta["penal"]), float(meta["e_min"])
    grid = design_grid(problem)
    solid = next(t for t in problem.terms if isinstance(t, SolidHyperelastic))
    h = grid.filter_matrix(r_min if r_min is not None else 1.5 * float(meta["voxel_size"]))
    h = h.to(problem.scene.rest.device)
    hs = h.sum(1)
    rho = torch.full((grid.voxels,), volfrac, dtype=torch.float64, device=h.device)
    controls = load_control if load_control is not None else problem.meta["live_controls"]
    pending = sorted(events or [], key=lambda e: e.iteration)
    hist = DesignHistory(solver)
    x = problem.scene.rest.clone()
    t = 0.0
    learned = None
    state = None
    if solver == "learned":
        if network is None:
            raise ValueError("the learned solver needs a trained Solver")
        learned = network
        state = State(x.clone(), torch.zeros_like(x))
    elif solver != "newton":
        raise ValueError(f"unknown solver {solver!r}")
    for it in range(design_iterations):
        tic = time.perf_counter()
        while pending and pending[0].iteration <= it:
            ev = pending.pop(0)
            if ev.loads is not None:
                controls["loads"] = ev.loads.to(problem.scene.rest)
            if ev.pinned is not None:
                set_supports(problem, ev.pinned)
                x = torch.where(problem.scene.pinned[:, None], problem.scene.rest.to(x), x)
                if learned is not None and state is not None:
                    state = State(x.clone(), torch.zeros_like(x), state.t, state.index)
            hist.events.append({"iteration": it, "label": ev.label})
        solid.scale = simp_scale(rho[grid.voxel_of_tet], penal, e_min).to(problem.scene.rest)
        t += problem.dt
        if learned is not None and state is not None:
            ts = time.perf_counter()
            used = 0
            for _ in range(relax_steps):
                state, rep = solve(learned, problem, state, iterations=learned_iterations)
                used += rep.iterations
            if not bool(torch.isfinite(state.x).all()):
                raise FloatingPointError(f"learned solve diverged at design iteration {it}")
            x = state.x
            solve_s = time.perf_counter() - ts
            iters = used
            ctx = static_context(problem, x, state.t)
            fn = float(applied_forces(problem, ctx).norm().clamp_min(1e-30))
            resid = float(static_gradient(problem, x, ctx).norm()) / fn
            t_now = state.t
        else:
            ts = time.perf_counter()
            x, rep_n = newton_equilibrium(problem, x, t)
            solve_s = time.perf_counter() - ts
            iters, resid, t_now = rep_n.iterations, rep_n.residual, t
        c = compliance(problem, x, t_now)
        dc_t = -penal * (1.0 - e_min) * rho[grid.voxel_of_tet] ** (penal - 1)
        dc_t = dc_t * element_energy0(solid, x).double().to(rho.device)
        dc = rho.new_zeros(grid.voxels).index_add_(0, grid.voxel_of_tet, dc_t)
        dc = (h @ (rho * dc)) / (hs * rho.clamp_min(1e-3))
        new = oc_update(rho, dc, volfrac)
        change = float((new - rho).abs().max())
        rho = new
        hist.compliance.append(c)
        hist.volume.append(float(rho.mean()))
        hist.change.append(change)
        hist.seconds_solve.append(solve_s)
        hist.seconds_total.append(time.perf_counter() - tic)
        hist.residual.append(resid)
        hist.iterations.append(int(iters))
        if check_every and (it % check_every == 0 or it == design_iterations - 1):
            if solver == "newton":
                hist.compliance_check.append(c)
            else:
                xr, _ = newton_equilibrium(problem, x, t_now)
                hist.compliance_check.append(compliance(problem, xr, t_now))
        if it % keep_every == 0 or it == design_iterations - 1:
            hist.densities.append(rho.cpu().numpy().copy())
            hist.displacements.append((x - problem.scene.rest).detach().cpu().numpy().copy())
            hist.von_mises.append(solid.von_mises(x.to(solid.volume.dtype)).detach().cpu().numpy())
    return hist


def final_design_difference(a: np.ndarray, b: np.ndarray, threshold: float = 0.5) -> float:
    """Fraction of voxels on different sides of ``threshold`` in two density fields."""
    return float(((a > threshold) != (b > threshold)).mean())
