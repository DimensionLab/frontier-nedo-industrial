# SPDX-License-Identifier: Apache-2.0
"""Brittle fracture as element erosion: a tetrahedron that fails stops carrying load.

Between time steps every intact tetrahedron whose largest principal Cauchy stress exceeds the
tensile strength is marked failed for good, and its stiffness is multiplied by a small
residual factor (``SolidHyperelastic.scale``). Fragments are the groups of intact
tetrahedra connected through shared faces. This is the element-deletion approach of
explicit crash codes (erosion on a principal-stress criterion); a crack is one element wide,
its path follows the mesh, and the failed elements keep their mass.

The failure update runs when the term first sees a new start-of-step state ``ctx.x_prev``,
so it needs no hook in the time stepper and every solver of one step (learned, L-BFGS, the
converged reference) sees the same failed elements. Put :class:`TetErosion` before the
solid in the problem's term list, so the solid's first evaluation of a step already uses the
updated stiffness.
"""

from __future__ import annotations

import torch
from frontier_nedo.energy import SolidHyperelastic, StepContext
from frontier_nedo.mesh import Scene


def tet_face_neighbours(tets: torch.Tensor) -> torch.Tensor:
    """``(F, 2)`` pairs of tetrahedra that share a face."""
    local = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], device=tets.device)
    key = tets[:, local].sort(-1).values.reshape(-1, 3)
    _, inverse, counts = key.unique(dim=0, return_inverse=True, return_counts=True)
    shared = torch.nonzero(counts[inverse] == 2).flatten()
    shared = shared[torch.argsort(inverse[shared], stable=True)]
    return torch.stack((shared[0::2] // 4, shared[1::2] // 4), -1)


def components(count: int, pairs: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Connected-component label (0..C-1) of every active item; -1 for inactive items."""
    label = torch.arange(count, device=active.device)
    keep = active[pairs[:, 0]] & active[pairs[:, 1]]
    p = pairs[keep]
    if p.numel():
        for _ in range(count):
            low = torch.minimum(label[p[:, 0]], label[p[:, 1]])
            new = label.clone()
            new.scatter_reduce_(0, p[:, 0], low, "amin")
            new.scatter_reduce_(0, p[:, 1], low, "amin")
            new = new[new]  # pointer jumping
            if torch.equal(new, label):
                break
            label = new
    out = torch.full_like(label, -1)
    if bool(active.any()):
        _, compact = label[active].unique(return_inverse=True)
        out[active] = compact
    return out


def largest_eigenvalue(m: torch.Tensor) -> torch.Tensor:
    """Largest eigenvalue of each symmetric ``(..., 3, 3)`` matrix (float64).

    Non-finite entries count as zero and the matrix is symmetrised and promoted to float64,
    so a degenerate element cannot stop the batched solver (on CUDA it raises instead of
    returning NaN)."""
    m = torch.nan_to_num(m.detach().double(), nan=0.0, posinf=0.0, neginf=0.0)
    m = 0.5 * (m + m.transpose(-1, -2))
    return torch.linalg.eigvalsh(m).amax(-1)


def cauchy_stress(solid: SolidHyperelastic, x: torch.Tensor) -> torch.Tensor:
    """Cauchy stress per tet ``(T, 3, 3)`` (Pa) of an intact stable Neo-Hookean solid."""
    with torch.enable_grad():
        f = solid.deformation(x.detach()).requires_grad_(True)
        j = torch.linalg.det(f)
        alpha = 1.0 + solid.mu / solid.lam
        psi = 0.5 * solid.mu * (f.square().sum((-1, -2)) - 3.0)
        psi = psi + 0.5 * solid.lam * (j - alpha).square()
        (p,) = torch.autograd.grad(psi.sum(), f)
    return p @ f.detach().transpose(1, 2) / j.detach().abs().clamp_min(1e-9)[:, None, None]


class TetErosion:
    """Fails tetrahedra whose largest principal stress exceeds ``strength`` (Pa).

    ``residual`` is the stiffness factor left in a failed element (1e-6 keeps it from
    inverting without carrying load). The term adds no energy of its own.
    """

    name = "erosion"

    def __init__(self, solid: SolidHyperelastic, *, strength: float, residual: float = 1e-6):
        self.solid, self.strength, self.residual = solid, strength, residual
        t = solid.tets.shape[0]
        self.failed = torch.zeros(t, dtype=torch.bool, device=solid.tets.device)
        self.neighbours = tet_face_neighbours(solid.tets)
        self.initiation: float | None = None
        self.peak_stress = 0.0
        self.base_scale = solid.scale.clone()
        self._seen: torch.Tensor | None = None

    def principal(self, x: torch.Tensor) -> torch.Tensor:
        """Largest principal stress per tet (Pa), as if the tet were intact."""
        return largest_eigenvalue(cauchy_stress(self.solid, x)).to(x.dtype)

    def update(self, ctx: StepContext) -> None:
        x = ctx.x_prev.detach()
        seen = self._seen
        same = seen is not None and seen.shape == x.shape and seen.dtype == x.dtype
        if same and seen is not None and torch.equal(seen, x):
            return
        self._seen = x.clone()
        s1 = self.principal(x)
        intact = ~self.failed
        if bool(intact.any()):
            self.peak_stress = max(self.peak_stress, float(s1[intact].max()))
        new = intact & (s1 > self.strength)
        if bool(new.any()):
            self.failed = self.failed | new
            factor = torch.where(self.failed, self.residual, 1.0).to(self.base_scale.dtype)
            self.solid.scale = self.base_scale * factor  # a new tensor, never in place
            if self.initiation is None:
                self.initiation = ctx.t - ctx.h

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        self.update(ctx)
        return x.new_zeros(())

    def fragments(self) -> tuple[torch.Tensor, int]:
        """Fragment label per tet (-1 for failed tets) and the number of fragments."""
        label = components(self.solid.tets.shape[0], self.neighbours, ~self.failed)
        return label, int(label.max()) + 1 if bool((label >= 0).any()) else 0


class FractureOutputs:
    """Fracture results as fields and signals.

    Fields on the part's vertices: ``max_principal_stress_mpa`` (largest over the vertex's
    tets), ``damage`` (fraction of the vertex's tets that failed), ``fragment`` (label of a
    fragment the vertex belongs to, -1 when all its tets failed). Signals: ``fragments``,
    ``fragments_over_1pct`` (by volume), ``largest_fragment_pct``, ``failed_elements``,
    ``crack_initiation_ms`` (-1 before the first failure), ``peak_stress_mpa`` (largest
    principal stress of an intact element at any start-of-step state so far),
    ``max_principal_stress_mpa`` (now, intact elements).
    """

    name = "fracture_outputs"

    def __init__(self, scene: Scene, erosion: TetErosion) -> None:
        self.scene, self.e = scene, erosion
        tets = erosion.solid.tets
        n = scene.vertex_count
        self.part = torch.zeros(n, dtype=torch.bool, device=tets.device)
        self.part[tets.unique()] = True
        self.tet_count = torch.zeros(n, device=tets.device).index_add_(
            0, tets.reshape(-1), torch.ones(tets.numel(), device=tets.device)
        )

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return x.new_zeros(())

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        self.e.update(ctx)
        tets = self.e.solid.tets
        n = self.scene.vertex_count
        s1 = torch.where(self.e.failed, 0.0, self.e.principal(x)).to(x.dtype) * 1e-6
        stress = x.new_zeros(n).index_reduce_(
            0, tets.reshape(-1), s1.repeat_interleave(4), "amax", include_self=False
        )
        failed = x.new_zeros(n).index_add_(
            0, tets.reshape(-1), self.e.failed.to(x.dtype).repeat_interleave(4)
        )
        label, _ = self.e.fragments()
        fragment = x.new_full((n,), -1.0).index_reduce_(
            0, tets.reshape(-1), label.to(x.dtype).repeat_interleave(4), "amax", include_self=True
        )
        return {
            "max_principal_stress_mpa": torch.where(self.part, stress, x.new_zeros(n)),
            "damage": failed / self.tet_count.to(x.dtype).clamp_min(1),
            "fragment": fragment,
        }

    def signals(self, x: torch.Tensor, ctx: StepContext) -> dict[str, float]:
        self.e.update(ctx)
        label, count = self.e.fragments()
        vol = self.e.solid.volume.abs()
        intact = label >= 0
        sizes = torch.zeros(max(count, 1), dtype=vol.dtype, device=vol.device)
        sizes = sizes.index_add_(0, label[intact], vol[intact])
        frac = sizes / vol.sum()
        s1 = self.e.principal(x)[~self.e.failed]
        return {
            "fragments": float(count),
            "fragments_over_1pct": float((frac > 0.01).sum()),
            "largest_fragment_pct": 100.0 * float(frac.max()),
            "failed_elements": float(self.e.failed.sum()),
            "crack_initiation_ms": -1.0 if self.e.initiation is None else 1e3 * self.e.initiation,
            "peak_stress_mpa": 1e-6 * self.e.peak_stress,
            "max_principal_stress_mpa": 1e-6 * float(s1.max()) if s1.numel() else 0.0,
        }
