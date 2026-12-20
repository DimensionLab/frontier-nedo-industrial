# SPDX-License-Identifier: Apache-2.0
"""Magnetic and electro-magnetic energy terms for the learned solver.

Model assumptions, shared by every term here:

- No magnetic field is solved. Fields are either prescribed (a uniform applied field ``B``
  in tesla, read from the control ``field_B``) or produced by point dipoles and line
  currents through closed-form expressions in free space (relative permeability 1).
- Magnetisation is rigidly attached to the material (hard-magnetic: NdFeB particles in an
  elastomer, permanent magnets). It rotates with the material and does not change its
  magnitude under load or field. Demagnetisation and induced magnetisation are ignored.
- Currents are given (control ``current/<name>`` in ampere); they do not depend on the
  motion (no back-EMF, no eddy currents). Energies are magnetic co-energies at fixed current,
  so ``-grad E`` is the Lorentz or Ampère force.
- Soft-iron relay magnetics use a lumped reluctance model of one air gap.

Every term is written in PyTorch so its gradient, which the learned solver reads, comes from
autograd. ``MU0`` is the vacuum permeability in H/m.
"""

from __future__ import annotations

import math

import torch
from frontier_nedo.energy import StepContext, _per_vertex
from frontier_nedo.mesh import Scene

MU0 = 4e-7 * math.pi  # H/m


def _vector(value: torch.Tensor | float | list[float], like: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(value, dtype=like.dtype, device=like.device).reshape(3)


def applied_field(
    ctx: StepContext, like: torch.Tensor, default: torch.Tensor | None
) -> torch.Tensor:
    """The uniform applied field (T) from control ``field_B``, else ``default``, else zero."""
    value = ctx.controls.get("field_B", default)
    if value is None:
        return like.new_zeros(3)
    return _vector(value, like)


def polar_rotation(f: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    """Rotation of the polar decomposition ``F = R U`` (batched 3x3), by Higham's iteration.

    ``R <- (R + R^-T) / 2`` converges quadratically for ``det F > 0``. Unlike an SVD, its
    autograd gradient is finite when singular values coincide, as they do at rest.
    """
    r = f
    for _ in range(iterations):
        r = 0.5 * (r + torch.linalg.inv(r).transpose(-1, -2))
    return r


def _inverse_3x3(f: torch.Tensor) -> torch.Tensor:
    """Inverse of one 3x3 matrix by cofactors (twice differentiable under ``torch.func``)."""
    c00 = f[1, 1] * f[2, 2] - f[1, 2] * f[2, 1]
    c01 = f[1, 2] * f[2, 0] - f[1, 0] * f[2, 2]
    c02 = f[1, 0] * f[2, 1] - f[1, 1] * f[2, 0]
    det = f[0, 0] * c00 + f[0, 1] * c01 + f[0, 2] * c02
    adj = torch.stack(
        (
            torch.stack(
                (c00, f[0, 2] * f[2, 1] - f[0, 1] * f[2, 2], f[0, 1] * f[1, 2] - f[0, 2] * f[1, 1])
            ),
            torch.stack(
                (c01, f[0, 0] * f[2, 2] - f[0, 2] * f[2, 0], f[0, 2] * f[1, 0] - f[0, 0] * f[1, 2])
            ),
            torch.stack(
                (c02, f[0, 1] * f[2, 0] - f[0, 0] * f[2, 1], f[0, 0] * f[1, 1] - f[0, 1] * f[1, 0])
            ),
        )
    )
    return adj / det


def _polar_rotation_3x3(f: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    r = f
    for _ in range(iterations):
        r = 0.5 * (r + _inverse_3x3(r).T)
    return r


class SolidDipoles:
    """Hard-magnetic solid in a uniform applied field.

    Each tetrahedron carries a remanent magnetisation ``magnetisation`` (T, 3) in A/m in the
    rest frame. Its moment in the deformed state is ``V_e R(F_e) M_e`` (``kinematics=
    'rotation'``) or ``V_e F_e M_e`` (``'affine'``, the model of Zhao et al. 2019, JMPS 124,
    244). The energy is ``E = -sum_e m_e . B``. A uniform field gives torques and no net
    force. ``field`` (3,) is the default field if the control ``field_B`` is absent.
    """

    name = "magnetic"

    def __init__(
        self,
        scene: Scene,
        tets: torch.Tensor,
        magnetisation: torch.Tensor,
        *,
        kinematics: str = "rotation",
        field: torch.Tensor | None = None,
    ) -> None:
        if kinematics not in ("rotation", "affine"):
            raise ValueError(f"unknown kinematics {kinematics!r}")
        rest = scene.rest
        c = rest[tets]
        dm = (c[:, 1:] - c[:, :1]).transpose(1, 2)
        self.volume = torch.linalg.det(dm.double()).to(rest.dtype) / 6.0
        self.dm_inv = torch.linalg.inv(dm.double()).to(rest.dtype)
        self.tets, self.scene, self.kinematics = tets, scene, kinematics
        m = magnetisation.to(rest)
        self.magnetisation = m.expand(tets.shape[0], 3) if m.ndim == 1 else m
        self.field = field

    def moments(self, x: torch.Tensor) -> torch.Tensor:
        """Current dipole moments per tetrahedron (A m^2)."""
        c = x[self.tets]
        f = (c[:, 1:] - c[:, :1]).transpose(1, 2) @ self.dm_inv.to(x.dtype)
        t = polar_rotation(f) if self.kinematics == "rotation" else f
        m0 = self.volume.to(x.dtype)[:, None] * self.magnetisation.to(x.dtype)
        # elementwise mat-vec: a batched (3x3)(3x1) product's backward is an outer-product
        # bmm, which some PyTorch builds send to a Triton kernel that needs a C compiler
        return (t * m0[:, None, :]).sum(-1)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        b = applied_field(ctx, x, self.field)
        return -(self.moments(x) @ b).sum()

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        b = applied_field(ctx, x, self.field)
        density = -(self.moments(x) @ b) / self.volume.to(x.dtype)
        return {"magnetic_energy_density": _per_vertex(self.scene, self.tets, density)}

    def element_hessians(
        self, x: torch.Tensor, ctx: StepContext
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-tetrahedron second derivatives (T, 12, 12) of the energy, for Newton."""
        from torch.func import hessian, vmap

        b = applied_field(ctx, x, self.field).double()
        rotation = self.kinematics == "rotation"

        def energy(xe: torch.Tensor, dm_inv: torch.Tensor, m0: torch.Tensor) -> torch.Tensor:
            f = (xe[1:] - xe[:1]).T @ dm_inv
            t = _polar_rotation_3x3(f) if rotation else f
            return -((t * m0[None, :]).sum(-1) * b).sum()

        m0 = self.volume.double()[:, None] * self.magnetisation.double()
        h = vmap(hessian(energy))(x[self.tets].double(), self.dm_inv.double(), m0)
        return self.tets, h.reshape(-1, 12, 12)


class RodDipoles:
    """Magnetised rod segments: each carries a moment along its current unit tangent.

    ``moment_per_length`` (A m) is ``M A`` (remanent magnetisation times cross-section),
    positive when the moment points from the first to the second vertex of the segment.
    The moment keeps its rest magnitude (rigid magnetisation, segments do not stretch it).
    ``E = -sum_s m_s . B``; with ``interaction=True`` the pairwise dipole-dipole energy
    between segments that share no vertex is added (see :func:`dipole_pair_energy`).
    """

    name = "magnetic"

    def __init__(
        self,
        scene: Scene,
        segments: torch.Tensor,
        moment_per_length: torch.Tensor | float,
        *,
        field: torch.Tensor | None = None,
        interaction: bool = False,
        core_radius: float = 0.0,
    ) -> None:
        rest = scene.rest
        self.segments, self.scene, self.field = segments, scene, field
        self.length0 = (rest[segments[:, 1]] - rest[segments[:, 0]]).norm(dim=-1)
        mpl = torch.as_tensor(moment_per_length, dtype=rest.dtype, device=rest.device)
        self.magnitude = mpl.expand(segments.shape[0]) * self.length0  # A m^2
        self.interaction, self.core_radius = interaction, core_radius
        if interaction:
            s = segments
            share = (s[:, None, :, None] == s[None, :, None, :]).any(-1).any(-1)
            upper = torch.triu(torch.ones_like(share), diagonal=1)
            self.pairs = torch.nonzero(upper & ~share).T  # (2, P)

    def moments(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Moments (S, 3) in A m^2 and their positions (segment midpoints)."""
        a, b = x[self.segments[:, 0]], x[self.segments[:, 1]]
        t = (b - a) / (b - a).norm(dim=-1, keepdim=True).clamp_min(1e-20)
        return self.magnitude.to(x.dtype)[:, None] * t, 0.5 * (a + b)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        m, p = self.moments(x)
        e = -(m @ applied_field(ctx, x, self.field)).sum()
        if self.interaction and self.pairs.numel():
            i, j = self.pairs
            e = e + dipole_pair_energy(m[i], m[j], p[j] - p[i], self.core_radius).sum()
        return e


def dipole_pair_energy(
    m1: torch.Tensor, m2: torch.Tensor, r: torch.Tensor, core: float = 0.0
) -> torch.Tensor:
    """``mu0/(4 pi |r|^3) [m1.m2 - 3 (m1.r^)(m2.r^)]`` for point dipoles ``r`` apart (J).

    ``core`` (m) softens the singularity: ``|r|`` is replaced by ``sqrt(|r|^2 + core^2)``,
    which models dipoles spread over a finite volume and keeps the gradient finite.
    """
    d2 = r.square().sum(-1) + core * core
    d = d2.sqrt()
    rh = r / d[..., None]
    return (
        MU0
        / (4 * math.pi * d**3)
        * ((m1 * m2).sum(-1) - 3.0 * (m1 * rh).sum(-1) * (m2 * rh).sum(-1))
    )


class FixedDipoleField:
    """Moving dipoles in the field of fixed dipoles (an electromagnet core, a magnet stack).

    ``vertices`` (K,) carry moments ``moments`` (K, 3) A m^2 that rotate with nothing (a
    ball, a small magnet whose orientation is held). Sources sit at ``sources`` (Q, 3) with
    moments ``source_moments`` (Q, 3) scaled by the control ``source_scale`` (for example a
    coil current ramp). ``E = sum_k sum_q U(m_k, m_q, x_k - s_q)``.
    """

    name = "magnetic"

    def __init__(
        self,
        vertices: torch.Tensor,
        moments: torch.Tensor,
        sources: torch.Tensor,
        source_moments: torch.Tensor,
        core_radius: float = 0.0,
    ) -> None:
        self.vertices, self.moments = vertices, moments
        self.sources, self.source_moments, self.core = sources, source_moments, core_radius

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        scale = float(ctx.controls.get("source_scale", 1.0))  # type: ignore[arg-type]
        p = x[self.vertices][:, None, :]
        s = self.sources.to(x)[None]
        m1 = self.moments.to(x)[:, None, :].expand(-1, s.shape[1], -1)
        m2 = scale * self.source_moments.to(x)[None].expand(p.shape[0], -1, -1)
        return dipole_pair_energy(m1, m2, p - s, self.core).sum()


def _current(ctx: StepContext, name: str, default: float) -> float:
    return float(ctx.controls.get(f"current/{name}", default))  # type: ignore[arg-type]


class LorentzUniformField:
    """A current-carrying rod (busbar, conductor) in a uniform applied field.

    The current ``I`` (A, control ``current/<conductor>``) flows from the first to the last
    vertex of the polyline ``chain`` (ordered vertex indices). The co-energy at fixed
    current is ``E = -I B . A`` with ``A = 1/2 sum_i x_i x x_{i+1}`` the vector area swept
    with respect to the origin. Its negative gradient is the lumped Lorentz force
    ``I (x_{i+1} - x_{i-1})/2 x B`` on every interior vertex; the end vertices must be held
    (the circuit closes through fixed leads), otherwise the force depends on the origin.
    """

    name = "lorentz"

    def __init__(
        self,
        chain: torch.Tensor,
        conductor: str,
        *,
        current: float = 0.0,
        field: torch.Tensor | None = None,
    ) -> None:
        self.chain, self.conductor, self.current, self.field = chain, conductor, current, field

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        i = _current(ctx, self.conductor, self.current)
        b = applied_field(ctx, x, self.field)
        p = x[self.chain]
        area = 0.5 * torch.linalg.cross(p[:-1], p[1:]).sum(0)
        return -i * (area @ b)


class ConductorPairForce:
    """Ampère force between two current-carrying polylines (parallel busbars).

    Mutual inductance by Neumann's formula over segment midpoints,
    ``M = mu0/(4 pi) sum_i sum_j (dl_i . dl_j) / sqrt(|r_ij|^2 + a^2)`` with ``a`` the
    conductor's equivalent radius (``core_radius``, m). At fixed currents the co-energy is
    ``E = -I_1 I_2 M``: parallel currents in the same direction attract. For two long
    straight conductors ``d`` apart the force per length tends to ``mu0 I1 I2 / (2 pi d)``
    (IEC 60865-1 uses the same expression for the short-circuit peak force).
    Self-forces of each conductor are not modelled.
    """

    name = "ampere"

    def __init__(
        self,
        chain_a: torch.Tensor,
        chain_b: torch.Tensor,
        conductors: tuple[str, str],
        *,
        currents: tuple[float, float] = (0.0, 0.0),
        core_radius: float = 0.0,
    ) -> None:
        self.a, self.b, self.names, self.currents = chain_a, chain_b, conductors, currents
        self.core = core_radius

    def mutual_inductance(self, x: torch.Tensor) -> torch.Tensor:
        pa, pb = x[self.a], x[self.b]
        dla, dlb = pa[1:] - pa[:-1], pb[1:] - pb[:-1]
        ma, mb = 0.5 * (pa[1:] + pa[:-1]), 0.5 * (pb[1:] + pb[:-1])
        r = (ma[:, None] - mb[None]).square().sum(-1) + self.core**2
        return MU0 / (4 * math.pi) * ((dla @ dlb.T) / r.sqrt()).sum()

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        i1 = _current(ctx, self.names[0], self.currents[0])
        i2 = _current(ctx, self.names[1], self.currents[1])
        return -i1 * i2 * self.mutual_inductance(x)


class GapReluctance:
    """Electromagnet pulling a soft-iron armature across one air gap (relay, contactor).

    Lumped magnetic circuit: coil of ``turns`` N with current ``I`` (control
    ``current/<coil>``), pole face of area ``pole_area`` (m^2) at the plane through
    ``pole_point`` with unit normal ``pole_normal`` pointing toward the armature. The gap
    ``g`` is the mean signed distance of the ``armature`` vertices to that plane. The
    inductance is ``L(g) = N^2 mu0 A / (2 (g + g_iron))``: two gaps in series (pole and
    return path), ``g_iron`` (m) the iron path's reluctance expressed as an equivalent gap
    (iron length / relative permeability). At fixed current ``E = -1/2 L(g) I^2`` and the
    pull is ``N^2 I^2 mu0 A / (4 (g + g_iron)^2)``, the classical result for a clapper
    armature (Roters, Electromagnetic Devices, 1941). Fringing and saturation are ignored,
    so the force is too large at small gaps; ``g`` is floored at zero.
    """

    name = "reluctance"

    def __init__(
        self,
        armature: torch.Tensor,
        pole_point: torch.Tensor,
        pole_normal: torch.Tensor,
        *,
        coil: str,
        turns: float,
        pole_area: float,
        iron_gap: float,
        current: float = 0.0,
    ) -> None:
        self.armature, self.coil, self.current = armature, coil, current
        self.point = pole_point
        self.normal = torch.nn.functional.normalize(pole_normal, dim=0)
        self.turns, self.area, self.iron_gap = turns, pole_area, iron_gap

    def gap(self, x: torch.Tensor) -> torch.Tensor:
        d = ((x[self.armature] - self.point.to(x)) * self.normal.to(x)).sum(-1)
        return d.mean()

    def inductance(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gap(x).clamp_min(0.0)
        return self.turns**2 * MU0 * self.area / (2.0 * (g + self.iron_gap))

    def force(self, x: torch.Tensor, ctx: StepContext) -> float:
        """Magnetic pull on the armature (N), for reports."""
        i = _current(ctx, self.coil, self.current)
        g = float(self.gap(x).clamp_min(0.0))
        return self.turns**2 * i**2 * MU0 * self.area / (4.0 * (g + self.iron_gap) ** 2)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        i = _current(ctx, self.coil, self.current)
        return -0.5 * self.inductance(x) * i * i
