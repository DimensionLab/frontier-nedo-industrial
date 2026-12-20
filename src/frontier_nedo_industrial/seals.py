# SPDX-License-Identifier: Apache-2.0
"""Energy terms and outputs for elastomer seals compressed between rigid faces.

The seal material is :class:`~.energy.SolidHyperelastic` with ``model='mooney_rivlin'``. This
module adds the plane-strain ends of an extruded seal section (:class:`AxialHold`), and the
outputs a seal designer reads (:class:`SealOutputs`): compression force per unit length,
contact pressure on every face, contact width, peak strain, and a leak-path indicator.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from frontier_nedo.contact import Obstacle
from frontier_nedo.energy import SolidHyperelastic, StepContext
from frontier_nedo.mesh import Scene


class AxialHold:
    """Keeps one coordinate of chosen vertices at its rest value (a roller support).

    Used for the plane-strain cut ends of a straight seal section (axis x), and for the
    symmetry line of a free O-ring (axis y). ``stiffness`` (N/m per vertex) should exceed
    the element stiffness by about ten.
    """

    name = "axial_hold"

    def __init__(self, vertices: torch.Tensor, rest: torch.Tensor, axis: int, stiffness: float):
        self.vertices, self.axis, self.k = vertices, axis, stiffness
        self.rest = rest[vertices, axis].clone()

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        d = x[self.vertices, self.axis] - self.rest.to(x.dtype)
        return 0.5 * self.k * d.square().sum()


def boundary_vertex_area(scene: Scene) -> torch.Tensor:
    """Surface area (m^2) attributed to each vertex from the boundary triangles."""
    area = scene.rest.new_zeros(scene.vertex_count)
    c = scene.rest[scene.triangles]
    tri = 0.5 * torch.linalg.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]).norm(dim=-1)
    for k in range(3):
        area.index_add_(0, scene.triangles[:, k], tri / 3.0)
    return area


def symmetric_eigenvalue_max(m: torch.Tensor) -> torch.Tensor:
    """Largest eigenvalue of each symmetric ``(..., 3, 3)`` matrix, in closed form
    (trigonometric solution of the characteristic cubic). Elementwise tensor operations
    only, so it exports to ONNX, which has no eigensolver."""
    m = torch.nan_to_num(m.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    m = 0.5 * (m + m.transpose(-1, -2))
    q = m.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0
    b = m - q[..., None, None] * torch.eye(3, dtype=m.dtype, device=m.device)
    p = ((b * b).sum((-2, -1)) / 6.0).sqrt()
    c = b / p.clamp_min(1e-30)[..., None, None]
    det = (
        c[..., 0, 0] * (c[..., 1, 1] * c[..., 2, 2] - c[..., 1, 2] * c[..., 2, 1])
        - c[..., 0, 1] * (c[..., 1, 0] * c[..., 2, 2] - c[..., 1, 2] * c[..., 2, 0])
        + c[..., 0, 2] * (c[..., 1, 0] * c[..., 2, 1] - c[..., 1, 1] * c[..., 2, 0])
    )
    phi = torch.acos((0.5 * det).clamp(-1.0, 1.0)) / 3.0
    return q + 2.0 * p * torch.cos(phi)


def principal_stretch(solid: SolidHyperelastic, x: torch.Tensor) -> torch.Tensor:
    """Largest principal stretch per tet, ``(T,)``."""
    f = solid.deformation(x)
    return symmetric_eigenvalue_max(f.transpose(1, 2) @ f).clamp_min(0).sqrt().to(x.dtype)


class SealOutputs:
    """Seal results as fields and signals.

    ``faces`` maps a face name (``top``, ``bottom``, ``wall_left`` ...) to its obstacle;
    pressure on a face is the penalty contact force on a vertex divided by the vertex's
    surface area. ``sealing_faces`` are the faces the fluid must cross: a leak path exists
    on a face when some axial slice of the seal has no point whose contact pressure exceeds
    the fluid pressure ``p_fluid`` (Pa). The force per length is the force on ``top``
    divided by the section length.
    """

    name = "seal_outputs"

    def __init__(
        self,
        scene: Scene,
        solid: SolidHyperelastic,
        faces: dict[str, Obstacle],
        *,
        contact_radius: float,
        contact_stiffness: float,
        length: float,
        slices: int,
        p_fluid: float,
        sealing_faces: tuple[str, ...] = ("top", "bottom"),
        compression: Callable[[StepContext], torch.Tensor | float] | None = None,
    ) -> None:
        self.scene, self.solid, self.faces = scene, solid, faces
        self.r, self.k, self.length = contact_radius, contact_stiffness, length
        self.p_fluid, self.sealing = p_fluid, sealing_faces
        self.area = boundary_vertex_area(scene)
        surface = torch.zeros(scene.vertex_count, dtype=torch.bool, device=scene.rest.device)
        surface[scene.triangles.unique()] = True
        # pinned vertices are bonded to their support: they carry no contact pressure
        self.surface = surface & ~scene.pinned
        xs = scene.rest[:, 0].contiguous()
        lo, hi = float(xs.min()), float(xs.max())
        edges = torch.linspace(lo, hi, slices + 1, dtype=xs.dtype, device=xs.device)
        self.slice = torch.bucketize(xs, edges[1:-1])
        self.slices = slices
        mid = 0.5 * (lo + hi)
        spacing = (hi - lo) / max(slices, 1)
        self.mid = (xs - mid).abs() <= 0.5 * spacing + 1e-9
        self.compression = compression
        self._key: tuple[int, float, int] | None = None
        self._cached: dict[str, torch.Tensor] = {}

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return x.new_zeros(())

    def pressures(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        """Contact pressure (Pa) per vertex on each face."""
        out = {}
        area = self.area.to(x.dtype).clamp_min(1e-12)
        for name, o in self.faces.items():
            d = o.sdf(x, ctx)
            f = 3.0 * self.k * (self.r - d).clamp_min(0).square()
            out[name] = torch.where(self.surface, f / area, torch.zeros_like(f))
        return out

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        p = self.pressures(x, ctx)
        total = torch.stack(list(p.values())).amax(0)
        stretch = principal_stretch(self.solid, x)
        n = self.scene.vertex_count
        strain = x.new_zeros(n).scatter_reduce_(
            0,
            self.solid.tets.flatten(),
            (stretch - 1.0).repeat_interleave(4),
            "amax",
            include_self=True,
        )
        return {"contact_pressure_mpa": total * 1e-6, "max_principal_strain": strain}

    def signals(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        """The signals as 0-d tensors (no Python numbers, no branch on values), so a deployed
        step computes them in its graph. Cached per state: each signal function asks."""
        key = (id(x), ctx.t, getattr(x, "_version", 0))
        if self._key == key and self._x is x:
            return self._cached
        self._x, self._key, self._cached = x, key, self._signals(x.detach(), ctx)
        return self._cached

    def _signals(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        p = self.pressures(x, ctx)
        area = self.area.to(x.dtype)
        top = p["top"]
        force = (top * area).sum()
        out = {
            "force_n_per_mm": force / (self.length * 1000.0),
            "peak_pressure_mpa": torch.stack(list(p.values())).max() * 1e-6,
            "peak_strain": (principal_stretch(self.solid, x) - 1.0).max(),
        }
        y = x[:, 1]
        touching = self.mid & (top > 0.01 * top.max().clamp_min(1e-30))
        inf = torch.full_like(y, float("inf"))
        width = torch.where(touching, y, -inf).max() - torch.where(touching, y, inf).min()
        out["contact_width_mm"] = torch.where(
            touching.sum() > 1, 1000.0 * width, torch.zeros_like(width)
        )
        margins = []
        for name in self.sealing:
            per_slice = x.new_zeros(self.slices).scatter_reduce_(
                0, self.slice, p[name], "amax", include_self=True
            )
            margins.append(per_slice.min() / self.p_fluid)
        margin = torch.stack(margins).min()
        out["leak_margin"] = margin
        out["leak_path"] = (margin < 1.0).to(x.dtype)
        if self.compression is not None:
            out["compression_pct"] = 100.0 * torch.as_tensor(
                self.compression(ctx), dtype=x.dtype, device=x.device
            )
        return out


def plate(name: str, z: float, facing_down: bool, device: torch.device) -> Obstacle:
    """A rigid plate face at height ``z``; ``facing_down`` for a plate above the seal."""
    n = -1.0 if facing_down else 1.0
    return Obstacle(
        name,
        "plane",
        {
            "point": torch.tensor([0.0, 0.0, z], device=device),
            "normal": torch.tensor([0.0, 0.0, n], device=device),
        },
    )


def wall(name: str, y: float, side: float, size: float, device: torch.device) -> Obstacle:
    """A groove side wall at ``y``; the wall material lies on ``side`` (-1 or +1) of it."""
    half = torch.tensor([size, size, size], device=device)
    center = torch.tensor([0.0, y + side * size, 0.0], device=device)
    return Obstacle(name, "box", {"center": center, "half": half})
