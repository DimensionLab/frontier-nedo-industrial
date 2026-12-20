# SPDX-License-Identifier: Apache-2.0
"""Energy terms and outputs for forming woven and unidirectional composite reinforcements.

Draping a dry fabric or a prepreg ply over a tool is a quasi-static membrane problem with
three features a plain cloth model lacks:

- fibre directions fixed in the material, the same across the whole blank
  (:class:`WovenFabric`, a per-triangle version of :class:`~.energy.FabricAnisotropic`);
- a blank holder that clamps the blank edge against the die with a set pressure and lets it
  slide in with Coulomb friction (:class:`BlankHolder`);
- outputs a forming engineer reads: shear angle, fibre strain, wrinkles, bridging and draw-in
  (:func:`drape_outputs`).
"""

from __future__ import annotations

import math

import torch
from frontier_nedo.contact import Obstacle, frictional, smooth_norm
from frontier_nedo.energy import FabricAnisotropic, HingeBending, MembraneNeoHookean, StepContext
from frontier_nedo.mesh import Scene


class WovenFabric(FabricAnisotropic):
    """Fabric whose warp and weft follow fixed global directions on a flat blank.

    ``warp`` and ``weft`` are 3D directions in the blank's rest plane. Each triangle gets the
    in-plane components of both in its own rest frame, so the fibres are continuous across
    the mesh whatever the triangle vertex order. Stiffness parameters are as in
    :class:`~.energy.FabricAnisotropic` (N/m; ``lock_angle`` in radians).
    """

    def __init__(
        self,
        membrane: MembraneNeoHookean,
        warp: tuple[float, float, float],
        weft: tuple[float, float, float],
        *,
        k_fibre: float,
        k_compress: float,
        k_shear: float,
        lock_angle: float,
        k_lock: float,
    ) -> None:
        super().__init__(
            membrane, 0.0, 0.5 * math.pi, k_fibre, k_compress, k_shear, lock_angle, k_lock
        )
        basis = membrane.rest_basis  # (F, 2, 3)
        dt, dev = basis.dtype, basis.device
        wa = torch.tensor(warp, dtype=dt, device=dev)
        wb = torch.tensor(weft, dtype=dt, device=dev)
        self.a = torch.nn.functional.normalize(basis @ wa, dim=-1)  # (F, 2)
        self.b = torch.nn.functional.normalize(basis @ wb, dim=-1)
        self.rest_angle = torch.acos((self.a * self.b).sum(-1).clamp(-1.0, 1.0))

    def kinematics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.m.deformation(x)  # (F, 3, 2)
        # elementwise rather than a batched matmul with a unit inner size: its backward
        # dispatches to a Triton kernel that needs a C compiler at run time on CUDA
        fa = (f * self.a.to(x.dtype)[:, None, :]).sum(-1)
        fb = (f * self.b.to(x.dtype)[:, None, :]).sum(-1)
        la, lb = fa.norm(dim=-1), fb.norm(dim=-1)
        cos = ((fa * fb).sum(-1) / (la * lb).clamp_min(1e-12)).clamp(-0.999999, 0.999999)
        gamma = torch.acos(cos) - self.rest_angle.to(x.dtype)
        return la - 1.0, lb - 1.0, gamma

    displacement = True

    def kinematics_of(
        self, x: torch.Tensor, ctx: StepContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """:meth:`kinematics` in either form; displacements give fibre strains from
        ``|F a|^2 - 1 = a^T (C - I) a`` over ``|F a| + 1`` (per-triangle ``a``)."""
        if ctx.origin is None:
            return self.kinematics(x)
        delta, f = self.m.strain(x, ctx)
        a, b = self.a.to(x.dtype)[:, None, :], self.b.to(x.dtype)[:, None, :]
        fa, fb = (f * a).sum(-1), (f * b).sum(-1)
        la, lb = fa.norm(dim=-1), fb.norm(dim=-1)
        ea = ((delta * a).sum(-1) * a[:, 0]).sum(-1) / (la + 1.0)
        eb = ((delta * b).sum(-1) * b[:, 0]).sum(-1) / (lb + 1.0)
        cos = ((fa * fb).sum(-1) / (la * lb).clamp_min(1e-12)).clamp(-0.999999, 0.999999)
        return ea, eb, torch.acos(cos) - self.rest_angle.to(x.dtype)


def rounded_rect_distance(
    p: torch.Tensor, half: tuple[float, float], radius: float
) -> torch.Tensor:
    """Signed 2D distance to a rectangle with half sizes ``half`` grown by ``radius``.

    A circle is ``half = (0, 0)``; a stadium (the double-dome opening) is ``(L/2, 0)``.
    """
    h = torch.tensor(half, dtype=p.dtype, device=p.device)
    q = p.abs() - h
    return q.clamp_min(0).norm(dim=-1) + q.max(-1).values.clamp_max(0) - radius


class BlankHolder:
    """Die face and blank holder: clamps the blank outside the die opening, with friction.

    Vertices whose plan position lies outside the opening (blended over ``blend`` metres)
    are held at the die height ``z_die`` by a stiff penalty ``stiffness`` (N/m^3 per unit
    area) and resist in-plane sliding with Coulomb friction ``friction`` under the holder
    pressure ``pressure`` (Pa). The holder weight is taken at the start of the step, so the
    energy is smooth in the unknowns.
    """

    name = "blank_holder"

    def __init__(
        self,
        scene: Scene,
        vertices: torch.Tensor,
        *,
        opening_half: tuple[float, float],
        opening_radius: float,
        z_die: float,
        pressure: float,
        friction: float,
        stiffness: float = 1e8,
        blend: float = 0.004,
        friction_velocity: float = 1e-3,
    ) -> None:
        self.vertices = vertices
        self.half, self.radius, self.z_die = opening_half, opening_radius, z_die
        self.p, self.mu, self.k, self.blend = pressure, friction, stiffness, blend
        self.v_eps = friction_velocity
        area = scene.rest.new_zeros(scene.vertex_count)
        c = scene.rest[scene.triangles]
        tri_area = 0.5 * torch.linalg.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]).norm(dim=-1)
        for k in range(3):
            area.index_add_(0, scene.triangles[:, k], tri_area / 3.0)
        self.area = area[vertices]

    def weight(self, p: torch.Tensor) -> torch.Tensor:
        d = rounded_rect_distance(p[:, :2], self.half, self.radius)
        s = (d / self.blend).clamp(0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        v = self.vertices
        w = self.weight(ctx.x_prev[v].detach()).to(x.dtype)
        a = self.area.to(x.dtype)
        e = 0.5 * self.k * (a * w * (x[v, 2] - self.z_die).square()).sum()
        if frictional(self.mu) and frictional(self.p):
            du = x[v, :2] - ctx.x_prev[v, :2]
            s = (du.square().sum(-1) + 1e-30).sqrt()
            e = e + (self.mu * self.p * a * w * smooth_norm(s, self.v_eps * ctx.h)).sum()
        return e

    def held_force(self, x: torch.Tensor) -> torch.Tensor:
        """Total blank holder force (N) on the vertices currently under the holder."""
        return self.p * (self.area.to(x.dtype) * self.weight(x[self.vertices])).sum()


def tool_contact_force(
    obstacles: list[Obstacle],
    x: torch.Tensor,
    ctx: StepContext,
    vertices: torch.Tensor,
    radius: float,
    stiffness: float,
) -> torch.Tensor:
    """Per-vertex contact force vectors (N) the tool exerts on the blank (penalty part)."""
    with torch.enable_grad():
        p = x[vertices].detach().requires_grad_(True)
        d = torch.stack([o.sdf(p, ctx) for o in obstacles]).min(0).values
        e = stiffness * (radius - d).clamp_min(0).pow(3).sum()
        (g,) = torch.autograd.grad(e, p)
    return -g


def hinge_waviness_deg(bending: HingeBending, scene: Scene, x: torch.Tensor) -> torch.Tensor:
    """Mean absolute change of the dihedral angle (deg) at each vertex: out-of-plane waviness."""
    out = x.new_zeros(scene.vertex_count)
    if bending.hinges.numel() == 0:
        return out
    d = bending.angle(x) - bending.theta0.to(x.dtype)
    d = torch.atan2(torch.sin(d), torch.cos(d)).abs().rad2deg()
    count = x.new_zeros(scene.vertex_count)
    for k in range(4):
        out.index_add_(0, bending.hinges[:, k], d)
        count.index_add_(0, bending.hinges[:, k], torch.ones_like(d))
    return out / count.clamp_min(1)


# thresholds of the wrinkle indicator: fibre compression and out-of-plane waviness together
WRINKLE_COMPRESSION = 0.005
WRINKLE_WAVINESS_DEG = 10.0


class DrapeOutputs:
    """Forming outputs as per-vertex fields and per-step signals (SI, angles in degrees).

    Fields: ``shear_angle_deg``, ``warp_strain``, ``weft_strain``, ``fibre_compression`` (from
    the fabric), ``waviness_deg``, ``wrinkle_indicator`` (1 where fibre compression exceeds
    0.5 % and waviness exceeds 10 deg), ``tool_gap_mm`` (distance to the tool minus the contact
    radius, for vertices over the tool footprint; 0 elsewhere), ``draw_in_mm`` (inward
    displacement of blank-edge vertices normal to their edge).
    """

    name = "drape_outputs"

    def __init__(
        self,
        scene: Scene,
        fabric: WovenFabric,
        bending: HingeBending,
        tool: list[Obstacle],
        holder: BlankHolder,
        *,
        contact_radius: float,
        contact_stiffness: float,
        tool_center_z: float,
        edge: torch.Tensor,
        edge_normal: torch.Tensor,
    ) -> None:
        self.scene, self.fabric, self.bending, self.tool, self.holder = (
            scene,
            fabric,
            bending,
            tool,
            holder,
        )
        self.r, self.k, self.zc = contact_radius, contact_stiffness, tool_center_z
        self.edge, self.edge_normal = edge, edge_normal  # (E,), (E, 2) outward plan normals
        self.all = torch.arange(scene.vertex_count, device=scene.rest.device)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return x.new_zeros(())

    def footprint(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        z = (self.zc + _offset_z(self.tool, ctx).to(x.dtype)).expand(x.shape[0], 1)
        p = torch.cat((x[:, :2], z), 1)  # the vertices at the tool's centre height
        return torch.stack([o.sdf(p, ctx) for o in self.tool]).min(0).values < 0

    def fields(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        ea, eb, gamma = self.fabric.kinematics(x)
        tri = self.fabric.m.triangles
        n = self.scene.vertex_count
        comp = (-torch.minimum(ea, eb)).clamp_min(0)
        vertex_comp = x.new_zeros(n).scatter_reduce_(
            0, tri.flatten(), comp.repeat_interleave(3), "amax", include_self=True
        )
        wav = hinge_waviness_deg(self.bending, self.scene, x)
        wrinkle = ((vertex_comp > WRINKLE_COMPRESSION) & (wav > WRINKLE_WAVINESS_DEG)).to(x.dtype)
        d = torch.stack([o.sdf(x, ctx) for o in self.tool]).min(0).values
        gap = ((d - self.r).clamp_min(0) * 1000.0) * self.footprint(x, ctx).to(x.dtype)
        draw = x.new_zeros(n)
        rest = self.scene.rest.to(x.dtype)
        moved = (x[self.edge, :2] - rest[self.edge, :2]) * self.edge_normal.to(x.dtype)
        draw[self.edge] = -1000.0 * moved.sum(-1)
        return {
            "waviness_deg": wav,
            "wrinkle_indicator": wrinkle,
            "tool_gap_mm": gap,
            "draw_in_mm": draw,
        }

    def signals(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        """The signals as 0-d tensors (no Python numbers), so a deployed step computes them in
        its graph. Cached per state: each signal function asks."""
        key = (id(x), ctx.t, getattr(x, "_version", 0))
        if getattr(self, "_key", None) == key and getattr(self, "_x", None) is x:
            return self._cached
        self._x, self._key, self._cached = x, key, self._signals(x.detach(), ctx)
        return self._cached

    def _signals(self, x: torch.Tensor, ctx: StepContext) -> dict[str, torch.Tensor]:
        ea, eb, gamma = self.fabric.kinematics(x)
        f = self.fields(x, ctx)
        area = self.fabric.m.area.to(x.dtype)
        tri = self.fabric.m.triangles
        wrinkled = f["wrinkle_indicator"][tri].amax(-1)
        force = tool_contact_force(self.tool, x, ctx, self.all, self.r, self.k)
        return {
            "max_shear_deg": gamma.abs().max().rad2deg(),
            "max_fibre_strain": torch.maximum(ea, eb).max(),
            "min_fibre_strain": torch.minimum(ea, eb).min(),
            "wrinkle_area_fraction": (area * wrinkled).sum() / area.sum(),
            "max_bridging_mm": f["tool_gap_mm"].max(),
            "max_draw_in_mm": f["draw_in_mm"].max(),
            "punch_force_n": force[:, 2].sum(),
            "holder_force_n": self.holder.held_force(x),
        }


def _offset_z(obstacles: list[Obstacle], ctx: StepContext) -> torch.Tensor:
    off = torch.as_tensor(obstacles[0].offset(ctx))
    return off[2] if off.ndim else off
