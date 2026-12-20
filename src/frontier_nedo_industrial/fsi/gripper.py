# SPDX-License-Identifier: Apache-2.0
"""A fluid-driven soft gripper finger closing on an object: the third FSI case.

``industrial/soft_gripper`` is a fibre-reinforced bending actuator (Polygerinos et al. 2015,
Soft Robotics 2, 26): a silicone tube of radius ``R`` and length ``L`` along x, closed by
end caps, wrapped by inextensible fibre rings so it does not balloon, with an inextensible
strain-limiting layer along its underside (-z). Inflating it lengthens the upper side, so
the finger curls down onto a cylindrical object (a rigid capsule along y) below its tip.
The base cap is clamped.

The fluid is the gas in the chamber. Two supplies, ``params["supply"]``:

- ``"mass"`` (default): a metered charge of gas (ramped over ``ramp_steps``) in the chamber
  plus a dead volume ``reservoir_ratio * V0`` (hose, valve block), adiabatic
  (``p (V + V_r)^gamma`` constant). The pressure falls as the chamber grows: one-way
  coupling, which keeps the pressure of the undeformed chamber, overestimates it.
- ``"pressure"``: a regulated supply holds the gauge pressure; only the surface's shape
  couples (follower pressure on the current normals and areas).

``params["coupling"]``:

- ``"partitioned"`` (default): the pressure is evaluated on a load shape (chamber volume,
  normals, areas) and frozen for the structural solve
  (:class:`frontier_nedo.pressure.SurfacePressureLoad`); :func:`..coupling.coupled_rollout`
  iterates the two.
- ``"monolithic"``: the gas is part of the energy (``E = K (V+V_r)^(1-gamma) / (gamma-1)
  + p_atm V``, or ``-p V`` for a regulated supply), so one solve gives the strongly coupled
  equilibrium. The converged partitioned run must match it: that is the verification.

Material (assumed, design level): silicone of Young's modulus 0.6 MPa, 2 mm wall, nearly
incompressible (membrane ``E t`` = 1.2 kN/m); fibre rings and the strain-limiting layer as
tension-only fibres 50 and 200 times stiffer than the wall; caps 20 times stiffer than the
wall (they are thick in practice). Contact is frictionless.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.contact import Obstacle, ObstacleContact
from frontier_nedo.energy import (
    HingeBending,
    MembraneNeoHookean,
    StepContext,
    cached,
    expm1_tail,
    log1p_tail,
)
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.pressure import SurfacePressureLoad, face_geometry

from ..scenarios import device_of, pick, register
from .sail import attach_physics

P_ATM = 101_325.0  # Pa
GAMMA = 1.4  # adiabatic, diatomic gas


def closed_volume(x: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
    """Volume enclosed by outward-oriented triangles (divergence theorem)."""
    c = x[triangles]
    return (c[:, 0] * torch.linalg.cross(c[:, 1], c[:, 2])).sum() / 6.0


def volume_change(u: torch.Tensor, rest: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
    """``V(rest + u) - V(rest)`` for corners ``rest`` (T, 3, 3), without subtracting two
    volumes: ``[c0 c1 c2] - [r0 r1 r2] = [u0 c1 c2] + [r0 u1 c2] + [r0 r1 u2]``."""
    d = u[triangles]
    c = rest + d
    cross = torch.linalg.cross
    t = (d[:, 0] * cross(c[:, 1], c[:, 2])).sum(-1)
    t = t + (rest[:, 0] * cross(d[:, 1], c[:, 2])).sum(-1)
    t = t + (rest[:, 0] * cross(rest[:, 1], d[:, 2])).sum(-1)
    return t.sum() / 6.0


class Chamber:
    """The chamber gas: gauge pressure from volume, for both coupling schemes.

    ``supply`` "mass": ``p = K(f) / (V + V_r)^gamma``, ``K(f) = K_0 + f (K_1 - K_0)`` from
    ambient (f = 0) to the charge that gives ``p_gauge`` at the rest volume (f = 1), with
    ``f`` the control ``charge``. ``supply`` "pressure": ``p = p_atm + f p_gauge``.
    """

    def __init__(
        self, triangles: torch.Tensor, v0: float, p_gauge: float, reservoir: float, supply: str
    ) -> None:
        if supply not in ("mass", "pressure"):
            raise ValueError(f"supply must be 'mass' or 'pressure', got {supply!r}")
        self.triangles, self.v0, self.p_gauge, self.supply = triangles, v0, p_gauge, supply
        self.v_r = reservoir * v0
        total = v0 + self.v_r
        self.k0 = P_ATM * total**GAMMA
        self.k1 = (P_ATM + p_gauge) * total**GAMMA

    def k(self, ctx: StepContext) -> float:
        f = float(ctx.controls.get("charge", 1.0))
        return self.k0 + f * (self.k1 - self.k0)

    def gauge(self, volume: float, ctx: StepContext) -> float:
        if self.supply == "pressure":
            return float(ctx.controls.get("charge", 1.0)) * self.p_gauge
        return self.k(ctx) / max(volume + self.v_r, 1e-12) ** GAMMA - P_ATM

    # PressureModel: uniform gauge pressure on the load shape, pushing outward
    def pressure_on(
        self, shape: torch.Tensor, triangles: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        v = float(closed_volume(shape.detach().double(), self.triangles))
        return shape.new_full((triangles.shape[0],), self.gauge(v, ctx))

    def pressure(
        self, centroids: torch.Tensor, normals: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        raise NotImplementedError("the chamber pressure needs the whole surface (pressure_on)")


class ChamberGas:
    """The chamber gas as an energy term (monolithic coupling).

    In the displacement form the volume change is summed from displacements and the
    potential is written in the gauge pressure, so float32 never rounds the absolute
    pressure (about ten times the gauge) before the two cancel."""

    name = "gas"
    displacement = True

    def __init__(self, chamber: Chamber) -> None:
        self.c = chamber

    def _rest(self, ctx: StepContext, dtype: torch.dtype) -> tuple[torch.Tensor, float]:
        """Rest corners relative to their centroid (``dtype``) and the rest volume."""

        def make() -> tuple[torch.Tensor, float]:
            assert ctx.origin is not None
            rest = ctx.origin[self.c.triangles]
            r = rest - rest.reshape(-1, 3).mean(0)
            return r.to(dtype), float((r[:, 0] * torch.linalg.cross(r[:, 1], r[:, 2])).sum() / 6)

        return cached(self, "rest", ctx, dtype, make)

    def _energy_displacement(self, u: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        r, v0 = self._rest(ctx, u.dtype)
        dv = volume_change(u, r, self.c.triangles)
        if self.c.supply == "pressure":
            return -float(ctx.controls.get("charge", 1.0)) * self.c.p_gauge * dv
        # gauge g = c0 (1 + w)^-gamma - p_atm with w = dV / T0, T0 = V0 + V_r; the potential
        # -T0 [(c0 - p_atm) w + c0 ((1 + w)^(1 - gamma) - 1) / (1 - gamma) - c0 w], whose
        # last two terms are second order in w and formed without cancellation
        t0 = v0 + self.c.v_r
        c0 = self.c.k(ctx) / t0**GAMMA
        w = (dv / t0).clamp_min(1e-9 - 1.0)
        z = (1.0 - GAMMA) * torch.log1p(w)
        second = log1p_tail(w) + expm1_tail(z) / (1.0 - GAMMA)
        return -t0 * ((c0 - P_ATM) * w + c0 * second)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        if ctx.origin is not None:
            return self._energy_displacement(x, ctx)
        v = closed_volume(x, self.c.triangles)
        if self.c.supply == "pressure":
            return -float(ctx.controls.get("charge", 1.0)) * self.c.p_gauge * v
        total = (v + self.c.v_r).clamp_min(1e-12)
        return self.c.k(ctx) * total ** (1.0 - GAMMA) / (GAMMA - 1.0) + P_ATM * v


class Fibres:
    """Tension-only fibres along a rest direction per triangle, ``1/2 k (lambda - 1)^2``
    per area for stretch ``lambda > 1`` (N/m). In the displacement form
    ``lambda - 1 = a^T (C - I) a / (lambda + 1)``."""

    name = "fibres"
    displacement = True

    def __init__(
        self, membrane: MembraneNeoHookean, faces: torch.Tensor, direction: torch.Tensor, k: float
    ) -> None:
        self.m, self.faces, self.k = membrane, faces, k
        basis = membrane.rest_basis[faces]  # (F, 2, 3)
        a = (basis @ direction[:, :, None].to(basis)).squeeze(-1)
        self.a = torch.nn.functional.normalize(a, dim=-1)

    def energy(self, x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        a = self.a.to(x.dtype)
        if ctx.origin is None:
            f = self.m.deformation(x)[self.faces]
            stretch = (f @ a[:, :, None]).squeeze(-1).norm(dim=-1)
            e = (stretch - 1.0).clamp_min(0.0)
        else:
            delta, f = self.m.strain(x, ctx)
            delta, f = delta[self.faces], f[self.faces]
            stretch = (f @ a[:, :, None]).squeeze(-1).norm(dim=-1)
            e = (((delta @ a[:, :, None]).squeeze(-1) * a).sum(-1) / (stretch + 1.0)).clamp_min(0.0)
        return (self.m.area[self.faces].to(x.dtype) * 0.5 * self.k * e.square()).sum()


def finger_surface(
    radius: float, length: float, around: int, rings: int
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """Closed tube along +x: ``(points, triangles, wall_faces, base_centre, tip_centre)``.

    Vertex ``i * around + j`` is ring ``i`` (x = i L / (rings - 1)) at angle ``2 pi j /
    around`` from +y towards +z. Wall triangles come first, each with its first edge along
    the circumference; all are outward-oriented.
    """
    phi = torch.arange(around, dtype=torch.float64) * (2 * math.pi / around)
    xs = torch.linspace(0.0, length, rings, dtype=torch.float64)
    ring = torch.stack((torch.zeros_like(phi), radius * phi.cos(), radius * phi.sin()), -1)
    pts = (ring[None] + xs[:, None, None] * torch.tensor([1.0, 0.0, 0.0])[None, None]).reshape(
        -1, 3
    )
    base, tip = rings * around, rings * around + 1
    pts = torch.cat((pts, torch.tensor([[0.0, 0.0, 0.0], [length, 0.0, 0.0]])))
    idx = torch.arange(rings * around).reshape(rings, around)
    a, b = idx[:-1], idx[:-1].roll(-1, 1)
    c, d = idx[1:], idx[1:].roll(-1, 1)
    wall = torch.cat(
        (torch.stack((a, b, c), -1).reshape(-1, 3), torch.stack((d, c, b), -1).reshape(-1, 3))
    )
    r0, r1 = idx[0], idx[-1]
    base_cap = torch.stack((torch.full_like(r0, base), r0.roll(-1), r0), -1)
    tip_cap = torch.stack((torch.full_like(r1, tip), r1, r1.roll(-1)), -1)
    tris = torch.cat((wall, base_cap, tip_cap))
    return pts.float(), tris, wall.shape[0], base, tip


@register("soft_gripper", "A fluid-driven fibre-reinforced soft finger curling onto an object")
def soft_gripper(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    radius = pick(params, "radius", gen, 0.008, 0.012)
    length = radius * pick(params, "slenderness", gen, 8.0, 12.0)
    around = int(params.get("around", 12))
    rings = int(params.get("rings", round(length / (2 * math.pi * radius / around)) + 1))
    p_gauge = pick(params, "pressure_kPa", gen, 20.0, 80.0) * 1e3
    supply = str(params.get("supply", "mass"))
    reservoir = pick(params, "reservoir_ratio", gen, 1.0, 5.0)
    et = pick(params, "wall_tensile_stiffness", gen, 800.0, 2000.0, log=True)  # N/m
    object_radius = pick(params, "object_radius", gen, 0.01, 0.02)
    # where the object sits: along the finger and below it, as fractions of L
    object_x = length * pick(params, "object_along", gen, 0.6, 0.9)
    object_z = -(radius + object_radius + length * pick(params, "object_gap", gen, 0.15, 0.35))
    pts, tris, n_wall, base, tip = finger_surface(radius, length, around, rings)
    pts, tris = pts.to(dev), tris.to(dev)
    pinned = torch.zeros(pts.shape[0], dtype=torch.bool, device=dev)
    pinned[:around] = True
    pinned[base] = True
    body = Body("finger", pts, triangles=tris, pinned=pinned, density=2.4)  # 1200 kg/m3 x 2 mm
    scene = Scene([body])
    nu = 0.49
    mu, lam = et / (2 * (1 + nu)), et * nu / (1 - nu * nu)
    wall_faces = torch.arange(n_wall, device=dev)
    cap_faces = torch.arange(n_wall, tris.shape[0], device=dev)
    wall = MembraneNeoHookean(scene, tris[wall_faces], mu, lam + mu)
    caps = MembraneNeoHookean(scene, tris[cap_faces], 20 * mu, 20 * (lam + mu))
    d_wall = et * 0.002**2 / (12 * (1 - nu * nu))  # E t^3 / 12(1 - nu^2), t = 2 mm
    centroid = pts[tris[wall_faces]].mean(1)
    hoop = torch.stack(
        (torch.zeros_like(centroid[:, 0]), -centroid[:, 2], centroid[:, 1]), -1
    )  # tangent of the circumference
    axial = torch.tensor([1.0, 0.0, 0.0], dtype=pts.dtype, device=dev).expand_as(hoop)
    underside = (centroid[:, 2] < -radius * math.cos(math.radians(50))).nonzero().squeeze(-1)
    rings_fibres = Fibres(wall, wall_faces, torch.nn.functional.normalize(hoop, dim=-1), 50 * et)
    layer = Fibres(wall, underside, axial[underside], 200 * et)
    v0 = float(closed_volume(pts.cpu().double(), tris.cpu()))
    chamber = Chamber(tris, v0, p_gauge, reservoir, supply)
    coupling = str(params.get("coupling", "partitioned"))
    gas: Any
    if coupling == "partitioned":
        # a field model of the chamber pressure in params["_pressure_model"], or the gas law
        field_model = params.get("_pressure_model")
        if field_model is not None:
            attach_physics(
                field_model, chamber, pressure_kPa=p_gauge / 1e3, reservoir_ratio=reservoir
            )
        gas = SurfacePressureLoad(scene, tris, field_model or chamber, follow=True)
    elif coupling == "monolithic":
        gas = ChamberGas(chamber)
    else:
        raise ValueError(f"coupling must be 'partitioned' or 'monolithic', got {coupling!r}")
    target = Obstacle(
        "object",
        "capsule",
        {
            "a": torch.tensor([object_x, -2 * radius, object_z]),
            "b": torch.tensor([object_x, 2 * radius, object_z]),
            "radius": object_radius,
        },
    )
    contact_radius = 0.1 * radius
    k_contact = float(params.get("contact_stiffness", 1e9))  # N/m^3: 3 k d^2 per vertex
    contact = ObstacleContact(
        [target],
        torch.arange(rings * around, device=dev),
        radius=contact_radius,
        stiffness=k_contact,
    )
    ramp = int(params.get("ramp_steps", 4))
    live: dict[str, Any] = {}

    def controls(t: float) -> dict[str, Any]:
        out: dict[str, Any] = {"charge": min(1.0, t / ramp), "load_scale": 1.0}
        out.update(live)
        return out

    terms = [wall, caps, HingeBending(scene, tris[wall_faces], d_wall), rings_fibres, layer]
    terms += [gas, contact]

    built: list[Problem] = []  # the problem, once made: its form of the unknowns

    def state_shape(x: torch.Tensor) -> torch.Tensor:
        # signals get positions; the load_shape control is in the unknowns' form
        shape = live.get("load_shape")
        if not isinstance(shape, torch.Tensor):
            return x
        return built[0].positions(shape.to(x)) if built else shape.to(x)

    def pressure_kpa(x: torch.Tensor, ctx: StepContext) -> float:
        # the gas pressure the structure was solved for: on the load shape when partitioned
        s = state_shape(x) if coupling == "partitioned" else x
        return chamber.gauge(float(closed_volume(s.double(), tris)), ctx) / 1e3

    def load_pressure_kpa(x: torch.Tensor, ctx: StepContext) -> float:
        # the mean pressure of the load term (a field model's prediction when one is used)
        if not isinstance(gas, SurfacePressureLoad):
            return pressure_kpa(x, ctx)
        if isinstance(live.get("load_shape"), torch.Tensor):
            s = state_shape(x).detach()
        else:
            s = gas.load_shape(x, ctx).detach()
        _, _, area = face_geometry(s, tris)
        dp = gas.face_pressure(s, ctx).to(area)
        return float((dp * area).sum() / area.sum()) / 1e3

    def contact_force(x: torch.Tensor, ctx: StepContext) -> float:
        p = x[contact.vertices].detach().double().requires_grad_(True)
        with torch.enable_grad():
            d = target.sdf(p, ctx)
            e = k_contact * (contact_radius - d).clamp_min(0).pow(3).sum()
            (g,) = torch.autograd.grad(e, p)
        return float(g.sum(0).norm())  # the net force the finger puts on the object

    def bend_deg(x: torch.Tensor, ctx: StepContext) -> float:
        last = x[(rings - 1) * around : rings * around].double().mean(0)
        before = x[(rings - 2) * around : (rings - 1) * around].double().mean(0)
        d = last - before
        return math.degrees(math.atan2(-float(d[2]), float(d[0])))

    problem = Problem(
        "soft_gripper",
        scene,
        terms,
        dt=1.0,
        steps=int(params.get("steps", 6)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pinned],
        controls=controls,
        quasi_static=True,
        signal_fns={
            "pressure_kPa": pressure_kpa,
            "load_pressure_kPa": load_pressure_kpa,
            "volume_ml": lambda x, ctx: 1e6 * float(closed_volume(x.double(), tris)),
            "tip_deflection_mm": lambda x, ctx: (
                1e3 * float((x[tip].double() - pts[tip].double().to(x.device)).norm())
            ),
            "bend_deg": bend_deg,
            "contact_force_N": contact_force,
        },
        meta={
            "domain": "fsi",
            "reference": "newton",
            "units": "SI",
            "gripper": {
                "radius_m": radius,
                "length_m": length,
                "grid": [rings, around],
                "pressure_kPa": p_gauge / 1e3,
                "supply": supply,
                "reservoir_ratio": reservoir,
                "wall_tensile_stiffness_N_per_m": et,
                "object": {"x_m": object_x, "z_m": object_z, "radius_m": object_radius},
                "coupling": coupling,
                "rest_volume_ml": v0 * 1e6,
            },
            "live_controls": live,
        },
    )
    built.append(problem)
    return problem
