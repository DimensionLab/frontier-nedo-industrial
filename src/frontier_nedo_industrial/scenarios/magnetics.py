# SPDX-License-Identifier: Apache-2.0
"""Electro-mechanical and magnetic equilibrium: actuators, a relay arm, busbars.

All four scenarios are quasi-static load steps (``dt = 1 s``, no gravity): the field or the
current ramps over the steps and each step is an equilibrium. The magnetic models and their
assumptions (no field solve, prescribed or closed-form fields) are in
:mod:`..terms_magnetics`.

- ``mae_beam``: a magneto-active elastomer cantilever (NdFeB particles in silicone),
  magnetised along its axis, bending in a perpendicular uniform field. Material values are
  representative of Kim et al. 2018 (Nature 558, 274) and Zhao et al. 2019 (JMPS 124, 244):
  shear modulus about 0.3 MPa, remanent magnetisation about 100 kA/m.
- ``magnetic_rod``: a soft continuum robot (a rod with a magnetised distal part, Kim et al.
  2019, Sci. Robot. 4, eaax7329) steered by a rotating field; magnetised segments also
  interact with each other as dipoles.
- ``relay_arm``: a phosphor-bronze spring blade (CuSn6, E = 118 GPa) carrying a soft-iron
  armature, pulled by a coil across an air gap until its tip contact closes on a fixed
  contact; the coil current ramps up and down so pull-in and drop-out show.
- ``busbar_pair``: two parallel copper busbars (Cu-ETP, E = 110 GPa) clamped at both ends,
  loaded by the Ampère force of a short-circuit current (IEC 60865-1 quasi-static peak
  load) and optionally by a uniform background field.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.contact import Obstacle, ObstacleContact
from frontier_nedo.energy import RodElastic, SolidHyperelastic, StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import box_tets, polyline

from ..magnetics import (
    ConductorPairForce,
    GapReluctance,
    LorentzUniformField,
    RodDipoles,
    SolidDipoles,
)
from . import device_of, pick, register


def _ramp(t: float, steps: int, *, down: bool = False) -> float:
    """0 -> 1 over the steps, or 0 -> 1 -> 0 with ``down``."""
    s = min(max(t / steps, 0.0), 1.0)
    return 1.0 - abs(2.0 * s - 1.0) if down else s


@register("mae_beam", "A magneto-active elastomer cantilever bending in a uniform field")
def mae_beam(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    length = pick(params, "length", gen, 0.01, 0.03)
    thick = length * pick(params, "thickness_ratio", gen, 0.04, 0.1)
    width = length * pick(params, "width_ratio", gen, 0.1, 0.3)
    nx = int(pick(params, "resolution", gen, 14, 26))
    # Linear tetrahedra lock in bending: keep elements near cubic and at least two layers
    # through the thickness, so the cross-section follows the element size along the length.
    ny = int(params.get("width_layers", max(3, round((nx - 1) * width / length) + 1)))
    nz = int(params.get("thickness_layers", max(3, round((nx - 1) * thick / length) + 1)))
    pts, tets = box_tets(nx, ny, nz, (length, width, thick), origin=(0.0, -width / 2, -thick / 2))
    pts, tets = pts.to(dev), tets.to(dev)
    pinned = pts[:, 0] < 1e-9
    shear = pick(params, "shear_modulus", gen, 1e5, 1e6, log=True)
    nu = pick(params, "poisson", gen, 0.3, 0.45)
    mu, lam = shear, 2 * shear * nu / (1 - 2 * nu)
    body = Body("actuator", pts, tets=tets, pinned=pinned, density=1850.0)
    scene = Scene([body])
    mag = pick(params, "magnetisation", gen, 5e4, 1.5e5)  # A/m
    young = 2 * shear * (1 + nu)
    second_moment = width * thick**3 / 12
    # field for a target linear tip angle c L^2 / (2 E I), c = M B A
    target = pick(params, "tip_angle", gen, 0.1, 1.5)
    b_max = float(
        params.get("field", target * 2 * young * second_moment / (mag * width * thick * length**2))
    )
    field_angle = pick(params, "field_angle", gen, 60.0, 120.0)  # degrees from +x in xz
    direction = torch.tensor(
        [math.cos(math.radians(field_angle)), 0.0, math.sin(math.radians(field_angle))],
        device=dev,
    )
    magnet = SolidDipoles(
        scene,
        scene.tets,
        torch.tensor([mag, 0.0, 0.0], device=dev),
        kinematics=str(params.get("kinematics", "rotation")),
    )
    ramp = int(params.get("ramp_steps", 12))

    def controls(t: float) -> dict[str, Any]:
        return {"field_B": b_max * _ramp(t, ramp) * direction}

    tip = torch.nonzero(pts[:, 0] > length - 1e-6).flatten()

    def tip_deflection(x: torch.Tensor, ctx: StepContext) -> float:
        return float((x[tip, 2] - pts[tip, 2]).mean())

    def field_mt(x: torch.Tensor, ctx: StepContext) -> float:
        b = ctx.controls.get("field_B", 0.0)
        return 1000.0 * float(torch.as_tensor(b).norm())

    return Problem(
        "mae_beam",
        scene,
        [SolidHyperelastic(scene, scene.tets, mu=mu, lam=lam + mu), magnet],
        dt=1.0,
        steps=int(params.get("steps", 16)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pinned],
        controls=controls,
        quasi_static=True,
        signal_fns={"tip_deflection_m": tip_deflection, "field_mT": field_mt},
        meta={
            "domain": "magnetics",
            "reference": "newton",
            "units": "SI",
            "actuator": {
                "length": length,
                "width": width,
                "thickness": thick,
                "young": young,
                "magnetisation": mag,
                "field_max_T": b_max,
                "field_angle_deg": field_angle,
            },
        },
    )


def _rod(
    length: float, spacing: float, dev: torch.device, origin=(0.0, 0.0, 0.0), axis=(1.0, 0, 0)
) -> torch.Tensor:
    n = max(3, round(length / spacing) + 1)
    s = torch.linspace(0.0, length, n)
    return (
        torch.tensor(origin, dtype=torch.float32)[None]
        + s[:, None] * torch.tensor(axis, dtype=torch.float32)[None]
    ).to(dev)


@register("magnetic_rod", "A soft continuum robot with a magnetised tip steered by a field")
def magnetic_rod(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    length = pick(params, "length", gen, 0.03, 0.08)
    radius = pick(params, "radius", gen, 2e-4, 6e-4)
    spacing = length / int(pick(params, "segments", gen, 20, 40))
    pts = _rod(length, spacing, dev)
    segs = polyline(pts).to(dev)
    pinned = torch.zeros(pts.shape[0], dtype=torch.bool, device=dev)
    pinned[:2] = True  # clamped base: two vertices fix position and direction
    body = Body("robot", pts, segments=segs, pinned=pinned, density=1850.0 * math.pi * radius**2)
    scene = Scene([body])
    young = pick(params, "young", gen, 3e5, 3e6, log=True)
    area, inertia = math.pi * radius**2, 0.25 * math.pi * radius**4
    mag = pick(params, "magnetisation", gen, 5e4, 1.5e5)
    frac = pick(params, "magnetised_fraction", gen, 0.15, 1.0)
    s_mid = 0.5 * (pts[segs[:, 0], 0] + pts[segs[:, 1], 0])
    mpl = torch.where(s_mid > (1 - frac) * length, mag * area, 0.0).to(pts.dtype)
    target = pick(params, "tip_angle", gen, 0.2, 1.5)
    b_max = float(params.get("field", target * young * inertia / (mag * area * length * frac)))
    sweep = math.radians(pick(params, "sweep_deg", gen, 30.0, 150.0))
    magnet = RodDipoles(
        scene,
        scene.segments,
        mpl,
        interaction=bool(params.get("interaction", True)),
        core_radius=2 * radius,
    )
    ramp = int(params.get("ramp_steps", 12))

    def controls(t: float) -> dict[str, Any]:
        s = _ramp(t, ramp)
        a = sweep * s
        return {"field_B": b_max * torch.tensor([math.cos(a), math.sin(a), 0.0], device=dev)}

    def tip_angle_deg(x: torch.Tensor, ctx: StepContext) -> float:
        d = x[-1] - x[-2]
        return math.degrees(math.atan2(float(d[1]), float(d[0])))

    return Problem(
        "magnetic_rod",
        scene,
        [RodElastic(scene, scene.segments, young * area, young * inertia), magnet],
        dt=1.0,
        steps=int(params.get("steps", 16)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pinned],
        controls=controls,
        quasi_static=True,
        signal_fns={"tip_angle_deg": tip_angle_deg},
        meta={
            "domain": "magnetics",
            "reference": "newton",
            "units": "SI",
            "rod_radius": radius,
        },
    )


@register("relay_arm", "A relay spring blade pulled by a coil until its contact closes")
def relay_arm(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    length = pick(params, "length", gen, 0.015, 0.03)
    thick = pick(params, "thickness", gen, 1.5e-4, 3e-4)
    width = 4e-3
    spacing = length / int(pick(params, "segments", gen, 20, 36))
    pts = _rod(length, spacing, dev)
    segs = polyline(pts).to(dev)
    pinned = torch.zeros(pts.shape[0], dtype=torch.bool, device=dev)
    pinned[:2] = True
    young = 118e9
    ei = young * width * thick**3 / 12
    body = Body("blade", pts, segments=segs, pinned=pinned, density=8800.0 * width * thick)
    scene = Scene([body])
    a0 = pick(params, "armature_at", gen, 0.45, 0.7) * length
    armature = torch.nonzero((pts[:, 0] - a0).abs() <= 2.5e-3).flatten()
    gap = pick(params, "air_gap", gen, 3e-4, 8e-4)
    pole_point = torch.tensor([a0, 0.0, -gap], device=dev)
    up = torch.tensor([0.0, 0.0, 1.0], device=dev)
    turns = 2000.0
    pole_area = 2.5e-5
    iron_gap = 5e-5
    relay = GapReluctance(
        armature,
        pole_point,
        up,
        coil="coil",
        turns=turns,
        pole_area=pole_area,
        iron_gap=iron_gap,
    )
    # contact gap at the tip: the contact closes before the armature reaches the pole
    lever = length / a0
    contact_gap = pick(params, "contact_gap", gen, 0.5, 0.85) * gap * lever
    pad = Obstacle(
        "contact",
        "box",
        {
            "center": torch.tensor([length - 1e-3, 0.0, -contact_gap - 1e-3], device=dev),
            "half": torch.tensor([1.5e-3, 3e-3, 1e-3], device=dev),
        },
    )
    pole = Obstacle(
        "pole",
        "box",
        {
            "center": torch.tensor([a0, 0.0, -gap - 2e-3], device=dev),
            "half": torch.tensor([2.5e-3, 2.5e-3, 2e-3], device=dev),
        },
    )
    # coil current that just balances the blade at the open gap, then overshoot
    k_arm = 3 * ei / a0**3
    i_balance = math.sqrt(
        k_arm
        * contact_gap
        / lever
        * 4
        * (gap + iron_gap) ** 2
        / (turns**2 * 4e-7 * math.pi * pole_area)
    )
    i_max = float(params.get("current", pick(params, "overdrive", gen, 1.2, 3.0) * i_balance))
    down = bool(params.get("release", True))
    ramp = int(params.get("ramp_steps", 32))

    def controls(t: float) -> dict[str, Any]:
        return {"current/coil": i_max * _ramp(t, ramp, down=down)}

    tip = torch.tensor([pts.shape[0] - 1], device=dev)
    contact = ObstacleContact(
        [pad, pole], torch.arange(pts.shape[0], device=dev), radius=thick / 2, stiffness=1e9
    )

    def tip_gap(x: torch.Tensor, ctx: StepContext) -> float:
        return float(pad.sdf(x[tip], ctx)[0]) - thick / 2

    def contact_force(x: torch.Tensor, ctx: StepContext) -> float:
        d = pad.sdf(x, ctx)
        return float((3 * contact.k * (contact.r - d).clamp_min(0).square()).sum())

    def current_ma(x: torch.Tensor, ctx: StepContext) -> float:
        return 1000.0 * float(ctx.controls.get("current/coil", 0.0))  # type: ignore[arg-type]

    def pull(x: torch.Tensor, ctx: StepContext) -> float:
        return relay.force(x, ctx)

    return Problem(
        "relay_arm",
        scene,
        [RodElastic(scene, scene.segments, young * width * thick, ei), relay, contact],
        dt=1.0,
        steps=int(params.get("steps", 32)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pinned],
        controls=controls,
        obstacles=[pad, pole],
        quasi_static=True,
        signal_fns={
            "tip_gap_m": tip_gap,
            "contact_force_N": contact_force,
            "coil_current_mA": current_ma,
            "magnetic_pull_N": pull,
        },
        meta={
            "domain": "magnetics",
            "reference": "newton",
            "units": "SI",
            "rod_radius": thick / 2,
            "relay": {
                "air_gap_m": gap,
                "contact_gap_m": contact_gap,
                "balance_current_A": i_balance,
                "max_current_A": i_max,
                "turns": turns,
            },
        },
    )


@register("busbar_pair", "Two clamped busbars loaded by the Ampere force of a short circuit")
def busbar_pair(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    span = pick(params, "span", gen, 0.6, 1.5)
    distance = pick(params, "distance", gen, 0.06, 0.2)
    spacing = span / int(pick(params, "segments", gen, 24, 48))
    a = _rod(span, spacing, dev, origin=(0.0, -distance / 2, 0.0))
    b = _rod(span, spacing, dev, origin=(0.0, distance / 2, 0.0))
    n = a.shape[0]
    pinned = torch.zeros(n, dtype=torch.bool, device=dev)
    pinned[[0, 1, -2, -1]] = True  # clamped at both supports
    width, thick = 0.06, 0.01  # 60 x 10 mm bar, bending about its weak axis
    area = width * thick
    young = 110e9
    ei = young * width * thick**3 / 12
    bodies = [
        Body(name, p, segments=polyline(p).to(dev), pinned=pinned.clone(), density=8900.0 * area)
        for name, p in (("busbar_a", a), ("busbar_b", b))
    ]
    scene = Scene(bodies)
    chain_a = torch.arange(n, device=dev)
    chain_b = chain_a + n
    # current for a target midspan deflection of the clamped-clamped bar, w L^4 / (384 E I)
    target = pick(params, "deflection", gen, 1e-3, 1e-2) * span
    w = target * 384 * ei / span**4
    i_peak = float(params.get("current", math.sqrt(w * 2 * math.pi * distance / 4e-7 / math.pi)))
    sign = float(params.get("direction", 1.0))  # +1 same direction (attract), -1 repel
    b_bg = float(params.get("background_field", 0.0))
    terms = [
        RodElastic(scene, scene.segments, young * area, ei),
        ConductorPairForce(chain_a, chain_b, ("a", "b"), core_radius=0.2235 * (width + thick)),
        LorentzUniformField(chain_a, "a"),
        LorentzUniformField(chain_b, "b"),
    ]
    ramp = int(params.get("ramp_steps", 8))

    def controls(t: float) -> dict[str, Any]:
        s = _ramp(t, ramp)
        return {
            "current/a": i_peak * s,
            "current/b": sign * i_peak * s,
            "field_B": torch.tensor([0.0, 0.0, b_bg], device=dev),
        }

    mid_a, mid_b = n // 2, n + n // 2

    def midspan_gap(x: torch.Tensor, ctx: StepContext) -> float:
        return float((x[mid_b] - x[mid_a]).norm())

    def deflection(x: torch.Tensor, ctx: StepContext) -> float:
        return float(x[mid_a, 1] - scene.rest[mid_a, 1])

    def current_ka(x: torch.Tensor, ctx: StepContext) -> float:
        return float(ctx.controls.get("current/a", 0.0)) / 1000.0  # type: ignore[arg-type]

    return Problem(
        "busbar_pair",
        scene,
        terms,
        dt=1.0,
        steps=int(params.get("steps", 12)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: scene.rest[scene.pinned],
        controls=controls,
        quasi_static=True,
        signal_fns={
            "midspan_gap_m": midspan_gap,
            "deflection_a_m": deflection,
            "current_kA": current_ka,
        },
        meta={
            "domain": "magnetics",
            "reference": "newton",
            "units": "SI",
            "rod_radius": 0.5 * thick,
            "busbar": {
                "span_m": span,
                "distance_m": distance,
                "peak_current_A": i_peak,
                "ei_Nm2": ei,
                "force_per_length_N_per_m": 2e-7 * i_peak * i_peak / distance,
            },
        },
    )
