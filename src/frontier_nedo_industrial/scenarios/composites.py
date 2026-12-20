# SPDX-License-Identifier: Apache-2.0
"""Composite reinforcement forming (draping): a punch forms a flat woven blank into a die.

Setup, as in punch-forming tests of dry fabrics: a square blank lies on the die face at
``z = 0``; a blank holder clamps it outside the die opening with a set pressure; a rigid punch
rises from below through the opening and forms the blank. Steps are quasi-static load steps
(velocities are dropped after each step).

Tools (all rigid, signed-distance obstacles moving with control ``obstacle_offset/<name>``):

- ``drape_hemisphere``: hemispherical punch, default diameter 100 mm, on a 260 mm square
  blank. The diameter follows the hemispherical stamping tests compared by Yildirim and
  Ozturk (LS-DYNA woven-fabric models, 2022); the 260 mm blank follows Labanieh et al.
  (hemispherical preforming of twill fabrics). Boisse, Hamila, Vidal-Sallé, Dumont,
  "Simulation of wrinkling during textile composite reinforcement forming", Compos. Sci.
  Technol. 71 (2011) 683-692 use the same test type to study wrinkling.
- ``drape_double_dome``: the double-dome benchmark of the woven-composites benchmark
  exercise (ESAFORM 2003; Khan, Mabrouki, Vidal-Sallé, Boisse, J. Mater. Process. Technol.
  210 (2010) 378-388). Here it is approximated by two 80 mm spheres 80 mm apart joined by a
  capsule of 0.7 times their radius, which gives the saddle between the domes. The exact
  benchmark CAD geometry is not reproduced.
- ``drape_battery_cover``: a rounded box punch shaped like an EV battery-pack cover
  (300 x 200 mm plan, 15 mm corner radius by default).

Material (woven glass or carbon fabric, per unit area, see :class:`WovenFabric`): tension
stiffness of real fabrics is 1e4-1e5 N/m, in-plane shear stiffness before locking about
0.1-5 N/m with locking at 50-60 deg (Cao et al., "Characterization of mechanical behavior of
woven fabrics: experimental methods and benchmark results", Compos. Part A 39 (2008)
1037-1053), bending rigidity 1e-5 to 1e-3 N m and areal density 0.2-0.6 kg/m^2. Training
samples tension stiffness 2e3-3e4 N/m: lower than real fabrics so the stiffness ratio to
shear stays inside what the solver was trained for; fibre strains stay below about 1 %, so
the fabric is still nearly inextensible. Tool-ply friction 0.1-0.3 (0.2 in the Yildirim and
Ozturk benchmark), blank holder pressure 1-10 kPa (about 100 N on the hemisphere blank).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.contact import Obstacle, ObstacleContact
from frontier_nedo.energy import HingeBending, MembraneNeoHookean
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import grid_sheet

from ..composites import BlankHolder, DrapeOutputs, WovenFabric
from . import device_of, pick, register

GAP = 0.002  # initial clearance between the punch top and the blank, m
CONTACT_RADIUS = 0.0015  # contact activation distance, m (about the ply thickness)


def _tool(kind: str, params: dict[str, Any], gen: torch.Generator, dev: torch.device):
    """Tool obstacles at their start position, the die opening, and the tool height."""
    clearance = pick(params, "die_clearance", gen, 0.003, 0.008)
    z = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)  # noqa: E731
    if kind == "hemisphere":
        r = 0.5 * pick(params, "punch_diameter", gen, 0.08, 0.12)
        c = -GAP - r
        tool = [Obstacle("punch", "sphere", {"center": z([0.0, 0.0, c]), "radius": r})]
        return tool, (0.0, 0.0), r + clearance, c, r
    if kind == "double_dome":
        r = 0.5 * pick(params, "dome_diameter", gen, 0.07, 0.09)
        half = 0.5 * pick(params, "dome_spacing", gen, 0.07, 0.09)
        neck = pick(params, "neck_ratio", gen, 0.6, 0.8) * r
        c = -GAP - r
        tool = [
            Obstacle("dome_a", "sphere", {"center": z([-half, 0.0, c]), "radius": r}),
            Obstacle("dome_b", "sphere", {"center": z([half, 0.0, c]), "radius": r}),
            Obstacle(
                "neck",
                "capsule",
                {
                    "a": z([-half, 0.0, c + r - neck]),
                    "b": z([half, 0.0, c + r - neck]),
                    "radius": neck,
                },
            ),
        ]
        return tool, (half, 0.0), r + clearance, c, r
    if kind == "battery_cover":
        lx = 0.5 * pick(params, "cover_length", gen, 0.24, 0.32)
        ly = 0.5 * pick(params, "cover_width", gen, 0.15, 0.22)
        round_r = pick(params, "corner_radius", gen, 0.01, 0.02)
        hz = 0.05
        c = -GAP - hz - round_r
        tool = [
            Obstacle(
                "punch",
                "box",
                {"center": z([0.0, 0.0, c]), "half": z([lx, ly, hz]), "rounding": round_r},
            )
        ]
        return tool, (lx, ly), round_r + clearance, c, hz + round_r
    raise ValueError(kind)


def _drape(kind: str, params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    tool, opening_half, opening_r, tool_z, tool_height = _tool(kind, params, gen, dev)
    default_size = {"hemisphere": 0.26, "double_dome": 0.30, "battery_cover": 0.42}[kind]
    size_x = pick(params, "blank_size", gen, 0.85 * default_size, 1.15 * default_size)
    size_y = size_x if kind == "hemisphere" else size_x * 0.8
    n = int(pick(params, "resolution", gen, 20, 34))
    ny = max(8, round(n * size_y / size_x))
    pts, tris = grid_sheet(n, ny, size_x, size_y)
    pts, tris = pts.to(dev), tris.to(dev)
    density = pick(params, "areal_density", gen, 0.2, 0.6)
    body = Body("blank", pts, triangles=tris, density=density, thickness=0.0005)
    tol = 1e-7
    edge = torch.nonzero(
        (pts[:, 0].abs() > size_x / 2 - tol) | (pts[:, 1].abs() > size_y / 2 - tol)
    ).flatten()
    body.tags["edge"] = edge
    scene = Scene([body])
    p = pts[edge, :2]
    normal = torch.where(
        (p[:, :1].abs() / size_x) >= (p[:, 1:].abs() / size_y),
        torch.stack((p[:, 0].sign(), torch.zeros_like(p[:, 0])), -1),
        torch.stack((torch.zeros_like(p[:, 0]), p[:, 1].sign()), -1),
    )

    k_fibre = pick(params, "k_fibre", gen, 2e3, 3e4, log=True)
    k_shear = pick(params, "k_shear", gen, 0.2, 5.0, log=True)
    lock = math.radians(pick(params, "lock_angle_deg", gen, 50.0, 60.0))
    orientation = math.radians(pick(params, "orientation_deg", gen, 0.0, 45.0))
    warp = (math.cos(orientation), math.sin(orientation), 0.0)
    weft = (-math.sin(orientation), math.cos(orientation), 0.0)
    membrane = MembraneNeoHookean(scene, scene.triangles, mu=0.2 * k_shear, lam=0.2 * k_shear)
    fabric = WovenFabric(
        membrane,
        warp,
        weft,
        k_fibre=k_fibre,
        k_compress=1e-3 * k_fibre,
        k_shear=k_shear,
        lock_angle=lock,
        k_lock=200.0 * k_shear,
    )
    bending = HingeBending(
        scene, scene.triangles, pick(params, "bending", gen, 1e-5, 1e-3, log=True)
    )
    friction = pick(params, "friction", gen, 0.1, 0.3)
    contact_k = 10.0 * k_fibre / CONTACT_RADIUS
    everything = torch.arange(scene.vertex_count, device=dev)
    contact = ObstacleContact(
        tool, everything, radius=CONTACT_RADIUS, stiffness=contact_k, friction=friction
    )
    holder = BlankHolder(
        scene,
        everything,
        opening_half=opening_half,
        opening_radius=opening_r,
        z_die=0.0,
        pressure=pick(params, "holder_pressure", gen, 1e3, 1e4, log=True),
        friction=friction,
        stiffness=pick(params, "holder_stiffness", gen, 1e7, 1e8, log=True),
    )
    outputs = DrapeOutputs(
        scene,
        fabric,
        bending,
        tool,
        holder,
        contact_radius=CONTACT_RADIUS,
        contact_stiffness=contact_k,
        tool_center_z=tool_z,
        edge=edge,
        edge_normal=normal,
    )
    depth = pick(params, "depth_ratio", gen, 0.5, 0.9) * tool_height
    steps = int(params.get("steps", 120))
    dt = float(params.get("dt", 0.01))
    travel = GAP + depth
    names = [o.name for o in tool]

    def controls(t: float) -> dict[str, Any]:
        s = min(t / (steps * dt), 1.0)
        off = torch.tensor([0.0, 0.0, travel * s], device=dev)
        return {f"obstacle_offset/{name}": off for name in names}

    def signal(key: str):
        return lambda x, ctx: outputs.signals(x, ctx)[key]

    signal_names = (
        "max_shear_deg",
        "max_fibre_strain",
        "min_fibre_strain",
        "wrinkle_area_fraction",
        "max_bridging_mm",
        "max_draw_in_mm",
        "punch_force_n",
        "holder_force_n",
    )
    return Problem(
        f"drape_{kind}",
        scene,
        [membrane, fabric, bending, contact, holder, outputs],
        dt=dt,
        steps=steps,
        controls=controls,
        obstacles=tool,
        quasi_static=True,
        meta={
            "domain": "composites",
            "units": "SI",
            "punch_travel_m": travel,
            "metric_prefix": "drape",
        },
        signal_fns={k: signal(k) for k in signal_names},
    )


@register("drape_hemisphere", "A hemispherical punch forms a woven blank held by a blank holder")
def drape_hemisphere(params: dict[str, Any], gen: torch.Generator) -> Problem:
    return _drape("hemisphere", params, gen)


@register(
    "drape_double_dome", "Double-dome forming of a woven blank (benchmark shape, approximated)"
)
def drape_double_dome(params: dict[str, Any], gen: torch.Generator) -> Problem:
    return _drape("double_dome", params, gen)


@register(
    "drape_battery_cover", "A rounded box punch forms a woven blank into a battery-cover shape"
)
def drape_battery_cover(params: dict[str, Any], gen: torch.Generator) -> Problem:
    return _drape("battery_cover", params, gen)
