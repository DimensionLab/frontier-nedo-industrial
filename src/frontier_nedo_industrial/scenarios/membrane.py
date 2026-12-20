# SPDX-License-Identifier: Apache-2.0
"""Coupled loads: a framed fabric membrane under wind pressure.

``membrane_wind`` is a rectangular PVC-coated polyester membrane, clamped in a frame and
prestressed by stretching the frame 0.2 to 1 %, loaded by wind at an incidence angle. The
pressure model is :class:`..terms_aero.FlatPlatePressure` (analytic quasi-steady flat
plate, ``dp = 1/2 rho U^2 C_D90 sin(alpha)``) unless a :class:`..terms_aero.PressureModel`
is passed in ``params["_pressure_model"]``. The load follows the shape: in training it is
lagged by one step, in :func:`..coupling.coupled_rollout` it is iterated to convergence.

Material: type II PVC-polyester fabric, tensile stiffness ``E t`` about 600 kN/m, areal
mass 0.9 kg/m^2 (ranges in Forster and Mollaert 2004, *European Design Guide for Tensile
Surface Structures*, ch. 4). The isotropic membrane model ignores the warp/weft difference.
Steps are quasi-static: the wind speed ramps up over the first steps and then holds.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.energy import HingeBending, MembraneNeoHookean, StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.pressure import FlatPlatePressure, PressureModel, SurfacePressureLoad
from frontier_nedo.shapes import grid_sheet

from . import device_of, pick, register


@register("membrane_wind", "A framed fabric membrane deflecting under follower wind pressure")
def membrane_wind(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    sx = pick(params, "size_x", gen, 1.0, 4.0)
    sy = sx * pick(params, "aspect", gen, 0.5, 1.0)
    n = int(pick(params, "resolution", gen, 12, 24))
    ny = max(5, round(n * sy / sx))
    pts, tris = grid_sheet(n, ny, sx, sy, z=0.0)
    pts, tris = pts.to(dev), tris.to(dev)
    edge = (pts[:, 0].abs() > sx / 2 - 1e-6) | (pts[:, 1].abs() > sy / 2 - 1e-6)
    body = Body("membrane", pts, triangles=tris, pinned=edge, density=0.9)
    scene = Scene([body])
    et = pick(params, "tensile_stiffness", gen, 2e5, 1.2e6, log=True)  # N/m
    nu = 0.3
    mu, lam = et / (2 * (1 + nu)), et * nu / (1 - nu * nu)  # plane-stress surface Lame
    prestretch = pick(params, "prestretch", gen, 0.002, 0.01)
    frame = pts.clone()
    frame[:, :2] *= 1.0 + prestretch
    speed = pick(params, "wind_speed", gen, 5.0, 30.0)
    incidence = math.radians(pick(params, "incidence_deg", gen, 20.0, 90.0))
    wind = (math.cos(incidence), 0.0, -math.sin(incidence))
    model: PressureModel = params.get("_pressure_model") or FlatPlatePressure(wind, speed=speed)
    load = SurfacePressureLoad(
        scene, scene.triangles, model, follow=bool(params.get("follow", True))
    )
    ramp = int(params.get("ramp_steps", 6))
    live: dict[str, Any] = {}

    def controls(t: float) -> dict[str, Any]:
        out: dict[str, Any] = {"load_scale": min(1.0, t / ramp), "wind_speed": speed}
        out.update(live)
        return out

    terms = [
        MembraneNeoHookean(scene, scene.triangles, mu, lam + mu),
        HingeBending(scene, scene.triangles, float(params.get("bending", 1e-3))),
        load,
    ]
    centre = int((pts[:, :2].norm(dim=-1)).argmin())
    area = sx * sy

    def max_deflection(x: torch.Tensor, ctx: StepContext) -> float:
        return float((x[:, 2] - pts[:, 2].to(x)).abs().max())

    def centre_deflection(x: torch.Tensor, ctx: StepContext) -> float:
        return float(x[centre, 2] - pts[centre, 2])

    def total_load(x: torch.Tensor, ctx: StepContext) -> float:
        return float(load.nodal_forces(x, ctx).sum(0).norm())

    return Problem(
        "membrane_wind",
        scene,
        terms,
        dt=1.0,
        steps=int(params.get("steps", 12)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: frame[edge],
        initial_positions=frame.clone(),
        controls=controls,
        quasi_static=True,
        signal_fns={
            "max_deflection_m": max_deflection,
            "centre_deflection_m": centre_deflection,
            "total_load_N": total_load,
        },
        meta={
            "domain": "coupled",
            "reference": "newton",
            "units": "SI",
            "membrane": {
                "size_m": [sx, sy],
                "tensile_stiffness_N_per_m": et,
                "prestretch": prestretch,
                "wind_speed_m_per_s": speed,
                "incidence_deg": math.degrees(incidence),
                "rigid_plate_force_N": 0.5 * 1.225 * speed**2 * 1.17 * math.sin(incidence) * area,
            },
            "live_controls": live,
        },
    )
