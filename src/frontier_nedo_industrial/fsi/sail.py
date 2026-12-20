# SPDX-License-Identifier: Apache-2.0
"""A framed sail panel under wind: the membrane case of the hybrid FSI study.

``industrial/sail_panel`` is a rectangular PVC-coated polyester membrane, chord ``c`` along
the wind (x) and span ``b`` (y), clamped in a frame and prestressed by stretching the frame,
with the wind at a small incidence ``alpha`` from above: ``U = U (cos alpha, 0, -sin alpha)``.
The wind load bulges the membrane, the bulge is camber, and camber raises the load: two-way
coupling matters, unlike for a flat-plate load.

The pressure model is chosen with ``params["pressure"]``:

- ``"panel"`` (default): the vortex-lattice method of :mod:`.panel` on the current load
  shape (attached potential flow; valid below stall, about 10 to 15 degrees);
- ``"flat_plate"``: :class:`frontier_nedo.pressure.FlatPlatePressure`, shape-independent
  apart from the panel normals;
- an object in ``params["_pressure_model"]``: for example :class:`.surrogate.SurrogatePressure`
  with a field model trained on panel-method data.

Material as in :mod:`..scenarios.membrane` (Forster and Mollaert 2004): tensile stiffness
``E t`` 200 kN/m to 1.2 MN/m, areal mass 0.9 kg/m^2, isotropic membrane. Steps are load
steps: the wind ramps up over ``ramp_steps`` and then holds.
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

from ..scenarios import device_of, pick, register
from .panel import vortex_lattice

RHO_AIR = 1.225  # kg/m^3, ISA sea level


def wind_vector(incidence_deg: float) -> tuple[float, float, float]:
    a = math.radians(incidence_deg)
    return (math.cos(a), 0.0, -math.sin(a))


class PanelPressure:
    """Vortex-lattice pressure on a structured sheet from :func:`grid_sheet`.

    ``grid`` (nc + 1, ns + 1) holds the vertex index of every grid node (chord first). Each
    quad's pressure jump goes to both of its triangles. The dynamic pressure uses the control
    ``wind_speed`` (default ``speed``).
    """

    def __init__(
        self,
        grid: torch.Tensor,
        triangles: torch.Tensor,
        incidence_deg: float,
        *,
        speed: float = 10.0,
        rho: float = RHO_AIR,
    ) -> None:
        self.grid, self.speed, self.rho = grid, speed, rho
        self.incidence_deg = incidence_deg
        self.wind = torch.tensor(wind_vector(incidence_deg), dtype=torch.float64)
        self.quad_of_triangle = _quad_of_triangle(grid, triangles)

    def dcp(self, shape: torch.Tensor) -> torch.Tensor:
        """Pressure-jump coefficient per triangle (along the quad normal) on ``shape``. The
        panel method runs in float64 on the CPU, whatever device the structure is on."""
        result = vortex_lattice(shape.detach().cpu().double()[self.grid.cpu()], self.wind)
        return result["dcp"][self.quad_of_triangle.cpu()]

    def pressure_on(
        self, shape: torch.Tensor, triangles: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        u = float(ctx.controls.get("wind_speed", self.speed))
        return (0.5 * self.rho * u * u * self.dcp(shape)).to(shape)

    def pressure(
        self, centroids: torch.Tensor, normals: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        raise NotImplementedError("the panel method needs the whole surface (pressure_on)")


def attach_physics(model: Any, physics: PressureModel, **conditions: float) -> None:
    """Give a field model (:class:`.surrogate.SurrogatePressure`) the scenario's physics
    pressure model as its fallback and the scenario's values of the model's conditions."""
    if getattr(model, "fallback", "") is None:
        model.fallback = physics
    known = getattr(model, "conditions", None)
    if isinstance(known, dict):
        known.update({k: float(v) for k, v in conditions.items() if k in known})


def _quad_of_triangle(grid: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
    """Quad index (row-major over the grid's cells) of each triangle."""
    nc, ns = grid.shape[0] - 1, grid.shape[1] - 1
    node_row = torch.empty(int(grid.max()) + 1, dtype=torch.long)
    node_col = torch.empty_like(node_row)
    rows, cols = torch.meshgrid(torch.arange(nc + 1), torch.arange(ns + 1), indexing="ij")
    node_row[grid.flatten()] = rows.flatten()
    node_col[grid.flatten()] = cols.flatten()
    t = triangles.cpu()
    i = node_row[t].min(1).values.clamp_max(nc - 1)
    j = node_col[t].min(1).values.clamp_max(ns - 1)
    return i * ns + j


@register("sail_panel", "A framed sail panel bulging under wind; panel-method or surrogate load")
def sail_panel(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    chord = pick(params, "chord", gen, 1.0, 3.0)
    span = chord * pick(params, "aspect", gen, 0.5, 2.0)
    nc = int(pick(params, "resolution", gen, 12, 18))
    ns = max(6, round(nc * span / chord))
    pts, tris = grid_sheet(nc, ns, chord, span, z=0.0)
    grid = torch.arange(nc * ns).reshape(nc, ns)
    pts, tris = pts.to(dev), tris.to(dev)
    edge = (pts[:, 0].abs() > chord / 2 - 1e-6) | (pts[:, 1].abs() > span / 2 - 1e-6)
    body = Body("sail", pts, triangles=tris, pinned=edge, density=0.9)
    scene = Scene([body])
    et = pick(params, "tensile_stiffness", gen, 2e5, 1.2e6, log=True)  # N/m
    nu = 0.3
    mu, lam = et / (2 * (1 + nu)), et * nu / (1 - nu * nu)  # plane-stress surface Lame
    prestretch = pick(params, "prestretch", gen, 0.002, 0.01)
    frame = pts.clone()
    frame[:, :2] *= 1.0 + prestretch
    speed = pick(params, "wind_speed", gen, 5.0, 25.0)
    incidence = pick(params, "incidence_deg", gen, 4.0, 12.0)
    choice = params.get("_pressure_model") or params.get("pressure", "panel")
    model: PressureModel
    if choice == "panel":
        model = PanelPressure(grid, tris.cpu(), incidence, speed=speed)
    elif choice == "flat_plate":
        model = FlatPlatePressure(wind_vector(incidence), speed=speed)
    elif isinstance(choice, str):
        raise ValueError(f"pressure must be 'panel' or 'flat_plate', got {choice!r}")
    else:
        model = choice
        attach_physics(
            model, PanelPressure(grid, tris.cpu(), incidence, speed=speed), incidence_deg=incidence
        )
    load = SurfacePressureLoad(
        scene, scene.triangles, model, follow=bool(params.get("follow", True))
    )
    ramp = int(params.get("ramp_steps", 4))
    live: dict[str, Any] = {}

    def controls(t: float) -> dict[str, Any]:
        out: dict[str, Any] = {
            "load_scale": min(1.0, t / ramp),
            "wind_speed": speed,
            "incidence_deg": incidence,
        }
        out.update(live)
        return out

    terms = [
        MembraneNeoHookean(scene, scene.triangles, mu, lam + mu),
        HingeBending(scene, scene.triangles, float(params.get("bending", 1e-3))),
        load,
    ]
    wind = torch.tensor(wind_vector(incidence))
    lift = torch.tensor([math.sin(math.radians(incidence)), 0.0, math.cos(math.radians(incidence))])
    q_area = 0.5 * RHO_AIR * speed**2 * chord * span

    def max_deflection(x: torch.Tensor, ctx: StepContext) -> float:
        return float((x[:, 2] - pts[:, 2].to(x)).abs().max())

    def force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return load.nodal_forces(x, ctx).sum(0).double().cpu()

    def total_load(x: torch.Tensor, ctx: StepContext) -> float:
        return float(force(x, ctx).norm())

    def lift_coefficient(x: torch.Tensor, ctx: StepContext) -> float:
        # the wind blows from above, so the aerodynamic force points down: report it positive
        return -float(force(x, ctx) @ lift.double()) / q_area

    def drag_coefficient(x: torch.Tensor, ctx: StepContext) -> float:
        return float(force(x, ctx) @ wind.double()) / q_area

    return Problem(
        "sail_panel",
        scene,
        terms,
        dt=1.0,
        steps=int(params.get("steps", 10)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: frame[edge],
        initial_positions=frame.clone(),
        controls=controls,
        quasi_static=True,
        signal_fns={
            "max_deflection_m": max_deflection,
            "camber_pct": lambda x, ctx: 100.0 * max_deflection(x, ctx) / chord,
            "total_load_N": total_load,
            "lift_coefficient": lift_coefficient,
            "drag_coefficient": drag_coefficient,
        },
        meta={
            "domain": "fsi",
            "reference": "newton",
            "units": "SI",
            "sail": {
                "chord_m": chord,
                "span_m": span,
                "grid": [nc, ns],
                "tensile_stiffness_N_per_m": et,
                "prestretch": prestretch,
                "wind_speed_m_per_s": speed,
                "incidence_deg": incidence,
                "pressure": choice if isinstance(choice, str) else type(choice).__name__,
            },
            "live_controls": live,
        },
    )
