# SPDX-License-Identifier: Apache-2.0
"""A single-axis solar tracker table under wind, at a stow angle: the second FSI case.

``industrial/solar_tracker`` is one tracker table: a glass-glass PV module surface of chord
``c`` (across the torque tube, along the wind x) and span ``L`` (along the tube, y), tilted
to the stow angle ``beta`` with the leading edge up. The torque tube runs along the table's
centre line: its nodes are fixed in place but the table may rotate about it. The drive and
the tube's torsion are one rotational spring ``k_theta`` (N m/rad per table), spread along
the span as zero-length springs at the leading and trailing edges. The wind is horizontal,
``U = (U, 0, 0)``.

The aerodynamic centre lies ahead of the tube, so the wind moment raises the tilt, and the
raised tilt raises the load: one-way coupling misses this. For a rigid table it is the
torsional divergence of a wing: ``theta = theta_one_way / (1 - q / q_D)`` with
``q_D = k_theta / (dM/dtheta / q)``, which the tests check.

Pressure model, ``params["pressure"]``:

- ``"panel"``: the vortex-lattice method of :mod:`.panel` (attached flow; stow angles up to
  about 12 degrees);
- ``"separated"``: :class:`SeparatedPlatePressure`, a strip model of a stalled flat plate for
  high stow angles (design level, see its limits);
- ``"auto"`` (default): panel up to 12 degrees, separated above;
- an object in ``params["_pressure_model"]``.

Structure: glass-glass module of 2 x 3.2 mm glass, ``E = 70 GPa`` (soda-lime glass,
EN 572-1), treated as one plate of bending stiffness ``D`` (default 1.6 kN m, the
monolithic value for 6.4 mm) and membrane stiffness ``E t``. Frames, purlins, the module
gaps, the ground and self-weight are not modelled.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.energy import HingeBending, MembraneNeoHookean, Springs, StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.pressure import PressureModel, SurfacePressureLoad, face_geometry
from frontier_nedo.shapes import grid_sheet

from ..scenarios import device_of, pick, register
from .sail import RHO_AIR, PanelPressure, attach_physics

PANEL_LIMIT_DEG = 12.0


def normal_force_coefficient(alpha: float, cd90: float = 1.17) -> float:
    """Normal-force coefficient of a stalled flat plate, ``cd90 sin a / (0.56 + 0.44 sin a)``
    (Lindenburg 2003, ECN-C--03-025), with ``cd90`` = 1.17 for a square plate (Hoerner)."""
    s = math.sin(abs(alpha))
    return cd90 * s / (0.56 + 0.44 * s)


def centre_of_pressure(alpha: float) -> float:
    """Assumed chordwise centre of pressure ``x_cp / c = 0.5 - 0.25 cos a``: a quarter chord
    in attached flow, mid-chord for a plate normal to the flow. An interpolation, not a fit."""
    return 0.5 - 0.25 * math.cos(alpha)


class SeparatedPlatePressure:
    """Stalled flat-plate strips: per spanwise strip, the incidence from the strip's mean
    normal on the load shape, the normal force from :func:`normal_force_coefficient`, spread
    linearly along the chord with its centroid at :func:`centre_of_pressure`.

    ``xi`` (F,) is each face's rest chord position from the leading edge (0 to 1), ``strip``
    (F,) its spanwise strip. The pressure pushes the surface downwind.
    """

    def __init__(
        self,
        xi: torch.Tensor,
        strip: torch.Tensor,
        wind: tuple[float, float, float] = (1.0, 0.0, 0.0),
        *,
        speed: float = 10.0,
        rho: float = RHO_AIR,
    ) -> None:
        self.xi, self.strip = xi.double(), strip
        self.strips = int(strip.max()) + 1
        self.wind = torch.tensor(wind, dtype=torch.float64)
        self.speed, self.rho = speed, rho

    def pressure_on(
        self, shape: torch.Tensor, triangles: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        _, normals, area = face_geometry(shape.detach().double(), triangles)
        u = float(ctx.controls.get("wind_speed", self.speed))
        q = 0.5 * self.rho * u * u
        strip = self.strip.to(normals.device)
        mean = torch.zeros(self.strips, 3, dtype=normals.dtype, device=normals.device)
        mean.index_add_(0, strip, normals * area[:, None])
        mean = torch.nn.functional.normalize(mean, dim=-1)
        cos_n = mean @ self.wind.to(mean)
        dp = torch.empty_like(area)
        for j in range(self.strips):
            alpha = math.asin(min(1.0, abs(float(cos_n[j]))))
            cn, xcp = normal_force_coefficient(alpha), centre_of_pressure(alpha)
            b = 12.0 * (xcp - 0.5)
            a = 1.0 - b / 2.0
            on = strip == j
            # each face's normal may differ in sign from the strip's: push downwind
            sign = torch.sign(normals[on] @ self.wind.to(normals))
            dp[on] = q * cn * (a + b * self.xi.to(dp)[on]) * sign
        return dp.to(shape)

    def pressure(
        self, centroids: torch.Tensor, normals: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        raise NotImplementedError("the strip model needs the whole surface (pressure_on)")


def tilt_of(x: torch.Tensor, leading: torch.Tensor, trailing: torch.Tensor) -> torch.Tensor:
    """Tilt (rad) of each spanwise station: the leading edge's rise over the chord."""
    d = x[leading] - x[trailing]
    return torch.atan2(d[:, 2], -d[:, 0])


@register("solar_tracker", "A solar tracker table on a torsionally flexible tube at stow, in wind")
def solar_tracker(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    chord = pick(params, "chord", gen, 2.0, 4.5)  # one module in portrait to two
    span = pick(params, "span", gen, 4.0, 8.0)
    nc = int(pick(params, "resolution", gen, 9, 13)) | 1  # odd: a node row on the tube
    ns = max(5, round(nc * span / chord))
    stow = pick(params, "stow_deg", gen, 0.0, 60.0)
    speed = pick(params, "wind_speed", gen, 10.0, 35.0)
    k_theta = pick(params, "torsional_stiffness", gen, 1e4, 1e5, log=True)  # N m/rad
    d_plate = pick(params, "plate_bending_stiffness", gen, 800.0, 3000.0, log=True)  # N m
    et = pick(params, "plate_tensile_stiffness", gen, 2e8, 6e8, log=True)  # N/m
    flat, tris = grid_sheet(nc, ns, chord, span, z=0.0)
    beta = math.radians(stow)
    pts = flat.clone()
    pts[:, 0] = flat[:, 0] * math.cos(beta)
    pts[:, 2] = -flat[:, 0] * math.sin(beta)  # leading edge (x < 0) up
    grid = torch.arange(nc * ns).reshape(nc, ns)
    tube = grid[nc // 2]
    leading, trailing = grid[0], grid[-1]
    pts, tris = pts.to(dev), tris.to(dev)
    pinned = torch.zeros(nc * ns, dtype=torch.bool, device=dev)
    pinned[tube.to(dev)] = True
    body = Body("table", pts, triangles=tris, pinned=pinned, density=12.0)
    scene = Scene([body])
    nu = 0.23  # soda-lime glass
    mu, lam = et / (2 * (1 + nu)), et * nu / (1 - nu * nu)
    edges = torch.cat((leading, trailing)).to(dev)
    # 2 springs per station, lever c/2: k_theta = ns * 2 * k (c/2)^2
    k_spring = 2.0 * k_theta / (ns * chord**2)
    mount = Springs(anchors=pts[edges].clone(), anchor_vertices=edges, stiffness=k_spring)

    choice = params.get("_pressure_model") or params.get("pressure", "auto")
    if choice == "auto":
        choice = "panel" if stow <= PANEL_LIMIT_DEG else "separated"

    def physics(kind: str) -> PressureModel:
        if kind == "panel":
            return PanelPressure(grid, tris.cpu(), 0.0, speed=speed)
        c = flat[tris.cpu()].mean(1)
        xi = (c[:, 0] + chord / 2) / chord
        strip = ((c[:, 1] + span / 2) / span * (ns - 1)).floor().long().clamp(0, ns - 2)
        return SeparatedPlatePressure(xi, strip, speed=speed)

    model: PressureModel
    if choice in ("panel", "separated"):
        model = physics(str(choice))
    elif isinstance(choice, str):
        raise ValueError(f"pressure must be 'auto', 'panel' or 'separated', got {choice!r}")
    else:
        model = choice
        attach_physics(
            model, physics("panel" if stow <= PANEL_LIMIT_DEG else "separated"), stow_deg=stow
        )
    load = SurfacePressureLoad(scene, scene.triangles, model, follow=True)
    ramp = int(params.get("ramp_steps", 3))
    live: dict[str, Any] = {}

    def controls(t: float) -> dict[str, Any]:
        out: dict[str, Any] = {"load_scale": min(1.0, t / ramp), "wind_speed": speed}
        out.update(live)
        return out

    terms = [
        MembraneNeoHookean(scene, scene.triangles, mu, lam + mu),
        HingeBending(scene, scene.triangles, d_plate),
        mount,
        load,
    ]
    q_area = 0.5 * RHO_AIR * speed**2 * chord * span
    lead, trail = leading.to(dev), trailing.to(dev)

    def force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return load.nodal_forces(x, ctx).double()

    def tilt_deg(x: torch.Tensor, ctx: StepContext) -> float:
        return math.degrees(float(tilt_of(x.double(), lead, trail).mean()))

    def twist_max_deg(x: torch.Tensor, ctx: StepContext) -> float:
        return math.degrees(float(tilt_of(x.double(), lead, trail).max())) - stow

    def hinge_moment(x: torch.Tensor, ctx: StepContext) -> float:
        # moment about the tube (+y raises the tilt): sum of z f_x - x f_z
        f, p = force(x, ctx), x.double()
        return float((p[:, 2] * f[:, 0] - p[:, 0] * f[:, 2]).sum())

    def max_deflection(x: torch.Tensor, ctx: StepContext) -> float:
        return float((x.double() - pts.double().to(x.device)).norm(dim=-1).max())

    return Problem(
        "solar_tracker",
        scene,
        terms,
        dt=1.0,
        steps=int(params.get("steps", 6)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pinned],
        controls=controls,
        quasi_static=True,
        signal_fns={
            "tilt_deg": tilt_deg,
            "twist_deg": lambda x, ctx: tilt_deg(x, ctx) - stow,
            "twist_max_deg": twist_max_deg,
            "hinge_moment_Nm": hinge_moment,
            "moment_coefficient": lambda x, ctx: hinge_moment(x, ctx) / (q_area * chord),
            "total_load_N": lambda x, ctx: float(force(x, ctx).sum(0).norm()),
            "force_coefficient": lambda x, ctx: float(force(x, ctx).sum(0).norm()) / q_area,
            "max_displacement_m": max_deflection,
        },
        meta={
            "domain": "fsi",
            "reference": "newton",
            "units": "SI",
            "tracker": {
                "chord_m": chord,
                "span_m": span,
                "grid": [nc, ns],
                "stow_deg": stow,
                "wind_speed_m_per_s": speed,
                "torsional_stiffness_Nm_per_rad": k_theta,
                "plate_bending_stiffness_Nm": d_plate,
                "pressure": choice if isinstance(choice, str) else type(choice).__name__,
            },
            "live_controls": live,
        },
    )
