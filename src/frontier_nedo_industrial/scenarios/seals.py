# SPDX-License-Identifier: Apache-2.0
"""Elastomer seals: O-ring in a groove, lip seal, hollow door seal, compressed by a plate.

Each seal is a straight section of its profile, extruded along x. The section ends keep
their axial position (plane strain of a long seal). A rigid top plate moves down in
quasi-static load steps and compresses the seal against the groove bottom (and the groove
side walls for the O-ring) with Coulomb friction.

Material: Mooney-Rivlin ``C10, C01`` with a volumetric term ``kappa``. For a 70 Shore A
NBR, Gent's relation between hardness and Young's modulus (A. N. Gent, "On the relation
between indentation hardness and Young's modulus", Trans. IRI 34 (1958) 46-57) gives
``E`` = 5.5 MPa, so ``C10 + C01 = E / 6`` = 0.92 MPa; ``C01 / C10`` = 0.1-0.5 is the usual
range of fitted filled rubbers, and 60 Shore A EPDM gives ``E`` = 3.6 MPa. Training samples
``C10`` 0.3-1.0 MPa. Real rubbers have ``kappa / mu`` of about 1000 (Poisson's ratio 0.4995);
the seals here use 20-100 (Poisson's ratio 0.475-0.495). Linear tetrahedra lock in volume
when ``kappa / mu`` grows, which makes the seal too stiff; at 20-100 the compression force
of a laterally free O-ring stays within about 20-50 % of Lindley's measured relation
(P. B. Lindley, "Compression characteristics of laterally-unrestrained rubber O-rings",
J. IRI 1 (1967) 202-213). Volume change is overstated, so contact pressure in a fully
confined groove is understated.

Geometry: O-ring cross-sections 1.78-5.33 mm (AS568 series), static squeeze 10-30 % and
groove width 1.3-1.5 times the cross-section (Parker O-Ring Handbook ORD 5700, static gland
design). Lip and door seal profiles are generic shapes, not a manufacturer's drawing.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.contact import Obstacle, ObstacleContact, PairContact
from frontier_nedo.energy import SolidHyperelastic
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import box_tets, orient_tets

from ..seals import AxialHold, SealOutputs, plate, wall
from . import device_of, pick, register

Inside = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Project = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]

# contact activation distance as a fraction of the mesh cell
CONTACT_FRACTION = 0.25


def extruded_profile(
    inside: Inside,
    project: Project | None,
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    cell: float,
    length: float,
    layers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tets of a profile in the (y, z) plane extruded ``length`` along x.

    Cubes of a grid are kept when their centre lies inside the profile; ``project`` then
    pulls boundary corners onto curved outlines (circles of O-rings and bulbs).
    """
    ny = max(3, math.ceil((y_range[1] - y_range[0]) / cell) + 1)
    nz = max(3, math.ceil((z_range[1] - z_range[0]) / cell) + 1)
    size = (length, y_range[1] - y_range[0], z_range[1] - z_range[0])
    pts, tets = box_tets(
        layers + 1, ny, nz, size, origin=(0.0, y_range[0], z_range[0]), dtype=torch.float64
    )
    centre = 0.5 * (pts[tets[:, 0]] + pts[tets[:, 3]])  # corners 0 and 6 of the cube
    tets = tets[inside(centre[:, 1], centre[:, 2])]
    used = tets.unique()
    remap = torch.full((pts.shape[0],), -1, dtype=torch.long)
    remap[used] = torch.arange(used.numel())
    pts, tets = pts[used].clone(), remap[tets]
    if project is not None:
        y, z = project(pts[:, 1], pts[:, 2])
        pts[:, 1], pts[:, 2] = y, z
    c = pts[tets]
    vol = torch.linalg.det((c[:, 1:] - c[:, :1]).transpose(1, 2))
    tets = tets[vol.abs() > 1e-6 * cell**3]
    tets = orient_tets(pts, tets)
    c = pts[tets]
    vol = torch.linalg.det((c[:, 1:] - c[:, :1]).transpose(1, 2))
    if (vol <= 0).any():
        raise ValueError("profile mesh has inverted tetrahedra; refine the cell size")
    used = tets.unique()
    remap = torch.full((pts.shape[0],), -1, dtype=torch.long)
    remap[used] = torch.arange(used.numel())
    return pts[used].float(), remap[tets]


def _circle(cy: float, cz: float, radius: float, inner: float = 0.0):
    def inside(y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        rho = ((y - cy).square() + (z - cz).square()).sqrt()
        return (rho <= radius) & (rho >= inner)

    def project(y: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dy, dz = y - cy, z - cz
        rho = (dy.square() + dz.square()).sqrt().clamp_min(1e-12)
        target = rho.clamp(inner, radius) if inner > 0 else rho.clamp_max(radius)
        return cy + dy * target / rho, cz + dz * target / rho

    return inside, project


def _material(params: dict[str, Any], gen: torch.Generator) -> dict[str, float]:
    c10 = pick(params, "c10", gen, 3e5, 1e6, log=True)
    c01 = c10 * pick(params, "c01_ratio", gen, 0.1, 0.5)
    mu = 2.0 * (c10 + c01)
    kappa = mu * pick(params, "kappa_ratio", gen, 20.0, 100.0, log=True)
    return {"c10": c10, "c01": c01, "kappa": kappa, "mu": mu}


def _seal_problem(
    name: str,
    pts: torch.Tensor,
    tets: torch.Tensor,
    pinned: torch.Tensor,
    params: dict[str, Any],
    gen: torch.Generator,
    *,
    height: float,
    cell: float,
    length: float,
    walls: list[Obstacle],
    self_contact: bool,
) -> Problem:
    dev = device_of(params)
    pts, tets, pinned = pts.to(dev), tets.to(dev), pinned.to(dev)
    density = 1200.0  # kg/m^3, filled NBR/EPDM
    body = Body(name, pts, tets=tets, pinned=pinned, density=density)
    scene = Scene([body])
    mat = _material(params, gen)
    solid = SolidHyperelastic(
        scene,
        scene.tets,
        model="mooney_rivlin",
        c10=mat["c10"],
        c01=mat["c01"],
        kappa=mat["kappa"],
    )
    squeeze = pick(params, "squeeze", gen, 0.1, 0.35)
    radius = CONTACT_FRACTION * cell  # contact activation distance
    # a vertex carrying pressure 2E on its cell face sits at half the activation distance,
    # so the penalty equilibrium stays outside the plate for every squeeze in range
    young = 3.0 * mat["mu"]
    k_contact = 8.0 * young * cell**2 / (3.0 * radius**2)
    gap = 2.0 * radius
    top0 = height + gap
    top = plate("top", top0, True, dev)
    bottom = plate("bottom", -radius * 0.5, False, dev)
    faces = {"top": top, "bottom": bottom} | {w.name: w for w in walls}
    friction = pick(params, "friction", gen, 0.1, 0.5)
    obstacles = [top, bottom, *walls]
    contact = ObstacleContact(
        obstacles,
        torch.arange(scene.vertex_count, device=dev),
        radius=radius,
        stiffness=k_contact,
        friction=friction,
        friction_velocity=1e-4,
    )
    xs = pts[:, 0]
    ends = torch.nonzero((xs < 1e-9) | (xs > length - 1e-9)).flatten()
    terms: list[Any] = [solid, contact, AxialHold(ends, pts, 0, 10.0 * young * cell)]
    if not bool(pinned.any()):
        # a free seal keeps its lowest line on the symmetry plane, which removes the
        # rigid sliding mode across the groove without carrying any vertical load
        line = torch.nonzero(
            (pts[:, 1].abs() < 0.5 * cell) & (pts[:, 2] < pts[:, 2].min() + 0.25 * cell)
        ).flatten()
        terms.append(AxialHold(line, pts, 1, 10.0 * young * cell))
    if self_contact:
        terms.append(
            PairContact(
                scene,
                radius=0.25 * cell,
                query_radius=0.6 * cell,
                stiffness=k_contact,
                rest_exclusion=1.5 * cell,
            )
        )
    steps = int(params.get("steps", 50))
    dt = float(params.get("dt", 0.01))
    # the faces touch when the plate is one activation distance from the seal; squeeze counts
    # from there (the penalty layer adds about radius / 2 of extra squeeze at each face)
    travel = gap - radius + squeeze * height

    def fraction(t: float) -> float:
        return min(t / (steps * dt), 1.0)

    def controls(t: float) -> dict[str, Any]:
        return {"obstacle_offset/top": torch.tensor([0.0, 0.0, -travel * fraction(t)], device=dev)}

    def compression(ctx: Any) -> torch.Tensor | float:
        # from the plate's own offset (a step input of a deployed step), not the clock
        down = -torch.as_tensor(top.offset(ctx), dtype=torch.float64)
        down = down[2] if down.ndim else down
        return (down - (gap - radius)).clamp_min(0.0) / height

    p_fluid = pick(params, "fluid_pressure", gen, 1e5, 2e6, log=True)
    outputs = SealOutputs(
        scene,
        solid,
        faces,
        contact_radius=radius,
        contact_stiffness=k_contact,
        length=length,
        slices=max(2, int(round(length / cell))),
        p_fluid=p_fluid,
        # a seal with a bonded (pinned) base can only leak across the plate it touches
        sealing_faces=("top",) if bool(scene.pinned.any()) else ("top", "bottom"),
        compression=compression,
    )
    terms.append(outputs)

    def signal(key: str):
        return lambda x, ctx: outputs.signals(x, ctx)[key]

    keys = (
        "force_n_per_mm",
        "peak_pressure_mpa",
        "contact_width_mm",
        "peak_strain",
        "leak_margin",
        "leak_path",
        "compression_pct",
    )
    return Problem(
        name,
        scene,
        terms,
        dt=dt,
        steps=steps,
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pinned],
        controls=controls,
        obstacles=obstacles,
        quasi_static=True,
        meta={
            "domain": "seals",
            "units": "SI",
            "metric_prefix": "seal",
            "squeeze": squeeze,
            "fluid_pressure_pa": p_fluid,
            "material": mat,
        },
        signal_fns={k: signal(k) for k in keys},
    )


@register("seal_oring", "An O-ring section squeezed in a rectangular groove by a cover plate")
def seal_oring(params: dict[str, Any], gen: torch.Generator) -> Problem:
    d = pick(params, "cross_section", gen, 0.00178, 0.00533)
    resolution = int(pick(params, "resolution", gen, 8, 12))
    cell = d / resolution
    radius = CONTACT_FRACTION * cell
    r = 0.5 * d
    inside, project = _circle(0.0, r + radius * 0.5, r)
    length = cell * int(params.get("layers", 4))
    pts, tets = extruded_profile(
        inside,
        project,
        (-r, r),
        (radius * 0.5, d + radius * 0.5),
        cell,
        length,
        int(params.get("layers", 4)),
    )
    width = d * pick(params, "groove_ratio", gen, 1.3, 1.5)
    size = 2.0 * d
    walls = [
        wall("wall_left", -width / 2, -1.0, size, device_of(params)),
        wall("wall_right", width / 2, 1.0, size, device_of(params)),
    ]
    # the ring is free; its bottom line stays on the symmetry plane y = 0 (see _seal_problem)
    pinned = torch.zeros(pts.shape[0], dtype=torch.bool)
    return _seal_problem(
        "seal_oring",
        pts,
        tets,
        pinned,
        params,
        gen,
        height=d + radius * 0.5,
        cell=cell,
        length=length,
        walls=walls,
        self_contact=False,
    )


@register("seal_lip", "A lip seal on a clamped base bent down by a counterface")
def seal_lip(params: dict[str, Any], gen: torch.Generator) -> Problem:
    base_w = pick(params, "base_width", gen, 0.004, 0.006)
    base_h = pick(params, "base_height", gen, 0.002, 0.003)
    lip_t = pick(params, "lip_thickness", gen, 0.0008, 0.0014)
    lip_l = pick(params, "lip_length", gen, 0.003, 0.005)
    angle = math.radians(pick(params, "lip_angle_deg", gen, 30.0, 50.0))
    cell = lip_t / int(pick(params, "resolution", gen, 3, 4))
    y0 = -0.5 * lip_t  # lip root on the base top, centred

    def inside(y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        base = (y.abs() <= base_w / 2) & (z <= base_h) & (z >= 0)
        # lip: a strip of thickness lip_t leaning towards +y at ``angle`` from vertical
        s = (z - base_h) * math.cos(angle) + (y - y0) * math.sin(angle)  # along the lip
        n = -(z - base_h) * math.sin(angle) + (y - y0) * math.cos(angle)  # across the lip
        lip = (s >= -cell) & (s <= lip_l) & (n >= 0) & (n <= lip_t) & (z >= base_h - cell)
        return base | lip

    top = base_h + lip_l * math.cos(angle) + lip_t * math.sin(angle)
    span = (-base_w / 2, max(base_w / 2, y0 + lip_l * math.sin(angle) + lip_t))
    layers = int(params.get("layers", 3))
    length = cell * layers
    pts, tets = extruded_profile(inside, None, span, (0.0, top), cell, length, layers)
    pts[:, 2] += 0.05 * cell
    pinned = pts[:, 2] < pts[:, 2].min() + 0.25 * cell  # base bonded in its housing
    return _seal_problem(
        "seal_lip",
        pts,
        tets,
        pinned,
        params,
        gen,
        height=float(pts[:, 2].max()),
        cell=cell,
        length=length,
        walls=[],
        self_contact=False,
    )


@register("seal_door", "A hollow bulb door seal on a clamped base compressed by the door")
def seal_door(params: dict[str, Any], gen: torch.Generator) -> Problem:
    ro = 0.5 * pick(params, "bulb_diameter", gen, 0.010, 0.016)
    wall_t = pick(params, "wall_thickness", gen, 0.0012, 0.002)
    ri = ro - wall_t
    base_h = pick(params, "base_height", gen, 0.0015, 0.0025)
    base_w = 1.4 * 2 * ro
    cell = wall_t / int(pick(params, "resolution", gen, 3, 4))
    cz = base_h + ro - 0.5 * wall_t
    ring_in, ring_project = _circle(0.0, cz, ro, ri)

    def inside(y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return ring_in(y, z) | ((y.abs() <= base_w / 2) & (z <= base_h) & (z >= 0))

    def project(y: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        in_base = (y.abs() <= base_w / 2 + 1e-9) & (z <= base_h + 1e-9)
        py, pz = ring_project(y, z)
        return torch.where(in_base, y, py), torch.where(in_base, z, pz)

    layers = int(params.get("layers", 3))
    length = cell * layers
    pts, tets = extruded_profile(
        inside, project, (-base_w / 2, base_w / 2), (0.0, cz + ro), cell, length, layers
    )
    pts[:, 2] += 0.05 * cell
    pinned = pts[:, 2] < pts[:, 2].min() + 0.25 * cell
    return _seal_problem(
        "seal_door",
        pts,
        tets,
        pinned,
        params,
        gen,
        height=float(pts[:, 2].max()),
        cell=cell,
        length=length,
        walls=[],
        self_contact=True,
    )
