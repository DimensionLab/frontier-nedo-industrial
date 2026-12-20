# SPDX-License-Identifier: Apache-2.0
"""Drop tests of brittle parts: a glass or ceramic tile hits a rigid floor or a foam pad.

The tile is a box of tetrahedra that fail one by one on a principal-stress criterion
(element erosion, :mod:`..terms_fracture`). It starts at first contact with the impact
surface, with the speed of a free fall from height ``H`` (``v = sqrt(2 g H)``), tilted for
edge or corner impact.

Calibrated: elastic constants and density of the materials; impact speed. Not calibrated:
tensile strength of real glass and ceramics depends on surface flaws and loading rate and
scatters widely; the values below are typical design-level strengths, not a statistical
fracture model. Crack paths follow mesh faces. Implicit Euler with steps of microseconds
damps stress waves, so peak stresses are lower than in an explicit dynamics code and the
predicted fragment counts are indicative only. Failed elements keep their mass and a tiny
stiffness, so fragments stay loosely tied and do not fly apart; fragments do not collide
with each other.

Materials:
- soda-lime glass: E = 70 GPa, nu = 0.22, rho = 2500 kg/m^3, tensile strength 30-100 MPa
  (Haldimann, Luible, Overend, *Structural Use of Glass*, IABSE 2008, ch. 2-3);
- 96 % alumina: E = 300-370 GPa, nu = 0.21, rho = 3720 kg/m^3, flexural strength
  250-350 MPa (manufacturer data sheets for 96 % Al2O3, e.g. CoorsTek ADS-96R);
- packaging foam (EPS 20-40 kg/m^3 or PE foam): E = 1-10 MPa, nu = 0.1
  (EN 13163 grades and Gibson and Ashby, *Cellular Solids*, 2nd ed., ch. 5).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.contact import Obstacle, ObstacleContact, PairContact
from frontier_nedo.energy import SolidHyperelastic
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import box_tets

from ..fracture import FractureOutputs, TetErosion
from . import device_of, pick, register

MATERIALS = {
    "glass": {"young": (70e9, 70e9), "poisson": 0.22, "density": 2500.0, "strength": (3e7, 1e8)},
    "ceramic": {
        "young": (3.0e11, 3.7e11),
        "poisson": 0.21,
        "density": 3720.0,
        "strength": (2.5e8, 3.5e8),
    },
}
CONTACT_RADIUS = 2e-4  # m


def _rotation(tilt_x: float, tilt_y: float) -> torch.Tensor:
    cx, sx, cy, sy = math.cos(tilt_x), math.sin(tilt_x), math.cos(tilt_y), math.sin(tilt_y)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float64)
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float64)
    return ry @ rx


def _drop(name: str, material: str, foam: bool, params: dict[str, Any], gen) -> Problem:
    dev = device_of(params)
    mat = MATERIALS[material]
    young = pick(params, "young", gen, *mat["young"])
    nu = float(mat["poisson"])
    strength = pick(params, "strength", gen, *mat["strength"], log=True)
    lx = pick(params, "length", gen, 0.06, 0.12)
    ly = lx * pick(params, "aspect", gen, 0.5, 0.8)
    lz = pick(params, "thickness", gen, 0.004, 0.010)
    nx = int(pick(params, "resolution", gen, 7, 11))
    ny = max(3, round(nx * ly / lx))
    nz = int(params.get("layers", 3))
    pts, tets = box_tets(
        nx, ny, nz, (lx, ly, lz), origin=(-lx / 2, -ly / 2, -lz / 2), dtype=torch.float64
    )
    rot = _rotation(
        math.radians(pick(params, "tilt_x_deg", gen, 0.0, 20.0)),
        math.radians(pick(params, "tilt_y_deg", gen, 0.0, 30.0)),
    )
    pts = pts @ rot.T
    cell = min(lx / (nx - 1), ly / (ny - 1), lz / (nz - 1))
    gravity = 9.81
    height = pick(params, "drop_height", gen, 0.2, 1.5)
    speed = math.sqrt(2.0 * gravity * height)

    bodies: list[Body] = []
    foam_top = 0.0
    foam_young = 0.0
    fx = 0.0
    fpts = ftets = torch.empty(0)
    if foam:
        fx, fy = 1.4 * lx, 1.4 * ly
        fz = pick(params, "foam_thickness", gen, 0.015, 0.04)
        foam_young = pick(params, "foam_young", gen, 1e6, 1e7, log=True)
        fpts, ftets = box_tets(
            7, 5, 4, (fx, fy, fz), origin=(-fx / 2, -fy / 2, CONTACT_RADIUS), dtype=torch.float64
        )
        foam_top = CONTACT_RADIUS + fz
    # the lowest point starts at the contact activation distance, so impact begins at once
    lift = foam_top + (3.0 if foam else 1.0) * CONTACT_RADIUS - float(pts[:, 2].min())
    pts[:, 2] += lift
    part = Body("part", pts.float().to(dev), tets=tets.to(dev), density=float(mat["density"]))
    bodies.append(part)
    if foam:
        bodies.append(Body("foam", fpts.float().to(dev), tets=ftets.to(dev), density=30.0))
    scene = Scene(bodies)

    mu, lam = lame(young, nu)
    tet_count = tets.shape[0]
    solid = SolidHyperelastic(scene, scene.tets[:tet_count], mu=mu, lam=lam)
    erosion = TetErosion(solid, strength=strength)
    floor = Obstacle(
        "floor",
        "plane",
        {
            "point": torch.tensor([0.0, 0.0, 0.0], device=dev),
            "normal": torch.tensor([0.0, 0.0, 1.0], device=dev),
        },
    )
    k_floor = young * cell / (3.0 * CONTACT_RADIUS)
    terms: list[Any] = [
        erosion,  # before the solid: it sets the solid's stiffness for the step
        solid,
        ObstacleContact(
            [floor],
            torch.arange(scene.vertex_count, device=dev),
            radius=CONTACT_RADIUS,
            stiffness=k_floor,
            friction=pick(params, "friction", gen, 0.2, 0.5),
            friction_velocity=1e-3,
        ),
    ]
    if foam:
        fmu, flam = lame(foam_young, 0.1)
        terms.append(SolidHyperelastic(scene, scene.tets[tet_count:], mu=fmu, lam=flam))
        r_pair = 3.0 * CONTACT_RADIUS
        pc = PairContact(
            scene,
            radius=r_pair,
            query_radius=2.0 * r_pair,
            stiffness=0.1 * foam_young * (fx / 6.0) / (3.0 * r_pair),
            rest_exclusion=2.0 * cell,
        )
        terms.append(pc)
    outputs = FractureOutputs(scene, erosion)
    terms.append(outputs)
    velocity = torch.zeros_like(scene.rest)
    velocity[: pts.shape[0], 2] = -speed

    def signal(key: str):
        return lambda x, ctx: outputs.signals(x, ctx)[key]

    keys = (
        "fragments",
        "fragments_over_1pct",
        "largest_fragment_pct",
        "failed_elements",
        "crack_initiation_ms",
        "peak_stress_mpa",
        "max_principal_stress_mpa",
    )
    return Problem(
        name,
        scene,
        terms,
        dt=float(params.get("dt", 5e-6)),
        steps=int(params.get("steps", 80)),
        gravity=(0.0, 0.0, -gravity),
        initial_velocity=velocity,
        obstacles=[floor],
        meta={
            "domain": "fracture",
            "units": "SI",
            "metric_prefix": "fracture",
            "material": material,
            "impact_speed_m_s": speed,
            "strength_pa": strength,
            "young_pa": young,
        },
        signal_fns={k: signal(k) for k in keys},
    )


def lame(young: float, nu: float) -> tuple[float, float]:
    """Parameters for the stable Neo-Hookean solid that give ``young`` and ``nu`` at small
    strain. Without the log term it linearises to the Lame pair ``(mu, lam - mu)`` (Smith et
    al. 2018), so ``lam + mu`` is passed."""
    mu = young / (2.0 * (1.0 + nu))
    lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam + mu


@register("drop_glass", "A glass tile dropped on a rigid floor, cracking along element faces")
def drop_glass(params: dict[str, Any], gen: torch.Generator) -> Problem:
    return _drop("drop_glass", "glass", False, params, gen)


@register("drop_ceramic", "An alumina tile dropped on a rigid floor, cracking along element faces")
def drop_ceramic(params: dict[str, Any], gen: torch.Generator) -> Problem:
    return _drop("drop_ceramic", "ceramic", False, params, gen)


@register("drop_glass_foam", "A glass tile dropped on a packaging foam pad lying on the floor")
def drop_glass_foam(params: dict[str, Any], gen: torch.Generator) -> Problem:
    return _drop("drop_glass_foam", "glass", True, params, gen)
