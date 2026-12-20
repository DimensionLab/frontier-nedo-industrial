# SPDX-License-Identifier: Apache-2.0
"""Structures: a SIMP design domain relaxed to static equilibrium under a movable load.

``simp_cantilever`` is a box of tetrahedra (six per voxel) clamped at one end, with a
patch load on the free end. Each voxel has a density ``rho`` that scales its stiffness by
``e_min + (1 - e_min) rho^3`` (modified SIMP). Training samples random density fields,
from smooth blobs to near-binary layouts, random load positions and directions, and
materials from polymers to aluminium. The load size is chosen so the solid beam deflects
0.1 to 1 % of its length, the small-strain range of a real part.

Steps are quasi-static load steps (``dt = 1 s``, no gravity): the inertia term only keeps
each step a well-posed minimisation. Default material: PLA for 3D-printed brackets,
``E = 3.5 GPa``, ``nu = 0.36`` (typical datasheet values for printed PLA, e.g. Farah et al.
2016, Adv. Drug Deliv. Rev. 107, 367, table 2), density 1240 kg/m^3.

The stable Neo-Hookean energy without its log term linearises to the Lame pair
``(mu, lam - mu)``, so the solid is built with ``lam + mu`` to have the stated ``E`` and
``nu`` at small strain (the same holds for the actuator and the membrane scenarios).
"""

from __future__ import annotations

from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.energy import PointLoads, SolidHyperelastic
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.shapes import box_tets

from . import device_of, pick, register

PENAL = 3.0


def patch_vertices(rest: torch.Tensor, point: torch.Tensor, radius: float) -> torch.Tensor:
    """Vertices within ``radius`` of ``point``; at least the nearest one."""
    d = (rest - point.to(rest)).norm(dim=-1)
    idx = torch.nonzero(d <= radius).flatten()
    return idx if idx.numel() else d.argmin().reshape(1)


def patch_load(
    rest: torch.Tensor, point: torch.Tensor, radius: float, force: torch.Tensor
) -> torch.Tensor:
    """Vertex forces (N, 3): ``force`` (N) split equally over the patch around ``point``."""
    idx = patch_vertices(rest, point, radius)
    f = rest.new_zeros(rest.shape)
    f[idx] = force.to(rest) / idx.numel()
    return f


def random_density(
    cells: tuple[int, int, int], gen: torch.Generator, volfrac: float, sharpness: float
) -> torch.Tensor:
    """A smooth random density field on the voxel grid, mean near ``volfrac``.

    ``sharpness`` 0 gives a uniform field, large values a near-binary layout.
    """
    coarse = torch.rand((1, 1, 3, 3, 3), generator=gen, dtype=torch.float64)
    field = torch.nn.functional.interpolate(coarse, size=cells, mode="trilinear")[0, 0]
    field = (field - field.mean()) / field.std().clamp_min(1e-9)
    shift = torch.special.logit(torch.tensor(volfrac, dtype=torch.float64))
    rho = torch.sigmoid(sharpness * field + shift)
    return rho.flatten().clamp(1e-3, 1.0)


def cube_index_of_tet(tets: int, cells: tuple[int, int, int]) -> torch.Tensor:
    n = cells[0] * cells[1] * cells[2]
    return torch.arange(tets) % n


@register(
    "simp_cantilever",
    "A SIMP design domain (voxel densities) clamped at one end, relaxed under an end load",
)
def simp_cantilever(params: dict[str, Any], gen: torch.Generator) -> Problem:
    dev = device_of(params)
    length = pick(params, "length", gen, 0.08, 0.16)
    height = length * pick(params, "aspect", gen, 0.25, 0.5)
    width = length * pick(params, "depth", gen, 0.1, 0.25)
    nx = int(pick(params, "resolution", gen, 13, 25))
    ny = max(3, round(nx * height / length) + 1)
    nz = max(2, round(nx * width / length) + 1)
    pts, tets = box_tets(nx, ny, nz, (length, height, width), origin=(0.0, 0.0, 0.0))
    pts, tets = pts.to(dev), tets.to(dev)
    cells = (nx - 1, ny - 1, nz - 1)
    support = str(params.get("support", "left_face"))
    left = pts[:, 0] < 1e-9
    if support == "left_face":
        pinned = left
    elif support == "left_edges":  # two bolt rows: top and bottom edge of the wall face
        pinned = left & ((pts[:, 1] < 1e-9) | (pts[:, 1] > height - 1e-9))
    else:
        raise ValueError(f"unknown support {support!r}")
    young = pick(params, "young", gen, 1e9, 7e10, log=True)
    nu = pick(params, "poisson", gen, 0.3, 0.4)
    mu, lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
    e_min = float(params.get("e_min", 1e-3))
    if "density_field" in params:
        rho = torch.as_tensor(params["density_field"], dtype=torch.float64).flatten()
    else:
        volfrac = pick(params, "volfrac", gen, 0.3, 1.0)
        sharp = pick(params, "sharpness", gen, 0.0, 6.0)
        rho = random_density(cells, gen, volfrac, sharp)
    voxel = cube_index_of_tet(tets.shape[0], cells).to(dev)
    scale = (e_min + (1 - e_min) * rho.float().to(dev)[voxel] ** PENAL).to(pts.dtype)
    body = Body("design", pts, tets=tets, pinned=pinned, density=float(params.get("rho", 1240.0)))
    scene = Scene([body])
    solid = SolidHyperelastic(scene, scene.tets, mu=mu, lam=lam + mu, scale=scale)
    # load: a patch on the free end; size from a target tip deflection of the solid beam
    load_y = pick(params, "load_y", gen, 0.0, 1.0) * height
    angle = pick(params, "load_angle", gen, -1.2, 1.2)  # from -y toward x, radians
    inertia = width * height**3 / 12.0
    target = pick(params, "deflection", gen, 1e-3, 1e-2) * length
    magnitude = float(params.get("load", target * 3 * young * inertia / length**3))
    direction = torch.tensor(
        [torch.sin(torch.tensor(angle)), -torch.cos(torch.tensor(angle)), 0.0], device=dev
    )
    point = torch.tensor([length, load_y, 0.5 * width], device=dev)
    spacing = length / (nx - 1)
    loads = patch_load(pts, point, 1.01 * spacing, magnitude * direction)
    ramp = int(pick(params, "ramp_steps", gen, 1, 4))
    live: dict[str, Any] = {"loads": loads}

    def controls(t: float) -> dict[str, Any]:
        s = min(1.0, t / ramp + 1e-9) if params.get("ramp", True) else 1.0
        return {"loads": live["loads"] * s}

    terms = [solid, PointLoads(torch.arange(scene.vertex_count, device=dev), loads)]
    tip = torch.nonzero(pts[:, 0] > length - 1e-6).flatten()

    def tip_deflection(x: torch.Tensor, ctx: Any) -> float:
        return float((x[tip] - pts[tip]).norm(dim=-1).mean())

    return Problem(
        "simp_cantilever",
        scene,
        terms,
        dt=1.0,
        steps=int(params.get("steps", 24)),
        gravity=(0.0, 0.0, 0.0),
        pinned_targets=lambda t: pts[pinned],
        controls=controls,
        quasi_static=True,
        signal_fns={"tip_deflection_m": tip_deflection},
        meta={
            "domain": "structures",
            "reference": "newton",
            "units": "SI",
            "design": {
                "cells": list(cells),
                "penal": PENAL,
                "e_min": e_min,
                "voxel_size": spacing,
                "size": [length, height, width],
                "young": young,
                "poisson": nu,
                "load_N": magnitude,
            },
            "live_controls": live,
        },
    )
