# SPDX-License-Identifier: Apache-2.0
"""Vortex-lattice panel method for a thin, cambered surface in a uniform stream.

The surface is a structured grid of quadrilateral panels, ``(nc + 1, ns + 1, 3)`` vertices
with index 0 along the chord (in the stream direction) and index 1 along the span. Each
panel carries a vortex ring whose leading segment lies on the panel's quarter-chord line;
the boundary condition (no flow through the surface) is enforced at the three-quarter-chord
point of each panel; the trailing-edge rings shed a straight wake along the stream
(Katz and Plotkin, *Low-Speed Aerodynamics*, 2nd ed., 2001, sec. 12.3). The force on each
panel follows from Kutta-Joukowski on its bound segment with the free stream,
``F = rho Gamma_net (U x l)``, and the pressure jump is ``dp = F . n / A``.

What this model is: steady, inviscid, attached potential flow on the deformed shape,
linear in the incidence. It has no flow separation, no stall, no thickness and no wake
roll-up. A flat plate stalls at about 10 to 15 degrees; above that the result is not
physical. Its value here is that the load depends on the shape (camber raises lift), which is
what two-way coupling needs, and that it is cheap enough to generate surrogate training data.
"""

from __future__ import annotations

import math

import torch

FOUR_PI = 4.0 * math.pi


def segment_velocity(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Velocity (K, M, 3) at points ``p`` (K, 3) induced by unit-strength straight vortex
    segments ``a -> b`` (M, 3) (Biot-Savart, with a small cut-off radius)."""
    r1 = p[:, None, :] - a[None]
    r2 = p[:, None, :] - b[None]
    r0 = (b - a)[None]
    cross = torch.linalg.cross(r1, r2)
    c2 = cross.square().sum(-1)
    n1, n2 = r1.norm(dim=-1), r2.norm(dim=-1)
    scale = r0.norm(dim=-1).clamp_min(1e-30)
    ok = (c2 > (1e-10 * scale) ** 2) & (n1 > 1e-12) & (n2 > 1e-12)
    k = (r0 * (r1 / n1.clamp_min(1e-30)[..., None] - r2 / n2.clamp_min(1e-30)[..., None])).sum(-1)
    k = torch.where(ok, k / (FOUR_PI * c2.clamp_min(1e-30)), torch.zeros_like(k))
    return cross * k[..., None]


def _rings(grid: torch.Tensor, wind: torch.Tensor, wake_length: float) -> dict[str, torch.Tensor]:
    nc, ns = grid.shape[0] - 1, grid.shape[1] - 1
    # ring vertices: shifted a quarter panel downstream; the last row a quarter beyond the TE
    ring = grid.clone()
    ring[:-1] = grid[:-1] + 0.25 * (grid[1:] - grid[:-1])
    ring[-1] = grid[-1] + 0.25 * (grid[-1] - grid[-2])
    c0, c1 = ring[:-1, :-1], ring[:-1, 1:]
    c2, c3 = ring[1:, 1:], ring[1:, :-1]
    # segments of every ring, in order 0->1->2->3->0, each (nc, ns, 3)
    seg_a = torch.stack((c0, c1, c2, c3), 2)
    seg_b = torch.stack((c1, c2, c3, c0), 2)
    # wake rings behind the trailing edge, one per spanwise strip
    te0, te1 = ring[-1, :-1], ring[-1, 1:]
    far0, far1 = te0 + wake_length * wind, te1 + wake_length * wind
    wake_a = torch.stack((te0, te1, far1, far0), 1)  # (ns, 4, 3)
    wake_b = torch.stack((te1, far1, far0, te0), 1)
    q = grid[:-1, :-1] + 0.75 * (grid[1:, :-1] - grid[:-1, :-1])
    r = grid[:-1, 1:] + 0.75 * (grid[1:, 1:] - grid[:-1, 1:])
    colloc = 0.5 * (q + r)
    diag = torch.linalg.cross(grid[1:, 1:] - grid[:-1, :-1], grid[:-1, 1:] - grid[1:, :-1])
    area = 0.5 * diag.norm(dim=-1)
    normal = diag / (2.0 * area.clamp_min(1e-30))[..., None]
    return {
        "seg_a": seg_a.reshape(nc * ns * 4, 3),
        "seg_b": seg_b.reshape(nc * ns * 4, 3),
        "wake_a": wake_a.reshape(ns * 4, 3),
        "wake_b": wake_b.reshape(ns * 4, 3),
        "colloc": colloc.reshape(-1, 3),
        "normal": normal.reshape(-1, 3),
        "area": area.reshape(-1),
        "bound": (c1 - c0).reshape(-1, 3),
    }


def vortex_lattice(
    grid: torch.Tensor, wind: torch.Tensor, *, wake_length: float = 50.0
) -> dict[str, torch.Tensor]:
    """Solve the lattice for a unit stream along ``wind`` (unit vector).

    Returns per panel (row-major over chord, span): ``dcp`` (pressure jump along the panel's
    unit ``normal`` divided by the dynamic pressure), ``normal``, ``area``, ``gamma``
    (circulation per unit speed), and ``force_coefficient`` (3,), the total force divided by
    the dynamic pressure (m^2).
    """
    grid = grid.double()
    u = wind.double() / wind.double().norm()
    nc, ns = grid.shape[0] - 1, grid.shape[1] - 1
    chord = float((grid[-1] - grid[0]).norm(dim=-1).mean())
    g = _rings(grid, u, wake_length * chord)
    k = nc * ns
    v = segment_velocity(g["colloc"], g["seg_a"], g["seg_b"]).reshape(k, k, 4, 3).sum(2)
    vw = segment_velocity(g["colloc"], g["wake_a"], g["wake_b"]).reshape(k, ns, 4, 3).sum(2)
    v = v.reshape(k, nc, ns, 3)
    v[:, -1] = v[:, -1] + vw  # the wake carries the trailing-edge panel's circulation
    aic = (v.reshape(k, k, 3) * g["normal"][:, None, :]).sum(-1)
    rhs = -(g["normal"] @ u)
    gamma = torch.linalg.solve(aic, rhs)
    gam = gamma.reshape(nc, ns)
    net = gam.clone()
    net[1:] = gam[1:] - gam[:-1]
    # F / q with q = 1/2 rho U^2 and unit U: F = rho U^2 Gamma' (u x l) -> F/q = 2 Gamma' (u x l)
    f = 2.0 * net.reshape(-1, 1) * torch.linalg.cross(u.expand_as(g["bound"]), g["bound"])
    dcp = (f * g["normal"]).sum(-1) / g["area"].clamp_min(1e-30)
    return {
        "dcp": dcp,
        "normal": g["normal"],
        "area": g["area"],
        "gamma": gamma,
        "force_coefficient": f.sum(0),
    }


def helmbold_lift_slope(aspect: float) -> float:
    """Lift-curve slope (1/rad) of a flat rectangular wing of aspect ratio ``aspect``
    (Helmbold's low-aspect-ratio formula, within a few % of lifting-surface theory)."""
    return 2.0 * math.pi * aspect / (2.0 + math.sqrt(aspect * aspect + 4.0))
