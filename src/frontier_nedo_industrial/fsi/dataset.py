# SPDX-License-Identifier: Apache-2.0
"""Training data for the pressure surrogates of the three FSI cases.

``--case sail`` (default): panel-method loads on bulged sail panels. Each sample is one
framed panel (chord 1 to 3 m, span/chord 0.5 to 2, 12 to 18 grid lines along the chord) with
a random bulge that is zero on the frame, at an incidence of 2 to 14 degrees. The bulge is a
sum of sine modes ``sin(m pi xi) sin(n pi eta)``, m <= 3, n <= 2, with a first-mode depth of
0 to 7 % of the chord (most samples bulge downwind, as a loaded panel does). The target is
the pressure-jump coefficient ``dcp`` of every triangle from :func:`.panel.vortex_lattice`,
a cell field, with the induced drag and lift coefficients as sample forces. The sample
parameter ``incidence_deg`` is the model's condition.

``--case tracker``: tracker tables (chord 2 to 4.5 m, span 4 to 8 m, 9 to 13 grid lines along
the chord) at a stow angle of 0 to 70 degrees, twisted about the tube (-0.5 to 3 degrees,
varying along the span) and bent (up to 3 % of the chord). The target ``dcp`` is the net
pressure over the dynamic pressure from the scenario's own load model (panel method up to 12
degrees, stalled-plate strips above); the condition is ``stow_deg``.

``--case gripper``: soft-gripper fingers (radius 8 to 12 mm, slenderness 8 to 12) curled by
0 to 60 degrees about the strain-limiting layer, inflated by up to 12 % and perturbed. The
target ``p_kPa`` is the chamber's gauge pressure on every face (metered charge, adiabatic gas
with a dead volume); the conditions are the fill ``charge`` (0.2 to 1), the rest-volume charge
pressure ``pressure_kPa`` (20 to 80) and ``reservoir_ratio`` (1 to 5). The field is uniform:
the model must infer the chamber volume from the surface it sees (face normals and areas).

The dataset is written in the Frontier dataset format with :mod:`frontier_data`, so
``python -m frontier_train train`` trains any surface model on it:

    python -m frontier_nedo_industrial.fsi.dataset --out datasets/sail-panel-vlm --samples 1000
    python -m frontier_nedo_industrial.fsi.dataset --case tracker --out datasets/tracker-wind
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from frontier_nedo.energy import StepContext
from frontier_nedo.pressure import SurfacePressureLoad
from frontier_nedo.shapes import grid_sheet

from ..scenarios import build  # first: it registers the FSI scenarios
from .panel import vortex_lattice
from .sail import RHO_AIR, _quad_of_triangle, wind_vector


def bulge(
    rng: np.random.Generator, nc: int, ns: int, chord: float, depth: float | None = None
) -> np.ndarray:
    """Out-of-plane displacement (nc, ns), zero on the frame."""
    xi = np.linspace(0.0, 1.0, nc)[:, None]
    eta = np.linspace(0.0, 1.0, ns)[None, :]
    first = rng.uniform(0.0, 0.07) * chord if depth is None else depth
    sign = -1.0 if rng.random() < 0.9 else 1.0
    z = np.zeros((nc, ns))
    for m in (1, 2, 3):
        for n in (1, 2):
            a = first if (m, n) == (1, 1) else rng.normal(0.0, 0.3 * first / (m * n))
            z += a * np.sin(m * math.pi * xi) * np.sin(n * math.pi * eta)
    return sign * z


def sample(rng: np.random.Generator) -> dict[str, np.ndarray | float]:
    chord = float(rng.uniform(1.0, 3.0))
    span = chord * float(rng.uniform(0.5, 2.0))
    nc = int(rng.integers(12, 19))
    ns = max(6, round(nc * span / chord))
    incidence = float(rng.uniform(2.0, 14.0))
    pts, tris = grid_sheet(nc, ns, chord, span, dtype=torch.float64)
    pts[:, 2] = torch.from_numpy(bulge(rng, nc, ns, chord).reshape(-1))
    grid = torch.arange(nc * ns).reshape(nc, ns)
    wind = torch.tensor(wind_vector(incidence), dtype=torch.float64)
    result = vortex_lattice(pts[grid], wind)
    dcp = result["dcp"][_quad_of_triangle(grid, tris)]
    a = math.radians(incidence)
    lift = torch.tensor([math.sin(a), 0.0, math.cos(a)], dtype=torch.float64)
    force = result["force_coefficient"] / (chord * span)
    return {
        "points": pts.numpy(),
        "faces": tris.numpy(),
        "dcp": dcp.numpy(),
        "incidence_deg": incidence,
        "chord": chord,
        "span": span,
        "cl": -float(force @ lift),
        "cd": float(force @ wind),
    }


def _load_of(problem: Any) -> SurfacePressureLoad:
    return next(t for t in problem.terms if isinstance(t, SurfacePressureLoad))


def _physics(load: SurfacePressureLoad, shape: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    whole = getattr(load.model, "pressure_on", None)
    assert whole is not None, "the FSI physics models evaluate the whole surface"
    return whole(shape, load.triangles, ctx)


def _context(x: torch.Tensor, **controls: float) -> StepContext:
    return StepContext(x, torch.zeros_like(x), x, 1.0, 1.0, dict(controls))


def tracker_sample(rng: np.random.Generator) -> dict[str, Any]:
    stow = float(rng.uniform(0.0, 70.0))
    chord = float(rng.uniform(2.0, 4.5))
    span = float(rng.uniform(4.0, 8.0))
    params = {
        "chord": chord,
        "span": span,
        "resolution": int(rng.integers(9, 14)),
        "stow_deg": stow,
        "wind_speed": 10.0,
        "pressure": "auto",
    }
    problem = build("solar_tracker", params)
    load = _load_of(problem)
    rest = problem.scene.rest.double()
    beta = math.radians(stow)
    along = rest[:, 0] * math.cos(beta) - rest[:, 2] * math.sin(beta)  # signed, from the tube
    eta = rest[:, 1] / (span / 2)  # -1 to 1 along the tube
    t0, t1, t2 = rng.uniform(-0.5, 3.0), rng.normal(0.0, 0.6), rng.normal(0.0, 0.4)
    phi = beta + torch.deg2rad(t0 + t1 * eta + t2 * (eta.square() - 1.0 / 3.0))
    xi = along / (chord / 2)
    a1, a2, a3 = (rng.normal(0.0, 0.01) * chord for _ in range(3))
    w = a1 * xi.square() + a2 * torch.cos(math.pi * eta / 2) + a3 * xi * eta
    shape = torch.stack(
        (
            along * torch.cos(phi) + w * torch.sin(phi),
            rest[:, 1],
            -along * torch.sin(phi) + w * torch.cos(phi),
        ),
        -1,
    )
    q = 0.5 * RHO_AIR * 10.0**2
    dp = _physics(load, shape, _context(shape, wind_speed=10.0))
    return {
        "points": shape.numpy(),
        "faces": load.triangles.numpy(),
        "target": (dp / q).numpy(),
        "conditions": {"stow_deg": stow},
        "extra": {"chord_m": chord, "span_m": span},
        "solver": "vortex-lattice" if stow <= 12.0 else "stalled-plate-strips",
    }


def gripper_sample(rng: np.random.Generator) -> dict[str, Any]:
    from .gripper import closed_volume

    radius = float(rng.uniform(0.008, 0.012))
    slender = float(rng.uniform(8.0, 12.0))
    p_kpa = float(rng.uniform(20.0, 80.0))
    reservoir = float(rng.uniform(1.0, 5.0))
    params = {
        "radius": radius,
        "slenderness": slender,
        "pressure_kPa": p_kpa,
        "reservoir_ratio": reservoir,
        "supply": "mass",
        "coupling": "partitioned",
    }
    problem = build("soft_gripper", params)
    load = _load_of(problem)
    rest = problem.scene.rest.double()
    length = radius * slender
    x, y, z = rest.unbind(-1)
    # inflate and perturb the cross-section, then curl about the strain-limiting layer
    ring = torch.atan2(z, y)
    xi = x / length
    bulge = 1.0 + rng.uniform(0.0, 0.12) * torch.sin(math.pi * xi).clamp_min(0)
    for m in (2, 3):
        bulge = bulge + rng.normal(0.0, 0.02) * torch.cos(m * ring + rng.uniform(0, math.pi))
    y, z = y * bulge, z * bulge
    angle = math.radians(float(rng.uniform(0.0, 60.0)))
    kappa = max(angle / length, 1e-9)
    d = z + radius  # height above the layer at z = -R
    r = 1.0 / kappa + d
    shape = torch.stack(
        (r * torch.sin(kappa * x), y, -radius - 1.0 / kappa + r * torch.cos(kappa * x)), -1
    )
    charge = float(rng.uniform(0.2, 1.0))
    ctx = _context(shape, charge=charge)
    dp = _physics(load, shape, ctx)
    return {
        "points": shape.numpy(),
        "faces": load.triangles.numpy(),
        "target": (dp / 1e3).numpy(),
        "conditions": {"charge": charge, "pressure_kPa": p_kpa, "reservoir_ratio": reservoir},
        "extra": {
            "radius_m": radius,
            "slenderness": slender,
            "bend_deg": math.degrees(angle),
            "volume_m3": float(closed_volume(shape, load.triangles)),
        },
        "solver": "adiabatic-chamber",
    }


def sail_sample(rng: np.random.Generator) -> dict[str, Any]:
    s = sample(rng)
    return {
        "points": s["points"],
        "faces": s["faces"],
        "target": s["dcp"],
        "conditions": {"incidence_deg": s["incidence_deg"]},
        "extra": {"chord_m": s["chord"], "span_m": s["span"]},
        "forces": {"cd": s["cd"], "cl": s["cl"]},
        "solver": "vortex-lattice",
    }


# case: (dataset name, sampler, target field, fidelity)
CASES: dict[str, tuple[str, Callable[[np.random.Generator], dict[str, Any]], str, str]] = {
    "sail": ("sail-panel-vlm", sail_sample, "dcp", "potential-flow"),
    "tracker": ("tracker-wind", tracker_sample, "dcp", "potential-flow+stalled-plate"),
    "gripper": ("gripper-chamber", gripper_sample, "p_kPa", "lumped-adiabatic-gas"),
}


def make_dataset(out: str | Path, samples: int = 1000, seed: int = 0, case: str = "sail") -> Path:
    """Write ``samples`` surfaces of ``case``; splits 80/10/10."""
    from frontier_data.dataset import DatasetWriter
    from frontier_data.mesh import SurfaceMesh

    name, sampler, field, fidelity = CASES[case]
    out = Path(out)
    rng = np.random.default_rng(seed)
    writer = DatasetWriter(
        out,
        name,
        {"kind": "generated", "generator": "frontier_nedo_industrial.fsi.dataset", "seed": seed},
        license="Apache-2.0",
    )
    ids = []
    for i in range(samples):
        s = sampler(rng)
        sid = f"{case}_{i:04d}"
        mesh = SurfaceMesh(
            np.asarray(s["points"]),
            np.asarray(s["faces"]),
            cell_fields={field: np.asarray(s["target"])[:, None]},
        )
        writer.write_surface_sample(
            sid,
            mesh,
            meta={
                "solver": s["solver"],
                "solver_version": "frontier-nedo-industrial",
                "fidelity": fidelity,
                "geometry_params": {k: float(v) for k, v in s["conditions"].items()},
                "field_roles": {field: "target"},
                "extra": s["extra"],
            },
            forces=s.get("forces") or {},
        )
        ids.append(sid)
    n_train, n_val = int(0.8 * samples), int(0.1 * samples)
    writer.manifest.splits = {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }
    writer.finalize()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="frontier_nedo_industrial.fsi.dataset", description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--case", default="sail", choices=sorted(CASES))
    args = ap.parse_args(argv)
    print(make_dataset(args.out, args.samples, args.seed, args.case))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
