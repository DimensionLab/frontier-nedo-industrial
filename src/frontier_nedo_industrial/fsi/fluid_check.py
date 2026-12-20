# SPDX-License-Identifier: Apache-2.0
"""The physics pressure models of the FSI cases against published flat-plate data.

The truth of the hybrid study (:mod:`.hybrid`) uses the panel method and the stalled-plate
strips; this checks those models on rigid flat plates against published results:

- attached flow (panel method): the normal-force coefficient of a rigid rectangular plate
  against Helmbold's lifting-surface slope ``2 pi A / (2 + sqrt(A^2 + 4))`` (linear) and the
  Lamar form fitted to wind-tunnel data by Torres and Mueller (2004, AIAA J. 42, 865),
  ``C_N = K_P sin a cos a + pi sin^2 a`` (with its leading-edge vortex lift, ``K_P`` = 2.59
  for A = 2), valid below the stall angle (13 degrees for A = 2);
- separated flow (strip model): ``C_N`` at 90 degrees against ESDU 70015's flat-plate drag
  ``1.11 + 0.02 (a/b + b/a)``; between 30 and 60 degrees the strip model is Lindenburg's
  correlation itself, and no independent measurement is used here. Ortiz, Rival and Wood
  (2015, Energies 8, 2438) found the centre of pressure of small-aspect-ratio plates much
  closer to mid-chord than to the quarter chord, which the strip model's
  ``x_cp/c = 0.5 - 0.25 cos a`` is not at 30 degrees: its hinge moment, and so the twist,
  is on the high side there.

    python -m frontier_nedo_industrial.fsi.fluid_check --out runs/fluid-check.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from frontier_nedo.energy import StepContext
from frontier_nedo.pressure import SurfacePressureLoad, face_geometry

from ..scenarios import build
from .tracker import centre_of_pressure, normal_force_coefficient


def helmbold(aspect: float, alpha_deg: float) -> float:
    a = math.radians(alpha_deg)
    return 2 * math.pi * aspect / (2 + math.sqrt(aspect**2 + 4)) * math.sin(a)


def lamar(alpha_deg: float, kp: float) -> float:
    a = math.radians(alpha_deg)
    return kp * math.sin(a) * math.cos(a) + math.pi * math.sin(a) ** 2


def esdu_cd90(aspect: float) -> float:
    return 1.11 + 0.02 * (aspect + 1.0 / aspect)


def rigid_normal_force(scenario: str, params: dict[str, Any]) -> float:
    """``C_N`` of the scenario's undeformed surface under its own physics pressure model."""
    problem = build(scenario, params)
    load = next(t for t in problem.terms if isinstance(t, SurfacePressureLoad))
    x = problem.scene.rest.double()
    assert problem.controls is not None
    controls = dict(problem.controls(float(problem.steps)))
    ctx = StepContext(x, torch.zeros_like(x), x, 1.0, float(problem.steps), controls)
    dp = load.face_pressure(x, ctx).double()
    _, normals, area = face_geometry(x, load.triangles)
    force = ((dp * area)[:, None] * normals).sum(0)
    speed = float(controls["wind_speed"])
    return float(force.norm()) / (0.5 * 1.225 * speed**2 * float(area.sum()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="frontier_nedo_industrial.fsi.fluid_check", description=__doc__
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows: list[dict[str, Any]] = []
    sail = {"chord": 2.0, "aspect": 1.0, "resolution": 13, "wind_speed": 20.0, "steps": 1}
    for a in (4.0, 8.0, 12.0):
        cn = rigid_normal_force("sail_panel", {**sail, "incidence_deg": a})
        rows.append(
            {
                "case": f"sail A=1, {a:g} deg",
                "model": "panel",
                "cn": cn,
                "helmbold": helmbold(1.0, a),
            }
        )
    tracker = {"chord": 2.0, "span": 4.0, "resolution": 9, "wind_speed": 25.0, "steps": 1}
    for a in (5.0, 10.0, 30.0, 60.0, 89.0):
        model = "panel" if a <= 12 else "separated"
        cn = rigid_normal_force("solar_tracker", {**tracker, "stow_deg": a, "pressure": model})
        row: dict[str, Any] = {"case": f"tracker A=2, {a:g} deg", "model": model, "cn": cn}
        if a <= 12:
            row |= {"helmbold": helmbold(2.0, a), "torres_mueller": lamar(a, 2.59)}
        else:
            row |= {
                "lindenburg": normal_force_coefficient(math.radians(a)),
                "x_cp": centre_of_pressure(math.radians(a)),
            }
            if a > 80:
                row["esdu_90"] = esdu_cd90(2.0)
        rows.append(row)
    for r in rows:
        refs = ", ".join(f"{k} {v:.3f}" for k, v in r.items() if k not in ("case", "model", "cn"))
        print(f"{r['case']} ({r['model']}): C_N {r['cn']:.3f}; {refs}")
    Path(args.out).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
