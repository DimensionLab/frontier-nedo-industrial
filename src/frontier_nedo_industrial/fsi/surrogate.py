# SPDX-License-Identifier: Apache-2.0
"""A trained Frontier field model as the pressure load of a structural problem.

The model is a surface model trained on :mod:`.dataset` data: it maps face centroids, face
normals (and, for a model that reads them, face areas) and the case's conditions to a
pressure field per face, ``dcp`` (sail, tracker:
``dp = 1/2 rho U^2 dcp`` with ``U`` from the control ``wind_speed``) or the gauge pressure in
kPa (gripper, ``unit=1e3``). A ``frontier-model`` package (``python -m frontier_deploy
package``, format 1.1 for a model that reads normals or areas) loads with
:meth:`SurrogatePressure.from_package` and runs on ONNX Runtime, so the structural side never
imports the training code. Any other callable with the same inputs works too:
``SurrogatePressure(predict, conditions={...})`` (``study --surrogate-loader``).

Two guards make it safe inside a coupled solve:

- ``valid``: the range of each condition in the training data. Outside it the model is not
  asked: the ``fallback`` pressure model (the physics model the data came from) is used and
  counted in ``fallbacks``.
- ``scale``: a factor on the predicted pressure, for uncertainty bounds (run the coupled
  problem at ``1 - delta`` and ``1 + delta`` with ``delta`` a conformal quantile of the
  model's field error on held-out data, :func:`conformal_quantile`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from frontier_nedo.energy import StepContext
from frontier_nedo.pressure import PressureModel, face_geometry

from .sail import RHO_AIR

#: ``predict(centroids, normals, conditions, areas) -> field``; ``areas`` (face areas) is None
#: when the caller has none (the per-point :meth:`SurrogatePressure.pressure` interface)
Predict = Callable[[np.ndarray, np.ndarray, Sequence[float], np.ndarray | None], np.ndarray]


class SurrogatePressure:
    """Pressure from a field model: ``predict(centroids, normals, conditions, areas)``.

    ``conditions`` names the model's conditions in training order with default values; each
    is read from the step's controls when present (``incidence_deg``, ``charge``, ...).
    ``unit`` None means the field is a pressure coefficient (times the dynamic pressure of
    the control ``wind_speed``, default ``speed``); a number means the field is a pressure in
    ``unit`` pascal.
    """

    def __init__(
        self,
        predict: Predict,
        *,
        conditions: dict[str, float] | None = None,
        speed: float = 10.0,
        rho: float = RHO_AIR,
        unit: float | None = None,
        valid: dict[str, tuple[float, float]] | None = None,
        fallback: PressureModel | None = None,
        scale: float = 1.0,
    ) -> None:
        self.predict, self.speed, self.rho, self.unit = predict, speed, rho, unit
        self.conditions = dict(conditions if conditions is not None else {"incidence_deg": 8.0})
        self.valid, self.fallback, self.scale = dict(valid or {}), fallback, scale
        self.calls = 0
        self.fallbacks = 0
        self.seconds = 0.0
        #: the loaded ``frontier_deploy.runtime.Model`` of :meth:`from_package`, else None
        self.package: Any = None

    @classmethod
    def from_package(
        cls, path: str | Path, *, field: str | None = None, **kw: Any
    ) -> SurrogatePressure:
        """Load a ``frontier-model`` package (directory or archive).

        The package's own per-point inputs are fed: face normals, and face areas for a model
        that reads them. ``field`` defaults to the package's first field. Without
        ``conditions`` the package's conditions are used, each defaulting to the mean of its
        training range; without ``valid``, the training ranges of the package's envelope."""
        from frontier_deploy.runtime import Model

        model = Model.load(str(path))
        name = field or next(iter(model.post.get("fields", {})), "dcp")
        params = ((model.envelope_spec or {}).get("parameters")) or {}
        if "conditions" not in kw:
            kw["conditions"] = {
                c: float(params.get(c, {}).get("mean", 0.0)) for c in model.cond_names
            }
        if "valid" not in kw:
            kw["valid"] = {
                c: (float(r["min"]), float(r["max"]))
                for c, r in params.items()
                if c in kw["conditions"] and "min" in r and "max" in r
            }
        names = list(kw["conditions"])

        def predict(
            c: np.ndarray, n: np.ndarray, cond: Sequence[float], a: np.ndarray | None = None
        ) -> np.ndarray:
            out = model.predict(c, dict(zip(names, cond, strict=True)), normals=n, areas=a)
            return np.asarray(out.fields[name]).reshape(-1)

        surrogate = cls(predict, **kw)
        surrogate.package = model
        return surrogate

    def condition_values(self, ctx: StepContext) -> list[float]:
        return [float(ctx.controls.get(k, v)) for k, v in self.conditions.items()]

    def in_range(self, values: Sequence[float]) -> bool:
        for name, value in zip(self.conditions, values, strict=True):
            lo, hi = self.valid.get(name, (-math.inf, math.inf))
            if not lo <= value <= hi:
                return False
        return True

    def _to_pressure(self, field: np.ndarray | torch.Tensor, ctx: StepContext) -> torch.Tensor:
        f = torch.as_tensor(field, dtype=torch.float64)
        if self.unit is not None:
            return self.scale * self.unit * f
        u = float(ctx.controls.get("wind_speed", self.speed))
        return self.scale * 0.5 * self.rho * u * u * f

    def pressure(
        self,
        centroids: torch.Tensor,
        normals: torch.Tensor,
        ctx: StepContext,
        areas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = self.condition_values(ctx)
        t0 = time.perf_counter()
        field = self.predict(
            centroids.detach().cpu().float().numpy(),
            normals.detach().cpu().float().numpy(),
            values,
            None if areas is None else areas.detach().cpu().float().numpy(),
        )
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return self._to_pressure(field, ctx).to(centroids)

    def pressure_on(
        self, shape: torch.Tensor, triangles: torch.Tensor, ctx: StepContext
    ) -> torch.Tensor:
        """Per-face pressure on the load shape; the fallback model outside ``valid``."""
        if self.fallback is not None and not self.in_range(self.condition_values(ctx)):
            self.fallbacks += 1
            whole = getattr(self.fallback, "pressure_on", None)
            if whole is not None:
                dp = whole(shape, triangles, ctx)
            else:
                c, n, _ = face_geometry(shape, triangles)
                dp = self.fallback.pressure(c, n, ctx)
            return self.scale * dp
        centroids, normals, areas = face_geometry(shape, triangles)
        return self.pressure(centroids, normals, ctx, areas)


def conformal_quantile(errors: Sequence[float], coverage: float = 0.9) -> float:
    """Split-conformal quantile: the ``ceil((n + 1) coverage)``-th smallest of ``n`` held-out
    errors, so a new error falls below it with probability at least ``coverage`` (for
    exchangeable samples). Infinite when ``n`` is too small for the coverage."""
    e = sorted(float(x) for x in errors)
    k = math.ceil((len(e) + 1) * coverage)
    return e[k - 1] if k <= len(e) else math.inf
