# SPDX-License-Identifier: Apache-2.0
"""Industrial scenarios, the ``frontier.problems`` collection ``industrial``.

``industrial/<name>`` builds a :class:`frontier_nedo.Problem` from parameters and a random
generator (training draws materials, sizes and loads; evaluation fixes them). Modules:
:mod:`.composites` (draping), :mod:`.seals` (elastomer seals), :mod:`.fracture` (drop tests),
:mod:`.structures` (SIMP relaxation), :mod:`.magnetics` (actuators, relay, busbars),
:mod:`.membrane` (membrane under wind).
"""

from __future__ import annotations

from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.scenarios import Collection, device_of, log_uniform, pick, uniform

PROBLEMS = Collection()
register = PROBLEMS.register

__all__ = ["PROBLEMS", "build", "device_of", "log_uniform", "pick", "register", "uniform"]


def build(
    name: str,
    params: dict[str, Any] | None = None,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> Problem:
    """``industrial/<name>`` with fixed parameters (seed 0 for anything not given)."""
    if name not in PROBLEMS:
        raise KeyError(f"unknown scenario {name!r}; known: {', '.join(sorted(PROBLEMS))}")
    gen = generator if generator is not None else torch.Generator().manual_seed(0)
    return PROBLEMS[name](dict(params or {}), gen, device)


from ..fsi import gripper, sail, tracker  # noqa: E402,F401
from . import composites, fracture, magnetics, membrane, seals, structures  # noqa: E402,F401
