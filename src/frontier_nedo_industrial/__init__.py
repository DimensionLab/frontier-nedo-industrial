# SPDX-License-Identifier: Apache-2.0
"""Industrial problems for learned iterative solvers, on the Frontier SDK and frontier-nedo.

The ``frontier.problems`` collection ``industrial``: composite draping, elastomer seals,
brittle fracture in drop tests, SIMP structural relaxation, magnetic actuation, membranes
under wind, and a framed sail panel whose wind load comes from a panel method or a trained
field surrogate (hybrid fluid-structure interaction, :mod:`.fsi` and :mod:`.coupling`).

    from frontier.solvers import build_problem, solve
    problem = build_problem("industrial/seal_oring", {"squeeze": 0.25})
"""

from __future__ import annotations

__version__ = "0.1.0"
