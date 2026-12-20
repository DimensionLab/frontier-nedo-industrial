# SPDX-License-Identifier: Apache-2.0
"""Registers the solver and problem collections for the tests."""

from __future__ import annotations

import pytest
from frontier.solvers import registry
from frontier_nedo import NeDO
from frontier_nedo.scenarios import PROBLEMS as CORE

from frontier_nedo_industrial.scenarios import PROBLEMS


@pytest.fixture(autouse=True, scope="session")
def _registered() -> None:
    """The collections, also when the packages are not installed (source checkout)."""
    if "nedo" not in registry.solvers():
        registry.register("frontier.solvers", "nedo", NeDO)
    if "nedo/beam_sag" not in registry.problems():
        registry.register("frontier.problems", "nedo", CORE)
    if "industrial/seal_oring" not in registry.problems():
        registry.register("frontier.problems", "industrial", PROBLEMS)
