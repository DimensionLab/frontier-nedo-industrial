# SPDX-License-Identifier: Apache-2.0
"""The extension's plugin.toml is a manifest Frontier accepts."""

from __future__ import annotations

from pathlib import Path

import pytest

import frontier_nedo_industrial


def test_the_manifest_validates() -> None:
    manifest = pytest.importorskip("frontier_connectors.plugins.manifest")
    path = Path(frontier_nedo_industrial.__file__).with_name("plugin.toml")
    loaded = manifest.load_file(path)
    assert loaded.id == "frontier-nedo-industrial"
    assert loaded.kind == "problem"
