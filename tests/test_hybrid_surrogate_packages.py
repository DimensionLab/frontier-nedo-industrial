# SPDX-License-Identifier: Apache-2.0
"""The solar tracker surrogate (centroids, face normals, stow angle) and the soft gripper
surrogate (centroids, face normals and areas, three charge conditions, ``p_kPa``) as
``frontier-model`` packages: trained for a moment, packaged, loaded with
``SurrogatePressure.from_package`` and run inside the hybrid study, against the same
checkpoint run through a ``--surrogate-loader``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from frontier_nedo.pressure import face_geometry

from frontier_nedo_industrial.fsi import dataset, hybrid, study
from frontier_nedo_industrial.fsi.surrogate import SurrogatePressure
from frontier_nedo_industrial.scenarios import build

pytest.importorskip("frontier_train")
pytest.importorskip("frontier_deploy.package")

CONFIGS = Path(__file__).parents[1] / "src/frontier_nedo_industrial/configs"

LOADER = """
import numpy as np
import torch
from frontier_train.train import load_checkpoint, model_from_checkpoint


def load(path):
    model, norm, card = model_from_checkpoint(load_checkpoint(path, "cpu"))
    model.eval()
    names = list(card.extra.get("point_features") or [])

    def predict(c, n, cond, a=None):
        parts = []
        for name in names:
            if name == "normals":
                parts.append(np.asarray(n, np.float32))
            elif name == "area":
                rel = np.asarray(a, np.float64) / max(float(np.mean(a)), 1e-30)
                parts.append(np.log(np.maximum(rel, 1e-6))[:, None].astype(np.float32))
        with torch.no_grad():
            p, _ = model(
                norm.norm_points(torch.from_numpy(np.asarray(c, np.float32)))[None],
                norm.norm_cond(torch.tensor(list(cond), dtype=torch.float32))[None],
                torch.from_numpy(np.concatenate(parts, axis=-1))[None],
            )
        return norm.denorm_p(p)[0, :, 0].numpy()

    return predict
"""

# family: (field, package inputs, hybrid case, conditions to compare at, study changes for a
# coarse, one-step run, relative tolerance on the study's outputs). The gripper's partitioned
# chamber coupling stops at max_coupling here, before it converges, and its Aitken relaxation
# divides by differences of near-equal residuals: a 1e-6 change of the pressure moves its
# outputs by up to about 1e-3.
FAMILIES: dict[str, tuple[str, list[str], str, list[list[float]], dict[str, Any], float]] = {
    "tracker": (
        "dcp",
        ["points", "cond", "normals"],
        "tracker-stow-30deg",
        [[5.0], [30.0], [60.0]],
        {"resolution": 7, "steps": 1, "ramp_steps": 1},
        1e-4,
    ),
    "gripper": (
        "p_kPa",
        ["points", "cond", "normals", "area"],
        "gripper-mass",
        [[0.3, 50.0, 2.0], [1.0, 50.0, 2.0], [0.6, 30.0, 4.0]],
        {
            "around": 8,
            "rings": 8,
            "steps": 1,
            "ramp_steps": 1,
            "coupling_tol": 1e-4,
            "max_coupling": 6,
        },
        3e-3,
    ),
}


@pytest.fixture(scope="module", params=sorted(FAMILIES))
def family(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(scope="module")
def surrogate_run(family, tmp_path_factory) -> tuple[Path, Path]:
    import yaml
    from frontier_train.config import Config
    from frontier_train.train import train

    root = tmp_path_factory.mktemp(f"{family}-surrogate")
    data = dataset.make_dataset(root / "data", samples=12, case=family)
    raw = yaml.safe_load((CONFIGS / f"{family}_surrogate.yaml").read_text(encoding="utf-8"))
    raw["data"] |= {"path": str(data), "allow_ungated": True, "batch_size": 4}
    raw["model"]["params"] |= {"dim": 32, "depth": 2, "slices": 8}
    raw["logging"] |= {"directory": str(root / "logs")}
    raw["train"] |= {"epochs": 2, "device": "cpu", "out_dir": str(root / "run"), "val_every": 1}
    train(Config.model_validate(raw))
    return root / "run", data


@pytest.fixture(scope="module")
def surrogate_package(family, surrogate_run, tmp_path_factory) -> Path:
    from frontier_deploy.package import build_package

    run, data = surrogate_run
    out = tmp_path_factory.mktemp("pkg") / f"{family}-surrogate"
    build_package([run], out, dataset=data, name=f"{family}-surrogate", formats=["pytorch", "onnx"])
    return out


@pytest.fixture
def loader(tmp_path, monkeypatch):
    (tmp_path / "surrogate_loader.py").write_text(LOADER)
    monkeypatch.syspath_prepend(str(tmp_path))
    from surrogate_loader import load  # type: ignore[import-not-found]

    yield load
    sys.modules.pop("surrogate_loader", None)


def test_package_reads_the_face_features(family, surrogate_package) -> None:
    _, inputs, *_ = FAMILIES[family]
    doc = json.loads((surrogate_package / "model.json").read_text())
    assert [t["name"] for t in doc["inputs"]] == inputs
    onnx = next(v for v in doc["variants"] if v["id"] == "onnx-fp32")
    assert onnx["parity"]["passed"] and onnx["parity"]["l2_rel"] < 1e-4


def test_from_package_matches_the_checkpoint_on_the_study_geometry(
    family, surrogate_run, surrogate_package, loader
) -> None:
    field, _, case, conditions, *_ = FAMILIES[family]
    names = list(hybrid.FAMILIES[family]["conditions"])
    surrogate = SurrogatePressure.from_package(surrogate_package)
    assert list(surrogate.conditions) == names
    assert list(surrogate.package.post["fields"]) == [field]
    reference = loader(surrogate_run[0] / "best.pt")
    scenario, _, _, params = study.CASES[case]
    p = build(scenario, dict(params))
    centroids, normals, areas = face_geometry(p.scene.rest, p.scene.triangles)
    c, n, a = (t.float().numpy() for t in (centroids, normals, areas))
    shapes = [(c, n, a, cond) for cond in conditions]
    # and deformed shapes of the training distribution (bent, twisted, inflated)
    _, sampler, _, _ = dataset.CASES[family]
    rng = np.random.default_rng(7)
    for _ in range(3):
        s = sampler(rng)
        x = torch.as_tensor(np.asarray(s["points"]), dtype=torch.float64)
        tris = torch.as_tensor(np.asarray(s["faces"]), dtype=torch.long)
        dc, dn, da = (t.float().numpy() for t in face_geometry(x, tris))
        shapes.append((dc, dn, da, [s["conditions"][k] for k in names]))
    for c, n, a, cond in shapes:
        got = surrogate.predict(c, n, cond, a)
        want = reference(c, n, cond, a)
        assert got.shape == (len(c),)
        assert np.abs(got - want).max() < 1e-4 * max(1.0, float(np.abs(want).max()))
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-4


def test_hybrid_study_runs_the_package_and_the_loader_alike(
    family, surrogate_run, surrogate_package, loader, tmp_path, monkeypatch
) -> None:
    _, _, case, _, changes, rel = FAMILIES[family]
    base = study.CASES[case]
    monkeypatch.setitem(study.CASES, case, (*base[:3], {**base[3], **changes}))
    # a fixed bound: calibrating needs a held-out set of the dataset's size
    monkeypatch.setattr(hybrid, "calibrate", lambda *a, **k: {"test_samples": 0, "delta_90": 0.1})
    args = ["--cases", case]
    package = ["--surrogate", f"{family}={surrogate_package}"]
    assert hybrid.main([*package, "--out", str(tmp_path / "a"), *args]) == 0
    ckpt = ["--surrogate", f"{family}={surrogate_run[0] / 'best.pt'}"]
    loaded = ["--surrogate-loader", "surrogate_loader:load"]
    assert hybrid.main([*ckpt, *loaded, "--out", str(tmp_path / "b"), *args]) == 0
    a = json.loads((tmp_path / "a" / f"{case}.json").read_text())
    b = json.loads((tmp_path / "b" / f"{case}.json").read_text())
    for key, value in a["fluid_residual_on_truth_shape"].items():
        assert value == pytest.approx(b["fluid_residual_on_truth_shape"][key], rel=1e-4, abs=1e-7)
    assert set(a["runs"]) == {"truth", "surrogate+reference", "low", "high"}
    for label, run in a["runs"].items():
        other = b["runs"][label]
        if label != "truth":
            assert run["fluid_calls"] == other["fluid_calls"] > 0
        for key, value in run.items():
            # the outputs, not the coupling's own residual (a difference of two shapes)
            if key.startswith("final_") and "residual" not in key and isinstance(value, float):
                assert value == pytest.approx(other[key], rel=rel, abs=1e-7), (label, key)
