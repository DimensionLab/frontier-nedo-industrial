# SPDX-License-Identifier: Apache-2.0
"""The sail surrogate (centroids, face normals, incidence) as a ``frontier-model`` package:
trained for a moment, packaged, loaded with ``SurrogatePressure.from_package`` and run
inside the study, against the same checkpoint run through a ``--surrogate-loader``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from frontier_nedo.pressure import face_geometry

from frontier_nedo_industrial.fsi import dataset, study
from frontier_nedo_industrial.fsi.surrogate import SurrogatePressure
from frontier_nedo_industrial.scenarios import build

pytest.importorskip("frontier_train")
pytest.importorskip("frontier_deploy.package")

CONFIG = Path(__file__).parents[1] / "src/frontier_nedo_industrial/configs/sail_surrogate.yaml"

LOADER = """
import numpy as np
import torch
from frontier_train.train import load_checkpoint, model_from_checkpoint


def load(path):
    model, norm, _ = model_from_checkpoint(load_checkpoint(path, "cpu"))
    model.eval()

    def predict(c, n, cond, a=None):
        with torch.no_grad():
            p, _ = model(
                norm.norm_points(torch.from_numpy(np.asarray(c, np.float32)))[None],
                norm.norm_cond(torch.tensor(list(cond), dtype=torch.float32))[None],
                torch.from_numpy(np.asarray(n, np.float32))[None],
            )
        return norm.denorm_p(p)[0, :, 0].numpy()

    return predict
"""


@pytest.fixture(scope="module")
def sail_run(tmp_path_factory) -> tuple[Path, Path]:
    import yaml
    from frontier_train.config import Config
    from frontier_train.train import train

    root = tmp_path_factory.mktemp("sail-surrogate")
    data = dataset.make_dataset(root / "data", samples=20)
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["data"] |= {"path": str(data), "allow_ungated": True, "batch_size": 4}
    raw["model"]["params"] |= {"dim": 32, "depth": 2, "slices": 8}
    raw["logging"] |= {"directory": str(root / "logs")}
    raw["train"] |= {"epochs": 2, "device": "cpu", "out_dir": str(root / "run"), "val_every": 1}
    train(Config.model_validate(raw))
    return root / "run", data


@pytest.fixture(scope="module")
def sail_package(sail_run, tmp_path_factory) -> Path:
    from frontier_deploy.package import build_package

    run, data = sail_run
    out = tmp_path_factory.mktemp("pkg") / "sail-surrogate"
    build_package([run], out, dataset=data, name="sail-surrogate", formats=["pytorch", "onnx"])
    return out


def test_package_reads_face_normals(sail_package) -> None:
    doc = json.loads((sail_package / "model.json").read_text())
    assert [t["name"] for t in doc["inputs"]] == ["points", "cond", "normals"]
    onnx = next(v for v in doc["variants"] if v["id"] == "onnx-fp32")
    assert onnx["parity"]["passed"] and onnx["parity"]["l2_rel"] < 1e-4


def test_from_package_matches_the_checkpoint_on_the_study_panel(
    sail_run, sail_package, tmp_path, monkeypatch
) -> None:
    (tmp_path / "sail_loader.py").write_text(LOADER)
    monkeypatch.syspath_prepend(str(tmp_path))
    from sail_loader import load  # type: ignore[import-not-found]

    surrogate = SurrogatePressure.from_package(sail_package)
    assert list(surrogate.conditions) == ["incidence_deg"]
    lo, hi = surrogate.valid["incidence_deg"]
    assert 2.0 <= lo < hi <= 14.0
    reference = load(sail_run[0] / "best.pt")
    p = build("sail_panel", dict(study.CASES["sail-2m-20ms-8deg"][3]))
    centroids, normals, areas = face_geometry(p.scene.rest, p.scene.triangles)
    c, n, a = (t.float().numpy() for t in (centroids, normals, areas))
    for incidence in (4.0, 8.0, 12.0):
        got = surrogate.predict(c, n, [incidence], a)
        want = reference(c, n, [incidence], a)
        assert np.abs(got - want).max() < 1e-4
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-4
    sys.modules.pop("sail_loader", None)


def test_study_runs_the_package_and_the_loader_alike(
    sail_run, sail_package, tmp_path, monkeypatch
) -> None:
    (tmp_path / "sail_loader.py").write_text(LOADER)
    monkeypatch.syspath_prepend(str(tmp_path))
    case = "sail-2m-20ms-8deg"
    runs = "reference+surrogate+one-way"
    monkeypatch.setitem(
        study.CASES,
        case,
        (*study.CASES[case][:3], {**study.CASES[case][3], "resolution": 7, "steps": 2}),
    )
    args = ["--cases", case, "--runs", runs]
    assert study.main(["--surrogate", str(sail_package), "--out", str(tmp_path / "a"), *args]) == 0
    loader = ["--surrogate-loader", "sail_loader:load"]
    ckpt = str(sail_run[0] / "best.pt")
    assert study.main(["--surrogate", ckpt, *loader, "--out", str(tmp_path / "b"), *args]) == 0
    a = json.loads((tmp_path / "a/summary.json").read_text())[case]["runs"][runs]
    b = json.loads((tmp_path / "b/summary.json").read_text())[case]["runs"][runs]
    assert a["fluid_calls"] == b["fluid_calls"] > 0
    for key, value in a.items():
        if key.startswith("final_") and isinstance(value, float):
            assert value == pytest.approx(b[key], rel=1e-4, abs=1e-9), key
    sys.modules.pop("sail_loader", None)
