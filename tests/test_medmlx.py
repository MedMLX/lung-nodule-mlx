"""Runner parity against recorded upstream MONAI inference, and argument rejection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NoReturn, cast

import medmlx_core.weights as core_weights
import numpy as np
import pytest
from _fixture_inputs import seeded_weights
from _nifti_inputs import write_mm_fixture
from _references import FIXTURES, exact, load, runner_atol
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.outputs import validate_outputs
from medmlx_core.typing import MlxRuntime

from lung_nodule_mlx import Precision, medmlx, required_shapes
from lung_nodule_mlx._typing import RealArray

WEIGHT_SEED = 20261007
REAL_REFERENCES = FIXTURES.parent.parent.parent / "work/real-reference"
INPUTS = load(REAL_REFERENCES / "runner_inputs.npz")
LPS_TO_RAS = np.array([-1, -1, 1, 1, 1, 1])
CALLER_CACHE_LIMIT = 768 * 1024**2


def write_volume(directory: Path, case: str = "oblique") -> Path:
    """Write a recorded CT volume with explicit millimeter spatial units."""
    path = directory / f"{case}.nii"
    write_mm_fixture(path, INPUTS[f"nifti::{case}"].tobytes())
    return path


@pytest.fixture(scope="module")
def mx() -> MlxRuntime:
    """Load the Metal runtime for seeded inference tests."""
    from medmlx_core.runtime import import_mlx

    return import_mlx()


@pytest.fixture(scope="module")
def weights_file(tmp_path_factory: pytest.TempPathFactory, mx: MlxRuntime) -> Path:
    """Seeded full-graph weights in the converted safetensors format the runner loads."""
    path = tmp_path_factory.mktemp("weights") / "network.safetensors"
    mx.save_safetensors(str(path), seeded_weights(required_shapes(), WEIGHT_SEED, mx))
    return path


@pytest.mark.mlx
def test_run_matches_upstream_runner(tmp_path: Path, weights_file: Path, mx: MlxRuntime) -> None:
    """Match upstream detections and preserve the caller's allocator cache limit."""
    source = write_volume(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    original_limit = mx.set_cache_limit(CALLER_CACHE_LIMIT)
    try:
        result = medmlx.run(
            image_path=str(source),
            weights_path=str(weights_file.parent),
            output_dir=str(output),
            resample_raw_input=True,
        )
    finally:
        limit_after_run = mx.set_cache_limit(original_limit)
    assert limit_after_run == CALLER_CACHE_LIMIT
    bundle_file = Path(result["outputs"]["bundle_detections"])
    _, artifacts = validate_outputs(cast("dict[str, object]", result))
    assert {role: (item["kind"], item["coordinate_space"]) for role, item in artifacts.items()} == {
        "detections": ("detection_set", "image_physical"),
        "bundle_detections": ("detection_set", "patient"),
    }
    name = "runner_raw"
    expected = load(REAL_REFERENCES / f"{name}.npz")
    assert int(expected["weight_seed"]) == WEIGHT_SEED
    rows = json.loads(bundle_file.read_text())
    assert len(rows) == 1 and rows[0]["image"] == str(source.resolve())
    exact(np.asarray(rows[0]["label"], dtype=np.int64), expected["labels"], "runner labels")
    # FP32 convolution/norm and affine rounding differ from ATen; the contract
    # records the measured Metal errors for these seeded inputs.
    atol = runner_atol(name)
    for key, column in (("world_lps", "box"), ("world_scores", "label_scores")):
        np.testing.assert_allclose(
            np.asarray(rows[0][column], dtype=np.float64),
            cast(RealArray, expected[key]).astype(np.float64),
            rtol=0,
            atol=atol[key],
        )
    record = json.loads(Path(result["outputs"]["detections"]).read_text())
    # Only the world center's x and y change sign between patient LPS and NIfTI RAS.
    exact(
        np.asarray([item["box"] for item in record["detections"]]),
        np.asarray(rows[0]["box"]) * LPS_TO_RAS,
        "RAS record",
    )


@pytest.mark.mlx
def test_loaded_model_matches_one_shot_runs(tmp_path: Path, weights_file: Path) -> None:
    """A loaded network reproduces one-shot detections for two CTs, then rejects reuse."""
    cases = ("oblique", "ras_float")
    images = [write_volume(tmp_path, case) for case in cases]
    with medmlx.load_model(weights_path=weights_file.parent) as model:
        loaded = [
            model.run(image_path=image, output_dir=tmp_path / f"loaded_{case}")
            for case, image in zip(cases, images, strict=True)
        ]
    with pytest.raises(RuntimeError):
        model.run(image_path=images[0], output_dir=tmp_path / "closed")
    for case, image, result in zip(cases, images, loaded, strict=True):
        single = medmlx.run(
            image_path=image,
            weights_path=weights_file.parent,
            output_dir=tmp_path / f"single_{case}",
        )
        paired = [
            json.loads(Path(item["outputs"]["bundle_detections"]).read_text())
            for item in (result, single)
        ]
        assert paired[0] == paired[1]
        records = [
            json.loads(Path(item["outputs"]["detections"]).read_text()) for item in (result, single)
        ]
        for record in records:
            del record["source_output"]
        assert records[0] == records[1]
        assert result["details"]["detection_count"] == single["details"]["detection_count"]


@pytest.mark.parametrize(
    "problem",
    ["missing_image", "corrupt_image", "non_bool_resample", "bad_precision", "existing_output"],
)
def test_run_rejects_bad_arguments_before_downloading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    """Each rejection category fails before any weight download."""

    def download(model_id: str) -> NoReturn:
        """Fail the test if weights are fetched before the arguments are checked."""
        raise AssertionError(f"downloaded {model_id} before checking arguments")

    monkeypatch.setattr(core_weights, "weights_dir", download)
    image, output, resample = write_volume(tmp_path), tmp_path / "out", False
    precision: Precision = "source-fp32"
    if problem == "missing_image":
        image = tmp_path / "absent.nii"
    elif problem == "corrupt_image":
        image.write_bytes(b"invalid NIfTI")
    elif problem == "non_bool_resample":
        resample = cast(bool, 1)
    elif problem == "bad_precision":
        precision = cast(Precision, "fp16")
    else:
        output.mkdir()
        (output / "detections.json").write_bytes(b"earlier output")
    with pytest.raises(InvalidInputError):
        medmlx.run(
            image_path=image,
            output_dir=output,
            resample_raw_input=resample,
            precision=precision,
        )


@pytest.mark.mlx
def test_run_rejects_missing_and_mismatched_weights(
    tmp_path: Path, weights_file: Path, mx: MlxRuntime
) -> None:
    """Reject missing or PyTorch-OIDHW checkpoints without creating the output directory."""
    weights = mx.load(str(weights_file), format="safetensors")
    name = "feature_extractor.body.conv1.weight"
    folders = {label: tmp_path / label for label in ("absent", "oidhw")}
    for folder in folders.values():
        folder.mkdir()
    oidhw = {**weights, name: mx.transpose(weights[name], (0, 4, 1, 2, 3))}
    mx.save_safetensors(str(folders["oidhw"] / "network.safetensors"), oidhw)
    source = write_volume(tmp_path)
    for folder in folders.values():
        with pytest.raises(AssetNotReadyError):
            medmlx.run(
                image_path=source,
                weights_path=folder,
                output_dir=tmp_path / "out",
                resample_raw_input=True,
            )
    assert not (tmp_path / "out").exists()


@pytest.mark.mlx
def test_run_supports_fast_precisions(tmp_path: Path, weights_file: Path) -> None:
    """Runner supports ``fast-fp32`` and ``fast-fp16`` and records the selected precision."""
    source = write_volume(tmp_path)
    expected = load(REAL_REFERENCES / "runner_raw.npz")
    atol = runner_atol("runner_raw")
    for precision in cast(tuple[Precision, ...], ("fast-fp32", "fast-fp16")):
        output = tmp_path / f"out_{precision}"
        output.mkdir()
        result = medmlx.run(
            image_path=str(source),
            weights_path=str(weights_file.parent),
            output_dir=str(output),
            resample_raw_input=True,
            precision=precision,
        )
        assert result["details"]["precision"] == precision
        rows = json.loads(Path(result["outputs"]["bundle_detections"]).read_text())
        assert len(rows) == 1
        if precision == "fast-fp32":
            for key, column in (("world_lps", "box"), ("world_scores", "label_scores")):
                np.testing.assert_allclose(
                    np.asarray(rows[0][column], dtype=np.float64),
                    cast(RealArray, expected[key]).astype(np.float64),
                    rtol=0,
                    atol=atol[key],
                )
