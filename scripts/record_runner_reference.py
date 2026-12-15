"""Record the pinned MONAI lung detector on HCC-TACE CT crops."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, cast

import nibabel as nib
import numpy as np
import numpy.typing as npt
import torch
from monai import __version__ as monai_version

from lung_nodule_mlx import required_shapes

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_REVISION = "9d6622fda0e52be0a4155fed2e0afb9c17bcd80b"


class _TorchBridge(Protocol):
    def from_numpy(self, ndarray: npt.NDArray[np.float32]) -> torch.Tensor: ...


class _ArchiveWriter(Protocol):
    def __call__(self, file: Path, **arrays: object) -> None: ...


class _NiftiHeader(Protocol):
    def __init__(self, raw: bytes) -> None: ...
    def get_data_shape(self) -> tuple[int, ...]: ...
    def get_data_dtype(self) -> npt.DTypeLike: ...
    def set_slope_inter(self, slope: float, inter: float) -> None: ...


class _NiftiImage(Protocol):
    @property
    def dataobj(self) -> npt.ArrayLike: ...
    @property
    def affine(self) -> npt.NDArray[np.float64]: ...
    @property
    def header(self) -> _NiftiHeader: ...
    def to_bytes(self) -> bytes: ...


class _NiftiImageClass(Protocol):
    def __call__(
        self, data: npt.NDArray[np.generic], affine: None, header: _NiftiHeader
    ) -> _NiftiImage: ...
    def from_bytes(self, bytes_obj: bytes) -> _NiftiImage: ...


class _NibApi(Protocol):
    Nifti1Header: type[_NiftiHeader]
    def load(self, filename: Path) -> _NiftiImage: ...
    def as_closest_canonical(self, img: _NiftiImage) -> _NiftiImage: ...
    def Nifti1Image(
        self, data: npt.NDArray[np.generic], affine: None, header: _NiftiHeader
    ) -> _NiftiImage: ...


class _MetaTensor(Protocol):
    affine: torch.Tensor
    def as_tensor(self) -> torch.Tensor: ...


class _Detector(Protocol):
    def cpu(self) -> _Detector: ...
    def eval(self) -> _Detector: ...
    def set_target_keys(self, *, box_key: str, label_key: str) -> None: ...
    def set_box_selector_parameters(
        self,
        *,
        score_thresh: float,
        topk_candidates_per_level: int,
        nms_thresh: float,
        detections_per_img: int,
    ) -> None: ...
    def __call__(self, batch: torch.Tensor) -> list[dict[str, torch.Tensor]]: ...


class _ConfigParser(Protocol):
    def read_config(self, path: str) -> None: ...
    def __setitem__(self, key: str, value: str) -> None: ...
    def get_parsed_content(self, key: str) -> object: ...


def _seeded_state(
    shapes: Mapping[str, tuple[int, ...]], seed: int
) -> dict[str, npt.NDArray[np.float32]]:
    tests_dir = str(ROOT / "tests")
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    fn = cast(
        Callable[[Mapping[str, tuple[int, ...]], int], dict[str, npt.NDArray[np.float32]]],
        importlib.import_module("_fixture_inputs").seeded_state,
    )
    return fn(shapes, seed)


def main() -> None:
    """Run MONAI 1.4 detector and bundle postprocessing on real CT input."""
    nib_api = cast(_NibApi, nib)
    nifti_cls = cast(_NiftiImageClass, vars(nib)["Nifti1Image"])
    from_numpy = cast(_TorchBridge, torch).from_numpy
    savez = cast(_ArchiveWriter, np.savez_compressed)
    preprocess_images = cast(
        Callable[[torch.Tensor, int, tuple[int, int, int]], tuple[torch.Tensor, object]],
        importlib.import_module("monai.apps.detection.utils.detector_utils").preprocess_images,
    )
    config_parser_cls = cast(
        type[_ConfigParser], importlib.import_module("monai.bundle").ConfigParser
    )
    meta_tensor_cls = cast(
        Callable[..., _MetaTensor], importlib.import_module("monai.data").MetaTensor
    )
    scale_range_cls = cast(
        Callable[..., Callable[[_MetaTensor], _MetaTensor]],
        importlib.import_module("monai.transforms").ScaleIntensityRange,
    )
    spacing_cls = cast(
        Callable[..., Callable[[_MetaTensor], _MetaTensor]],
        importlib.import_module("monai.transforms").Spacing,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--ct", type=Path, default=Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz"
    )
    args = parser.parse_args()
    if monai_version != "1.4.0" or not torch.__version__.startswith("2.13."):
        raise ValueError("MONAI 1.4.0 and Torch 2.13 are required")
    if args.bundle.name != BUNDLE_REVISION:
        raise ValueError("Supply the pinned lung-nodule bundle snapshot")
    root = ROOT / "tests/fixtures/darwin-arm64"
    with np.load(root / "runner_inputs.npz", allow_pickle=False) as archive:
        inputs: dict[str, object] = {key: archive[key] for key in archive.files}
        cases = list(archive["cases"])
        raw_meta = str(archive["metadata"].item())
    metadata = cast(dict[str, object], json.loads(raw_meta))
    metadata["image_source"] = "HCC-TACE-Seg HCC_063 contrast CT"
    metadata.pop("seed", None)
    inputs["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
    ct = np.asarray(nib_api.load(args.ct).dataobj, dtype=np.float32)
    for case in cases:
        name = str(case)
        raw_header = cast(npt.NDArray[np.uint8], inputs[f"header::{name}"])
        header = nib_api.Nifti1Header(raw_header.tobytes())
        shape = tuple(int(v) for v in header.get_data_shape())
        crop = tuple(
            slice(start, start + size) for start, size in zip((100, 210, 55), shape, strict=True)
        )
        image = nib_api.Nifti1Image(ct[crop].astype(header.get_data_dtype()), None, header)
        if name == "scaled":
            image.header.set_slope_inter(0.5, -200.0)
        inputs[f"nifti::{name}"] = np.frombuffer(image.to_bytes(), dtype=np.uint8)
    canonical = nib_api.as_closest_canonical(
        nifti_cls.from_bytes(cast(npt.NDArray[np.uint8], inputs["nifti::oblique"]).tobytes())
    )
    data = np.asarray(canonical.dataobj, dtype=np.float32)
    spatial = meta_tensor_cls(from_numpy(data[None].copy()), affine=canonical.affine)
    spatial = spacing_cls(pixdim=(0.703125, 0.703125, 1.25), mode="bilinear")(spatial)
    prepared = scale_range_cls(a_min=-1024, a_max=300, b_min=0, b_max=1, clip=True)(spatial)
    config = config_parser_cls()
    config.read_config(str(args.bundle / "configs/inference.json"))
    config["device"] = "$torch.device('cpu')"
    network = cast(torch.nn.Module, config.get_parsed_content("network_def")).cpu().eval()
    seed = 20261007
    weights = _seeded_state(required_shapes(), seed)
    network.load_state_dict(
        {name: from_numpy(value) for name, value in weights.items()}, strict=True
    )
    detector = cast(_Detector, config.get_parsed_content("detector")).cpu().eval()
    detector.set_target_keys(box_key="box", label_key="label")
    detector.set_box_selector_parameters(
        score_thresh=0.02, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300
    )
    postprocess = cast(
        Callable[[dict[str, object]], dict[str, torch.Tensor]],
        config.get_parsed_content("postprocessing"),
    )
    torch.set_num_threads(4)
    with torch.inference_mode():
        batch = prepared.as_tensor()[None]
        padded, _ = preprocess_images(batch, 3, (16, 16, 8))
        maps = cast(dict[str, list[torch.Tensor]], network(padded))
        result = detector(batch)[0]
        world = postprocess({**result, "image": prepared})
    saved: dict[str, object] = {
        "metadata": json.dumps(
            {
                "monai": monai_version,
                "torch": torch.__version__,
                "bundle_revision": BUNDLE_REVISION,
                "image_source": "HCC-TACE-Seg HCC_063 contrast CT",
            },
            allow_nan=False,
        ),
        "case": "oblique",
        "weight_seed": seed,
        "image": batch.numpy(),
        "affine": prepared.affine.numpy(),
        "input_shape": np.asarray(batch.shape),
        "padded_shape": np.asarray(padded.shape[2:]),
        "boxes": result["box"].numpy(),
        "scores": result["label_scores"].numpy(),
        "labels": result["label"].numpy(),
        "world_lps": world["box"].numpy(),
        "world_scores": world["label_scores"].numpy(),
    }
    for key, tensors in maps.items():
        for level, tensor in enumerate(tensors):
            saved[f"{key}_{level}"] = tensor.numpy()
    out = ROOT / "work/real-reference"
    out.mkdir(parents=True, exist_ok=True)
    savez(out / "runner_inputs.npz", **inputs)
    savez(out / "runner_raw.npz", **saved)


if __name__ == "__main__":
    main()
