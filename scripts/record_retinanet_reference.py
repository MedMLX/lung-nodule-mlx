"""Record pinned MONAI RetinaNet outputs on a small HCC-TACE CT crop."""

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


class _NiftiImage(Protocol):
    @property
    def dataobj(self) -> npt.ArrayLike: ...


class _ConfigParser(Protocol):
    def read_config(self, path: str) -> None: ...
    def __setitem__(self, key: str, value: str) -> None: ...
    def get_parsed_content(self, key: str) -> torch.nn.Module: ...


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
    """Run the bundle's source network with seeded weights and real image voxels."""
    config_parser_cls = cast(
        type[_ConfigParser], importlib.import_module("monai.bundle").ConfigParser
    )
    from_numpy = cast(_TorchBridge, torch).from_numpy
    load_nifti = cast(Callable[[Path], _NiftiImage], vars(nib)["load"])
    savez = cast(_ArchiveWriter, np.savez_compressed)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--ct", type=Path, default=Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz"
    )
    args = parser.parse_args()
    if monai_version != "1.6.0" or not torch.__version__.startswith("2.13."):
        raise ValueError("MONAI 1.6.0 and Torch 2.13 are required")
    if args.bundle.name != BUNDLE_REVISION:
        raise ValueError("Supply the pinned lung-nodule bundle snapshot")
    config = config_parser_cls()
    config.read_config(str(args.bundle / "configs/inference.json"))
    config["device"] = "$torch.device('cpu')"
    network = config.get_parsed_content("network_def").cpu().eval()
    seed = 20261007
    state = _seeded_state(required_shapes(), seed)
    network.load_state_dict(
        {name: from_numpy(value) for name, value in state.items()}, strict=True
    )
    ct = np.asarray(load_nifti(args.ct).dataobj, dtype=np.float32)[100:109, 210:221, 55:60]
    image = np.clip((ct + np.float32(1024)) / np.float32(1324), 0, 1)[None, None]
    torch.set_num_threads(4)
    with torch.inference_mode():
        outputs = cast(dict[str, list[torch.Tensor]], network(from_numpy(image.copy())))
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
        "weight_seed": seed,
        "image": image,
    }
    for key, tensors in outputs.items():
        for level, tensor in enumerate(tensors):
            saved[f"{key}_{level}"] = tensor.numpy()
    destination = ROOT / "work/real-reference/retinanet.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    savez(destination, **saved)


if __name__ == "__main__":
    main()
