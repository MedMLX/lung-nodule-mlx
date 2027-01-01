"""Record MONAI spacing and intensity outputs on HCC-TACE CT crops."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import nibabel as nib
import numpy as np
import numpy.typing as npt
import torch
from monai import __version__ as monai_version

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/darwin-arm64/spacing.npz"
OUTPUT = ROOT / "work/real-reference/spacing.npz"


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


def main() -> None:
    """Run pinned MONAI transforms on CT voxels with controlled NIfTI geometries."""
    nib_api = cast(_NibApi, nib)
    nifti_cls = cast(_NiftiImageClass, vars(nib)["Nifti1Image"])
    from_numpy = cast(_TorchBridge, torch).from_numpy
    savez = cast(_ArchiveWriter, np.savez_compressed)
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

    if monai_version != "1.6.1" or not torch.__version__.startswith("2.13."):
        raise ValueError("MONAI 1.6.1 and Torch 2.13 are required")
    ct = np.asarray(
        nib_api.load(Path.home() / ".cache/medmlx/test-data/hcc_063_ct.nii.gz").dataobj,
        dtype=np.float32,
    )
    with np.load(FIXTURE, allow_pickle=False) as archive:
        saved: dict[str, object] = {key: archive[key] for key in archive.files}
        cases = list(archive["cases"])
        raw_meta = str(archive["metadata"].item())
    metadata = cast(dict[str, object], json.loads(raw_meta))
    metadata["image_source"] = "HCC-TACE-Seg HCC_063 contrast CT"
    metadata.pop("seed", None)
    metadata.update(monai=monai_version, torch=torch.__version__, numpy=np.__version__)
    saved["metadata"] = np.asarray(json.dumps(metadata, allow_nan=False))
    for case in cases:
        name = str(case)
        raw_header = cast(npt.NDArray[np.uint8], saved[f"header::{name}"])
        header = nib_api.Nifti1Header(raw_header.tobytes())
        shape = tuple(int(v) for v in header.get_data_shape())
        slices = tuple(
            slice(start, start + length)
            for start, length in zip((100, 210, 55), shape, strict=True)
        )
        voxels = ct[slices].astype(header.get_data_dtype())
        image = nib_api.Nifti1Image(voxels, None, header)
        if name == "scaled":
            image.header.set_slope_inter(0.5, -200.0)
        saved[f"nifti::{name}"] = np.frombuffer(image.to_bytes(), dtype=np.uint8)
        canonical = nib_api.as_closest_canonical(nifti_cls.from_bytes(image.to_bytes()))
        oriented = np.asarray(canonical.dataobj, dtype=np.float32)
        saved[f"oriented::{name}"] = oriented
        saved[f"source_affine::{name}"] = canonical.affine
        source = meta_tensor_cls(from_numpy(oriented[None].copy()), affine=canonical.affine)
        result = spacing_cls(pixdim=(0.703125, 0.703125, 1.25), mode="bilinear")(source)
        sampled = result.as_tensor().numpy()[0]
        saved[f"sampled::{name}"] = sampled
        saved[f"affine::{name}"] = result.affine.numpy()
        prepared = scale_range_cls(a_min=-1024, a_max=300, b_min=0, b_max=1, clip=True)(result)
        saved[f"prepared::{name}"] = prepared.as_tensor().numpy()[None]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    savez(OUTPUT, **saved)


if __name__ == "__main__":
    main()
