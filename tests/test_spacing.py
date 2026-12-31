"""Offline parity with MONAI Spacingd and the pinned bundle's box transforms."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Protocol, cast

import nibabel as nib
import numpy as np
import pytest
from _nifti_inputs import write_mm_fixture
from _references import FIXTURES, load
from medmlx_core.errors import InvalidInputError
from numpy.typing import NDArray

from lung_nodule_mlx import boxes_to_world, medmlx, resample_image

SAVED = load(FIXTURES.parent.parent.parent / "work/real-reference/spacing.npz")
CASES = [str(name) for name in SAVED["cases"]]


def _recorded[T: np.generic](key: str, dtype: type[T]) -> NDArray[T]:
    """Check the stored precision without rounding the reference to the expected dtype."""
    data = SAVED[key]
    assert data.dtype == np.dtype(dtype), key
    return cast(NDArray[T], data)


class _ImageWriter(Protocol):
    """NiBabel accepts a NumPy volume and voxel-to-world affine for MGH images."""

    def MGHImage(
        self, dataobj: NDArray[np.float32], affine: NDArray[np.float64],
    ) -> nib.MGHImage: ...

    def save(self, img: nib.MGHImage, filename: Path) -> None: ...


@pytest.mark.parametrize("case", CASES)
def test_spacing_matches_monai(case: str) -> None:
    """Compare image resampling and affine with the recorded MONAI spacing."""
    actual, affine = resample_image(
        _recorded(f"oriented::{case}", np.float32),
        _recorded(f"source_affine::{case}", np.float64),
    )
    expected = _recorded(f"sampled::{case}", np.float32)
    assert actual.dtype == expected.dtype == np.float32
    assert actual.shape == expected.shape
    # Float64 grid normalization and CPU BLAS round differently before FP32 output.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
    assert affine.dtype == np.float64
    np.testing.assert_allclose(affine, _recorded(f"affine::{case}", np.float64), rtol=0, atol=1e-12)


# MONAI Spacingd leaves these unchanged, so the unresampled mode must accept them.
ON_GRID = {"target", "near_target"}


@pytest.mark.parametrize("resample", [True, False], ids=["resampled", "unresampled"])
@pytest.mark.parametrize("case", CASES)
def test_prepare_image_matches_monai(tmp_path: Path, case: str, resample: bool) -> None:
    """Compare prepared CT voxels and affine with MONAI; unresampled mode rejects off-grid input."""
    path = tmp_path / f"{case}.nii"
    write_mm_fixture(path, SAVED[f"nifti::{case}"].tobytes())
    if not resample and case not in ON_GRID:
        with pytest.raises(InvalidInputError, match="resample_raw_input=True"):
            medmlx.prepare_image(path, resample_raw_input=False)
        return
    actual, affine = medmlx.prepare_image(path, resample_raw_input=resample)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    expected = _recorded(f"prepared::{case}", np.float32)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1.2e-7)
    np.testing.assert_allclose(affine, _recorded(f"affine::{case}", np.float64), rtol=0, atol=1e-12)


@pytest.mark.parametrize("problem", ["truncated", "mgh"])
def test_prepare_image_rejects_damaged_and_non_nifti_files(tmp_path: Path, problem: str) -> None:
    """A cut-off .nii.gz and a valid MGH volume are input errors, not decoder errors."""
    if problem == "truncated":
        path = tmp_path / "ct.nii.gz"
        message = r"NIfTI|voxels cannot be read"
        packed = gzip.compress(SAVED[f"nifti::{CASES[0]}"].tobytes())
        # The header still parses; the voxels end early.
        path.write_bytes(packed[: len(packed) // 2])
    else:
        path = tmp_path / "ct.mgz"
        message = r"image_path must use a \.nii or \.nii\.gz file"
        writer = cast(_ImageWriter, nib)
        volume = writer.MGHImage(
            _recorded(f"oriented::{CASES[0]}", np.float32),
            _recorded(f"source_affine::{CASES[0]}", np.float64),
        )
        writer.save(volume, path)
    with pytest.raises(InvalidInputError, match=message):
        medmlx.prepare_image(path)


@pytest.mark.parametrize("case", sorted(ON_GRID))
def test_unspecified_units_are_millimetres_as_in_monai(tmp_path: Path, case: str) -> None:
    """MONAI reads unknown units as mm; the unresampled path must too."""
    path = tmp_path / f"{case}.nii"
    write_mm_fixture(path, SAVED[f"nifti::{case}"].tobytes(), units="unknown")
    actual, affine = medmlx.prepare_image(path, resample_raw_input=False)
    expected = _recorded(f"prepared::{case}", np.float32)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1.2e-7)
    np.testing.assert_allclose(affine, _recorded(f"affine::{case}", np.float64), rtol=0, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_world_boxes_match_monai(case: str) -> None:
    """Compare LPS world boxes, including empty results, with MONAI."""
    affine = _recorded(f"affine::{case}", np.float64).copy()
    affine[:2] *= -1
    actual = boxes_to_world(_recorded(f"clipped::{case}", np.float32), affine)
    expected = _recorded(f"world_lps::{case}", np.float32)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=0, atol=8e-6)
