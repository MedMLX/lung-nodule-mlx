"""Bundle spacing validation and resampling via ``medmlx_core``.

Only the pinned bundle's 3D, ``diagonal=False``, ``align_corners=False``,
float64-grid configuration is exposed. Computation follows MONAI's
``Spacing(..., mode="bilinear")`` and returns contiguous float32 voxels.
"""

from __future__ import annotations

import numpy as np
from medmlx_core.errors import InvalidInputError
from medmlx_core.geometry import affine_to_spacing
from medmlx_core.metal_resample import bundle_resample
from medmlx_core.transforms import resample_plan, spacing_grid
from numpy.typing import NDArray

BUNDLE_SPACING = (0.703125, 0.703125, 1.25)


def _bundle_target(
    shape: tuple[int, ...], affine: NDArray[np.float64]
) -> tuple[NDArray[np.float64], tuple[int, int, int]]:
    """Compute MONAI's bundle output affine and shape, raising ``InvalidInputError`` if singular."""
    try:
        return spacing_grid(affine, shape, BUNDLE_SPACING)
    except np.linalg.LinAlgError as error:
        raise InvalidInputError("Lung resampling requires an invertible image affine") from error


def require_bundle_grid(shape: tuple[int, ...], affine: NDArray[np.float64]) -> None:
    """Reject an image unless the bundle's ``Spacingd`` would leave it unchanged.

    This is the pre-resampled contract: every axis within MONAI's ``AFFINE_TOL``
    (1e-3 mm) of the bundle spacing and no shear, so the unresampled path sees the
    same voxels and affine as ``resample_raw_input=True``. Rotation is allowed,
    as ``Spacingd`` keeps it.

    Raises:
        InvalidInputError: The image is off the bundle grid or its affine is
            singular.
    """
    target, target_shape = _bundle_target(shape, affine)
    if resample_plan(affine, target, shape, target_shape) is not None:
        spacing = ", ".join(f"{v:.6g}" for v in affine_to_spacing(affine, 3))
        raise InvalidInputError(
            f"Lung MLX expects the bundle's 0.703125 x 0.703125 x 1.25 mm grid "
            f"(within 1e-3 mm per axis, no shear); this image has ({spacing}) mm "
            "voxel axes. Use resample_raw_input=True to resample it."
        )


def resample_image(
    data: NDArray[np.float32],
    affine: NDArray[np.float64],
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    """Resample scalar 3D HU voxels to the bundle grid, before intensity scaling.

    Delegates grid calculation and trilinear sampling to
    ``medmlx_core.transforms.spacing_grid`` and
    ``medmlx_core.metal_resample.bundle_resample`` with ``arithmetic="aten"``.

    Args:
        data: Finite float32 3D HU voxels, indexed by the affine's voxel axes.
        affine: Float64 4x4 voxel-to-world affine in mm.

    Returns:
        ``(voxels, affine)``: contiguous voxels on the bundle grid
        (0.703125 x 0.703125 x 1.25 mm, axes within 1e-3 mm of that kept as they
        are) and its affine. If no resampling is needed, a contiguous copy of the
        input voxels and a copy of the affine.

    Raises:
        InvalidInputError: The data is not a finite float32 3D array, or the
            affine is not a finite, invertible, homogeneous 4x4 matrix.
    """
    if data.ndim != 3 or any(n <= 0 for n in data.shape):
        raise InvalidInputError("Lung resampling requires a scalar 3D image")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise InvalidInputError("Lung resampling requires a finite 4x4 image affine")
    if data.dtype != np.float32 or not np.isfinite(data).all():
        raise InvalidInputError("Lung resampling requires finite float32 image data")
    if not np.array_equal(affine[3], [0, 0, 0, 1]):
        raise InvalidInputError("Lung resampling requires a homogeneous image affine")
    target, target_shape = _bundle_target(data.shape, affine)
    resampled, out_affine = bundle_resample(
        data[None],
        affine,
        target,
        target_shape,
        arithmetic="aten",
    )
    return np.ascontiguousarray(resampled[0]), out_affine
