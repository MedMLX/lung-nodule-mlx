"""Hypothesis property tests covering anchor, grid, and world-box geometry contracts."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lung_nodule_mlx import anchors, boxes_to_world
from lung_nodule_mlx._typing import DoubleArray
from lung_nodule_mlx.spacing import BUNDLE_SPACING, require_bundle_grid, resample_image


def _rotation_matrix(rx: float, ry: float, rz: float) -> DoubleArray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx_r = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my_r = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz_r = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz_r @ my_r @ mx_r


@given(
    gx=st.integers(1, 5),
    gy=st.integers(1, 5),
    gz=st.integers(1, 5),
    level=st.integers(0, 2),
    data=st.data(),
)
@settings(max_examples=30, deadline=None)
def test_anchors_monai_14_centers_and_sparse_gather(
    gx: int, gy: int, gz: int, level: int, data: st.DataObject
) -> None:
    """Anchors place centers at index * stride (MONAI 1.4.0) and sparse gather matches dense."""
    strides = (4 * (2**level), 4 * (2**level), 2 * (2**level))
    grid = (gx, gy, gz)
    shape = tuple(g * s for g, s in zip(grid, strides, strict=True))
    dense = anchors(shape, grid, level)
    total = gx * gy * gz * 3
    assert dense.shape == (total, 6)
    assert dense.dtype == np.float32

    # Centers of symmetric base boxes lie at index * stride (never index * stride + stride // 2).
    centers = (dense[:, :3] + dense[:, 3:]) / np.float32(2)
    expected_positions = np.stack(
        np.meshgrid(
            *(np.arange(g, dtype=np.float32) * s for g, s in zip(grid, strides, strict=True)),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    expected_centers = np.repeat(expected_positions, 3, axis=0)
    np.testing.assert_array_equal(centers, expected_centers)

    indices = np.asarray(
        data.draw(st.lists(st.integers(0, total - 1), min_size=0, max_size=min(total, 24))),
        dtype=np.int64,
    )
    sparse = anchors(shape, grid, level, indices=indices)
    np.testing.assert_array_equal(sparse, dense[indices])


@given(
    rx=st.floats(-0.4, 0.4, allow_nan=False, allow_infinity=False),
    ry=st.floats(-0.4, 0.4, allow_nan=False, allow_infinity=False),
    rz=st.floats(-0.4, 0.4, allow_nan=False, allow_infinity=False),
    dx=st.floats(-8e-4, 8e-4, allow_nan=False, allow_infinity=False),
    dy=st.floats(-8e-4, 8e-4, allow_nan=False, allow_infinity=False),
    dz=st.floats(-8e-4, 8e-4, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_require_bundle_grid_accepts_rotated_within_tol(
    rx: float, ry: float, rz: float, dx: float, dy: float, dz: float
) -> None:
    """Rotated images within AFFINE_TOL without shear pass grid check unchanged."""
    rot = _rotation_matrix(rx, ry, rz)
    scales = np.array([BUNDLE_SPACING[0] + dx, BUNDLE_SPACING[1] + dy, BUNDLE_SPACING[2] + dz])
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot @ np.diag(scales)
    shape = (4, 5, 4)
    require_bundle_grid(shape, affine)
    voxels = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
    resampled, out_affine = resample_image(voxels, affine)
    np.testing.assert_array_equal(resampled, voxels)
    np.testing.assert_array_equal(out_affine, affine)


@given(
    x0=st.floats(-200.0, 200.0, allow_nan=False, allow_infinity=False),
    y0=st.floats(-200.0, 200.0, allow_nan=False, allow_infinity=False),
    z0=st.floats(-200.0, 200.0, allow_nan=False, allow_infinity=False),
    w=st.floats(1.0, 100.0, allow_nan=False, allow_infinity=False),
    h=st.floats(1.0, 100.0, allow_nan=False, allow_infinity=False),
    d=st.floats(1.0, 100.0, allow_nan=False, allow_infinity=False),
    flip_x=st.sampled_from([-1.0, 1.0]),
    flip_y=st.sampled_from([-1.0, 1.0]),
    flip_z=st.sampled_from([-1.0, 1.0]),
)
@settings(max_examples=30, deadline=None)
def test_boxes_to_world_non_negative_and_axis_aligned_aabb(
    x0: float,
    y0: float,
    z0: float,
    w: float,
    h: float,
    d: float,
    flip_x: float,
    flip_y: float,
    flip_z: float,
) -> None:
    """boxes_to_world yields non-negative extents and encloses all 8 axis-aligned corners."""
    boxes = np.array([[x0, y0, z0, x0 + w, y0 + h, z0 + d]], dtype=np.float32)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = flip_x * BUNDLE_SPACING[0]
    affine[1, 1] = flip_y * BUNDLE_SPACING[1]
    affine[2, 2] = flip_z * BUNDLE_SPACING[2]
    affine[:3, 3] = np.array([-150.0, 120.0, -300.0])

    world = boxes_to_world(boxes, affine)
    assert world.shape == (1, 6)
    assert world.dtype == np.float32
    assert np.all(world[:, 3:] >= 0.0)

    lo = world[0, :3] - world[0, 3:] / np.float32(2)
    hi = world[0, :3] + world[0, 3:] / np.float32(2)
    mat = affine.astype(np.float32)
    for cx in (boxes[0, 0], boxes[0, 3]):
        for cy in (boxes[0, 1], boxes[0, 4]):
            for cz in (boxes[0, 2], boxes[0, 5]):
                pt = (mat @ np.array([cx, cy, cz, 1.0], dtype=np.float32))[:3]
                assert np.all(pt >= lo - 1e-4) and np.all(pt <= hi + 1e-4)
