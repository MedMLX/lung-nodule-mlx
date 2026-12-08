"""Hypothesis property tests covering geometry, detector, preprocessing, and runner contracts."""

from __future__ import annotations

import gzip
import math
import os
import tempfile
from pathlib import Path
from typing import Protocol, cast

import nibabel as nib
import numpy as np
import pytest
from _fixture_inputs import seeded_weights
from _nifti_inputs import write_mm_fixture
from _references import FIXTURES, load
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.files import publish
from medmlx_core.typing import MlxRuntime

from lung_nodule_mlx import (
    DIVISIBLE,
    anchors,
    boxes_to_world,
    decode,
    detections,
    medmlx,
    predict_maps,
    required_shapes,
    select_boxes,
)
from lung_nodule_mlx._typing import DoubleArray, FloatArray, Maps, NiftiHeader
from lung_nodule_mlx.spacing import BUNDLE_SPACING, require_bundle_grid, resample_image

REAL_REFERENCES = FIXTURES.parent.parent.parent / "work/real-reference"


class _NibSaver(Protocol):
    def save(self, img: object, filename: Path) -> None: ...


class _NibBytes(Protocol):
    def to_bytes(self) -> bytes: ...


def _rotation_matrix(rx: float, ry: float, rz: float) -> DoubleArray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx_r = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my_r = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz_r = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz_r @ my_r @ mx_r


# --- 178fe99: MONAI 1.4.0 anchor centers & sparse decoding ---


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


@given(seed=st.integers(0, 10_000), grid_xy=st.integers(2, 6), grid_z=st.integers(2, 4))
@settings(max_examples=15, deadline=None)
def test_sparse_detections_match_dense_select_boxes(seed: int, grid_xy: int, grid_z: int) -> None:
    """Sparse candidate decoding in detections() matches dense select_boxes() bit-for-bit."""
    rng = np.random.default_rng(seed)
    shape = (grid_xy * 16, grid_xy * 16, grid_z * 8)
    maps: Maps = {"classification": [], "box_regression": []}
    boxes: list[FloatArray] = []
    logits: list[FloatArray] = []
    for level in range(3):
        factor = 2**level
        grid = (
            (grid_xy * 4) // factor,
            (grid_xy * 4) // factor,
            (grid_z * 4) // factor,
        )
        cls = rng.uniform(-6.0, 2.0, size=(1, 3, *grid)).astype(np.float32)
        reg = rng.normal(0.0, 0.3, size=(1, 18, *grid)).astype(np.float32)
        maps["classification"].append(cls)
        maps["box_regression"].append(reg)
        boxes.append(
            decode(
                reg[0].transpose(1, 2, 3, 0).reshape(-1, 6), anchors(shape, grid, level)
            )
        )
        logits.append(cls[0].transpose(1, 2, 3, 0).reshape(-1, 1))
    expected = select_boxes(boxes, logits, shape)
    actual = detections(maps, shape, shape)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)


# --- Banker's-rounding crop fix in predict_maps ---


@given(
    ox=st.integers(1, 48),
    oy=st.integers(1, 48),
    oz=st.integers(1, 64),
    roi_xy=st.sampled_from([16, 32, 64]),
    roi_z=st.sampled_from([8, 16, 32, 192]),
    force_windows=st.booleans(),
)
@example(ox=16, oy=16, oz=56, roi_xy=512, roi_z=192, force_windows=True)
@example(ox=16, oy=16, oz=8, roi_xy=512, roi_z=192, force_windows=True)
@settings(max_examples=40, deadline=None)
def test_predict_maps_unpad_crop_exact_grid_and_stride(
    ox: int, oy: int, oz: int, roi_xy: int, roi_z: int, force_windows: bool
) -> None:
    """Output grids always match padded // stride (never empty or off-by-one from round())."""
    image = np.full((1, 1, ox, oy, oz), 0.25, dtype=np.float32)
    roi = (roi_xy, roi_xy, roi_z)

    def mock_net(patch: FloatArray) -> Maps:
        px, py, pz = patch.shape[2:]
        return {
            "classification": [
                np.ones(
                    (1, 3, px // (4 * 2**lvl), py // (4 * 2**lvl), pz // (2 * 2**lvl)),
                    np.float32,
                )
                for lvl in range(3)
            ],
            "box_regression": [
                np.zeros(
                    (1, 18, px // (4 * 2**lvl), py // (4 * 2**lvl), pz // (2 * 2**lvl)),
                    np.float32,
                )
                for lvl in range(3)
            ],
        }

    maps, padded = predict_maps(image, mock_net, roi=roi, force_windows=force_windows)
    expected_padded = tuple(
        ((n + d - 1) // d) * d for n, d in zip((ox, oy, oz), DIVISIBLE, strict=True)
    )
    assert padded == expected_padded
    for level in range(3):
        stride = (4 * (2**level), 4 * (2**level), 2 * (2**level))
        expected_grid = tuple(p // s for p, s in zip(padded, stride, strict=True))
        cls_map = maps["classification"][level]
        reg_map = maps["box_regression"][level]
        assert cls_map.shape == (1, 3, *expected_grid)
        assert reg_map.shape == (1, 18, *expected_grid)
        assert all(n >= 1 for n in expected_grid)
        assert [a // b for a, b in zip(padded, expected_grid, strict=True)] == list(stride)
        np.testing.assert_array_equal(cls_map, np.ones_like(cls_map))


# --- 7a151e0 & a8f86a7 & ab074dc: Spacing grid, NIfTI units, and damaged/non-NIfTI rejection ---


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
    axis=st.integers(0, 2),
    offset=st.floats(2e-3, 0.5, allow_nan=False, allow_infinity=False),
    sign=st.sampled_from([-1.0, 1.0]),
    shear=st.floats(0.0, 0.2, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_require_bundle_grid_rejects_off_grid_or_sheared(
    axis: int, offset: float, sign: float, shear: float
) -> None:
    """Any axis outside 1e-3 mm of bundle spacing or any shear fails require_bundle_grid."""
    scales = list(BUNDLE_SPACING)
    scales[axis] += sign * offset
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = np.diag(scales)
    affine[0, 1] = shear
    with pytest.raises(InvalidInputError, match="resample_raw_input=True"):
        require_bundle_grid((4, 4, 4), affine)


@given(unit=st.sampled_from(["unknown", "mm", "meter", "micron"]))
@settings(max_examples=12, deadline=None)
def test_prepare_image_units_contract(unit: str) -> None:
    """Unspecified NIfTI units match mm identically; meter and micron scale to mm."""
    voxels = np.linspace(-1024.0, 300.0, 4 * 4 * 4, dtype=np.float32).reshape((4, 4, 4))
    mm_affine = np.diag([*BUNDLE_SPACING, 1.0])
    scale = {"unknown": 1.0, "mm": 1.0, "meter": 0.001, "micron": 1000.0}[unit]
    stored_affine = mm_affine.copy()
    stored_affine[:3] *= scale
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        mm_path = root / "mm.nii"
        unit_path = root / f"{unit}.nii"
        mm_img = nib.Nifti1Image(voxels, mm_affine)
        cast(NiftiHeader, mm_img.header).set_xyzt_units("mm")
        cast(_NibSaver, nib).save(mm_img, mm_path)

        u_img = nib.Nifti1Image(voxels, stored_affine)
        cast(NiftiHeader, u_img.header).set_xyzt_units(unit)
        cast(_NibSaver, nib).save(u_img, unit_path)

        ref_data, ref_aff = medmlx.prepare_image(mm_path, resample_raw_input=False)
        got_data, got_aff = medmlx.prepare_image(unit_path, resample_raw_input=False)
        if unit == "unknown":
            np.testing.assert_array_equal(got_data, ref_data)
            np.testing.assert_array_equal(got_aff, ref_aff)
        else:
            np.testing.assert_allclose(got_data, ref_data, rtol=0, atol=1e-6)
            np.testing.assert_allclose(got_aff, ref_aff, rtol=0, atol=1e-4)


@given(cut_percent=st.integers(5, 85))
@settings(max_examples=12, deadline=None)
def test_prepare_image_rejects_truncated_nii_gz(cut_percent: int) -> None:
    """Truncated .nii.gz streams raise InvalidInputError rather than EOFError/zlib.error."""
    voxels = np.zeros((4, 4, 4), dtype=np.float32)
    img = nib.Nifti1Image(voxels, np.diag([*BUNDLE_SPACING, 1.0]))
    packed = gzip.compress(cast(_NibBytes, img).to_bytes())
    cutoff = max(1, (len(packed) * cut_percent) // 100)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "truncated.nii.gz"
        path.write_bytes(packed[:cutoff])
        with pytest.raises(InvalidInputError):
            medmlx.prepare_image(path)


@given(bad_val=st.sampled_from([np.nan, np.inf, -np.inf]))
@settings(max_examples=6, deadline=None)
def test_prepare_image_rejects_nonfinite_and_complex(bad_val: float) -> None:
    """Non-finite or complex voxel payloads raise InvalidInputError."""
    affine = np.diag([*BUNDLE_SPACING, 1.0])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        nonfinite_path = root / "nonfinite.nii"
        voxels = np.zeros((4, 4, 4), dtype=np.float32)
        voxels[1, 1, 1] = np.float32(bad_val)
        cast(_NibSaver, nib).save(nib.Nifti1Image(voxels, affine), nonfinite_path)
        with pytest.raises(InvalidInputError):
            medmlx.prepare_image(nonfinite_path)

        complex_path = root / "complex.nii"
        c_voxels = np.ones((4, 4, 4), dtype=np.complex64)
        cast(_NibSaver, nib).save(nib.Nifti1Image(c_voxels, affine), complex_path)
        with pytest.raises(InvalidInputError):
            medmlx.prepare_image(complex_path)


# --- 5b2875d: Cache limit restoration ---


@pytest.mark.mlx
@given(caller_limit_mib=st.integers(64, 1024))
@settings(
    max_examples=8, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_run_restores_caller_cache_limit(
    caller_limit_mib: int, tmp_path: Path
) -> None:
    """medmlx.run preserves a stricter caller cache limit and restores it on success or failure."""
    if not REAL_REFERENCES.exists():
        pytest.skip("real reference fixtures not present")
    from medmlx_core.runtime import import_mlx

    mx = cast(MlxRuntime, import_mlx())
    inputs = load(REAL_REFERENCES / "runner_inputs.npz")
    source = tmp_path / "case.nii"
    write_mm_fixture(source, inputs["nifti::oblique"].tobytes())

    caller_limit = caller_limit_mib * 1024**2
    original = mx.set_cache_limit(caller_limit)
    try:
        bad_dir = tmp_path / "bad_weights"
        bad_dir.mkdir(exist_ok=True)
        with pytest.raises(AssetNotReadyError):
            medmlx.run(image_path=source, weights_path=bad_dir, output_dir=tmp_path / "out_err")
        assert mx.set_cache_limit(caller_limit) == caller_limit

        weights_dir = tmp_path / "ok_weights"
        weights_dir.mkdir(exist_ok=True)
        weights_file = weights_dir / "network.safetensors"
        if not weights_file.exists():
            mx.save_safetensors(str(weights_file), seeded_weights(required_shapes(), 20261007, mx))
        observed_during: list[int] = []
        from lung_nodule_mlx import mlx_detector

        def spy_predict(image: FloatArray, network: object) -> tuple[Maps, tuple[int, ...]]:
            prev = mx.set_cache_limit(caller_limit)
            mx.set_cache_limit(prev)
            observed_during.append(prev)
            return {
                "classification": [np.full((1, 3, 2, 2, 2), -10.0, dtype=np.float32)],
                "box_regression": [np.zeros((1, 18, 2, 2, 2), dtype=np.float32)],
            }, (32, 32, 16)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mlx_detector, "predict_maps", spy_predict)
            medmlx.run(
                image_path=source,
                weights_path=weights_dir,
                output_dir=tmp_path / "out_ok",
                overwrite=True,
            )
        assert observed_during == [min(caller_limit, 512 * 1024**2)]
        assert mx.set_cache_limit(caller_limit) == caller_limit
    finally:
        mx.set_cache_limit(original)


# --- c5e9c03: Atomic publication rollback ---


@given(
    prior_a=st.binary(min_size=1, max_size=64),
    prior_b=st.binary(min_size=1, max_size=64),
    fail_on_second=st.booleans(),
)
@settings(max_examples=15, deadline=None)
def test_publish_rollback_preserves_prior_files_and_cleans_staging(
    prior_a: bytes, prior_b: bytes, fail_on_second: bool
) -> None:
    """Failed publication restores prior files byte-for-byte and removes staging folders."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        first = out / medmlx.BUNDLE_DETECTIONS
        second = out / medmlx.DETECTIONS
        first.write_bytes(prior_a)
        second.write_bytes(prior_b)
        real_replace = os.replace
        target_fail = second if fail_on_second else first

        def failing_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            if Path(dst) == target_fail and Path(src).parent != out:
                raise OSError("injected rename failure")
            real_replace(src, dst)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "replace", failing_replace)
            with pytest.raises(OSError, match="injected rename failure"):
                publish(
                    {
                        first: lambda path: path.write_bytes(b"new a"),
                        second: lambda path: path.write_bytes(b"new b"),
                    }
                )
        assert first.read_bytes() == prior_a
        assert second.read_bytes() == prior_b
        assert sorted(p.name for p in out.iterdir()) == sorted(
            [medmlx.BUNDLE_DETECTIONS, medmlx.DETECTIONS]
        )


# --- Opposite-corner affine AABB ---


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
