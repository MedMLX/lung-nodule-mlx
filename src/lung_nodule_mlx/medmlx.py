"""MedMLX runner for the pinned MONAI lung nodule CT detection bundle.

Research software: it runs MONAI's 3D RetinaNet nodule detector natively in MLX
and writes boxes in world millimeters. Its outputs are not a clinical finding.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, cast

import numpy as np
from medmlx_core.declarations import EstimateImage, ModelDeclaration, physical_extent_mm
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.outputs import artifact
from medmlx_core.runtime import CACHE_LIMIT_VARIABLE, import_mlx, recommended_cache_limit_bytes
from medmlx_core.transforms import orient, scale_intensity_range
from medmlx_core.typing import MlxRuntime
from medmlx_core.volumes import read_volume
from medmlx_core.weights import load_tensors, weights_file, weights_revision

from lung_nodule_mlx._typing import (
    BundleRow,
    Detection,
    DetectionRecord,
    DoubleArray,
    FloatArray,
    Precision,
    RunResult,
)

if TYPE_CHECKING:
    from mlx.core import array

    from lung_nodule_mlx.mlx_model import RetinaNet

MODEL: ModelDeclaration = {
    "id": "lung-nodule",
    "label": "Lung nodule CT detection",
    "task": "detection",
    "run": "lung_nodule_mlx.medmlx:run",
    "validate_arguments": "lung_nodule_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "lung_nodule_mlx.medmlx:estimate_peak_bytes",
    "cohort": "lung_nodule_mlx.medmlx:load_model",
    "input_requirements": [{"images": {"image_path": {"modality": "CT", "units": "HU"}}}],
    # Measured MLX peak for a 512x512x281 chest CT resampled to the model grid;
    # larger inputs need more.
    "peak_memory_gb": 5.93,
    "summary": "MONAI 3D RetinaNet lung nodule boxes and scores for chest CT (bundle 0.6.10).",
    "example_arguments": {
        "image_path": "chest_ct.nii.gz",
        "output_dir": "lung_nodule_out",
    },
}

DETECTIONS = "detections.json"
BUNDLE_DETECTIONS = "bundle_detections.json"
BUNDLE_ID = "lung_nodule_ct_detection"
BUNDLE_VERSION = "0.6.10"
CLASSES = {"0": "nodule"}
_RAS_LPS_FLIP = (-1.0, -1.0, 1.0)
_PRECISIONS = ("source-fp32", "fast-fp32", "fast-fp16")
_BUNDLE_SPACING_MM = (0.703125, 0.703125, 1.25)
_PAD_MULTIPLES = (16, 16, 8)
# Padded voxel count for the measured 512x512x281 chest CT on the bundle grid (512x512x288).
_REF_PADDED_VOXELS = 512 * 512 * 288


def estimate_peak_bytes(
    *,
    arguments: Mapping[str, object],
    images: Sequence[EstimateImage],
    device: Mapping[str, object] | None = None,
    reference_peak_bytes: int | None = None,
) -> int | None:
    """Estimate RetinaNet MLX peak bytes from the resampled, padded 3D grid."""
    if (
        type(reference_peak_bytes) is not int
        or reference_peak_bytes <= 0
        or len(images) != 1
        or arguments.get("weights_path") is not None
    ):
        return None
    precision = arguments.get("precision", "source-fp32")
    if precision not in _PRECISIONS:
        return None
    resample = arguments.get("resample_raw_input", True)
    if type(resample) is not bool:
        return None
    shape = images[0]["shape"]
    if len(shape) != 3 or not all(type(n) is int and 0 < n < 2**31 for n in shape):
        return None
    if resample:
        extent = physical_extent_mm(images[0])
        if extent is None:
            return None
        grid = [
            max(1, math.ceil(mm / target))
            for mm, target in zip(extent, _BUNDLE_SPACING_MM, strict=True)
        ]
    else:
        grid = shape
    padded = [
        math.ceil(size / mult) * mult
        for size, mult in zip(grid, _PAD_MULTIPLES, strict=True)
    ]
    # Keep the measured 512x512x281 peak as a floor; 512x512x192 sliding windows bound
    # per-window activations while padded input and head-map buffers grow with volume.
    extra = max(0, math.prod(padded) - _REF_PADDED_VOXELS)
    return reference_peak_bytes + 4 * 2 * extra


def validate_arguments(
    *,
    resample_raw_input: bool = True,
    precision: Precision = "source-fp32",
    **_: object,
) -> None:
    """Validate lung nodule options without reading files or loading MLX."""
    _validate_options(resample_raw_input, precision)


# Overlapping runs must not interleave changes to MLX's process-wide allocator settings.
_MLX_RUN_LOCK = Lock()


def prepare_image(
    path: Path,
    *,
    resample_raw_input: bool = True,
) -> tuple[FloatArray, DoubleArray]:
    """Load a NIfTI CT and apply the pinned bundle's preprocessing.

    The steps are: load, reorient to the closest RAS axes (no resampling), convert
    spatial units to mm (unspecified units are taken as mm, as MONAI's readers
    do), optionally resample (the bundle's ``Spacingd``), and
    scale HU from [-1024, 300] linearly into [0, 1] with clipping. The bundle
    disables ``Spacingd`` by default (``whether_raw_luna16=false``) without
    checking spacing. The default here, ``resample_raw_input=True``, enables the
    resampling, as the bundle's ``whether_raw_luna16=true`` does.
    ``resample_raw_input=False`` requires an image already on the bundle's
    0.703125 x 0.703125 x 1.25 mm grid, meaning one ``Spacingd`` would leave
    unchanged (each axis within 1e-3 mm, no shear), and rejects any other.

    Returns:
        Contiguous float32 ``(1, 1, X, Y, Z)`` voxels, with the spatial axes in
        the RAS-oriented array order, and the float64 4x4 voxel-to-world affine in
        mm (RAS) of those voxels.

    Raises:
        InvalidInputError: The file is not a readable real, finite scalar 3D NIfTI
            with an invertible affine, its spatial units are not mm, meter, micron
            or unspecified,
            ``resample_raw_input`` is not a bool, the image cannot be resampled,
            or, without resampling, it is off the bundle grid.
    """

    if not isinstance(cast(object, resample_raw_input), bool):
        raise InvalidInputError("resample_raw_input must be a boolean")
    volume = read_volume(path, role="image_path", dtype=np.float32)
    oriented, affine = orient(volume.data[None], volume.affine, "RAS")
    data = oriented[0]
    from lung_nodule_mlx.spacing import require_bundle_grid, resample_image

    if resample_raw_input:
        data, affine = resample_image(data, affine)
    else:
        require_bundle_grid(data.shape, affine)
    scaled = scale_intensity_range(data, -1024, 300, 0, 1)
    return np.ascontiguousarray(scaled[None, None]), affine


def bundle_rows(source_image: str, world_lps: FloatArray, scores: FloatArray) -> list[BundleRow]:
    """MONAI bundle output rows: patient-LPS ``cccwhd`` boxes with class 0 scores.

    ``world_lps`` is a float32 ``(N, 6)`` array of ``(cx, cy, cz, w, h, d)`` in mm
    and ``scores`` the matching ``(N,)`` scores. The bundle writes one row per
    image, so the result has a single element with parallel per-box lists.
    """

    return [
        {
            "image": source_image,
            "box": world_lps.tolist(),
            "label": [0] * len(world_lps),
            "label_scores": scores.tolist(),
        }
    ]


def detection_record(rows: list[BundleRow], source_output: str) -> DetectionRecord:
    """Flatten bundle rows into the RAS ``medmlx.detections.v1`` record.

    Box centers move from the rows' patient LPS to NIfTI RAS by negating x and y;
    sizes are unchanged. ``source_output`` names the bundle-format file the
    detections came from.
    """

    detections: list[Detection] = []
    for row in rows:
        for box, label, score in zip(row["box"], row["label"], row["label_scores"], strict=True):
            center = np.asarray(box[:3], dtype=np.float64) * _RAS_LPS_FLIP
            detections.append(
                {
                    "box": [
                        float(center[0]),
                        float(center[1]),
                        float(center[2]),
                        float(box[3]),
                        float(box[4]),
                        float(box[5]),
                    ],
                    "label": int(label),
                    "score": float(score),
                    "source_image": row["image"],
                }
            )
    return {
        "schema_version": "medmlx.detections.v1",
        "model_id": BUNDLE_ID,
        "source_format": f"monai.{BUNDLE_ID}.v{BUNDLE_VERSION}",
        "coordinate_space": "image_physical",
        "coordinate_convention": "nifti_ras",
        "source_coordinate_space": "dicom_patient_lps",
        "units": "mm",
        "box_mode": "cccwhd",
        "classes": dict(CLASSES),
        "source_output": source_output,
        "detections": detections,
    }


def load_weights(path: Path) -> dict[str, array]:
    """Load converted safetensors and require the released graph's FP32 ODHWI tensors.

    Raises:
        AssetNotReadyError: The file is unreadable, its tensor names differ from
            the released graph (batch-norm counters are not expected), or a tensor
            has the wrong shape, is not float32 or is not finite.
    """

    from lung_nodule_mlx.mlx_model import required_shapes

    expected = {
        name: shape if len(shape) != 5 else (shape[0], *shape[2:], shape[1])
        for name, shape in required_shapes().items()
        if not name.endswith("num_batches_tracked")
    }
    return load_tensors(path, model_id="lung-nodule", label="Lung detector", shapes=expected)


def run(
    *,
    image_path: PathLike,
    weights_path: PathLike | None = None,
    output_dir: PathLike,
    overwrite: bool = False,
    resample_raw_input: bool = True,
    precision: Precision = "source-fp32",
) -> RunResult:
    """Detect lung nodule candidates in one chest CT volume.

    The default reorients to RAS and resamples to the bundle's
    (0.703125, 0.703125, 1.25) mm grid, mirroring the bundle's
    ``whether_raw_luna16=true`` mode, so ordinary CT works as is. Pass
    ``resample_raw_input=False`` for images already on that grid (each axis
    within 1e-3 mm, no shear), as the bundle's own default mode (``Spacingd``
    disabled) expects; it rejects any other image.
    Spacing uses trilinear interpolation, border padding, align_corners=False,
    float64 computation and float32 output; rotation is retained and shear
    removed. Both modes map decoded boxes with the prepared affine and MONAI's
    opposite-corner convention. Intensities are clipped from -1024 to 300 HU and
    scaled linearly into [0, 1], padded to (16, 16, 8) multiples, and passed
    through FP32 RetinaNet, with 512x512x192 constant-weight sliding windows for
    larger volumes. Up to 300 boxes remain after the score threshold (0.02),
    top-1000 selection per level, and NMS (IoU 0.22). Ties are ordered by
    original index; this can select different overlapping boxes from MONAI. To
    detect nodules in several CTs with one loaded network, use :func:`load_model`.

    Research software; the boxes are model output for review, not a diagnosis.

    Args:
        image_path: Chest CT volume in Hounsfield units (NIfTI), with mm, meter
            or micron spatial units; unspecified units are taken as mm.
        weights_path: Optional model folder containing ``network.safetensors``. Omit
            to download ``MedMLX/retinanet-lung-nodule-mlx`` automatically.
        output_dir: Directory for the outputs; created if missing.
        overwrite: Replace existing outputs (default ``False``); must be a bool.
            Outputs may not alias each other or the input. New outputs
            replace earlier ones only after the whole run succeeds. Alias detection is
            a preflight check, not protection against concurrent path changes.
        resample_raw_input: Resample the CT to the bundle grid (default ``True``).
            ``False`` requires inputs already on that grid and rejects others.
        precision: ``source-fp32`` (default) keeps the exact ``mx.conv3d`` FP32
            graph. ``fast-fp32`` uses M5 NAX split-FP16 for stride-1 3x3x3
            convolutions; ``fast-fp16`` runs those 3x3x3 convolutions in native
            FP16 while keeping normalization, 1x1 convs, heads and box decoding
            in FP32.

    Returns:
        ``outputs`` maps ``detections`` to ``detections.json``, a
        ``medmlx.detections.v1`` record of ``cccwhd`` boxes (world center x/y/z
        and size in mm) in the input image's NIfTI RAS space with class
        ``0`` (nodule) scores, and ``bundle_detections`` to
        ``bundle_detections.json``, the same boxes in the MONAI bundle's
        patient-LPS output format. ``artifacts`` marks both as ``detection_set``:
        ``detections`` in ``image_physical`` space (NIfTI RAS mm) and
        ``bundle_detections`` in ``patient`` space (DICOM LPS mm); neither is
        on the input's voxel grid. ``details`` holds the detection count and
        runtime facts.

    Raises:
        InvalidInputError: The input is missing, not a finite scalar 3D image
            with mm, meter or micron units, off the bundle grid with
            ``resample_raw_input=False``, ``overwrite`` or ``resample_raw_input``
            is not a bool, ``output_dir`` is not a directory, outputs exist and
            ``overwrite`` is false, or an output aliases an input or another output.
            All but the image contents are checked before weights are downloaded.
        AssetNotReadyError: The weights are missing, unreadable, or do not match
            the released graph.
        ModelExecutionError: The network produced non-finite head maps.
    """

    source, detections_file, bundle_file = _targets(
        image_path, output_dir, overwrite, resample_raw_input, precision
    )
    network_file = weights_file("lung-nodule", weights_path, "network.safetensors")
    # Host preparation precedes asset loading so input errors surface before MLX work.
    image, affine = prepare_image(source, resample_raw_input=resample_raw_input)
    mx = import_mlx()
    return _detect(
        mx, lambda: _build_network(mx, network_file, precision), image, affine, source,
        detections_file, bundle_file, resample_raw_input=resample_raw_input,
        precision=precision, revision=weights_revision(network_file.parent),
    )


class LungNoduleModel:
    """One loaded lung nodule detector reused for serial CT volumes until :meth:`close`.

    Weight admission and network construction happen once, for one ``precision``;
    each :meth:`run` call then has the one-shot :func:`run` contract for one CT.
    The model owns only the network: images, head maps and detections belong to
    each call, and MLX's buffer cache is cleared after each call.
    ``weights_revision`` is read at loading.
    """

    def __init__(
        self, *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
    ) -> None:
        """Admit and load the checkpoint, raising like :func:`run`."""
        _check_precision(precision)
        mx = import_mlx()
        network_file = weights_file("lung-nodule", weights_path, "network.safetensors")
        self._mx = mx
        self._precision: Precision = precision
        self._revision = weights_revision(network_file.parent)
        with _cache_limited(mx):
            self._network: RetinaNet | None = _build_network(mx, network_file, precision)

    def run(
        self,
        *,
        image_path: PathLike,
        output_dir: PathLike,
        overwrite: bool = False,
        resample_raw_input: bool = True,
    ) -> RunResult:
        """Detect nodules in one CT with the loaded network; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        network = self._network
        if network is None:
            raise RuntimeError("Lung nodule model is closed")
        try:
            source, detections_file, bundle_file = _targets(
                image_path, output_dir, overwrite, resample_raw_input, self._precision
            )
            image, affine = prepare_image(source, resample_raw_input=resample_raw_input)
            return _detect(
                self._mx, lambda: network, image, affine, source, detections_file, bundle_file,
                resample_raw_input=resample_raw_input, precision=self._precision,
                revision=self._revision,
            )
        finally:
            # Return this case's freed buffers so the next case starts from the
            # resident weights alone, as a one-shot run in a new process would.
            self._mx.clear_cache()

    def close(self) -> None:
        """Release the network; later :meth:`run` calls raise ``RuntimeError``."""
        self._network = None
        self._mx.clear_cache()

    def __enter__(self) -> LungNoduleModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
) -> LungNoduleModel:
    """Load the lung nodule detector once to scan several CTs, or for a MedMLX cohort.

    ``weights_path`` and ``precision`` have their meaning in :func:`run`. Close the
    returned model, or use it as a context manager, to release it.
    """
    return LungNoduleModel(weights_path=weights_path, precision=precision)


def _check_precision(precision: str) -> None:
    """Reject an unknown precision."""
    if precision not in _PRECISIONS:
        raise InvalidInputError(f"Unknown lung nodule precision {precision!r}")


def _validate_options(resample_raw_input: bool, precision: str) -> None:
    """Validate pure lung nodule runner options."""
    if not isinstance(cast(object, resample_raw_input), bool):
        raise InvalidInputError("resample_raw_input must be true or false")
    _check_precision(precision)


def _targets(
    image_path: PathLike,
    output_dir: PathLike,
    overwrite: bool,
    resample_raw_input: bool,
    precision: str,
) -> tuple[Path, Path, Path]:
    """Return the CT, detections and bundle paths after the preflight checks."""
    source = input_file("image_path", image_path)
    _validate_options(resample_raw_input, precision)
    targets = output_targets(
        output_dir, {"detections": DETECTIONS, "bundle_detections": BUNDLE_DETECTIONS},
        overwrite=overwrite, inputs=[source],
    )
    return source, targets["detections"], targets["bundle_detections"]


def _cache_limit_bytes() -> int | None:
    """Return the run's cache cap in bytes, or None when the environment turns it off.

    The 512 MiB it replaces had no recorded measurement, so the default is the
    host-aware ``recommended_cache_limit_bytes()``.
    """
    raw = os.environ.get(CACHE_LIMIT_VARIABLE)
    if raw is None or not raw.strip():
        return recommended_cache_limit_bytes()
    text = raw.strip().casefold()
    if text in {"off", "unlimited", "none"}:
        return None
    if not (text.isascii() and text.isdigit()):
        raise InvalidInputError(
            f"{CACHE_LIMIT_VARIABLE} must be a non-negative integer (MiB) or "
            f"'unlimited'; got {raw!r}"
        )
    return int(text) << 20


@contextmanager
def _cache_limited(mx: MlxRuntime) -> Generator[None]:
    """Hold the run lock with MLX's cache limit capped, restoring the caller's.

    The cap is ``MEDMLX_MLX_CACHE_LIMIT_MB`` when set (``off``/``unlimited``/``none``
    leaves the current limit), else ``recommended_cache_limit_bytes()``. A stricter
    caller limit is kept.
    """
    cache_limit = _cache_limit_bytes()
    with _MLX_RUN_LOCK:
        if cache_limit is None:
            yield
            return
        previous_cache_limit = mx.set_cache_limit(cache_limit)
        try:
            if previous_cache_limit < cache_limit:
                # Keep a caller's stricter limit instead of raising it for the run.
                mx.set_cache_limit(previous_cache_limit)
            yield
        finally:
            mx.set_cache_limit(previous_cache_limit)


def _build_network(mx: MlxRuntime, network_file: Path, precision: Precision) -> RetinaNet:
    """Load the checkpoint, materialize its tensors and build the detector graph."""
    from lung_nodule_mlx.mlx_model import RetinaNet

    weights = load_weights(network_file)
    mx.eval(weights)
    return RetinaNet(weights, mx=mx, precision=precision)


def _detect(
    mx: MlxRuntime,
    build: Callable[[], RetinaNet],
    image: FloatArray,
    affine: DoubleArray,
    source: Path,
    detections_file: Path,
    bundle_file: Path,
    *,
    resample_raw_input: bool,
    precision: Precision,
    revision: str | None,
) -> RunResult:
    """Run the detector on one prepared CT, then write and describe its detection files."""
    from lung_nodule_mlx.boxes import boxes_to_world
    from lung_nodule_mlx.mlx_detector import detections, predict_maps

    with _cache_limited(mx):
        mx.reset_peak_memory()
        network = build()
        maps, shape = predict_maps(image, network)
        peak_memory_bytes = mx.get_peak_memory()
    if any(not np.isfinite(a).all() for values in maps.values() for a in values):
        raise ModelExecutionError("Non-finite lung detector head maps")
    boxes, scores, _ = detections(maps, shape, image.shape[2:])
    # The bundle's output convention is patient LPS; the record converts centers to RAS.
    lps = affine.copy()
    lps[:2] *= -1
    world = boxes_to_world(boxes, lps)
    rows = bundle_rows(str(source.resolve()), world, scores)
    record = detection_record(rows, bundle_file.resolve().as_posix())
    bundle_text = json.dumps(rows, indent=2, allow_nan=False) + "\n"
    record_text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
    publish({
        bundle_file: lambda path: path.write_text(bundle_text, encoding="utf-8"),
        detections_file: lambda path: path.write_text(record_text, encoding="utf-8"),
    })
    return {
        "outputs": {
            "detections": detections_file.resolve().as_posix(),
            "bundle_detections": bundle_file.resolve().as_posix(),
        },
        "artifacts": {
            "detections": artifact(kind="detection_set", coordinate_space="image_physical"),
            "bundle_detections": artifact(kind="detection_set", coordinate_space="patient"),
        },
        "details": {
            "weights_revision": revision,
            "detection_count": len(boxes),
            "max_score": float(scores.max()) if len(scores) else None,
            "coordinate_convention": "nifti_ras",
            "box_mode": "cccwhd",
            "units": "mm",
            "classes": dict(CLASSES),
            "input_shape": list(image.shape),
            "resample_raw_input": resample_raw_input,
            "prepared_affine": affine.tolist(),
            "padded_shape": list(shape),
            "dtype": "float32",
            "precision": precision,
            "device": str(mx.default_device()),
            "peak_memory_bytes": peak_memory_bytes,
        },
    }
