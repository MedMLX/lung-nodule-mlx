# Technical notes

## Backbone and head memory

The backbone and prediction heads process convolution outputs in slabs sized
by input, weight and stride. Batch norm, ReLU and residual adds run as convolution
epilogues. MaxPool3d consumes conv1 slabs, and the FPN adds each lateral slab.
Above 256 MiB, head GroupNorm reads channels directly in blocks of up to 1,024
values, preserving the FP32 reduction order.

On a reference contrast CT scan with the released weights, `run` with default
arguments matches the previous full-volume implementation across all four
detections (maximum absolute difference 0.0) while cutting peak MLX memory from
10.2 GB to 6.0 GB. Seeded-weight parity with the recorded MONAI references
(`tests/test_equivalence.py`, `tests/test_medmlx.py`) passes at the existing
tolerances.

On MLX 0.32.5 the six head maps match bit for bit, peak MLX memory is 5.95 GB
(5,945,145,436 bytes), and the seeded parity suite passes at the same
tolerances.

For `source-fp32` on Apple M5 GPUs (with TF32 disabled), the stem 7×7×7
convolution uses a direct Metal kernel that preserves the native tap reduction
order, and large 3×3×3 prediction head blocks reuse input-plane transforms via
Winograd F(6, 3) (`medmlx_core.winograd`). The `fast-fp32` precision mode
accelerates stride-1 3×3×3 convolutions using split-FP16 M5 neural accelerators
(NAX), and `fast-fp16` runs those convolutions in native FP16 while retaining
FP32 normalization, 1×1 convolutions, prediction heads, and box decoding.

The runner limits the MLX free cache to 512 MiB during inference, keeps a lower
limit the caller already set, and restores the caller's limit when inference
finishes or raises an error.

## CT resampling

For a diagonal map from output to input voxels, the resampler builds indices
and weights once per axis. Each voxel uses the original eight-corner order
and float64 accumulation before conversion to float32. Maps with off-diagonal
terms use the general trilinear path.

Across six balanced rounds of fresh-process measurements on an Apple M1 Max
(64 GiB) resampling a 512 × 512 × 147 LUNA16 scan (`nodule_01_25mm.nii.gz`) to
512 × 512 × 293 voxels with cached released weights, the separable path reduced
median warm latency from 2.566 s to 1.515 s for `prepare_image` (40.3%–42.9%
paired reduction) and from 28.510 s to 27.454 s for full `run` (3.5%–3.9%
reduction), while lowering peak process footprint from 1336.1 MiB to 1271.6 MiB
on preprocessing and from 8639.8 MiB to 8579.9 MiB on full inference at identical
MLX peak allocation (5715.8 MiB).

| Workload | Warm p50 (s) | First-call p50 (s) | Peak process footprint (MiB) | Peak MLX allocation (MiB) |
| --- | ---: | ---: | ---: | ---: |
| `prepare_image` | 2.566 → 1.515 | 2.679 → 1.636 | 1336.1 → 1271.6 | CPU only |
| `run` | 28.510 → 27.454 | 28.617 → 27.559 | 8639.8 → 8579.9 | 5715.8 → 5715.8 |

A trial C-order conversion during image loading measured 1.547 s warm latency
and a 1274.4 MiB peak footprint on preprocessing (1.1%–3.2% slower than the
separable path).

Prepared voxels and affines matched bit for bit across two LUNA16 scans, an
oblique copy with shear, and nine recorded spacing fixtures. The 41 detections
across the three LUNA16 inputs and the recorded runner fixture had identical
boxes and scores in both RAS and LPS.
