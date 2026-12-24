# Technical notes

These notes cover how the backbone and heads limit peak memory, and how the CT
resampler works. The [README](../README.md) covers usage.

## Backbone and head memory

The slab pipeline cuts peak MLX memory on a reference contrast CT from 10.2 GB
to 6.0 GB with identical outputs.

| Check | Result |
| --- | --- |
| `run` with default arguments on a reference contrast CT, released weights | All four detections match the previous full-volume implementation (maximum absolute difference 0.0) |
| Peak MLX memory | 10.2 GB → 6.0 GB |
| Seeded-weight parity with the recorded MONAI references (`tests/test_equivalence.py`, `tests/test_medmlx.py`) | Passes at the existing tolerances |
| MLX 0.32.5 | Six head maps match bit for bit; peak MLX memory 5.95 GB (5,945,145,436 bytes) |

How it works:

- **Slabs:** the backbone and prediction heads process convolution outputs in
  slabs sized by input, weight and stride. Batch norm, ReLU and residual adds
  run as convolution epilogues. MaxPool3d consumes conv1 slabs, and the FPN adds
  each lateral slab.
- **Head GroupNorm:** above 256 MiB, it reads channels directly in blocks of up
  to 1,024 values, preserving the FP32 reduction order.
- **Free cache:** during inference the runner limits the MLX free cache to
  `MEDMLX_MLX_CACHE_LIMIT_MB` MiB (`off` leaves the limit alone) or, by default,
  medmlx-core's host-aware `recommended_cache_limit_bytes()` (512 MiB to 2 GiB
  by unified memory). It keeps a lower limit the caller already set and
  restores the caller's limit when inference finishes or raises an error.

### Precision modes on Apple M5 GPUs

- `source-fp32` (TF32 disabled): the stem 7×7×7 convolution uses a direct Metal
  kernel that preserves the native tap reduction order. Large 3×3×3 prediction
  head blocks reuse input-plane transforms via Winograd F(6, 3)
  (`medmlx_core.winograd`).
- `fast-fp32`: stride-1 3×3×3 convolutions use split-FP16 M5 neural
  accelerators (NAX).
- `fast-fp16`: those convolutions run in native FP16. FP32 normalization, 1×1
  convolutions, prediction heads and box decoding stay in FP32.

## CT resampling

For a diagonal map from output to input voxels, the resampler builds indices
and weights once per axis. Each voxel uses the original eight-corner order and
float64 accumulation before conversion to float32. Maps with off-diagonal terms
use the general trilinear path.

The separable path cuts `prepare_image` latency by about 41% and full `run`
latency by about 4%, with the same MLX peak allocation and a slightly lower
process footprint. Each cell shows the baseline and the separable path.

| Workload | Warm p50 (s) | First-call p50 (s) | Peak process footprint (MiB) | Peak MLX allocation (MiB) |
| --- | ---: | ---: | ---: | ---: |
| `prepare_image` | 2.566 → 1.515 | 2.679 → 1.636 | 1336.1 → 1271.6 | CPU only |
| `run` | 28.510 → 27.454 | 28.617 → 27.559 | 8639.8 → 8579.9 | 5715.8 → 5715.8 |

- **Setup:** Apple M1 Max (64 GiB), six balanced fresh-process rounds,
  resampling a 512 × 512 × 147 LUNA16 scan (`nodule_01_25mm.nii.gz`) to
  512 × 512 × 293 voxels with cached released weights.
- **Paired reduction:** 40.3%–42.9% for `prepare_image` and 3.5%–3.9% for full
  `run`.
- **Alternative tried:** a C-order conversion during image loading measured
  1.547 s warm latency and a 1274.4 MiB peak footprint on preprocessing
  (1.1%–3.2% slower than the separable path).
- **Equivalence:** prepared voxels and affines matched bit for bit across two
  LUNA16 scans, an oblique copy with shear, and nine recorded spacing fixtures.
  The 41 detections across the three LUNA16 inputs and the recorded runner
  fixture had identical boxes and scores in both RAS and LPS.
