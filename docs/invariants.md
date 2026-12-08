# Formal Invariants and Property Tests

`lung-nodule-mlx` verifies geometric, indexing, and pipeline contract invariants with Z3 SMT-LIB2 proofs (`tests/proofs/lung_nodule_invariants.smt2`) and Hypothesis property tests (`tests/test_properties.py`).

## Z3 SMT-LIB2 Proofs (`tests/proofs/lung_nodule_invariants.smt2`)

Run automatically by `tests/proofs/test_proofs.py` (`z3 -T:15 -smt2`) whenever `z3` is available on `PATH`. Every `(check-sat)` asserts the negation of an invariant and is verified `unsat`.

1. **Divisible ceiling padding (`QF_LIA`)** — `src/lung_nodule_mlx/mlx_detector.py` (`predict_maps`)
   - For any positive extent `n >= 1` and divisor `d` in `{8, 16}`, `((n + d - 1) div d) * d` satisfies `n <= divisible < n + d`, `divisible mod d = 0`, and `divisible >= d`.
2. **Sliding-window unpad crop shape exactness (`QF_LIA`)** — `src/lung_nodule_mlx/mlx_detector.py` (`predict_maps`)
   - For every FPN stride `s` in `{2, 4, 8, 16}`, `d = k * s` (`k >= 1`), `r = m_r * s` (`m_r >= 1`), `n = max(d, r)`, `o = n div s`, and `before = (n - d) div 2`, integer cropping `start = before div s`, `extent = d div s` satisfies `start >= 0`, `extent = k >= 1`, `start + extent <= o`, `n = o * s`, and `d = extent * s`.
   - Eliminates banker's-rounding drift where `round(68 / 8) = 8, round(124 / 8) = 16` yielded `Z = 8` instead of `56 // 8 = 7` or `round(248 / 16) = 16, round(264 / 16) = 16` yielded empty `(0, 0, 0)` outputs for `(16, 16, 8)` with `force_windows=True`.
3. **ResNet50 FPN stride hierarchy and anchor grid divisibility (`QF_LIA`)** — `src/lung_nodule_mlx/mlx_model.py`, `src/lung_nodule_mlx/mlx_detector.py` (`anchors`)
   - For divisible input extents `(16 * kx, 16 * ky, 8 * kz)`, stem (`conv1` stride `(2, 2, 1)` + maxpool stride `(2, 2, 2)`), `layer2.0` stride `(2, 2, 2)`, and pyramid subsampling (`::2`) yield exact output grids `(4*kx, 4*ky, 2*kz)`, `(2*kx, 2*ky, kz)`, and `(kx, ky, kz)` with exact strides `(4, 4, 2)`, `(8, 8, 4)`, and `(16, 16, 8)`.
4. **Sliding-window step coverage (`QF_LIA`)** — `src/lung_nodule_mlx/mlx_detector.py` (`predict_maps`)
   - For `n >= r >= 1` and `1 <= step <= r`, clamped window starts `min(i * step, n - r)` are monotonic, bounded within `[0, n - r]`, and advance by at most `r` so every voxel is covered.
5. **Two-variable stride lemma (`QF_NIA`)** — `src/lung_nodule_mlx/mlx_model.py`
   - For `0 <= row < rows` and `0 <= col < cols`, `0 <= row * cols + col < rows * cols`, factoring 3D tensor indexing without 3-way nonlinear products.
6. **Opposite-corner affine AABB (`QF_LRA`)** — `src/lung_nodule_mlx/boxes.py` (`boxes_to_world`)
   - Ordering transformed opposite corners `lo = min(lower, upper)`, `hi = max(lower, upper)` with `center = (lo + hi) / 2` and `size = hi - lo` guarantees `size >= 0` even under flipping affines, exact corner reconstruction `center +/- size / 2`, and enclosure of both transformed endpoints.
   - Under axis-aligned affines (including RAS-to-LPS sign flips), all eight box corners map inside `[lo, hi]`.

## Hypothesis Property Suite (`tests/test_properties.py`)

- **MONAI 1.4.0 anchor centers (`178fe99`)**: `anchors` centers sit at `index * stride` (never `index * stride + stride // 2`), sparse index gathering equals dense generation, and sparse candidate decoding in `detections` matches dense `select_boxes` bit-for-bit.
- **Unpad crop shape exactness**: `predict_maps` produces exact `padded // stride` output grids across arbitrary shapes, ROIs, and `force_windows` settings, matching `anchors()` strides.
- **On-grid CT enforcement (`7a151e0`)**: `require_bundle_grid` accepts rotated volumes within `1e-3 mm` of `(0.703125, 0.703125, 1.25) mm` without shear, rejects off-grid spacing or shear, and matches `resample_raw_input=True` on accepted inputs.
- **NIfTI spatial units (`a8f86a7`)**: `prepare_image` treats unspecified (`unknown`) NIfTI units identically to `mm` and scales `meter` and `micron` headers to millimeters.
- **Damaged & non-NIfTI rejection (`ab074dc`)**: Truncated `.nii.gz` streams, non-finite voxels, and complex voxel arrays raise `InvalidInputError`.
- **MLX cache-limit restoration (`5b2875d`)**: `medmlx.run` preserves stricter caller cache limits (`< 512 MiB`) during execution and restores the caller's original limit on both success and failure.
- **Atomic output rollback (`c5e9c03`)**: `medmlx_core.files.publish` restores prior detection outputs byte-for-byte and removes staging directories when publication fails.
- **Opposite-corner affine AABB**: `boxes_to_world` preserves non-negative extents under arbitrary axis flips and encloses all eight corners for axis-aligned affines.
