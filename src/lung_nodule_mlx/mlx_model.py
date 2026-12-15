"""FP32 MLX graph for MONAI lung_nodule_ct_detection 0.6.10.

The released ResNet50 FPN uses only stages 1 and 2. Spatial axes retain
MONAI's (i, j, k) order; only the channel dimension moves for Metal.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from medmlx_core.group_norm import native_group_norm, native_group_norm_eligible
from medmlx_core.layout import to_ncdhw, to_ndhwc
from medmlx_core.nax_conv import PackedWeightCache, nax_available, nax_conv3d, nax_conv3d_beneficial
from medmlx_core.ops import group_norm_ncdhw
from medmlx_core.runtime import apple_gpu_generation, tf32_active
from medmlx_core.typing import MetalKernel, MlxRuntime
from medmlx_core.winograd import uses_winograd, winograd_conv2d

from lung_nodule_mlx._typing import FloatArray, Maps, Precision

if TYPE_CHECKING:
    from mlx.core import array

_GROUP_NORM_NATIVE_MAX_BYTES = 256 * 1024**2
_SLAB_WORKSPACE_BYTES = 256 * 1024**2


_STEM = r"""
// One input channel. Each lane computes four filters for eight consecutive
// output voxels, visiting the 7x7x7 taps in the native convolution's order.
const uint tid = thread_position_in_grid.x;
const uint row = tid / (2 * OW);
const uint x = (tid / 16 % (OW / 8)) * 8;
const uint col = tid % 16;
const uint d = row / OH, h = row % OH;
const uint plane = crop_shape[2] * (OW + 6);
const device float* in = crop + d * 2 * plane + h * 2 * (OW + 6) + x;
const device float4* filter = reinterpret_cast<const device float4*>(weight) + col;
float4 acc[8];
#pragma unroll
for (short j = 0; j < 8; ++j) acc[j] = 0.0f;
for (uint z = 0; z < 7; ++z) {
    for (uint y = 0; y < 7; ++y) {
        const device float* line = in + z * plane + y * (OW + 6);
        #pragma unroll
        for (short k = 0; k < 7; ++k) {
            float4 w = filter[((z * 7 + y) * 7 + k) * 16];
            #pragma unroll
            for (short j = 0; j < 8; ++j)
                acc[j] = metal::fma(float4(line[k + j]), w, acc[j]);
        }
    }
}
device float4* dst = reinterpret_cast<device float4*>(out) + (row * OW + x) * 16 + col;
// Native channel padding adds positive zero after the last active product.
#pragma unroll
for (short j = 0; j < 8; ++j) dst[j * 16] = acc[j] + 0.0f;
"""


_GROUP_MOMENT = r"""
// Match MLX 0.32.5's FP32 row reduction, reading each group's channels
// directly from NDHWC instead of transposing the volume for each pass.
const uint bg = threadgroup_position_in_grid.y;
const uint block = threadgroup_position_in_grid.x;
const uint lane = thread_position_in_threadgroup.x;
const uint blocks = threadgroups_per_grid.x;
const ulong first = (ulong(bg / 8) * blocks + block) * BLOCK;
const uint channel = (bg % 8) * WIDTH;
float total = 0;
for (uint i = lane * 4; i < BLOCK; i += 4 * THREADS) {
    for (uint j = 0; j < min(4u, uint(BLOCK) - i); ++j) {
        const ulong v = first + i + j;
        float value = x[(v / WIDTH) * (8 * WIDTH) + channel + v % WIDTH];
        if (VARIANCE) {
            float diff = value - center[bg];
            value = diff * diff;
        }
        total += value;
    }
}
if (THREADS > 1) total = simd_sum(total);
if (THREADS > 32) {
    threadgroup float partials[4];
    if (thread_index_in_simdgroup == 0) partials[simdgroup_index_in_threadgroup] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(lane < 4 ? partials[lane] : 0.0f);
}
if (lane == 0) moments[bg * blocks + block] = total * (1.0f / BLOCK);
"""


@dataclass(frozen=True, slots=True)
class _CompiledOps:
    """Per-runtime compiled static primitives for RetinaNet."""

    combine: Callable[[array, array, array, array], array]
    matmul: Callable[[array, array], array]
    matmul_bias: Callable[[array, array, array], array]
    stem: MetalKernel
    moment: MetalKernel
    normalize: Callable[[array, array, array, array, array], array]
    bn: Callable[[array, array, array, array, array], array]
    bn_relu: Callable[[array, array, array, array, array], array]
    bn_res: Callable[[array, array, array, array, array, array], array]
    bn_res_relu: Callable[[array, array, array, array, array, array], array]


@lru_cache(maxsize=4)
def _compiled_ops(mx: MlxRuntime) -> _CompiledOps:
    """Compile static pointwise and 1x1 matmul blocks once per MLX runtime."""
    return _CompiledOps(
        combine=mx.compile(lambda a, b, c, bias: ((a + b) + c) + bias),
        matmul=mx.compile(lambda x, w: x @ w),
        matmul_bias=mx.compile(lambda x, w, b: x @ w + b),
        stem=mx.fast.metal_kernel(
            name="retina_stem",
            input_names=["crop", "weight"],
            output_names=["out"],
            source=_STEM,
            compile_options={"math_mode": "safe"},
        ),
        moment=mx.fast.metal_kernel(
            name="retina_group_moment",
            input_names=["x", "center"],
            output_names=["moments"],
            header="#pragma clang fp contract(off)\n",
            source=_GROUP_MOMENT,
        ),
        normalize=mx.compile(
            lambda x, shift, scale, w, b: mx.maximum((x - shift) * scale * w + b, 0)
        ),
        bn=mx.compile(
            lambda x, w, b, rm, rv: (x - rm) * (w * mx.rsqrt(rv + 1e-5)) + b
        ),
        bn_relu=mx.compile(
            lambda x, w, b, rm, rv: mx.maximum((x - rm) * (w * mx.rsqrt(rv + 1e-5)) + b, 0)
        ),
        bn_res=mx.compile(
            lambda x, w, b, rm, rv, res: (x - rm) * (w * mx.rsqrt(rv + 1e-5)) + b + res
        ),
        bn_res_relu=mx.compile(
            lambda x, w, b, rm, rv, res: mx.maximum(
                (x - rm) * (w * mx.rsqrt(rv + 1e-5)) + b + res, 0
            )
        ),
    )


def _head_convolution(
    mx: MlxRuntime, weight: array, plane_shape: tuple[int, ...]
) -> Callable[[array], array]:
    """Prepare the three depth taps once for a single prediction block."""
    channels = weight.shape[0]
    kernels = mx.transpose(weight, (1, 0, 2, 3, 4))
    kernels = mx.contiguous(mx.reshape(kernels, (3 * channels, 3, 3, channels)))
    # Use Winograd F(6, 3) whenever MLX conv2d takes its Winograd path.
    if (
        len(plane_shape) == 2
        and uses_winograd(1, int(plane_shape[0]), int(plane_shape[1]), channels, 3 * channels)
        and not any(key.startswith("MLX_CONV_WINOGRAD") for key in os.environ)
    ):
        transforms = winograd_conv2d(mx)
        filters = transforms.prepare(kernels)
        mx.eval(filters)
        return lambda plane: transforms(plane, filters)

    mx.eval(kernels)
    return lambda plane: mx.conv2d(plane, kernels, padding=1)


def required_shapes() -> dict[str, tuple[int, ...]]:
    """Names and source-layout (PyTorch OIDHW) shapes of the released inference graph.

    Includes the batch-norm ``num_batches_tracked`` scalars (shape ``()``) that the
    checkpoint holds but inference does not use.
    """
    shapes: dict[str, tuple[int, ...]] = {}

    def conv(p: str, out: int, inp: int, k: int, bias: bool = False) -> None:
        """Record a convolution weight shape and optional bias shape."""
        shapes[p + ".weight"] = (out, inp, k, k, k)
        if bias:
            shapes[p + ".bias"] = (out,)

    def norm(p: str, n: int, batch: bool = True) -> None:
        """Record normalization parameters and optional running statistics."""
        for key in (
            ("weight", "bias", "running_mean", "running_var") if batch else ("weight", "bias")
        ):
            shapes[p + "." + key] = (n,)
        if batch:
            shapes[p + ".num_batches_tracked"] = ()

    body = "feature_extractor.body"
    conv(body + ".conv1", 64, 1, 7)
    norm(body + ".bn1", 64)
    inp = 64
    for stage, blocks, n in ((1, 3, 64), (2, 4, 128)):
        for block in range(blocks):
            p = f"{body}.layer{stage}.{block}"
            for i, out, channels, kernel in ((1, n, inp, 1), (2, n, n, 3), (3, n * 4, n, 1)):
                conv(f"{p}.conv{i}", out, channels, kernel)
                norm(f"{p}.bn{i}", out)
            if block == 0:
                conv(p + ".downsample.0", n * 4, inp, 1, True)
                norm(p + ".downsample.1", n * 4)
            inp = n * 4
    for level, n in enumerate((256, 512)):
        conv(f"feature_extractor.fpn.inner_blocks.{level}", 256, n, 1, True)
    for level in range(2):
        conv(f"feature_extractor.fpn.layer_blocks.{level}", 256, 256, 3, True)
    for head, last, n in (("classification", "cls_logits", 3), ("regression", "bbox_reg", 18)):
        for i in range(4):
            conv(f"{head}_head.conv.{i * 3}", 256, 256, 3, True)
            norm(f"{head}_head.conv.{i * 3 + 1}", 256, False)
        conv(f"{head}_head.{last}", n, 256, 3, True)
    return shapes


class RetinaNet:
    """One request's network, with evaluated spatial slabs bounding conv workspace.

    Activations are channels-last ``(N, D, H, W, C)`` (``D, H, W`` are the three
    spatial axes of the RAS-oriented volume); convolution weights are ``ODHWI``.
    FP32 arithmetic requires FP32 weights; the public runner validates them,
    while this class binds the supplied mapping without validation.
    """

    def __init__(
        self,
        weights: dict[str, array],
        *,
        mx: MlxRuntime,
        conv_output_policy: Literal["bounded", "concatenate"] = "bounded",
        precision: Precision = "source-fp32",
    ) -> None:
        """Bind weights and choose bounded slab storage or faster concatenation.

        ``bounded`` fills one output, releasing each completed slab. ``concatenate``
        retains all slabs until concatenation and can use more memory for less copying.
        Both use identical convolution arithmetic and whole-volume normalization.
        ``precision`` selects ``source-fp32`` (FP32 convolutions), ``fast-fp32``
        (M5 NAX split-FP16 for stride-1 3x3x3 convolutions), or ``fast-fp16``
        (M5 NAX native FP16 for stride-1 3x3x3 convolutions with FP32 norms/heads).
        """
        if conv_output_policy not in {"bounded", "concatenate"}:
            raise ValueError("conv_output_policy must be bounded or concatenate")
        if precision not in {"source-fp32", "fast-fp32", "fast-fp16"}:
            raise ValueError("precision must be source-fp32, fast-fp32, or fast-fp16")
        self.mx = mx
        self.weights = weights
        self.conv_output_policy = conv_output_policy
        self.precision = precision
        self._packed_cache = PackedWeightCache()
        self._fp16_weights: dict[str, array] = {}
        self._1x1_weights: dict[str, array] = {}
        self._ops = _compiled_ops(mx)

    def _weight_1x1(self, key: str, in_channels: int, out_channels: int) -> array:
        """Return a cached contiguous ``(in_channels, out_channels)`` matrix for a 1x1x1 conv."""
        cached = self._1x1_weights.get(key)
        if cached is None:
            cached = self.mx.contiguous(
                self.mx.reshape(self.weights[key], (out_channels, in_channels)).T
            )
            self._1x1_weights[key] = cached
        return cached

    def _conv_1x1(
        self,
        x: array,
        p: str,
        stride: tuple[int, int, int],
        out_c: int,
        epilogue: Callable[[array, int, int], array] | None,
    ) -> array:
        """Run a 1x1x1 convolution as compiled matmul, slabbed to bound workspace."""
        mx = self.mx
        src = x[:, :: stride[0], :: stride[1], :: stride[2], :] if stride != (1, 1, 1) else x
        w_2d = self._weight_1x1(p + ".weight", int(src.shape[-1]), out_c)
        bias = self.weights.get(p + ".bias")
        length = int(src.shape[1])
        plane = int(src.shape[2]) * int(src.shape[3]) * out_c
        slab = max(1, _SLAB_WORKSPACE_BYTES // (4 * plane))
        if length <= slab:
            y = (
                self._ops.matmul_bias(src, w_2d, bias)
                if bias is not None
                else self._ops.matmul(src, w_2d)
            )
            if epilogue is not None:
                y = epilogue(y, 0, length)
            mx.eval(y)
            return y
        chunks: list[array] = []
        out = (
            mx.zeros(
                (src.shape[0], length, src.shape[2], src.shape[3], out_c), dtype=src.dtype
            )
            if self.conv_output_policy == "bounded"
            else None
        )
        for start in range(0, length, slab):
            stop = min(start + slab, length)
            part = (
                self._ops.matmul_bias(src[:, start:stop], w_2d, bias)
                if bias is not None
                else self._ops.matmul(src[:, start:stop], w_2d)
            )
            if epilogue is not None:
                part = epilogue(part, start, stop)
            if out is None:
                mx.eval(part)
                chunks.append(part)
            else:
                out[:, start:stop] = part
                mx.eval(out)
                mx.synchronize()
        if out is not None:
            return out
        out = mx.concatenate(chunks, axis=1)
        mx.eval(out)
        return out

    def _fp16_tensor(self, key: str) -> array:
        """Return a cached FP16 copy of ``self.weights[key]``."""
        cached = self._fp16_weights.get(key)
        if cached is None:
            cached = self.weights[key].astype(self.mx.float16)
            self._fp16_weights[key] = cached
        return cached

    def _nax_conv(
        self,
        x: array,
        p: str,
        spatial: tuple[int, int, int],
        out_channels: int,
        *,
        bits: int,
        epilogue: Callable[[array, int, int], array] | None,
    ) -> array:
        """Run M5 NAX 3x3x3 stride-1 convolution with bounded slabbing for large grids."""
        mx = self.mx
        if bits == 16:
            w_in = self._fp16_tensor(p + ".weight")
            bias = (
                self._fp16_tensor(p + ".bias")
                if p + ".bias" in self.weights
                else mx.zeros((out_channels,), dtype=mx.float16)
            )
        else:
            w_in = self.weights[p + ".weight"]
            bias = (
                self.weights[p + ".bias"]
                if p + ".bias" in self.weights
                else mx.zeros((out_channels,), dtype=mx.float32)
            )
        packed = self._packed_cache.get(w_in, layout="ndhwc", mx=mx)
        length, height, width = spatial
        slab = 16
        # The packed kernel reads neighboring input planes itself. On large FP32
        # heads, let it emit only the requested output planes. Even the shortest
        # four-plane tail must have enough work for the same unsplit tap order.
        packed_head = (
            bits == 32 and epilogue is None and x.shape[-1] == out_channels == 256
            and length % 4 == 0 and height * width >= 6144
        )
        if length <= slab or length * height * width * out_channels <= 200_000_000 or packed_head:
            x_in = x.astype(mx.float16) if bits == 16 else x
            y = nax_conv3d(x_in, packed, bias, layout="ndhwc", mx=mx)
            if bits == 16:
                y = y.astype(mx.float32)
            if epilogue is not None:
                y = epilogue(y, 0, length)
            mx.eval(y)
            return y
        out = mx.zeros((x.shape[0], length, height, width, out_channels), dtype=mx.float32)
        for start in range(0, length, slab):
            stop = min(start + slab, length)
            lo, hi = max(0, start - 1), min(length, stop + 1)
            crop = x[:, lo:hi]
            if bits == 16:
                crop = crop.astype(mx.float16)
            part = nax_conv3d(crop, packed, bias, layout="ndhwc", mx=mx)
            offset = start - lo
            part = part[:, offset : offset + (stop - start)]
            if bits == 16:
                part = part.astype(mx.float32)
            if epilogue is not None:
                part = epilogue(part, start, stop)
            # Evaluate before the next slab so old destination buffers can be donated.
            out[:, start:stop] = part
            mx.eval(out)
            mx.synchronize()
        return out

    def _head_slabs(
        self, x: array, weight: array, bias: array | None
    ) -> Iterator[tuple[int, int, array]]:
        """Share each input plane's spatial transform across all three depth taps."""
        mx = self.mx
        channels = weight.shape[0]
        convolve = _head_convolution(mx, weight, x.shape[2:4])
        padding = mx.zeros_like(x[0, :1])
        previous = convolve(padding)
        current = convolve(x[0, :1])
        for start in range(x.shape[1]):
            stop = start + 1
            plane = x[0, stop : stop + 1] if stop < x.shape[1] else padding
            following = convolve(plane)
            # MLX reduces the three independent convolutions in depth order.
            a, b = previous[..., :channels], current[..., channels : 2 * channels]
            c = following[..., 2 * channels :]
            y = (a + b) + c if bias is None else self._ops.combine(a, b, c, bias)
            yield start, stop, y[None]
            del a, b, c
            previous, current = current, following

    def _conv_slabs(
        self, x: array, p: str, stride: tuple[int, int, int]
    ) -> Iterator[tuple[int, int, array]]:
        """Yield ``(start, stop, y)`` slabs of the convolution along the first spatial axis.

        ``y`` holds output rows ``start:stop``, unevaluated, with the bias added.
        Slab boundaries depend only on the input shape, the weight shape and the
        stride: Metal may pick a different FP32 contraction for a different slab
        shape, so every consumer must use these slabs to reproduce the same values.
        """
        mx = self.mx
        w = self.weights[p + ".weight"]
        k = w.shape[1]
        pad = k // 2
        # Bound the explicit conv3d lowering workspace and each output slab to
        # approximately 256 MiB; the output bound applies to 1x1 expansion convs.
        plane = ((x.shape[2] + 2 * pad - k) // stride[1] + 1) * (
            (x.shape[3] + 2 * pad - k) // stride[2] + 1
        )
        budget = 256 * 1024**2 // (4 * plane)
        slab = max(1, min(budget // (k**3 * x.shape[-1]), budget // w.shape[0]))
        length = (x.shape[1] + 2 * pad - k) // stride[0] + 1
        gpu_gen = apple_gpu_generation(mx)
        source = (
            self.precision == "source-fp32" and x.shape[0] == 1
            and x.dtype == w.dtype == mx.float32
            and gpu_gen is not None and gpu_gen >= 17 and not tf32_active()
        )
        if (
            source and stride == (1, 1, 1) and slab == 1 and plane >= 8192
            and w.shape == (256, 3, 3, 3, 256)
        ):
            yield from self._head_slabs(x, w, self.weights.get(p + ".bias"))
            return
        stem_weight = None
        if (
            source and stride == (2, 2, 1) and w.shape == (64, 7, 7, 7, 1)
            and x.shape[-1] == 1 and x.shape[3] % 8 == 0
        ):
            stem_weight = mx.contiguous(mx.transpose(w, (1, 2, 3, 4, 0)))
        for start in range(0, length, slab):
            stop = min(start + slab, length)
            lo, hi = start * stride[0] - pad, (stop - 1) * stride[0] - pad + k
            crop = x[:, max(lo, 0) : min(hi, x.shape[1])]
            crop = mx.pad(
                crop,
                [(0, 0), (max(0, -lo), max(0, hi - x.shape[1])), (pad, pad), (pad, pad), (0, 0)],
            )
            if stem_weight is not None:
                height, width = (x.shape[2] + 1) // 2, x.shape[3]
                y = self._ops.stem(
                    inputs=[crop, stem_weight], template=[("OH", height), ("OW", width)],
                    grid=((stop - start) * plane * 2, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(1, stop - start, height, width, 64)],
                    output_dtypes=[mx.float32],
                )[0]
            else:
                y = mx.conv3d(crop, w, stride=stride)
            if p + ".bias" in self.weights:
                y = y + self.weights[p + ".bias"]
            yield start, stop, y

    def conv(
        self,
        x: array,
        p: str,
        stride: tuple[int, int, int] = (1, 1, 1),
        epilogue: Callable[[array, int, int], array] | None = None,
    ) -> array:
        """Cubic-kernel 3D convolution of ``x`` with weights ``p + ".weight"``.

        Padding is ``kernel // 2`` per side and the bias, if present, is added.
        The output is computed in slabs along the first spatial axis.
        ``epilogue(y, start, stop)``, if given, maps each slab (output rows
        ``start:stop``) before it is stored. It must be elementwise, such as batch
        norm, ReLU or a residual add, so that no full-volume temporary is built;
        per-element arithmetic is then the same as applying it to the whole output.
        """
        mx = self.mx
        w = self.weights[p + ".weight"]
        k = int(w.shape[1])
        in_c, out_c = int(x.shape[-1]), int(w.shape[0])
        spatial = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3]))
        if k == 1:
            return self._conv_1x1(x, p, stride, out_c, epilogue)
        if (
            self.precision != "source-fp32"
            and k == 3
            and stride == (1, 1, 1)
            and nax_available(mx)
        ):
            bits = 16 if self.precision == "fast-fp16" else 32
            if nax_conv3d_beneficial(spatial, in_c, out_c, dtype_bits=bits):
                return self._nax_conv(x, p, spatial, out_c, bits=bits, epilogue=epilogue)
        pad = k // 2
        length = (x.shape[1] + 2 * pad - k) // stride[0] + 1
        chunks: list[array] = []
        out = None
        slabs = self._conv_slabs(x, p, stride)
        first = next(slabs)
        if first[1] < length and self.conv_output_policy == "bounded":
            spatial = tuple((x.shape[a + 1] + 2 * pad - k) // stride[a] + 1 for a in range(3))
            out = mx.zeros((x.shape[0], *spatial, w.shape[0]), dtype=x.dtype)
        for start, stop, y in itertools.chain((first,), slabs):
            if epilogue is not None:
                y = epilogue(y, start, stop)
            if out is None:
                mx.eval(y)
                chunks.append(y)
            else:
                # Evaluate before the next slab so old destination buffers can be donated.
                out[:, start:stop] = y
                mx.eval(out)
                # Complete the command buffer so its handler releases the old destination:
                # otherwise the next slice update copies the whole buffer instead of donating it.
                mx.synchronize()
        if out is not None:
            return out
        out = mx.concatenate(chunks, axis=1) if len(chunks) > 1 else chunks[0]
        mx.eval(out)
        return out

    def batch_norm(self, x: array, p: str) -> array:
        """Inference-mode batch norm from the stored running statistics (eps 1e-5)."""
        w = self.weights
        return self._ops.bn(
            x, w[p + ".weight"], w[p + ".bias"], w[p + ".running_mean"], w[p + ".running_var"]
        )

    def _bn_epilogue(
        self, p: str, *, relu: bool = True, residual: array | None = None
    ) -> Callable[[array, int, int], array]:
        """Conv epilogue for one slab: batch norm ``p``, the residual's rows, then ReLU.

        The operations and their order match the whole-volume graph they replace.
        """
        w = self.weights
        weight = w[p + ".weight"]
        bias = w[p + ".bias"]
        mean = w[p + ".running_mean"]
        var = w[p + ".running_var"]
        if residual is not None:
            fn = self._ops.bn_res_relu if relu else self._ops.bn_res
            return lambda y, start, stop: fn(y, weight, bias, mean, var, residual[:, start:stop])
        fn_plain = self._ops.bn_relu if relu else self._ops.bn
        return lambda y, start, stop: fn_plain(y, weight, bias, mean, var)

    def stem(self, x: array) -> array:
        """conv1, bn1, ReLU and MaxPool3d(3, 2, 1), one conv slab at a time.

        Each slab of conv1 output is normalized, rectified and pooled over the
        second and third spatial axes, then stored in a buffer whose first and
        last rows along the first axis are negative infinity; pooling that buffer
        along the first axis completes the 3x3x3 window. Max is exact, so this
        equals pooling the whole normalized volume with negative-infinity padding,
        while holding a quarter of the conv1 output instead of three full copies.
        """
        mx = self.mx
        p = "feature_extractor.body"
        k = self.weights[p + ".conv1.weight"].shape[1]
        stride = (2, 2, 1)
        length, height, width = (
            (x.shape[a + 1] + 2 * (k // 2) - k) // stride[a] + 1 for a in range(3)
        )
        pooled_height, pooled_width = (height - 1) // 2 + 1, (width - 1) // 2 + 1
        channels = self.weights[p + ".conv1.weight"].shape[0]
        shape = (x.shape[0], length + 2, pooled_height, pooled_width, channels)
        rows = mx.full(shape, -float("inf"), dtype=x.dtype)
        for start, stop, y in self._conv_slabs(x, p + ".conv1", stride):
            y = mx.maximum(self.batch_norm(y, p + ".bn1"), 0)
            y = mx.pad(y, [(0, 0), (0, 0), (1, 1), (1, 1), (0, 0)], constant_values=-float("inf"))
            plane = None
            for a in range(3):
                for b in range(3):
                    part = y[:, :, a : a + 2 * pooled_height : 2, b : b + 2 * pooled_width : 2]
                    plane = part if plane is None else mx.maximum(plane, part)
            # Evaluate before the next slab so the old buffer can be donated.
            rows[:, start + 1 : stop + 1] = cast("array", plane)
            mx.eval(rows)
            mx.synchronize()
        count = (length - 1) // 2 + 1
        pooled = mx.maximum(
            mx.maximum(rows[:, 0 : 2 * count : 2], rows[:, 1 : 1 + 2 * count : 2]),
            rows[:, 2 : 2 + 2 * count : 2],
        )
        mx.eval(pooled)
        return pooled

    def features(self, x: array) -> list[array]:
        """Run the ResNet50 stem and stages 1 and 2; return both stage outputs.

        Batch norm, ReLU and the residual add run as conv epilogues, slab by slab,
        so no full-volume normalization temporaries are built.
        """
        p = "feature_extractor.body"
        x = self.stem(x)
        stages: list[array] = []
        for stage, blocks in ((1, 3), (2, 4)):
            for block in range(blocks):
                q = f"{p}.layer{stage}.{block}"
                stride = (2, 2, 2) if stage == 2 and block == 0 else (1, 1, 1)
                residual = (
                    self.conv(
                        x,
                        q + ".downsample.0",
                        stride,
                        self._bn_epilogue(q + ".downsample.1", relu=False),
                    )
                    if block == 0
                    else x
                )
                y = self.conv(x, q + ".conv1", epilogue=self._bn_epilogue(q + ".bn1"))
                y = self.conv(y, q + ".conv2", stride, self._bn_epilogue(q + ".bn2"))
                x = self.conv(
                    y, q + ".conv3", epilogue=self._bn_epilogue(q + ".bn3", residual=residual)
                )
            stages.append(x)
        return stages

    def pyramid(self, stages: list[array]) -> list[array]:
        """Feature pyramid over the two stages; returns three maps, finest first.

        The third map is a stride-2 subsample of the coarsest one (the FPN's extra
        level). Empties ``stages`` so each stage output can be released once its
        lateral conv has run.
        """
        mx = self.mx
        p = "feature_extractor.fpn"
        fine, coarse = stages
        stages.clear()
        inner = self.conv(coarse, p + ".inner_blocks.1")
        del coarse
        low = self.conv(inner, p + ".layer_blocks.1")
        # Nearest-neighbor resize of the coarse map to the lateral grid: source index
        # floor(i * in / out) on each axis. The lateral 1x1 conv keeps the fine grid.
        indices = [
            mx.arange(fine.shape[axis]) * inner.shape[axis] // fine.shape[axis]
            for axis in (1, 2, 3)
        ]

        def add_top_down(lateral: array, start: int, stop: int) -> array:
            """Add the resized coarse map's rows ``start:stop`` to one lateral slab."""
            rows = mx.take(inner, indices[0][start:stop], axis=1)
            return lateral + mx.take(mx.take(rows, indices[1], axis=2), indices[2], axis=3)

        merged = self.conv(fine, p + ".inner_blocks.0", epilogue=add_top_down)
        del fine
        high = self.conv(merged, p + ".layer_blocks.0")
        return [high, low, low[:, ::2, ::2, ::2]]

    def group_norm_relu(self, x: array, p: str) -> array:
        """GroupNorm (8 groups, eps 1e-5) with affine parameters ``p``, then ReLU.

        Activations up to 256 MiB route to ``medmlx_core.group_norm.native_group_norm``
        (with ``group_norm_ncdhw`` fallback when spatial size is not a multiple of 4)
        under a single evaluation. Larger maps use two ordered passes directly
        over NDHWC blocks, avoiding both transposes and full-size temporaries.
        """
        mx = self.mx
        weight, bias = self.weights[p + ".weight"], self.weights[p + ".bias"]
        if x.size * 4 <= _GROUP_NORM_NATIVE_MAX_BYTES:
            x_nc = to_ncdhw(x, mx)
            if native_group_norm_eligible(x_nc, 8):
                y = native_group_norm(x_nc, weight, bias, groups=8, eps=1e-5, silu=False, mx=mx)
            else:
                y = group_norm_ncdhw(x_nc, weight, bias, num_groups=8, eps=1e-5, mx=mx)
            out = mx.maximum(to_ndhwc(y, mx), 0)
            mx.eval(out)
            return out
        n, depth, height, width, channels = x.shape
        groups = 8
        size = channels // groups
        plane = height * width * size
        block = gcd(depth * plane, 1024)
        # MLX row reductions use scalar, single-SIMD or four-SIMD accumulation
        # according to block size. Keep the final reduction in MLX.
        threads = 1 if block <= 64 else 32 if block <= 512 else 128
        count = depth * plane // block

        def moment(center: array | None = None) -> array:
            (parts,) = self._ops.moment(
                # The mean pass never reads the second input.
                inputs=[x, center if center is not None else x],
                template=[
                    ("BLOCK", block),
                    ("THREADS", threads),
                    ("WIDTH", size),
                    ("VARIANCE", center is not None),
                ],
                grid=(threads * count, n * groups, 1),
                threadgroup=(threads, 1, 1),
                output_shapes=[(n, groups, count)],
                output_dtypes=[mx.float32],
            )
            return mx.mean(parts, axis=-1, keepdims=True)

        mean = moment()
        variance = moment(mean)
        shift = mx.reshape(mean, (n, 1, groups, 1))
        scale = mx.reshape(mx.rsqrt(variance + 1e-5), (n, 1, groups, 1))
        grouped_weight = mx.reshape(weight, (1, 1, groups, size))
        grouped_bias = mx.reshape(bias, (1, 1, groups, size))
        values = mx.reshape(x, (n, -1, groups, size))
        normalized = self._ops.normalize(values, shift, scale, grouped_weight, grouped_bias)
        out = mx.reshape(normalized, x.shape)
        mx.eval(out)
        return out

    def head(self, x: array, name: str) -> array:
        """Run one prediction head on a pyramid map.

        ``name`` is ``"classification"`` or ``"regression"``. Four blocks of
        conv, GroupNorm (8 groups of 32 channels, eps 1e-5, per-channel affine)
        and ReLU precede the output conv, which has 3 channels for classification
        (one logit per anchor) and 18 for regression (six deltas per anchor).
        """
        for i in range(4):
            p = f"{name}_head.conv"
            # Rebind before normalizing so the block input is released first.
            x = self.conv(x, f"{p}.{i * 3}")
            x = self.group_norm_relu(x, f"{p}.{i * 3 + 1}")
        suffix = "cls_logits" if name == "classification" else "bbox_reg"
        return self.conv(x, f"{name}_head.{suffix}")

    def __call__(self, image: FloatArray) -> Maps:
        """Run the detector on a host volume and return host head maps.

        Args:
            image: Float32 ``(N, 1, X, Y, Z)`` volume (channels-first). Callers
                pad the spatial sizes to multiples of ``(16, 16, 8)``, as
                ``predict_maps`` does.

        Returns:
            Per-level float32 NCDHW arrays, finest level first, under
            ``"classification"`` (``C = 3`` logits) and ``"box_regression"``
            (``C = 18`` deltas). The supplied runtime selects the execution device.
        """
        mx = self.mx
        x = to_ndhwc(mx.array(np.asarray(image, dtype=np.float32)), mx)
        pyramid = self.pyramid(self.features(x))
        result: Maps = {"classification": [], "box_regression": []}
        for feature in pyramid:
            for name, key in (
                ("classification", "classification"),
                ("regression", "box_regression"),
            ):
                out = to_ncdhw(self.head(feature, name), mx)
                mx.eval(out)
                result[key].append(cast(FloatArray, np.asarray(out)).copy())
        return result
