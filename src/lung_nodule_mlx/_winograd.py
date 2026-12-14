"""FP32 Winograd F(6, 3) for large RetinaNet prediction planes.

MLX 0.32.5 transforms the same 3x3 filters at every depth. Prepare them
once per volume convolution, then apply the two spatial transforms and
the native batched matrix product in the same order as MLX.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from medmlx_core.typing import MlxRuntime
    from mlx.core import array

# Rows are the interpolation points 0, +-1, +-2, +-1/2 and infinity.
_TABLES = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

constant float WINOGRAD_INPUT[8][8] = {
    {1.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f},
    {0.00f, 1.00f, -1.00f, 0.50f, -0.50f, 2.00f, -2.00f, -1.00f},
    {-5.25f, 1.00f, 1.00f, 0.25f, 0.25f, 4.00f, 4.00f, 0.00f},
    {0.00f, -4.25f, 4.25f, -2.50f, 2.50f, -2.50f, 2.50f, 5.25f},
    {5.25f, -4.25f, -4.25f, -1.25f, -1.25f, -5.00f, -5.00f, 0.00f},
    {0.00f, 1.00f, -1.00f, 2.00f, -2.00f, 0.50f, -0.50f, -5.25f},
    {-1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 0.00f},
    {0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 1.00f},
};
constant float WINOGRAD_OUTPUT[8][8] = {
    {1.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f},
    {1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 0.00f, 0.00f},
    {1.00f, -1.00f, 1.00f, -1.00f, 1.00f, -1.00f, 0.00f, 0.00f},
    {1.00f, 2.00f, 4.00f, 8.00f, 16.00f, 32.00f, 0.00f, 0.00f},
    {1.00f, -2.00f, 4.00f, -8.00f, 16.00f, -32.00f, 0.00f, 0.00f},
    {1.00f, 0.50f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.00f, 0.00f},
    {1.00f, -0.50f, 0.25f, -0.125f, 0.0625f, -0.03125f, 0.00f, 0.00f},
    {0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 1.00f, 0.00f, 0.00f},
};
constant float WINOGRAD_FILTER[8][8] = {
    {1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {-2.0 / 9.00, -2.0 / 9.00, -2.0 / 9.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {-2.0 / 9.00, 2.0 / 9.00, -2.0 / 9.00, 0.00, 0.00, 0.00, 0.00, 0.00},
    {1.0 / 90.0, 1.0 / 45.0, 2.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {1.0 / 90.0, -1.0 / 45.0, 2.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {32.0 / 45.0, 16.0 / 45.0, 8.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {32.0 / 45.0, -16.0 / 45.0, 8.0 / 45.0, 0.00, 0.00, 0.00, 0.00, 0.00},
    {0.00, 0.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00},
};

"""
# A SIMD group of 32 lanes holds one 8x8 simdgroup_matrix. Each lane owns the two
# neighboring elements (sm, sn) and (sm, sn + 1).
_LANE = """
    const ushort lane = thread_index_in_simdgroup;
    const ushort group = simdgroup_index_in_threadgroup;
    const short quad = lane / 4;
    const short sm = (quad & 4) + (lane / 2) % 4;
    const short sn = (quad & 2) * 2 + (lane % 2) * 2;
"""

# (O, 3, 3, C) filters to (64, C, O). One SIMD group transforms one output filter.
_FILTER_SOURCE = (
    _LANE
    + """
    const int C = filters_shape[3];
    const int O = filters_shape[0];
    const size_t filter = (size_t)threadgroup_position_in_grid.x * 4 + group;
    simdgroup_matrix<float, 8, 8> G;
    G.thread_elements()[0] = WINOGRAD_FILTER[sm][sn];
    G.thread_elements()[1] = WINOGRAD_FILTER[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> Gt;
    Gt.thread_elements()[0] = WINOGRAD_FILTER[sn][sm];
    Gt.thread_elements()[1] = WINOGRAD_FILTER[sn + 1][sm];
    const device T* taps = filters + filter * 9 * C;
    const size_t first = (size_t)(sm * 8 + sn) * C * O + filter;
    const size_t second = (size_t)(sm * 8 + sn + 1) * C * O + filter;
    for (int c = 0; c < C; ++c) {
        simdgroup_matrix<float, 8, 8> g;
        g.thread_elements()[0] = (sm < 3 && sn < 3) ? taps[(sm * 3 + sn) * C + c] : T(0);
        g.thread_elements()[1] =
            (sm < 3 && sn + 1 < 3) ? taps[(sm * 3 + sn + 1) * C + c] : T(0);
        simdgroup_matrix<float, 8, 8> transformed = (G * g) * Gt;
        out[first + (size_t)c * O] = static_cast<T>(transformed.thread_elements()[0]);
        out[second + (size_t)c * O] = static_cast<T>(transformed.thread_elements()[1]);
    }
"""
)


_INPUT_SOURCE = _LANE + """
    const int H = inp_shape[1];
    const int W = inp_shape[2];
    const int C = inp_shape[3];
    const uint3 tile = threadgroup_position_in_grid;
    const uint3 grid = threadgroups_per_grid;
    const size_t tiles = (size_t)grid.x * grid.y * grid.z;
    const size_t tile_index = ((size_t)tile.z * grid.y + tile.y) * grid.x + tile.x;
    simdgroup_matrix<float, 8, 8> B;
    B.thread_elements()[0] = WINOGRAD_INPUT[sm][sn];
    B.thread_elements()[1] = WINOGRAD_INPUT[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> Bt;
    Bt.thread_elements()[0] = WINOGRAD_INPUT[sn][sm];
    Bt.thread_elements()[1] = WINOGRAD_INPUT[sn + 1][sm];
    const int kh = 4 * (group / 2);
    const int kw = 4 * (group % 2);
    const int y0 = 6 * (int)tile.y - 1 + kh;
    const int x0 = 6 * (int)tile.x - 1 + kw;
    const device T* image = inp + (size_t)tile.z * H * W * C;
    device T* first = out + ((size_t)(sm * 8 + sn) * tiles + tile_index) * C;
    device T* second = out + ((size_t)(sm * 8 + sn + 1) * tiles + tile_index) * C;
    threadgroup T shared[8][8][32];
    for (int base = 0; base < C; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < 4; ++h) {
            for (int w = 0; w < 4; ++w) {
                const int y = y0 + h;
                const int x = x0 + w;
                const bool inside = (uint)y < (uint)H && (uint)x < (uint)W;
                T value = T(0);
                if (inside) {
                    value = image[((size_t)y * W + x) * C + base + lane];
                }
                shared[kh + h][kw + w][lane] = value;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = group; c < 32; c += 4) {
            simdgroup_matrix<float, 8, 8> I;
            I.thread_elements()[0] = shared[sm][sn][c];
            I.thread_elements()[1] = shared[sm][sn + 1][c];
            simdgroup_matrix<float, 8, 8> transformed = (Bt * I) * B;
            first[base + c] = static_cast<T>(transformed.thread_elements()[0]);
            second[base + c] = static_cast<T>(transformed.thread_elements()[1]);
        }
    }
"""

_OUTPUT_SOURCE = _LANE + """
    const int H = image_shape[0];
    const int W = image_shape[1];
    const int O = products_shape[2];
    const uint3 tile = threadgroup_position_in_grid;
    const uint3 grid = threadgroups_per_grid;
    const size_t tiles = (size_t)grid.x * grid.y * grid.z;
    const size_t tile_index = ((size_t)tile.z * grid.y + tile.y) * grid.x + tile.x;
    simdgroup_matrix<float, 8, 8> A;
    A.thread_elements()[0] = WINOGRAD_OUTPUT[sm][sn];
    A.thread_elements()[1] = WINOGRAD_OUTPUT[sm][sn + 1];
    simdgroup_matrix<float, 8, 8> At;
    At.thread_elements()[0] = WINOGRAD_OUTPUT[sn][sm];
    At.thread_elements()[1] = WINOGRAD_OUTPUT[sn + 1][sm];
    const int kh = 3 * (group / 2);
    const int kw = 3 * (group % 2);
    const device T* first = products + ((size_t)(sm * 8 + sn) * tiles + tile_index) * O;
    const device T* second =
        products + ((size_t)(sm * 8 + sn + 1) * tiles + tile_index) * O;
    threadgroup T shared[6][6][32];
    for (int base = 0; base < O; base += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = group; c < 32; c += 4) {
            simdgroup_matrix<float, 8, 8> M;
            M.thread_elements()[0] = first[base + c];
            M.thread_elements()[1] = second[base + c];
            simdgroup_matrix<float, 8, 8> restored = (At * (M * A));
            if (sm < 6 && sn < 6) {
                shared[sm][sn][c] = static_cast<T>(restored.thread_elements()[0]);
            }
            if (sm < 6 && sn + 1 < 6) {
                shared[sm][sn + 1][c] = static_cast<T>(restored.thread_elements()[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 0; h < 3; ++h) {
            for (int w = 0; w < 3; ++w) {
                const int y = 6 * (int)tile.y + kh + h;
                const int x = 6 * (int)tile.x + kw + w;
                if (y < H && x < W) {
                    const size_t offset =
                        (((size_t)tile.z * H + y) * W + x) * O + base + lane;
                    out[offset] = shared[kh + h][kw + w][lane];
                }
            }
        }
    }
"""


class PlaneTransforms:
    """Match native FP32 on one padded NHWC plane with 256 inputs and 768 outputs."""

    def __init__(self, mx: MlxRuntime) -> None:
        """Build the three kernels for one MLX runtime."""
        self._mx = mx
        self._filter_kernel = mx.fast.metal_kernel(
            name="retina_winograd_filter_transform",
            input_names=["filters"],
            output_names=["out"],
            source=_FILTER_SOURCE,
            header=_TABLES,
        )
        self._input_kernel = mx.fast.metal_kernel(
            name="retina_winograd_input_transform",
            input_names=["inp"],
            output_names=["out"],
            source=_INPUT_SOURCE,
            header=_TABLES,
        )
        self._output_kernel = mx.fast.metal_kernel(
            name="retina_winograd_output_transform",
            input_names=["products", "image_shape"],
            output_names=["out"],
            source=_OUTPUT_SOURCE,
            header=_TABLES,
        )

    def prepare(self, filters: array) -> array:
        """Transform ``(O, 3, 3, C)`` filters to the ``(64, C, O)`` layout of :meth:`__call__`.

        ``O`` must be a multiple of four. Evaluate the result once for all planes.
        """
        c_out, _, _, c_in = (int(size) for size in filters.shape)
        return self._filter_kernel(
            inputs=[filters],
            template=[("T", filters.dtype)],
            grid=(32 * (c_out // 4), 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(64, c_in, c_out)],
            output_dtypes=[filters.dtype],
        )[0]

    def __call__(self, x: array, prepared: array) -> array:
        """Convolve ``(N, H, W, C)`` with prepared filters and return ``(N, H, W, O)``.

        Both arrays use FP32. The input and output channel counts are multiples of 32.
        """
        batch, height, width, c_in = (int(size) for size in x.shape)
        tiles_h = -(-height // 6)
        tiles_w = -(-width // 6)
        grid = (32 * tiles_w, 2 * tiles_h, 2 * batch)
        threadgroup = (32, 2, 2)
        encoded = self._input_kernel(
            inputs=[x],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(64, batch * tiles_h * tiles_w, c_in)],
            output_dtypes=[x.dtype],
        )[0]
        products = self._mx.matmul(encoded, prepared)
        image_shape = self._mx.array([height, width], dtype=self._mx.int32)
        return self._output_kernel(
            inputs=[products, image_shape],
            template=[("T", x.dtype)],
            grid=grid,
            threadgroup=threadgroup,
            output_shapes=[(batch, height, width, int(prepared.shape[2]))],
            output_dtypes=[x.dtype],
        )[0]


@lru_cache(maxsize=4)
def plane_transforms(mx: MlxRuntime) -> PlaneTransforms:
    """Cache kernel definitions independently of weights and image data."""
    return PlaneTransforms(mx)
