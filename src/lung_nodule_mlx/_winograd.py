"""FP32 Winograd F(6, 3) for large RetinaNet prediction planes.

Delegates to :mod:`medmlx_core.winograd` so all Winograd F(6, 3) Metal kernels
share one tested implementation.
"""

from __future__ import annotations

from medmlx_core.winograd import WinogradConv2D as PlaneTransforms
from medmlx_core.winograd import winograd_conv2d as plane_transforms

__all__ = ["PlaneTransforms", "plane_transforms"]
