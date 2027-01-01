"""Declare the known millimeter geometry of stored synthetic reference inputs."""

from pathlib import Path
from typing import Protocol, cast

import nibabel as nib


class _UnitHeader(Protocol):
    def set_xyzt_units(self, xyz: str | int | None = None, t: str | int | None = None) -> None: ...


def write_mm_fixture(path: Path, payload: bytes, units: str = "mm") -> None:
    # Replace only header units; preserve voxel bytes, scaling and coded transforms.
    """Write a synthetic NIfTI fixture after setting its spatial units (mm by default)."""
    header = nib.Nifti1Header(payload[:348])
    cast(_UnitHeader, header).set_xyzt_units(units)
    path.write_bytes(header.binaryblock + payload[348:])
