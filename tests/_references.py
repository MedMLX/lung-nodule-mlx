"""Read recorded upstream arrays without importing the reference framework or MLX."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from medmlx_core.typing import HostArray

FIXTURES = Path(__file__).with_name("fixtures") / "darwin-arm64"


def load(path: Path) -> dict[str, HostArray]:
    """Load a recorded upstream archive, or name the commands that make it."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Record it with the scripts/record_*.py commands in tests/README.md"
        )
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def reference(name: str) -> dict[str, HostArray]:
    """Load a named upstream reference archive."""
    directory = FIXTURES
    if name == "retinanet" or name.startswith("windows_"):
        directory = FIXTURES.parent.parent.parent / "work/real-reference"
    return load(directory / f"{name}.npz")


def exact(actual: HostArray, expected: HostArray, name: str) -> None:
    """Require matching dtype, shape, and array values."""
    assert actual.dtype == expected.dtype, name
    assert actual.shape == expected.shape, name
    assert np.array_equal(actual, expected), name


def runner_atol(case: str) -> dict[str, float]:
    """Load the measured per-output absolute bounds for a recorded runner case."""
    contract = json.loads((FIXTURES / "runner_parity.json").read_text())
    return {name: float(rule["atol"]) for name, rule in contract["cases"][case].items()}
