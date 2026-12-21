"""Cache-limit override parsing and lower-only behaviour, without a GPU."""

from __future__ import annotations

from typing import cast

import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.typing import MlxRuntime

from lung_nodule_mlx import medmlx


class FakeCacheMx:
    """Records cache-limit calls without a GPU."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.calls: list[int] = []

    def set_cache_limit(self, value: int) -> int:
        previous, self.limit = self.limit, value
        self.calls.append(value)
        return previous


@pytest.mark.parametrize(
    ("setting", "caller", "inside"),
    [
        ("256", 8 << 30, 256 << 20),
        (" 4096 ", 1 << 30, 1 << 30),
        ("0", 8 << 30, 0),
        ("OFF", 8 << 30, 8 << 30),
        ("unlimited", 1 << 30, 1 << 30),
    ],
)
def test_cache_limit_override_is_lower_only_and_restored(
    monkeypatch: pytest.MonkeyPatch, setting: str, caller: int, inside: int
) -> None:
    """MEDMLX_MLX_CACHE_LIMIT_MB replaces the cap but never raises a caller limit."""
    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", setting)
    fake = FakeCacheMx(caller)
    with medmlx._cache_limited(cast("MlxRuntime", fake)):  # pyright: ignore[reportPrivateUsage]
        assert fake.limit == inside
    assert fake.limit == caller


def test_cache_limit_default_is_host_recommendation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEDMLX_MLX_CACHE_LIMIT_MB", raising=False)
    monkeypatch.setattr(medmlx, "recommended_cache_limit_bytes", lambda: 1 << 30)
    fake = FakeCacheMx(8 << 30)
    with medmlx._cache_limited(cast("MlxRuntime", fake)):  # pyright: ignore[reportPrivateUsage]
        assert fake.limit == 1 << 30
    assert fake.limit == 8 << 30


@pytest.mark.parametrize("setting", ["-1", "1.5", "abc", "١٢"])
def test_cache_limit_override_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", setting)
    fake = FakeCacheMx(1 << 30)
    with (
        pytest.raises(InvalidInputError, match="MEDMLX_MLX_CACHE_LIMIT_MB"),
        medmlx._cache_limited(cast("MlxRuntime", fake)),  # pyright: ignore[reportPrivateUsage]
    ):
        pass
    assert fake.calls == []
