from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd


Fetcher = Callable[[str, int], pd.DataFrame]


class DiskTrendCache:
    """Small JSON/CSV-free cache for trend snapshots.

    The cache is intentionally filesystem-based and framework-neutral. It is
    suitable for a single host process; distributed deployments should replace
    it with Redis or the host application's cache implementation.
    """

    def __init__(self, directory: Path, ttl_seconds: int = 900) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.directory = Path(directory)
        self.ttl_seconds = ttl_seconds

    def _path(self, region_code: str) -> Path:
        return self.directory / f"trending_{region_code.upper()}.json"

    def read(self, region_code: str, allow_stale: bool = False) -> Optional[pd.DataFrame]:
        path = self._path(region_code)
        if not path.exists():
            return None
        if not allow_stale and time.time() - path.stat().st_mtime > self.ttl_seconds:
            return None
        try:
            return pd.read_json(path, orient="records")
        except (OSError, ValueError, TypeError):
            return None

    def write(self, region_code: str, videos: pd.DataFrame) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(region_code)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            videos.to_json(orient="records", force_ascii=False), encoding="utf-8"
        )
        temporary.replace(path)


class CachedFetcher:
    """Wrap a fetcher with stale-cache fallback and atomic writes."""

    def __init__(self, fetcher: Fetcher, cache: DiskTrendCache) -> None:
        self.fetcher = fetcher
        self.cache = cache

    def __call__(self, region_code: str, max_results: int) -> pd.DataFrame:
        cached = self.cache.read(region_code)
        if cached is not None and not cached.empty:
            return cached.head(max_results)
        try:
            fresh = self.fetcher(region_code, max_results)
        except Exception:
            stale = self.cache.read(region_code, allow_stale=True)
            if stale is not None:
                return stale.head(max_results)
            raise
        self.cache.write(region_code, fresh)
        return fresh


class RetryingFetcher:
    """Retry a fetcher with bounded exponential backoff."""

    def __init__(self, fetcher: Fetcher, attempts: int = 3, backoff_seconds: float = 0.5) -> None:
        if attempts <= 0:
            raise ValueError("attempts must be positive")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative")
        self.fetcher = fetcher
        self.attempts = attempts
        self.backoff_seconds = backoff_seconds

    def __call__(self, region_code: str, max_results: int) -> pd.DataFrame:
        last_error: Optional[Exception] = None
        for attempt in range(self.attempts):
            try:
                return self.fetcher(region_code, max_results)
            except Exception as error:
                last_error = error
                if attempt + 1 < self.attempts and self.backoff_seconds:
                    time.sleep(self.backoff_seconds * (2**attempt))
        assert last_error is not None
        raise last_error


__all__ = ["CachedFetcher", "DiskTrendCache", "RetryingFetcher"]
