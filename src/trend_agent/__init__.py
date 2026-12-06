"""Embeddable trend discovery and video recommendation component."""

from .agent import TrendAgent, TrendAgentConfig
from .api import recommend_from_payload
from .cache import CachedFetcher, DiskTrendCache, RetryingFetcher

__all__ = [
    "CachedFetcher",
    "DiskTrendCache",
    "RetryingFetcher",
    "TrendAgent",
    "TrendAgentConfig",
    "recommend_from_payload",
]
