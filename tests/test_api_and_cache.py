import time

import pandas as pd

from trend_agent import CachedFetcher, DiskTrendCache, RetryingFetcher, recommend_from_payload


def test_payload_adapter_returns_json_safe_response():
    payload = {
        "region_code": "tr",
        "videos": [
            {"video_id": "a", "title": "Python tutorial", "description": "code"},
            {"video_id": "b", "title": "Python course", "description": "code"},
        ],
        "selected_index": 0,
        "k": 1,
    }

    result = recommend_from_payload(payload)

    assert result["region_code"] == "TR"
    assert result["count"] == 1
    assert result["recommendations"][0]["video_id"] == "b"


def test_cached_fetcher_uses_cache_and_falls_back(tmp_path):
    calls = []
    source = pd.DataFrame([{"video_id": "a", "title": "cached"}])

    def fetcher(region_code, max_results):
        calls.append((region_code, max_results))
        return source

    cache = DiskTrendCache(tmp_path, ttl_seconds=60)
    wrapped = CachedFetcher(fetcher, cache)
    assert wrapped("TR", 10).iloc[0]["video_id"] == "a"
    assert wrapped("TR", 10).iloc[0]["video_id"] == "a"
    assert calls == [("TR", 10)]

    expired = DiskTrendCache(tmp_path, ttl_seconds=1)
    expired.write("US", source)
    time.sleep(1.05)

    def failing_fetcher(_region_code, _max_results):
        raise RuntimeError("network down")

    fallback = CachedFetcher(failing_fetcher, expired)
    assert fallback("US", 10).iloc[0]["video_id"] == "a"


def test_retrying_fetcher_retries_then_returns():
    attempts = []

    def flaky_fetcher(region_code, max_results):
        attempts.append((region_code, max_results))
        if len(attempts) < 3:
            raise RuntimeError("temporary")
        return pd.DataFrame([{"video_id": "ok"}])

    result = RetryingFetcher(flaky_fetcher, attempts=3, backoff_seconds=0)("TR", 5)

    assert result.iloc[0]["video_id"] == "ok"
    assert len(attempts) == 3
