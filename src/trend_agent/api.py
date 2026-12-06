from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from .agent import TrendAgent, TrendAgentConfig


def recommend_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a JSON-like host payload into a stable recommendation response.

    This function is framework-neutral and can be called from FastAPI, Flask,
    a queue worker, or the host generator's own agent runtime.
    """
    records = payload.get("videos", [])
    if not isinstance(records, list):
        raise ValueError("videos must be a list of objects")
    config = TrendAgentConfig(
        region_code=str(payload.get("region_code", "TR")),
        max_results=int(payload.get("max_results", 100)),
        use_sbert=bool(payload.get("use_sbert", False)),
        source_name=str(payload.get("source_name", "host_payload")),
    )
    videos = pd.DataFrame.from_records(records)
    selected_index = int(payload.get("selected_index", 0))
    k = int(payload.get("k", 10))
    recommendations = TrendAgent(config=config, fetcher=lambda _region, _max: videos).recommend(
        videos, selected_index=selected_index, k=k
    )
    return {
        "region_code": config.region_code,
        "count": len(recommendations),
        "recommendations": recommendations.to_dict(orient="records"),
    }


__all__ = ["recommend_from_payload"]
