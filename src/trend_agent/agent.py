from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from preprocess import build_corpus, tfidf_vectorize
from recommender import (
    cosine_sim_dense,
    cosine_sim_sparse,
    embed_with_sbert,
    top_k_similar_from_matrix,
)
Fetcher = Callable[[str, int], pd.DataFrame]


@dataclass(frozen=True)
class TrendAgentConfig:
    """Runtime settings for the embeddable agent."""

    region_code: str = "TR"
    max_results: int = 100
    use_sbert: bool = False
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    source_name: str = "youtube_trending"

    def __post_init__(self) -> None:
        region = self.region_code.strip().upper()
        if len(region) != 2 or not region.isalpha():
            raise ValueError("region_code must be a two-letter country code")
        if self.max_results <= 0:
            raise ValueError("max_results must be positive")
        object.__setattr__(self, "region_code", region)


class TrendAgent:
    """Fetch trending videos and return content-based recommendations.

    The class is deliberately independent from Streamlit. A host application can
    inject its own ``fetcher`` for caching, retries, or an alternative data source.
    """

    def __init__(
        self,
        config: Optional[TrendAgentConfig] = None,
        fetcher: Optional[Fetcher] = None,
    ) -> None:
        self.config = config or TrendAgentConfig()
        if fetcher is None:
            fetcher = self._default_fetcher
        self.fetcher = fetcher

    @staticmethod
    def _default_fetcher(region_code: str, max_results: int) -> pd.DataFrame:
        # Keep construction and offline recommendation use independent from the
        # optional YouTube API client import.
        from youtube_api import fetch_trending

        return fetch_trending(region_code, max_results)

    def fetch(self) -> pd.DataFrame:
        """Fetch the configured region's current trending videos."""
        return self.fetcher(self.config.region_code, self.config.max_results)

    def recommend(
        self,
        videos: pd.DataFrame,
        selected_index: int = 0,
        k: int = 10,
    ) -> pd.DataFrame:
        """Return the top ``k`` recommendations for a row in ``videos``.

        The returned frame contains the original video fields plus ``score`` and
        ``youtube_url``. The input frame is not modified.
        """
        if videos.empty:
            return videos.copy()
        if not 0 <= selected_index < len(videos):
            raise IndexError("selected_index is outside the video table")
        if k <= 0:
            raise ValueError("k must be positive")

        corpus = build_corpus(videos)
        if len(videos) <= 1 or not any(corpus):
            return videos.iloc[0:0].copy()
        if self.config.use_sbert:
            embeddings = embed_with_sbert(corpus, self.config.sbert_model)
            similarity = cosine_sim_dense(embeddings)
            row = np.asarray(similarity[selected_index], dtype=float).copy()
            row[selected_index] = -np.inf
            k_eff = min(k, len(row) - 1)
            candidate_indices = np.argpartition(-row, k_eff - 1)[:k_eff]
            candidate_indices = candidate_indices[np.argsort(row[candidate_indices])[::-1]]
            recommendations = [
                (int(index), float(row[index])) for index in candidate_indices
            ]
        else:
            try:
                matrix, _ = tfidf_vectorize(corpus)
            except ValueError as error:
                if "empty vocabulary" not in str(error).lower():
                    raise
                return videos.iloc[0:0].copy()
            similarity = cosine_sim_sparse(matrix)
            recommendations = top_k_similar_from_matrix(
                selected_index, similarity, k=k
            )

        if not recommendations:
            return videos.iloc[0:0].copy()

        indices = [index for index, _ in recommendations]
        scores = [score for _, score in recommendations]
        result = videos.iloc[indices].copy()
        result.insert(0, "score", scores)
        video_ids = result.get("video_id", pd.Series("", index=result.index)).fillna("")
        result["youtube_url"] = "https://www.youtube.com/watch?v=" + video_ids.astype(str)
        result["source"] = self.config.source_name
        result["algorithm"] = "sbert" if self.config.use_sbert else "tfidf"
        return result.reset_index(drop=True)

    def run(self, selected_index: int = 0, k: int = 10) -> pd.DataFrame:
        """Fetch current trends and immediately produce recommendations."""
        return self.recommend(self.fetch(), selected_index=selected_index, k=k)


__all__ = ["TrendAgent", "TrendAgentConfig"]
