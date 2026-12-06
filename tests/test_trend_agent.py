import pandas as pd
import pytest

from trend_agent import TrendAgent, TrendAgentConfig


def sample_videos() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"video_id": "a", "title": "Python tutorial for beginners", "tags": ["python"], "description": "coding course"},
            {"video_id": "b", "title": "Advanced Python coding tutorial", "tags": ["python"], "description": "programming course"},
            {"video_id": "c", "title": "Easy bread recipe", "tags": ["cooking"], "description": "kitchen recipe"},
        ]
    )


def test_agent_returns_content_recommendations_without_streamlit():
    result = TrendAgent().recommend(sample_videos(), selected_index=0, k=2)

    assert list(result["video_id"]) == ["b", "c"]
    assert result.iloc[0]["youtube_url"].endswith("=b")
    assert result.iloc[0]["score"] >= result.iloc[1]["score"]
    assert set(result["algorithm"]) == {"tfidf"}
    assert set(result["source"]) == {"youtube_trending"}


def test_agent_fetch_is_injectable():
    calls = []

    def fake_fetcher(region_code: str, max_results: int) -> pd.DataFrame:
        calls.append((region_code, max_results))
        return sample_videos()

    agent = TrendAgent(TrendAgentConfig(region_code="US", max_results=3), fake_fetcher)
    result = agent.run(selected_index=0, k=1)

    assert calls == [("US", 3)]
    assert list(result["video_id"]) == ["b"]


def test_agent_rejects_invalid_inputs():
    agent = TrendAgent()

    with pytest.raises(IndexError):
        agent.recommend(sample_videos(), selected_index=99)
    with pytest.raises(ValueError):
        agent.recommend(sample_videos(), k=0)

    with pytest.raises(ValueError):
        TrendAgentConfig(region_code="TUR")


def test_agent_handles_one_video_without_tfidf_failure():
    result = TrendAgent().recommend(sample_videos().iloc[:1], selected_index=0, k=1)

    assert result.empty
