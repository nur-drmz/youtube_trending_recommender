from __future__ import annotations

from datetime import datetime
from typing import Tuple

import pandas as pd
import streamlit as st

from trend_agent import TrendAgent, TrendAgentConfig
from utils.config import DATA_DIR, REGION_CODE, MAX_RESULTS


# ---- Helpers ----
def _save_dataset(df: pd.DataFrame) -> Tuple[str, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = DATA_DIR / f"trending_{timestamp}.csv"
    json_path = DATA_DIR / f"trending_{timestamp}.json"
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", force_ascii=False)
    return str(csv_path), str(json_path)


def _metrics_block(df: pd.DataFrame) -> None:
    num_videos = len(df)
    total_views = int(pd.to_numeric(df.get("view_count"), errors="coerce").fillna(0).sum())
    median_likes = float(pd.to_numeric(df.get("like_count"), errors="coerce").dropna().median() or 0)
    num_channels = df.get("channel_title").nunique() if "channel_title" in df.columns else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Videos", f"{num_videos}")
    col2.metric("Total Views", f"{total_views:,}")
    col3.metric("Median Likes", f"{int(median_likes):,}")
    col4.metric("Channels", f"{num_channels}")


def main() -> None:
    st.set_page_config(page_title="Trending Recommender", page_icon="📺", layout="wide")
    st.title("YouTube Trending Recommender")

    # Sidebar controls
    with st.sidebar:
        st.header("Controls")
        use_sbert = st.checkbox("Use Sentence Transformers (SBERT)", value=False)
        k = st.slider("k (Top-K recommendations)", min_value=5, max_value=30, value=10, step=1)
        fetch_now = st.button("Fetch Trending Now")
        st.caption(f"Region: {REGION_CODE} · Max Results: {MAX_RESULTS}")

    agent = TrendAgent(
        TrendAgentConfig(
            region_code=REGION_CODE,
            max_results=MAX_RESULTS,
            use_sbert=use_sbert,
        )
    )

    df: pd.DataFrame | None = None

    if fetch_now:
        with st.spinner("Fetching trending videos..."):
            try:
                df = agent.fetch()
                if df is None or df.empty:
                    st.warning("Herhangi bir veri alınamadı.")
                else:
                    csv_path, json_path = _save_dataset(df)
                    st.success("Veri çekildi ve kaydedildi.")
                    st.caption(f"Saved: {csv_path} and {json_path}")
            except Exception as err:
                st.error(f"Veri çekilirken bir hata oluştu: {err}")

    # If not fetched now, try to load the latest CSV if exists in data dir
    if df is None:
        try:
            candidates = sorted(DATA_DIR.glob("trending_*.csv"))
            if candidates:
                latest = candidates[-1]
                df = pd.read_csv(latest)
                st.info(f"Yüklendi: {latest}")
        except Exception as err:
            st.warning(f"Kayıtlı veri yüklenemedi: {err}")

    if df is None or df.empty:
        st.warning("Henüz veri yok. Sidebar'dan 'Fetch Trending Now' ile veri çekin.")
        st.stop()

    # Metrics
    _metrics_block(df)

    # Selection UI
    titles = df["title"].fillna("").astype(str).tolist()
    default_index = 0
    selected_title = st.selectbox("Bir video seçin", options=titles, index=default_index)
    selected_idx = titles.index(selected_title)

    try:
        with st.spinner("Benzerlik matrisi hesaplanıyor..."):
            out = agent.recommend(df, selected_index=selected_idx, k=k)

        if out.empty:
            st.info("Öneri bulunamadı.")
            st.stop()

        display_cols = [
            "score",
            "title",
            "channel_title",
            "view_count",
            "like_count",
            "published_at",
            "youtube_url",
        ]
        existing_cols = [c for c in display_cols if c in out.columns]
        st.subheader("Önerilen Videolar")
        st.dataframe(out[existing_cols], use_container_width=True)
    except Exception as err:
        st.error(f"Öneriler hazırlanırken hata oluştu: {err}")

if __name__ == "__main__":
    main()


