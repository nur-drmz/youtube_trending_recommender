# YouTube Trending Video Analyzer & Recommender

Interactive Streamlit dashboard that fetches trending YouTube videos and recommends similar content using NLP (TF‑IDF / Sentence Transformers).

## Quickstart

```bash
# 1) Create & activate virtual env (macOS/Linux)
python3 -m venv .venv && source .venv/bin/activate
# (Windows) .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Set your API key
cp .env.example .env
# edit .env and paste your YouTube API key

# 4) Run the app
streamlit run src/app.py
```

For embedding only the reusable component in another application:

```bash
pip install -e ".[youtube,dev]"
```

## Features
- Fetches real-time trending videos by region (YouTube Data API v3)
- Cleans/merges text features (title + tags + description)
- Content-based recommender using:
  - TF-IDF + cosine similarity
  - (Optional) Sentence Transformers (all-MiniLM-L6-v2)
- Interactive dashboard for exploration & recommendations
- Easy deploy to Streamlit Community Cloud or Hugging Face Spaces

## Project Structure
```

## Embedding into another application

The reusable, UI-independent component is `trend_agent.TrendAgent`. See
[`docs/INTEGRATION_GUIDE_TR.md`](docs/INTEGRATION_GUIDE_TR.md) for the target
architecture, prioritized TODO list, setup steps, and host-application example.
src/
  app.py                 # Streamlit UI
  youtube_api.py         # API client & fetch utils
  preprocess.py          # text cleaning & vectorization
  recommender.py         # recommendation engines
  utils/config.py        # config & env loader
  data/                  # cached JSON/CSV
assets/                  # screenshots
notebooks/               # experiments
```
