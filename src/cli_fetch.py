# Simple CLI to fetch trending and build a CSV
from youtube_api import fetch_trending
from utils.config import TRENDING_CSV
import pandas as pd

if __name__ == "__main__":
    df = fetch_trending()
    df.to_csv(TRENDING_CSV, index=False)
    print(f"Saved {len(df)} rows -> {TRENDING_CSV}")
