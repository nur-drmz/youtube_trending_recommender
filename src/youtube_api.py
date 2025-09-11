from __future__ import annotations

from typing import Any, Dict, Final, List, Optional

import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from utils.config import MAX_RESULTS, REGION_CODE, YOUTUBE_API_KEY


YOUTUBE_API_SERVICE_NAME: Final[str] = "youtube"
YOUTUBE_API_VERSION: Final[str] = "v3"


def _build_youtube_client(api_key: str):
    """Create the YouTube Data API client using an API key."""
    return build(YOUTUBE_API_SERVICE_NAME, YOUTUBE_API_VERSION, developerKey=api_key)


def _iso8601_duration_to_seconds(duration: Optional[str]) -> Optional[int]:
    """Convert a YouTube ISO8601 duration (e.g., PT1H2M3S) to total seconds.

    Handles missing or malformed values safely by returning None.
    """
    if not duration or not duration.startswith("P"):
        return None
    # Very small parser for formats like PT#H#M#S (YouTube duration shape)
    # We ignore days/weeks/years as YouTube video durations won't include them normally.
    try:
        time_part = duration
        if "T" in duration:
            time_part = duration.split("T", 1)[1]
        hours = minutes = seconds = 0
        num = ""
        for ch in time_part:
            if ch.isdigit():
                num += ch
                continue
            if ch == "H" and num:
                hours = int(num)
                num = ""
            elif ch == "M" and num:
                minutes = int(num)
                num = ""
            elif ch == "S" and num:
                seconds = int(num)
                num = ""
        return hours * 3600 + minutes * 60 + seconds
    except Exception:
        return None


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_video_item(item: Dict[str, Any]) -> Dict[str, Any]:
    snippet = item.get("snippet", {}) or {}
    stats = item.get("statistics", {}) or {}
    content = item.get("contentDetails", {}) or {}

    # Basic fields
    video_id = item.get("id")
    title = snippet.get("title")
    description = snippet.get("description")
    tags = snippet.get("tags") or []
    category_id = snippet.get("categoryId")
    channel_title = snippet.get("channelTitle")
    published_at = snippet.get("publishedAt")

    # Stats (safe-cast)
    view_count = _safe_int(stats.get("viewCount"))
    like_count = _safe_int(stats.get("likeCount"))
    comment_count = _safe_int(stats.get("commentCount"))

    # Duration
    duration_iso = content.get("duration")
    duration_seconds = _iso8601_duration_to_seconds(duration_iso)

    return {
        "video_id": video_id,
        "title": title,
        "description": description,
        "tags": tags,
        "category_id": category_id,
        "channel_title": channel_title,
        "published_at": published_at,
        "view_count": view_count,
        "like_count": like_count,
        "comment_count": comment_count,
        "duration_iso": duration_iso,
        "duration_seconds": duration_seconds,
    }


def fetch_trending(region_code: str = REGION_CODE, max_results: int = MAX_RESULTS) -> pd.DataFrame:
    """Fetch trending videos via YouTube Data API v3 and return a normalized DataFrame.

    Args:
        region_code: ISO 3166-1 alpha-2 region code (e.g., "TR").
        max_results: Maximum number of videos to fetch (API returns up to 50 per page).

    Returns:
        pandas.DataFrame with normalized columns.

    Raises:
        ValueError: If API key is missing or parameters are invalid.
        RuntimeError: For API-related errors with a user-friendly message.
    """
    if not YOUTUBE_API_KEY:
        raise ValueError(
            "YouTube API anahtarı bulunamadı. Lütfen .env dosyasına 'YOUTUBE_API_KEY' ekleyin."
        )
    if not region_code or len(region_code) != 2:
        raise ValueError("Geçersiz bölge kodu. Örnek: 'TR'.")
    if max_results <= 0:
        raise ValueError("'max_results' pozitif bir sayı olmalıdır.")

    client = _build_youtube_client(YOUTUBE_API_KEY)

    collected: List[Dict[str, Any]] = []
    next_token: Optional[str] = None

    try:
        while len(collected) < max_results:
            remaining = max_results - len(collected)
            page_size = remaining if remaining < 50 else 50
            req = client.videos().list(
                part="snippet,contentDetails,statistics",
                chart="mostPopular",
                regionCode=region_code,
                maxResults=page_size,
                pageToken=next_token,
            )
            res = req.execute()

            items = res.get("items", [])
            for item in items:
                collected.append(_normalize_video_item(item))
                if len(collected) >= max_results:
                    break

            next_token = res.get("nextPageToken")
            if not next_token or not items:
                break

    except HttpError as err:
        # Provide a user-friendly message with minimal technical detail
        status = getattr(err, "status_code", None) or getattr(err, "resp", {}).get("status") if hasattr(err, "resp") else None
        if status == 403:
            raise RuntimeError(
                "YouTube API erişimi reddedildi (403). Kota aşılmış olabilir veya anahtarın yetkileri yetersiz."
            ) from err
        if status == 400:
            raise RuntimeError(
                "Geçersiz istek (400). Parametreleri kontrol edin: bölge kodu ve 'max_results'."
            ) from err
        raise RuntimeError("YouTube API isteği başarısız oldu. Lütfen daha sonra tekrar deneyin.") from err
    except Exception as err:  # Fallback for unexpected errors
        raise RuntimeError("Beklenmeyen bir hata oluştu. Lütfen tekrar deneyin.") from err

    df = pd.DataFrame.from_records(collected)
    # Ensure expected columns exist even if empty
    expected_cols = [
        "video_id",
        "title",
        "description",
        "tags",
        "category_id",
        "channel_title",
        "published_at",
        "view_count",
        "like_count",
        "comment_count",
        "duration_iso",
        "duration_seconds",
    ]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None

    # Order columns for consistency
    df = df[expected_cols]
    return df


__all__ = [
    "fetch_trending",
]


