from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix


_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_EMOJI_PATTERN = re.compile(
    """
    [\U0001F600-\U0001F64F]  # emoticons
    |[\U0001F300-\U0001F5FF]  # symbols & pictographs
    |[\U0001F680-\U0001F6FF]  # transport & map symbols
    |[\U0001F1E0-\U0001F1FF]  # flags (iOS)
    |[\u2600-\u26FF]          # misc symbols
    |[\u2700-\u27BF]          # dingbats
    """,
    flags=re.UNICODE | re.VERBOSE,
)


def clean_text(text: object) -> str:
    """Clean text while preserving Turkish characters.

    - Removes URLs
    - Removes emojis and pictographs
    - Collapses excessive whitespace
    - Keeps Turkish diacritics intact
    """
    if text is None:
        return ""
    s = str(text)
    s = _URL_PATTERN.sub(" ", s)
    s = _EMOJI_PATTERN.sub(" ", s)
    # Replace control characters (except newlines) with space
    s = re.sub(r"[\x00-\x09\x0B-\x1F\x7F]", " ", s)
    # Normalize whitespace
    s = re.sub(r"\s+", " ", s, flags=re.UNICODE).strip()
    return s


def build_corpus(df: pd.DataFrame) -> List[str]:
    """Concatenate title + tags + description per row and clean.

    - tags may be list-like or string; list joins with space
    - Missing fields are treated as empty
    """
    titles = df.get("title")
    tags = df.get("tags")
    descriptions = df.get("description")

    corpus: List[str] = []
    for i in range(len(df)):
        t = titles.iat[i] if titles is not None else ""
        tg = tags.iat[i] if tags is not None else ""
        d = descriptions.iat[i] if descriptions is not None else ""

        if isinstance(tg, (list, tuple, set)):
            tg_text = " ".join(map(str, tg))
        else:
            tg_text = str(tg) if tg is not None else ""

        combined = " ".join(filter(None, [str(t), tg_text, str(d)]))
        corpus.append(clean_text(combined))
    return corpus


def tfidf_vectorize(texts: Sequence[str], max_features: int = 20000) -> Tuple[csr_matrix, TfidfVectorizer]:
    """Fit a bi-gram TF-IDF vectorizer and return matrix and vectorizer.

    Uses ngram_range=(1, 2) and min_df=2 as requested.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


__all__ = [
    "clean_text",
    "build_corpus",
    "tfidf_vectorize",
]


