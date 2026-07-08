"""Step 1 helpers: text cleaning and segmentation.

Implements the preprocessing decisions described in the paper:

* For **tweets**, remove URLs, the hashtag symbol ``#`` (keeping the tag
  text, which often carries topical semantics), ``@``-mentions, and
  emojis. Tweets are short enough to serve as the analysis unit directly,
  so no segmentation is applied.
* For **longer documents**, split into sentences and build classifier
  inputs of the form ``<target>[SEP]<context before>[SEP]<context after>``
  with a sliding window of up to two context sentences, so that the model
  attends to the target sentence first and context is truncated first if
  the input exceeds the maximum sequence length.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Optional

import pandas as pd

SEP = "[SEP]"  # replaced by the tokenizer's actual sep token downstream

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASH_RE = re.compile(r"#(\w+)")
WS_RE = re.compile(r"\s+")


def _strip_emoji(text: str) -> str:
    """Remove emoji and pictographic symbols (Unicode category So/Sk)."""
    return "".join(
        ch for ch in text if unicodedata.category(ch) not in {"So", "Sk", "Cs"}
    )


def clean_tweet(text: str) -> str:
    """Clean a tweet according to the paper's Step 1 specification."""
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASH_RE.sub(r"\1", text)  # drop '#', keep the tag itself
    text = _strip_emoji(text)
    return WS_RE.sub(" ", text).strip()


def deduplicate(df: pd.DataFrame, text_col: str = "text_clean") -> pd.DataFrame:
    """Drop exact duplicates of the cleaned text (retweets, copy-paste spam).

    Duplicates inflate pattern frequencies without adding argumentative
    information; for stance-share time series they can severely bias
    results toward coordinated accounts.
    """
    before = len(df)
    df = df.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    print(f"Deduplication: {before} -> {len(df)} units "
          f"({before - len(df)} duplicates removed)")
    return df


def split_sentences(text: str) -> List[str]:
    """Sentence segmentation with a lightweight fallback.

    Prefers spaCy/NLTK when installed (recommended for real projects);
    falls back to a punctuation-based heuristic so that the notebooks
    remain runnable in minimal environments.
    """
    try:
        import nltk

        try:
            return nltk.sent_tokenize(text, language="german")
        except LookupError:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            return nltk.sent_tokenize(text, language="german")
    except ImportError:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def sentence_units_with_context(
    sentences: List[str], window: int = 2
) -> List[str]:
    """Build ``<target>[SEP]<before>[SEP]<after>`` units (Rieger et al., 2024).

    The target sentence comes first so that (a) the model treats it as the
    primary classification object and (b) context is truncated first when
    the sequence exceeds the model's maximum length.
    """
    units = []
    for i, target in enumerate(sentences):
        before = " ".join(sentences[max(0, i - window): i])
        after = " ".join(sentences[i + 1: i + 1 + window])
        units.append(f"{target} {SEP} {before} {SEP} {after}".strip())
    return units


def with_issue(texts: Iterable[str], issue: str) -> List[str]:
    """Prepend the issue: ``<issue>[SEP]<input>`` (multi-issue support data)."""
    return [f"{issue} {SEP} {t}" for t in texts]


def find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Return the first column name present in ``df`` (schema tolerance)."""
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def standardize_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Map heterogeneous input schemas to the canonical column set.

    Canonical columns: ``id, text, created_at, author_id, author_group,
    reply_to_id``. Missing metadata columns are created empty so that all
    downstream notebooks can rely on the same schema.
    """
    mapping = {
        "id": ["id", "tweet_id", "status_id"],
        "text": ["text", "tweet_text", "full_text", "body"],
        "created_at": ["created_at", "date", "timestamp"],
        "author_id": ["author_id", "user_id", "screen_name", "author"],
        "author_group": ["author_group", "group", "org", "party"],
        "reply_to_id": ["reply_to_id", "in_reply_to", "in_reply_to_status_id",
                        "reply_to"],
    }
    out = pd.DataFrame()
    for canon, cands in mapping.items():
        col = find_column(df, cands)
        out[canon] = df[col] if col is not None else pd.NA
    if out["id"].isna().all():
        out["id"] = range(1, len(out) + 1)
    out["created_at"] = pd.to_datetime(out["created_at"], errors="coerce",
                                       utc=True)
    return out
