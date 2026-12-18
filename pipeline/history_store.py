"""Persistent JSON history store to prevent duplicate topic selection and publishing."""

from __future__ import annotations

import hashlib
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, List, Optional, Set
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pipeline.models import NewsItem, PublishedRecord

# Tracking query parameters to drop before hashing URLs
_TRACKING_QUERY_PREFIXES = ("utm_", "fbclid", "gclid", "oc", "ved", "usg", "ref")

# Korean particles/punctuation noise when normalizing headlines
_PUNCT_RE = re.compile(r"[^\w가-힣ぁ-んァ-ヶ一-龯]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_url(url: str) -> str:
    """Normalize a URL by removing tracking params, fragments, and trailing slashes."""
    raw = url.strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith(_TRACKING_QUERY_PREFIXES)
    ]
    cleaned = parsed._replace(
        scheme=(parsed.scheme or "https").lower(),
        netloc=parsed.netloc.lower(),
        path=parsed.path.rstrip("/"),
        query=urlencode(sorted(filtered_query)),
        fragment="",
    )
    return urlunparse(cleaned)


def normalize_title(title: str) -> str:
    """Normalize Korean/Japanese/English headline text for reliable comparison."""
    text = title.strip().lower()
    # Remove common media suffixes like " - 연합뉴스", " | 조선일보"
    text = re.split(r"\s+[-|·]\s+", text, maxsplit=1)[0]
    # Remove bracketed prefixes like "[단독]", "(종합)", "【속보】"
    text = re.sub(r"[\[\(【][^\]\)】]{1,20}[\]\)】]", " ", text)
    text = _PUNCT_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def make_item_id(url: str, title: str) -> str:
    """Create a deterministic SHA-256 identifier from normalized URL (fallback: title)."""
    key = normalize_url(url) or normalize_title(title)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def _tokenize(normalized: str) -> Set[str]:
    return {tok for tok in normalized.split() if len(tok) >= 2}


def title_similarity(title_a: str, title_b: str) -> float:
    """Compute hybrid sequence + token-overlap similarity in [0.0, 1.0]."""
    norm_a = normalize_title(title_a)
    norm_b = normalize_title(title_b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0

    seq_ratio = SequenceMatcher(None, norm_a, norm_b).ratio()
    tokens_a = _tokenize(norm_a)
    tokens_b = _tokenize(norm_b)
    if tokens_a and tokens_b:
        jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
        min_overlap = len(tokens_a & tokens_b) / max(1, min(len(tokens_a), len(tokens_b)))
    else:
        jaccard = 0.0
        min_overlap = 0.0

    return max(seq_ratio, jaccard, min_overlap * 0.85)


class HistoryStore:
    """JSON-backed deduplication store for collected and published Shorts topics."""

    SCHEMA_VERSION = 1

    def __init__(self, history_path: Path, similarity_threshold: float = 0.45) -> None:
        self.history_path = Path(history_path)
        self.similarity_threshold = similarity_threshold
        self._records: List[PublishedRecord] = []
        self.load()

    @property
    def records(self) -> List[PublishedRecord]:
        return list(self._records)

    def load(self) -> None:
        """Load history records from disk (creates empty state if file does not exist)."""
        if not self.history_path.exists():
            self._records = []
            return

        raw_text = self.history_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            self._records = []
            return

        payload = json.loads(raw_text)
        raw_records = payload.get("records", []) if isinstance(payload, dict) else []
        self._records = [PublishedRecord.model_validate(item) for item in raw_records]

    def save(self) -> None:
        """Persist history records atomically to JSON."""
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.SCHEMA_VERSION,
            "records": [record.model_dump(mode="json") for record in self._records],
        }
        tmp_path = self.history_path.with_suffix(self.history_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(self.history_path)

    def is_duplicate(self, item: NewsItem) -> bool:
        """Return True if the item matches a previous URL, item_id, or similar headline."""
        norm_url = normalize_url(item.url)
        norm_title = normalize_title(item.title)

        for record in self._records:
            if record.status == "failed":
                continue
            if record.item_id == item.item_id:
                return True
            if norm_url and record.url and normalize_url(record.url) == norm_url:
                return True
            if norm_title and record.normalized_title == norm_title:
                return True
            if norm_title and record.normalized_title:
                if title_similarity(norm_title, record.normalized_title) >= self.similarity_threshold:
                    return True
        return False

    def filter_new_items(self, items: Iterable[NewsItem]) -> List[NewsItem]:
        """Filter out items already in history AND near-duplicates within the same batch."""
        selected: List[NewsItem] = []
        seen_ids: Set[str] = set()
        seen_titles: List[str] = []

        for item in items:
            if item.item_id in seen_ids:
                continue
            if self.is_duplicate(item):
                continue

            norm_title = normalize_title(item.title)
            if any(
                title_similarity(norm_title, existing) >= self.similarity_threshold
                for existing in seen_titles
            ):
                continue

            selected.append(item)
            seen_ids.add(item.item_id)
            if norm_title:
                seen_titles.append(norm_title)

        return selected

    def recent_korean_words(self, limit: int = 14) -> List[str]:
        """Return recently taught Korean Hangul expressions (most recent last) to prevent repeats."""
        words: List[str] = []
        for rec in self._records[-limit:]:
            if rec.status == "failed":
                continue
            w = (rec.korean_hangul or "").strip()
            if w and w not in words:
                words.append(w)
        # Transition seed: legacy records created before `korean_hangul` tracking lack the field,
        # so keep recently overused words blocked immediately until new tracked records accumulate.
        if len(words) < 3 and len(self._records) >= 3:
            for legacy_word in ("신상", "김장", "한강라면", "새벽배송"):
                if legacy_word not in words:
                    words.append(legacy_word)
        return words

    def record_published(
        self,
        item: NewsItem,
        *,
        script_title_ja: str = "",
        korean_hangul: Optional[str] = None,
        video_id: Optional[str] = None,
        status: str = "published",
    ) -> PublishedRecord:
        """Record a topic into history and persist immediately."""
        record = PublishedRecord(
            item_id=item.item_id,
            url=normalize_url(item.url),
            title=item.title,
            normalized_title=normalize_title(item.title),
            source=item.source,
            script_title_ja=script_title_ja,
            korean_hangul=(korean_hangul or "").strip() or None,
            video_id=video_id,
            status=status,
        )
        # Replace if same item_id exists (e.g., transitioning from selected -> published)
        self._records = [r for r in self._records if r.item_id != record.item_id]
        self._records.append(record)
        self.save()
        return record
