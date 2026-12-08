"""Korean everyday culture, manners, and lifestyle trend RSS collector."""

from __future__ import annotations

import calendar
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Iterable, List, Optional, Sequence, Tuple

import feedparser
import httpx
from bs4 import BeautifulSoup

from config import Settings, load_settings
from pipeline.history_store import HistoryStore, make_item_id, normalize_url
from pipeline.models import NewsItem

logger = logging.getLogger(__name__)

# Positive signals matching channel scope: Korean trends, daily culture, public manners, life issues
POSITIVE_KEYWORDS: Tuple[str, ...] = (
    "트렌드",
    "문화",
    "매너",
    "에티켓",
    "일상",
    "생활",
    "유행",
    "습관",
    "공공장소",
    "카페",
    "편의점",
    "지하철",
    "버스",
    "배달",
    "키오스크",
    "혼밥",
    "직장",
    "직장인",
    "MZ",
    "청년",
    "소비",
    "예절",
    "민폐",
    "줄서기",
    "주차",
    "층간소음",
    "리뷰",
    "포장",
    "결제",
    "신상",
    "팝업",
    "아파트",
    "식당",
    "커피",
    "음식",
)

# Negative signals to keep the channel away from hard politics, violent crime, disasters, finance tickers
BLOCKED_KEYWORDS: Tuple[str, ...] = (
    "살인",
    "사망",
    "숨져",
    "폭행",
    "성폭행",
    "성범죄",
    "마약",
    "구속",
    "징역",
    "기소",
    "탄핵",
    "국회",
    "대통령",
    "총선",
    "대선",
    "전쟁",
    "미사일",
    "북한",
    "코스피",
    "코스닥",
    "주가",
    "상장",
    "영업이익",
    "부고",
    "인사",
    "화재",
    "참사",
    "지진",
    "태풍",
)

# Also filter out articles whose headline explicitly compares Korea and Japan
JAPAN_COMPARISON_HINTS: Tuple[str, ...] = (
    "일본",
    "도쿄",
    "오사카",
    "한일",
    "일한",
    "엔저",
)

_WHITESPACE_RE = re.compile(r"\s+")


def _strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    text = soup.get_text(separator=" ", strip=True)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _clean_headline(raw_title: str) -> Tuple[str, Optional[str]]:
    """Split Google News style 'Headline - Source' into (headline, source)."""
    cleaned = _WHITESPACE_RE.sub(" ", raw_title).strip()
    if " - " in cleaned:
        parts = cleaned.rsplit(" - ", 1)
        if len(parts[0]) >= 10 and len(parts[1]) <= 30:
            return parts[0].strip(), parts[1].strip()
    return cleaned, None


def _parse_entry_datetime(entry: feedparser.FeedParserDict) -> Optional[datetime]:
    parsed_struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed_struct:
        return None
    try:
        timestamp = calendar.timegm(parsed_struct)
        return datetime.fromtimestamp(timestamp, tz=timezone.utc)
    except (OverflowError, TypeError, ValueError):
        return None


def _contains_any(text: str, keywords: Sequence[str]) -> bool:
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in keywords)


def _match_keywords(text: str, keywords: Sequence[str]) -> List[str]:
    lowered = text.lower()
    return [kw for kw in keywords if kw.lower() in lowered]


def score_news_item(
    title: str,
    summary: str,
    published_at: Optional[datetime],
    matched_keywords: Sequence[str],
    *,
    now: Optional[datetime] = None,
) -> float:
    """Compute a deterministic relevance + freshness score for a candidate topic."""
    now = now or datetime.now(timezone.utc)
    score = 0.0

    # Keyword relevance (diminishing returns so broad everyday topics rank cleanly)
    score += min(len(matched_keywords), 5) * 2.5

    # Recency bonus (max +5.0 for fresh items within 24h, decaying over 7 days)
    if published_at is not None:
        age_hours = max(0.0, (now - published_at).total_seconds() / 3600.0)
        if age_hours <= 24:
            score += 5.0
        elif age_hours <= 72:
            score += 3.0
        elif age_hours <= 168:
            score += 1.5

    # Context richness bonus (enough detail for Gemini to write an accurate 180-char observation)
    if 15 <= len(title) <= 65:
        score += 1.5
    if len(summary) >= 40:
        score += 1.5

    return round(score, 2)


class RSSCollector:
    """Fetches, cleans, filters, deduplicates, and ranks Korean lifestyle RSS items."""

    def __init__(
        self,
        settings: Settings,
        history_store: Optional[HistoryStore] = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.settings = settings
        self.history_store = history_store or HistoryStore(settings.history_file)
        self.timeout_sec = timeout_sec

    def _fetch_feed_xml(self, client: httpx.Client, feed_url: str) -> Optional[str]:
        try:
            response = client.get(feed_url, follow_redirects=True)
            response.raise_for_status()
            return response.text
        except httpx.HTTPError as exc:
            logger.warning("RSS feed fetch failed (%s): %s", feed_url, exc)
            return None

    def parse_feed_content(
        self,
        raw_xml: str,
        feed_url: str = "",
        *,
        now: Optional[datetime] = None,
    ) -> List[NewsItem]:
        """Parse RSS XML string into filtered candidate NewsItems (pure/testable)."""
        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=self.settings.rss_lookback_days)
        parsed = feedparser.parse(raw_xml)
        feed_title = (parsed.feed.get("title") or feed_url or "RSS").strip()

        items: List[NewsItem] = []
        for entry in parsed.entries[: self.settings.rss_max_items_per_feed]:
            raw_title = (entry.get("title") or "").strip()
            raw_link = (entry.get("link") or "").strip()
            if not raw_title or not raw_link:
                continue

            title, extracted_source = _clean_headline(raw_title)
            source = extracted_source or (entry.get("source", {}).get("title") or feed_title)
            summary = _strip_html(entry.get("summary") or entry.get("description") or "")
            # Drop summary if it merely repeats the headline
            if summary.startswith(title) and len(summary) <= len(title) + 25:
                summary = ""

            published_at = _parse_entry_datetime(entry)
            if published_at is not None and published_at < cutoff:
                continue

            combined_text = f"{title} {summary}"
            if _contains_any(combined_text, BLOCKED_KEYWORDS):
                continue
            if _contains_any(combined_text, JAPAN_COMPARISON_HINTS):
                continue

            matched = _match_keywords(combined_text, POSITIVE_KEYWORDS)
            score = score_news_item(
                title=title,
                summary=summary,
                published_at=published_at,
                matched_keywords=matched,
                now=now,
            )

            norm_url = normalize_url(raw_link)
            item = NewsItem(
                item_id=make_item_id(norm_url, title),
                title=title,
                summary=summary,
                url=norm_url,
                source=str(source).strip(),
                published_at=published_at,
                matched_keywords=matched,
                score=score,
            )
            items.append(item)

        return items

    def collect_candidates(self, feed_urls: Optional[Iterable[str]] = None) -> List[NewsItem]:
        """Fetch all configured RSS feeds, filter duplicates, and return ranked candidates."""
        urls = list(feed_urls) if feed_urls is not None else list(self.settings.rss_feed_urls)
        all_items: List[NewsItem] = []

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (compatible; KrShortsPipeline/1.0; "
                "+https://github.com/kr-shorts-pipeline)"
            )
        }
        with httpx.Client(timeout=self.timeout_sec, headers=headers) as client:
            for url in urls:
                xml_text = self._fetch_feed_xml(client, url)
                if not xml_text:
                    continue
                all_items.extend(self.parse_feed_content(xml_text, feed_url=url))

        deduped = self.history_store.filter_new_items(all_items)
        deduped.sort(
            key=lambda item: (
                item.score,
                item.published_at.timestamp() if item.published_at else 0.0,
            ),
            reverse=True,
        )
        return deduped

    def select_best_topic(self, feed_urls: Optional[Iterable[str]] = None) -> NewsItem:
        """Select the single highest-scoring unused topic for today's Short."""
        candidates = self.collect_candidates(feed_urls=feed_urls)
        if not candidates:
            raise RuntimeError(
                "수집 가능한 신규 한국 생활/문화 RSS 소재가 없습니다. "
                "RSS_FEED_URLS 또는 RSS_LOOKBACK_DAYS 설정을 확인하세요."
            )
        return candidates[0]


def _cli() -> None:
    import json

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    collector = RSSCollector(settings)
    candidates = collector.collect_candidates()
    print(f"Collected {len(candidates)} candidate(s).")
    if candidates:
        print(json.dumps(candidates[0].model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli()
