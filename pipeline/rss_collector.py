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

# Super-boost Tier 1: Lived-in Korean everyday empathy, unspoken rules, quirks & relatable daily scenes (+5.0 pts each)
CORE_JP_FEMALE_KEYWORDS: Tuple[str, ...] = (
    # Real-life daily quirks, manners & unspoken rules (highest empathy!)
    "혼밥",
    "카공",
    "자리맡기",
    "셀프바",
    "1인1메뉴",
    "얼죽아",
    "키오스크",
    "무인매장",
    "웨이팅",
    "브레이크타임",
    "노키즈존",
    "빨리빨리",
    "배달비",
    "새벽배송",
    "임산부석",
    "지하철",
    "버스",
    "눈치",
    "매너",
    "에티켓",
    "분리수거",
    "온돌",
    "난방",
    "현금없는",
    "반찬",
    "리필",
    "찜질방",
    "인생네컷",
    # Local hotspots & relatable everyday places (balanced, non-PR)
    "한옥카페",
    "광장시장",
    "망원시장",
    "성수",
    "안국",
    "올리브영",
    "다이소",
    "편의점",
    "CU",
    "GS25",
    "세븐일레븐",
    "카페",
    "베이커리",
    "소품샵",
    "편집샵",
)

# Corporate PR / promotional press-release buzzwords: penalized so ads lose to genuine lived-in empathy stories
PR_HYPE_PENALTY_KEYWORDS: Tuple[str, ...] = (
    "출시",
    "선보여",
    "공략",
    "프로모션",
    "기획전",
    "콜라보",
    "흥행",
    "대박",
    "역대급",
    "돌파",
    "판매량",
    "매출",
    "점유율",
    "캠페인",
    "할인전",
    "특가",
    "성지",
)

# Tier 2: High-CTR concrete Korean everyday topics that Japanese viewers strongly love (+3.5 pts each)
HIGH_INTEREST_JP_KEYWORDS: Tuple[str, ...] = CORE_JP_FEMALE_KEYWORDS + (
    "아아",
    "아이스아메리카노",
    "얼죽아",
    "카공",
    "배달",
    "새벽배송",
    "키오스크",
    "무인",
    "인생네컷",
    "네컷사진",
    "혼밥",
    "반찬",
    "셀프바",
    "웨이팅",
    "줄서기",
    "지하철",
    "라면",
    "치킨",
    "김밥",
    "떡볶이",
    "붕어빵",
    "호떡",
    "K푸드",
    "찜질방",
    "기후동행카드",
    "외국인",
    "전통시장",
    "북촌",
    "서촌",
    "익선동",
    "문구",
    "다이어리",
    "호캉스",
    "무신사",
    "피부과",
    "전시회",
)

# Supporting cultural / manner / trend keywords (+1.5 pts each)
SUPPORTING_KEYWORDS: Tuple[str, ...] = (
    "트렌드",
    "매너",
    "에티켓",
    "유행",
    "습관",
    "공공장소",
    "MZ",
    "신상",
    "열풍",
    "인기",
    "꿀템",
    "가성비",
    "디토소비",
    "예절",
    "민폐",
    "포장",
    "결제",
    "리뷰",
    "커피",
    "식당",
    "음식",
    "문화",
    "소비",
    "직장인",
)

# Combined keyword tuple preserved for backwards compatibility
POSITIVE_KEYWORDS: Tuple[str, ...] = HIGH_INTEREST_JP_KEYWORDS + SUPPORTING_KEYWORDS

# Negative signals: hard politics, crime, disasters, finance tickers, AND boring local civic/welfare/PR press releases
BLOCKED_KEYWORDS: Tuple[str, ...] = (
    # Crime / politics / disaster / finance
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
    "실적",
    "부고",
    "인사",
    "화재",
    "참사",
    "지진",
    "태풍",
    # Local government / welfare / school / bureaucratic PR press releases (low interest for Japanese viewers)
    "복지관",
    "도서관",
    "문화센터",
    "생활문화센터",
    "생활문화축제",
    "축제 성료",
    "성료",
    "개관",
    "폐기물",
    "임명",
    "취임",
    "위촉",
    "업무협약",
    "협약 체결",
    "MOU",
    "시상식",
    "표창",
    "수상",
    "기부",
    "후원",
    "봉사활동",
    "설명회",
    "포럼",
    "세미나",
    "학술",
    "교육청",
    "고등학교",
    "중학교",
    "초등학교",
    "군청",
    "주민센터",
    "다문화가정",
    "장애인",
    "경로당",
    "조례",
    "시의회",
    "군의회",
    "모집",
    "참가자",
    "김장교실",
    "배출문화",
    # Columns, labor strikes, corporate disputes, donations, and overseas-community news
    "칼럼",
    "사설",
    "파업",
    "노조",
    "내용증명",
    "소송",
    "고소",
    "기탁",
    "차별",
    "논란",
    "시애틀",
    "뉴욕",
    "로스앤젤레스",
    # Dry corporate earnings / B2B / stat-heavy PR (low CTR for 25-54 female travel/food audience)
    "영업이익",
    "매출액",
    "실적발표",
    "상장",
    "IPO",
    "반도체",
    "배터리",
    "국방",
    "출마",
    "공천",
    "결제만",
    "만건",
    "억건",
    "점포 수",
    "공정위",
    "공정거래",
    "독점",
    "과징금",
    "지분",
    "인수합병",
    "경영권",
    "주주",
    "배당",
    "자활센터",
    "사업단",
    "복합시설",
    "업무시설",
    "재탄생",
    "지구단위",
    "재개발",
    "착공",
    "준공",
    "분양",
    "일대",
)

# Institutional / local-PR source names to skip automatically
BLOCKED_SOURCES: Tuple[str, ...] = (
    "복지관",
    "교육신문",
    "문화재단",
    "시청",
    "구청",
    "군청",
    "교육청",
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


# Convenience-store brand/noun synonyms: counted as AT MOST 1 core keyword hit so headlines like
# "CU·GS25·세븐일레븐 편의점" cannot stack 4x core bonuses and drown out cafes/Olive Young/Seongsu/markets.
_CONVENIENCE_SYNONYMS: Tuple[str, ...] = (
    "편의점",
    "cu",
    "gs25",
    "세븐일레븐",
    "이마트24",
)

# Theme buckets for daily Shorts rotation (prevents back-to-back convenience-store streaks)
THEME_BUCKETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "convenience_store",
        ("편의점", "cu", "gs25", "세븐일레븐", "이마트24", "호빵", "삼각김밥", "도시락", "コンビニ"),
    ),
    (
        "beauty_shopping",
        (
            "올리브영",
            "다이소",
            "k뷰티",
            "k-뷰티",
            "화장품",
            "스킨케어",
            "마스크팩",
            "무신사",
            "피부과",
            "소품샵",
            "편집샵",
            "문구",
            "다이어리",
            "オリーブヤング",
            "ダイソー",
        ),
    ),
    (
        "hotspot_popup",
        (
            "성수",
            "더현대",
            "안국",
            "한남",
            "북촌",
            "서촌",
            "익선동",
            "팝업",
            "전시회",
            "호캉스",
            "聖水",
            "安国",
            "漢南",
        ),
    ),
    (
        "cafe_bakery",
        (
            "카페",
            "한옥카페",
            "베이커리",
            "빵지순례",
            "성심당",
            "브런치",
            "아아",
            "아이스아메리카노",
            "얼죽아",
            "카공",
            "케이크",
            "말차",
            "두바이",
            "カフェ",
            "ベーカリー",
        ),
    ),
    (
        "market_streetfood",
        (
            "광장시장",
            "망원시장",
            "전통시장",
            "붕어빵",
            "호떡",
            "떡볶이",
            "김밥",
            "치킨",
            "혼밥",
            "반찬",
            "셀프바",
            "시장",
            "屋台",
            "市場",
        ),
    ),
    (
        "daily_culture",
        (
            "배달",
            "새벽배송",
            "키오스크",
            "무인",
            "인생네컷",
            "네컷사진",
            "지하철",
            "찜질방",
            "기후동행카드",
            "웨이팅",
            "줄서기",
            "한강라면",
            "마트",
            "과자",
            "기념품",
            "早朝配送",
            "漢江",
        ),
    ),
)

# Specific recurring food/item tokens that should not repeat within 7 episodes
_REPEATABLE_ITEM_TOKENS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("meringue_roll", ("머랭롤", "머랭", "メレンゲ")),
    ("hoppang", ("호빵", "ホッパン")),
    ("strawberry", ("딸기", "苺", "いちご")),
    ("dubai_choco", ("두바이", "ドバイ")),
    ("matcha", ("말차", "抹茶")),
    ("bungeoppang", ("붕어빵", "プンオパン")),
    ("hotteok", ("호떡", "ホットク")),
    ("hangang_ramen", ("한강라면", "漢江ラーメン", "自動ラーメン")),
)


def classify_topic_theme(text: str) -> str:
    """Classify a Korean or Japanese headline/summary into one of 6 Shorts theme buckets."""
    lowered = (text or "").lower()
    for bucket_name, keywords in THEME_BUCKETS:
        if any(kw in lowered for kw in keywords):
            return bucket_name
    return "daily_culture"


def _extract_item_tokens(text: str) -> List[str]:
    lowered = (text or "").lower()
    found: List[str] = []
    for token_id, hints in _REPEATABLE_ITEM_TOKENS:
        if any(h in lowered for h in hints):
            found.append(token_id)
    return found


def score_news_item(
    title: str,
    summary: str,
    published_at: Optional[datetime],
    matched_keywords: Sequence[str],
    *,
    now: Optional[datetime] = None,
) -> float:
    """Compute a deterministic Japan-viewer-interest + freshness score for a candidate topic."""
    now = now or datetime.now(timezone.utc)
    score = 0.0

    # Tiered keyword relevance: collapse convenience-store brand synonyms into a single hit
    # so "CU·GS25·세븐일레븐 편의점" does not unfairly dominate cafes/beauty/hotspots/markets.
    core_set = {kw.lower() for kw in CORE_JP_FEMALE_KEYWORDS}
    high_set = {kw.lower() for kw in HIGH_INTEREST_JP_KEYWORDS}
    conv_set = set(_CONVENIENCE_SYNONYMS)

    core_hits: List[str] = []
    conv_counted = False
    for kw in matched_keywords:
        kl = kw.lower()
        if kl in core_set:
            if kl in conv_set:
                if conv_counted:
                    continue
                conv_counted = True
            core_hits.append(kw)

    tier2_hits = [kw for kw in matched_keywords if kw.lower() in high_set and kw.lower() not in core_set]
    support_hits = [kw for kw in matched_keywords if kw.lower() not in high_set]
    score += min(len(core_hits), 3) * 5.0
    score += min(len(tier2_hits), 3) * 3.5
    score += min(len(support_hits), 4) * 1.5

    # Title-direct bonus: core 25-54 JP female hook right in the headline
    title_lower = title.lower()
    if any(kw.lower() in title_lower for kw in CORE_JP_FEMALE_KEYWORDS):
        score += 4.5
    elif any(kw.lower() in title_lower for kw in HIGH_INTEREST_JP_KEYWORDS):
        score += 2.5

    # Recency bonus (max +5.0 for fresh items within 24h, decaying over 7 days)
    if published_at is not None:
        age_hours = max(0.0, (now - published_at).total_seconds() / 3600.0)
        if age_hours <= 24:
            score += 5.0
        elif age_hours <= 72:
            score += 3.0
        elif age_hours <= 168:
            score += 1.5

    # Context richness bonus
    if 15 <= len(title) <= 65:
        score += 1.5
    if len(summary) >= 40:
        score += 1.5

    # Anti-PR penalty: down-rank corporate product-launch press releases so lived-in empathy topics win
    combined_lower = f"{title} {summary}".lower()
    pr_hits = sum(1 for kw in PR_HYPE_PENALTY_KEYWORDS if kw in combined_lower)
    if pr_hits > 0:
        score -= min(pr_hits, 3) * 6.0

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
            if _contains_any(str(source), BLOCKED_SOURCES):
                continue
            if _contains_any(combined_text, JAPAN_COMPARISON_HINTS):
                continue

            matched = _match_keywords(combined_text, POSITIVE_KEYWORDS)
            if not matched:
                continue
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
        deduped = self._apply_theme_rotation_penalties(deduped)
        deduped.sort(
            key=lambda item: (
                item.score,
                item.published_at.timestamp() if item.published_at else 0.0,
            ),
            reverse=True,
        )
        return deduped

    def _apply_theme_rotation_penalties(self, items: List[NewsItem]) -> List[NewsItem]:
        """Penalize overused recent themes and recurring food items so daily Shorts rotate cleanly."""
        recent_published = [r for r in self.history_store.records if r.status != "failed"]
        if not recent_published:
            return items

        last_5 = recent_published[-5:]
        last_7 = recent_published[-7:]

        recent_themes = [
            classify_topic_theme(f"{rec.title} {rec.script_title_ja}") for rec in last_5
        ]
        recent_item_tokens: set[str] = set()
        for rec in last_7:
            recent_item_tokens.update(_extract_item_tokens(f"{rec.title} {rec.script_title_ja}"))

        adjusted: List[NewsItem] = []
        for item in items:
            text = f"{item.title} {item.summary}"
            theme = classify_topic_theme(text)
            penalty = 0.0

            # Strong cooldown if same theme appeared in the last 1-2 videos
            if theme in recent_themes[-2:]:
                penalty += 18.0
            elif theme in recent_themes[-4:-2]:
                penalty += 9.0

            # Additional saturation penalty if a theme dominated the last 5 videos
            count_in_5 = recent_themes.count(theme)
            if count_in_5 > 0:
                penalty += count_in_5 * 5.0

            # Penalize repeating the exact same food/dessert item within 7 episodes (e.g., 머랭롤)
            item_tokens = _extract_item_tokens(text)
            if any(tok in recent_item_tokens for tok in item_tokens):
                penalty += 15.0

            if penalty > 0.0:
                new_score = round(item.score - penalty, 2)
                adjusted.append(item.model_copy(update={"score": new_score}))
            else:
                adjusted.append(item)

        if recent_themes:
            logger.info("Recent Shorts themes (last %d): %s", len(recent_themes), recent_themes)
        return adjusted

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
