"""Unit tests for Step 1 (config) and Step 2 (RSS, deduplication, Gemini script generator)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest

from config import Settings
from pipeline.history_store import HistoryStore, normalize_title, normalize_url
from pipeline.models import KoreanExpression, NewsItem, ShortsScript
from pipeline.rss_collector import RSSCollector
from pipeline.script_generator import (
    ScriptGenerator,
    ScriptValidationError,
    count_narration_chars,
    find_forbidden_japan_expressions,
    find_proportion_breaking_accessories,
    validate_script,
)


def _valid_script(**overrides: Any) -> ShortsScript:
    base = {
        "title": "韓国カフェの席確保行動に関する観察記録",
        "narration_ja": (
            "観察記録。韓国のカフェでは、注文前にテーブルへ私物を置いて席を確保する行動が広く確認されている。"
            "今日の韓国語は「チャリ マッタ」。席を取るという意味である。"
        ),
        "subtitles": [
            "観察記録：韓国カフェ",
            "注文前に荷物を置いて席確保",
            "スマホやバッグを机に残す",
            "店内カメラと暗黙の了解",
            "関連韓国語：チャリ マッタ",
            "「席を取る」という意味である",
        ],
        "observation_notes": [
            "対象: カフェ席確保",
            "放置物: PC・バッグ",
            "移動事例: 極めて少数",
        ],
        "korean_expression": {
            "hangul": "자리 맡다",
            "reading_ja": "チャリ マッタ",
            "meaning_ja": "席を取る・場所取りする",
        },
        "character_outfit_prompt": (
            "completely bare white marshmallow cube wearing a simple knit beanie on top and tiny sneakers on its black feet, "
            "holding an iced coffee cup in one black hand, no glasses or clothes"
        ),
        "bg_image_prompt": (
            "9:16 vertical cinematic photorealistic documentary photograph inside a modern Korean cafe, "
            "a wooden table on the center-left with an iced Americano cup and open laptop, shallow depth of field, "
            "no text, no HUD, no watermark, keep the bottom-right corner uncluttered for character placement."
        ),
        "bg_video_prompt": (
            "[0-5s] Inside a cozy Seoul cafe, the 3D marshmallow sets a bag on a wooden table. "
            "[5-10s] It walks to the counter to order an iced Americano. "
            "[10-15s] It returns carrying the iced drink to its untouched table. "
            "No dialogue, no text, no watermark."
        ),
        "video_story_acts": [
            "[0-5s] Inside a cozy Seoul cafe, the 3D marshmallow sets a bag on a wooden table and walks to order. No dialogue, no text, no watermark.",
            "[0-5s] Continuing seamlessly, the marshmallow receives an iced Americano at the counter and carries it back to its untouched seat. No dialogue, no text, no watermark.",
            "[0-5s] Continuing seamlessly, the marshmallow sips the iced coffee comfortably while working on a tiny laptop. No dialogue, no text, no watermark.",
        ],
        "tags": ["韓国", "韓国文化", "韓国カフェ", "観察記録", "Shorts"],
    }
    base.update(overrides)
    return ShortsScript(**base)


def _sample_topic() -> NewsItem:
    return NewsItem(
        item_id="topic-001",
        title="한국 카페 자리 맡기 문화, 소지품 두고 주문하는 일상 풍경",
        summary="카페에서 노트북이나 가방을 테이블에 두고 주문하는 일상 습관이 꾸준히 관찰되고 있다.",
        url="https://example.com/articles/kr-cafe-culture",
        source="생활뉴스",
        published_at=datetime.now(timezone.utc),
        matched_keywords=["카페", "문화", "일상"],
        score=12.0,
    )


class _FakeInteractionsAPI:
    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls: List[dict] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        payload = self._responses.pop(0)
        return SimpleNamespace(output_text=payload)


class _FakeGenAIClient:
    def __init__(self, responses: List[str]) -> None:
        self.interactions = _FakeInteractionsAPI(responses)


# ------------------------------------------------------------------------------
# Step 1: Config Tests
# ------------------------------------------------------------------------------
def test_settings_defaults_and_video_spec(tmp_path: Path) -> None:
    settings = Settings(
        output_dir=tmp_path / "output",
        history_file=tmp_path / "data" / "history.json",
    )
    assert settings.video.width == 1080
    assert settings.video.height == 1920
    assert settings.video.aspect_ratio == "9:16"
    assert settings.video.levelup_duration_sec == 1.5
    assert settings.youtube_privacy_status in {"private", "unlisted", "public"}

    settings.ensure_runtime_dirs()
    assert settings.output_dir.is_dir()
    assert settings.history_file.parent.is_dir()


# ------------------------------------------------------------------------------
# Step 2: History Store & Deduplication Tests
# ------------------------------------------------------------------------------
def test_history_store_deduplication_and_persistence(tmp_path: Path) -> None:
    history_path = tmp_path / "published_history.json"
    store = HistoryStore(history_path, similarity_threshold=0.65)

    item1 = _sample_topic()
    assert not store.is_duplicate(item1)

    store.record_published(item1, script_title_ja="テストタイトル", video_id="yt_123")

    # Reload from disk to verify persistence
    reloaded = HistoryStore(history_path, similarity_threshold=0.65)
    assert reloaded.is_duplicate(item1)

    # Same URL with tracking query parameter should still be caught
    tracking_copy = item1.model_copy(
        update={
            "item_id": "different-id",
            "url": "https://example.com/articles/kr-cafe-culture?utm_source=rss&ref=top",
            "title": "전혀 다른 제목",
        }
    )
    assert reloaded.is_duplicate(tracking_copy)

    # Similar headline from another news outlet should be caught by fuzzy matcher
    similar_headline = item1.model_copy(
        update={
            "item_id": "another-outlet-id",
            "url": "https://othernews.kr/story/999",
            "title": "한국 카페 자리 맡기 문화, 소지품 두고 주문하는 일상",
        }
    )
    assert reloaded.is_duplicate(similar_headline)

    # Unrelated topic should pass
    unrelated = item1.model_copy(
        update={
            "item_id": "new-topic-002",
            "url": "https://othernews.kr/story/1000",
            "title": "편의점 디저트 신상 줄서기 트렌드 확산",
        }
    )
    assert not reloaded.is_duplicate(unrelated)


def test_url_and_title_normalization() -> None:
    assert normalize_url("https://News.Example.com/a/b/?utm_medium=rss&id=42#top") == (
        "https://news.example.com/a/b?id=42"
    )
    assert normalize_title("[단독] 한국 카페 문화 확산 - 연합뉴스") == "한국 카페 문화 확산"


# ------------------------------------------------------------------------------
# Step 2: RSS Collector Parsing & Filtering Tests
# ------------------------------------------------------------------------------
def test_rss_collector_filters_blocked_and_japan_comparison_items(tmp_path: Path) -> None:
    now = datetime(2026, 12, 8, 3, 0, 0, tzinfo=timezone.utc)
    recent_pub = (now - timedelta(hours=3)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    old_pub = (now - timedelta(days=20)).strftime("%a, %d %b %Y %H:%M:%S GMT")

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>KR Lifestyle Feed</title>
        <item>
          <title>지하철 백팩 앞으로 메기 공공장소 매너 확산 - 생활일보</title>
          <link>https://example.com/subway-manner</link>
          <description>&lt;p&gt;출근길 지하철에서 백팩을 앞으로 메는 에티켓과 일상 문화가 정착하고 있다.&lt;/p&gt;</description>
          <pubDate>{recent_pub}</pubDate>
        </item>
        <item>
          <title>코스피 급락 및 대통령 탄핵 논의 - 정치뉴스</title>
          <link>https://example.com/politics</link>
          <description>정치 및 주가 관련 기사</description>
          <pubDate>{recent_pub}</pubDate>
        </item>
        <item>
          <title>한국과 일본 편의점 비교, 도쿄 여행 트렌드 - 여행뉴스</title>
          <link>https://example.com/kr-jp-compare</link>
          <description>일본과 비교한 편의점 문화</description>
          <pubDate>{recent_pub}</pubDate>
        </item>
        <item>
          <title>오래된 카페 트렌드 기사 - 옛뉴스</title>
          <link>https://example.com/old-article</link>
          <description>오래된 기사입니다.</description>
          <pubDate>{old_pub}</pubDate>
        </item>
      </channel>
    </rss>
    """

    settings = Settings(history_file=tmp_path / "history.json", rss_lookback_days=7)
    collector = RSSCollector(settings)
    items = collector.parse_feed_content(rss_xml, feed_url="https://example.com/rss", now=now)

    assert len(items) == 1
    assert items[0].title == "지하철 백팩 앞으로 메기 공공장소 매너 확산"
    assert items[0].source == "생활일보"
    assert "매너" in items[0].matched_keywords
    assert "<p>" not in items[0].summary


# ------------------------------------------------------------------------------
# Step 2: Script Validation & Auto-Regeneration Tests
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_text",
    [
        "日本ではあまり見られない光景である。",
        "日本と違って注文前に席を確保する。",
        "日本と比べてカフェの密度が高い。",
        "日韓の文化差が確認された。",
        "我が国の習慣とは異なる点がある。",
        "Inspired by Japanese minimal doodle style.",
    ],
)
def test_japan_comparison_detector_catches_all_variants(bad_text: str) -> None:
    hits = find_forbidden_japan_expressions(bad_text)
    assert hits, f"Expected forbidden Japan expression to be caught: {bad_text}"


def test_validate_script_passes_for_clean_observation_script() -> None:
    settings = Settings()
    script = _valid_script()
    assert settings.narration_min_chars <= count_narration_chars(script.narration_ja) <= settings.narration_max_chars

    result = validate_script(script, settings)
    assert result.is_valid, f"Unexpected violations: {result.violations}"


def test_validate_script_rejects_proportion_breaking_accessories() -> None:
    settings = Settings()

    # Affirmative neck/shoulder/torso/eyewear items must be rejected
    bad_outfit = _valid_script(
        character_outfit_prompt="Act 3 adding a knitted winter scarf and a small crossbody bag"
    )
    res = validate_script(bad_outfit, settings)
    assert not res.is_valid
    assert any("scarf" in v and "crossbody" in v for v in res.violations)

    # Explicit negative prohibitions ("no coat or pants", "no glasses") must NOT false-positive
    safe_hits = find_proportion_breaking_accessories(
        "bare white cube wearing a knit beanie and tiny boots, holding a tote in one hand, no coat or pants, no glasses"
    )
    assert safe_hits == []


def test_validate_script_rejects_short_narration_and_missing_bottom_right_space() -> None:
    settings = Settings()
    bad_script = _valid_script(
        narration_ja="観察記録。短い文章です。",
        bg_image_prompt="A doodle of a cafe cup in square format.",
        korean_expression=KoreanExpression(
            hangul="no hangul here",
            reading_ja="テスト",
            meaning_ja="日本では使わない言葉",
        ),
    )
    result = validate_script(bad_script, settings)
    assert not result.is_valid
    assert any("narration_ja" in v for v in result.violations)
    assert any("9:16" in v for v in result.violations)
    assert any("bottom-right" in v for v in result.violations)
    assert any("korean_expression.hangul" in v for v in result.violations)
    assert any("korean_expression.meaning_ja" in v for v in result.violations)


def test_script_generator_retries_when_first_attempt_mentions_japan() -> None:
    settings = Settings(script_max_retries=3)
    bad_script = _valid_script(
        narration_ja=(
            "観察記録。韓国のカフェでは、日本と違って注文前にテーブルへ私物を置いて席を確保する行動が確認されている。"
            "今日の韓国語は「チャリ マッタ」。席を取るという意味である。"
        )
    )
    good_script = _valid_script()

    fake_client = _FakeGenAIClient(
        [
            bad_script.model_dump_json(),
            good_script.model_dump_json(),
        ]
    )
    generator = ScriptGenerator(settings, client=fake_client)
    result = generator.generate_script(_sample_topic())

    assert result.title == good_script.title
    assert len(fake_client.interactions.calls) == 2
    # Second attempt must include corrective violation feedback
    second_input = fake_client.interactions.calls[1]["input"]
    assert "일본 비교/언급 금지 규칙 위반" in second_input
    # Verify official response_format schema payload was passed
    assert fake_client.interactions.calls[0]["response_format"]["mime_type"] == "application/json"


def test_script_generator_raises_after_max_retries() -> None:
    settings = Settings(script_max_retries=2)
    bad_script = _valid_script(title="日本では見ない韓国カフェ文化")

    fake_client = _FakeGenAIClient(
        [
            bad_script.model_dump_json(),
            bad_script.model_dump_json(),
        ]
    )
    generator = ScriptGenerator(settings, client=fake_client)

    with pytest.raises(ScriptValidationError) as exc_info:
        generator.generate_script(_sample_topic())

    assert len(fake_client.interactions.calls) == 2
    assert any("일본 비교/언급 금지 규칙 위반" in v for v in exc_info.value.violations)


def test_rss_theme_rotation_prevents_convenience_store_monopoly(tmp_path: Path) -> None:
    from pipeline.rss_collector import RSSCollector, classify_topic_theme, score_news_item

    # 1. Convenience-store synonym stacking must collapse to 1 core hit
    now = datetime.now(timezone.utc)
    conv_score = score_news_item(
        "CU·GS25·세븐일레븐 편의점 겨울 신상 출시",
        "편의점 3사가 겨울 디저트를 선보인다.",
        now,
        ["편의점", "CU", "GS25", "세븐일레븐", "신상", "디저트"],
        now=now,
    )
    cafe_score = score_news_item(
        "안국 한옥카페 겨울 베이커리 디저트 인기",
        "안국동 한옥카페와 베이커리가 여행객 사이에서 인기다.",
        now,
        ["안국", "한옥카페", "베이커리", "디저트"],
        now=now,
    )
    assert cafe_score >= conv_score - 2.0

    # 2. Recent convenience-store history must strongly penalize another convenience-store topic
    store = HistoryStore(tmp_path / "history.json")
    store.record_published(
        NewsItem(
            item_id="prev-conv-1",
            title="CU 편의점 겨울 딸기 머랭롤 출시",
            url="https://example.com/prev1",
            source="테스트",
        ),
        script_title_ja="韓国コンビニ冬の苺メレンゲロール",
        korean_hangul="한정판",
    )
    collector = RSSCollector(Settings(history_file=tmp_path / "history.json"), history_store=store)
    candidates = [
        NewsItem(
            item_id="cand-conv",
            title="GS25 편의점 신상 머랭롤 디저트 인기",
            summary="편의점 겨울 신상 머랭롤 출시",
            url="https://example.com/c1",
            source="뉴스1",
            score=26.0,
        ),
        NewsItem(
            item_id="cand-hotspot",
            title="성수동 팝업스토어와 안국 한옥카페 웨이팅 열풍",
            summary="성수 팝업과 한옥카페가 인기다.",
            url="https://example.com/c2",
            source="뉴스2",
            score=20.0,
        ),
    ]
    ranked = collector._apply_theme_rotation_penalties(candidates)
    ranked.sort(key=lambda x: x.score, reverse=True)
    assert classify_topic_theme(ranked[0].title) == "hotspot_popup"
    assert ranked[0].item_id == "cand-hotspot"
    assert ranked[1].score < ranked[0].score
