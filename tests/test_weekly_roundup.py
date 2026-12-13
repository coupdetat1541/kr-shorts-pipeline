"""Unit tests for weekly 16:9 Korea Trend TOP 5 pipeline and Vertex AI client routing."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from config import Settings
from pipeline.models import KoreanExpression, NewsItem
from pipeline.vertex_client import is_vertex_enabled
from pipeline.video_composer import resolve_korean_font, resolve_subtitle_font
from weekly_roundup import (
    WeeklyRankItem,
    WeeklyRoundupScript,
    build_weekly_description,
    check_weekly_japan_violations,
    render_weekly_thumbnail,
    select_five_diverse_topics,
)


def _mk_item(idx: int, title: str, score: float) -> NewsItem:
    return NewsItem(
        item_id=f"item-{idx}",
        title=title,
        summary=title,
        url=f"https://example.com/{idx}",
        source="테스트뉴스",
        published_at=datetime.now(timezone.utc),
        matched_keywords=["한국"],
        score=score,
    )


def test_select_five_diverse_topics_deduplicates_near_identical_headlines() -> None:
    candidates = [
        _mk_item(1, "외국인 라면쇼핑 1위 신라면·불닭 아니었다…한국인도 생소한 이 라면", 15.5),
        _mk_item(2, "서울역 마트 라면매출 4개월째 1위…외국인 홀렸다", 15.4),  # same ramen theme -> skip!
        _mk_item(3, "성수동 올리브영 팝업스토어 대박 행진", 15.0),
        _mk_item(4, "대전 성심당 빵지순례 겨울 딸기시루", 13.5),
        _mk_item(5, "다이소 5000원 뷰티 꿀템 품절 대란", 13.0),
        _mk_item(6, "카카오맵 실시간 버스 초정밀 위치 서비스", 12.5),
    ]
    picked = select_five_diverse_topics(candidates, count=5)
    assert len(picked) == 5
    titles = [p.title for p in picked]
    assert "외국인 라면쇼핑 1위 신라면·불닭 아니었다…한국인도 생소한 이 라면" in titles
    assert "서울역 마트 라면매출 4개월째 1위…외국인 홀렸다" not in titles
    assert "카카오맵 실시간 버스 초정밀 위치 서비스" in titles


def test_weekly_script_japan_guard_and_description() -> None:
    items = [
        WeeklyRankItem(
            rank=r,
            headline_ja=f"韓国の話題トレンド{r}",
            narration_ja="韓国の街角で今話題になっている最新の生活カルチャーを観察した記録である。" * 4,
            subtitles=["韓国の最新トレンド", "街角での観察記録", "人気の理由を解説", "覚えておきたい韓国語"],
            korean_expression=KoreanExpression(
                hangul="신상",
                reading_ja="シンサン",
                meaning_ja="新作・新商品",
            ),
            scene_prompt="16:9 cinematic documentary scene inside a cozy Seoul cafe with marshmallow protagonist.",
        )
        for r in (5, 4, 3, 2, 1)
    ]
    script = WeeklyRoundupScript(
        title_ja="【今週の韓国トレンドTOP5】聖水洞からコンビニ新作まで",
        thumbnail_line1_ja="今週の韓国トレンド",
        thumbnail_line2_ja="TOP 5 観察",
        opening_narration_ja="観察記録。今週の韓国の街角で特に注目を集めた日常カルチャーTOP5をランキング形式で一挙に紹介する。",
        opening_subtitles=["今週の韓国トレンドTOP5", "ランキング形式で紹介"],
        opening_scene_prompt="16:9 cinematic view of Seoul street at golden hour with marshmallow protagonist.",
        items=items,
        closing_narration_ja="以上、今週の韓国トレンドTOP5であった。毎日19時のShortsもぜひチェックしてほしい。",
        closing_subtitles=["以上、今週のTOP5", "毎日19時もチェック"],
        closing_scene_prompt="16:9 cinematic Seoul cafe closing with marshmallow giving deadpan thumbs-up.",
        tags=["韓国", "韓国トレンド", "韓国文化", "韓国語", "TOP5"],
    )
    assert check_weekly_japan_violations(script) == []

    desc = build_weekly_description(script, [("00:00", "オープニング"), ("00:20", "第5位：テスト")])
    assert "00:00 オープニング" in desc
    assert "신상（シンサン）" in desc

    # Confirm Japan violation is caught
    script.opening_narration_ja = "日本では見られない韓国の最新トレンドをランキング形式でたっぷり観察する記録である。"
    assert len(check_weekly_japan_violations(script)) >= 1


def test_render_weekly_thumbnail_produces_1280x720_jpeg(tmp_path: Path) -> None:
    hero = tmp_path / "hero.png"
    Image.new("RGB", (1920, 1080), (45, 70, 95)).save(hero)
    settings = Settings()
    jp_font = resolve_subtitle_font(settings.assets.subtitle_font)
    kr_font = resolve_korean_font(settings.project_root, jp_font)

    out_jpg = render_weekly_thumbnail(
        hero_image_path=hero,
        line1="今週の韓国トレンド",
        line2="TOP 5 まとめ",
        jp_font_path=jp_font,
        kr_font_path=kr_font,
        out_jpg=tmp_path / "thumbnail.jpg",
    )
    assert out_jpg.is_file()
    with Image.open(out_jpg) as img:
        assert img.size == (1280, 720)


def test_vertex_backend_resolution_rules(tmp_path: Path) -> None:
    missing_key = tmp_path / "missing.json"
    s_api = Settings(gemini_backend="api_key", vertex_credentials_path=missing_key, vertex_credentials_json="")
    assert is_vertex_enabled(s_api) is False

    fake_key = tmp_path / "vertex_key.json"
    fake_key.write_text('{"project_id": "demo-proj"}', encoding="utf-8")
    s_auto = Settings(gemini_backend="auto", vertex_credentials_path=fake_key, vertex_credentials_json="")
    assert is_vertex_enabled(s_auto) is True


def test_vertex_secret_parsing_tolerant_but_never_silently_falls_back_to_card(tmp_path: Path) -> None:
    import base64

    import pytest

    from pipeline.vertex_client import resolve_vertex_credentials_info

    missing = tmp_path / "missing.json"
    raw = '{"project_id": "demo-proj", "client_email": "a@b.c"}'

    # BOM / surrounding whitespace and base64-encoded secrets are accepted
    for variant in ("\ufeff  " + raw + "\n", base64.b64encode(raw.encode()).decode()):
        s = Settings(gemini_backend="auto", vertex_credentials_path=missing, vertex_credentials_json=variant)
        info, project = resolve_vertex_credentials_info(s)
        assert project == "demo-proj"

    # Empty secret -> Vertex simply not configured
    s_empty = Settings(gemini_backend="auto", vertex_credentials_path=missing, vertex_credentials_json="")
    assert resolve_vertex_credentials_info(s_empty) is None

    # Garbage secret -> loud failure (would otherwise silently bill the card via the API key)
    s_bad = Settings(gemini_backend="auto", vertex_credentials_path=missing, vertex_credentials_json="not json at all")
    with pytest.raises(ValueError):
        resolve_vertex_credentials_info(s_bad)
