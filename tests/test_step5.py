"""Unit and integration tests for Step 5: YouTube Data API v3 uploader and main.py orchestrator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import MagicMock

import pytest
from googleapiclient.errors import HttpError

from config import Settings
from main import _load_scheduled_topic, run_pipeline
from pipeline.character_generator import CharacterSpriteSet
from pipeline.history_store import HistoryStore
from pipeline.image_generator import ImageAsset
from pipeline.models import KoreanExpression, NewsItem, ShortsScript
from pipeline.tts_generator import AudioAsset
from pipeline.video_bg_generator import BackgroundVideoAsset
from pipeline.video_composer import VideoResult
from pipeline.youtube_uploader import (
    UploadResult,
    YouTubeUploader,
    build_shorts_description,
    build_shorts_title,
    compute_next_publish_at_iso,
    sanitize_youtube_tags,
)


def _sample_script() -> ShortsScript:
    return ShortsScript(
        title="韓国カフェの席確保行動に関する観察記録",
        narration_ja=(
            "観察記録。韓国のカフェでは、注文前に私物で席を確保する行動が広く確認されている。"
            "テーブルの上にバッグやスマートフォンを置いたまま注文へ向かう利用者が多く、"
            "周囲の他者も使用中と認識する傾向がある。なお、この場面の韓国語は「チャリ マッタ」。"
            "席を取るという意味である。"
        ),
        subtitles=[
            "観察記録：韓国のカフェ文化",
            "注文前に私物で席を確保",
            "関連韓国語：チャリ マッタ",
            "「席を取る」という意味である",
        ],
        observation_notes=[
            "対象: カフェ席確保",
            "放置物: PC・バッグ",
            "移動事例: 極めて少数",
        ],
        korean_expression=KoreanExpression(
            hangul="자리 맡다",
            reading_ja="チャリ マッタ",
            meaning_ja="席を取る・場所取りする",
        ),
        character_outfit_prompt="wearing tiny glasses and a warm burgundy winter scarf",
        bg_image_prompt=(
            "Vertical 9:16 loose hand-drawn minimalist doodle of a Korean cafe table, "
            "no text, keep bottom-right quadrant empty and uncluttered."
        ),
        bg_video_prompt=(
            "[0-5s] A 3D marshmallow sets a bag on a Seoul cafe table and walks to order. "
            "No dialogue, no text, no watermark."
        ),
        video_story_acts=[
            "Act 1: Marshmallow places bag on Seoul cafe table and walks to order.",
            "Act 2: Marshmallow picks up iced Americano and returns to untouched table.",
            "Act 3: Marshmallow enjoys iced coffee calmly.",
        ],
        tags=["#韓国", "韓国文化", "韓国語", "韓国語", "Shorts"],
    )


def _sample_topic() -> NewsItem:
    return NewsItem(
        item_id="rss-topic-999",
        title="한국 카페 자리 맡기 문화 확산",
        summary="카페에서 소지품을 두고 주문하는 일상 문화",
        url="https://example.com/news/999",
        source="생활뉴스",
        published_at=datetime.now(timezone.utc),
        matched_keywords=["카페", "문화"],
        score=11.0,
    )


def test_youtube_metadata_formatting_helpers() -> None:
    title = build_shorts_title("韓国カフェの観察記録")
    assert title.endswith("#Shorts")
    assert len(title) <= 100

    # Avoid double #Shorts
    already_tagged = build_shorts_title("韓国カフェの観察記録 #Shorts")
    assert already_tagged.lower().count("#shorts") == 1

    # Very long title gets truncated safely within 100 chars
    long_title = build_shorts_title("あ" * 120)
    assert len(long_title) <= 100
    assert long_title.endswith("#Shorts")

    script = _sample_script()
    desc = build_shorts_description(script, topic=_sample_topic())
    assert "【今日の韓国語｜韓国攻略レベル +1】" in desc
    assert "자리 맡다（チャリ マッタ）" in desc
    assert "席を取る・場所取りする" in desc
    assert "#Shorts" in desc

    tags = sanitize_youtube_tags(script.tags)
    assert tags == ["韓国", "韓国文化", "韓国語", "Shorts"]

    # Scheduled publishAt helper: 16:20 KST -> today 19:00 KST; 19:05 KST -> tomorrow 19:00 KST
    early_utc = datetime(2026, 12, 9, 7, 20, 0, tzinfo=timezone.utc)  # 16:20 KST
    assert compute_next_publish_at_iso("19:00", now_utc=early_utc) == "2026-12-09T19:00:00+09:00"
    late_utc = datetime(2026, 12, 9, 10, 5, 0, tzinfo=timezone.utc)  # 19:05 KST
    assert compute_next_publish_at_iso("19:00", now_utc=late_utc) == "2026-12-10T19:00:00+09:00"
    # 3-day buffer scheduling: Dec 19 16:20 KST -> Dec 22 19:00 KST; Dec 19 22:00 KST -> Dec 22 19:00 KST
    dec19_early = datetime(2026, 12, 19, 7, 20, 0, tzinfo=timezone.utc)  # 16:20 KST
    assert compute_next_publish_at_iso("19:00", delay_days=3, now_utc=dec19_early) == "2026-12-22T19:00:00+09:00"
    dec19_late = datetime(2026, 12, 19, 13, 0, 0, tzinfo=timezone.utc)  # 22:00 KST
    assert compute_next_publish_at_iso("19:00", delay_days=3, now_utc=dec19_late) == "2026-12-22T19:00:00+09:00"


def test_youtube_uploader_scheduled_publish_sets_private_and_publish_at(tmp_path: Path) -> None:
    video_file = tmp_path / "output.mp4"
    video_file.write_bytes(b"fake-mp4-data")

    fake_request = MagicMock()
    fake_request.next_chunk.return_value = (None, {"id": "sched123"})
    fake_videos = MagicMock()
    fake_videos.insert.return_value = fake_request
    fake_service = MagicMock()
    fake_service.videos.return_value = fake_videos

    settings = Settings(
        output_dir=tmp_path,
        youtube_privacy_status="scheduled",
        youtube_publish_time_kst="19:00",
    )
    uploader = YouTubeUploader(settings, youtube_service=fake_service)
    res = uploader.upload(
        video_path=video_file,
        script=_sample_script(),
        publish_at_iso="2026-12-10T19:00:00+09:00",
    )
    assert res.video_id == "sched123"
    assert res.privacy_status == "scheduled"
    assert res.publish_at == "2026-12-10T19:00:00+09:00"
    sent_status = fake_videos.insert.call_args.kwargs["body"]["status"]
    assert sent_status["privacyStatus"] == "private"
    assert sent_status["publishAt"] == "2026-12-10T19:00:00+09:00"


def test_youtube_uploader_resumable_upload_and_transient_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_file = tmp_path / "output.mp4"
    video_file.write_bytes(b"fake-mp4-data")

    # Simulate 1 transient 503 error, 1 progress chunk, then completion
    http_503 = HttpError(resp=SimpleNamespace(status=503, reason="Service Unavailable"), content=b"retry")
    chunks: List[Any] = [
        http_503,
        (SimpleNamespace(progress=lambda: 0.5), None),
        (None, {"id": "yt_short_abc123"}),
    ]

    class _FakeInsertRequest:
        def next_chunk(self) -> Any:
            nxt = chunks.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    captured: dict = {}

    class _FakeVideosResource:
        def insert(self, **kwargs: Any) -> _FakeInsertRequest:
            captured.update(kwargs)
            return _FakeInsertRequest()

    fake_service = SimpleNamespace(videos=lambda: _FakeVideosResource())
    monkeypatch.setattr("pipeline.youtube_uploader.time.sleep", lambda _s: None)

    settings = Settings(youtube_privacy_status="private")
    uploader = YouTubeUploader(settings, youtube_service=fake_service)
    result = uploader.upload(
        video_path=video_file,
        script=_sample_script(),
        topic=_sample_topic(),
    )

    assert result.video_id == "yt_short_abc123"
    assert result.url == "https://youtube.com/shorts/yt_short_abc123"
    assert result.privacy_status == "private"
    assert captured["body"]["status"]["privacyStatus"] == "private"
    assert captured["body"]["status"]["selfDeclaredMadeForKids"] is False
    assert "#Shorts" in captured["body"]["snippet"]["title"]


def test_run_pipeline_dry_run_and_full_publish_flow(tmp_path: Path) -> None:
    history_path = tmp_path / "data" / "published_history.json"
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(output_dir=output_dir, history_file=history_path)

    topic = _sample_topic()
    script = _sample_script()

    fake_collector = MagicMock()
    fake_collector.select_best_topic.return_value = topic

    fake_scripter = MagicMock()
    fake_scripter.generate_script.return_value = script

    fake_tts = MagicMock()
    fake_tts.generate.return_value = AudioAsset(
        path=output_dir / "voice.mp3", duration_sec=24.2, provider="gemini", voice="Alnilam"
    )
    fake_tts.generate_korean_lesson.return_value = AudioAsset(
        path=output_dir / "korean_lesson.mp3",
        duration_sec=3.1,
        provider="gemini",
        voice="Alnilam+Erinome",
    )

    fake_video_bg = MagicMock()
    fake_video_bg.generate.return_value = BackgroundVideoAsset(
        path=output_dir / "bg_video.mp4",
        duration_sec=15.0,
        width=720,
        height=1280,
        model="gemini-omni-1.2-flash",
        resolution="720p",
    )

    fake_imager = MagicMock()
    fake_imager.generate.return_value = ImageAsset(
        path=output_dir / "bg.png", width=1080, height=1920, model="gemini-nano-banana-2.1"
    )

    fake_char_gen = MagicMock()
    fake_char_gen._static_fallback.return_value = CharacterSpriteSet(
        closed_path=settings.assets.char_closed,
        open_path=settings.assets.char_open,
        levelup_path=settings.assets.char_levelup,
        outfit_prompt=script.character_outfit_prompt,
        is_dynamic=False,
    )
    fake_char_gen.generate.return_value = CharacterSpriteSet(
        closed_path=output_dir / "characters" / "char_closed.png",
        open_path=output_dir / "characters" / "char_open.png",
        levelup_path=output_dir / "characters" / "levelup_char.png",
        outfit_prompt=script.character_outfit_prompt,
        is_dynamic=True,
    )

    fake_composer = MagicMock()
    fake_composer.compose.return_value = VideoResult(
        path=output_dir / "output.mp4",
        duration_sec=28.8,
        voice_duration_sec=24.2,
        korean_lesson_duration_sec=3.1,
        levelup_duration_sec=1.5,
        width=1080,
        height=1920,
        fps=30,
        subtitle_count=4,
        lip_open_ratio=0.0,
    )

    fake_uploader = MagicMock()
    fake_uploader.upload.return_value = UploadResult(
        video_id="vid_001",
        url="https://youtube.com/shorts/vid_001",
        title="韓国カフェの席確保行動に関する観察記録 #Shorts",
        privacy_status="private",
    )

    # 1) Dry-run (unified hero-video mode): passes character_ref_path to video_bg_gen, hides 2D overlay mascot
    dry_summary = run_pipeline(
        settings,
        dry_run=True,
        bg_mode="video",
        rss_collector=fake_collector,
        script_generator=fake_scripter,
        tts_generator=fake_tts,
        video_bg_generator=fake_video_bg,
        image_generator=fake_imager,
        character_generator=fake_char_gen,
        video_composer=fake_composer,
        youtube_uploader=fake_uploader,
        skip_preflight=True,
    )
    assert dry_summary.dry_run is True
    assert dry_summary.uploaded is False
    assert dry_summary.background_mode_used == "video"
    assert fake_uploader.upload.call_count == 0
    assert fake_video_bg.generate.call_args.kwargs["outfit_prompt"] == script.character_outfit_prompt
    assert len(fake_video_bg.generate.call_args.kwargs["story_acts"]) == 3
    assert 28.75 <= fake_video_bg.generate.call_args.kwargs["target_duration_sec"] <= 31.85
    assert fake_composer.compose.call_args.kwargs["bg_video_path"] == output_dir / "bg_video.mp4"
    assert fake_composer.compose.call_args.kwargs["show_overlay_mascot"] is False
    assert not HistoryStore(history_path).is_duplicate(topic)
    assert (output_dir / "script.json").is_file()
    assert (output_dir / "run_summary.json").is_file()

    # 2) Real publish run with video failure fallback -> falls back cleanly to bg.png + overlay mascot & publishes
    failing_video_bg = MagicMock()
    failing_video_bg.generate.side_effect = RuntimeError("video quota limit")
    pub_summary = run_pipeline(
        settings,
        dry_run=False,
        bg_mode="video",
        rss_collector=fake_collector,
        script_generator=fake_scripter,
        tts_generator=fake_tts,
        video_bg_generator=failing_video_bg,
        image_generator=fake_imager,
        character_generator=fake_char_gen,
        video_composer=fake_composer,
        youtube_uploader=fake_uploader,
        skip_preflight=True,
    )
    assert pub_summary.uploaded is True
    assert pub_summary.background_mode_used == "image_fallback"
    assert pub_summary.youtube_video_id == "vid_001"
    assert pub_summary.korean_hangul == "자리 맡다"
    assert fake_uploader.upload.call_count == 1
    compose_kwargs = fake_composer.compose.call_args.kwargs
    assert compose_kwargs["bg_video_path"] is None
    assert compose_kwargs["bg_image_path"] == output_dir / "bg.png"
    assert compose_kwargs["show_overlay_mascot"] is True
    assert compose_kwargs["korean_expression"].hangul == "자리 맡다"
    assert compose_kwargs["korean_lesson_audio_path"] == output_dir / "korean_lesson.mp3"
    assert compose_kwargs["char_closed_path"] == output_dir / "characters" / "char_closed.png"

    # Reloaded history store now blocks duplicate reuse on next daily run
    reloaded_store = HistoryStore(history_path)
    assert reloaded_store.is_duplicate(topic)
    saved_summary = json.loads((output_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert saved_summary["youtube_video_id"] == "vid_001"


def test_load_scheduled_topic_only_matches_pinned_kst_date(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "scheduled_topics.json").write_text(
        json.dumps(
            {
                "2026-12-10": {
                    "title": "한국 겨울의 연례 대행사 '김장' 문화",
                    "summary": "배추 수십 포기 버무리고 갓 삶은 수육과 함께 먹는 김장 문화",
                    "keywords": ["김장", "김치"],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    settings = Settings(output_dir=tmp_path / "output", history_file=data_dir / "published_history.json")

    # 2026-12-10 16:17 KST == 2026-12-10 07:17 UTC -> matches pinned topic
    hit = _load_scheduled_topic(settings, now_utc=datetime(2026, 12, 10, 7, 17, tzinfo=timezone.utc))
    assert hit is not None
    assert hit.item_id == "scheduled-topic-2026-12-10"
    assert "김장" in hit.title

    # 2026-12-11 16:17 KST == 2026-12-11 07:17 UTC -> automatically returns None (back to RSS)
    miss = _load_scheduled_topic(settings, now_utc=datetime(2026, 12, 11, 7, 17, tzinfo=timezone.utc))
    assert miss is None
