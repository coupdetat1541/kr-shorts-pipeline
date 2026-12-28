"""End-to-end 5-step YouTube Shorts generation & upload pipeline entrypoint.

Pipeline Stages:
    1. Preflight & configuration verification
    2. Korean lifestyle/culture/manner RSS collection (deduped) + Gemini structured JSON script
    3. TTS audio generation (`voice.mp3` + 2x Korean lesson `korean_lesson.mp3`) & 9:16 `bg.png`
    4. Video composition (`output.mp4`: 1080x1920, telop, RMS lip-sync, Korean card, 1.5s Levelup)
    5. YouTube Data API v3 upload + deduplication history update (skipped on `--dry-run`)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from config import Settings, load_settings
from pipeline.character_generator import CharacterGenerator
from pipeline.history_store import HistoryStore
from pipeline.image_generator import BackgroundImageGenerator
from pipeline.models import NewsItem, ShortsScript
from pipeline.rss_collector import RSSCollector
from pipeline.script_generator import ScriptGenerator
from pipeline.tts_generator import TTSGenerator
from pipeline.video_bg_generator import BackgroundVideoGenerator
from pipeline.video_composer import VideoComposer, resolve_subtitle_font
from pipeline.youtube_uploader import UploadResult, YouTubeUploader

logger = logging.getLogger("kr_shorts_pipeline")


@dataclass
class PipelineRunSummary:
    """Structured summary of a full pipeline execution saved to `output/run_summary.json`."""

    run_at_utc: str
    dry_run: bool
    topic_id: str
    topic_title: str
    topic_url: str
    script_title_ja: str
    korean_hangul: str
    korean_reading_ja: str
    korean_meaning_ja: str
    character_outfit_prompt: str
    dynamic_character_used: bool
    background_mode_used: str
    background_video_error: Optional[str]
    voice_duration_sec: float
    korean_lesson_duration_sec: float
    total_video_duration_sec: float
    output_video_path: str
    uploaded: bool
    youtube_video_id: Optional[str] = None
    youtube_url: Optional[str] = None
    youtube_privacy_status: Optional[str] = None


def _preflight_check(settings: Settings, *, dry_run: bool) -> None:
    """Validate required static assets, fonts, and credentials before spending API calls."""
    settings.ensure_runtime_dirs()

    required_files = [
        ("char_closed.png", settings.assets.char_closed),
        ("char_open.png", settings.assets.char_open),
        ("levelup_char.png", settings.assets.char_levelup),
        ("Levelup.mp3", settings.assets.levelup_audio),
    ]
    missing = [f"{name} ({path})" for name, path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "필수 에셋 파일이 누락되었습니다:\n  - " + "\n  - ".join(missing)
        )

    # Confirm a Japanese bold font is available (custom or system fallback)
    resolve_subtitle_font(settings.assets.subtitle_font)

    settings.validate_gemini_key()
    if not dry_run:
        settings.validate_youtube_config()


def _load_scheduled_topic(
    settings: Settings,
    *,
    now_utc: Optional[datetime] = None,
) -> Optional[NewsItem]:
    """Return a date-pinned NewsItem from `data/scheduled_topics.json` for today (KST), if configured."""
    schedule_path = settings.history_file.parent / "scheduled_topics.json"
    if not schedule_path.is_file():
        return None
    try:
        raw = json.loads(schedule_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse %s (%s); falling back to RSS.", schedule_path, exc)
        return None
    if not isinstance(raw, dict):
        return None

    kst = timezone(timedelta(hours=9))
    now = (now_utc or datetime.now(timezone.utc)).astimezone(kst)
    today_kst = now.strftime("%Y-%m-%d")
    entry = raw.get(today_kst)
    if not isinstance(entry, dict):
        return None

    title = str(entry.get("title", "")).strip()
    summary = str(entry.get("summary", "")).strip()
    if not title:
        return None

    keywords = [str(k).strip() for k in (entry.get("keywords") or []) if str(k).strip()]
    return NewsItem(
        item_id=f"scheduled-topic-{today_kst}",
        title=title,
        summary=summary or title,
        url=str(entry.get("url", "")).strip() or f"https://scheduled.local/{today_kst}",
        source=str(entry.get("source", "Scheduled Topic")).strip() or "Scheduled Topic",
        published_at=now.astimezone(timezone.utc),
        matched_keywords=keywords,
        score=999.0,
    )


def _sample_topic() -> NewsItem:
    return NewsItem(
        item_id="sample-kr-cafe-culture-001",
        title="한국 카페에서 '아아' 주문 후 자리 맡기 문화, 노트북·가방 두고 가는 일상",
        summary="카페 테이블에 개인 소지품을 올려둔 채 주문하거나 잠시 자리를 비우는 풍경이 흔한 일상 문화로 관찰된다.",
        url="https://example.com/kr-cafe-culture-sample",
        source="Sample",
        published_at=datetime.now(timezone.utc),
        matched_keywords=["카페", "문화", "일상"],
        score=10.0,
    )


def run_pipeline(
    settings: Settings,
    *,
    dry_run: bool = False,
    use_sample_topic: bool = False,
    privacy_status: Optional[str] = None,
    tts_provider: Optional[str] = None,
    bg_mode: Optional[str] = None,
    use_static_character: bool = False,
    record_history_on_dry_run: bool = False,
    topic_index: int = 0,
    # Optional dependency injection hooks for unit testing
    history_store: Optional[HistoryStore] = None,
    rss_collector: Optional[RSSCollector] = None,
    script_generator: Optional[ScriptGenerator] = None,
    tts_generator: Optional[TTSGenerator] = None,
    video_bg_generator: Optional[BackgroundVideoGenerator] = None,
    image_generator: Optional[BackgroundImageGenerator] = None,
    character_generator: Optional[CharacterGenerator] = None,
    video_composer: Optional[VideoComposer] = None,
    youtube_uploader: Optional[YouTubeUploader] = None,
    skip_preflight: bool = False,
) -> PipelineRunSummary:
    """Execute the full 5-step YouTube Shorts generation and publishing pipeline."""
    if not skip_preflight:
        _preflight_check(settings, dry_run=dry_run)

    store = history_store or HistoryStore(settings.history_file)
    collector = rss_collector or RSSCollector(settings, history_store=store)
    scripter = script_generator or ScriptGenerator(settings)
    tts = tts_generator or TTSGenerator(settings)
    video_bg_gen = video_bg_generator or BackgroundVideoGenerator(settings)
    imager = image_generator or BackgroundImageGenerator(settings)
    char_gen = character_generator or CharacterGenerator(settings)
    composer = video_composer or VideoComposer(settings)

    # ------------------------------------------------------------------
    # Step 2: Topic Selection (RSS) + Structured Script JSON Generation
    # ------------------------------------------------------------------
    logger.info("=== [Step 2/5] Topic collection & Gemini script generation ===")
    if use_sample_topic:
        topic = _sample_topic()
    elif topic_index > 0:
        candidates = collector.collect_candidates()
        if not candidates:
            raise RuntimeError("수집 가능한 신규 한국 생활/문화 RSS 소재가 없습니다.")
        if topic_index >= len(candidates):
            raise IndexError(
                f"--topic-index {topic_index} 범위를 벗어났습니다 (수집된 후보 {len(candidates)}건: 0~{len(candidates) - 1})."
            )
        topic = candidates[topic_index]
    else:
        scheduled_topic = _load_scheduled_topic(settings)
        if scheduled_topic is not None and not store.is_duplicate(scheduled_topic):
            logger.info(
                "Using date-pinned scheduled topic for today (KST): %s",
                scheduled_topic.title,
            )
            topic = scheduled_topic
        else:
            # Also exclude topics already covered in recent Sunday 16:9 Weekly TOP 5 episodes
            weekly_history_path = settings.history_file.parent / "weekly_history.json"
            if weekly_history_path.is_file() and rss_collector is None:
                weekly_store = HistoryStore(weekly_history_path)
                candidates = collector.collect_candidates()
                fresh = [c for c in candidates if not weekly_store.is_duplicate(c)]
                topic = fresh[0] if fresh else (candidates[0] if candidates else collector.select_best_topic())
            else:
                topic = collector.select_best_topic()
    logger.info("Selected topic: %s (source=%s, score=%.2f)", topic.title, topic.source, topic.score)

    recent_kr = store.recent_korean_words(limit=14)
    try:
        script: ShortsScript = scripter.generate_script(topic, recent_korean_words=recent_kr)
    except TypeError:
        script = scripter.generate_script(topic)
    script_json_path = settings.output_dir / "script.json"
    script_json_path.write_text(
        json.dumps(script.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Script ready: title=%r | korean_expression=%s (%s)",
        script.title,
        script.korean_expression.hangul,
        script.korean_expression.reading_ja,
    )

    # ------------------------------------------------------------------
    # Step 3: Audio (`voice.mp3` + 2x `korean_lesson.mp3`), 9:16 B-roll Video (or fallback `bg.png`), & Dynamic Character
    # ------------------------------------------------------------------
    selected_bg_mode = (bg_mode or settings.bg_mode).strip().lower()
    if selected_bg_mode not in {"video", "image"}:
        raise ValueError(f"Invalid bg_mode {selected_bg_mode!r}. Expected 'video' or 'image'.")

    logger.info(
        "=== [Step 3/5] Generating voice.mp3, 2x korean_lesson.mp3, 9:16 background (mode=%s), and mascot ===",
        selected_bg_mode,
    )
    voice_asset = tts.generate(
        script.narration_ja,
        output_path=settings.output_dir / "voice.mp3",
        provider=tts_provider,
    )
    kr_lesson_asset = tts.generate_korean_lesson(
        script.korean_expression.hangul,
        output_path=settings.output_dir / "korean_lesson.mp3",
        provider=tts_provider,
    )

    bg_video_path: Optional[Path] = None
    bg_image_path: Optional[Path] = None
    bg_mode_used = selected_bg_mode
    bg_video_error: Optional[str] = None

    levelup_dur = settings.video.levelup_duration_sec
    if settings.assets.levelup_audio.is_file():
        try:
            from moviepy import AudioFileClip

            with AudioFileClip(str(settings.assets.levelup_audio)) as lvl_clip:
                actual_lvl = float(lvl_clip.duration or 0.0)
                if actual_lvl > 0.0:
                    levelup_dur = min(4.5, max(levelup_dur, actual_lvl))
        except Exception:
            pass

    target_video_duration = (
        voice_asset.duration_sec
        + kr_lesson_asset.duration_sec
        + levelup_dur
    )

    if selected_bg_mode == "video":
        try:
            bg_video_asset = video_bg_gen.generate(
                script.bg_video_prompt,
                output_path=settings.output_dir / "bg_video.mp4",
                story_acts=script.video_story_acts,
                target_duration_sec=target_video_duration,
                character_ref_path=settings.assets.char_hero_ref,
                outfit_prompt=script.character_outfit_prompt,
            )
            bg_video_path = bg_video_asset.path
            bg_mode_used = "video"
        except Exception as exc:
            bg_video_error = str(exc)
            logger.warning(
                "Hero marshmallow video generation failed (%s). Falling back to static bg.png + overlay mascot...",
                exc,
            )
            bg_asset = imager.generate(
                script.bg_image_prompt,
                output_path=settings.output_dir / "bg.png",
            )
            bg_image_path = bg_asset.path
            bg_mode_used = "image_fallback"
    else:
        bg_asset = imager.generate(
            script.bg_image_prompt,
            output_path=settings.output_dir / "bg.png",
        )
        bg_image_path = bg_asset.path
        bg_mode_used = "image"

    # Only need overlay mascot sprites when falling back to still bg.png or when explicitly enabled
    use_overlay_mascot = settings.show_overlay_mascot or (bg_video_path is None)
    if use_overlay_mascot:
        if use_static_character:
            char_sprites = char_gen._static_fallback(script.character_outfit_prompt)
        else:
            char_sprites = char_gen.generate(
                script.character_outfit_prompt,
                output_dir=settings.output_dir / "characters",
            )
    else:
        char_sprites = char_gen._static_fallback(script.character_outfit_prompt)

    # ------------------------------------------------------------------
    # Step 4: Compose 9:16 1080x1920 `output.mp4`
    # ------------------------------------------------------------------
    logger.info("=== [Step 4/5] Composing 9:16 Shorts output.mp4 ===")
    video_result = composer.compose(
        bg_video_path=bg_video_path,
        bg_image_path=bg_image_path,
        voice_audio_path=voice_asset.path,
        subtitles=script.subtitles,
        output_path=settings.output_dir / "output.mp4",
        title=script.title,
        show_observation_hud=False,
        korean_expression=script.korean_expression,
        korean_lesson_audio_path=kr_lesson_asset.path,
        show_overlay_mascot=use_overlay_mascot,
        char_closed_path=char_sprites.closed_path if use_overlay_mascot else None,
        char_open_path=char_sprites.open_path if use_overlay_mascot else None,
        char_levelup_path=char_sprites.levelup_path if use_overlay_mascot else None,
    )

    # ------------------------------------------------------------------
    # Step 5: YouTube Data API v3 Upload + History Deduplication Update
    # ------------------------------------------------------------------
    upload_result: Optional[UploadResult] = None
    if dry_run:
        logger.info("=== [Step 5/5] Dry-run enabled — skipping YouTube upload ===")
        if record_history_on_dry_run and not use_sample_topic:
            store.record_published(
                topic,
                script_title_ja=script.title,
                korean_hangul=script.korean_expression.hangul,
                video_id=None,
                status="selected",
            )
    else:
        logger.info("=== [Step 5/5] Uploading to YouTube Data API v3 ===")
        uploader = youtube_uploader or YouTubeUploader(settings)
        upload_result = uploader.upload(
            video_path=video_result.path,
            script=script,
            topic=topic,
            privacy_status=privacy_status,
        )
        if not use_sample_topic:
            store.record_published(
                topic,
                script_title_ja=script.title,
                korean_hangul=script.korean_expression.hangul,
                video_id=upload_result.video_id,
                status="published",
            )
            logger.info("Recorded published topic in %s", settings.history_file)

    summary = PipelineRunSummary(
        run_at_utc=datetime.now(timezone.utc).isoformat(),
        dry_run=dry_run,
        topic_id=topic.item_id,
        topic_title=topic.title,
        topic_url=topic.url,
        script_title_ja=script.title,
        korean_hangul=script.korean_expression.hangul,
        korean_reading_ja=script.korean_expression.reading_ja,
        korean_meaning_ja=script.korean_expression.meaning_ja,
        character_outfit_prompt=script.character_outfit_prompt,
        dynamic_character_used=char_sprites.is_dynamic,
        background_mode_used=bg_mode_used,
        background_video_error=bg_video_error,
        voice_duration_sec=voice_asset.duration_sec,
        korean_lesson_duration_sec=kr_lesson_asset.duration_sec,
        total_video_duration_sec=video_result.duration_sec,
        output_video_path=str(video_result.path),
        uploaded=upload_result is not None,
        youtube_video_id=upload_result.video_id if upload_result else None,
        youtube_url=upload_result.url if upload_result else None,
        youtube_privacy_status=upload_result.privacy_status if upload_result else None,
    )

    summary_path = settings.output_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(asdict(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Pipeline completed successfully. Summary saved to %s", summary_path)
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the automated Korean culture observation YouTube Shorts pipeline."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run Steps 1-4 (generate output.mp4) and skip YouTube upload.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use built-in sample Korean lifestyle topic instead of live RSS.",
    )
    parser.add_argument(
        "--privacy",
        choices=["private", "unlisted", "public", "scheduled"],
        default=None,
        help="Override YOUTUBE_PRIVACY_STATUS for this run (private | unlisted | public | scheduled).",
    )
    parser.add_argument(
        "--tts-provider",
        choices=["gemini", "edge"],
        default=None,
        help="Override TTS_PROVIDER for this run (gemini | edge).",
    )
    parser.add_argument(
        "--bg-mode",
        choices=["video", "image"],
        default=None,
        help="Override BG_MODE for this run: 'video' (Gemini Omni 1.2 Flash B-roll) or 'image' (bg.png + slow zoom).",
    )
    parser.add_argument(
        "--static-character",
        action="store_true",
        help="Skip dynamic seasonal outfit character generation and use static assets/characters/*.png.",
    )
    parser.add_argument(
        "--topic-index",
        type=int,
        default=0,
        help="Pick the N-th ranked live RSS candidate instead of #0 (e.g., --topic-index 1, 2, 3 for fresh topics).",
    )
    parser.add_argument(
        "--list-topics",
        action="store_true",
        help="List top live RSS candidate topics with their --topic-index numbers and exit.",
    )
    parser.add_argument(
        "--record-history",
        action="store_true",
        help="When combined with --dry-run, record the selected topic in published_history.json so the next run picks a new one.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = _build_arg_parser().parse_args(argv)
    settings = load_settings()

    if args.list_topics:
        collector = RSSCollector(settings)
        candidates = collector.collect_candidates()
        print(f"\nFound {len(candidates)} unused RSS candidate(s):")
        for idx, item in enumerate(candidates[:15]):
            print(f"  [{idx}] (score={item.score:.1f}) {item.title}  [{item.source}]")
        return 0

    try:
        summary = run_pipeline(
            settings,
            dry_run=args.dry_run,
            use_sample_topic=args.sample,
            privacy_status=args.privacy,
            tts_provider=args.tts_provider,
            bg_mode=args.bg_mode,
            use_static_character=args.static_character,
            record_history_on_dry_run=args.record_history,
            topic_index=max(0, args.topic_index),
        )
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        return 1

    print("\n" + "=" * 72)
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
