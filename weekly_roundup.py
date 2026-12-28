"""Weekly 16:9 Full HD (1920x1080) YouTube long-form roundup generator:
'週刊マシュマロ韓国クエスト｜今週の韓国トレンドTOP5'

Runs 100% on Vertex AI (GCP Free Credit):
  - Script: gemini-4-hydrogen @ global
  - 16:9 Marshmallow scenes (7 images + thumbnail): gemini-nano-banana-2.1 @ global
  - Optional 16:9 Opening Animation: veo-3.1-fast-generate-001 @ us-central1
  - Narration + 2x Korean phrases: gemini-2.5-flash-tts (Alnilam / Erinome) @ us-central1
  - Composition: 1920x1080 @ 30fps MP4 with Ken Burns zoom, rank HUD, audio-snapped mixed JP/KR subtitles,
    chapter timestamps, and signature +1 Levelup outro.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from google.genai import types
from googleapiclient.http import MediaFileUpload
from moviepy import AudioFileClip, VideoClip, VideoFileClip, concatenate_audioclips, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field

from config import Settings, load_settings
from pipeline.history_store import HistoryStore
from pipeline.models import KoreanExpression, NewsItem
from pipeline.rss_collector import RSSCollector
from pipeline.script_generator import FORBIDDEN_JAPAN_PATTERNS, get_korea_season_context
from pipeline.tts_generator import TTSGenerator
from pipeline.vertex_client import create_genai_client, is_vertex_enabled
from pipeline.video_composer import (
    _draw_mixed_line_outlined,
    _measure_mixed_line,
    _split_script_runs,
    allocate_subtitle_timings,
    resolve_korean_font,
    resolve_subtitle_font,
)
from pipeline.youtube_uploader import YouTubeUploader, compute_next_publish_at_iso, sanitize_youtube_tags

logger = logging.getLogger("weekly_roundup")

W_16_9 = 1920
H_16_9 = 1080
FPS_16_9 = 30
_KST = timezone(timedelta(hours=9))

_STRICT_MARSHMALLOW_LOCK = (
    "EXACT CHARACTER IDENTITY LOCK (MATCH REFERENCE IMAGE PIXEL-FOR-PIXEL): "
    "Use the EXACT 3D character shown in the reference image—a compact ~60cm chibi matte off-white "
    "rounded-square marshmallow cube (~1:1 square block, ~65% height) with THIN sleek matte-black "
    "rubber-hose arms from its lower sides and THIN straight matte-black legs (~35% height) with small "
    "rounded black feet. "
    "CRITICAL FACE LOCK: Keep the EXACT sculpted protruding 3D HALF-LIDDED SLEEPY DEADPAN EYES with heavy "
    "white upper and lower eyelids half-covering the dark pupils and the TINY FLAT RECESSED HORIZONTAL MOUTH. "
    "NEVER draw wide-open eyes, NEVER draw big smiles, NEVER draw eyebrows, nose, ears, cheeks, glasses, or hair. "
    "CRITICAL BODY LOCK: Keep the white marshmallow cube 100% BARE—NO human neck, NO shoulders, NO torso, "
    "NO clothes, NO scarves, NO coats, NO aprons, NO crossbody straps."
)

WEEKLY_SYSTEM_INSTRUCTION = """You are the head documentary writer for the Japanese YouTube channel
「マシュマロ 韓国クエスト (Marshmallow Korea Quest)」.

Create a rich, relatable, authentic 2.5-to-3-minute weekly 16:9 YouTube observation documentary script in Japanese
covering the TOP 5 real-life Korean everyday habits, unspoken rules, minor daily frictions, and cultural quirks
of the week ("観察記録" style).

STRICT RULES:
0. OBSERVATION & EMPATHY FIRST (NO TOURISM PR / NO PRODUCT HYPE!):
   - NEVER write like a tourism brochure, commercial, or cheerleader praising Korea ("大人気！", "コスパ最強",
     "絶対おすすめ", "完売続出").
   - Frame EVERY rank through the honest, deadpan, slightly wry eyes of someone actually living or spending time
     in Korea—capturing unspoken rules, subtle social pressure, minor inconveniences, or amusing contradictions
     that make viewers nod and think 「わかる…！」「最初は戸惑うよね」「韓国のリアルだ」.
   - Even if an article mentions a cafe, store, or food, focus on the human behavior, unspoken rule, or lived
     reality behind it—NEVER promote a brand.
1. ZERO JAPAN MENTIONS / COMPARISONS:
   - NEVER mention Japan, Japanese people, or compare Korea to Japan (NO 日本, 日韓, 我が国, 国内では, etc.).
   - Write purely from an objective, deadpan, relatable Korean-daily-life observer perspective in crisp Japanese
     documentary narration ("観察記録" style using consistent 「〜である／〜だ」 tone).
   - Weave our channel's signature word 「観察記録」 naturally into `opening_narration_ja`.
2. RANKING ORDER & TIGHT DOCUMENTARY PACING (TARGET ~2.5 MIN TOTAL, ~80% LIVE VIDEO):
   - Present exactly 5 items ordered from rank 5 down to rank 1 (5, 4, 3, 2, 1), placing the most deeply
     relatable lived-in everyday observation at Rank #1.
   - Each item covers ONE concrete, vivid Korean everyday phenomenon from the provided 5 articles (no merging unrelated topics).
   - Keep each item's `narration_ja` crisp and punchy (~95–130 Japanese characters, ~13–15 seconds spoken) so our
     10 seconds of back-to-back live Veo video covers ~80% of every rank cleanly without dragging!
   - Each item includes 1 practical, real-life Korean word/phrase (`korean_expression`) people actually hear or need in that situation.
3. CHARACTER VISUAL PROMPTS (16:9 widescreen — 3 DYNAMIC CUTS PER RANK):
   - Every scene prompt describes a real modern South Korean 16:9 cinematic documentary scene featuring our
     1.5-head-tall bare white rounded-square marshmallow protagonist (half-lidded deadpan eyes, thin black limbs,
     NO clothes/scarves/aprons/glasses).
   - For EACH of the 5 ranks, provide **3 distinct camera angles** so the video cuts dynamically every 6–7 seconds:
     * `scene_prompt`: Medium-wide active establishing shot (animated into a 6s live-motion video clip!).
     * `cut2_closeup_prompt`: Closer side-angle / over-the-shoulder shot of the marshmallow actively navigating
       the everyday Korean moment, kiosk, cafe table, counter, or street scene.
     * `cut3_detail_prompt`: Crisp detail/reaction shot highlighting the relatable local detail with the marshmallow.
   - Opening & Ranks 5..1 show active natural 3/4 poses (NO thumbs-up yet).
   - ONLY `closing_scene_prompt` shows the marshmallow facing the camera with its deadpan half-lidded expression
     giving a crisp matte-black-hand thumbs-up gesture.
4. SUBTITLES:
   - Keep each subtitle line concise (14–24 Japanese characters) so it reads cleanly in 1 line on 16:9 screens.
"""


class WeeklyRankItem(BaseModel):
    rank: int = Field(..., ge=1, le=5)
    headline_ja: str = Field(..., min_length=4, max_length=32)
    narration_ja: str = Field(..., min_length=75, max_length=165)
    subtitles: List[str] = Field(..., min_length=3, max_length=8)
    korean_expression: KoreanExpression
    scene_prompt: str = Field(..., min_length=40, max_length=700)
    cut2_closeup_prompt: str = Field(
        default="",
        max_length=700,
        description="Dynamic closer/side-angle 16:9 shot animated as a 4s Veo clip (Cut 2).",
    )
    cut3_detail_prompt: str = Field(
        default="",
        max_length=700,
        description="Crisp detail 16:9 shot shown during the closing Korean phrase card (Cut 3).",
    )


class WeeklyRoundupScript(BaseModel):
    title_ja: str = Field(..., min_length=10, max_length=85)
    thumbnail_line1_ja: str = Field(..., min_length=3, max_length=14)
    thumbnail_line2_ja: str = Field(..., min_length=3, max_length=14)
    opening_narration_ja: str = Field(..., min_length=45, max_length=150)
    opening_subtitles: List[str] = Field(..., min_length=2, max_length=6)
    opening_scene_prompt: str = Field(..., min_length=40, max_length=700)
    items: List[WeeklyRankItem] = Field(..., min_length=5, max_length=5)
    closing_narration_ja: str = Field(..., min_length=35, max_length=110)
    closing_subtitles: List[str] = Field(..., min_length=2, max_length=6)
    closing_scene_prompt: str = Field(..., min_length=40, max_length=700)
    tags: List[str] = Field(..., min_length=5, max_length=15)


@dataclass
class WeeklyRunSummary:
    run_at_utc: str
    dry_run: bool
    title_ja: str
    total_duration_sec: float
    chapters: List[Tuple[str, str]]
    output_video_path: str
    thumbnail_path: str
    uploaded: bool
    youtube_video_id: Optional[str] = None
    youtube_url: Optional[str] = None
    youtube_privacy_status: Optional[str] = None


def _fmt_timestamp(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


def check_weekly_japan_violations(script: WeeklyRoundupScript) -> List[str]:
    texts = [
        script.title_ja,
        script.thumbnail_line1_ja,
        script.thumbnail_line2_ja,
        script.opening_narration_ja,
        *script.opening_subtitles,
        script.closing_narration_ja,
        *script.closing_subtitles,
    ]
    for it in script.items:
        texts.extend([it.headline_ja, it.narration_ja, *it.subtitles, it.korean_expression.meaning_ja])
    joined = "\n".join(texts)
    hits: List[str] = []
    for label, pattern in FORBIDDEN_JAPAN_PATTERNS:
        m = pattern.search(joined)
        if m:
            hits.append(f"{label}: {m.group(0)!r}")
    return hits


_THEME_BUCKETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("kiosk_unmanned", ("키오스크", "무인매장", "무인", "현금없는", "셀프결제")),
    ("manners_etiquette", ("눈치", "매너", "에티켓", "노키즈존", "임산부석", "빨리빨리", "웨이팅", "브레이크타임")),
    ("dining_rules", ("혼밥", "반찬", "셀프바", "1인1메뉴", "리필", "김치", "김장", "식당", "국밥", "떡볶이")),
    ("cafe_culture", ("카페", "한옥카페", "얼죽아", "얼죽티", "카공", "자리맡기", "커피", "베이커리", "디저트")),
    ("transit", ("지하철", "버스", "택시", "카카오맵", "교통", "기후동행")),
    ("delivery_living", ("새벽배송", "배달비", "배달", "온돌", "난방", "분리수거", "찜질방", "자취")),
    ("seongsu_local", ("성수동", "성수", "안국", "광장시장", "망원시장", "전통시장", "붕어빵", "호떡")),
    ("beauty_shopping", ("올리브영", "다이소", "화장품", "스킨케어", "소품샵", "편집샵")),
    ("convenience_store", ("편의점", "cu", "gs25", "세븐일레븐", "이마트24")),
    ("ramen", ("라면", "불닭", "신라면", "짜파게티", "컵라면")),
    ("photo_culture", ("인생네컷", "사진관", "네컷")),
)


def _detect_primary_theme(text: str) -> Optional[str]:
    lowered = text.lower()
    for bucket_name, cues in _THEME_BUCKETS:
        if any(cue in lowered for cue in cues):
            return bucket_name
    return None


def _extract_title_tokens(title: str) -> set[str]:
    return set(re.findall(r"[가-힣A-Za-z0-9]{2,}", title.lower()))


def _is_fuzzy_duplicate_title(title: str, past_token_sets: Sequence[set[str]], threshold: float = 0.35) -> bool:
    tokens = _extract_title_tokens(title)
    if not tokens:
        return False
    for prev in past_token_sets:
        if not prev:
            continue
        overlap = len(tokens & prev) / max(1, min(len(tokens), len(prev)))
        if overlap >= threshold:
            return True
    return False


def _load_recent_history_tokens(history_path: Path, *, max_records: int = 30) -> List[set[str]]:
    if not history_path.is_file():
        return []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        records = data.get("records", []) if isinstance(data, dict) else []
        recent = records[-max_records:]
        return [_extract_title_tokens(str(r.get("title", ""))) for r in recent if r.get("title")]
    except Exception:
        return []


def select_five_diverse_topics(
    candidates: Sequence[NewsItem],
    *,
    count: int = 5,
    excluded_title_tokens: Sequence[set[str]] = (),
) -> List[NewsItem]:
    """Pick `count` high-scoring candidates while preventing similar headlines, duplicate themes, and cross-outlet repeats."""
    selected: List[NewsItem] = []
    seen_tokens: List[set[str]] = []
    seen_themes: set[str] = set()

    for item in candidates:
        if _is_fuzzy_duplicate_title(item.title, excluded_title_tokens, threshold=0.35):
            continue
        if _is_fuzzy_duplicate_title(item.title, seen_tokens, threshold=0.35):
            continue
        theme = _detect_primary_theme(item.title)
        if theme is not None and theme in seen_themes:
            continue
        selected.append(item)
        seen_tokens.append(_extract_title_tokens(item.title))
        if theme is not None:
            seen_themes.add(theme)
        if len(selected) >= count:
            break

    # Fallback pass if strict theme uniqueness yields fewer than `count`
    if len(selected) < count:
        for item in candidates:
            if item in selected:
                continue
            if _is_fuzzy_duplicate_title(item.title, excluded_title_tokens, threshold=0.45):
                continue
            if _is_fuzzy_duplicate_title(item.title, seen_tokens, threshold=0.50):
                continue
            selected.append(item)
            seen_tokens.append(_extract_title_tokens(item.title))
            if len(selected) >= count:
                break
    return selected


def generate_weekly_script(
    settings: Settings,
    topics: Sequence[NewsItem],
    *,
    recent_korean_words: Sequence[str] = (),
) -> WeeklyRoundupScript:
    """Generate a validated 5-item Japanese documentary script on Vertex AI."""
    client = create_genai_client(settings, location=settings.vertex_location)
    season_ctx = get_korea_season_context()
    topic_lines = []
    for idx, t in enumerate(topics[:5], start=1):
        rank_num = 6 - idx  # 5 down to 1
        topic_lines.append(
            f"[Rank #{rank_num}] Title: {t.title}\n"
            f"Summary: {t.summary}\n"
            f"Keywords: {', '.join(t.matched_keywords)}"
        )

    kr_block_note = ""
    if recent_korean_words:
        kr_list = ", ".join(dict.fromkeys(w for w in recent_korean_words if w))
        kr_block_note = (
            f"\n\nDO NOT reuse any of these recently taught Korean words from daily Shorts or prior weekly videos: {kr_list}. "
            "Choose 5 fresh, practical Korean expressions."
        )

    base_prompt = (
        f"Current Korea season context: {season_ctx}\n\n"
        "Here are this week's 5 real Korean everyday-life observation topics (assign them from Rank #5 down to Rank #1, "
        "placing the most relatable lived-in empathy observation at Rank #1; NO tourism PR or brand hype). "
        "Open `opening_narration_ja` immediately with a punchy 5-second curiosity hook teasing Rank #1 (no filler greetings!):\n\n"
        + "\n\n".join(topic_lines)
        + kr_block_note
        + "\n\nWrite the complete WeeklyRoundupScript JSON in Japanese with ZERO mentions of Japan."
    )

    last_violations: List[str] = []
    for attempt in range(1, 4):
        prompt = base_prompt
        if last_violations:
            prompt += (
                "\n\nPREVIOUS ATTEMPT REJECTED — FIX THESE VIOLATIONS STRICTLY:\n- "
                + "\n- ".join(last_violations)
            )
        logger.info("Generating weekly TOP 5 script (attempt %d/3, model=%s)...", attempt, settings.gemini_script_model)
        models_to_try = [settings.gemini_script_model]
        if settings.gemini_script_model != "gemini-3.8-flash":
            models_to_try.append("gemini-3.8-flash")
        resp = None
        last_exc: Optional[Exception] = None
        for m_name in models_to_try:
            try:
                resp = client.models.generate_content(
                    model=m_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=WEEKLY_SYSTEM_INSTRUCTION,
                        temperature=0.4 if attempt == 1 else 0.2,
                        response_mime_type="application/json",
                        response_schema=WeeklyRoundupScript,
                    ),
                )
                break
            except Exception as exc:
                last_exc = exc
                logger.warning("Weekly script call failed on %s (%s); trying fallback...", m_name, exc)
        if resp is None:
            raise RuntimeError(f"Weekly script generation failed: {last_exc}") from last_exc
        raw = (getattr(resp, "text", None) or "").strip()
        script = WeeklyRoundupScript.model_validate_json(raw)
        # Ensure items are strictly ordered 5 -> 4 -> 3 -> 2 -> 1
        script.items.sort(key=lambda x: x.rank, reverse=True)
        violations = check_weekly_japan_violations(script)
        if not violations:
            return script
        last_violations = violations
        logger.warning("Weekly script attempt %d rejected: %s", attempt, violations)

    raise RuntimeError(f"Weekly script failed validation after 3 attempts: {last_violations}")


def _call_with_429_retry(fn: Any, *, label: str, max_attempts: int = 6) -> Any:
    """Retry transient Vertex AI 429/503/disconnect errors with exponential backoff."""
    delays = (12, 24, 40, 60, 75)
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            is_retryable = any(
                tok in msg
                for tok in ("429", "resource_exhausted", "too many requests", "503", "unavailable", "disconnected", "timeout")
            )
            if not is_retryable or attempt >= max_attempts:
                raise
            wait_sec = delays[min(attempt - 1, len(delays) - 1)]
            logger.warning(
                "Transient Vertex AI error on %s (attempt %d/%d: %s). Retrying in %ds...",
                label,
                attempt,
                max_attempts,
                str(exc)[:140],
                wait_sec,
            )
            time.sleep(wait_sec)
    raise RuntimeError(f"{label} failed after {max_attempts} attempts")


def _generate_16_9_scene(
    settings: Settings,
    *,
    prompt: str,
    out_path: Path,
    ref_bytes: bytes,
    is_closing: bool = False,
) -> Path:
    """Generate a crisp 16:9 (1920x1080) marshmallow illustration via Vertex gemini-nano-banana-2.1."""
    client = create_genai_client(settings, location=settings.vertex_location)
    pose_rule = (
        "CLOSING POSE: The marshmallow faces directly toward the camera with its iconic deadpan half-lidded "
        "expression, raising one thin matte-black hand in a crisp thumbs-up gesture, with clean open headroom above."
        if is_closing
        else (
            "ACTION POSE: The marshmallow is actively engaged in the Korean scene in a natural 3/4 view interacting "
            "with the food/environment. DO NOT do a thumbs-up gesture."
        )
    )
    full_prompt = (
        f"{_STRICT_MARSHMALLOW_LOCK}\n\n"
        f"16:9 WIDESCREEN DOCUMENTARY SCENE: {prompt}\n{pose_rule}\n"
        "Shot on 35mm cinema lens in real modern South Korea, shallow depth of field, warm realistic lighting, "
        "widescreen 16:9 composition, keep bottom 20% cleanly uncluttered for subtitles and top-left area softly "
        "clear for a rank badge. Strictly NO text, NO subtitles, NO HUD, NO watermarks."
    )
    resp = _call_with_429_retry(
        lambda: client.models.generate_content(
            model=settings.gemini_image_model,
            contents=[types.Part.from_bytes(data=ref_bytes, mime_type="image/png"), full_prompt],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
                image_config=types.ImageConfig(aspect_ratio="16:9"),
            ),
        ),
        label=f"16:9 image ({out_path.name})",
    )
    # Gentle pacing to avoid Vertex AI per-minute burst 429s across 7+ consecutive images
    time.sleep(4)
    raw_bytes: Optional[bytes] = None
    for cand in getattr(resp, "candidates", None) or []:
        for part in getattr(cand.content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                raw_bytes = inline.data
                break
        if raw_bytes:
            break
    if not raw_bytes:
        raise RuntimeError(f"No 16:9 image bytes returned for {out_path.name}")

    with Image.open(BytesIO(raw_bytes)) as img:
        fitted = ImageOps.fit(img.convert("RGB"), (W_16_9, H_16_9), method=Image.Resampling.LANCZOS)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fitted.save(out_path, format="PNG")
    return out_path


def _animate_scene_veo_16_9(
    settings: Settings,
    *,
    keyframe_path: Path,
    ref_bytes: bytes,
    scene_prompt: str,
    out_mp4: Path,
    label: str = "opening",
    duration_sec: int = 6,
) -> Optional[Path]:
    """Animate a 16:9 scene with Vertex Veo 3.1 Fast (6s, 720p, no audio) + First/Last Frame eye lock."""
    try:
        start_bytes = keyframe_path.read_bytes()
        img_client = create_genai_client(settings, location=settings.vertex_location)
        vid_client = create_genai_client(settings, location=settings.vertex_regional_location)

        # 1) Generate matching 16:9 End Frame anchored to BOTH marshmallow_ref & start frame (prevents eye drift!)
        end_bytes: Optional[bytes] = None
        try:
            end_resp = _call_with_429_retry(
                lambda: img_client.models.generate_content(
                    model=settings.gemini_image_model,
                    contents=[
                        types.Part.from_bytes(data=ref_bytes, mime_type="image/png"),
                        types.Part.from_bytes(data=start_bytes, mime_type="image/png"),
                        (
                            f"Reference Image 1 is the EXACT character sheet; Reference Image 2 is the starting frame. "
                            f"{_STRICT_MARSHMALLOW_LOCK}\n\n"
                            "END FRAME OF THIS 8-SECOND 16:9 SHOT: Keep the EXACT same Korean location, lighting, "
                            "camera angle, and active posture as Reference Image 2, just 6 seconds later in the same "
                            "continuous motion (slightly advanced hand/prop movement). Preserve the EXACT sculpted 3D "
                            "HALF-LIDDED SLEEPY DEADPAN EYES and tiny flat horizontal mouth from Reference Image 1—zero "
                            "eyebrows, zero flat black dot eyes, zero open smile. Widescreen 16:9 photo, no text."
                        ),
                    ],
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(aspect_ratio="16:9"),
                    ),
                ),
                label=f"16:9 {label} end-frame",
            )
            for cand in getattr(end_resp, "candidates", None) or []:
                for part in getattr(cand.content, "parts", None) or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        end_bytes = inline.data
                        break
                if end_bytes:
                    break
            if end_bytes:
                keyframe_path.with_name(f"{keyframe_path.stem}_end.png").write_bytes(end_bytes)
        except Exception as exc:
            logger.warning("16:9 %s end-frame skipped (%s).", label, exc)

        logger.info(
            "Animating 16:9 %s via %s (%ds 720p, generate_audio=False, last_frame=%s)...",
            label,
            settings.vertex_video_model,
            duration_sec,
            "yes" if end_bytes else "no",
        )
        t0 = time.monotonic()
        veo_cfg: dict[str, Any] = {
            "aspect_ratio": "16:9",
            "resolution": "720p",
            "duration_seconds": duration_sec,
            "number_of_videos": 1,
            "generate_audio": False,
            "negative_prompt": (
                "thumbs up, thumbs-up gesture, turning to camera, flat 2D black dot eyes, round cartoon eyes, "
                "anime eyes, floating eyebrows, eyebrows, wide open smiling mouth, open red mouth, teeth, nose, "
                "ears, changing face, morphing eyes, losing 3D white eyelids, text, subtitles, watermark"
            ),
        }
        if end_bytes:
            veo_cfg["last_frame"] = types.Image(image_bytes=end_bytes, mime_type="image/png")

        op = _call_with_429_retry(
            lambda: vid_client.models.generate_videos(
                model=settings.vertex_video_model,
                source=types.GenerateVideosSource(
                    prompt=(
                        f"Smooth cinematic 16:9 widescreen 35mm documentary motion from the starting frame to the ending "
                        f"frame: {scene_prompt}. Keep the exact matte off-white rounded-square marshmallow block, "
                        "sculpted 3D white half-lidded deadpan eyelids, tiny flat mouth, and thin matte-black limbs "
                        "100% identical on every single frame. Gentle camera glide, realistic lighting."
                    ),
                    image=types.Image(image_bytes=start_bytes, mime_type="image/png"),
                ),
                config=types.GenerateVideosConfig(**veo_cfg),
            ),
            label=f"Veo 16:9 {label}",
        )
        while not op.done:
            if time.monotonic() - t0 > 300:
                logger.warning("Veo 16:9 %s timed out; falling back to Ken Burns.", label)
                return None
            time.sleep(5)
            op = vid_client.operations.get(op)
        if getattr(op, "error", None):
            logger.warning("Veo 16:9 %s error (%s); falling back to Ken Burns.", label, op.error)
            return None
        resp = getattr(op, "response", None) or getattr(op, "result", None)
        vids = getattr(resp, "generated_videos", None) or []
        if not vids or not getattr(vids[0].video, "video_bytes", None):
            return None
        out_mp4.write_bytes(vids[0].video.video_bytes)
        logger.info("16:9 %s animation saved -> %s (%.1fs)", label, out_mp4.name, time.monotonic() - t0)
        return out_mp4
    except Exception as exc:
        logger.warning("Veo 16:9 %s failed (%s); falling back to Ken Burns.", label, exc)
        return None


def render_weekly_thumbnail(
    *,
    hero_image_path: Path,
    line1: str,
    line2: str,
    jp_font_path: Path,
    kr_font_path: Path,
    out_jpg: Path,
) -> Path:
    """Create a punchy 1280x720 YouTube 16:9 thumbnail from the hero illustration."""
    with Image.open(hero_image_path) as base:
        canvas = ImageOps.fit(base.convert("RGBA"), (1280, 720), method=Image.Resampling.LANCZOS)

    # Left dark gradient scrim for crisp big Japanese headline
    grad = np.zeros((720, 1280, 4), dtype=np.uint8)
    left_w = 780
    alpha = np.linspace(210, 0, left_w, dtype=np.float32).astype(np.uint8)
    grad[:, :left_w, 3] = alpha[None, :]
    canvas.alpha_composite(Image.fromarray(grad))

    draw = ImageDraw.Draw(canvas)
    badge_font = ImageFont.truetype(str(jp_font_path), 42)
    big_jp = ImageFont.truetype(str(jp_font_path), 88)
    big_kr = ImageFont.truetype(str(kr_font_path), 88)

    # Top-left golden badge
    draw.rounded_rectangle([(56, 56), (430, 128)], radius=18, fill=(255, 204, 0, 245))
    draw.text((84, 68), "週間トレンド TOP 5", font=badge_font, fill=(25, 25, 25, 255))

    # Big 2-line hook (white line 1 + golden yellow line 2, supporting mixed JP/KR)
    def _draw_colored_mixed(x0: int, y0: int, text: str, fill_rgba: Tuple[int, int, int, int]) -> None:
        cx = float(x0)
        for seg, is_kr in _split_script_runs(text):
            f = big_kr if is_kr else big_jp
            draw.text(
                (int(round(cx)), y0),
                seg,
                font=f,
                fill=fill_rgba,
                stroke_width=10,
                stroke_fill=(12, 12, 12, 255),
            )
            cx += float(f.getlength(seg))

    _draw_colored_mixed(60, 185, line1, (255, 255, 255, 255))
    _draw_colored_mixed(60, 305, line2, (255, 224, 70, 255))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_jpg, format="JPEG", quality=93)
    return out_jpg


def _render_dynamic_still(img: Image.Image, progress: float, style_idx: int) -> Image.Image:
    """Apply varied documentary camera moves (zoom-in, left-to-right dolly pan, zoom-out)."""
    p = min(1.0, max(0.0, progress))
    mode = style_idx % 3
    if mode == 0:
        # Smooth zoom-in 1.00 -> 1.10
        zoom = 1.0 + 0.10 * p
        crop_w, crop_h = int(W_16_9 / zoom), int(H_16_9 / zoom)
        left = (W_16_9 - crop_w) // 2
        top = (H_16_9 - crop_h) // 2
    elif mode == 1:
        # Smooth left -> right dolly pan at 1.12x zoom
        zoom = 1.12
        crop_w, crop_h = int(W_16_9 / zoom), int(H_16_9 / zoom)
        max_x = max(0, W_16_9 - crop_w)
        left = int(round(max_x * p))
        top = (H_16_9 - crop_h) // 2
    else:
        # Smooth zoom-out 1.12 -> 1.00 with subtle right -> left drift
        zoom = 1.12 - 0.12 * p
        crop_w, crop_h = int(W_16_9 / zoom), int(H_16_9 / zoom)
        max_x = max(0, W_16_9 - crop_w)
        left = int(round(max_x * (1.0 - p)))
        top = (H_16_9 - crop_h) // 2
    return img.crop((left, top, left + crop_w, top + crop_h)).resize(
        (W_16_9, H_16_9), Image.Resampling.BILINEAR
    )


def _build_segment_clip(
    *,
    image_path: Path,
    extra_cut_paths: Sequence[Path] = (),
    video_path: Optional[Path] = None,
    video_paths: Sequence[Path] = (),
    audio_path: Path,
    subtitles: Sequence[str],
    badge_label: str,
    headline_ja: str,
    jp_font_path: Path,
    kr_font_path: Path,
    korean_expression: Optional[KoreanExpression] = None,
    korean_audio_path: Optional[Path] = None,
    levelup_audio_path: Optional[Path] = None,
    force_video_only: bool = False,
) -> Tuple[VideoClip, float]:
    """Compose one 1920x1080 segment: back-to-back 0.85x-1.0x Veo clips (~80% live motion) + closing detail cut."""
    voice_clip = AudioFileClip(str(audio_path))
    voice_dur = float(voice_clip.duration or 0.0)
    kr_clip = AudioFileClip(str(korean_audio_path)) if korean_audio_path and korean_audio_path.is_file() else None
    kr_dur = float(kr_clip.duration or 0.0) if kr_clip is not None else 0.0
    lvl_clip = AudioFileClip(str(levelup_audio_path)) if levelup_audio_path and levelup_audio_path.is_file() else None
    lvl_dur = float(lvl_clip.duration or 0.0) if lvl_clip is not None else 0.0

    audio_parts = [voice_clip]
    if kr_clip is not None:
        audio_parts.append(kr_clip)
    if lvl_clip is not None:
        audio_parts.append(lvl_clip)
    seg_audio = concatenate_audioclips(audio_parts) if len(audio_parts) > 1 else voice_clip
    total_dur = voice_dur + kr_dur + lvl_dur

    cues = allocate_subtitle_timings(subtitles, voice_dur, voice_audio_path=audio_path)

    # Preload still cuts (used during the final ~20% Korean card / fallback) + all live Veo clips
    cut_imgs: List[Image.Image] = []
    for p in (image_path, *extra_cut_paths):
        if p and p.is_file():
            with Image.open(p) as im:
                cut_imgs.append(ImageOps.fit(im.convert("RGB"), (W_16_9, H_16_9), method=Image.Resampling.LANCZOS))

    all_vid_paths: List[Path] = []
    if video_path and video_path.is_file():
        all_vid_paths.append(video_path)
    for vp in video_paths:
        if vp and vp.is_file() and vp not in all_vid_paths:
            all_vid_paths.append(vp)
    bg_vids: List[Tuple[VideoFileClip, float]] = []
    for vp in all_vid_paths:
        vc = VideoFileClip(str(vp)).without_audio()
        vd = float(vc.duration or 0.0)
        if vd > 0.4:
            bg_vids.append((vc, vd))
        else:
            vc.close()
    raw_veo_total = sum(vd for _, vd in bg_vids)

    # Fonts
    sub_jp = ImageFont.truetype(str(jp_font_path), 54)
    sub_kr = ImageFont.truetype(str(kr_font_path), 54)
    badge_font = ImageFont.truetype(str(jp_font_path), 34)
    head_jp = ImageFont.truetype(str(jp_font_path), 38)
    head_kr = ImageFont.truetype(str(kr_font_path), 38)
    kr_big = ImageFont.truetype(str(kr_font_path), 56)
    kr_sub = ImageFont.truetype(str(jp_font_path), 30)
    plus1_font = ImageFont.truetype(str(jp_font_path), 118)

    # Pre-render static HUD overlay (bottom scrim + top-left rank badge + headline)
    static_hud = Image.new("RGBA", (W_16_9, H_16_9), (0, 0, 0, 0))
    scrim = np.zeros((H_16_9, W_16_9, 4), dtype=np.uint8)
    bot_h = 260
    scrim[H_16_9 - bot_h :, :, 3] = np.linspace(0, 175, bot_h, dtype=np.float32).astype(np.uint8)[:, None]
    static_hud.alpha_composite(Image.fromarray(scrim))

    hud_draw = ImageDraw.Draw(static_hud)
    if badge_label:
        # Pill badge + headline bar
        head_w, _, _ = _measure_mixed_line(hud_draw, headline_ja, head_jp, head_kr, stroke_width=4)
        bar_w = min(W_16_9 - 100, 260 + head_w + 56)
        hud_draw.rounded_rectangle([(48, 38), (48 + bar_w, 114)], radius=20, fill=(18, 22, 32, 210))
        hud_draw.rounded_rectangle([(56, 46), (268, 106)], radius=14, fill=(255, 204, 0, 245))
        hud_draw.text((76, 56), badge_label, font=badge_font, fill=(20, 20, 20, 255))
        _draw_mixed_line_outlined(
            hud_draw,
            290,
            54,
            headline_ja,
            head_jp,
            head_kr,
            stroke_width=4,
        )

    # Pre-render subtitle layers
    sub_cache: dict[int, Image.Image] = {}
    for idx, cue in enumerate(cues):
        layer = static_hud.copy()
        d = ImageDraw.Draw(layer)
        w_txt, _, _ = _measure_mixed_line(d, cue.text, sub_jp, sub_kr, stroke_width=8)
        x = max(48, (W_16_9 - w_txt) // 2)
        y = H_16_9 - 124
        _draw_mixed_line_outlined(
            d,
            x,
            y,
            cue.text,
            sub_jp,
            sub_kr,
            stroke_width=8,
        )
        sub_cache[idx] = layer

    # Pre-render Korean phrase corner card layer
    kr_card_layer: Optional[Image.Image] = None
    if korean_expression is not None and kr_dur > 0:
        kr_card_layer = static_hud.copy()
        d = ImageDraw.Draw(kr_card_layer)
        card_w, card_h = 740, 210
        x0 = (W_16_9 - card_w) // 2
        y0 = H_16_9 - card_h - 46
        d.rounded_rectangle([(x0, y0), (x0 + card_w, y0 + card_h)], radius=24, fill=(18, 22, 34, 232), outline=(255, 210, 60, 255), width=4)
        d.text((x0 + 34, y0 + 20), "今日の韓国語", font=kr_sub, fill=(255, 214, 70, 255))
        d.text((x0 + 34, y0 + 66), korean_expression.hangul, font=kr_big, fill=(255, 255, 255, 255))
        reading_line = f"{korean_expression.reading_ja}  —  {korean_expression.meaning_ja}"
        _draw_mixed_line_outlined(
            d,
            x0 + 34,
            y0 + 148,
            reading_line,
            kr_sub,
            kr_sub,
            stroke_width=3,
        )

    # Visual timeline (~80% real moving video!):
    # - Play back-to-back Veo clips at crisp 0.85x-1.0x natural cinema speed (never sluggish slow-mo!)
    #   covering ~80% of the segment (e.g., 10s Veo -> up to 11.8s smooth cinema motion across voice narration),
    # - Then smoothly crossfade (0.35s) into the crisp closing detail still during the Korean phrase card!
    has_veo = len(bg_vids) > 0 and raw_veo_total > 0.5
    max_natural_veo = total_dur if force_video_only else (raw_veo_total / 0.85)
    veo_end = min(total_dur, max_natural_veo) if has_veo else 0.0
    veo_speed = (raw_veo_total / veo_end) if veo_end > 0.1 else 1.0
    still_pool = cut_imgs[-1:] if (has_veo and len(cut_imgs) > 1) else cut_imgs
    rem_dur = max(0.0, total_dur - veo_end)
    still_slice = rem_dur / max(1, len(still_pool)) if still_pool else 1.0
    xfade = 0.35

    def _get_veo_frame_rgb(timeline_t: float) -> Image.Image:
        src_t = max(0.0, timeline_t * veo_speed)
        accum = 0.0
        for idx, (vc, vd) in enumerate(bg_vids):
            if src_t < accum + vd or idx == len(bg_vids) - 1:
                local_t = min(max(0.0, vd - (2.0 / FPS_16_9)), max(0.0, src_t - accum))
                raw = vc.get_frame(local_t)
                rgb = Image.fromarray(raw.astype(np.uint8)).resize((W_16_9, H_16_9), Image.Resampling.BILINEAR)
                # Smooth 0.30s crossfade between consecutive Veo clips
                if idx + 1 < len(bg_vids) and local_t > (vd - 0.30):
                    alpha = min(1.0, max(0.0, (local_t - (vd - 0.30)) / 0.30))
                    nxt_raw = bg_vids[idx + 1][0].get_frame(0.0)
                    nxt_rgb = Image.fromarray(nxt_raw.astype(np.uint8)).resize((W_16_9, H_16_9), Image.Resampling.BILINEAR)
                    rgb = Image.blend(rgb, nxt_rgb, alpha)
                return rgb
            accum += vd
        return cut_imgs[0]

    def _make_frame(t: float) -> np.ndarray:
        if has_veo and t < veo_end:
            rgb = _get_veo_frame_rgb(t)
            if rem_dur > 0.4 and still_pool and t > (veo_end - xfade):
                alpha = min(1.0, max(0.0, (t - (veo_end - xfade)) / xfade))
                nxt = _render_dynamic_still(still_pool[0], 0.0, 2)
                rgb = Image.blend(rgb, nxt, alpha)
            frame_img = rgb.convert("RGBA")
        else:
            st_t = max(0.0, t - veo_end)
            idx = min(len(still_pool) - 1, int(st_t / max(0.1, still_slice)))
            local_t = st_t - idx * still_slice
            local_p = min(1.0, max(0.0, local_t / max(0.1, still_slice)))
            rgb = _render_dynamic_still(still_pool[idx], local_p, idx + 2)
            if idx + 1 < len(still_pool) and local_t > (still_slice - xfade):
                alpha = min(1.0, max(0.0, (local_t - (still_slice - xfade)) / xfade))
                nxt = _render_dynamic_still(still_pool[idx + 1], 0.0, idx + 3)
                rgb = Image.blend(rgb, nxt, alpha)
            frame_img = rgb.convert("RGBA")

        if t < voice_dur:
            cue_idx = -1
            for i, c in enumerate(cues):
                if c.start_sec <= t < c.end_sec:
                    cue_idx = i
                    break
            if cue_idx == -1 and cues:
                cue_idx = len(cues) - 1
            overlay = sub_cache.get(cue_idx, static_hud)
            frame_img.alpha_composite(overlay)
        elif kr_card_layer is not None and t < voice_dur + kr_dur:
            frame_img.alpha_composite(kr_card_layer)
        else:
            frame_img.alpha_composite(static_hud)
            # Signature golden +1 level-up pop on closing segment
            if lvl_dur > 0 and t >= voice_dur + kr_dur:
                lp = min(1.0, max(0.0, (t - (voice_dur + kr_dur)) / max(0.2, lvl_dur)))
                d = ImageDraw.Draw(frame_img)
                y_pos = int(260 - 70 * lp)
                d.text(
                    (W_16_9 // 2 - 80, y_pos),
                    "+1",
                    font=plus1_font,
                    fill=(255, 215, 40, 255),
                    stroke_width=10,
                    stroke_fill=(30, 20, 0, 255),
                )

        return np.asarray(frame_img.convert("RGB"))

    clip = VideoClip(_make_frame, duration=total_dur).with_fps(FPS_16_9).with_audio(seg_audio)
    return clip, total_dur


def build_weekly_description(
    script: WeeklyRoundupScript,
    chapters: Sequence[Tuple[str, str]],
) -> str:
    chapter_lines = "\n".join(f"{ts} {label}" for ts, label in chapters)
    vocab_lines = "\n".join(
        f"・#{it.rank} {it.korean_expression.hangul}（{it.korean_expression.reading_ja}）：{it.korean_expression.meaning_ja}"
        for it in script.items
    )
    return (
        f"{script.title_ja}\n\n"
        "マシュマロと一緒に今週の韓国トレンドをサクッと観察する週間ダイジェストです。\n\n"
        "【チャプター】\n"
        f"{chapter_lines}\n\n"
        "【今週の韓国語まとめ】\n"
        f"{vocab_lines}\n\n"
        "毎日19時に韓国の日常カルチャーShortsも配信中！チャンネル登録よろしくお願いします。\n"
        "#韓国 #韓国トレンド #韓国文化 #韓国語 #韓国旅行"
    )


def run_weekly_pipeline(
    settings: Settings,
    *,
    dry_run: bool = False,
    animate_opening: bool = True,
    animate_all_ranks: bool = True,
    privacy_status: Optional[str] = None,
) -> WeeklyRunSummary:
    """Execute the full Weekly 16:9 Korea Trend TOP 5 pipeline on Vertex AI."""
    if not is_vertex_enabled(settings):
        raise EnvironmentError(
            "주간 16:9 롱폼 파이프라인은 무료 크레딧 보호를 위해 Vertex AI(`vertex_key.json` 또는 "
            "`GOOGLE_APPLICATION_CREDENTIALS_JSON`)가 활성화되어 있어야 합니다."
        )

    out_dir = (settings.output_dir / "weekly").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    weekly_history_path = settings.project_root / "data" / "weekly_history.json"
    weekly_store = HistoryStore(weekly_history_path)

    # 1. Collect top 5 diverse weekly Korean lifestyle observations (cross-deduped against BOTH weekly & daily Shorts history!)
    logger.info("=== [Weekly 1/5] Collecting 5 diverse Korean lifestyle observations (excluding Shorts topics) ===")
    collector = RSSCollector(settings, history_store=weekly_store)
    candidates = collector.collect_candidates()
    if len(candidates) < 5:
        raise RuntimeError(f"주간 TOP 5를 만들 RSS 후보가 부족합니다 ({len(candidates)}건).")
    shorts_history_path = settings.history_file
    weekly_past_tokens = _load_recent_history_tokens(weekly_history_path, max_records=30)
    shorts_past_tokens = _load_recent_history_tokens(shorts_history_path, max_records=21)
    past_tokens = weekly_past_tokens + shorts_past_tokens
    logger.info(
        "Cross-dedup active: excluding %d weekly + %d recent Shorts history titles.",
        len(weekly_past_tokens),
        len(shorts_past_tokens),
    )
    top5 = select_five_diverse_topics(candidates, count=5, excluded_title_tokens=past_tokens)
    for i, item in enumerate(top5, start=1):
        logger.info("  Topic %d (score=%.1f): %s [%s]", i, item.score, item.title, item.source)

    # 2. Generate structured TOP 5 documentary script via Vertex gemini-4-hydrogen
    logger.info("=== [Weekly 2/5] Generating TOP 5 script via Vertex AI ===")
    recent_kr: List[str] = []
    if shorts_history_path.is_file():
        try:
            recent_kr.extend(HistoryStore(shorts_history_path).recent_korean_words(limit=14))
        except Exception:
            pass
    recent_kr.extend(weekly_store.recent_korean_words(limit=10))
    script = generate_weekly_script(settings, top5, recent_korean_words=recent_kr)
    (out_dir / "weekly_script.json").write_text(
        json.dumps(script.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("Weekly script ready: %s", script.title_ja)

    # 3. Generate 7 x 16:9 marshmallow scenes + optional 16:9 Veo opening + TTS audio
    logger.info("=== [Weekly 3/5] Generating 16:9 scenes & Vertex TTS ===")
    ref_bytes = settings.assets.char_hero_ref.read_bytes()
    tts = TTSGenerator(settings)

    opening_img = _generate_16_9_scene(
        settings,
        prompt=script.opening_scene_prompt,
        out_path=out_dir / "scene_00_opening.png",
        ref_bytes=ref_bytes,
    )
    opening_vid: Optional[Path] = None
    if animate_opening:
        opening_vid = _animate_scene_veo_16_9(
            settings,
            keyframe_path=opening_img,
            ref_bytes=ref_bytes,
            scene_prompt=script.opening_scene_prompt,
            out_mp4=out_dir / "opening_veo.mp4",
            label="opening",
            duration_sec=8,
        )
    opening_audio = tts.generate(script.opening_narration_ja, output_path=out_dir / "audio_00_opening.mp3")

    rank_assets: List[Tuple[WeeklyRankItem, Path, List[Path], List[Path], Path, Path]] = []
    for item in script.items:
        # Cut 1 (Establishing -> 6s Veo live video)
        img_p = _generate_16_9_scene(
            settings,
            prompt=item.scene_prompt,
            out_path=out_dir / f"scene_rank{item.rank}_cut1.png",
            ref_bytes=ref_bytes,
        )
        # Cut 2 (Close-up / side-angle -> 4s Veo live video! Total 10s live video = ~80% of rank!)
        cut2_prompt = (item.cut2_closeup_prompt or "").strip() or (
            f"Close-up side-angle documentary shot of the marshmallow actively enjoying/examining {item.headline_ja} in modern South Korea: {item.scene_prompt}"
        )
        cut3_prompt = (item.cut3_detail_prompt or "").strip() or (
            f"Vibrant detail shot highlighting the hero Korean item/atmosphere of {item.headline_ja} with the marshmallow reacting calmly beside it: {item.scene_prompt}"
        )
        cut2_p = _generate_16_9_scene(
            settings,
            prompt=cut2_prompt,
            out_path=out_dir / f"scene_rank{item.rank}_cut2.png",
            ref_bytes=ref_bytes,
        )
        cut3_p = _generate_16_9_scene(
            settings,
            prompt=cut3_prompt,
            out_path=out_dir / f"scene_rank{item.rank}_cut3.png",
            ref_bytes=ref_bytes,
        )

        rank_vids: List[Path] = []
        if animate_all_ranks:
            v1 = _animate_scene_veo_16_9(
                settings,
                keyframe_path=img_p,
                ref_bytes=ref_bytes,
                scene_prompt=item.scene_prompt,
                out_mp4=out_dir / f"rank{item.rank}_veo1.mp4",
                label=f"rank{item.rank}-cut1",
                duration_sec=6,
            )
            if v1 is not None:
                rank_vids.append(v1)
            v2 = _animate_scene_veo_16_9(
                settings,
                keyframe_path=cut2_p,
                ref_bytes=ref_bytes,
                scene_prompt=cut2_prompt,
                out_mp4=out_dir / f"rank{item.rank}_veo2.mp4",
                label=f"rank{item.rank}-cut2",
                duration_sec=4,
            )
            if v2 is not None:
                rank_vids.append(v2)
        vo_p = tts.generate(item.narration_ja, output_path=out_dir / f"audio_rank{item.rank}.mp3").path
        kr_p = tts.generate_korean_lesson(
            item.korean_expression.hangul,
            output_path=out_dir / f"audio_rank{item.rank}_kr.mp3",
        ).path
        rank_assets.append((item, img_p, [cut2_p, cut3_p], rank_vids, vo_p, kr_p))

    closing_img = _generate_16_9_scene(
        settings,
        prompt=script.closing_scene_prompt,
        out_path=out_dir / "scene_99_closing.png",
        ref_bytes=ref_bytes,
        is_closing=True,
    )
    closing_vid: Optional[Path] = None
    if animate_opening:
        closing_vid = _animate_scene_veo_16_9(
            settings,
            keyframe_path=closing_img,
            ref_bytes=ref_bytes,
            scene_prompt=script.closing_scene_prompt,
            out_mp4=out_dir / "closing_veo.mp4",
            label="closing",
            duration_sec=8,
        )
    closing_audio = tts.generate(script.closing_narration_ja, output_path=out_dir / "audio_99_closing.mp3")

    # 4. Compose 1920x1080 Full HD MP4 + 1280x720 Thumbnail
    logger.info("=== [Weekly 4/5] Composing 1920x1080 Full HD weekly_output.mp4 & thumbnail ===")
    jp_font = resolve_subtitle_font(settings.assets.subtitle_font)
    kr_font = resolve_korean_font(settings.project_root, jp_font)

    # Use Rank #1 scene (or opening) for thumbnail
    rank1_img = next((img_p for it, img_p, _, _, _, _ in rank_assets if it.rank == 1), opening_img)
    thumb_path = render_weekly_thumbnail(
        hero_image_path=rank1_img,
        line1=script.thumbnail_line1_ja,
        line2=script.thumbnail_line2_ja,
        jp_font_path=jp_font,
        kr_font_path=kr_font,
        out_jpg=out_dir / "thumbnail.jpg",
    )

    clips: List[VideoClip] = []
    chapters: List[Tuple[str, str]] = []
    cursor = 0.0

    c_open, d_open = _build_segment_clip(
        image_path=opening_img,
        video_path=opening_vid,
        audio_path=opening_audio.path,
        subtitles=script.opening_subtitles,
        badge_label="WEEKLY TOP 5",
        headline_ja="今週の韓国トレンド観察",
        jp_font_path=jp_font,
        kr_font_path=kr_font,
        force_video_only=True,
    )
    chapters.append((_fmt_timestamp(cursor), "オープニング"))
    clips.append(c_open)
    cursor += d_open

    for item, img_p, extra_cuts, rank_vids, vo_p, kr_p in rank_assets:
        c_rank, d_rank = _build_segment_clip(
            image_path=img_p,
            extra_cut_paths=extra_cuts,
            video_paths=rank_vids,
            audio_path=vo_p,
            subtitles=item.subtitles,
            badge_label=f"RANK #{item.rank}",
            headline_ja=item.headline_ja,
            jp_font_path=jp_font,
            kr_font_path=kr_font,
            korean_expression=item.korean_expression,
            korean_audio_path=kr_p,
        )
        chapters.append((_fmt_timestamp(cursor), f"第{item.rank}位：{item.headline_ja}"))
        clips.append(c_rank)
        cursor += d_rank

    c_close, d_close = _build_segment_clip(
        image_path=closing_img,
        video_path=closing_vid,
        audio_path=closing_audio.path,
        subtitles=script.closing_subtitles,
        badge_label="SUMMARY",
        headline_ja="マシュマロ韓国クエスト",
        jp_font_path=jp_font,
        kr_font_path=kr_font,
        levelup_audio_path=settings.assets.levelup_audio,
        force_video_only=True,
    )
    chapters.append((_fmt_timestamp(cursor), "エンディング"))
    clips.append(c_close)
    cursor += d_close

    final_video_path = out_dir / "weekly_output.mp4"
    final_clip = concatenate_videoclips(clips, method="compose")
    final_clip.write_videofile(
        str(final_video_path),
        fps=FPS_16_9,
        codec="libx264",
        audio_codec="aac",
        audio_bitrate="192k",
        preset="medium",
        threads=4,
        logger=None,
    )
    final_clip.close()
    for c in clips:
        c.close()

    # 5. Optional YouTube Upload + Thumbnail + History Update
    yt_id: Optional[str] = None
    yt_url: Optional[str] = None
    yt_privacy: Optional[str] = None
    if not dry_run:
        logger.info("=== [Weekly 5/5] Uploading 16:9 weekly video to YouTube ===")
        effective_privacy = (privacy_status or settings.youtube_privacy_status or "private").strip().lower()
        uploader = YouTubeUploader(settings)
        yt_service = uploader._get_service()
        description = build_weekly_description(script, chapters)
        tags = sanitize_youtube_tags(script.tags)

        status_body: dict[str, Any] = {
            "privacyStatus": "private" if effective_privacy == "scheduled" else effective_privacy,
            "selfDeclaredMadeForKids": False,
        }
        if effective_privacy == "scheduled":
            status_body["publishAt"] = compute_next_publish_at_iso(settings.youtube_publish_time_kst)

        body = {
            "snippet": {
                "title": script.title_ja[:100],
                "description": description,
                "tags": tags,
                "categoryId": settings.youtube_category_id,
                "defaultLanguage": "ja",
                "defaultAudioLanguage": "ja",
            },
            "status": status_body,
        }
        media = MediaFileUpload(str(final_video_path), mimetype="video/mp4", resumable=True, chunksize=8 * 1024 * 1024)
        req = yt_service.videos().insert(part="snippet,status", body=body, media_body=media)
        resp = None
        while resp is None:
            _, resp = req.next_chunk()
        yt_id = str(resp["id"])
        yt_url = f"https://www.youtube.com/watch?v={yt_id}"
        yt_privacy = effective_privacy
        logger.info("Uploaded weekly video -> %s (privacy=%s)", yt_url, yt_privacy)

        # Best-effort custom thumbnail upload
        try:
            yt_service.thumbnails().set(
                videoId=yt_id,
                media_body=MediaFileUpload(str(thumb_path), mimetype="image/jpeg"),
            ).execute()
            logger.info("Custom 16:9 thumbnail uploaded for %s", yt_id)
        except Exception as exc:
            logger.warning("Custom thumbnail upload skipped (%s)", exc)

        for t in top5:
            weekly_store.record_published(t, script_title_ja=script.title_ja, video_id=yt_id, status="published")

    summary = WeeklyRunSummary(
        run_at_utc=datetime.now(timezone.utc).isoformat(),
        dry_run=dry_run,
        title_ja=script.title_ja,
        total_duration_sec=round(cursor, 2),
        chapters=chapters,
        output_video_path=str(final_video_path),
        thumbnail_path=str(thumb_path),
        uploaded=yt_id is not None,
        youtube_video_id=yt_id,
        youtube_url=yt_url,
        youtube_privacy_status=yt_privacy,
    )
    (out_dir / "weekly_summary.json").write_text(
        json.dumps(asdict(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Generate weekly 16:9 Korea Trend TOP 5 YouTube video on Vertex AI.")
    parser.add_argument("--dry-run", action="store_true", help="Generate video & thumbnail without uploading to YouTube.")
    parser.add_argument("--no-veo-opening", action="store_true", help="Skip 6s Veo opening animation.")
    parser.add_argument("--no-veo-ranks", action="store_true", help="Skip 6s Veo animation on TOP 5 ranks.")
    parser.add_argument("--privacy", choices=["private", "unlisted", "public", "scheduled"], default=None)
    args = parser.parse_args(argv)

    settings = load_settings()
    summary = run_weekly_pipeline(
        settings,
        dry_run=args.dry_run,
        animate_opening=not args.no_veo_opening,
        animate_all_ranks=not args.no_veo_ranks,
        privacy_status=args.privacy,
    )
    print("\n" + "=" * 72)
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
