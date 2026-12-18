"""9:16 YouTube Shorts video composer matching cinematic observation-report concept art.

Visual Layout (1080x1920):
    - Background: Photorealistic Korean documentary scene + subtle top/bottom cinematic scrim
    - Top (y=140..370): Big bold white Japanese hero title with thick black outline
    - Mid-right (y=520..740): Minimalist scientific `Observations:` HUD overlay with leader line
    - Mid-lower-right (y=990..1410): Marshmallow observer with soft ground shadow & RMS lip-sync
      (switches to `levelup_char.png` + golden glow/sparkles during final 1.5s)
    - Lower-center (y=1510..1720): Bold outlined Japanese subtitles during narration ->
      frosted dark-glass `今日の韓国語 +1 LEVEL` vocabulary card during 2x Korean TTS & Levelup
"""

from __future__ import annotations

import logging
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import imageio_ffmpeg
import numpy as np
from moviepy import AudioFileClip, CompositeAudioClip, VideoClip, VideoFileClip
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from config import Settings, load_settings
from pipeline.models import KoreanExpression

logger = logging.getLogger(__name__)

# Cross-platform Japanese bold font fallback candidates (Windows + Linux/GitHub Actions)
_FALLBACK_FONT_PATHS: Tuple[Path, ...] = (
    Path(r"C:\Windows\Fonts\YuGothB.ttc"),
    Path(r"C:\Windows\Fonts\BIZ-UDGothicB.ttc"),
    Path(r"C:\Windows\Fonts\meiryob.ttc"),
    Path(r"C:\Windows\Fonts\msgothic.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansJP-Bold.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
)

# Cross-platform Korean Hangul bold font fallback candidates
_FALLBACK_KOREAN_FONT_PATHS: Tuple[Path, ...] = (
    Path(r"C:\Windows\Fonts\malgunbd.ttf"),
    Path(r"C:\Windows\Fonts\NotoSansKR-VF.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansKR-Bold.ttf"),
)

# Visual layout constants for 1080x1920 vertical Shorts (concept art alignment)
HERO_TITLE_TOP_Y = 148
HERO_TITLE_FONT_SIZE = 78
HERO_TITLE_MAX_WIDTH = 980

HUD_X = 500
HUD_Y = 530
HUD_HEADER_FONT_SIZE = 28
HUD_ITEM_FONT_SIZE = 26

CHAR_DISPLAY_SIZE = 420
CHAR_MARGIN_RIGHT = 44
CHAR_BOTTOM_Y = 1420  # Sits in mid-lower-right like concept art, cleanly above bottom card

SUBTITLE_CENTER_Y = 1600
SUBTITLE_MAX_WIDTH = 960
SUBTITLE_FONT_SIZE = 56

LESSON_CARD_CENTER_Y = 1600
LESSON_CARD_MAX_WIDTH = 920
LEVELUP_POPIN_SEC = 0.20


@dataclass(frozen=True)
class SubtitleCue:
    """Single timed Japanese telop segment."""

    text: str
    start_sec: float
    end_sec: float


@dataclass(frozen=True)
class VideoResult:
    """Metadata for the composed 9:16 MP4 output."""

    path: Path
    duration_sec: float
    voice_duration_sec: float
    korean_lesson_duration_sec: float
    levelup_duration_sec: float
    width: int
    height: int
    fps: int
    subtitle_count: int
    lip_open_ratio: float


def resolve_subtitle_font(preferred_path: Optional[Path]) -> Path:
    """Locate a Japanese bold TrueType/OpenType font on disk."""
    if preferred_path is not None and preferred_path.is_file():
        return preferred_path
    for candidate in _FALLBACK_FONT_PATHS:
        if candidate.is_file():
            logger.info("Using system fallback Japanese font: %s", candidate)
            return candidate
    raise FileNotFoundError(
        "일본어 자막 폰트를 찾을 수 없습니다. `assets/fonts/NotoSansJP-Bold.ttf`를 배치하거나 "
        "시스템에 Noto Sans CJK 폰트를 설치하세요."
    )


def resolve_korean_font(project_root: Path, fallback_font: Path) -> Path:
    """Locate a Korean Hangul bold font for the closing Korean vocabulary card."""
    custom_kr = project_root / "assets" / "fonts" / "NotoSansKR-Bold.ttf"
    if custom_kr.is_file():
        return custom_kr
    for candidate in _FALLBACK_KOREAN_FONT_PATHS:
        if candidate.is_file():
            logger.info("Using Korean Hangul font: %s", candidate)
            return candidate
    return fallback_font


def extract_mono_pcm(audio_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio file (MP3/WAV) into normalized float32 mono PCM using bundled ffmpeg."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg PCM extraction failed for {audio_path}: {err}")

    return np.frombuffer(proc.stdout, dtype=np.float32)


def compute_lipsync_states(
    audio_path: Path,
    duration_sec: float,
    fps: int = 30,
    *,
    sample_rate: int = 16000,
    abs_energy_floor: float = 0.015,
    peak_ratio_open: float = 0.20,
    hysteresis_close_ratio: float = 0.68,
    min_hold_frames: int = 2,
) -> List[bool]:
    """Compute per-video-frame mouth-open booleans from voice RMS volume."""
    states, _ = compute_lipsync_and_envelope(
        audio_path,
        duration_sec,
        fps=fps,
        sample_rate=sample_rate,
        abs_energy_floor=abs_energy_floor,
        peak_ratio_open=peak_ratio_open,
        hysteresis_close_ratio=hysteresis_close_ratio,
        min_hold_frames=min_hold_frames,
    )
    return states


def compute_lipsync_and_envelope(
    audio_path: Path,
    duration_sec: float,
    fps: int = 30,
    *,
    sample_rate: int = 16000,
    abs_energy_floor: float = 0.015,
    peak_ratio_open: float = 0.20,
    hysteresis_close_ratio: float = 0.68,
    min_hold_frames: int = 2,
) -> Tuple[List[bool], List[float]]:
    """Compute both discrete lip-open states AND smoothly damped [0..1] voice energy envelope."""
    num_frames = max(1, int(math.ceil(duration_sec * fps)))
    samples = extract_mono_pcm(audio_path, sample_rate=sample_rate)
    if samples.size == 0:
        return [False] * num_frames, [0.0] * num_frames

    samples_per_frame = max(1, int(round(sample_rate / fps)))
    rms_values = np.zeros(num_frames, dtype=np.float32)
    for idx in range(num_frames):
        start = idx * samples_per_frame
        end = min(samples.size, start + samples_per_frame)
        if start >= samples.size:
            break
        window = samples[start:end]
        if window.size > 0:
            rms_values[idx] = float(np.sqrt(np.mean(window * window)))

    if num_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        smoothed = np.convolve(rms_values, kernel, mode="same")
    else:
        smoothed = rms_values

    peak_ref = float(np.percentile(smoothed, 95))
    if peak_ref < abs_energy_floor:
        return [False] * num_frames, [0.0] * num_frames

    open_thresh = max(abs_energy_floor, peak_ref * peak_ratio_open)
    close_thresh = open_thresh * hysteresis_close_ratio

    states: List[bool] = []
    envelope: List[float] = []
    is_open = False
    hold_counter = 0
    env_val = 0.0

    for val in smoothed:
        desired = is_open
        if not is_open and val >= open_thresh:
            desired = True
        elif is_open and val < close_thresh:
            desired = False

        if desired != is_open:
            if hold_counter >= min_hold_frames:
                is_open = desired
                hold_counter = 1
            else:
                hold_counter += 1
        else:
            hold_counter += 1

        states.append(is_open)

        # Normalized smooth attack/release speech energy envelope for squishy bounce & sway
        norm = min(1.0, max(0.0, (float(val) - close_thresh * 0.5) / max(1e-5, peak_ref)))
        alpha = 0.42 if norm > env_val else 0.18
        env_val = env_val + alpha * (norm - env_val)
        envelope.append(env_val)

    return states, envelope


def compute_smooth_mouth_blends(states: Sequence[bool], transition_frames: int = 3) -> List[float]:
    """Convert binary lip states into smooth [0..1] blend weights to eliminate harsh 1-frame snaps."""
    if not states:
        return []
    step = 1.0 / max(1, transition_frames)
    blends: List[float] = []
    cur = 1.0 if states[0] else 0.0
    for target_open in states:
        target = 1.0 if target_open else 0.0
        if cur < target:
            cur = min(target, cur + step)
        elif cur > target:
            cur = max(target, cur - step)
        blends.append(cur)
    return blends


def _compute_audio_snapped_boundaries(
    weights: Sequence[float],
    voice_duration: float,
    voice_audio_path: Path,
    *,
    lead_sec: float = 0.22,
    sample_rate: int = 16000,
    hop_sec: float = 0.025,
) -> Optional[List[float]]:
    """Align internal subtitle switch points to real voiced activity & natural breath pauses in `voice.mp3`.

    Eliminates trailing-silence drag and snaps each telop transition slightly ahead (`lead_sec`) of the
    narrator's breath pause so subtitles feel crisp and synchronized rather than lagging behind speech.
    """
    n_cues = len(weights)
    if n_cues <= 1:
        return []

    try:
        samples = extract_mono_pcm(voice_audio_path, sample_rate=sample_rate)
    except Exception:
        return None
    if samples.size < int(sample_rate * 0.4):
        return None

    hop = max(1, int(round(sample_rate * hop_sec)))
    n_frames = max(1, samples.size // hop)
    trimmed = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    peak = float(np.percentile(rms, 95))
    if peak < 0.01:
        return None

    # Active speech threshold & exact active speech span [speech_start, speech_end]
    thresh = max(0.008, peak * 0.10)
    voiced = rms >= thresh
    voiced_indices = np.flatnonzero(voiced)
    if voiced_indices.size < 4:
        return None

    start_idx = int(voiced_indices[0])
    end_idx = int(voiced_indices[-1]) + 1

    # Cumulative voiced density across active speech so internal pauses don't push later subtitles late
    active_voiced = voiced[start_idx:end_idx].astype(np.float32)
    # Give tiny floor weight (0.12) to silence frames so timing never collapses across long pauses
    frame_weights = np.where(active_voiced > 0.5, 1.0, 0.12)
    cum_w = np.cumsum(frame_weights)
    total_audio_w = float(cum_w[-1])
    if total_audio_w <= 0.0:
        return None

    # Detect natural pause dips (low-RMS valleys >= 75ms) to snap transitions cleanly onto breath gaps
    smooth_rms = np.convolve(rms, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
    pause_thresh = max(0.008, peak * 0.14)

    total_text_w = sum(weights)
    boundaries: List[float] = []
    cum_text = 0.0
    min_seg = 0.55

    for idx in range(n_cues - 1):
        cum_text += weights[idx]
        target_frac = cum_text / total_text_w
        rel_frame = int(np.searchsorted(cum_w, target_frac * total_audio_w))
        center_frame = min(n_frames - 1, start_idx + rel_frame)
        t_target = center_frame * hop_sec

        # Search [-0.70s, +0.45s] around t_target (biased slightly earlier for snappy Shorts feel)
        lo_f = max(start_idx + 1, int(round((t_target - 0.70) / hop_sec)))
        hi_f = min(end_idx - 1, int(round((t_target + 0.45) / hop_sec)))

        snapped_t = t_target
        if hi_f > lo_f:
            window = smooth_rms[lo_f : hi_f + 1]
            # Prefer a genuine breath-pause valley (<= pause_thresh) closest to t_target (slight early preference)
            pause_rel = np.flatnonzero(window <= pause_thresh)
            if pause_rel.size > 0:
                # Score each pause frame by closeness to (t_target - 0.10s) and quietness
                abs_frames = lo_f + pause_rel
                times = abs_frames * hop_sec
                scores = np.abs(times - (t_target - 0.10)) + (window[pause_rel] / max(peak, 1e-5)) * 0.4
                best_pos = int(np.argmin(scores))
                snapped_t = float(times[best_pos])
            else:
                # Otherwise snap to the lowest-energy dip in the search window
                best_rel = int(np.argmin(window))
                snapped_t = float((lo_f + best_rel) * hop_sec)

        # Apply subtle anticipation lead so telop lands cleanly as the next phrase begins (never lags!)
        t_boundary = max(0.0, snapped_t - lead_sec)
        prev_t = boundaries[-1] if boundaries else 0.0
        remaining_cues = (n_cues - 1) - idx
        max_allowed = max(prev_t + min_seg, voice_duration - remaining_cues * min_seg)
        t_boundary = min(max_allowed, max(prev_t + min_seg, t_boundary))
        boundaries.append(round(t_boundary, 4))

    return boundaries


def allocate_subtitle_timings(
    subtitles: Sequence[str],
    voice_duration: float,
    *,
    voice_audio_path: Optional[Path] = None,
    lead_sec: float = 0.22,
) -> List[SubtitleCue]:
    """Distribute subtitles sequentially over [0, voice_duration], snapping to speech pauses when audio is available."""
    cleaned = [line.strip() for line in subtitles if line and line.strip()]
    if not cleaned or voice_duration <= 0:
        return []

    weights: List[float] = []
    for line in cleaned:
        punct_bonus = sum(1.0 for ch in line if ch in "。、！？")
        weights.append(max(4.0, float(len(line)) + punct_bonus))

    boundaries: Optional[List[float]] = None
    if voice_audio_path is not None and voice_audio_path.is_file():
        boundaries = _compute_audio_snapped_boundaries(
            weights, voice_duration, voice_audio_path, lead_sec=lead_sec
        )

    cues: List[SubtitleCue] = []
    if boundaries is not None and len(boundaries) == len(cleaned) - 1:
        starts = [0.0] + boundaries
        ends = boundaries + [round(voice_duration, 4)]
        for line, st, en in zip(cleaned, starts, ends):
            cues.append(SubtitleCue(text=line, start_sec=round(st, 4), end_sec=round(en, 4)))
        return cues

    total_weight = sum(weights)
    cursor = 0.0
    for idx, (line, weight) in enumerate(zip(cleaned, weights)):
        seg_len = voice_duration * (weight / total_weight)
        end = voice_duration if idx == len(cleaned) - 1 else min(voice_duration, cursor + seg_len)
        cues.append(SubtitleCue(text=line, start_sec=round(cursor, 4), end_sec=round(end, 4)))
        cursor = end

    return cues


def _apply_cinematic_scrim(canvas: Image.Image) -> None:
    """Apply subtle top and bottom vertical dark gradients for crisp text legibility."""
    w, h = canvas.size
    overlay = np.zeros((h, w, 4), dtype=np.uint8)

    top_h = 420
    top_alpha = np.linspace(130, 0, top_h, dtype=np.float32).astype(np.uint8)
    overlay[:top_h, :, 3] = top_alpha[:, None]

    bot_h = 460
    bot_alpha = np.linspace(0, 155, bot_h, dtype=np.float32).astype(np.uint8)
    overlay[h - bot_h :, :, 3] = bot_alpha[:, None]

    scrim_img = Image.fromarray(overlay)
    canvas.alpha_composite(scrim_img)


def _split_japanese_two_lines(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    draw: ImageDraw.ImageDraw,
    *,
    stroke_width: int = 10,
    prefer_two_lines: bool = False,
) -> List[str]:
    """Split Japanese headline or subtitle into 1-2 balanced lines."""
    cleaned = text.strip()
    bbox = draw.textbbox((0, 0), cleaned, font=font, stroke_width=stroke_width)
    single_w = bbox[2] - bbox[0]
    if single_w <= max_width and (not prefer_two_lines or len(cleaned) <= 10):
        return [cleaned]

    mid = len(cleaned) // 2
    best_split = mid
    best_dist = 999
    # Prefer splitting cleanly right after Japanese particles/punctuation near the middle
    for idx, ch in enumerate(cleaned):
        if 3 <= idx <= len(cleaned) - 4 and ch in ("の", "で", "に", "を", "は", "が", "、", "：", "・", " "):
            dist = abs((idx + 1) - mid)
            if dist < best_dist:
                best_dist = dist
                best_split = idx + 1

    line1 = cleaned[:best_split].strip()
    line2 = cleaned[best_split:].strip()
    return [l for l in (line1, line2) if l]


def _draw_hero_title(
    canvas: Image.Image,
    title: str,
    font_path: Path,
    *,
    top_y: int = HERO_TITLE_TOP_Y,
    max_width: int = HERO_TITLE_MAX_WIDTH,
) -> None:
    """Draw concept-art style big bold white Japanese hero title with thick black outline."""
    cleaned = title.replace("#Shorts", "").replace("#shorts", "").strip()
    if not cleaned:
        return

    draw = ImageDraw.Draw(canvas, "RGBA")
    font_size = HERO_TITLE_FONT_SIZE
    stroke_w = 13

    # Dynamically shrink slightly if needed so 2 lines always stay inside max_width
    font = ImageFont.truetype(str(font_path), font_size)
    lines = _split_japanese_two_lines(
        cleaned, font, max_width, draw, stroke_width=stroke_w, prefer_two_lines=True
    )
    while font_size > 52:
        widths = [draw.textbbox((0, 0), l, font=font, stroke_width=stroke_w)[2] for l in lines]
        if max(widths) <= max_width:
            break
        font_size -= 4
        stroke_w = max(9, int(font_size * 0.16))
        font = ImageFont.truetype(str(font_path), font_size)
        lines = _split_japanese_two_lines(
            cleaned, font, max_width, draw, stroke_width=stroke_w, prefer_two_lines=True
        )

    line_gap = 18
    cur_y = top_y
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_w)
        lw = bbox[2] - bbox[0]
        lh = bbox[3] - bbox[1]
        tx = (canvas.width - lw) // 2 - bbox[0]
        ty = cur_y - bbox[1]

        # Soft offset drop shadow behind outline
        draw.text(
            (tx, ty + 8),
            line,
            font=font,
            fill=(0, 0, 0, 150),
            stroke_width=stroke_w + 2,
            stroke_fill=(0, 0, 0, 150),
        )
        # Main crisp white fill + thick black outline
        draw.text(
            (tx, ty),
            line,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=stroke_w,
            stroke_fill=(12, 12, 14, 255),
        )
        cur_y += lh + line_gap


def _draw_observation_hud(
    canvas: Image.Image,
    notes: Sequence[str],
    *,
    header_font: ImageFont.FreeTypeFont,
    item_font: ImageFont.FreeTypeFont,
    origin_x: int = HUD_X,
    origin_y: int = HUD_Y,
) -> None:
    """Draw sleek minimalist scientific `Observations:` HUD callout with leader line."""
    cleaned = [n.strip().lstrip("-・").strip() for n in notes if n and n.strip()][:4]
    if not cleaned:
        return

    draw = ImageDraw.Draw(canvas, "RGBA")
    header_text = "Observations:"
    bullet_lines = [f"- {item}" for item in cleaned]

    # Measure text block
    header_bb = draw.textbbox((0, 0), header_text, font=header_font)
    item_bbs = [draw.textbbox((0, 0), line, font=item_font) for line in bullet_lines]

    max_w = max([header_bb[2] - header_bb[0]] + [bb[2] - bb[0] for bb in item_bbs])
    row_h = max(bb[3] - bb[1] for bb in item_bbs) + 12
    header_h = (header_bb[3] - header_bb[1]) + 14
    total_h = header_h + row_h * len(bullet_lines)

    # Keep inside right margin
    box_pad_x, box_pad_y = 22, 16
    box_w = min(540, max_w + box_pad_x * 2)
    box_x0 = min(origin_x, canvas.width - box_w - 36)
    box_y0 = origin_y

    # Subtle translucent glass scrim behind HUD so white technical text is crisp on any photo
    draw.rounded_rectangle(
        (box_x0, box_y0, box_x0 + box_w, box_y0 + total_h + box_pad_y * 2),
        radius=16,
        fill=(14, 18, 24, 128),
        outline=(255, 255, 255, 95),
        width=2,
    )

    # Sleek thin scientific leader line pointing down-left toward the main subject
    anchor_x = box_x0
    anchor_y = box_y0 + 28
    draw.line(
        [(anchor_x, anchor_y), (anchor_x - 36, anchor_y), (anchor_x - 66, anchor_y + 38)],
        fill=(255, 255, 255, 215),
        width=2,
    )
    draw.ellipse(
        (anchor_x - 71, anchor_y + 33, anchor_x - 61, anchor_y + 43),
        fill=(255, 255, 255, 235),
    )

    cur_y = box_y0 + box_pad_y
    tx = box_x0 + box_pad_x
    draw.text((tx + 1, cur_y + 2), header_text, font=header_font, fill=(0, 0, 0, 150))
    draw.text((tx, cur_y), header_text, font=header_font, fill=(235, 245, 255, 250))
    cur_y += header_h

    for line in bullet_lines:
        draw.text((tx + 1, cur_y + 2), line, font=item_font, fill=(0, 0, 0, 150))
        draw.text((tx, cur_y), line, font=item_font, fill=(250, 252, 255, 240))
        cur_y += row_h


_HANGUL_RUN_RE = re.compile(r"([가-힣ㄱ-ㅎㅏ-ㅣ]+)")


def _split_script_runs(text: str) -> List[Tuple[str, bool]]:
    """Split text into contiguous (segment, is_hangul) runs for seamless mixed JP+KR rendering."""
    runs: List[Tuple[str, bool]] = []
    for part in _HANGUL_RUN_RE.split(text):
        if not part:
            continue
        runs.append((part, bool(_HANGUL_RUN_RE.fullmatch(part))))
    return runs


def _measure_mixed_line(
    draw: ImageDraw.ImageDraw,
    line: str,
    jp_font: ImageFont.FreeTypeFont,
    kr_font: Optional[ImageFont.FreeTypeFont],
    *,
    stroke_width: int,
) -> Tuple[int, int, int]:
    """Return (total_width, top_y, bottom_y) for a mixed JP/KR line using exact per-run fonts."""
    if kr_font is None or not _HANGUL_RUN_RE.search(line):
        bb = draw.textbbox((0, 0), line, font=jp_font, stroke_width=stroke_width)
        return bb[2] - bb[0], bb[1], bb[3]

    total_w = 0.0
    min_top = 10**6
    max_bot = -10**6
    for seg, is_kr in _split_script_runs(line):
        f = kr_font if is_kr else jp_font
        bb = draw.textbbox((0, 0), seg, font=f, stroke_width=stroke_width)
        total_w += float(f.getlength(seg))
        min_top = min(min_top, bb[1])
        max_bot = max(max_bot, bb[3])
    if min_top > max_bot:
        return 0, 0, 0
    return int(round(total_w)) + stroke_width * 2, min_top, max_bot


def _draw_mixed_line_outlined(
    draw: ImageDraw.ImageDraw,
    x_start: int,
    y_origin: int,
    line: str,
    jp_font: ImageFont.FreeTypeFont,
    kr_font: Optional[ImageFont.FreeTypeFont],
    *,
    stroke_width: int,
    fill_rgba: Tuple[int, int, int, int] = (255, 255, 255, 255),
) -> None:
    """Draw a bold outlined line with drop shadow, switching to `kr_font` for Hangul runs."""
    if kr_font is None or not _HANGUL_RUN_RE.search(line):
        draw.text(
            (x_start, y_origin + 6),
            line,
            font=jp_font,
            fill=(0, 0, 0, 160),
            stroke_width=stroke_width + 2,
            stroke_fill=(0, 0, 0, 160),
        )
        draw.text(
            (x_start, y_origin),
            line,
            font=jp_font,
            fill=fill_rgba,
            stroke_width=stroke_width,
            stroke_fill=(14, 14, 16, 255),
        )
        return

    runs = _split_script_runs(line)
    # Match visual vertical centering of Hangul font against JP font
    jp_ascent = jp_font.getmetrics()[0]
    kr_ascent = kr_font.getmetrics()[0]
    kr_y_offset = int(round((jp_ascent - kr_ascent) * 0.5))

    # Pass 1: Drop shadow across all runs
    cur_x = float(x_start)
    for seg, is_kr in runs:
        f = kr_font if is_kr else jp_font
        dy = kr_y_offset if is_kr else 0
        draw.text(
            (int(round(cur_x)), y_origin + dy + 6),
            seg,
            font=f,
            fill=(0, 0, 0, 160),
            stroke_width=stroke_width + 2,
            stroke_fill=(0, 0, 0, 160),
        )
        cur_x += float(f.getlength(seg))

    # Pass 2: Crisp bold text with dark outline across all runs
    cur_x = float(x_start)
    for seg, is_kr in runs:
        f = kr_font if is_kr else jp_font
        dy = kr_y_offset if is_kr else 0
        draw.text(
            (int(round(cur_x)), y_origin + dy),
            seg,
            font=f,
            fill=fill_rgba,
            stroke_width=stroke_width,
            stroke_fill=(14, 14, 16, 255),
        )
        cur_x += float(f.getlength(seg))


def _draw_subtitle_telop(
    canvas: Image.Image,
    text: str,
    font: ImageFont.FreeTypeFont,
    *,
    kr_font: Optional[ImageFont.FreeTypeFont] = None,
    center_y: int = SUBTITLE_CENTER_Y,
    max_width: int = SUBTITLE_MAX_WIDTH,
    is_hook: bool = False,
) -> None:
    """Draw concept-art matching bold Japanese/mixed subtitle (golden yellow highlight on the 0-2s hook)."""
    if not text.strip():
        return
    draw = ImageDraw.Draw(canvas, "RGBA")
    stroke_w = 10
    lines = _split_japanese_two_lines(text.strip(), font, max_width - 40, draw, stroke_width=stroke_w)

    line_spacing = 14
    metrics = [_measure_mixed_line(draw, line, font, kr_font, stroke_width=stroke_w) for line in lines]
    line_widths = [m[0] for m in metrics]
    line_heights = [m[2] - m[1] for m in metrics]

    total_h = sum(line_heights) + line_spacing * max(0, len(lines) - 1)
    cur_y = center_y - total_h // 2
    fill_color = (255, 224, 70, 255) if is_hook else (255, 255, 255, 255)

    for line, (_, top_y, _), lw, lh in zip(lines, metrics, line_widths, line_heights):
        tx = (canvas.width - lw) // 2 + (stroke_w if (kr_font is not None and _HANGUL_RUN_RE.search(line)) else 0)
        ty = cur_y - top_y
        _draw_mixed_line_outlined(draw, tx, ty, line, font, kr_font, stroke_width=stroke_w, fill_rgba=fill_color)
        cur_y += lh + line_spacing


def _draw_korean_lesson_card(
    canvas: Image.Image,
    expression: KoreanExpression,
    *,
    kr_font: ImageFont.FreeTypeFont,
    jp_reading_font: ImageFont.FreeTypeFont,
    jp_meaning_font: ImageFont.FreeTypeFont,
    badge_font: ImageFont.FreeTypeFont,
    center_y: int = LESSON_CARD_CENTER_Y,
    max_width: int = LESSON_CARD_MAX_WIDTH,
) -> None:
    """Draw frosted dark-glass '今日の韓国語 +1 LEVEL' vocabulary card in the lower zone."""
    draw = ImageDraw.Draw(canvas, "RGBA")

    badge_text = "今日の韓国語"
    hangul_text = expression.hangul
    reading_text = f"（{expression.reading_ja}）"
    meaning_text = expression.meaning_ja

    badge_bb = draw.textbbox((0, 0), badge_text, font=badge_font)
    hangul_bb = draw.textbbox((0, 0), hangul_text, font=kr_font)
    reading_bb = draw.textbbox((0, 0), reading_text, font=jp_reading_font)
    meaning_bb = draw.textbbox((0, 0), meaning_text, font=jp_meaning_font)

    badge_w, badge_h = badge_bb[2] - badge_bb[0], badge_bb[3] - badge_bb[1]
    hangul_w, hangul_h = hangul_bb[2] - hangul_bb[0], hangul_bb[3] - hangul_bb[1]
    reading_w, reading_h = reading_bb[2] - reading_bb[0], reading_bb[3] - reading_bb[1]
    meaning_w, meaning_h = meaning_bb[2] - meaning_bb[0], meaning_bb[3] - meaning_bb[1]

    content_w = max(badge_w + 40, hangul_w, reading_w, meaning_w)
    pad_x, pad_y = 46, 26
    gap_1, gap_2, gap_3 = 18, 10, 14
    badge_pill_h = badge_h + 16

    box_w = min(max_width, max(540, content_w + pad_x * 2))
    box_h = pad_y * 2 + badge_pill_h + gap_1 + hangul_h + gap_2 + reading_h + gap_3 + meaning_h
    x0 = (canvas.width - box_w) // 2
    y0 = center_y - box_h // 2

    # Soft drop shadow
    draw.rounded_rectangle(
        (x0 + 5, y0 + 8, x0 + box_w + 5, y0 + box_h + 8),
        radius=30,
        fill=(0, 0, 0, 105),
    )
    # Frosted dark-glass card with warm golden border
    draw.rounded_rectangle(
        (x0, y0, x0 + box_w, y0 + box_h),
        radius=30,
        fill=(18, 22, 28, 222),
        outline=(248, 204, 62, 245),
        width=4,
    )

    cur_y = y0 + pad_y
    pill_w = badge_w + 40
    pill_x0 = (canvas.width - pill_w) // 2
    draw.rounded_rectangle(
        (pill_x0, cur_y, pill_x0 + pill_w, cur_y + badge_pill_h),
        radius=badge_pill_h // 2,
        fill=(248, 204, 62, 255),
    )
    draw.text(
        ((canvas.width - badge_w) // 2 - badge_bb[0], cur_y + 8 - badge_bb[1]),
        badge_text,
        font=badge_font,
        fill=(22, 20, 14, 255),
    )
    cur_y += badge_pill_h + gap_1

    draw.text(
        ((canvas.width - hangul_w) // 2 - hangul_bb[0], cur_y - hangul_bb[1]),
        hangul_text,
        font=kr_font,
        fill=(255, 255, 255, 255),
    )
    cur_y += hangul_h + gap_2

    draw.text(
        ((canvas.width - reading_w) // 2 - reading_bb[0], cur_y - reading_bb[1]),
        reading_text,
        font=jp_reading_font,
        fill=(250, 218, 108, 255),
    )
    cur_y += reading_h + gap_3

    draw.text(
        ((canvas.width - meaning_w) // 2 - meaning_bb[0], cur_y - meaning_bb[1]),
        meaning_text,
        font=jp_meaning_font,
        fill=(240, 244, 248, 255),
    )


def _draw_sparkle_star(
    draw: ImageDraw.ImageDraw, cx: int, cy: int, radius: int, color: Tuple[int, int, int, int]
) -> None:
    """Draw a crisp 4-point golden sparkle star matching concept art."""
    inner = max(2, int(radius * 0.28))
    points = [
        (cx, cy - radius),
        (cx + inner, cy - inner),
        (cx + radius, cy),
        (cx + inner, cy + inner),
        (cx, cy + radius),
        (cx - inner, cy + inner),
        (cx - radius, cy),
        (cx - inner, cy - inner),
    ]
    draw.polygon(points, fill=color)


def _paste_character_bottom_right(
    canvas: Image.Image,
    sprite: Image.Image,
    *,
    scale: float = 1.0,
    with_levelup_glow: bool = False,
) -> None:
    """Composite mascot into mid-lower-right with realistic ground shadow & optional +1 LEVEL glow."""
    target_w = max(1, int(round(sprite.width * scale)))
    target_h = max(1, int(round(sprite.height * scale)))
    scaled = (
        sprite
        if (target_w == sprite.width and target_h == sprite.height)
        else sprite.resize((target_w, target_h), Image.Resampling.LANCZOS)
    )

    anchor_cx = canvas.width - CHAR_MARGIN_RIGHT - sprite.width // 2
    anchor_bottom = CHAR_BOTTOM_Y
    paste_x = anchor_cx - target_w // 2
    paste_y = anchor_bottom - target_h

    # Subtle realistic elliptical ground shadow beneath the character's feet
    shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer, "RGBA")
    shadow_rx = int(target_w * 0.28)
    shadow_ry = 16
    sdraw.ellipse(
        (
            anchor_cx - shadow_rx,
            anchor_bottom - shadow_ry - 6,
            anchor_cx + shadow_rx,
            anchor_bottom + shadow_ry - 6,
        ),
        fill=(0, 0, 0, 115),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=10))
    canvas.alpha_composite(shadow_layer)

    # Golden halo + sparkles behind the +1 LEVEL badge during final 1.5s ending
    if with_levelup_glow:
        glow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glow_layer, "RGBA")
        glow_cy = paste_y + int(target_h * 0.14)
        gdraw.ellipse(
            (anchor_cx - 170, glow_cy - 55, anchor_cx + 170, glow_cy + 55),
            fill=(255, 212, 72, 130),
        )
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=28))
        canvas.alpha_composite(glow_layer)

    canvas.alpha_composite(scaled, dest=(paste_x, paste_y))

    if with_levelup_glow:
        spark_draw = ImageDraw.Draw(canvas, "RGBA")
        glow_cy = paste_y + int(target_h * 0.14)
        _draw_sparkle_star(spark_draw, anchor_cx + 152, glow_cy - 22, 20, (255, 238, 150, 245))
        _draw_sparkle_star(spark_draw, anchor_cx - 148, glow_cy + 8, 14, (255, 230, 120, 230))
        _draw_sparkle_star(spark_draw, anchor_cx + 170, glow_cy + 26, 10, (255, 245, 190, 220))


@dataclass(frozen=True)
class _CharMotionState:
    """Per-frame squishy procedural motion parameters for the marshmallow mascot."""

    scale_x: float = 1.0
    scale_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0  # Negative lifts character upward
    angle_deg: float = 0.0
    sparkle_phase: float = 0.0


def _narration_motion_state(t: float, voice_env: float) -> _CharMotionState:
    """Compute organic breathing + voice-driven squishy bounce & gentle expressive tilt."""
    # Continuous calm idle breathing (volume-preserving squash & stretch)
    breath = math.sin(2.0 * math.pi * 0.48 * t)
    # Expressive speech cadence wave modulated by actual voice RMS envelope
    talk_pulse = abs(math.sin(2.0 * math.pi * 2.6 * t))
    talk_bounce = voice_env * (5.5 + 7.5 * talk_pulse)

    scale_y = 1.0 + 0.015 * breath + 0.036 * voice_env * (0.4 + 0.6 * talk_pulse)
    scale_x = 1.0 - 0.011 * breath - 0.022 * voice_env * (0.4 + 0.6 * talk_pulse)
    angle_deg = math.sin(2.0 * math.pi * 0.95 * t) * (1.1 + 2.9 * voice_env)
    offset_x = math.sin(2.0 * math.pi * 0.55 * t) * (2.0 + 4.5 * voice_env)
    offset_y = -talk_bounce

    return _CharMotionState(
        scale_x=scale_x,
        scale_y=scale_y,
        offset_x=offset_x,
        offset_y=offset_y,
        angle_deg=angle_deg,
    )


def _levelup_motion_state(elapsed_sec: float) -> _CharMotionState:
    """Springy jump + squishy landing + cheerful celebratory wiggle for the 1.5s +1 LEVEL ending."""
    t = max(0.0, elapsed_sec)
    if t < 0.28:
        # Upward jump arc with slight vertical stretch
        p = t / 0.28
        arc = math.sin(math.pi * p)
        offset_y = -38.0 * arc
        scale_y = 1.0 + 0.08 * arc
        scale_x = 1.0 - 0.05 * arc
        angle_deg = 4.0 * math.sin(math.pi * p)
    elif t < 0.52:
        # Soft marshmallow landing squash & elastic rebound
        p = (t - 0.28) / 0.24
        damp = math.exp(-3.5 * p) * math.sin(2.0 * math.pi * p)
        offset_y = 0.0
        scale_y = 1.0 - 0.085 * damp
        scale_x = 1.0 + 0.075 * damp
        angle_deg = -2.5 * damp
    else:
        # Cheerful gentle celebratory bounce & rocking wiggle
        t2 = t - 0.52
        hop = abs(math.sin(2.0 * math.pi * 1.45 * t2))
        offset_y = -11.0 * hop
        scale_y = 1.0 + 0.032 * hop
        scale_x = 1.0 - 0.022 * hop
        angle_deg = 3.2 * math.sin(2.0 * math.pi * 1.45 * t2)

    return _CharMotionState(
        scale_x=scale_x,
        scale_y=scale_y,
        offset_x=0.0,
        offset_y=offset_y,
        angle_deg=angle_deg,
        sparkle_phase=t * 2.0 * math.pi * 2.2,
    )


def _composite_animated_character_roi(
    frame_rgb: np.ndarray,
    sprite: Image.Image,
    motion: _CharMotionState,
    *,
    with_levelup_glow: bool = False,
) -> np.ndarray:
    """Render smoothly transformed squishy marshmallow + reactive ground shadow directly into ROI."""
    h, w = frame_rgb.shape[:2]
    anchor_cx = w - CHAR_MARGIN_RIGHT - sprite.width // 2
    anchor_bottom = CHAR_BOTTOM_Y

    # Compact ROI covering character, jump headroom, glow, and ground shadow
    roi_w, roi_h = 560, 580
    roi_x0 = max(0, min(w - roi_w, anchor_cx - roi_w // 2))
    roi_y0 = max(0, min(h - roi_h, anchor_bottom - roi_h + 64))
    roi_x1 = min(w, roi_x0 + roi_w)
    roi_y1 = min(h, roi_y0 + roi_h)

    local_cx = int(round(anchor_cx - roi_x0 + motion.offset_x))
    local_bottom = int(round(anchor_bottom - roi_y0))

    patch = Image.new("RGBA", (roi_x1 - roi_x0, roi_y1 - roi_y0), (0, 0, 0, 0))

    # 1. Reactive elliptical ground shadow (shrinks & softens slightly as mascot bounces higher)
    lift = max(0.0, -motion.offset_y)
    shadow_factor = max(0.68, 1.0 - lift / 130.0)
    shadow_layer = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer, "RGBA")
    shadow_rx = int(sprite.width * 0.28 * shadow_factor)
    shadow_ry = max(8, int(16 * shadow_factor))
    shadow_alpha = int(115 * shadow_factor)
    sdraw.ellipse(
        (
            local_cx - shadow_rx,
            local_bottom - shadow_ry - 6,
            local_cx + shadow_rx,
            local_bottom + shadow_ry - 6,
        ),
        fill=(0, 0, 0, shadow_alpha),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=9))
    patch.alpha_composite(shadow_layer)

    # 2. Squishy squash-and-stretch + smooth gentle rotation around feet anchor
    target_w = max(1, int(round(sprite.width * motion.scale_x)))
    target_h = max(1, int(round(sprite.height * motion.scale_y)))
    transformed = sprite.resize((target_w, target_h), Image.Resampling.BILINEAR)
    if abs(motion.angle_deg) >= 0.15:
        transformed = transformed.rotate(
            motion.angle_deg,
            resample=Image.Resampling.BICUBIC,
            expand=True,
        )

    paste_x = local_cx - transformed.width // 2
    paste_y = int(round(local_bottom + motion.offset_y - transformed.height))

    # 3. Pulsing golden halo behind +1 LEVEL during ending
    if with_levelup_glow:
        pulse = 0.85 + 0.15 * math.sin(motion.sparkle_phase)
        glow_layer = Image.new("RGBA", patch.size, (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glow_layer, "RGBA")
        glow_cy = paste_y + int(transformed.height * 0.14)
        rx = int(165 * pulse)
        ry = int(54 * pulse)
        gdraw.ellipse(
            (local_cx - rx, glow_cy - ry, local_cx + rx, glow_cy + ry),
            fill=(255, 212, 72, int(130 * pulse)),
        )
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=24))
        patch.alpha_composite(glow_layer)

    patch.alpha_composite(transformed, dest=(paste_x, paste_y))

    # 4. Twinkling 4-point golden sparkles around +1 LEVEL
    if with_levelup_glow:
        spark_draw = ImageDraw.Draw(patch, "RGBA")
        glow_cy = paste_y + int(transformed.height * 0.14)
        p1 = 0.72 + 0.35 * abs(math.sin(motion.sparkle_phase))
        p2 = 0.72 + 0.35 * abs(math.sin(motion.sparkle_phase + 1.4))
        p3 = 0.72 + 0.35 * abs(math.sin(motion.sparkle_phase + 2.7))
        _draw_sparkle_star(
            spark_draw, local_cx + 150, glow_cy - 22, max(6, int(20 * p1)), (255, 238, 150, 245)
        )
        _draw_sparkle_star(
            spark_draw, local_cx - 146, glow_cy + 8, max(5, int(14 * p2)), (255, 230, 120, 230)
        )
        _draw_sparkle_star(
            spark_draw, local_cx + 168, glow_cy + 26, max(4, int(11 * p3)), (255, 245, 190, 220)
        )

    # Alpha-composite ONLY the ROI patch onto frame_rgb (fast!)
    out = frame_rgb.copy()
    patch_ov = _prepare_overlay(patch)
    out[roi_y0:roi_y1, roi_x0:roi_x1] = _composite_overlay(
        out[roi_y0:roi_y1, roi_x0:roi_x1], patch_ov
    )
    return out


def _composite_levelup_badge_roi(
    frame_rgb: np.ndarray,
    elapsed_sec: float,
    font_path: Path,
    *,
    center_y: int = 545,
) -> np.ndarray:
    """Render an RPG-anime style glowing golden '+1' floating pop-up above the marshmallow character."""
    h, w = frame_rgb.shape[:2]
    roi_w, roi_h = 460, 290
    roi_x0 = max(0, (w - roi_w) // 2)
    roi_y0 = max(0, center_y - roi_h // 2)
    roi_x1 = min(w, roi_x0 + roi_w)
    roi_y1 = min(h, roi_y0 + roi_h)

    t = max(0.0, elapsed_sec)
    if t < 0.20:
        p = t / 0.20
        scale = 0.45 + 0.73 * (1.0 - (1.0 - p) ** 3)
        dy = 22.0 * (1.0 - p)
    elif t < 0.36:
        p = (t - 0.20) / 0.16
        scale = 1.18 - 0.18 * p
        dy = -8.0 * p
    else:
        t2 = t - 0.36
        scale = 1.0 + 0.04 * math.sin(2.0 * math.pi * 2.0 * t2)
        # Gentle RPG stat-gain upward float + subtle hover
        dy = -8.0 - min(34.0, t2 * 18.0) - 4.0 * math.sin(2.0 * math.pi * 1.6 * t2)

    phase = t * 2.0 * math.pi * 2.5
    pulse = 0.85 + 0.15 * math.sin(phase)

    patch = Image.new("RGBA", (roi_x1 - roi_x0, roi_y1 - roi_y0), (0, 0, 0, 0))
    cx = patch.width // 2
    cy = int(round(patch.height // 2 + dy))

    # Warm golden RPG aura glow behind '+1'
    glow = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow, "RGBA")
    rx, ry = int(128 * pulse), int(92 * pulse)
    gdraw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(255, 214, 68, int(165 * pulse)))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=28))
    patch.alpha_composite(glow)

    # Bold golden "+1" with crisp dark outline
    font_size = max(36, int(round(126 * scale)))
    stroke_w = max(8, int(round(15 * scale)))
    font = ImageFont.truetype(str(font_path), font_size)
    draw = ImageDraw.Draw(patch, "RGBA")
    label = "+1"
    bb = draw.textbbox((0, 0), label, font=font, stroke_width=stroke_w)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    tx = cx - tw // 2 - bb[0]
    ty = cy - th // 2 - bb[1]

    draw.text(
        (tx, ty + 7),
        label,
        font=font,
        fill=(0, 0, 0, 175),
        stroke_width=stroke_w + 2,
        stroke_fill=(0, 0, 0, 175),
    )
    draw.text(
        (tx, ty),
        label,
        font=font,
        fill=(255, 218, 64, 255),
        stroke_width=stroke_w,
        stroke_fill=(24, 18, 10, 255),
    )

    # Twinkling 4-point golden sparkles orbiting '+1'
    p1 = 0.72 + 0.35 * abs(math.sin(phase))
    p2 = 0.72 + 0.35 * abs(math.sin(phase + 1.2))
    p3 = 0.72 + 0.35 * abs(math.sin(phase + 2.4))
    p4 = 0.72 + 0.35 * abs(math.sin(phase + 3.6))
    _draw_sparkle_star(draw, cx + tw // 2 + 34, cy - 36, max(7, int(24 * p1)), (255, 242, 165, 250))
    _draw_sparkle_star(draw, cx - tw // 2 - 34, cy - 18, max(6, int(20 * p2)), (255, 232, 130, 240))
    _draw_sparkle_star(draw, cx + tw // 2 + 22, cy + 38, max(5, int(15 * p3)), (255, 248, 200, 235))
    _draw_sparkle_star(draw, cx - tw // 2 - 20, cy + 34, max(5, int(14 * p4)), (255, 236, 150, 230))

    out = frame_rgb.copy()
    patch_ov = _prepare_overlay(patch)
    out[roi_y0:roi_y1, roi_x0:roi_x1] = _composite_overlay(
        out[roi_y0:roi_y1, roi_x0:roi_x1], patch_ov
    )
    return out


def _load_character_sprite(path: Path, display_size: int = CHAR_DISPLAY_SIZE) -> Image.Image:
    if not path.is_file():
        raise FileNotFoundError(f"Character sprite PNG not found: {path}")
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        if rgba.size != (display_size, display_size):
            rgba = rgba.resize((display_size, display_size), Image.Resampling.LANCZOS)
        return rgba.copy()


def _prepare_background_rgba(bg_path: Path, target_size: Tuple[int, int]) -> Image.Image:
    if not bg_path.is_file():
        raise FileNotFoundError(f"Background image not found: {bg_path}")
    with Image.open(bg_path) as img:
        rgb = img.convert("RGB")
        if rgb.size != target_size:
            rgb = ImageOps.fit(rgb, size=target_size, method=Image.Resampling.LANCZOS)
        return rgb.convert("RGBA")


@dataclass(frozen=True)
class _CachedOverlay:
    """Premultiplied RGBA overlay layer for fast vectorized compositing onto live video frames."""

    fg_premult: np.ndarray  # uint16 (H, W, 3)
    inv_alpha: np.ndarray   # uint16 (H, W, 1)


def _prepare_overlay(rgba_img: Image.Image) -> _CachedOverlay:
    arr = np.array(rgba_img, dtype=np.uint16)
    alpha = arr[:, :, 3:4]
    fg_premult = (arr[:, :, :3] * alpha) // 255
    inv_alpha = 255 - alpha
    return _CachedOverlay(fg_premult=fg_premult, inv_alpha=inv_alpha)


def _composite_overlay(bg_rgb: np.ndarray, overlay: _CachedOverlay) -> np.ndarray:
    blended = ((bg_rgb.astype(np.uint16) * overlay.inv_alpha) // 255) + overlay.fg_premult
    return np.clip(blended, 0, 255).astype(np.uint8)


def _fit_frame_to_size(frame_rgb: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    tw, th = target_size
    fh, fw = frame_rgb.shape[:2]
    if fw == tw and fh == th:
        return frame_rgb
    img = Image.fromarray(frame_rgb)
    # Fast direct scale when aspect ratio is already 9:16; center-fit crop otherwise
    if abs((fw / max(1, fh)) - (tw / max(1, th))) < 0.03:
        resized = img.resize((tw, th), Image.Resampling.BILINEAR)
    else:
        resized = ImageOps.fit(img, size=(tw, th), method=Image.Resampling.BILINEAR)
    return np.array(resized, dtype=np.uint8)


def _ken_burns_frame(base_rgb: Image.Image, progress: float, max_zoom: float = 1.05) -> np.ndarray:
    """Apply subtle smooth slow-zoom motion on static fallback bg.png."""
    w, h = base_rgb.size
    zoom = 1.0 + (max_zoom - 1.0) * max(0.0, min(1.0, progress))
    crop_w = int(round(w / zoom))
    crop_h = int(round(h / zoom))
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    cropped = base_rgb.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize(
        (w, h), Image.Resampling.BILINEAR
    )
    return np.array(cropped, dtype=np.uint8)


class VideoComposer:
    """Composes `output.mp4` (1080x1920, 9:16, H.264/AAC) with live B-roll video or image background."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def compose(
        self,
        *,
        voice_audio_path: Path,
        subtitles: Sequence[str],
        bg_video_path: Optional[Path] = None,
        bg_image_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
        title: str = "韓国観察レポート",
        observation_notes: Optional[Sequence[str]] = None,
        show_observation_hud: bool = False,
        korean_expression: Optional[KoreanExpression] = None,
        korean_lesson_audio_path: Optional[Path] = None,
        levelup_audio_path: Optional[Path] = None,
        show_overlay_mascot: Optional[bool] = None,
        char_closed_path: Optional[Path] = None,
        char_open_path: Optional[Path] = None,
        char_levelup_path: Optional[Path] = None,
    ) -> VideoResult:
        """Render final 9:16 Shorts MP4 combining hero marshmallow video (or fallback still), narration, 2x Korean TTS, and 1.5s Levelup."""
        if bg_video_path is None and bg_image_path is None:
            raise ValueError("Either bg_video_path or bg_image_path must be provided.")
        if bg_video_path is not None and not bg_video_path.is_file():
            raise FileNotFoundError(f"Background video file not found: {bg_video_path}")
        if bg_video_path is None and bg_image_path is not None and not bg_image_path.is_file():
            raise FileNotFoundError(f"Background image file not found: {bg_image_path}")

        # Unified video mode hides the pasted 2D overlay mascot unless explicitly enabled (or still fallback)
        use_overlay_mascot = (
            show_overlay_mascot
            if show_overlay_mascot is not None
            else (self.settings.show_overlay_mascot or bg_video_path is None)
        )

        target_path = (output_path or (self.settings.output_dir / "output.mp4")).resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)

        levelup_path = (levelup_audio_path or self.settings.assets.levelup_audio).resolve()
        if not levelup_path.is_file():
            raise FileNotFoundError(
                f"마지막 1.5초 고정 효과음 파일이 없습니다: {levelup_path}\n"
                "`assets/audio/Levelup.mp3` 위치에 효과음 파일을 배치해 주세요."
            )

        if korean_lesson_audio_path is not None and not korean_lesson_audio_path.is_file():
            raise FileNotFoundError(f"한국어 교육 TTS 파일이 없습니다: {korean_lesson_audio_path}")

        width = self.settings.video.width
        height = self.settings.video.height
        fps = self.settings.video.fps
        levelup_sec = self.settings.video.levelup_duration_sec

        # 1. Load visual assets & fonts and build transparent base HUD overlay
        font_path = resolve_subtitle_font(self.settings.assets.subtitle_font)
        kr_font_path = resolve_korean_font(self.settings.project_root, font_path)
        subtitle_font = ImageFont.truetype(str(font_path), SUBTITLE_FONT_SIZE)
        kr_subtitle_font = ImageFont.truetype(str(kr_font_path), SUBTITLE_FONT_SIZE)
        hud_header_font = ImageFont.truetype(str(font_path), HUD_HEADER_FONT_SIZE)
        hud_item_font = ImageFont.truetype(str(font_path), HUD_ITEM_FONT_SIZE)
        kr_lesson_font = ImageFont.truetype(str(kr_font_path), 64)
        jp_reading_font = ImageFont.truetype(str(font_path), 34)
        jp_meaning_font = ImageFont.truetype(str(font_path), 38)
        lesson_badge_font = ImageFont.truetype(str(font_path), 26)

        base_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        _apply_cinematic_scrim(base_overlay)
        if title:
            _draw_hero_title(base_overlay, title, font_path)
        if show_observation_hud and observation_notes:
            _draw_observation_hud(
                base_overlay,
                observation_notes,
                header_font=hud_header_font,
                item_font=hud_item_font,
            )

        lesson_card_overlay = base_overlay.copy()
        if korean_expression is not None:
            _draw_korean_lesson_card(
                lesson_card_overlay,
                korean_expression,
                kr_font=kr_lesson_font,
                jp_reading_font=jp_reading_font,
                jp_meaning_font=jp_meaning_font,
                badge_font=lesson_badge_font,
            )

        char_closed: Optional[Image.Image] = None
        char_open: Optional[Image.Image] = None
        char_levelup: Optional[Image.Image] = None
        if use_overlay_mascot:
            char_closed = _load_character_sprite(char_closed_path or self.settings.assets.char_closed)
            char_open = _load_character_sprite(char_open_path or self.settings.assets.char_open)
            char_levelup = _load_character_sprite(char_levelup_path or self.settings.assets.char_levelup)

        # 2. Load background source (live moving B-roll MP4 OR fallback still PNG)
        bg_clip: Optional[VideoFileClip] = (
            VideoFileClip(str(bg_video_path)) if bg_video_path is not None else None
        )
        static_bg_rgb: Optional[Image.Image] = (
            _prepare_background_rgba(bg_image_path, (width, height)).convert("RGB")
            if (bg_clip is None and bg_image_path is not None)
            else None
        )

        # 3. Load audio tracks and compute exact 3-stage timeline
        voice_clip = AudioFileClip(str(voice_audio_path))
        kr_clip = AudioFileClip(str(korean_lesson_audio_path)) if korean_lesson_audio_path is not None else None
        raw_levelup_clip = AudioFileClip(str(levelup_path))
        try:
            voice_duration = float(voice_clip.duration or 0.0)
            if voice_duration <= 0.0:
                raise ValueError(f"Invalid voice audio duration ({voice_duration}s): {voice_audio_path}")

            kr_duration = float(kr_clip.duration or 0.0) if kr_clip is not None else 0.0
            levelup_start = round(voice_duration + kr_duration, 4)

            raw_lvl_dur = float(raw_levelup_clip.duration or 0.0)
            if raw_lvl_dur > 0.0:
                levelup_sec = round(min(4.5, max(self.settings.video.levelup_duration_sec, raw_lvl_dur)), 4)
            else:
                levelup_sec = self.settings.video.levelup_duration_sec

            if raw_lvl_dur > levelup_sec:
                levelup_clip = raw_levelup_clip.subclipped(0, levelup_sec)
            else:
                levelup_clip = raw_levelup_clip

            total_duration = round(levelup_start + levelup_sec, 4)

            # 4. Compute per-frame RMS lip-sync states + voice envelopes when overlay mascot is enabled
            if use_overlay_mascot:
                lip_states, voice_env = compute_lipsync_and_envelope(voice_audio_path, voice_duration, fps=fps)
                mouth_blends = compute_smooth_mouth_blends(lip_states, transition_frames=3)
                if korean_lesson_audio_path is not None and kr_duration > 0.0:
                    kr_lip_states, kr_voice_env = compute_lipsync_and_envelope(
                        korean_lesson_audio_path, kr_duration, fps=fps
                    )
                    kr_mouth_blends = compute_smooth_mouth_blends(kr_lip_states, transition_frames=3)
                else:
                    kr_lip_states, kr_voice_env, kr_mouth_blends = [], [], []
                combined_lip = lip_states + kr_lip_states
                lip_open_ratio = sum(1 for s in combined_lip if s) / max(1, len(combined_lip))
            else:
                lip_states, voice_env, mouth_blends = [], [], []
                kr_lip_states, kr_voice_env, kr_mouth_blends = [], [], []
                lip_open_ratio = 0.0

            cues = allocate_subtitle_timings(subtitles, voice_duration, voice_audio_path=voice_audio_path)
            bg_kind = f"hero_video({bg_video_path.name})" if bg_video_path else f"still_ken_burns({bg_image_path.name})"
            logger.info(
                "Timeline ready [%s | overlay_mascot=%s]: voice=%.2fs + korean_2x=%.2fs + levelup=%.2fs -> total=%.2fs | cues=%d",
                bg_kind,
                use_overlay_mascot,
                voice_duration,
                kr_duration,
                levelup_sec,
                total_duration,
                len(cues),
            )

            # 5. Pre-cache static HUD/subtitle/lesson-card overlays
            subtitle_overlay_cache: Dict[int, _CachedOverlay] = {}

            def _get_subtitle_overlay(cue_idx: int) -> _CachedOverlay:
                cached = subtitle_overlay_cache.get(cue_idx)
                if cached is not None:
                    return cached
                layer = base_overlay.copy()
                if 0 <= cue_idx < len(cues):
                    _draw_subtitle_telop(
                        layer,
                        cues[cue_idx].text,
                        subtitle_font,
                        kr_font=kr_subtitle_font,
                        is_hook=(cue_idx == 0),
                    )
                prepared = _prepare_overlay(layer)
                subtitle_overlay_cache[cue_idx] = prepared
                return prepared

            lesson_card_ov = _prepare_overlay(lesson_card_overlay)

            mouth_sprite_steps: List[Image.Image] = []
            if use_overlay_mascot and char_closed is not None and char_open is not None:
                mouth_sprite_steps = [
                    char_closed,
                    Image.blend(char_closed, char_open, 0.34),
                    Image.blend(char_closed, char_open, 0.67),
                    char_open,
                ]

            def _pick_mouth_sprite(blend_val: float) -> Image.Image:
                idx = min(3, max(0, int(round(blend_val * 3.0))))
                return mouth_sprite_steps[idx]

            def _find_cue_index(t: float) -> int:
                for idx, cue in enumerate(cues):
                    if cue.start_sec <= t < cue.end_sec:
                        return idx
                return len(cues) - 1 if cues and t < voice_duration else -1

            # Background frame sampler:
            # - Full story video (bg_dur >= 65% of total_duration): smooth linear time-fit so Act 1 -> Act 2 -> Act 3
            #   plays unbroken from start to finish without ever jumping/looping back to Act 1!
            # - Short manual B-roll clip (< 65%): seamless crossfade loop.
            # - Still image fallback: subtle Ken Burns slow-zoom.
            bg_dur = float(bg_clip.duration or 0.0) if bg_clip is not None else 0.0
            max_valid_bg_t = max(0.0, bg_dur - (2.0 / fps))
            use_story_fit = bg_clip is not None and bg_dur > 0.0 and (bg_dur >= total_duration * 0.65)
            fade_sec = min(0.6, bg_dur * 0.15) if bg_dur > 1.5 else 0.0
            loop_period = max(0.5, bg_dur - fade_sec) if bg_dur > 0.0 else 1.0

            def _get_bg_frame(t: float) -> np.ndarray:
                if bg_clip is not None and bg_dur > 0.0:
                    if use_story_fit:
                        mapped_t = min(max_valid_bg_t, max(0.0, (t / max(0.1, total_duration)) * max_valid_bg_t))
                        return _fit_frame_to_size(bg_clip.get_frame(mapped_t), (width, height))

                    if total_duration <= bg_dur or fade_sec <= 0.0:
                        safe_t = min(max(0.0, t % bg_dur), max_valid_bg_t)
                        return _fit_frame_to_size(bg_clip.get_frame(safe_t), (width, height))

                    local_t = t % loop_period
                    head_t = min(local_t, max_valid_bg_t)
                    head_frame = _fit_frame_to_size(bg_clip.get_frame(head_t), (width, height))
                    if t >= loop_period and local_t < fade_sec:
                        tail_t = min(loop_period + local_t, max_valid_bg_t)
                        tail_frame = _fit_frame_to_size(bg_clip.get_frame(tail_t), (width, height))
                        w_head = local_t / fade_sec
                        blended = (
                            head_frame.astype(np.float32) * w_head
                            + tail_frame.astype(np.float32) * (1.0 - w_head)
                        )
                        return np.clip(blended, 0, 255).astype(np.uint8)
                    return head_frame

                assert static_bg_rgb is not None
                return _ken_burns_frame(static_bg_rgb, t / max(0.1, total_duration))

            def _make_frame(t: float) -> np.ndarray:
                bg_rgb = _get_bg_frame(t)
                if t >= levelup_start:
                    base_frame = _composite_overlay(bg_rgb, lesson_card_ov)
                    if use_overlay_mascot and char_levelup is not None:
                        motion = _levelup_motion_state(t - levelup_start)
                        return _composite_animated_character_roi(
                            base_frame, char_levelup, motion, with_levelup_glow=True
                        )
                    return _composite_levelup_badge_roi(base_frame, t - levelup_start, font_path)

                if t >= voice_duration and kr_duration > 0.0:
                    base_frame = _composite_overlay(bg_rgb, lesson_card_ov)
                    if use_overlay_mascot and kr_mouth_blends:
                        kr_idx = min(len(kr_mouth_blends) - 1, max(0, int((t - voice_duration) * fps)))
                        sprite = _pick_mouth_sprite(kr_mouth_blends[kr_idx])
                        motion = _narration_motion_state(t, kr_voice_env[kr_idx])
                        return _composite_animated_character_roi(base_frame, sprite, motion)
                    return base_frame

                cue_idx = _find_cue_index(t)
                base_frame = _composite_overlay(bg_rgb, _get_subtitle_overlay(cue_idx))
                if use_overlay_mascot and mouth_blends:
                    frame_idx = min(len(mouth_blends) - 1, max(0, int(t * fps)))
                    sprite = _pick_mouth_sprite(mouth_blends[frame_idx])
                    motion = _narration_motion_state(t, voice_env[frame_idx])
                    return _composite_animated_character_roi(base_frame, sprite, motion)
                return base_frame

            # 6. Compose audio & video clips and encode H.264/AAC MP4
            audio_tracks = [voice_clip.with_start(0.0)]
            if kr_clip is not None:
                audio_tracks.append(kr_clip.with_start(voice_duration))
            audio_tracks.append(levelup_clip.with_start(levelup_start))

            # Optional subtle ambient real-world audio from bg_video if configured (> 0)
            ambient_vol = self.settings.bg_video_ambient_volume
            if bg_clip is not None and bg_clip.audio is not None and ambient_vol > 0.0:
                ambient_audio = bg_clip.audio.with_volume_scaled(ambient_vol)
                if (bg_clip.duration or 0.0) > levelup_start:
                    ambient_audio = ambient_audio.subclipped(0, levelup_start)
                audio_tracks.insert(0, ambient_audio.with_start(0.0))

            composite_audio = CompositeAudioClip(audio_tracks).with_duration(total_duration)

            video_clip = VideoClip(_make_frame, duration=total_duration).with_audio(composite_audio)
            try:
                logger.info("Encoding 9:16 MP4 (%dx%d @ %dfps) -> %s", width, height, fps, target_path)
                video_clip.write_videofile(
                    str(target_path),
                    fps=fps,
                    codec=self.settings.video.video_codec,
                    audio_codec=self.settings.video.audio_codec,
                    audio_fps=44100,
                    preset="medium",
                    threads=4,
                    ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
                    logger=None,
                )
            finally:
                video_clip.close()
                composite_audio.close()
        finally:
            if bg_clip is not None:
                bg_clip.close()
            voice_clip.close()
            if kr_clip is not None:
                kr_clip.close()
            raw_levelup_clip.close()

        return VideoResult(
            path=target_path,
            duration_sec=total_duration,
            voice_duration_sec=round(voice_duration, 3),
            korean_lesson_duration_sec=round(kr_duration, 3),
            levelup_duration_sec=levelup_sec,
            width=width,
            height=height,
            fps=fps,
            subtitle_count=len(cues),
            lip_open_ratio=round(lip_open_ratio, 3),
        )


def _cli() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run Step 4: Compose 9:16 Shorts output.mp4.")
    parser.add_argument("--bg-video", type=Path, default=None, help="Path to 9:16 live B-roll MP4 (e.g., output/bg_video.mp4).")
    parser.add_argument("--bg", type=Path, default=None, help="Fallback path to 9:16 still PNG (default: output/bg.png).")
    parser.add_argument("--voice", type=Path, default=None, help="Path to narration MP3 (default: output/voice.mp3).")
    parser.add_argument(
        "--korean-audio",
        type=Path,
        default=None,
        help="Optional path to 2x repeated Korean lesson MP3 (e.g., output/korean_lesson.mp3).",
    )
    parser.add_argument("--levelup", type=Path, default=None, help="Path to 1.5s Levelup.mp3.")
    parser.add_argument(
        "--char-dir",
        type=Path,
        default=None,
        help="Optional directory with char_closed.png/char_open.png/levelup_char.png (auto-detects output/characters).",
    )
    parser.add_argument(
        "--overlay-mascot",
        action="store_true",
        help="Force drawing the 2D overlay mascot on top of video (disabled by default for hero-video mode).",
    )
    parser.add_argument("--script-json", type=Path, default=None, help="Optional ShortsScript JSON.")
    parser.add_argument("--out", type=Path, default=None, help="Output MP4 path (default: output/output.mp4).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    settings.ensure_runtime_dirs()

    bg_video_path = args.bg_video
    bg_image_path = args.bg or (settings.output_dir / "bg.png")
    if bg_video_path is None and (settings.output_dir / "bg_video.mp4").is_file() and args.bg is None:
        bg_video_path = settings.output_dir / "bg_video.mp4"
    voice_path = args.voice or (settings.output_dir / "voice.mp3")

    show_overlay = True if args.overlay_mascot else (None if bg_video_path else True)

    # Auto-detect dynamically generated seasonal character sprites only when overlay mascot is used
    char_dir = args.char_dir or (settings.output_dir / "characters")
    dyn_closed = char_dir / "char_closed.png"
    dyn_open = char_dir / "char_open.png"
    dyn_levelup = char_dir / "levelup_char.png"
    use_dyn_chars = bool(show_overlay) and dyn_closed.is_file() and dyn_open.is_file() and dyn_levelup.is_file()
    if use_dyn_chars:
        logger.info("Using dynamic character sprites from %s", char_dir)

    title = "韓国カフェの荷物席確保ルール"
    observation_notes: List[str] = [
        "対象: カフェ席確保行動",
        "放置物: PC・バッグ・スマホ",
        "移動事例: 極めて少数",
    ]
    korean_expr: Optional[KoreanExpression] = None

    if args.script_json and args.script_json.is_file():
        payload = json.loads(args.script_json.read_text(encoding="utf-8"))
        title = payload.get("title", title)
        subtitles = payload.get("subtitles", [])
        observation_notes = payload.get("observation_notes", observation_notes)
        if payload.get("korean_expression"):
            korean_expr = KoreanExpression.model_validate(payload["korean_expression"])
    else:
        subtitles = [
            "観察記録：韓国のカフェ文化",
            "注文前に私物で席を確保",
            "PCやバッグを置いたまま注文",
            "周囲も使用中と自然に認識",
            "関連韓国語：チャリ マッタ",
            "「席を取る」という意味である",
        ]
        korean_expr = KoreanExpression(
            hangul="자리 맡다",
            reading_ja="チャリ マッタ",
            meaning_ja="席を取る・場所取りする",
        )

    composer = VideoComposer(settings)
    result = composer.compose(
        bg_video_path=bg_video_path,
        bg_image_path=None if bg_video_path else bg_image_path,
        voice_audio_path=voice_path,
        subtitles=subtitles,
        output_path=args.out,
        title=title,
        observation_notes=observation_notes,
        korean_expression=korean_expr,
        korean_lesson_audio_path=args.korean_audio,
        levelup_audio_path=args.levelup,
        show_overlay_mascot=show_overlay,
        char_closed_path=dyn_closed if use_dyn_chars else None,
        char_open_path=dyn_open if use_dyn_chars else None,
        char_levelup_path=dyn_levelup if use_dyn_chars else None,
    )
    print(
        f"Saved: {result.path} | {result.width}x{result.height} @ {result.fps}fps | "
        f"duration={result.duration_sec:.2f}s (voice={result.voice_duration_sec:.2f}s + "
        f"korean_2x={result.korean_lesson_duration_sec:.2f}s + "
        f"levelup={result.levelup_duration_sec:.2f}s) | lip_open={result.lip_open_ratio * 100:.1f}%"
    )


if __name__ == "__main__":
    _cli()
