"""Unit and integration tests for Step 4: RMS lip-sync, subtitles, and 9:16 MP4 video composer."""

from __future__ import annotations

import math
import struct
import subprocess
import wave
from pathlib import Path
from typing import List, Tuple

import imageio_ffmpeg
import numpy as np
import pytest
from moviepy import VideoFileClip
from PIL import Image

from config import Settings
from pipeline.models import KoreanExpression
from pipeline.video_composer import (
    VideoComposer,
    _levelup_motion_state,
    _narration_motion_state,
    allocate_subtitle_timings,
    compute_lipsync_states,
    compute_smooth_mouth_blends,
    resolve_subtitle_font,
)


def _write_mp3_from_segments(
    target_mp3: Path,
    segments: List[Tuple[float, float, float]],
    sample_rate: int = 24000,
) -> Path:
    """Create a real MP3 file from (duration_sec, freq_hz, amplitude_0_to_1) segments."""
    wav_path = target_mp3.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for dur, freq, amp in segments:
            n = int(round(dur * sample_rate))
            for i in range(n):
                sample = int(32767 * amp * math.sin(2.0 * math.pi * freq * i / sample_rate))
                frames.extend(struct.pack("<h", max(-32768, min(32767, sample))))
        wf.writeframes(bytes(frames))

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "128k", str(target_mp3)],
        capture_output=True,
        check=False,
    )
    wav_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to encode test MP3: {proc.stderr.decode(errors='replace')}")
    return target_mp3


def test_allocate_subtitle_timings_spans_full_voice_duration() -> None:
    subtitles = [
        "観察記録：韓国カフェ",
        "注文前に私物で席を確保する行動が広く確認されている。",
        "日常の習慣",
    ]
    cues = allocate_subtitle_timings(subtitles, voice_duration=24.0)
    assert len(cues) == 3
    assert cues[0].start_sec == 0.0
    assert cues[-1].end_sec == pytest.approx(24.0, abs=0.01)
    # Contiguous and longest line gets the longest duration
    assert cues[1].start_sec == cues[0].end_sec
    assert cues[2].start_sec == cues[1].end_sec
    dur_0 = cues[0].end_sec - cues[0].start_sec
    dur_1 = cues[1].end_sec - cues[1].start_sec
    dur_2 = cues[2].end_sec - cues[2].start_sec
    assert dur_1 > dur_0 > dur_2


def test_compute_lipsync_states_opens_on_speech_and_closes_on_silence(tmp_path: Path) -> None:
    # 0.5s silence -> 0.8s speech -> 0.5s silence -> 0.7s speech (total 2.5s)
    voice_mp3 = _write_mp3_from_segments(
        tmp_path / "speech.mp3",
        [
            (0.5, 0.0, 0.0),
            (0.8, 320.0, 0.55),
            (0.5, 0.0, 0.0),
            (0.7, 420.0, 0.60),
        ],
    )
    states = compute_lipsync_states(voice_mp3, duration_sec=2.5, fps=30)
    assert len(states) == 75

    # Check middle of first silence (frames 4..10) -> closed
    assert sum(states[4:11]) == 0
    # Check middle of first speech (frames 20..34) -> mostly open
    assert sum(states[20:35]) >= 12
    # Check middle of second silence (frames 43..50) -> closed
    assert sum(states[43:51]) <= 1
    # Check middle of second speech (frames 58..70) -> mostly open
    assert sum(states[58:71]) >= 10


def test_resolve_subtitle_font_finds_usable_japanese_font() -> None:
    settings = Settings()
    font_path = resolve_subtitle_font(settings.assets.subtitle_font)
    assert font_path.is_file()


def test_smooth_character_motion_and_mouth_blends() -> None:
    # Smooth mouth transition should ramp across 3 frames rather than snapping 0 -> 1
    blends = compute_smooth_mouth_blends([False, True, True, True, False, False], transition_frames=3)
    assert blends[0] == 0.0
    assert 0.2 < blends[1] < 0.5
    assert 0.5 < blends[2] < 0.85
    assert blends[3] == pytest.approx(1.0)
    assert blends[4] < 1.0

    # Talking should lift & bounce more energetically than quiet idle breathing
    idle = _narration_motion_state(t=0.25, voice_env=0.0)
    speaking = _narration_motion_state(t=0.25, voice_env=0.9)
    assert speaking.offset_y < idle.offset_y - 4.0
    assert abs(speaking.angle_deg) > abs(idle.angle_deg)

    # Levelup should jump upward at t=0.14s then settle into cheerful celebration
    apex = _levelup_motion_state(elapsed_sec=0.14)
    assert apex.offset_y < -25.0
    assert apex.scale_y > 1.03


def test_video_composer_renders_1080x1920_mp4_with_levelup_ending(tmp_path: Path) -> None:
    settings = Settings(output_dir=tmp_path)

    # Create clean 1080x1920 pastel background PNG
    bg_path = tmp_path / "bg.png"
    Image.new("RGB", (1080, 1920), (249, 246, 239)).save(bg_path, format="PNG")

    # 2.0s narration audio + 1.6s Korean 2x lesson audio + 1.5s Levelup chime audio
    voice_path = _write_mp3_from_segments(
        tmp_path / "voice.mp3",
        [
            (0.8, 350.0, 0.5),
            (0.4, 0.0, 0.0),
            (0.8, 420.0, 0.5),
        ],
    )
    korean_lesson_path = _write_mp3_from_segments(
        tmp_path / "korean_lesson.mp3",
        [
            (0.6, 380.0, 0.5),
            (0.4, 0.0, 0.0),
            (0.6, 380.0, 0.5),
        ],
    )
    levelup_path = _write_mp3_from_segments(
        tmp_path / "Levelup.mp3",
        [
            (0.4, 523.25, 0.45),
            (0.4, 659.25, 0.45),
            (0.7, 783.99, 0.45),
        ],
    )

    composer = VideoComposer(settings)
    result = composer.compose(
        bg_image_path=bg_path,
        voice_audio_path=voice_path,
        subtitles=["観察記録：韓国のカフェ", "関連韓国語：チャリ マッタ"],
        output_path=tmp_path / "output.mp4",
        title="韓国カフェの荷物席確保ルール",
        observation_notes=["対象: カフェ席確保", "放置物: PC・バッグ", "移動事例: 極めて少数"],
        korean_expression=KoreanExpression(
            hangul="자리 맡다",
            reading_ja="チャリ マッタ",
            meaning_ja="席を取る・場所取りする",
        ),
        korean_lesson_audio_path=korean_lesson_path,
        levelup_audio_path=levelup_path,
    )

    assert result.path.is_file()
    assert (result.width, result.height) == (1080, 1920)
    assert result.fps == 30
    assert result.subtitle_count == 2
    assert 0.2 <= result.lip_open_ratio <= 0.95
    assert result.korean_lesson_duration_sec == pytest.approx(1.6, abs=0.15)
    expected_total = result.voice_duration_sec + result.korean_lesson_duration_sec + 1.5
    assert result.duration_sec == pytest.approx(expected_total, abs=0.05)

    # Inspect actual encoded MP4 via MoviePy
    with VideoFileClip(str(result.path)) as clip:
        assert tuple(clip.size) == (1080, 1920)
        assert clip.audio is not None
        assert clip.duration == pytest.approx(expected_total, abs=0.15)

        # Sample narration (0.5s), Korean 2x lesson (voice + 0.5s), and Levelup (voice + kr + 0.6s)
        narr_frame = clip.get_frame(0.5)
        kr_frame = clip.get_frame(result.voice_duration_sec + 0.5)
        lvl_frame = clip.get_frame(result.voice_duration_sec + result.korean_lesson_duration_sec + 0.6)

        # Character sits at x=616..1036, y=1000..1420; "+1 LEVEL" golden badge + glow sits near y=995..1140
        def _count_yellow_pixels(frame: np.ndarray) -> int:
            roi = frame[990:1150, 610:1045]
            yellow = (roi[:, :, 0] > 200) & (roi[:, :, 1] > 170) & (roi[:, :, 2] < 115)
            return int(yellow.sum())

        assert _count_yellow_pixels(narr_frame) < 50
        assert _count_yellow_pixels(kr_frame) < 50
        assert _count_yellow_pixels(lvl_frame) > 500


def test_video_composer_composites_over_moving_broll_video_with_loop(tmp_path: Path) -> None:
    from moviepy import VideoClip as _VC

    settings = Settings(output_dir=tmp_path)

    # Create a 2.0s moving 720x1280 B-roll clip whose color shifts smoothly over time
    bg_video_path = tmp_path / "bg_video.mp4"

    def _moving_frame(t: float) -> np.ndarray:
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        frame[:, :, 0] = int(min(220, 40 + t * 80))
        frame[:, :, 1] = 60
        frame[:, :, 2] = int(max(30, 180 - t * 60))
        return frame

    bg_clip = _VC(_moving_frame, duration=2.0)
    try:
        bg_clip.write_videofile(str(bg_video_path), fps=15, codec="libx264", audio=False, logger=None)
    finally:
        bg_clip.close()

    voice_path = _write_mp3_from_segments(tmp_path / "voice.mp3", [(1.6, 360.0, 0.5)])
    levelup_path = _write_mp3_from_segments(tmp_path / "Levelup.mp3", [(1.5, 660.0, 0.45)])

    composer = VideoComposer(settings)
    result = composer.compose(
        bg_video_path=bg_video_path,
        voice_audio_path=voice_path,
        subtitles=["早朝の玄関で宅配便を受け取る"],
        output_path=tmp_path / "output_live.mp4",
        title="韓国の早朝配送システム",
        observation_notes=["対象: 早朝配送", "到着: 午前7時前", "受け取り: 非対面"],
        korean_expression=KoreanExpression(
            hangul="새벽 배송", reading_ja="セビョク ペソン", meaning_ja="早朝配送"
        ),
        levelup_audio_path=levelup_path,
    )

    assert result.path.is_file()
    assert (result.width, result.height) == (1080, 1920)
    with VideoFileClip(str(result.path)) as clip:
        assert tuple(clip.size) == (1080, 1920)
        # Verify moving background actually changes over time (e.g. left side at y=700, x=120)
        f_early = clip.get_frame(0.15)
        f_mid = clip.get_frame(1.10)
        f_lvl = clip.get_frame(result.voice_duration_sec + 0.6)
        assert abs(int(f_mid[700, 120, 0]) - int(f_early[700, 120, 0])) > 35
        # Unified hero-video mode renders golden "+1" RPG pop-up above the character around y=420..670 ONLY in ending
        def _count_center_gold(frame: np.ndarray) -> int:
            roi = frame[420:670, 340:740]
            gold = (roi[:, :, 0] > 210) & (roi[:, :, 1] > 175) & (roi[:, :, 2] < 110)
            return int(gold.sum())

        assert _count_center_gold(f_early) < 50
        assert _count_center_gold(f_lvl) > 1500
