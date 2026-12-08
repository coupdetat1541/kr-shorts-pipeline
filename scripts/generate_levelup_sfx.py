"""Generate the ending RPG-anime Level-Up audio (`assets/audio/Levelup.mp3`).

Combines an ascending crystalline RPG level-up chime with a sleek, modern
game-anime narrator voice announcing 「韓国攻略レベル、プラスイチ。」 via
Gemini 3.8 TTS (`gemini-3.8-flash-tts`).
"""

from __future__ import annotations

import argparse
import base64
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

import imageio_ffmpeg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_settings

DEFAULT_OUTRO_TEXT = "かんこく こうりゃく レベル、プラス イチ。"
DEFAULT_OUTRO_VOICE = "Achird"
ANIME_NARRATOR_STYLE_PROMPT = (
    "Speak in natural Japanese like a memorable, charismatic male AI game-guide voice from a trendy modern anime. "
    "Balanced mid-range tone—neither heavy/solemn nor overly goofy. "
    "Add sleek character personality, a confident slight smirk in the delivery, rhythmic crispness, "
    "and a punchy satisfying emphasis on 'プラスイチ'. "
    "Output ONLY the spoken Japanese line with no extra words."
)


def _synthesize_chime_wav(wav_path: Path, duration_sec: float = 1.6, sample_rate: int = 44100) -> Path:
    """Synthesize a crisp ascending crystalline RPG level-up chime WAV."""
    total_samples = int(round(duration_sec * sample_rate))
    buf = [0.0] * total_samples

    # Ascending C-major 9th crystalline RPG fanfare: (start_sec, dur_sec, freq_hz, gain)
    notes = [
        (0.00, 0.20, 523.25, 0.36),   # C5
        (0.09, 0.20, 659.25, 0.38),   # E5
        (0.18, 0.22, 783.99, 0.42),   # G5
        (0.28, 1.15, 1046.50, 0.48),  # C6 hero bell
        (0.28, 1.15, 1318.51, 0.24),  # E6 shimmer harmonic
        (0.28, 1.15, 1567.98, 0.16),  # G6 sparkle
        (0.36, 1.05, 2093.00, 0.10),  # C7 crystalline air
    ]

    for start_sec, dur_sec, freq, gain in notes:
        start_idx = int(round(start_sec * sample_rate))
        n_samples = int(round(dur_sec * sample_rate))
        attack = max(1, int(0.006 * sample_rate))

        for i in range(n_samples):
            idx = start_idx + i
            if idx >= total_samples:
                break
            t = i / sample_rate
            env = (i / attack) if i < attack else math.exp(-4.0 * (t / dur_sec))
            val = (
                0.70 * math.sin(2.0 * math.pi * freq * t)
                + 0.22 * math.sin(2.0 * math.pi * (freq * 2.0) * t)
                + 0.08 * math.sin(2.0 * math.pi * (freq * 3.0) * t)
            )
            buf[idx] += gain * env * val

    fade_samples = int(0.12 * sample_rate)
    for i in range(fade_samples):
        idx = total_samples - fade_samples + i
        if 0 <= idx < total_samples:
            buf[idx] *= 1.0 - (i / fade_samples)

    peak = max((abs(x) for x in buf), default=1.0)
    scale = 0.84 / max(peak, 1e-6)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for sample in buf:
            pcm = int(max(-32768, min(32767, round(sample * scale * 32767))))
            frames.extend(struct.pack("<h", pcm))
        wf.writeframes(bytes(frames))
    return wav_path


def _generate_anime_narrator_mp3(
    mp3_path: Path,
    *,
    text: str = DEFAULT_OUTRO_TEXT,
    voice: str = DEFAULT_OUTRO_VOICE,
) -> Path:
    """Generate the sleek game-anime level-up narrator voice via TTSGenerator (Gemini 3.8 TTS)."""
    from pipeline.tts_generator import TTSGenerator

    settings = load_settings()
    settings.validate_gemini_key()
    tts = TTSGenerator(settings)
    tts._synthesize_gemini(
        text,
        mp3_path,
        voice=voice,
        style=ANIME_NARRATOR_STYLE_PROMPT,
    )
    return mp3_path


def generate_levelup_mp3(
    target_path: Path,
    *,
    with_voice: bool = True,
    voice: str = DEFAULT_OUTRO_VOICE,
    text: str = DEFAULT_OUTRO_TEXT,
    voice_delay_ms: int = 240,
    duration_sec: float = 1.6,
    sample_rate: int = 44100,
) -> Path:
    """Create `Levelup.mp3` (chime + sleek RPG-anime narrator announcement, or chime-only)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    chime_wav = target_path.with_suffix(".chime.tmp.wav")
    voice_mp3 = target_path.with_suffix(".voice.tmp.mp3")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    try:
        _synthesize_chime_wav(chime_wav, duration_sec=duration_sec, sample_rate=sample_rate)

        if not with_voice:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(chime_wav),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(target_path),
            ]
        else:
            _generate_anime_narrator_mp3(voice_mp3, text=text, voice=voice)
            # Trim dead silence around TTS, delay slightly so the RPG chime sparkles first,
            # duck chime cleanly underneath the narrator, and polish with crisp loudness & fade.
            filter_complex = (
                "[0:a]aformat=sample_rates=44100:channel_layouts=mono,volume=0.45[sfx];"
                "[1:a]aformat=sample_rates=44100:channel_layouts=mono,"
                "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-42dB,"
                "areverse,"
                "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-42dB,"
                "areverse,"
                f"adelay={voice_delay_ms}|{voice_delay_ms},"
                "apad=pad_dur=0.22,"
                "volume=1.18[vox];"
                "[sfx][vox]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
                "alimiter=limit=0.92[out]"
            )
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(chime_wav),
                "-i",
                str(voice_mp3),
                "-filter_complex",
                filter_complex,
                "-map",
                "[out]",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(target_path),
            ]

        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')}")
    finally:
        chime_wav.unlink(missing_ok=True)
        voice_mp3.unlink(missing_ok=True)

    return target_path


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Generate assets/audio/Levelup.mp3 with anime narrator + chime.")
    parser.add_argument(
        "--voice",
        default=DEFAULT_OUTRO_VOICE,
        help="Gemini TTS voice name (e.g., Iapetus, Schedar, Sadaltager, Alnilam).",
    )
    parser.add_argument("--text", default=DEFAULT_OUTRO_TEXT, help="Spoken Japanese outro line.")
    parser.add_argument("--sfx-only", action="store_true", help="Generate chime only without voice.")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "assets" / "audio" / "Levelup.mp3",
        help="Output MP3 path.",
    )
    args = parser.parse_args()

    out = generate_levelup_mp3(
        args.out,
        with_voice=not args.sfx_only,
        voice=args.voice,
        text=args.text,
    )
    from moviepy import AudioFileClip

    with AudioFileClip(str(out)) as clip:
        dur = float(clip.duration or 0.0)
    print(f"Generated: {out} (duration={dur:.2f}s, voice={args.voice if not args.sfx_only else 'sfx-only'})")


if __name__ == "__main__":
    _cli()
