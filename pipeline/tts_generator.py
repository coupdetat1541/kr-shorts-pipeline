"""TTS narration generator (`voice.mp3`) supporting Gemini 3.8 TTS and free Edge-TTS."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence

import imageio_ffmpeg
from google import genai
from google.genai import types
from moviepy import AudioFileClip

from config import Settings, load_settings
from pipeline.vertex_client import create_genai_client, is_vertex_enabled

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioAsset:
    """Generated narration audio metadata."""

    path: Path
    duration_sec: float
    provider: str
    voice: str


def measure_audio_duration(audio_path: Path) -> float:
    """Measure exact playback duration of an audio file in seconds."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    with AudioFileClip(str(audio_path)) as clip:
        duration = float(clip.duration or 0.0)
    if duration <= 0.0:
        raise ValueError(f"Audio file has invalid duration ({duration}s): {audio_path}")
    return round(duration, 3)


def _transcode_to_mp3(source_bytes: bytes, source_ext: str, target_mp3: Path) -> None:
    """Convert raw audio bytes (e.g. WAV) into MP3 using bundled ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    target_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=source_ext, delete=False) as tmp:
        tmp.write(source_bytes)
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(tmp_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            str(target_mp3),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg MP3 transcoding failed: {proc.stderr.strip()}")
    finally:
        tmp_path.unlink(missing_ok=True)


def _transcode_pcm_to_mp3(
    pcm_bytes: bytes,
    target_mp3: Path,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
) -> None:
    """Convert raw signed 16-bit little-endian PCM bytes (`audio/L16`) to MP3 via bundled ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    target_mp3.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".pcm", delete=False) as tmp:
        tmp.write(pcm_bytes)
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-i",
            str(tmp_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            str(target_mp3),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg PCM->MP3 transcoding failed: {proc.stderr.strip()}")
    finally:
        tmp_path.unlink(missing_ok=True)


def concat_lesson_clips_mp3(
    clip_paths: Sequence[Path],
    target_mp3: Path,
    *,
    lead_in_sec: float = 0.25,
    pause_sec: float = 0.45,
    tail_sec: float = 0.20,
) -> Path:
    """Concatenate one or more spoken lesson clips with clean silence pauses into a single MP3."""
    if not clip_paths:
        raise ValueError("clip_paths cannot be empty.")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    target_mp3.parent.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [ffmpeg_exe, "-y"]
    for clip in clip_paths:
        cmd.extend(["-i", str(clip)])

    n_clips = len(clip_paths)
    filter_parts: List[str] = [
        f"anullsrc=r=44100:cl=stereo:d={lead_in_sec:.3f}[lead]",
        f"anullsrc=r=44100:cl=stereo:d={tail_sec:.3f}[tail]",
    ]
    for idx in range(n_clips):
        filter_parts.append(f"[{idx}:a]aresample=44100,aformat=channel_layouts=stereo[c{idx}]")

    if n_clips > 1:
        filter_parts.append(f"anullsrc=r=44100:cl=stereo:d={pause_sec:.3f}[gap]")
        if n_clips == 2:
            filter_parts.append("[gap]acopy[g0]")
        else:
            filter_parts.append(
                f"[gap]asplit={n_clips - 1}" + "".join(f"[g{i}]" for i in range(n_clips - 1))
            )

    concat_inputs: List[str] = ["[lead]"]
    for idx in range(n_clips):
        concat_inputs.append(f"[c{idx}]")
        if idx < n_clips - 1:
            concat_inputs.append(f"[g{idx}]")
    concat_inputs.append("[tail]")

    filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(concat_inputs)}:v=0:a=1[out]")
    filter_complex = ";".join(filter_parts)

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            str(target_mp3),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg lesson audio concatenation failed: {proc.stderr.strip()}")
    return target_mp3


class TTSGenerator:
    """Synthesizes Japanese observation narration into `voice.mp3` and reports its duration."""

    def __init__(self, settings: Settings, client: Optional[Any] = None) -> None:
        self.settings = settings
        self._client = client

    def _get_gemini_client(self) -> Any:
        if self._client is not None:
            return self._client
        self._use_vertex = is_vertex_enabled(self.settings)
        if self._use_vertex:
            self._client = create_genai_client(
                self.settings,
                location=self.settings.vertex_regional_location,
            )
            return self._client
        self.settings.validate_gemini_key()
        # Gemini 3.8 TTS uses v1beta Interactions API
        self._client = genai.Client(
            api_key=self.settings.gemini_api_key,
            http_options={"api_version": "v1beta"},
        )
        return self._client

    def _synthesize_gemini(
        self,
        narration_ja: str,
        output_path: Path,
        *,
        voice: Optional[str] = None,
        style: Optional[str] = None,
    ) -> AudioAsset:
        client = self._get_gemini_client()
        selected_voice = (voice or self.settings.gemini_tts_voice).strip()
        selected_style = (style or self.settings.gemini_tts_style).strip()
        use_vertex = getattr(self, "_use_vertex", False)

        if use_vertex:
            tts_model = self.settings.vertex_tts_model
            logger.info(
                "Generating TTS via Vertex AI (%s @ %s, voice=%s)...",
                tts_model,
                self.settings.vertex_regional_location,
                selected_voice,
            )
            styled_prompt = (
                f"Read the following text aloud naturally in a {selected_style} voice. "
                f"Output ONLY the spoken text itself:\n{narration_ja}"
                if selected_style
                else narration_ja
            )
            resp = client.models.generate_content(
                model=tts_model,
                contents=styled_prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=selected_voice)
                        )
                    ),
                ),
            )
            audio_bytes: Optional[bytes] = None
            mime_type = "audio/L16;codec=pcm;rate=24000"
            for cand in getattr(resp, "candidates", None) or []:
                for part in getattr(cand.content, "parts", None) or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        audio_bytes = inline.data
                        mime_type = str(getattr(inline, "mime_type", None) or mime_type)
                        break
                if audio_bytes:
                    break
            if not audio_bytes:
                raise RuntimeError("Vertex AI TTS returned no inline audio bytes.")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            lower_mime = mime_type.lower()
            if "mp3" in lower_mime or "mpeg" in lower_mime:
                output_path.write_bytes(audio_bytes)
            elif "l16" in lower_mime or "pcm" in lower_mime:
                rate_match = re.search(r"rate=(\d+)", lower_mime)
                sr = int(rate_match.group(1)) if rate_match else 24000
                _transcode_pcm_to_mp3(audio_bytes, output_path, sample_rate=sr)
            else:
                ext = ".wav" if "wav" in lower_mime else ".bin"
                _transcode_to_mp3(audio_bytes, ext, output_path)

            duration_sec = measure_audio_duration(output_path)
            return AudioAsset(
                path=output_path,
                duration_sec=duration_sec,
                provider="vertex-gemini",
                voice=selected_voice,
            )

        logger.info(
            "Generating TTS via Gemini (%s, voice=%s)...",
            self.settings.gemini_tts_model,
            selected_voice,
        )
        interaction = client.interactions.create(
            model=self.settings.gemini_tts_model,
            input=[
                {
                    "type": "user_input",
                    "content": [
                        {
                            "type": "text",
                            "text": narration_ja,
                            "annotations": [
                                {
                                    "type": "speech_metadata",
                                    "style": selected_style,
                                }
                            ],
                        }
                    ],
                }
            ],
            response_format={
                "type": "audio",
                "mime_type": "audio/mp3",
            },
            generation_config={
                "speech_config": [
                    {"voice": selected_voice},
                ]
            },
            store=False,
        )

        output_audio = getattr(interaction, "output_audio", None)
        if output_audio is None or not getattr(output_audio, "data", None):
            raise RuntimeError("Gemini TTS returned no audio data (`interaction.output_audio` is empty).")

        audio_bytes = base64.b64decode(output_audio.data)
        mime_type = (getattr(output_audio, "mime_type", None) or "audio/mp3").lower()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if "mp3" in mime_type or "mpeg" in mime_type:
            output_path.write_bytes(audio_bytes)
        else:
            ext = ".wav" if "wav" in mime_type else ".bin"
            logger.info("Transcoding Gemini audio (%s) -> MP3...", mime_type)
            _transcode_to_mp3(audio_bytes, ext, output_path)

        duration_sec = measure_audio_duration(output_path)
        return AudioAsset(
            path=output_path,
            duration_sec=duration_sec,
            provider="gemini",
            voice=selected_voice,
        )

    def _synthesize_edge(
        self,
        text: str,
        output_path: Path,
        *,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
    ) -> AudioAsset:
        try:
            import edge_tts
        except ImportError as exc:
            raise ImportError(
                "edge-tts 패키지가 설치되지 않았습니다. `python -m pip install edge-tts`를 실행하세요."
            ) from exc

        selected_voice = (voice or self.settings.edge_tts_voice).strip()
        selected_rate = (rate or self.settings.edge_tts_rate).strip()
        logger.info(
            "Generating TTS via edge-tts (voice=%s, rate=%s)...",
            selected_voice,
            selected_rate,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        async def _run() -> None:
            communicate = edge_tts.Communicate(
                text=text,
                voice=selected_voice,
                rate=selected_rate,
            )
            await communicate.save(str(output_path))

        asyncio.run(_run())
        duration_sec = measure_audio_duration(output_path)
        return AudioAsset(
            path=output_path,
            duration_sec=duration_sec,
            provider="edge",
            voice=selected_voice,
        )

    def generate(
        self,
        narration_ja: str,
        output_path: Optional[Path] = None,
        *,
        provider: Optional[str] = None,
        voice: Optional[str] = None,
        style: Optional[str] = None,
    ) -> AudioAsset:
        """Generate `voice.mp3` from `narration_ja` and verify its playback duration."""
        cleaned = narration_ja.strip()
        if not cleaned:
            raise ValueError("narration_ja cannot be empty.")

        target_path = (output_path or (self.settings.output_dir / "voice.mp3")).resolve()
        selected_provider = (provider or self.settings.tts_provider).strip().lower()

        if selected_provider not in {"gemini", "edge"}:
            raise ValueError(
                f"Unsupported TTS_PROVIDER: {selected_provider!r}. Expected 'gemini' or 'edge'."
            )

        if selected_provider == "gemini":
            try:
                asset = self._synthesize_gemini(cleaned, target_path, voice=voice, style=style)
            except Exception as exc:
                if not self.settings.tts_fallback_to_edge:
                    raise
                logger.warning(
                    "Gemini TTS failed (%s). Falling back to free edge-tts...", exc
                )
                asset = self._synthesize_edge(cleaned, target_path)
        else:
            asset = self._synthesize_edge(cleaned, target_path)

        total_with_ending = asset.duration_sec + self.settings.video.levelup_duration_sec
        logger.info(
            "Generated %s (provider=%s, voice=%s, duration=%.2fs, total_with_levelup=%.2fs)",
            asset.path.name,
            asset.provider,
            asset.voice,
            asset.duration_sec,
            total_with_ending,
        )
        if total_with_ending > 58.0:
            logger.warning(
                "Total video duration (%.2fs) approaches/exceeds 60s YouTube Shorts limit!",
                total_with_ending,
            )

        return asset

    def generate_korean_lesson(
        self,
        hangul: str,
        output_path: Optional[Path] = None,
        *,
        repeats: Optional[int] = None,
        pause_sec: Optional[float] = None,
        provider: Optional[str] = None,
        voices: Optional[Sequence[str]] = None,
    ) -> AudioAsset:
        """Synthesize native Korean pronunciation repeated twice (e.g., Alnilam + Erinome)."""
        cleaned = hangul.strip()
        if not cleaned:
            raise ValueError("hangul expression cannot be empty.")

        repeat_count = repeats if repeats is not None else self.settings.korean_lesson_repeats
        if repeat_count < 1:
            raise ValueError(f"repeats must be >= 1, got {repeat_count}")
        gap_sec = pause_sec if pause_sec is not None else self.settings.korean_lesson_pause_sec
        target_path = (output_path or (self.settings.output_dir / "korean_lesson.mp3")).resolve()
        selected_provider = (provider or self.settings.tts_provider).strip().lower()

        if selected_provider not in {"gemini", "edge"}:
            raise ValueError(
                f"Unsupported TTS_PROVIDER: {selected_provider!r}. Expected 'gemini' or 'edge'."
            )

        gemini_pool = tuple(voices) if voices else self.settings.gemini_kr_tts_voices
        edge_pool = tuple(voices) if voices else self.settings.edge_kr_tts_voices

        target_path.parent.mkdir(parents=True, exist_ok=True)
        temp_files: List[Path] = []
        used_voices: List[str] = []
        used_provider = selected_provider

        try:
            clip_paths: List[Path] = []
            # Cache synthesized file per voice in case repeats > len(pool)
            voice_cache: dict[str, Path] = {}

            for idx in range(repeat_count):
                if used_provider == "gemini":
                    v_name = gemini_pool[idx % len(gemini_pool)]
                    if v_name in voice_cache:
                        clip_paths.append(voice_cache[v_name])
                        used_voices.append(v_name)
                        continue
                    tmp_path = target_path.with_suffix(f".part{idx}.mp3")
                    temp_files.append(tmp_path)
                    try:
                        single_asset = self._synthesize_gemini(
                            cleaned,
                            tmp_path,
                            voice=v_name,
                            style=self.settings.gemini_kr_tts_style,
                        )
                        voice_cache[v_name] = tmp_path
                        clip_paths.append(tmp_path)
                        used_voices.append(single_asset.voice)
                        continue
                    except Exception as exc:
                        if not self.settings.tts_fallback_to_edge:
                            raise
                        logger.warning(
                            "Gemini Korean TTS failed (%s). Falling back to edge-tts for remaining clips...",
                            exc,
                        )
                        used_provider = "edge"

                # Edge TTS path (direct or fallback)
                v_name = edge_pool[idx % len(edge_pool)]
                if v_name in voice_cache:
                    clip_paths.append(voice_cache[v_name])
                    used_voices.append(v_name)
                    continue
                tmp_path = target_path.with_suffix(f".part{idx}.mp3")
                if tmp_path not in temp_files:
                    temp_files.append(tmp_path)
                single_asset = self._synthesize_edge(
                    cleaned,
                    tmp_path,
                    voice=v_name,
                    rate=self.settings.edge_kr_tts_rate,
                )
                voice_cache[v_name] = tmp_path
                clip_paths.append(tmp_path)
                used_voices.append(single_asset.voice)

            concat_lesson_clips_mp3(
                clip_paths,
                target_path,
                pause_sec=gap_sec,
            )
        finally:
            for tmp in temp_files:
                tmp.unlink(missing_ok=True)

        duration_sec = measure_audio_duration(target_path)
        voice_label = "+".join(used_voices)
        logger.info(
            "Generated Korean lesson %s (%dx repeats, provider=%s, voices=%s, duration=%.2fs)",
            target_path.name,
            repeat_count,
            used_provider,
            voice_label,
            duration_sec,
        )
        return AudioAsset(
            path=target_path,
            duration_sec=duration_sec,
            provider=used_provider,
            voice=voice_label,
        )


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Step 3a: Generate voice.mp3 or 2x Korean lesson MP3.")
    parser.add_argument(
        "--text",
        type=str,
        default=(
            "観察記録。韓国のカフェでは、注文の前に私物で席を確保する行動が広く確認されている。"
            "テーブルの上にバッグやスマートフォンを置いたまま注文へ向かう利用者が多く、"
            "周囲の他者もその席を使用中と認識する傾向がある。"
        ),
        help="Japanese narration text to synthesize.",
    )
    parser.add_argument(
        "--korean",
        type=str,
        default="",
        help="If provided, synthesize this Korean Hangul expression repeated twice (e.g., '자리 맡다').",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Number of repetitions when using --korean (default: 2).",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "edge"],
        default=None,
        help="Override TTS_PROVIDER from .env.",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=None,
        help="Override voice name (e.g., Alnilam, Rasalgethi, Erinome, ko-KR-InJoonNeural).",
    )
    parser.add_argument(
        "--style",
        type=str,
        default=None,
        help="Override Gemini speech_metadata style description.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output MP3 file path (default: output/voice.mp3 or output/korean_lesson.mp3).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    settings.ensure_runtime_dirs()

    generator = TTSGenerator(settings)
    if args.korean:
        voice_list = (
            [v.strip() for v in args.voice.split(",") if v.strip()] if args.voice else None
        )
        asset = generator.generate_korean_lesson(
            args.korean,
            output_path=args.out,
            repeats=args.repeats,
            provider=args.provider,
            voices=voice_list,
        )
    else:
        asset = generator.generate(
            args.text,
            output_path=args.out,
            provider=args.provider,
            voice=args.voice,
            style=args.style,
        )
    print(f"Saved: {asset.path} | duration={asset.duration_sec:.2f}s | provider={asset.provider} | voice={asset.voice}")


if __name__ == "__main__":
    _cli()
