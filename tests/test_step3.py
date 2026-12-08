"""Unit tests for Step 3: TTS (`voice.mp3`), 9:16 background (`bg.png`), and character sprites."""

from __future__ import annotations

import base64
import io
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pytest
from PIL import Image

from config import Settings
from pipeline.character_generator import CharacterGenerator, extract_chromakey_sheet
from pipeline.image_generator import (
    BackgroundImageGenerator,
    build_final_image_prompt,
    normalize_background_image,
)
from pipeline.tts_generator import AudioAsset, TTSGenerator
from pipeline.video_bg_generator import (
    BackgroundVideoGenerator,
    build_final_video_prompt,
    plan_video_turn_durations,
)


def _make_sine_wav_bytes(duration_sec: float = 1.2, sample_rate: int = 24000) -> bytes:
    """Create a valid mono 16-bit PCM WAV byte payload for offline ffmpeg/duration tests."""
    num_frames = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            val = int(12000 * math.sin(2 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _make_dummy_image_bytes(size: tuple[int, int] = (768, 1376), fmt: str = "JPEG") -> bytes:
    img = Image.new("RGB", size, color=(248, 245, 238))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class _FakeInteractions:
    def __init__(self, response: Any = None, exc: Exception | None = None) -> None:
        self.response = response
        self.exc = exc
        self.calls: List[dict] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return self.response


class _FakeClient:
    def __init__(self, response: Any = None, exc: Exception | None = None) -> None:
        self.interactions = _FakeInteractions(response=response, exc=exc)


# ------------------------------------------------------------------------------
# Step 3a: TTS Generator Tests
# ------------------------------------------------------------------------------
def test_gemini_tts_transcodes_wav_to_mp3_and_measures_duration(tmp_path: Path) -> None:
    wav_bytes = _make_sine_wav_bytes(duration_sec=1.5)
    fake_response = SimpleNamespace(
        output_audio=SimpleNamespace(
            data=base64.b64encode(wav_bytes).decode("ascii"),
            mime_type="audio/wav",
        )
    )
    fake_client = _FakeClient(response=fake_response)
    settings = Settings(output_dir=tmp_path, tts_provider="gemini")

    gen = TTSGenerator(settings, client=fake_client)
    asset = gen.generate("観察記録。テスト音声である。", output_path=tmp_path / "voice.mp3")

    assert asset.path.is_file()
    assert asset.provider == "gemini"
    assert 1.35 <= asset.duration_sec <= 1.7
    assert fake_client.interactions.calls[0]["response_format"]["mime_type"] == "audio/mp3"
    assert fake_client.interactions.calls[0]["model"] == settings.gemini_tts_model


def test_tts_falls_back_to_edge_when_gemini_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = _FakeClient(exc=RuntimeError("429 quota exceeded"))
    settings = Settings(
        output_dir=tmp_path,
        tts_provider="gemini",
        tts_fallback_to_edge=True,
    )
    gen = TTSGenerator(settings, client=fake_client)

    called = {"edge": False}

    def _fake_edge(text: str, out_path: Path) -> AudioAsset:
        called["edge"] = True
        out_path.write_bytes(b"fake-mp3")
        return AudioAsset(path=out_path, duration_sec=24.5, provider="edge", voice=settings.edge_tts_voice)

    monkeypatch.setattr(gen, "_synthesize_edge", _fake_edge)
    asset = gen.generate("観察記録。フォールバック検証。")

    assert called["edge"] is True
    assert asset.provider == "edge"
    assert asset.duration_sec == 24.5


def test_tts_raises_without_fallback(tmp_path: Path) -> None:
    fake_client = _FakeClient(exc=RuntimeError("API error"))
    settings = Settings(
        output_dir=tmp_path,
        tts_provider="gemini",
        tts_fallback_to_edge=False,
    )
    gen = TTSGenerator(settings, client=fake_client)
    with pytest.raises(RuntimeError, match="API error"):
        gen.generate("観察記録。エラー検証。")


def test_korean_lesson_tts_repeats_twice_with_pause(tmp_path: Path) -> None:
    single_wav = _make_sine_wav_bytes(duration_sec=0.8)
    fake_response = SimpleNamespace(
        output_audio=SimpleNamespace(
            data=base64.b64encode(single_wav).decode("ascii"),
            mime_type="audio/wav",
        )
    )
    fake_client = _FakeClient(response=fake_response)
    settings = Settings(
        output_dir=tmp_path,
        tts_provider="gemini",
        gemini_kr_tts_voices=("Alnilam", "Erinome"),
        korean_lesson_repeats=2,
        korean_lesson_pause_sec=0.45,
    )

    gen = TTSGenerator(settings, client=fake_client)
    asset = gen.generate_korean_lesson("자리 맡다", output_path=tmp_path / "korean_lesson.mp3")

    assert asset.path.is_file()
    assert not asset.path.with_suffix(".part0.mp3").exists()
    assert not asset.path.with_suffix(".part1.mp3").exists()
    # Expected: 0.25 lead-in + 0.80 + 0.45 gap + 0.80 + 0.20 tail = 2.50s
    assert 2.25 <= asset.duration_sec <= 2.75
    assert asset.voice == "Alnilam+Erinome"
    assert len(fake_client.interactions.calls) == 2
    assert fake_client.interactions.calls[0]["generation_config"]["speech_config"][0]["voice"] == "Alnilam"
    assert fake_client.interactions.calls[1]["generation_config"]["speech_config"][0]["voice"] == "Erinome"


# ------------------------------------------------------------------------------
# Step 3b: Background Image Generator Tests
# ------------------------------------------------------------------------------
def test_build_final_image_prompt_appends_guardrail_when_missing() -> None:
    raw = "A minimalist Korean cafe doodle."
    final = build_final_image_prompt(raw)
    assert "bottom-right" in final.lower()
    assert "no text" in final.lower()


def test_background_image_generator_outputs_exact_1080x1920_png(tmp_path: Path) -> None:
    raw_jpg = _make_dummy_image_bytes(size=(768, 1376), fmt="JPEG")
    fake_response = SimpleNamespace(
        output_image=SimpleNamespace(
            data=base64.b64encode(raw_jpg).decode("ascii"),
            mime_type="image/jpeg",
        )
    )
    fake_client = _FakeClient(response=fake_response)
    settings = Settings(output_dir=tmp_path)

    gen = BackgroundImageGenerator(settings, client=fake_client)
    asset = gen.generate(
        "9:16 loose doodle of Korean cafe, no text, bottom-right empty space",
        output_path=tmp_path / "bg.png",
    )

    assert asset.path.is_file()
    assert (asset.width, asset.height) == (1080, 1920)
    with Image.open(asset.path) as saved:
        assert saved.format == "PNG"
        assert saved.size == (1080, 1920)
        assert saved.mode == "RGB"

    call = fake_client.interactions.calls[0]
    assert call["response_format"]["type"] == "image"
    assert call["response_format"]["aspect_ratio"] == "9:16"


def test_normalize_background_image_handles_arbitrary_ratio() -> None:
    raw = _make_dummy_image_bytes(size=(1024, 1024), fmt="PNG")
    out = normalize_background_image(raw, target_size=(1080, 1920))
    assert out.size == (1080, 1920)
    assert out.mode == "RGB"


# ------------------------------------------------------------------------------
# Character Asset Integrity Tests
# ------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "filename",
    ["char_closed.png", "char_open.png", "levelup_char.png"],
)
def test_extracted_character_sprites_have_transparent_bg_and_opaque_white_body(filename: str) -> None:
    settings = Settings()
    sprite_path = settings.project_root / "assets" / "characters" / filename
    assert sprite_path.is_file(), f"Missing extracted character asset: {sprite_path}"

    with Image.open(sprite_path) as img:
        assert img.mode == "RGBA"
        assert img.size == (512, 512)
        arr = np.array(img)
        # Corners must be transparent
        assert arr[0, 0, 3] == 0
        assert arr[0, -1, 3] == 0
        assert arr[-1, 0, 3] == 0
        assert arr[-1, -1, 3] == 0
        # Center-ish torso must contain solid opaque white pixels
        center_patch = arr[220:360, 200:312]
        opaque_white = (
            (center_patch[:, :, 3] == 255)
            & (center_patch[:, :, 0] > 240)
            & (center_patch[:, :, 1] > 240)
            & (center_patch[:, :, 2] > 240)
        )
        assert int(opaque_white.sum()) > 2000


def _make_chromakey_2x2_sheet_bytes() -> bytes:
    """Create a synthetic 1024x1024 #00FF00 chroma-key 2x2 sheet with 4 white marshmallows + red scarves."""
    sheet = Image.new("RGB", (1024, 1024), (0, 255, 0))
    arr = np.array(sheet)
    for qy in (0, 512):
        for qx in (0, 512):
            # White marshmallow torso
            arr[qy + 140 : qy + 390, qx + 160 : qx + 350] = (248, 248, 248)
            # Burgundy winter scarf across lower body
            arr[qy + 300 : qy + 340, qx + 150 : qx + 360] = (165, 32, 48)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_dynamic_character_generator_chromakey_extraction_and_fallback(tmp_path: Path) -> None:
    sheet_bytes = _make_chromakey_2x2_sheet_bytes()
    fake_resp = SimpleNamespace(
        output_image=SimpleNamespace(
            data=base64.b64encode(sheet_bytes).decode("ascii"),
            mime_type="image/png",
        )
    )
    fake_client = _FakeClient(response=fake_resp)
    settings = Settings(output_dir=tmp_path, dynamic_character_enabled=True)

    gen = CharacterGenerator(settings, client=fake_client)
    sprites = gen.generate(
        "wearing tiny glasses and a burgundy winter scarf",
        output_dir=tmp_path / "chars",
    )

    assert sprites.is_dynamic is True
    assert sprites.closed_path.is_file()
    assert sprites.open_path.is_file()
    assert sprites.levelup_path.is_file()

    with Image.open(sprites.closed_path) as img:
        assert img.mode == "RGBA"
        assert img.size == (512, 512)
        arr = np.array(img)
        # Green screen corners must be 100% transparent
        assert arr[0, 0, 3] == 0
        assert arr[-1, -1, 3] == 0
        # White 3D marshmallow torso must remain opaque white
        white_opaque = (arr[:, :, 3] == 255) & (arr[:, :, 0] > 235) & (arr[:, :, 1] > 235) & (arr[:, :, 2] > 235)
        assert int(white_opaque.sum()) > 10000

    # Failure path must fall back gracefully to static assets/characters/*.png
    failing_gen = CharacterGenerator(settings, client=_FakeClient(exc=RuntimeError("quota error")))
    fallback = failing_gen.generate("winter scarf", output_dir=tmp_path / "chars_fail")
    assert fallback.is_dynamic is False
    assert fallback.closed_path == settings.assets.char_closed


def test_background_video_generator_omni_flash_with_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from moviepy import ColorClip

    # Create a tiny valid 9:16 MP4 byte payload (720x1280, 1.0s)
    sample_mp4 = tmp_path / "sample_src.mp4"
    clip = ColorClip(size=(720, 1280), color=(45, 55, 65), duration=1.0)
    try:
        clip.write_videofile(str(sample_mp4), fps=15, codec="libx264", audio=False, logger=None)
    finally:
        clip.close()
    mp4_bytes = sample_mp4.read_bytes()

    class _FakeVideoInteractions:
        def __init__(self) -> None:
            self.calls: List[dict] = []
            self.poll_count: int = 0

        def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            idx = len(self.calls)
            return SimpleNamespace(
                id=f"inter_{idx}",
                status="in_progress",
                output_video=None,
            )

        def get(self, interaction_id: str) -> Any:
            self.poll_count += 1
            return SimpleNamespace(
                id=interaction_id,
                status="completed",
                output_video=SimpleNamespace(
                    uri=f"https://generativelanguage.googleapis.com/files/vid_{self.poll_count}"
                ),
            )

    class _FakeVideoClient:
        def __init__(self) -> None:
            self.interactions = _FakeVideoInteractions()
            self.downloaded: List[str] = []
            self.uploaded: List[str] = []
            self.files = SimpleNamespace(
                download=self._download,
                upload=self._upload,
            )

        def _upload(self, *, file: str, config: Any = None) -> Any:
            self.uploaded.append(file)
            return SimpleNamespace(uri="https://generativelanguage.googleapis.com/files/ref_hero_1")

        def _download(self, *, file: str) -> bytes:
            self.downloaded.append(file)
            return mp4_bytes

    assert plan_video_turn_durations(12.0) == [12]
    assert plan_video_turn_durations(22.0) == [15, 7]
    assert plan_video_turn_durations(30.0) == [15, 10, 5]
    assert plan_video_turn_durations(34.0) == [15, 10, 5]

    fake_client = _FakeVideoClient()
    monkeypatch.setattr("pipeline.video_bg_generator.time.sleep", lambda _s: None)
    settings = Settings(
        output_dir=tmp_path,
        gemini_video_duration_sec=15,
        gemini_video_resolution="720p",
        gemini_video_auto_match_duration=True,
    )

    gen = BackgroundVideoGenerator(settings, client=fake_client)
    asset = gen.generate(
        "[0-5s] The marshmallow wakes up and opens the Korean apartment door for dawn delivery.",
        output_path=tmp_path / "bg_video.mp4",
        story_acts=[
            "Act 1: Waking up before dawn and finding the parcel at the front door.",
            "Act 2: Carrying parcel to kitchen table and unpacking fresh groceries into fridge.",
            "Act 3: Finishing warm breakfast and heading out the door for work.",
        ],
        target_duration_sec=30.0,
        outfit_prompt="wearing a cozy cream winter scarf",
    )

    assert asset.path.is_file()
    assert (asset.width, asset.height) == (720, 1280)
    assert asset.duration_sec >= 0.9
    assert len(fake_client.uploaded) == 1
    assert len(fake_client.interactions.calls) == 3
    assert fake_client.interactions.calls[0]["input"][0]["type"] == "image"
    assert fake_client.interactions.calls[0]["response_format"]["aspect_ratio"] == "9:16"
    assert fake_client.interactions.calls[0]["response_format"]["duration"] == "15s"
    assert fake_client.interactions.calls[1]["previous_interaction_id"] == "inter_1"
    assert fake_client.interactions.calls[1]["response_format"]["duration"] == "10s"
    assert fake_client.interactions.calls[2]["previous_interaction_id"] == "inter_2"
    assert fake_client.interactions.calls[2]["response_format"]["duration"] == "5s"
    assert "no dialogue" in build_final_video_prompt("A marshmallow opens a door.").lower()
