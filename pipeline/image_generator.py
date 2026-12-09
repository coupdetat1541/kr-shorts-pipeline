"""9:16 (1080x1920) cinematic photorealistic Korean documentary background generator (`bg.png`)."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Tuple

from google import genai
from google.genai import types
from PIL import Image, ImageOps

from config import Settings, load_settings
from pipeline.vertex_client import create_genai_client, is_vertex_enabled

logger = logging.getLogger(__name__)

# Style & composition guardrails appended if missing from prompt
_STYLE_GUARDRAIL = (
    "Style requirements: cinematic photorealistic documentary photograph of a real modern South Korean scene, "
    "shot on 35mm lens with shallow depth of field and moody natural lighting. "
    "Composition requirements: place the main subject on the center-left, keep the upper third softly blurred "
    "and darker for clean white title legibility, and keep the bottom-right / lower-right area open, clean, "
    "and uncluttered for placing a mascot character overlay (do NOT draw any mascot or cartoon character). "
    "Strictly NO text, NO overlaid titles, NO floating UI, NO HUD text, NO subtitles, NO watermarks."
)


@dataclass(frozen=True)
class ImageAsset:
    """Generated 9:16 background image metadata."""

    path: Path
    width: int
    height: int
    model: str


def build_final_image_prompt(bg_image_prompt: str) -> str:
    """Ensure the image prompt explicitly reinforces no-text & bottom-right empty space rules."""
    cleaned = bg_image_prompt.strip()
    if not cleaned:
        raise ValueError("bg_image_prompt cannot be empty.")

    lowered = cleaned.lower()
    has_bottom_right = any(
        cue in lowered for cue in ("bottom-right", "bottom right", "lower-right", "lower right")
    )
    has_no_text = "no text" in lowered

    if has_bottom_right and has_no_text:
        return cleaned
    return f"{cleaned}\n\n{_STYLE_GUARDRAIL}"


def normalize_background_image(
    raw_image_bytes: bytes,
    target_size: Tuple[int, int] = (1080, 1920),
) -> Image.Image:
    """Decode model image bytes and cleanly resize/fit to exact 1080x1920 RGB."""
    with Image.open(BytesIO(raw_image_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size == target_size:
            return rgb.copy()
        return ImageOps.fit(
            rgb,
            size=target_size,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )


class BackgroundImageGenerator:
    """Generates exact 1080x1920 (9:16) doodle-style background PNG via Gemini API."""

    def __init__(self, settings: Settings, client: Optional[Any] = None) -> None:
        self.settings = settings
        self._client = client
        self._use_vertex = False if client is not None else is_vertex_enabled(settings)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        self._use_vertex = is_vertex_enabled(self.settings)
        self._client = create_genai_client(self.settings, location=self.settings.vertex_location)
        return self._client

    def generate(
        self,
        bg_image_prompt: str,
        output_path: Optional[Path] = None,
    ) -> ImageAsset:
        """Generate `bg.png` at 1080x1920 (9:16) and return saved asset metadata."""
        final_prompt = build_final_image_prompt(bg_image_prompt)
        target_path = (output_path or (self.settings.output_dir / "bg.png")).resolve()
        target_size = (self.settings.video.width, self.settings.video.height)

        client = self._get_client()
        logger.info(
            "Generating 9:16 background image via %s (backend=%s, image_size=%s)...",
            self.settings.gemini_image_model,
            "vertex" if self._use_vertex else "api_key",
            self.settings.gemini_image_size,
        )

        if self._use_vertex:
            resp = client.models.generate_content(
                model=self.settings.gemini_image_model,
                contents=final_prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio=self.settings.video.aspect_ratio),
                ),
            )
            raw_bytes = None
            for cand in getattr(resp, "candidates", None) or []:
                for part in getattr(cand.content, "parts", None) or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        raw_bytes = inline.data
                        break
                if raw_bytes:
                    break
            if not raw_bytes:
                raise RuntimeError("Vertex AI image generation returned no image bytes.")
        else:
            interaction = client.interactions.create(
                model=self.settings.gemini_image_model,
                input=final_prompt,
                response_format={
                    "type": "image",
                    "aspect_ratio": self.settings.video.aspect_ratio,
                    "image_size": self.settings.gemini_image_size,
                },
                store=False,
            )

            output_image = getattr(interaction, "output_image", None)
            if output_image is None or not getattr(output_image, "data", None):
                raise RuntimeError(
                    "Gemini image generation returned no image data (`interaction.output_image` is empty)."
                )

            raw_bytes = base64.b64decode(output_image.data)
        final_image = normalize_background_image(raw_bytes, target_size=target_size)

        target_path.parent.mkdir(parents=True, exist_ok=True)
        final_image.save(target_path, format="PNG")

        logger.info(
            "Saved %s (%dx%d, model=%s)",
            target_path.name,
            final_image.width,
            final_image.height,
            self.settings.gemini_image_model,
        )
        return ImageAsset(
            path=target_path,
            width=final_image.width,
            height=final_image.height,
            model=self.settings.gemini_image_model,
        )


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Step 3b: Generate 9:16 cinematic Korean bg.png via Gemini.")
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Vertical 9:16 cinematic photorealistic documentary photograph inside a stylish modern Korean cafe "
            "in Seoul, 35mm lens, shallow depth of field, moody warm natural lighting. On the center-left wooden "
            "table sit a tall iced Americano cup, an open laptop, and a canvas tote bag on a chair, with softly "
            "blurred cafe counter lights in the upper background. Keep the upper third softly darker for headline "
            "text, and keep the bottom-right corner an open, clean wooden table surface reserved for character "
            "placement. Strictly no cartoon character, no overlaid title text, no floating HUD text, no watermark."
        ),
        help="Background image generation prompt.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG file path (default: output/bg.png).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    settings.ensure_runtime_dirs()

    generator = BackgroundImageGenerator(settings)
    asset = generator.generate(args.prompt, output_path=args.out)
    print(f"Saved: {asset.path} | {asset.width}x{asset.height} | model={asset.model}")


if __name__ == "__main__":
    _cli()
