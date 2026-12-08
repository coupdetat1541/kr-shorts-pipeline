"""Dynamic situational & seasonal marshmallow sprite-sheet generator via Gemini Nano Banana 2.1.

Generates a single 1:1 2x2 sprite sheet on a solid #00FF00 chroma-key background using
reference images to preserve mascot identity while applying episode-specific seasonal
and topical outfits/accessories, then extracts transparent torso-aligned PNGs with
green-spill suppression. Automatically falls back to static assets on any error.
"""

from __future__ import annotations

import base64
import logging
from collections import deque
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from google import genai
from PIL import Image

from config import Settings, load_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CharacterSpriteSet:
    """Paths to the three transparent PNG sprites used for a video episode."""

    closed_path: Path
    open_path: Path
    levelup_path: Path
    outfit_prompt: str
    is_dynamic: bool


def build_character_sheet_prompt(outfit_prompt: str, *, style: str = "3d") -> str:
    """Build a crisp 2x2 chroma-key sprite sheet prompt preserving marshmallow mascot identity."""
    cleaned_outfit = outfit_prompt.strip()
    if style == "2d":
        style_desc = (
            "clean minimalist 2D hand-drawn white cylindrical marshmallow mascot with crisp black ink outlines "
            "and thin black stick arms and legs (matching the first reference sprite sheet)"
        )
    else:
        style_desc = (
            "cute compact ~1.5-head-tall 3D matte vinyl / soft-clay plump rounded-square off-white marshmallow block "
            "mascot where the single white block IS the entire head+body (NO human neck/shoulders/torso, NO coats/shirts/pants) "
            "with sculpted protruding 3D white half-lidded deadpan eyes, tiny recessed horizontal mouth, and short smooth "
            "matte-black rubber-hose arms and legs with rounded hands (matching the exact 3D marshmallow character in the reference image)"
        )

    return (
        f"Create a clean 2x2 character sprite sheet of the exact same gender-neutral, ageless {style_desc} "
        f"(clean bare face, NO glasses, NO hair/makeup/facial hair), "
        f"consistently {cleaned_outfit} (simple unisex attire) across ALL FOUR panels.\n\n"
        "Strict 2x2 grid layout (NO dividing lines, NO borders, NO panel labels, NO cast shadows on the floor):\n"
        "- Top-left quadrant: bored/deadpan half-lidded eyes, MOUTH CLOSED, arms relaxed at sides.\n"
        "- Top-right quadrant: bored/deadpan half-lidded eyes, MOUTH CLEARLY OPEN speaking, gesturing or holding a small prop.\n"
        "- Bottom-left quadrant: neutral tiny dot eyes, flat closed mouth, standing still.\n"
        "- Bottom-right quadrant: happy smiling curved '^ ^' eyes, both arms raised cheerfully in celebration, "
        "with bold yellow '+1 LEVEL' text with crisp dark outline floating directly above the character's head.\n\n"
        "CRITICAL BACKGROUND RULE:\n"
        "- Place all 4 poses on a completely FLAT, UNIFORM, SOLID PURE CHROMA-KEY GREEN background (#00FF00).\n"
        "- Zero gradient, zero vignette, zero floor shadow, zero grid lines on the #00FF00 green background.\n"
        "- Do NOT use bright neon green anywhere on the character's outfit or accessories. Never draw glasses.\n"
        "- Keep generous empty green margin around every character so none of the 4 quadrants touch each other or image edges."
    )


def _is_green_background(rgb: np.ndarray) -> bool:
    """Detect whether quadrant corners are chroma-key green."""
    h, w, _ = rgb.shape
    samples = np.concatenate(
        [
            rgb[0, : max(1, w // 6)],
            rgb[0, -max(1, w // 6) :],
            rgb[-1, : max(1, w // 6)],
            rgb[-1, -max(1, w // 6) :],
        ],
        axis=0,
    ).astype(np.int16)
    g_dom = samples[:, 1] - np.maximum(samples[:, 0], samples[:, 2])
    return float(np.median(g_dom)) > 35.0


def _remove_chromakey_green(quadrant: Image.Image) -> Image.Image:
    """Remove solid #00FF00 green screen via exterior flood-fill + green-spill suppression."""
    rgba = quadrant.convert("RGBA")
    arr = np.array(rgba)
    rgb = arr[:, :, :3].astype(np.int16)
    h, w, _ = rgb.shape

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    max_rb = np.maximum(r, b)
    green_excess = g - max_rb

    # Strong green screen candidate (connected to borders)
    is_bg_candidate = (g >= 95) & (green_excess >= 26)

    visited = np.zeros((h, w), dtype=bool)
    queue: deque[Tuple[int, int]] = deque()

    for x in range(w):
        if is_bg_candidate[0, x] and not visited[0, x]:
            visited[0, x] = True
            queue.append((0, x))
        if is_bg_candidate[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(h):
        if is_bg_candidate[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            queue.append((y, 0))
        if is_bg_candidate[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            queue.append((y, w - 1))

    while queue:
        cy, cx = queue.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_candidate[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    # Also clear interior pure chroma-key pockets (e.g. between arm and torso or inside glasses gap)
    pure_interior_green = (g >= 135) & (green_excess >= 52)
    bg_mask = visited | pure_interior_green

    alpha = np.where(bg_mask, 0, 255).astype(np.uint8)

    # Anti-aliased 2px boundary fringe: soft alpha falloff + green despill
    padded = np.pad(bg_mask, 1, mode="constant", constant_values=True)
    ring1 = (~bg_mask) & (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
        | padded[:-2, :-2]
        | padded[:-2, 2:]
        | padded[2:, :-2]
        | padded[2:, 2:]
    )
    pad2 = np.pad(bg_mask | ring1, 1, mode="constant", constant_values=True)
    ring2 = (~bg_mask) & (~ring1) & (
        pad2[:-2, 1:-1] | pad2[2:, 1:-1] | pad2[1:-1, :-2] | pad2[1:-1, 2:]
    )
    fringe = ring1 | ring2

    # Suppress green color spill on fringe pixels and soften semi-green edge alpha
    despill_mask = fringe & (green_excess > 4)
    arr_out = arr.copy()
    arr_out[despill_mask, 1] = max_rb[despill_mask].astype(np.uint8)

    soft_edge = ring1 & (green_excess > 10)
    alpha[soft_edge] = np.clip(
        (1.0 - (green_excess[soft_edge] - 10.0) / 30.0) * 255.0,
        0,
        255,
    ).astype(np.uint8)
    arr_out[:, :, 3] = alpha

    out = Image.fromarray(arr_out)
    bbox = out.getbbox()
    if bbox is None:
        return out
    pad = 8
    return out.crop(
        (
            max(0, bbox[0] - pad),
            max(0, bbox[1] - pad),
            min(out.width, bbox[2] + pad),
            min(out.height, bbox[3] + pad),
        )
    )


def _remove_white_background_fallback(quadrant: Image.Image) -> Image.Image:
    """Fallback exterior white-background removal if a model outputs a white sheet."""
    rgba = quadrant.convert("RGBA")
    arr = np.array(rgba)
    rgb = arr[:, :, :3].astype(np.int16)
    h, w, _ = rgb.shape

    min_c = np.minimum(np.minimum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
    max_c = np.maximum(np.maximum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
    is_bg = (min_c >= 235) & ((max_c - min_c) <= 22)

    visited = np.zeros((h, w), dtype=bool)
    queue: deque[Tuple[int, int]] = deque()
    for x in range(w):
        if is_bg[0, x] and not visited[0, x]:
            visited[0, x] = True
            queue.append((0, x))
        if is_bg[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(h):
        if is_bg[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            queue.append((y, 0))
        if is_bg[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            queue.append((y, w - 1))

    while queue:
        cy, cx = queue.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    arr[:, :, 3] = np.where(visited, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)
    bbox = out.getbbox()
    if bbox is None:
        return out
    pad = 8
    return out.crop(
        (
            max(0, bbox[0] - pad),
            max(0, bbox[1] - pad),
            min(out.width, bbox[2] + pad),
            min(out.height, bbox[3] + pad),
        )
    )


def _body_anchor_x(sprite: Image.Image) -> float:
    """Estimate horizontal center of the marshmallow torso for jitter-free lip-sync."""
    arr = np.array(sprite)
    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    # Bright neutral white/off-white torso pixels
    white_body = (a > 240) & (r > 205) & (g > 205) & (b > 205)
    _, xs = np.where(white_body)
    if xs.size == 0:
        _, fg_xs = np.where(a > 200)
        return float(np.median(fg_xs)) if fg_xs.size else sprite.width / 2.0
    return float(np.median(xs))


def _normalize_canvas(
    sprites: Dict[str, Image.Image],
    canvas_size: Tuple[int, int] = (512, 512),
    bottom_margin: int = 16,
) -> Dict[str, Image.Image]:
    """Align all extracted poses to a shared torso center & ground line."""
    cw, ch = canvas_size
    max_w = max(img.width for img in sprites.values())
    max_h = max(img.height for img in sprites.values())
    scale = min((cw - 48) / max(1, max_w), (ch - bottom_margin - 16) / max(1, max_h))
    center_x = cw // 2

    normalized: Dict[str, Image.Image] = {}
    for name, img in sprites.items():
        nw = max(1, int(round(img.width * scale)))
        nh = max(1, int(round(img.height * scale)))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        anchor_x = int(round(_body_anchor_x(resized)))
        px = max(0, min(cw - nw, center_x - anchor_x))
        py = ch - bottom_margin - nh

        canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        canvas.paste(resized, (px, py), resized)
        normalized[name] = canvas
    return normalized


def extract_chromakey_sheet(raw_sheet_bytes: bytes, output_dir: Path) -> Dict[str, Path]:
    """Split a 2x2 generated sprite sheet and extract clean transparent PNG sprites."""
    with Image.open(BytesIO(raw_sheet_bytes)) as img:
        rgb_img = img.convert("RGB")
        w, h = rgb_img.size
        mid_x, mid_y = w // 2, h // 2
        quadrants = {
            "char_closed.png": rgb_img.crop((0, 0, mid_x, mid_y)),
            "char_open.png": rgb_img.crop((mid_x, 0, w, mid_y)),
            "char_neutral.png": rgb_img.crop((0, mid_y, mid_x, h)),
            "levelup_char.png": rgb_img.crop((mid_x, mid_y, w, h)),
        }

    cleaned: Dict[str, Image.Image] = {}
    for name, quad in quadrants.items():
        q_arr = np.array(quad)
        if _is_green_background(q_arr):
            cleaned[name] = _remove_chromakey_green(quad)
        else:
            cleaned[name] = _remove_white_background_fallback(quad)

    # Sanity-check foreground density before saving
    for required in ("char_closed.png", "char_open.png", "levelup_char.png"):
        alpha = np.array(cleaned[required])[:, :, 3]
        opaque_count = int((alpha > 200).sum())
        if opaque_count < 1500:
            raise ValueError(
                f"Extracted sprite {required} has too few opaque pixels ({opaque_count}); falling back to static sprites."
            )

    normalized = _normalize_canvas(cleaned)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}
    for name, sprite in normalized.items():
        dest = output_dir / name
        sprite.save(dest, format="PNG")
        saved[name] = dest
    return saved


def _image_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


class CharacterGenerator:
    """Generates seasonal/situational 2x2 marshmallow sprite sheets with safe static fallback."""

    def __init__(self, settings: Settings, client: Optional[Any] = None) -> None:
        self.settings = settings
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        self.settings.validate_gemini_key()
        self._client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._client

    def _static_fallback(self, outfit_prompt: str) -> CharacterSpriteSet:
        return CharacterSpriteSet(
            closed_path=self.settings.assets.char_closed,
            open_path=self.settings.assets.char_open,
            levelup_path=self.settings.assets.char_levelup,
            outfit_prompt=outfit_prompt,
            is_dynamic=False,
        )

    def generate(
        self,
        outfit_prompt: str,
        output_dir: Optional[Path] = None,
        *,
        force_enable: bool = False,
    ) -> CharacterSpriteSet:
        """Generate episode-specific transparent marshmallow sprites or fall back cleanly."""
        if not force_enable and not self.settings.dynamic_character_enabled:
            logger.info("DYNAMIC_CHARACTER_ENABLED=false; using static character sprites.")
            return self._static_fallback(outfit_prompt)

        target_dir = (output_dir or (self.settings.output_dir / "characters")).resolve()
        prompt_text = build_character_sheet_prompt(
            outfit_prompt, style=self.settings.character_sprite_style
        )

        # Build multimodal input: text prompt + reference image(s) if available
        inputs: List[dict] = [{"type": "text", "text": prompt_text}]
        ref_candidates = (
            [self.settings.assets.char_style_ref, self.settings.assets.char_ref_sheet]
            if self.settings.character_sprite_style == "3d"
            else [self.settings.assets.char_ref_sheet]
        )
        for ref_path in ref_candidates:
            if ref_path.is_file():
                inputs.append(
                    {
                        "type": "image",
                        "data": base64.b64encode(ref_path.read_bytes()).decode("utf-8"),
                        "mime_type": _image_mime_type(ref_path),
                    }
                )

        try:
            client = self._get_client()
            logger.info(
                "Generating dynamic marshmallow sprite sheet (%s, style=%s, outfit=%r)...",
                self.settings.gemini_image_model,
                self.settings.character_sprite_style,
                outfit_prompt,
            )
            interaction = client.interactions.create(
                model=self.settings.gemini_image_model,
                input=inputs,
                response_format={
                    "type": "image",
                    "aspect_ratio": "1:1",
                    "image_size": self.settings.gemini_image_size,
                },
                store=False,
            )
            output_image = getattr(interaction, "output_image", None)
            if output_image is None or not getattr(output_image, "data", None):
                raise RuntimeError("Gemini returned empty output_image for dynamic character sheet.")

            raw_bytes = base64.b64decode(output_image.data)
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "sheet_raw.png").write_bytes(raw_bytes)

            saved = extract_chromakey_sheet(raw_bytes, target_dir)
            logger.info("Dynamic character sprites extracted to %s", target_dir)
            return CharacterSpriteSet(
                closed_path=saved["char_closed.png"],
                open_path=saved["char_open.png"],
                levelup_path=saved["levelup_char.png"],
                outfit_prompt=outfit_prompt,
                is_dynamic=True,
            )
        except Exception as exc:
            logger.warning(
                "Dynamic character generation failed (%s). Falling back to static assets/characters/*.png.",
                exc,
            )
            return self._static_fallback(outfit_prompt)


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate situational/seasonal 2x2 marshmallow sprites via Gemini Nano Banana 2.1."
    )
    parser.add_argument(
        "--outfit",
        type=str,
        default="wearing tiny rectangular glasses, a cozy burgundy knitted winter scarf, holding a tiny iced coffee cup",
        help="English outfit/accessory description for the marshmallow mascot.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination folder (default: output/characters).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    settings.ensure_runtime_dirs()

    gen = CharacterGenerator(settings)
    sprites = gen.generate(args.outfit, output_dir=args.out_dir, force_enable=True)
    print(
        f"is_dynamic={sprites.is_dynamic} | closed={sprites.closed_path} | "
        f"open={sprites.open_path} | levelup={sprites.levelup_path}"
    )


if __name__ == "__main__":
    _cli()
