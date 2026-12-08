"""Extract transparent PNG character sprites from a 2x2 marshmallow sprite sheet.

Uses exterior flood-fill background removal so the white marshmallow body stays
opaque while the surrounding white background (and optional arm-gap pockets)
becomes cleanly transparent with anti-aliased edges.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image


def _exterior_background_mask(
    rgb: np.ndarray,
    white_threshold: int = 235,
    chroma_threshold: int = 22,
) -> np.ndarray:
    """Return boolean mask of exterior near-white pixels connected to image borders."""
    h, w, _ = rgb.shape
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    min_c = np.minimum(np.minimum(r, g), b)
    max_c = np.maximum(np.maximum(r, g), b)
    is_bg_candidate = (min_c >= white_threshold) & ((max_c - min_c) <= chroma_threshold)

    visited = np.zeros((h, w), dtype=bool)
    queue: deque[Tuple[int, int]] = deque()

    # Seed all border pixels that match background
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

    return visited


def _clear_small_arm_pockets(
    rgb: np.ndarray,
    bg_mask: np.ndarray,
    *,
    white_threshold: int = 235,
    chroma_threshold: int = 22,
    min_pocket_area: int = 12,
    max_pocket_area: int = 450,
) -> np.ndarray:
    """Detect small enclosed white pockets outside the face (e.g., bent arm on hip).

    Eyes sit in the upper-middle interior of the body; arm-to-torso pockets sit
    near the horizontal extremes of the foreground silhouette and are much smaller
    than the marshmallow body itself.
    """
    h, w, _ = rgb.shape
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    min_c = np.minimum(np.minimum(r, g), b)
    max_c = np.maximum(np.maximum(r, g), b)
    is_white = (min_c >= white_threshold) & ((max_c - min_c) <= chroma_threshold)

    # Bounding box of non-background foreground
    fg_ys, fg_xs = np.where(~bg_mask)
    if fg_ys.size == 0:
        return bg_mask
    fg_x0, fg_x1 = int(fg_xs.min()), int(fg_xs.max())
    fg_y0, fg_y1 = int(fg_ys.min()), int(fg_ys.max())
    fg_w = max(1, fg_x1 - fg_x0)
    fg_h = max(1, fg_y1 - fg_y0)

    visited = bg_mask.copy()
    updated_bg = bg_mask.copy()

    for y in range(fg_y0, fg_y1 + 1):
        for x in range(fg_x0, fg_x1 + 1):
            if visited[y, x] or not is_white[y, x]:
                continue
            comp = []
            q: deque[Tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_white[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))

            area = len(comp)
            if not (min_pocket_area <= area <= max_pocket_area):
                continue

            ys = [p[0] for p in comp]
            xs = [p[1] for p in comp]
            cx_rel = (sum(xs) / area - fg_x0) / fg_w
            cy_rel = (sum(ys) / area - fg_y0) / fg_h

            # Arm-on-hip pocket sits near outer left edge (< 0.18) in lower half (> 0.45)
            # Exclude thin diagonal sticks on the right by requiring left-side placement
            if cx_rel < 0.18 and cy_rel > 0.45:
                for py, px in comp:
                    updated_bg[py, px] = True

    return updated_bg


def remove_white_background(quadrant: Image.Image) -> Image.Image:
    """Convert a white-background character quadrant into a clean transparent RGBA sprite."""
    rgba = quadrant.convert("RGBA")
    arr = np.array(rgba)
    rgb = arr[:, :, :3]

    bg_mask = _exterior_background_mask(rgb)
    bg_mask = _clear_small_arm_pockets(rgb, bg_mask)

    alpha = np.where(bg_mask, 0, 255).astype(np.uint8)

    # Soften 1-pixel anti-aliased bright fringe touching transparent background
    # Dilate bg_mask by 1 pixel to find boundary pixels
    padded = np.pad(bg_mask, 1, mode="constant", constant_values=True)
    touches_bg = (
        padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
        | padded[:-2, :-2]
        | padded[:-2, 2:]
        | padded[2:, :-2]
        | padded[2:, 2:]
    )
    fringe = (~bg_mask) & touches_bg
    luma = (
        0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    )
    # Near-white halo pixels on the outer edge become proportionally translucent
    soft_halo = fringe & (luma > 180)
    alpha[soft_halo] = np.clip((255.0 - luma[soft_halo]) / (255.0 - 180.0) * 255.0, 0, 255).astype(
        np.uint8
    )

    arr[:, :, 3] = alpha
    out = Image.fromarray(arr)

    # Tightly crop to non-transparent bounding box with small margin
    bbox = out.getbbox()
    if bbox is None:
        return out
    pad = 8
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(out.width, bbox[2] + pad)
    y1 = min(out.height, bbox[3] + pad)
    return out.crop((x0, y0, x1, y1))


def _body_anchor_x(sprite: Image.Image) -> float:
    """Estimate horizontal center of the marshmallow torso (opaque white interior)."""
    arr = np.array(sprite)
    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    white_body = (a > 240) & (r > 235) & (g > 235) & (b > 235)
    ys, xs = np.where(white_body)
    if xs.size == 0:
        return sprite.width / 2.0
    return float(np.median(xs))


def normalize_sprite_canvas(
    sprites: Dict[str, Image.Image],
    canvas_size: Tuple[int, int] = (512, 512),
    bottom_margin: int = 16,
) -> Dict[str, Image.Image]:
    """Place all sprites onto a shared torso-centered, bottom-aligned canvas for jitter-free lip-sync."""
    cw, ch = canvas_size
    max_w = max(img.width for img in sprites.values())
    max_h = max(img.height for img in sprites.values())
    avail_w = cw - 48
    avail_h = ch - bottom_margin - 16
    scale = min(avail_w / max(1, max_w), avail_h / max(1, max_h))

    target_center_x = cw // 2
    normalized: Dict[str, Image.Image] = {}
    for name, img in sprites.items():
        new_w = max(1, int(round(img.width * scale)))
        new_h = max(1, int(round(img.height * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        anchor_x = int(round(_body_anchor_x(resized)))
        paste_x = max(0, min(cw - new_w, target_center_x - anchor_x))
        paste_y = ch - bottom_margin - new_h

        canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        canvas.paste(resized, (paste_x, paste_y), resized)
        normalized[name] = canvas

    return normalized


def extract_sheet(sheet_path: Path, output_dir: Path) -> Dict[str, Path]:
    """Split a 2x2 sprite sheet and save transparent PNG character assets."""
    img = Image.open(sheet_path).convert("RGB")
    w, h = img.size
    mid_x, mid_y = w // 2, h // 2

    quadrants = {
        "char_closed.png": img.crop((0, 0, mid_x, mid_y)),
        "char_open.png": img.crop((mid_x, 0, w, mid_y)),
        "char_neutral.png": img.crop((0, mid_y, mid_x, h)),
        "levelup_char.png": img.crop((mid_x, mid_y, w, h)),
    }

    cleaned = {name: remove_white_background(quad) for name, quad in quadrants.items()}
    normalized = normalize_sprite_canvas(cleaned)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}
    for filename, sprite in normalized.items():
        target = output_dir / filename
        sprite.save(target, format="PNG")
        saved[filename] = target
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract transparent marshmallow PNG sprites from a 2x2 sheet.")
    parser.add_argument("sheet", type=Path, help="Path to the 2x2 sprite sheet image.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assets" / "characters",
        help="Destination directory for extracted transparent PNGs.",
    )
    args = parser.parse_args()

    saved = extract_sheet(args.sheet, args.out_dir)
    for name, path in saved.items():
        print(f"Saved {name}: {path}")


if __name__ == "__main__":
    main()
