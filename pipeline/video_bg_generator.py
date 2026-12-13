"""9:16 marshmallow-protagonist Korean scene video generator (`bg_video.mp4`) via Gemini Omni 1.2 Flash."""

from __future__ import annotations

import base64
import logging
import math
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence

import imageio_ffmpeg
from google import genai
from google.genai import types
from moviepy import VideoFileClip

from config import Settings, load_settings
from pipeline.vertex_client import create_genai_client, is_vertex_enabled

logger = logging.getLogger(__name__)

VALID_RESOLUTIONS = {"360p", "720p", "1080p", "4k"}

_VIDEO_GUARDRAIL = (
    "Shot on 35mm hybrid live-action CGI documentary camera in modern South Korea with realistic physical "
    "lighting, natural shadows, and expressive motion. Keep upper third softly clear for title text and "
    "bottom quarter uncluttered for subtitles. "
    "No dialogue, no overlaid text, no HUD, no subtitles, no watermarks."
)


@dataclass(frozen=True)
class BackgroundVideoAsset:
    """Metadata for a generated 9:16 marshmallow-protagonist scene video."""

    path: Path
    duration_sec: float
    width: int
    height: int
    model: str
    resolution: str


def _mime_for_image(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


MAX_CUMULATIVE_VIDEO_SEC = 30


def plan_video_turn_durations(target_duration_sec: float) -> List[int]:
    """Plan exact legal Gemini Omni 1.2 Flash turn durations (Turn 1: 3-15s, ext: 3-10s, total <= 30s).

    Examples:
        - 12.0s -> [12]
        - 22.0s -> [15, 7]
        - 28.0s -> [15, 10, 3]
        - 30.0s+ -> [15, 10, 5]  (exact 30s max continuous video)
    """
    needed = max(3, min(MAX_CUMULATIVE_VIDEO_SEC, int(math.ceil(target_duration_sec))))
    if needed <= 15:
        return [needed]
    if needed <= 25:
        ext1 = max(3, needed - 15)
        return [15, ext1]
    # 26..30s -> [15, 10, 3..5] (if needed is 26 or 27, split [15, 8, 3] or [15, 9, 3] to keep each ext >= 3s)
    rem = needed - 15
    if rem <= 12:
        ext1 = rem - 3
        ext2 = 3
        return [15, ext1, ext2]
    ext2 = min(10, rem - 10)
    return [15, 10, ext2]


def build_extension_prompt(act_prompt: str, *, act_number: int, is_final_act: bool = False) -> str:
    """Wrap an Act 2 / Act 3 continuation prompt with seamless extension cues."""
    cleaned = act_prompt.strip()
    lowered = cleaned.lower()
    if not any(tok in lowered for tok in ("extend", "continue", "continuing")):
        cleaned = (
            f"Extend this video seamlessly into Act {act_number}, continuing directly from the exact "
            f"final moment, action, and props of the previous act without jumping to an unrelated scene: {cleaned}"
        )
    if (is_final_act or act_number >= 3) and not any(tok in lowered for tok in ("thumbs-up", "thumbs up")):
        cleaned += (
            " SIGNATURE ENDING (final 2.5 seconds): The marshmallow smoothly turns directly to face the camera "
            "with its iconic deadpan half-lidded expression and raises one matte-black hand in a clear, cool "
            "thumbs-up gesture toward the viewer, keeping clean open space right above its head."
        )
    if "strict proportion" not in lowered:
        cleaned += (
            " STRICT PROPORTION & FACE LOCK: Keep the exact same compact chunky wide rounded-square (~1:1 square, "
            "NEVER elongated into a tall narrow cylinder or sausage) matte white marshmallow block from Act 1 as its "
            "ENTIRE head+torso (~65% height) with short matte-black rubber-hose arms from its lower sides and short "
            "straight matte-black legs (~35% height) directly from its bottom. Completely smooth flat white face with "
            "NO nose, NO eyebrows, NO ears, NO cheeks—ONLY the exact two sculpted protruding 3D half-lidded deadpan "
            "eyes and tiny recessed horizontal mouth. NO human neck, NO human shoulders, NO human torso, NO scarves, "
            "NO crossbody straps, NO coats/jackets/sleeves/pants (keep the white square cube 100% bare except optional "
            "hat on top, tiny shoes on black feet, or hand-held item). Gender-neutral, ageless, NO glasses, NO hair/makeup/facial hair."
        )
    if "no dialogue" not in lowered:
        cleaned += " No dialogue, no overlaid text, no HUD, no subtitles, no watermarks."
    return cleaned


def build_final_video_prompt(
    bg_video_prompt: str,
    *,
    has_character_ref: bool = False,
    outfit_prompt: Optional[str] = None,
    include_thumbs_up_ending: bool = False,
) -> str:
    """Reinforce character-reference binding, outfit details, and no-dialogue/no-text rules."""
    cleaned = bg_video_prompt.strip()
    if not cleaned:
        raise ValueError("bg_video_prompt cannot be empty.")

    parts: List[str] = []
    if has_character_ref:
        ref_line = (
            "STRICT CHARACTER & PROPORTION LOCK: Use the EXACT 3D character shown in the reference image as the "
            "consistent protagonist acting inside this real South Korean scene—a compact, cute ~60cm chibi/toy-like "
            "plump wide rounded-square (~1:1 square block, NEVER stretched into a tall narrow cylinder or sausage) "
            "matte off-white marshmallow block (~1.5-head-tall total silhouette) where the "
            "SINGLE white square block IS BOTH its head and entire torso (~65% of total height), with smooth "
            "matte-black rubber-hose tubular arms sprouting directly from the lower sides of the white block and "
            "short straight matte-black tubular legs (~35% of total height) with small rounded black feet sprouting "
            "directly from the flat bottom of the white block. Completely smooth flat white face with NO nose, "
            "NO eyebrows, and NO ears—ONLY the exact two sculpted protruding 3D white half-lidded deadpan eyes "
            "(upper and lower eyelids) and tiny recessed horizontal slightly-parted mouth. "
            "CRITICAL ANTI-HUMAN-BODY RULE: The marshmallow has NO human neck, NO human shoulders, NO human torso, "
            "NO waist, and NO human-length limbs—NEVER put its marshmallow head onto a tall human body or human "
            "mannequin torso, and NEVER put ANY neck, shoulder, or torso wearables on it (NO scarves, NO mufflers, "
            "NO crossbody bags, NO body straps, NO aprons, NO coats, NO jackets, NO shirts, NO sleeves, NO trousers). "
            "Keep the entire white marshmallow cube 100% BARE—allow ONLY zero-torso items: a tiny hat/beanie perched "
            "on top, tiny slippers/shoes/boots on its small black feet, or small items held in its black hands by the "
            "handle (like a small tote bag, mug, or umbrella). Strictly gender-neutral and ageless, clean bare face "
            "(NO glasses, NO sunglasses, NO hair, NO makeup, NO facial hair; use the image as a strict character & "
            "proportion reference, not a literal starting frame)."
        )
        if outfit_prompt and outfit_prompt.strip():
            ref_line += f" Outfit guide across scenes: {outfit_prompt.strip()}."
        parts.append(ref_line)

    parts.append(cleaned)
    lowered = cleaned.lower()
    if include_thumbs_up_ending and not any(tok in lowered for tok in ("thumbs-up", "thumbs up")):
        parts.append(
            "SIGNATURE ENDING (final 3 seconds): The marshmallow smoothly turns directly to face the camera "
            "with its iconic deadpan half-lidded expression (smooth bare white face, NO nose, NO eyebrows, NO glasses) "
            "and raises one matte-black hand in a crisp, clear thumbs-up gesture directly toward the viewer, "
            "keeping generous open headroom right above its square head."
        )
    if not ("no dialogue" in lowered and "no watermark" in lowered):
        parts.append(_VIDEO_GUARDRAIL)

    return "\n\n".join(parts)


def _inspect_video_file(video_path: Path) -> tuple[float, int, int]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Generated video file not found: {video_path}")
    with VideoFileClip(str(video_path)) as clip:
        duration = float(clip.duration or 0.0)
        w, h = int(clip.size[0]), int(clip.size[1])
    if duration <= 0.0:
        raise ValueError(f"Generated video has invalid duration ({duration}s): {video_path}")
    return round(duration, 3), w, h


class BackgroundVideoGenerator:
    """Generates 9:16 moving Korean documentary B-roll clips via Gemini Omni 1.2 Flash."""

    def __init__(self, settings: Settings, client: Optional[Any] = None, timeout_sec: int = 600) -> None:
        self.settings = settings
        self._client = client
        self.timeout_sec = timeout_sec

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        self.settings.validate_gemini_key()
        self._client = genai.Client(
            api_key=self.settings.gemini_api_key,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=self.timeout_sec * 1000,
            ),
        )
        return self._client

    def _upload_reference_image(self, client: Any, ref_path: Path) -> Optional[dict]:
        """Upload character reference image via Gemini Files API (or inline base64 fallback)."""
        if not ref_path.is_file():
            return None
        mime_type = _mime_for_image(ref_path)
        files_api = getattr(client, "files", None)
        upload_fn = getattr(files_api, "upload", None)

        if upload_fn is not None:
            try:
                logger.info("Uploading character reference image %s to Gemini Files API...", ref_path.name)
                uploaded = upload_fn(
                    file=str(ref_path),
                    config=types.UploadFileConfig(display_name=ref_path.name, mime_type=mime_type),
                )
                ref_uri = getattr(uploaded, "uri", None)
                if ref_uri:
                    self._wait_for_file_active(client, str(ref_uri))
                    return {"type": "image", "uri": str(ref_uri), "mime_type": mime_type}
            except Exception as exc:
                logger.warning(
                    "Files API upload failed for %s (%s); falling back to inline base64 reference.",
                    ref_path.name,
                    exc,
                )

        return {
            "type": "image",
            "data": base64.b64encode(ref_path.read_bytes()).decode("utf-8"),
            "mime_type": mime_type,
        }

    def generate(
        self,
        bg_video_prompt: str,
        output_path: Optional[Path] = None,
        *,
        story_acts: Optional[Sequence[str]] = None,
        target_duration_sec: Optional[float] = None,
        character_ref_path: Optional[Path] = None,
        outfit_prompt: Optional[str] = None,
        duration_sec: Optional[int] = None,
        resolution: Optional[str] = None,
        extend_turns: Optional[int] = None,
    ) -> BackgroundVideoAsset:
        """Generate a continuous 9:16 marshmallow-protagonist story video (up to 30s across 3 acts)."""
        ref_path = character_ref_path if character_ref_path is not None else self.settings.assets.char_hero_ref
        has_ref = ref_path is not None and ref_path.is_file()

        acts = [a.strip() for a in (story_acts or []) if a and a.strip()]
        act1_raw = acts[0] if acts else bg_video_prompt
        target_path = (output_path or (self.settings.output_dir / "bg_video.mp4")).resolve()

        res = (resolution or self.settings.gemini_video_resolution).strip().lower()
        if res not in VALID_RESOLUTIONS:
            raise ValueError(
                f"Invalid GEMINI_VIDEO_RESOLUTION {res!r}. Expected one of {sorted(VALID_RESOLUTIONS)}."
            )

        # Vertex AI path: 3-Act Keyframe (gemini-nano-banana-2.1) + Veo 3.1 Fast HD (uses GCP Free Credit)
        if self._client is None and is_vertex_enabled(self.settings):
            return self._generate_vertex_veo(
                bg_video_prompt=bg_video_prompt,
                acts=acts,
                target_path=target_path,
                ref_path=ref_path if has_ref else None,
                outfit_prompt=outfit_prompt,
                resolution=res,
            )

        # Determine per-turn durations: auto-match narration length (up to 30s) OR explicit turn settings
        if target_duration_sec is not None and self.settings.gemini_video_auto_match_duration:
            turn_durations = plan_video_turn_durations(target_duration_sec)
        else:
            dur1 = duration_sec if duration_sec is not None else self.settings.gemini_video_duration_sec
            dur1 = max(3, min(15, int(dur1)))
            turns = extend_turns if extend_turns is not None else self.settings.gemini_video_extend_turns
            turns = max(0, min(2, int(turns)))
            turn_durations = [dur1]
            remaining = MAX_CUMULATIVE_VIDEO_SEC - dur1
            for _ in range(turns):
                if remaining < 3:
                    break
                ext_d = min(10, remaining)
                turn_durations.append(ext_d)
                remaining -= ext_d

        final_act1_prompt = build_final_video_prompt(
            act1_raw,
            has_character_ref=has_ref,
            outfit_prompt=outfit_prompt,
            include_thumbs_up_ending=(len(turn_durations) == 1),
        )

        client = self._get_client()
        input_parts: List[dict] = []
        if has_ref and ref_path is not None:
            ref_part = self._upload_reference_image(client, ref_path)
            if ref_part is not None:
                input_parts.append(ref_part)
        input_parts.append({"type": "text", "text": final_act1_prompt})

        logger.info(
            "Generating 9:16 marshmallow story video via %s (plan=%s -> total=%ds, resolution=%s, ref=%s)...",
            self.settings.gemini_video_model,
            "+".join(f"{d}s" for d in turn_durations),
            sum(turn_durations),
            res,
            ref_path.name if (has_ref and ref_path is not None) else "none",
        )

        # Turn 1: Opening Act (up to 15s)
        interaction = self._run_interaction(
            client,
            model=self.settings.gemini_video_model,
            input_parts=input_parts,
            response_format={
                "type": "video",
                "delivery": "uri",
                "aspect_ratio": self.settings.video.aspect_ratio,
                "resolution": res,
                "duration": f"{turn_durations[0]}s",
            },
        )

        # Turn 2+: Seamless story continuations (Act 2, Act 3) up to 30s total
        for idx, ext_dur in enumerate(turn_durations[1:], start=2):
            prev_id = getattr(interaction, "id", None)
            if not prev_id:
                logger.warning("Cannot extend video to Act %d (missing interaction.id); using previous clip.", idx)
                break

            is_final_act = idx == len(turn_durations)
            if idx - 1 < len(acts):
                ext_prompt = build_extension_prompt(acts[idx - 1], act_number=idx, is_final_act=is_final_act)
            else:
                ext_prompt = build_extension_prompt(
                    "Continue the marshmallow character's everyday Korean experience naturally to a satisfying conclusion.",
                    act_number=idx,
                    is_final_act=is_final_act,
                )

            logger.info("Extending story video to Act %d/%d (+%ds)...", idx, len(turn_durations), ext_dur)
            try:
                interaction = self._run_interaction(
                    client,
                    model=self.settings.gemini_video_model,
                    previous_interaction_id=prev_id,
                    input_parts=[{"type": "text", "text": ext_prompt}],
                    response_format={
                        "type": "video",
                        "delivery": "uri",
                        "resolution": res,
                        "duration": f"{ext_dur}s",
                    },
                )
            except Exception as exc:
                logger.warning(
                    "Act %d extension failed (%s). Keeping completed video from Act %d.",
                    idx,
                    exc,
                    idx - 1,
                )
                break

        output_video = getattr(interaction, "output_video", None)
        if output_video is None:
            raise RuntimeError("Gemini Omni Flash returned no video (`interaction.output_video` is empty).")

        video_bytes: Optional[bytes] = None
        if getattr(output_video, "uri", None):
            video_uri = str(output_video.uri)
            self._wait_for_file_active(client, video_uri)
            logger.info("Downloading generated B-roll MP4 from Gemini Files API...")
            video_bytes = client.files.download(file=video_uri)
        elif getattr(output_video, "data", None):
            video_bytes = base64.b64decode(output_video.data)

        if not video_bytes:
            raise RuntimeError("Gemini Omni Flash returned an empty video payload.")

        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(video_bytes)

        actual_dur, actual_w, actual_h = _inspect_video_file(target_path)
        logger.info(
            "Saved %s (%dx%d, %.2fs, model=%s)",
            target_path.name,
            actual_w,
            actual_h,
            actual_dur,
            self.settings.gemini_video_model,
        )
        return BackgroundVideoAsset(
            path=target_path,
            duration_sec=actual_dur,
            width=actual_w,
            height=actual_h,
            model=self.settings.gemini_video_model,
            resolution=res,
        )

    def _generate_vertex_veo(
        self,
        *,
        bg_video_prompt: str,
        acts: List[str],
        target_path: Path,
        ref_path: Optional[Path],
        outfit_prompt: Optional[str],
        resolution: str,
    ) -> BackgroundVideoAsset:
        """Generate HD 9:16 3-act story video on Vertex AI (Nano Banana keyframes + Veo 3.1 Fast)."""
        veo_res = "1080p" if resolution in {"1080p", "4k"} else "720p"
        raw_dur = int(self.settings.vertex_video_clip_duration_sec)
        clip_dur = 8 if raw_dur >= 8 else (6 if raw_dur >= 6 else 4)
        clip_count = max(1, min(3, int(self.settings.vertex_video_clip_count)))

        # Build exactly `clip_count` act descriptions
        act_prompts: List[str] = []
        if acts:
            act_prompts.extend(acts[:clip_count])
        while len(act_prompts) < clip_count:
            if not act_prompts:
                act_prompts.append(bg_video_prompt)
            elif len(act_prompts) == clip_count - 1:
                act_prompts.append(
                    "The marshmallow character finishes its Korean cultural experience calmly, turns directly "
                    "to face the camera with its signature deadpan half-lidded expression, and raises one "
                    "thin matte-black hand in a clear thumbs-up gesture."
                )
            else:
                act_prompts.append(
                    f"Continue the exact same Korean scene seamlessly from the previous shot: {bg_video_prompt}"
                )

        img_client = create_genai_client(self.settings, location=self.settings.vertex_location)
        vid_client = create_genai_client(self.settings, location=self.settings.vertex_regional_location)

        ref_bytes = ref_path.read_bytes() if (ref_path and ref_path.is_file()) else None
        ref_mime = _mime_for_image(ref_path) if ref_path else "image/png"

        work_dir = target_path.parent / "veo_acts"
        work_dir.mkdir(parents=True, exist_ok=True)
        clip_paths: List[Path] = []

        strict_identity_lock = (
            "EXACT CHARACTER IDENTITY LOCK (MATCH IMAGE 1 PIXEL-FOR-PIXEL): "
            "Use the EXACT 3D character from Reference Image 1—a compact ~60cm chibi matte off-white "
            "rounded-square marshmallow cube (~1:1 square block, ~65% height) with THIN sleek matte-black "
            "rubber-hose tubular arms sprouting from its lower sides and THIN straight matte-black legs (~35% height) "
            "with small rounded black feet. "
            "CRITICAL FACE LOCK (DO NOT CHANGE THE EYES OR EXPRESSION): Keep the EXACT sculpted protruding 3D "
            "HALF-LIDDED SLEEPY DEADPAN EYES with heavy white upper and lower eyelids half-covering the dark pupils, "
            "and the TINY FLAT RECESSED HORIZONTAL DEADPAN MOUTH exactly as in Reference Image 1. "
            "NEVER draw wide-open round eyes, NEVER draw big excited smiling mouths, NEVER draw cartoon eyebrows, "
            "nose, ears, cheeks, glasses, or hair. "
            "CRITICAL BODY LOCK: Keep the white marshmallow cube 100% BARE—NO human neck, NO shoulders, NO torso, "
            "NO clothes, NO scarves, NO coats, NO aprons, NO crossbody straps (ONLY tiny optional hat perched on top, "
            "tiny shoes on feet, or small handheld props in its thin black hands)."
        )
        if outfit_prompt and outfit_prompt.strip():
            strict_identity_lock += f" Optional zero-torso styling cue: {outfit_prompt.strip()}."

        logger.info(
            "Generating %d-act HD 9:16 video on Vertex AI (%s, %s, %ds x %d = %ds)...",
            clip_count,
            self.settings.vertex_video_model,
            veo_res,
            clip_dur,
            clip_count,
            clip_dur * clip_count,
        )

        for idx, act_desc in enumerate(act_prompts, start=1):
            is_final = idx == clip_count

            # Strip any thumbs-up mentions from starting keyframe prompts across ALL acts
            # (thumbs-up MUST ONLY happen dynamically inside Veo's final 2.5s of the last act!)
            cleaned_act_desc = re.sub(
                r"[^.]*\bthumbs?[-\s]?up\b[^.]*\.?",
                "",
                act_desc,
                flags=re.IGNORECASE,
            ).strip() or act_desc

            # 1) Generate fresh, dynamic 9:16 keyframe via Vertex gemini-nano-banana-2.1
            # Pass ONLY marshmallow_ref.png (never prev_kf_bytes!) so every act gets a fresh camera angle & active pose
            kf_contents: List[Any] = []
            if ref_bytes is not None:
                kf_contents.append(types.Part.from_bytes(data=ref_bytes, mime_type=ref_mime))

            if idx == 1:
                shot_framing = (
                    "ACT 1 CAMERA & ACTION POSE (MEDIUM-WIDE HANDS-ON ACTION): "
                    "Capture the marshmallow in an active 3/4 view directly participating hands-on in the Korean "
                    "activity alongside the real Korean props/people, with BOTH thin matte-black hands actively "
                    "engaged in the task (mixing, holding, reaching, operating). "
                    "STRICTLY DO NOT stand stiffly facing straight at the camera and NEVER do a thumbs-up."
                )
            elif not is_final:
                shot_framing = (
                    f"ACT {idx} CAMERA & ACTION POSE (DYNAMIC CLOSE-UP / DIFFERENT SIDE ANGLE): "
                    "Use a noticeably closer, different documentary camera angle focusing tightly on the marshmallow "
                    "actively experiencing/tasting/handling the peak Korean food or cultural detail with its thin "
                    "matte-black hands in motion. "
                    "STRICTLY DO NOT stand stiffly facing straight at the camera and NEVER do a thumbs-up."
                )
            else:
                shot_framing = (
                    f"ACT {idx} CAMERA & ACTION POSE (RESOLUTION SHOT — START IN MOTION, NO THUMBS-UP IN FRAME 1): "
                    "Use a fresh documentary camera angle showing the marshmallow actively completing the final step "
                    "(e.g., sliding a drawer/container/putting down a plate) with generous open headroom above its "
                    "square head. DO NOT draw a thumbs-up in this starting frame—keep both thin black hands engaged "
                    "with the scene so the motion model can smoothly animate the turn-and-thumbs-up only at the end."
                )

            kf_prompt = (
                f"Reference Image 1 is the EXACT character sheet. {strict_identity_lock}\n\n"
                f"{shot_framing}\n\n"
                f"SCENE DESCRIPTION: {cleaned_act_desc}\n"
                "Shot on 35mm live-action hybrid CGI documentary camera in real modern South Korea, realistic "
                "physical lighting and shadows, vertical 9:16 composition, keep upper third softly clear for title "
                "and bottom quarter uncluttered for subtitles. Strictly NO text, NO subtitles, NO HUD, NO watermark."
            )
            kf_contents.append(kf_prompt)

            logger.info(
                "  [Act %d/%d] Generating keyframe via %s @ Vertex %s...",
                idx,
                clip_count,
                self.settings.gemini_image_model,
                self.settings.vertex_location,
            )
            kf_resp = None
            for attempt in range(1, 6):
                try:
                    kf_resp = img_client.models.generate_content(
                        model=self.settings.gemini_image_model,
                        contents=kf_contents,
                        config=types.GenerateContentConfig(
                            response_modalities=["IMAGE"],
                            image_config=types.ImageConfig(aspect_ratio=self.settings.video.aspect_ratio),
                        ),
                    )
                    break
                except Exception as exc:
                    if attempt >= 5 or not any(k in str(exc).lower() for k in ("429", "resource_exhausted", "503", "disconnected")):
                        raise
                    wait_s = 15 * attempt
                    logger.warning("  [Act %d/%d] Keyframe 429/transient error (%s); retrying in %ds...", idx, clip_count, str(exc)[:120], wait_s)
                    time.sleep(wait_s)
            kf_bytes: Optional[bytes] = None
            for cand in getattr(kf_resp, "candidates", None) or []:
                for part in getattr(cand.content, "parts", None) or []:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        kf_bytes = inline.data
                        break
                if kf_bytes:
                    break
            if not kf_bytes:
                raise RuntimeError(f"Vertex keyframe generation returned no bytes for Act {idx}.")

            kf_path = work_dir / f"act{idx}_keyframe.png"
            kf_path.write_bytes(kf_bytes)

            # 1b) Generate matching End Frame (`last_frame`) anchored to BOTH marshmallow_ref & start frame
            # so Veo interpolates strictly between two 100%-locked 3D half-lidded faces (zero eye drift!)
            if is_final:
                end_pose_instruction = (
                    "FINAL END FRAME OF ACT: Keep the EXACT same Korean room, lighting, and camera view as "
                    "Reference Image 2, after the marshmallow finishes closing the drawer/completing the task. "
                    "Now the marshmallow has smoothly turned toward the camera with the EXACT sculpted 3D "
                    "HALF-LIDDED SLEEPY DEADPAN EYES and tiny flat recessed horizontal mouth from Reference Image 1 "
                    "(NO eyebrows, NO flat dot eyes, NO open smile) and raises one thin matte-black hand in a "
                    "crisp thumbs-up gesture, keeping clean open headroom above its square head."
                )
            else:
                end_pose_instruction = (
                    "END FRAME OF THIS 8-SECOND ACTION SHOT: Keep the EXACT same Korean room, background people, "
                    "lighting, camera angle, and seated/active posture as Reference Image 2, just 6 seconds later "
                    "in the same continuous hands-on motion (slightly advanced hand/prop motion while still focused "
                    "on the food/activity, looking toward the task). Keep the EXACT sculpted 3D HALF-LIDDED SLEEPY "
                    "DEADPAN EYES and tiny flat recessed horizontal mouth from Reference Image 1—strictly identical "
                    "3D white eyelids, zero eyebrows, zero open smile."
                )

            end_kf_contents: List[Any] = []
            if ref_bytes is not None:
                end_kf_contents.append(types.Part.from_bytes(data=ref_bytes, mime_type=ref_mime))
            end_kf_contents.append(types.Part.from_bytes(data=kf_bytes, mime_type="image/png"))
            end_kf_contents.append(
                f"Reference Image 1 is the EXACT character sheet; Reference Image 2 is the starting frame of this "
                f"shot. {strict_identity_lock}\n\n{end_pose_instruction}\n"
                "Vertical 9:16 35mm documentary photograph matching Reference Image 2 seamlessly. "
                "Strictly NO text, NO subtitles, NO HUD, NO watermark."
            )
            logger.info(
                "  [Act %d/%d] Generating end-frame anchor via %s @ Vertex %s...",
                idx,
                clip_count,
                self.settings.gemini_image_model,
                self.settings.vertex_location,
            )
            end_kf_bytes: Optional[bytes] = None
            try:
                end_resp = None
                for attempt in range(1, 6):
                    try:
                        end_resp = img_client.models.generate_content(
                            model=self.settings.gemini_image_model,
                            contents=end_kf_contents,
                            config=types.GenerateContentConfig(
                                response_modalities=["IMAGE"],
                                image_config=types.ImageConfig(aspect_ratio=self.settings.video.aspect_ratio),
                            ),
                        )
                        break
                    except Exception as exc:
                        if attempt >= 5 or not any(k in str(exc).lower() for k in ("429", "resource_exhausted", "503", "disconnected")):
                            raise
                        wait_s = 15 * attempt
                        logger.warning("  [Act %d/%d] End-frame 429/transient error (%s); retrying in %ds...", idx, clip_count, str(exc)[:120], wait_s)
                        time.sleep(wait_s)
                for cand in getattr(end_resp, "candidates", None) or []:
                    for part in getattr(cand.content, "parts", None) or []:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            end_kf_bytes = inline.data
                            break
                    if end_kf_bytes:
                        break
                if end_kf_bytes:
                    (work_dir / f"act{idx}_end_keyframe.png").write_bytes(end_kf_bytes)
            except Exception as exc:
                logger.warning("  [Act %d/%d] End-frame generation skipped (%s).", idx, clip_count, exc)

            # 2) Animate Start -> End frame via Vertex Veo 3.1 Fast with strict negative_prompt
            # (NEVER put forbidden words like "thumbs-up" or "facing camera" inside non-final positive prompts!)
            if is_final:
                veo_motion = (
                    "Smooth continuous motion from the starting frame to the ending frame: first actively "
                    "finishing the task with its thin matte-black hands, then calmly turning toward the camera "
                    "while keeping its exact sculpted 3D white half-lidded deadpan eyelids and tiny flat mouth "
                    "100% unchanged, raising one thin matte-black hand in a steady thumbs-up gesture."
                )
                neg_prompt = (
                    "flat 2D black dot eyes, round cartoon eyes, anime eyes, floating eyebrows, eyebrows, "
                    "wide open smiling mouth, open red mouth, teeth, nose, ears, changing face, morphing face, "
                    "morphing eyes, losing 3D white eyelids, text, subtitles, watermark"
                )
            else:
                veo_motion = (
                    "Smooth continuous hands-on motion from the starting frame to the ending frame: the marshmallow "
                    "remains focused on the Korean activity with steady, lively motion of its thin matte-black "
                    "hands interacting with the food and props alongside the scene, gentle realistic documentary "
                    "camera movement. Preserve the exact sculpted 3D white half-lidded deadpan eyelids and tiny "
                    "flat mouth identically on every single frame."
                )
                neg_prompt = (
                    "thumbs up, thumbs-up gesture, turning to camera, staring at camera, standing up suddenly, "
                    "flat 2D black dot eyes, round cartoon eyes, anime eyes, floating eyebrows, eyebrows, "
                    "wide open smiling mouth, open red mouth, teeth, nose, ears, changing face, morphing face, "
                    "morphing eyes, losing 3D white eyelids, text, subtitles, watermark"
                )

            veo_prompt = (
                f"35mm documentary live-action CGI video: {cleaned_act_desc}. {veo_motion} "
                "Keep the exact matte off-white rounded-square marshmallow block, sculpted 3D half-lidded "
                "deadpan eyes, tiny flat mouth, and thin matte-black limbs 100% consistent across all frames."
            )
            logger.info(
                "  [Act %d/%d] Rendering %ds %s clip via %s @ Vertex %s (last_frame=%s)...",
                idx,
                clip_count,
                clip_dur,
                veo_res,
                self.settings.vertex_video_model,
                self.settings.vertex_regional_location,
                "yes" if end_kf_bytes else "no",
            )
            t0 = time.monotonic()
            veo_config_kwargs: dict[str, Any] = {
                "aspect_ratio": self.settings.video.aspect_ratio,
                "resolution": veo_res,
                "duration_seconds": clip_dur,
                "number_of_videos": 1,
                "generate_audio": False,
                "negative_prompt": neg_prompt,
            }
            if end_kf_bytes:
                veo_config_kwargs["last_frame"] = types.Image(image_bytes=end_kf_bytes, mime_type="image/png")

            op = vid_client.models.generate_videos(
                model=self.settings.vertex_video_model,
                source=types.GenerateVideosSource(
                    prompt=veo_prompt,
                    image=types.Image(image_bytes=kf_bytes, mime_type="image/png"),
                ),
                config=types.GenerateVideosConfig(**veo_config_kwargs),
            )
            deadline = t0 + self.timeout_sec
            while not op.done:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Veo Act {idx} timed out after {self.timeout_sec}s.")
                time.sleep(5)
                op = vid_client.operations.get(op)

            if getattr(op, "error", None):
                raise RuntimeError(f"Vertex Veo Act {idx} failed: {op.error}")

            resp = getattr(op, "response", None) or getattr(op, "result", None)
            gen_videos = getattr(resp, "generated_videos", None) or []
            if not gen_videos:
                raise RuntimeError(f"Vertex Veo Act {idx} returned no videos.")
            vid_bytes = getattr(gen_videos[0].video, "video_bytes", None)
            if not vid_bytes:
                raise RuntimeError(f"Vertex Veo Act {idx} returned empty video_bytes.")

            clip_path = work_dir / f"act{idx}_clip.mp4"
            clip_path.write_bytes(vid_bytes)
            clip_paths.append(clip_path)
            logger.info(
                "  [Act %d/%d] Clip saved (%s, %.1fs render time).",
                idx,
                clip_count,
                clip_path.name,
                time.monotonic() - t0,
            )

        # 3) Stitch act clips cleanly into a single 30fps MP4
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if len(clip_paths) == 1:
            target_path.write_bytes(clip_paths[0].read_bytes())
        else:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            concat_list = work_dir / "concat.txt"
            concat_lines = [
                f"file '{p.resolve().as_posix()}'" for p in clip_paths
            ]
            concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-r",
                str(self.settings.video.fps),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(target_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg Veo clip stitching failed: {proc.stderr.strip()}")

        actual_dur, actual_w, actual_h = _inspect_video_file(target_path)
        logger.info(
            "Saved Vertex Veo story video %s (%dx%d, %.2fs, model=%s)",
            target_path.name,
            actual_w,
            actual_h,
            actual_dur,
            self.settings.vertex_video_model,
        )
        return BackgroundVideoAsset(
            path=target_path,
            duration_sec=actual_dur,
            width=actual_w,
            height=actual_h,
            model=self.settings.vertex_video_model,
            resolution=veo_res,
        )

    def _run_interaction(
        self,
        client: Any,
        *,
        model: str,
        input_parts: list[dict],
        response_format: dict,
        previous_interaction_id: Optional[str] = None,
        poll_interval_sec: float = 5.0,
    ) -> Any:
        """Execute a video interaction using background polling (or SSE fallback) to prevent idle disconnects."""
        base_kwargs: dict[str, Any] = {
            "model": model,
            "input": input_parts,
            "response_format": response_format,
        }
        if previous_interaction_id:
            base_kwargs["previous_interaction_id"] = previous_interaction_id

        # 1) Preferred: asynchronous background execution + polling (immune to 60s HTTP disconnects)
        if hasattr(client.interactions, "get"):
            try:
                created = client.interactions.create(**base_kwargs, background=True)
                return self._poll_interaction_until_done(
                    client, created, poll_interval_sec=poll_interval_sec
                )
            except Exception as exc:
                err_str = str(exc).lower()
                # If background=True is rejected as unsupported by this model, fall through to SSE stream
                if any(tok in err_str for tok in ("background", "invalid_argument", "400", "unsupported")):
                    logger.info(
                        "background=True not accepted (%s); switching to SSE streaming...", exc
                    )
                else:
                    raise

        # 2) Fallback: SSE streaming keeps the HTTP connection alive while the server renders video
        try:
            stream = client.interactions.create(**base_kwargs, stream=True)
            final_interaction: Any = None
            for event in stream:
                ev_type = getattr(event, "event_type", "")
                if ev_type == "interaction.completed":
                    final_interaction = getattr(event, "interaction", None)
                elif ev_type == "interaction.status_update":
                    inter = getattr(event, "interaction", None)
                    if getattr(inter, "status", "") == "failed":
                        raise RuntimeError(f"Video generation failed: {getattr(inter, 'error', inter)}")
            if final_interaction is not None:
                return final_interaction
        except TypeError:
            # Simple mock clients that don't accept stream/background kwargs
            pass

        # 3) Last resort: direct synchronous call
        return client.interactions.create(**base_kwargs)

    def _poll_interaction_until_done(
        self,
        client: Any,
        interaction: Any,
        *,
        poll_interval_sec: float = 5.0,
    ) -> Any:
        """Poll `client.interactions.get(id)` until completed or failed."""
        status = str(getattr(interaction, "status", "") or "").lower()
        if not status or status == "completed":
            return interaction

        inter_id = getattr(interaction, "id", None)
        if not inter_id:
            return interaction

        logger.info("Video job queued (interaction_id=%s, status=%s). Polling...", inter_id, status)
        deadline = time.monotonic() + self.timeout_sec
        while time.monotonic() < deadline:
            if status == "completed":
                return interaction
            if status in {"failed", "cancelled"}:
                raise RuntimeError(
                    f"Video generation {status} (id={inter_id}): {getattr(interaction, 'error', 'unknown error')}"
                )
            time.sleep(poll_interval_sec)
            interaction = client.interactions.get(inter_id)
            status = str(getattr(interaction, "status", "") or "").lower()
            logger.info("Polling video job %s -> status=%s", inter_id, status)

        raise TimeoutError(f"Video generation timed out after {self.timeout_sec}s (id={inter_id}).")


    def _wait_for_file_active(
        self, client: Any, video_uri: str, *, poll_interval_sec: float = 3.0, max_wait_sec: float = 120.0
    ) -> None:
        """Poll Gemini Files API until a URI-delivered video reaches ACTIVE state."""
        files_api = getattr(client, "files", None)
        get_fn = getattr(files_api, "get", None)
        if get_fn is None:
            return

        match = re.search(r"files/([a-zA-Z0-9_-]+)", video_uri)
        if not match:
            return
        file_name = f"files/{match.group(1)}"

        deadline = time.monotonic() + max_wait_sec
        while time.monotonic() < deadline:
            try:
                info = get_fn(name=file_name)
            except Exception as exc:
                logger.debug("Skipping file state poll for %s: %s", file_name, exc)
                return
            state_obj = getattr(info, "state", None)
            state_name = str(getattr(state_obj, "name", state_obj or "")).upper()
            if not state_name or "ACTIVE" in state_name:
                return
            if "FAILED" in state_name:
                raise RuntimeError(f"Generated video file processing failed ({file_name}).")
            logger.info("Waiting for generated video file %s (state=%s)...", file_name, state_name)
            time.sleep(poll_interval_sec)


def _cli() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Generate 3-act ~30s marshmallow-protagonist Korean story video (`bg_video.mp4`)."
    )
    parser.add_argument("--script-json", type=Path, default=None, help="Optional ShortsScript JSON to read 3 acts from.")
    parser.add_argument(
        "--target-duration",
        type=float,
        default=30.0,
        help="Target video length in seconds (auto-plans turns up to 30s, default: 30).",
    )
    parser.add_argument(
        "--outfit",
        type=str,
        default=(
            "Act 1-2 at home: completely bare plump white marshmallow block wearing only tiny cozy slippers on its small black feet; "
            "Act 3 leaving for work: completely bare white marshmallow block wearing a simple navy knit beanie perched on top, "
            "tiny dark boots on its small black feet, and carrying a small canvas tote bag by the handle in one black hand. "
            "NO scarf, NO crossbody strap, NO human torso, NO coats/shirts/pants, gender-neutral, ageless, no glasses."
        ),
        help="Optional scene-by-scene seasonal/situational outfit guide.",
    )
    parser.add_argument("--ref-image", type=Path, default=None, help="Optional character reference image path.")
    parser.add_argument("--resolution", choices=sorted(VALID_RESOLUTIONS), default=None, help="Output resolution.")
    parser.add_argument("--out", type=Path, default=None, help="Output MP4 path (default: output/bg_video.mp4).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()
    settings.ensure_runtime_dirs()

    default_acts = [
        (
            "[0-5s] Inside a cozy modern South Korean apartment bedroom before sunrise, the cute 3D white "
            "marshmallow character (bare face, no glasses) wearing cozy striped winter flannel pajamas sits up in bed "
            "and looks out the tall bedroom window at the dark pre-dawn Seoul skyline confirming it is still early dawn. "
            "[5-10s] Still in cozy pajamas and slippers, the marshmallow hops out of bed and walks across the quiet dimly "
            "lit living room toward the apartment entrance. "
            "[10-15s] Reaching the sleek Korean digital door lock, the marshmallow opens the front door and spots "
            "a neatly sealed dawn-delivery parcel box waiting on the hallway doormat. "
            "No dialogue, no overlaid text, no HUD, no watermarks."
        ),
        (
            "[0-5s] Continuing seamlessly in the same cozy pajamas, the marshmallow carries the dawn-delivery box into "
            "the warm kitchen, places it on the table, and opens the flaps to reveal fresh Korean vegetables, fruit, and milk. "
            "[5-10s] The marshmallow cheerfully puts fresh groceries into the refrigerator and quickly prepares a warm "
            "breakfast at the kitchen counter. No glasses, no dialogue, no overlaid text, no HUD, no watermarks."
        ),
        (
            "[0-5s] Continuing seamlessly as bright morning sunlight fills the apartment, the marshmallow finishes "
            "breakfast and transitions into neat winter commuter attire—wearing a tailored navy coat, warm cream knitted "
            "scarf, and small work bag (no glasses)—and steps happily out the front door ready for work. "
            "No dialogue, no overlaid text, no HUD, no watermarks."
        ),
    ]

    outfit = args.outfit
    story_acts = default_acts
    if args.script_json and args.script_json.is_file():
        payload = json.loads(args.script_json.read_text(encoding="utf-8"))
        if payload.get("video_story_acts"):
            story_acts = payload["video_story_acts"]
        elif payload.get("bg_video_prompt"):
            story_acts = [payload["bg_video_prompt"]]
        outfit = payload.get("character_outfit_prompt") or outfit

    gen = BackgroundVideoGenerator(settings)
    asset = gen.generate(
        story_acts[0],
        output_path=args.out,
        story_acts=story_acts,
        target_duration_sec=args.target_duration,
        character_ref_path=args.ref_image,
        outfit_prompt=outfit,
        resolution=args.resolution,
    )
    print(f"Saved: {asset.path} | {asset.width}x{asset.height} | {asset.duration_sec:.2f}s | {asset.model}")


if __name__ == "__main__":
    _cli()
