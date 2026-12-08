"""YouTube Data API v3 Shorts uploader with headless OAuth2 refresh token support."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from config import Settings
from pipeline.models import NewsItem, ShortsScript

logger = logging.getLogger(__name__)

YOUTUBE_TOKEN_URI = "https://oauth2.googleapis.com/token"
YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
RETRIABLE_HTTP_STATUS = {500, 502, 503, 504}


@dataclass(frozen=True)
class UploadResult:
    """Metadata returned after a successful YouTube Shorts upload."""

    video_id: str
    url: str
    title: str
    privacy_status: str


def build_shorts_title(raw_title: str) -> str:
    """Format YouTube Shorts title with `#Shorts` within YouTube's 100-char limit."""
    cleaned = " ".join(raw_title.split()).strip()
    if "#shorts" not in cleaned.lower():
        suffix = " #Shorts"
        max_base = 100 - len(suffix)
        if len(cleaned) > max_base:
            cleaned = cleaned[: max_base - 1].rstrip() + "…"
        return f"{cleaned}{suffix}"
    if len(cleaned) > 100:
        return cleaned[:99].rstrip() + "…"
    return cleaned


def build_shorts_description(script: ShortsScript, topic: Optional[NewsItem] = None) -> str:
    """Compose a clean Japanese Shorts description with today's Korean vocabulary card."""
    expr = script.korean_expression
    lines: List[str] = [
        script.narration_ja,
        "",
        "【今日の韓国語｜韓国攻略レベル +1】",
        f"・{expr.hangul}（{expr.reading_ja}）",
        f"・意味：{expr.meaning_ja}",
    ]

    if topic is not None and topic.source:
        lines.extend(["", f"参考トピック出典：{topic.source}"])

    # Build clean hashtags from script.tags (deduplicated, max 8)
    hashtags: List[str] = ["#Shorts"]
    seen = {"shorts"}
    for tag in script.tags:
        clean_tag = tag.lstrip("#").replace(" ", "").strip()
        if not clean_tag:
            continue
        key = clean_tag.lower()
        if key in seen:
            continue
        seen.add(key)
        hashtags.append(f"#{clean_tag}")
        if len(hashtags) >= 8:
            break

    lines.extend(["", " ".join(hashtags)])
    return "\n".join(lines)


def sanitize_youtube_tags(raw_tags: List[str], max_total_chars: int = 480) -> List[str]:
    """Deduplicate and cap tags cleanly within YouTube's 500-character combined limit."""
    result: List[str] = []
    seen: set[str] = set()
    total_chars = 0

    for tag in raw_tags:
        cleaned = tag.lstrip("#").strip()
        if not cleaned or cleaned.lower() in seen:
            continue
        # YouTube counts commas/quotes overhead roughly as len + 3
        cost = len(cleaned) + 3
        if total_chars + cost > max_total_chars:
            break
        seen.add(cleaned.lower())
        result.append(cleaned)
        total_chars += cost

    return result


class YouTubeUploader:
    """Uploads composed 9:16 MP4 files to YouTube via Data API v3."""

    def __init__(self, settings: Settings, youtube_service: Optional[Any] = None) -> None:
        self.settings = settings
        self._service = youtube_service

    def _get_service(self) -> Any:
        if self._service is not None:
            return self._service

        self.settings.validate_youtube_config()
        creds = Credentials(
            token=None,
            refresh_token=self.settings.youtube_refresh_token,
            token_uri=YOUTUBE_TOKEN_URI,
            client_id=self.settings.youtube_client_id,
            client_secret=self.settings.youtube_client_secret,
            scopes=[YOUTUBE_UPLOAD_SCOPE],
        )
        creds.refresh(Request())
        self._service = build("youtube", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def upload(
        self,
        *,
        video_path: Path,
        script: ShortsScript,
        topic: Optional[NewsItem] = None,
        privacy_status: Optional[str] = None,
        max_retries: int = 3,
    ) -> UploadResult:
        """Upload `video_path` as a YouTube Short using resumable upload."""
        if not video_path.is_file():
            raise FileNotFoundError(f"Upload video file not found: {video_path}")

        effective_privacy = (privacy_status or self.settings.youtube_privacy_status).strip().lower()
        if effective_privacy not in {"private", "unlisted", "public"}:
            raise ValueError(
                f"Invalid privacy_status: {effective_privacy!r}. Expected private, unlisted, or public."
            )

        title = build_shorts_title(script.title)
        description = build_shorts_description(script, topic=topic)
        tags = sanitize_youtube_tags(script.tags)

        body = {
            "snippet": {
                "title": title,
                "description": description,
                "tags": tags,
                "categoryId": self.settings.youtube_category_id,
                "defaultLanguage": "ja",
                "defaultAudioLanguage": "ja",
            },
            "status": {
                "privacyStatus": effective_privacy,
                "selfDeclaredMadeForKids": False,
            },
        }

        service = self._get_service()
        media = MediaFileUpload(
            str(video_path),
            mimetype="video/mp4",
            chunksize=4 * 1024 * 1024,
            resumable=True,
        )
        request = service.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        logger.info(
            "Uploading %s to YouTube (privacy=%s, title=%r)...",
            video_path.name,
            effective_privacy,
            title,
        )

        response: Optional[dict] = None
        retries = 0
        while response is None:
            try:
                status, response = request.next_chunk()
                if status is not None:
                    logger.info("YouTube upload progress: %d%%", int(status.progress() * 100))
            except HttpError as exc:
                status_code = getattr(exc.resp, "status", None)
                if status_code in RETRIABLE_HTTP_STATUS and retries < max_retries:
                    retries += 1
                    wait_sec = 2**retries
                    logger.warning(
                        "Retriable YouTube HTTP %s error; retrying (%d/%d) in %ds...",
                        status_code,
                        retries,
                        max_retries,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                    continue
                raise

        video_id = str(response.get("id", "")).strip()
        if not video_id:
            raise RuntimeError(f"YouTube upload response did not include a video ID: {response}")

        url = f"https://youtube.com/shorts/{video_id}"
        logger.info("YouTube Shorts uploaded successfully: %s (privacy=%s)", url, effective_privacy)
        return UploadResult(
            video_id=video_id,
            url=url,
            title=title,
            privacy_status=effective_privacy,
        )


def _cli() -> None:
    import argparse
    import json

    from config import load_settings

    parser = argparse.ArgumentParser(
        description="Upload an already-composed Shorts MP4 + script.json directly to YouTube."
    )
    parser.add_argument("--video", type=Path, default=Path("output/output.mp4"), help="Path to MP4 file.")
    parser.add_argument("--script-json", type=Path, default=Path("output/script.json"), help="Path to script.json.")
    parser.add_argument(
        "--privacy",
        choices=["private", "unlisted", "public"],
        default=None,
        help="Override YOUTUBE_PRIVACY_STATUS (default from .env, safe default: private).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    settings = load_settings()
    settings.validate_youtube_config()

    script = ShortsScript.model_validate_json(args.script_json.read_text(encoding="utf-8"))
    uploader = YouTubeUploader(settings)
    result = uploader.upload(
        video_path=args.video,
        script=script,
        privacy_status=args.privacy,
    )
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli()
