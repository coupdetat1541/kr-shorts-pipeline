"""Shared Vertex AI / Gemini API client factory.

Supports:
- Local Service Account JSON file (`vertex_key.json` or `GOOGLE_APPLICATION_CREDENTIALS`)
- CI/CD inline JSON secret (`GOOGLE_APPLICATION_CREDENTIALS_JSON` in GitHub Actions)
- Explicit backend selection via `GEMINI_BACKEND` (`vertex` | `api_key` | `auto`)
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple

from google import genai
from google.oauth2 import service_account

from config import Settings

logger = logging.getLogger(__name__)

_CLOUD_PLATFORM_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)
_CACHED_TEMP_KEY_PATH: Optional[Path] = None


def resolve_vertex_credentials_info(settings: Settings) -> Optional[Tuple[dict[str, Any], str]]:
    """Return `(service_account_info_dict, project_id)` when Vertex credentials are available."""
    raw_json = (settings.vertex_credentials_json or "").strip()
    if raw_json:
        info = _parse_vertex_credentials_json(raw_json)
        project_id = (settings.vertex_project_id or str(info.get("project_id", ""))).strip()
        if not project_id:
            raise ValueError("GOOGLE_APPLICATION_CREDENTIALS_JSON에 project_id가 없습니다.")
        return info, project_id

    candidate_paths: list[Path] = []
    env_cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if env_cred_path:
        candidate_paths.append(Path(env_cred_path))
    if settings.vertex_credentials_path:
        candidate_paths.append(Path(settings.vertex_credentials_path))

    for path in candidate_paths:
        if path.is_file():
            info = json.loads(path.read_text(encoding="utf-8"))
            project_id = (settings.vertex_project_id or str(info.get("project_id", ""))).strip()
            if not project_id:
                raise ValueError(f"{path}에 project_id가 없습니다.")
            return info, project_id

    return None


def is_vertex_enabled(settings: Settings) -> bool:
    """Return True if this run should call Gemini/Veo via Vertex AI (GCP credit billing)."""
    mode = (settings.gemini_backend or "auto").strip().lower()
    if mode == "api_key":
        return False
    if mode == "vertex":
        if resolve_vertex_credentials_info(settings) is None:
            raise EnvironmentError(
                "GEMINI_BACKEND=vertex로 설정되었지만 Vertex AI 서비스 계정 키(`vertex_key.json` 또는 "
                "`GOOGLE_APPLICATION_CREDENTIALS_JSON`)를 찾을 수 없습니다."
            )
        return True
    # auto: prefer Vertex AI whenever valid service account credentials exist
    return resolve_vertex_credentials_info(settings) is not None


def _parse_vertex_credentials_json(raw_json: str) -> dict[str, Any]:
    """Parse the service-account JSON secret (tolerates BOM / surrounding spaces / base64-encoded JSON).

    An invalid value fails loudly on purpose: silently falling back to the AI Studio API key would bill the card.
    """
    text = (raw_json or "").strip().lstrip("\ufeff").strip()
    if not text.startswith("{"):
        try:
            compact = "".join(text.split())  # tolerate line-wrapped base64
            decoded = base64.b64decode(compact, validate=True).decode("utf-8").strip()
            if decoded.startswith("{"):
                text = decoded
        except (binascii.Error, UnicodeDecodeError, ValueError):
            pass
    try:
        info = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"GOOGLE_APPLICATION_CREDENTIALS_JSON 시크릿이 올바른 JSON이 아닙니다 ({exc}). "
            f"[진단: 길이={len(text)}자, 줄수={text.count(chr(10)) + 1}, 시작 3글자={text[:3]!r}] "
            "카드 결제 방지를 위해 중단합니다. vertex_key.json 전체 내용을 다시 붙여넣어 주세요."
        ) from exc
    if not isinstance(info, dict):
        raise ValueError("GOOGLE_APPLICATION_CREDENTIALS_JSON 시크릿은 JSON 객체여야 합니다.")
    return info


def _build_vertex_credentials(info: dict[str, Any]) -> Any:
    return service_account.Credentials.from_service_account_info(
        info,
        scopes=list(_CLOUD_PLATFORM_SCOPES),
    )


def create_genai_client(
    settings: Settings,
    *,
    location: Optional[str] = None,
    api_version: Optional[str] = None,
    force_vertex: bool = False,
) -> genai.Client:
    """Create a configured `google.genai.Client` targeting Vertex AI or AI Studio API key."""
    use_vertex = force_vertex or is_vertex_enabled(settings)
    http_options = {"api_version": api_version} if api_version else None

    if use_vertex:
        resolved = resolve_vertex_credentials_info(settings)
        if resolved is None:
            raise EnvironmentError(
                "Vertex AI 서비스 계정 키(`vertex_key.json` 또는 `GOOGLE_APPLICATION_CREDENTIALS_JSON`)가 필요합니다."
            )
        info, project_id = resolved
        creds = _build_vertex_credentials(info)
        loc = (location or settings.vertex_location or "global").strip()
        kwargs: dict[str, Any] = {
            "vertexai": True,
            "project": project_id,
            "location": loc,
            "credentials": creds,
        }
        if http_options:
            kwargs["http_options"] = http_options
        logger.debug("Created Vertex AI genai.Client (project=%s, location=%s)", project_id, loc)
        return genai.Client(**kwargs)

    settings.validate_gemini_key()
    kwargs = {"api_key": settings.gemini_api_key}
    if http_options:
        kwargs["http_options"] = http_options
    return genai.Client(**kwargs)
