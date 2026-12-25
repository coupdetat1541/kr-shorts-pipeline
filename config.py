"""Centralized configuration for the Korean Observation YouTube Shorts pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# Default Korean lived-in everyday culture, unspoken rules, manners & real-life empathy RSS feeds
# (Focused on relatable daily experiences, subtle cultural quirks, and lived realities rather than PR ads.)
DEFAULT_RSS_FEEDS: Tuple[str, ...] = (
    # 1. 한국 생활 리얼 에티켓 · 암묵적 룰 · 불편 · 공감 (지하철·버스·키오스크·웨이팅·노키즈존·빨리빨리)
    "https://news.google.com/rss/search?q=%28%EC%A7%80%ED%95%98%EC%B2%A0+OR+%EB%B2%84%EC%8A%A4+OR+%ED%82%A4%EC%98%A4%EC%8A%A4%ED%81%AC+OR+%EB%AC%B4%EC%9D%B8%EB%A7%A4%EC%9E%A5+OR+%EC%9B%A8%EC%9D%B4%ED%8C%85+OR+%EB%B8%8C%EB%A0%88%EC%9D%B4%ED%81%AC%ED%83%80%EC%9E%84+OR+%EB%85%B8%ED%82%A4%EC%A6%88%EC%A1%B4%29+%28%EB%A7%A4%EB%84%88+OR+%EC%97%90%ED%8B%B0%EC%BC%93+OR+%EB%88%88%EC%B9%98+OR+%EB%B6%88%ED%8E%B8+OR+%EB%AC%B8%ED%99%94+OR+%EC%9D%BC%EC%83%81%29+when:7d&hl=ko&gl=KR&ceid=KR:ko",
    # 2. 식당 · 카페 현실 문화 & 암묵적 규칙 (혼밥·카공·자리맡기·셀프바·1인1메뉴·얼죽아·배달비·반찬)
    "https://news.google.com/rss/search?q=%ED%95%9C%EA%B5%AD+%28%ED%98%BC%EB%B0%A5+OR+%EC%B9%B4%EA%B3%B5+OR+%EC%9E%90%EB%A6%AC%EB%A7%A1%EA%B8%B0+OR+%EC%85%80%ED%94%84%EB%B0%94+OR+1%EC%9D%B81%EB%A9%94%EB%89%B4+OR+%EC%96%BC%EC%A3%BD%EC%95%84+OR+%EB%B0%B0%EB%8B%AC%EB%B9%84+OR+%EB%B0%98%EC%B0%AC%29+%28%EB%AC%B8%ED%99%94+OR+%EB%A7%A4%EB%84%88+OR+%EC%97%90%ED%8B%B0%EC%BC%93+OR+%EC%9D%BC%EC%83%81+OR+%ED%98%84%EC%8B%A4+OR+%EC%8A%B5%EA%B4%80%29+when:7d&hl=ko&gl=KR&ceid=KR:ko",
    # 3. 한국 생활 습관 · 주거 · 계절 · 결제 현실 (빨리빨리·현금없는·새벽배송·온돌·난방·분리수거·찜질방·인생네컷)
    "https://news.google.com/rss/search?q=%ED%95%9C%EA%B5%AD+%28%EB%B9%A8%EB%A6%AC%EB%B9%A8%EB%A6%AC+OR+%ED%98%84%EA%B8%88%EC%97%86%EB%8A%94+OR+%EC%83%88%EB%B2%BD%EB%B0%B0%EC%86%A1+OR+%EC%98%A8%EB%8F%8C+OR+%EB%82%9C%EB%B0%A9+OR+%EB%B6%84%EB%A6%AC%EC%88%98%EA%B1%B0+OR+%EC%B0%9C%EC%A7%88%EB%B0%A9+OR+%EC%9D%B8%EC%83%9D%EB%84%A4%EC%BB%B7%29+%28%EB%AC%B8%ED%99%94+OR+%EC%9D%BC%EC%83%81+OR+%EC%83%9D%ED%99%9C+OR+%EC%8A%B5%EA%B4%80+OR+%ED%98%84%EC%8B%A4%29+when:7d&hl=ko&gl=KR&ceid=KR:ko",
    # 4. 서울 로컬 풍경 · 전통시장 · 한옥카페 · 성수/안국 리얼 체감 (웨이팅·분위기·일상 풍경)
    "https://news.google.com/rss/search?q=%28%EC%84%B1%EC%88%98%EB%8F%99+OR+%EC%95%88%EA%B5%AD+OR+%EA%B4%91%EC%9E%A5%EC%8B%9C%EC%9E%A5+OR+%EB%A7%9D%EC%9B%90%EC%8B%9C%EC%9E%A5+OR+%ED%95%9C%EC%98%A5%EC%B9%B4%ED%8E%98+OR+%EB%B6%95%EC%96%B4%EB%B9%B5+OR+%ED%98%B8%EB%96%A1%29+%28%EC%9B%A8%EC%9D%B4%ED%8C%85+OR+%EC%9D%BC%EC%83%81+OR+%EB%AC%B8%ED%99%94+OR+%ED%92%8D%EA%B2%BD+OR+%ED%98%84%EC%8B%A4%29+when:7d&hl=ko&gl=KR&ceid=KR:ko",
    # 5. 올리브영 · 다이소 · 편의점 리얼 소비 습관 (단순 신상 홍보 제외, 생활 패턴 중심)
    "https://news.google.com/rss/search?q=%28%EC%98%AC%EB%A6%AC%EB%B8%8C%EC%98%81+OR+%EB%8B%A4%EC%9D%B4%EC%86%8C+OR+%ED%8E%B8%EC%9D%98%EC%A0%90%29+%28%EC%83%9D%ED%99%9C+OR+%EC%8A%B5%EA%B4%80+OR+%ED%98%BC%EB%B0%A5+OR+%EC%95%BC%EC%8B%9D+OR+1%2B1+OR+%EC%9E%90%EC%B7%A8+OR+%EC%9D%BC%EC%83%81%29+when:7d&hl=ko&gl=KR&ceid=KR:ko",
)


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _parse_csv_env(name: str, default: Tuple[str, ...]) -> Tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    items = tuple(item.strip() for item in raw.split(",") if item.strip())
    return items or default


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got: {raw!r}") from exc


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got: {raw!r}") from exc


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean, got: {raw!r}")


@dataclass(frozen=True)
class VideoSpec:
    """Fixed YouTube Shorts 9:16 video specification."""

    width: int = 1080
    height: int = 1920
    fps: int = 30
    aspect_ratio: str = "9:16"
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    levelup_duration_sec: float = 1.5


@dataclass(frozen=True)
class AssetPaths:
    """Paths for static character sprites, reference images, ending audio, and subtitle font."""

    char_closed: Path
    char_open: Path
    char_levelup: Path
    char_ref_sheet: Path
    char_style_ref: Path
    char_hero_ref: Path
    levelup_audio: Path
    subtitle_font: Path

    def missing_assets(self) -> List[Tuple[str, Path]]:
        """Return list of (asset_name, path) that do not currently exist on disk."""
        candidates = [
            ("char_closed (입 닫힘 투명 PNG)", self.char_closed),
            ("char_open (입 열림 투명 PNG)", self.char_open),
            ("char_levelup (레벨업 투명 PNG)", self.char_levelup),
            ("levelup_audio (마지막 1.5초 고정 SFX)", self.levelup_audio),
            ("subtitle_font (일본어 테ロップ 폰트)", self.subtitle_font),
        ]
        return [(name, path) for name, path in candidates if not path.is_file()]


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables and defaults."""

    # Project directories
    project_root: Path = PROJECT_ROOT
    output_dir: Path = field(default_factory=lambda: _resolve_path(os.getenv("OUTPUT_DIR", "output")))
    history_file: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("HISTORY_FILE", "data/published_history.json"))
    )

    # Gemini API / Vertex AI backend settings
    # "auto": prefers Vertex AI (GCP Free Credit) when vertex_key.json or GOOGLE_APPLICATION_CREDENTIALS_JSON exists
    # "vertex": force Vertex AI | "api_key": force AI Studio Developer API
    gemini_backend: str = field(
        default_factory=lambda: os.getenv("GEMINI_BACKEND", "auto").strip().lower()
    )
    vertex_credentials_path: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("VERTEX_CREDENTIALS_PATH", "vertex_key.json"))
    )
    vertex_credentials_json: str = field(
        default_factory=lambda: os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON", "").strip()
    )
    vertex_project_id: str = field(
        default_factory=lambda: os.getenv("VERTEX_PROJECT_ID", "").strip()
    )
    vertex_location: str = field(
        default_factory=lambda: os.getenv("VERTEX_LOCATION", "global").strip()
    )
    vertex_regional_location: str = field(
        default_factory=lambda: os.getenv("VERTEX_REGIONAL_LOCATION", "us-central1").strip()
    )
    vertex_tts_model: str = field(
        default_factory=lambda: os.getenv("VERTEX_TTS_MODEL", "gemini-2.5-flash-tts").strip()
    )
    vertex_video_model: str = field(
        default_factory=lambda: os.getenv("VERTEX_VIDEO_MODEL", "veo-3.1-fast-generate-001").strip()
    )
    vertex_video_clip_duration_sec: int = field(
        default_factory=lambda: _parse_int_env("VERTEX_VIDEO_CLIP_DURATION_SEC", 8)
    )
    vertex_video_clip_count: int = field(
        default_factory=lambda: _parse_int_env("VERTEX_VIDEO_CLIP_COUNT", 3)
    )
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_script_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_SCRIPT_MODEL", "gemini-4-hydrogen").strip()
    )
    gemini_tts_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip()
    )
    gemini_tts_voice: str = field(
        default_factory=lambda: os.getenv("GEMINI_TTS_VOICE", "Alnilam").strip()
    )
    gemini_tts_style: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_TTS_STYLE",
            (
                "crisp, articulate Japanese TV news anchor and documentary reporter tone, "
                "clear diction, brisk professional newsroom pace, objective and composed, "
                "never sleepy or drowsy"
            ),
        ).strip()
    )
    gemini_kr_tts_voices: Tuple[str, ...] = field(
        default_factory=lambda: _parse_csv_env("GEMINI_KR_TTS_VOICES", ("Alnilam", "Erinome"))
    )
    gemini_kr_tts_style: str = field(
        default_factory=lambda: os.getenv(
            "GEMINI_KR_TTS_STYLE",
            (
                "clear, crisp native Korean language teacher pronouncing a Korean word or phrase "
                "distinctly at a learner-friendly pace with standard Seoul accent"
            ),
        ).strip()
    )
    korean_lesson_repeats: int = field(
        default_factory=lambda: _parse_int_env("KOREAN_LESSON_REPEATS", 2)
    )
    korean_lesson_pause_sec: float = field(
        default_factory=lambda: _parse_float_env("KOREAN_LESSON_PAUSE_SEC", 0.45)
    )
    gemini_image_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1").strip()
    )
    gemini_image_size: str = field(
        default_factory=lambda: os.getenv("GEMINI_IMAGE_SIZE", "2K").strip().upper()
    )
    # Background visual mode: "video" (Gemini Omni 1.2 Flash live B-roll) | "image" (static bg.png)
    bg_mode: str = field(
        default_factory=lambda: os.getenv("BG_MODE", "video").strip().lower()
    )
    gemini_video_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_VIDEO_MODEL", "gemini-omni-1.2-flash").strip()
    )
    gemini_video_resolution: str = field(
        default_factory=lambda: os.getenv("GEMINI_VIDEO_RESOLUTION", "720p").strip().lower()
    )
    gemini_video_duration_sec: int = field(
        default_factory=lambda: _parse_int_env("GEMINI_VIDEO_DURATION_SEC", 15)
    )
    gemini_video_auto_match_duration: bool = field(
        default_factory=lambda: _parse_bool_env("GEMINI_VIDEO_AUTO_MATCH_DURATION", False)
    )
    gemini_video_extend_turns: int = field(
        default_factory=lambda: _parse_int_env("GEMINI_VIDEO_EXTEND_TURNS", 0)
    )
    bg_video_ambient_volume: float = field(
        default_factory=lambda: _parse_float_env("BG_VIDEO_AMBIENT_VOLUME", 0.0)
    )
    # Unified hero-video mode: marshmallow acts directly inside bg_video.mp4 (no pasted sticker overlay)
    show_overlay_mascot: bool = field(
        default_factory=lambda: _parse_bool_env("SHOW_OVERLAY_MASCOT", False)
    )
    dynamic_character_enabled: bool = field(
        default_factory=lambda: _parse_bool_env("DYNAMIC_CHARACTER_ENABLED", False)
    )
    character_sprite_style: str = field(
        default_factory=lambda: os.getenv("CHARACTER_SPRITE_STYLE", "3d").strip().lower()
    )

    # TTS provider selection: "gemini" (default) | "edge" (free option)
    tts_provider: str = field(
        default_factory=lambda: os.getenv("TTS_PROVIDER", "gemini").strip().lower()
    )
    tts_fallback_to_edge: bool = field(
        default_factory=lambda: _parse_bool_env("TTS_FALLBACK_TO_EDGE", True)
    )
    edge_tts_voice: str = field(
        default_factory=lambda: os.getenv("EDGE_TTS_VOICE", "ja-JP-KeitaNeural").strip()
    )
    edge_tts_rate: str = field(
        default_factory=lambda: os.getenv("EDGE_TTS_RATE", "+10%").strip()
    )
    edge_kr_tts_voices: Tuple[str, ...] = field(
        default_factory=lambda: _parse_csv_env(
            "EDGE_KR_TTS_VOICES", ("ko-KR-InJoonNeural", "ko-KR-SunHiNeural")
        )
    )
    edge_kr_tts_rate: str = field(
        default_factory=lambda: os.getenv("EDGE_KR_TTS_RATE", "-5%").strip()
    )

    # RSS collection settings
    rss_feed_urls: Tuple[str, ...] = field(
        default_factory=lambda: _parse_csv_env("RSS_FEED_URLS", DEFAULT_RSS_FEEDS)
    )
    rss_max_items_per_feed: int = field(
        default_factory=lambda: _parse_int_env("RSS_MAX_ITEMS_PER_FEED", 15)
    )
    rss_lookback_days: int = field(
        default_factory=lambda: _parse_int_env("RSS_LOOKBACK_DAYS", 7)
    )

    # Narration & Script constraints (calibrated for original ~28-30s full Shorts: ~22s voice + ~4.5s KR + ~2.8s Levelup)
    narration_min_chars: int = field(
        default_factory=lambda: _parse_int_env("NARRATION_MIN_CHARS", 110)
    )
    narration_max_chars: int = field(
        default_factory=lambda: _parse_int_env("NARRATION_MAX_CHARS", 175)
    )
    narration_target_chars: int = field(
        default_factory=lambda: _parse_int_env("NARRATION_TARGET_CHARS", 135)
    )
    script_max_retries: int = field(
        default_factory=lambda: _parse_int_env("SCRIPT_MAX_RETRIES", 3)
    )

    # Video & Assets
    video: VideoSpec = field(
        default_factory=lambda: VideoSpec(
            levelup_duration_sec=_parse_float_env("LEVELUP_DURATION_SEC", 1.5),
        )
    )
    assets: AssetPaths = field(
        default_factory=lambda: AssetPaths(
            char_closed=_resolve_path(os.getenv("CHAR_CLOSED_PATH", "assets/characters/char_closed.png")),
            char_open=_resolve_path(os.getenv("CHAR_OPEN_PATH", "assets/characters/char_open.png")),
            char_levelup=_resolve_path(os.getenv("CHAR_LEVELUP_PATH", "assets/characters/levelup_char.png")),
            char_ref_sheet=_resolve_path(
                os.getenv("CHARACTER_REF_SHEET_PATH", "assets/characters/base_sheet_ref.jpg")
            ),
            char_style_ref=_resolve_path(
                os.getenv("CHARACTER_STYLE_REF_PATH", "assets/characters/style_ref.jpg")
            ),
            char_hero_ref=_resolve_path(
                os.getenv("CHARACTER_HERO_REF_PATH", "assets/characters/marshmallow_ref.png")
            ),
            levelup_audio=_resolve_path(os.getenv("LEVELUP_AUDIO_PATH", "assets/audio/Levelup.mp3")),
            subtitle_font=_resolve_path(os.getenv("SUBTITLE_FONT_PATH", "assets/fonts/NotoSansJP-Bold.ttf")),
        )
    )

    # YouTube Data API v3 settings (Step 5)
    youtube_privacy_status: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_PRIVACY_STATUS", "private").strip().lower()
    )
    youtube_publish_time_kst: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_PUBLISH_TIME_KST", "19:00").strip()
    )
    youtube_publish_delay_days: int = field(
        default_factory=lambda: _parse_int_env("YOUTUBE_PUBLISH_DELAY_DAYS", 3)
    )
    youtube_category_id: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_CATEGORY_ID", "22").strip()
    )
    youtube_client_id: str = field(default_factory=lambda: os.getenv("YOUTUBE_CLIENT_ID", "").strip())
    youtube_client_secret: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_CLIENT_SECRET", "").strip()
    )
    youtube_refresh_token: str = field(
        default_factory=lambda: os.getenv("YOUTUBE_REFRESH_TOKEN", "").strip()
    )

    def ensure_runtime_dirs(self) -> None:
        """Create output and history parent directories if they do not exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

    def validate_gemini_key(self) -> None:
        """Raise a clear error when neither Vertex AI credentials nor GEMINI_API_KEY is configured."""
        backend = (self.gemini_backend or "auto").strip().lower()
        has_vertex = bool(
            self.vertex_credentials_json
            or (self.vertex_credentials_path and Path(self.vertex_credentials_path).is_file())
            or (
                os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
                and Path(os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()).is_file()
            )
        )
        if backend == "vertex":
            if not has_vertex:
                raise EnvironmentError(
                    "GEMINI_BACKEND=vertex이지만 Vertex AI 서비스 계정 키(`vertex_key.json` 또는 "
                    "`GOOGLE_APPLICATION_CREDENTIALS_JSON`)가 없습니다."
                )
            return
        if backend == "auto" and has_vertex:
            return
        if not self.gemini_api_key or self.gemini_api_key == "your_gemini_api_key_here":
            raise EnvironmentError(
                "GEMINI_API_KEY가 설정되지 않았습니다. `.env` 파일 또는 환경변수에 유효한 Gemini API 키를 입력하거나 "
                "Vertex AI 서비스 계정 키(`vertex_key.json`)를 배치하세요."
            )

    def validate_youtube_config(self) -> None:
        """Validate YouTube upload configuration (used in Step 5)."""
        allowed_privacy = {"private", "unlisted", "public", "scheduled"}
        if self.youtube_privacy_status not in allowed_privacy:
            raise ValueError(
                f"YOUTUBE_PRIVACY_STATUS must be one of {sorted(allowed_privacy)}, "
                f"got: {self.youtube_privacy_status!r}"
            )
        missing = [
            name
            for name, val in (
                ("YOUTUBE_CLIENT_ID", self.youtube_client_id),
                ("YOUTUBE_CLIENT_SECRET", self.youtube_client_secret),
                ("YOUTUBE_REFRESH_TOKEN", self.youtube_refresh_token),
            )
            if not val
        ]
        if missing:
            raise EnvironmentError(
                f"YouTube 업로드용 환경변수가 누락되었습니다: {', '.join(missing)}"
            )


def load_settings() -> Settings:
    """Reload `.env` and return a fresh Settings instance."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings()
