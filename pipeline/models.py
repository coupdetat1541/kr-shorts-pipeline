"""Shared Pydantic data models for the Shorts generation pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class NewsItem(BaseModel):
    """Normalized Korean lifestyle/culture/manner news candidate collected from RSS."""

    item_id: str = Field(description="Deterministic SHA-256 hash ID for deduplication.")
    title: str = Field(description="Cleaned article title (source suffix stripped).")
    summary: str = Field(default="", description="Plain-text summary extracted from RSS.")
    url: str = Field(description="Normalized canonical article URL.")
    source: str = Field(default="Unknown", description="Media or RSS feed name.")
    published_at: Optional[datetime] = Field(
        default=None, description="UTC publication timestamp if available."
    )
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Matched Korean lifestyle/culture/manner keywords.",
    )
    score: float = Field(default=0.0, description="Ranking score for topic selection.")


class KoreanExpression(BaseModel):
    """One practical Korean word/phrase taught at the end of the Short (+1 LEVEL)."""

    hangul: str = Field(
        description="Short practical Korean word or expression in Hangul directly tied to the topic (e.g., '자리 맡다', '아아')."
    )
    reading_ja: str = Field(
        description="Natural Katakana pronunciation guide for Japanese viewers (e.g., 'チャリ マッタ', 'アア')."
    )
    meaning_ja: str = Field(
        description="Concise Japanese meaning of the Korean expression (e.g., '席を取る・場所取りする'). MUST NOT compare with Japan."
    )

    @field_validator("hangul", "reading_ja", "meaning_ja", mode="before")
    @classmethod
    def _strip_fields(cls, value: str) -> str:
        return value.strip() if isinstance(value, str) else value


class ShortsScript(BaseModel):
    """Structured JSON output returned by Gemini API for a single YouTube Short."""

    title: str = Field(
        description=(
            "Punchy Japanese YouTube Shorts hero title displayed at the top of the video "
            "(concise, 12-24 chars ideal for 2 bold lines, e.g., '韓国入国審査の超効率アルゴリズム', "
            "MUST NOT compare Korea with Japan)."
        )
    )
    narration_ja: str = Field(
        description=(
            "Calm, articulate news/observational report-style Japanese narration around 180 characters "
            "(strictly 150-220 chars), ending with a brief 1-sentence lesson introducing one related Korean "
            "expression using Katakana reading so TTS reads it smoothly. MUST NOT mention or compare with Japan."
        )
    )
    subtitles: List[str] = Field(
        description=(
            "Short screen telop lines in Japanese split in narration order (6-10 items, "
            "each concise around 8-16 characters for clean 9:16 mobile readability), "
            "including the closing Korean expression lesson at the end."
        )
    )
    observation_notes: List[str] = Field(
        description=(
            "3 short, crisp scientific HUD bullet points rendered on the video's 'Observations:' overlay "
            "(each 6-18 chars, e.g., '対象: カフェ席確保', '放置物: PC・バッグ', '移動事例: 極めて少数'). "
            "MUST NOT mention or compare with Japan."
        )
    )
    korean_expression: KoreanExpression = Field(
        description="One related Korean word/phrase taught at the end of the video to pair with the +1 LEVEL ending."
    )
    character_outfit_prompt: str = Field(
        description=(
            "Concise English scene-by-scene outfit progression for the bare-faced marshmallow mascot (NO glasses!) "
            "matching each act's location, activity, and current Korean season "
            "(e.g., 'Act 1-2 at home: cozy cream flannel winter pajamas; Act 3 leaving for work: neat navy winter coat, "
            "warm knit scarf, and small commuter bag. Never wearing glasses.')."
        )
    )
    bg_image_prompt: str = Field(
        description=(
            "Detailed English prompt for a 9:16 vertical cinematic photorealistic documentary photograph "
            "of a real modern South Korean everyday scene (fallback static background). "
            "Main subject center-left, softly darkened upper area for title, uncluttered lower-right for mascot. "
            "Strictly NO text, NO HUD, NO watermarks."
        )
    )
    bg_video_prompt: str = Field(
        description=(
            "Act 1 (0-15s) English 9:16 hybrid live-action CGI video prompt where the cute 3D white marshmallow "
            "character from the reference image begins experiencing the Korean cultural/lifestyle story "
            "(e.g., waking up in bed, checking the dark pre-dawn window, walking across the living room, "
            "opening the front door to discover a dawn-delivery box). Structured with [0-5s], [5-10s], [10-15s]. "
            "No dialogue, no overlaid text, no HUD, no watermarks."
        )
    )
    video_story_acts: List[str] = Field(
        description=(
            "3 continuous sequential story-act English video prompts forming one unbroken ~30-second mini-movie "
            "starring the 3D marshmallow character: "
            "[0] Act 1 (0-15s opening/setup matching bg_video_prompt), "
            "[1] Act 2 (15-25s middle/development continuing seamlessly from Act 1, e.g., carrying the parcel to "
            "the kitchen table, opening fresh groceries, placing items in fridge or cooking breakfast), "
            "[2] Act 3 (25-30s resolution/ending continuing seamlessly from Act 2, e.g., finishing breakfast and "
            "heading out the front door ready for work). Strictly NO dialogue, NO overlaid text, NO watermarks."
        )
    )
    tags: List[str] = Field(
        description=(
            "5 to 10 Japanese/English YouTube tags relevant to Korean culture/daily life and Korean study "
            "(e.g., 韓国, 韓国文化, 韓国語, 韓国語勉強, Shorts). MUST NOT include Japan comparison tags."
        )
    )

    @field_validator("title", "narration_ja", "character_outfit_prompt", "bg_image_prompt", "bg_video_prompt", mode="before")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip() if isinstance(value, str) else value

    @field_validator("subtitles", "observation_notes", "video_story_acts", "tags", mode="before")
    @classmethod
    def _clean_string_list(cls, value: List[str]) -> List[str]:
        if not isinstance(value, list):
            return value
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]


class PublishedRecord(BaseModel):
    """Persisted record of a selected or published topic to prevent duplicates."""

    item_id: str
    url: str
    title: str
    normalized_title: str
    source: str = ""
    script_title_ja: str = ""
    korean_hangul: Optional[str] = None
    video_id: Optional[str] = None
    status: str = Field(default="published", description="selected | published | failed")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
