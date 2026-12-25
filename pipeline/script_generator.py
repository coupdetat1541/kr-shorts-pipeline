"""Gemini API structured JSON script generator with strict JP-comparison guard."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, List, Optional, Sequence, Tuple

from google import genai
from google.genai import types
from pydantic import ValidationError

from config import Settings, load_settings
from pipeline.models import NewsItem, ShortsScript
from pipeline.vertex_client import create_genai_client, is_vertex_enabled

logger = logging.getLogger(__name__)

# Absolute prohibition: any Japan reference or Korea-vs-Japan comparative phrasing.
FORBIDDEN_JAPAN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("日本との比較表現(日本では/日本と違って/日本と比べて等)", re.compile(r"日本(では|と違|と比|より|のよう|みたい|にはない|なら|だと|でも|と異|的|風|式|流|人|側)")),
    ("「日本」への言及", re.compile(r"日本|にほん|ニホン|にっぽん|ニッポン")),
    ("日韓/韓日比較表現", re.compile(r"日韓|韓日")),
    ("自国・国内比較表現(我が国/国内では/こちらでは等)", re.compile(r"我が国|わが国|国内では|こちらでは|邦人|和製")),
    ("English Japan reference", re.compile(r"\b(japan|japanese)\b", re.IGNORECASE)),
)

# Required prompt cues for 9:16 vertical cinematic background with clean bottom-right character slot
_ASPECT_CUES = ("9:16", "vertical", "portrait")
_BOTTOM_RIGHT_CUES = ("bottom-right", "bottom right", "lower-right", "lower right")
_HANGUL_RE = re.compile(r"[가-힣]")
_KST = timezone(timedelta(hours=9))


# Forbidden wearables that force human neck/shoulders/torso/eyewear on the 1.5-head-tall marshmallow cube
_PROPORTION_BREAKING_WEARABLE_RE = re.compile(
    r"\b("
    r"scarf|scarves|muffler|neckerchief|necktie|bowtie|"
    r"coat|overcoat|trench|jacket|puffer|parka|cardigan|sweater|hoodie|pullover|"
    r"pajamas?|pyjamas?|loungewear|vest|apron|t-shirt|tee\s+shirt|shirt|blouse|suit|"
    r"pants|trousers|jeans|shorts|dress|skirt|"
    r"crossbody|shoulder\s+bag|messenger\s+bag|strapped\s+(?:across|onto|around|over)|"
    r"glasses|eyeglasses|sunglasses|goggles"
    r")\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(no|without|never|not|zero)\b", re.IGNORECASE)


def find_proportion_breaking_accessories(text: str) -> List[str]:
    """Detect affirmative neck/shoulder/torso/eyewear items that deform the marshmallow cube's proportions."""
    if not text:
        return []
    hits: List[str] = []
    for match in _PROPORTION_BREAKING_WEARABLE_RE.finditer(text):
        # Inspect the immediate preceding clause fragment to skip explicit prohibitions (e.g., "no coat or pants")
        clause_start = max(
            text.rfind(".", 0, match.start()),
            text.rfind(",", 0, match.start()),
            text.rfind(";", 0, match.start()),
            text.rfind(":", 0, match.start()),
            text.rfind("(", 0, match.start()),
            text.rfind("\n", 0, match.start()),
        )
        prefix = text[max(clause_start + 1, match.start() - 48) : match.start()]
        if _NEGATION_RE.search(prefix):
            continue
        token = match.group(0).lower()
        if token not in hits:
            hits.append(token)
    return hits


def get_korea_season_context(now: Optional[datetime] = None) -> str:
    """Return a concise description of the current date & season in South Korea (KST)."""
    dt = (now or datetime.now(_KST)).astimezone(_KST)
    month = dt.month
    if month in (12, 1, 2):
        season = "Winter (cold Korean winter: ZERO-TORSO accessories ONLY—simple knit beanie perched on top of head, tiny winter boots or indoor slippers on black feet, hand-carried small tote bag or hot pack held in hand; NO scarves, NO coats, NO crossbody straps)"
    elif month in (3, 4, 5):
        season = "Spring (mild Korean spring: ZERO-TORSO accessories ONLY—simple cap perched on top of head, tiny sneakers on black feet, small canvas tote carried by handle in one hand; NO scarves, NO coats, NO straps)"
    elif month in (6, 7, 8):
        season = "Summer (warm/humid Korean summer: ZERO-TORSO accessories ONLY—unisex bucket hat perched on top of head, tiny sneakers/sandals on black feet, compact umbrella or tiny handheld fan held in hand; NO shirts, NO sunglasses)"
    else:
        season = "Autumn (crisp Korean autumn: ZERO-TORSO accessories ONLY—simple knit beanie or cap on top of head, tiny sneakers/boots on black feet, small tote bag or warm drink held in hand; NO scarves, NO coats, NO straps)"
    return f"{dt.strftime('%Y-%m-%d')} (Month {month}, {season})"

SYSTEM_INSTRUCTION = """You are the head writer for a Japanese YouTube Shorts channel that documents Korean everyday culture, public manners, and lifestyle trends in a crisp, articulate "news / scientific observation report" style (ニュース・観察レポート調), and concludes each video by teaching ONE practical Korean expression related to the topic (leading into a '+1 LEVEL' ending).

Follow EVERY rule below with zero exceptions:
0. SINGLE-TOPIC FOCUS (CRITICAL — NO MULTI-TOPIC MASHUPS):
   - Even if the source RSS article is a round-up or listicle mentioning multiple items (e.g., "10가지 생활문화… 무료 반찬부터 새벽배송까지"), you MUST select **EXACTLY ONE** single specific cultural phenomenon to cover for the entire Short.
   - 100% of `title`, `narration_ja`, `subtitles`, `korean_expression`, and ALL 3 acts of `video_story_acts` MUST stay laser-focused on that ONE phenomenon. NEVER mix two unrelated topics (such as dawn delivery at home + restaurant side dishes) in the same video.
1. TONE, EMPATHY-FIRST FRAMING (NO TOURISM PR!) & HERO TITLE:
   - **CRITICAL — RELATABLE LIVED-IN EMPATHY, NOT KOREA PROMOTION**:
     * NEVER write like a tourism brochure, product ad, or cheerleader praising Korea ("大人気！", "コスパ最強", "絶対に買うべき", "完売続出の絶品スイーツ").
     * Instead, frame EVERY topic through the **honest, deadpan, slightly wry eyes of someone actually living or spending time in Korea**—capturing the unspoken rules, minor inconveniences, subtle social pressure, amusing contradictions, or "wait, that's actually how it works?!" moments that make viewers nod and think **「わかる…！」「最初は本当に戸惑うよね」「韓国あるあるだ」**!
     * Even if the source article mentions a cafe, store, or product, focus on the **human behavior, unspoken rule, or realistic daily friction/charm behind it** (e.g., ordering an iced drink in sub-zero winter, feeling pressured at a kiosk with a line behind you, fetching your own water and scissors at a restaurant, standing by the bus door before it even stops, or getting lured into buying extras by 1+1 signs)—NEVER promote a brand or hype a product!
   - `title`: Punchy, relatable Japanese headline ideal for 2 big bold lines at the top of a mobile 9:16 screen (12–24 characters) that triggers instant curiosity or "あるある" empathy (e.g., 「韓国カフェで少し戸惑う暗黙ルール」「韓国の食堂で水が出ない本当の理由」「韓国のバスで降り遅れる人の共通点」「韓国キオスク注文の微妙なプレッシャー」). No promotional hype, no exclamation marks.
   - `narration_ja`: **STOP THE SCROLL IN THE FIRST 1.5 SECONDS + KEEP OUR SIGNATURE 「観察記録」 BRANDING!**
     * Sentence 1 (0–1.5s Hook): Open IMMEDIATELY with a relatable, slightly surprising lived-in reality or unspoken rule (e.g., 「韓国の食堂で席に着いても、水も箸も自分から動かないと出てこない。」「氷点下の真冬でも、韓国のカフェではアイス注文が止まらない。」). Do NOT waste the very first word on 「観察記録。」.
     * Sentence 2 (Brand Signature — MANDATORY): Immediately weave our channel's signature word **「観察記録」** into the second sentence (e.g., 「観察記録によると、〜」「現場の観察記録では、〜」「マシュマロの観察記録。〜」) and continue in calm, slightly dry documentary report tone (「〜という暗黙の了解がある」「最初は戸惑うが、慣れると〜という現実がある」) highlighting both the slightly puzzling/inconvenient side AND the real reason people live with it. No greetings ("こんにちは！", "チャンネル登録してね"), no exclamation marks (`!` or `！`).
2. LENGTH & CLOSING KOREAN LESSON:
   - `narration_ja` MUST match our full 28–30 second HD documentary Short pacing—around 135 Japanese characters total (strictly between 110 and 175 characters excluding spaces) so spoken Japanese narration (~20–23s) + 2x Korean pronunciation (~4.5s) + 2.8s Levelup totals **~28–30 seconds** seamlessly across our 3-act 24-second HD video.
   - Structure `narration_ja` as:
     (a) Vivid, informative cultural/lifestyle observation (~85–130 chars, 2–3 crisp sentences)
     (b) Final 1–2 short sentences (~25–45 chars) teaching ONE practical Korean word/phrase directly linked to the topic in the same calm report tone, writing the Korean pronunciation in Katakana inside `narration_ja` so Japanese TTS reads it cleanly (e.g., 「今日の韓国語は『キムジャン』。『越冬用のキムチ作り』という意味である。」).
3. OBSERVATION HUD NOTES (`observation_notes`):
   - Provide exactly 3 crisp, concise data-report bullet points in Japanese for the on-screen `Observations:` HUD overlay (each 6–18 characters, e.g., ["対象: カフェ席確保", "放置物: PC・バッグ", "移動事例: 極めて少数"]).
4. KOREAN EXPRESSION OBJECT (`korean_expression`):
   - Prefer immediately useful real-life Korea travel/shopping/cafe/convenience-store expressions that adult viewers will save and actually use in Korea (e.g., "신상", "꿀템", "품절", "포장", "인기 메뉴", "덜 달게", "자리 맡다", "아아").
   - `hangul`: Exact Korean Hangul expression (short, practical, <= 18 chars).
   - `reading_ja`: Matching Katakana pronunciation (e.g., "シンサン", "クルテム").
   - `meaning_ja`: Concise Japanese meaning (e.g., "新作・新商品", "神アイテム・おすすめ品").
5. SITUATIONAL & SEASONAL ZERO-TORSO ACCESSORIES (`character_outfit_prompt`):
   - Write in English (15–35 words).
   - **ABSOLUTE PROPORTION LOCK — ONLY 3 SAFE ZONES ALLOWED**:
     The marshmallow is a bare white rounded-square cube (65% of height) with short black rubber-hose arms and legs (35% of height). It has **NO neck, NO shoulders, NO torso, and NO waist**.
     ANY accessory that normally requires a neck, shoulders, torso, or waist causes the video model to deform it into a human body!
     * **ALLOWED ONLY** (pick freely from these 3 safe zones—or leave completely bare):
       1. **Top of head ONLY**: simple knit beanie, baseball cap, bucket hat, tiny nightcap/sleep mask resting on top of the white cube.
       2. **Tiny black feet ONLY**: soft indoor slippers, tiny sneakers, tiny winter boots.
       3. **Held in black hand ONLY**: carrying a small canvas tote/commuter bag **by its handle in one hand** (never strapped on the body!), holding an umbrella, mug, hot pack, smartphone, iced coffee, etc.
     * **STRICTLY FORBIDDEN** (NEVER include any of these anywhere!):
       - NO neck items: NO scarf, NO muffler, NO neckerchief, NO tie.
       - NO shoulder/strap/torso/waist items: NO crossbody bag, NO strapped backpack, NO shoulder bag, NO apron, NO coat, NO jacket, NO cardigan, NO sweater, NO hoodie, NO shirt, NO pajamas, NO vest, NO pants, NO skirt.
       - NO eyewear or gendered/age cues: NO glasses, NO sunglasses, NO hair, NO makeup, NO facial hair. Never refer to it as he/she/boy/girl/man/woman.
   - Match safe head/feet/hand-held accessories dynamically to EACH act's location and season:
     * Home-to-outside topic (e.g., dawn delivery): bare white marshmallow block wearing soft indoor slippers on its tiny black feet in Act 1–2 → swapping to a simple knit beanie on top of its head, tiny boots on its black feet, and carrying a small canvas tote bag by the handle in one hand in Act 3 when heading out!
     * Cafe / dining / convenience store / street / subway topic: bare white marshmallow block with fitting head-top/feet/hand-held items (e.g., winter beanie + tiny boots + hand-carried tote; summer bucket hat + handheld fan/umbrella).
6. ABSOLUTE PROHIBITION — NO JAPAN COMPARISON:
   - NEVER mention Japan or compare Korea with Japan in ANY field (`title`, `narration_ja`, `subtitles`, `observation_notes`, `korean_expression`, `character_outfit_prompt`, `bg_image_prompt`, `bg_video_prompt`, `video_story_acts`, `tags`).
   - Strictly forbidden examples: 「日本では〜」「日本と違って」「日本と比べて」「日本より」「日本人」「日韓」「我が国」「国内では」「Japan」.
   - Describe Korean phenomena purely as standalone observations.
7. SUBTITLES (`subtitles`):
   - `subtitles`: Split the core flow of `narration_ja` into 4 to 7 short on-screen telop strings in Japanese (using Japanese/Katakana cleanly, e.g., 「韓国語：シンサン」, since Hangul is displayed prominently on the closing vocabulary card). **Make subtitle #1 (the 0–2s hook) extra punchy and ultra-short (6–12 characters, e.g., 「韓国コンビニ完売スイーツ」「聖水で今バズってる新作」)** so mobile viewers read it in 0.5 seconds! End with 1–2 lines introducing the Korean expression and its meaning. Keep all other items 8–16 characters (max 22).
8. DYNAMIC 3-ACT CINEMATIC MARSHMALLOW STORYBOARD (`video_story_acts` & `bg_video_prompt` & `bg_image_prompt`):
   - Write all visual prompts in English for vertical 9:16 cinematic hybrid live-action CGI footage set in authentic modern South Korea (35mm lens, shallow depth of field, realistic lighting and shadows).
   - Starring the EXACT compact 3D plump wide rounded-square (~1:1 square, NEVER tall narrow cylinder/sausage) matte off-white marshmallow character from the reference image (**single white rounded-square block = entire head+body (~65% height), thin sleek matte-black rubber-hose arms directly from lower sides, thin straight matte-black legs (~35% height) directly from bottom, NO human neck/shoulders/torso; completely smooth flat white face with NO nose, NO eyebrows, NO ears—ONLY two sculpted protruding 3D half-lidded sleepy deadpan eyes and tiny recessed horizontal mouth; strictly gender-neutral and ageless, bare face, NO glasses/sunglasses, NO hair/makeup/facial hair**, always referred to neutrally as "the marshmallow").
   - `video_story_acts` MUST contain **EXACTLY 3 distinct, lively, hands-on acts with DIFFERENT camera angles** (NEVER a frozen character standing still facing the camera!):
     * **Act 1 (`video_story_acts[0]`, 0–8s — 0.0s SCROLL-STOPPING HERO CLOSE-UP)**: Open IMMEDIATELY on a vivid, relatable close-up of the exact everyday Korean moment or object (e.g., an iced drink in freezing winter, a glowing kiosk touch screen, a restaurant self-service water & scissors counter, a bus stop button, or a local street item) right in front of the marshmallow as its thin matte-black hands reach, pause, tap, or react with deadpan realism! **STRICTLY NO thumbs-up and NO staring straight at the camera in Act 1!**
     * **Act 2 (`video_story_acts[1]`, 8–16s — Medium-Wide Context & Hands-On Action, Different Angle)**: Pull back to a fresh medium-wide angle showing the authentic Korean cafe, restaurant, subway, bus, street, or store environment where the marshmallow navigates the unspoken local rule or daily routine alongside realistic Korean details. **STRICTLY NO thumbs-up and NO staring straight at the camera in Act 2!**
     * **Act 3 (`video_story_acts[2]`, 16–24s — Satisfying Resolution + Final 2.5s Signature Ending, New Angle)**: Start with the marshmallow actively completing the final step (e.g., packing the purchase, setting down the empty dessert cup, closing the fridge), and **ONLY in the final 2.5 seconds** smoothly turning toward the camera with its deadpan half-lidded expression and raising one thin matte-black hand in a crisp **thumbs-up** gesture (leaving generous open headroom above its square head for `+1`).
   - Put a concise 1-paragraph summary of the 3-act visual flow in `bg_video_prompt` as well.
   - Keep the upper third softly clear for the big title and bottom quarter uncluttered for subtitles. Specify: No dialogue, no overlaid text, no HUD, no subtitles, no watermarks.
   - `bg_image_prompt` (fallback still): Matching 9:16 cinematic photograph with main subject center-left and bottom-right empty space. No overlaid text, no HUD, no watermarks.
9. TAGS (`tags`):
   - Provide 5 to 8 concise relevant tags (e.g., "韓国", "韓国文化", "韓国語", "韓国語勉強", "観察記録", "Shorts"). No Japan-related tags.
"""


class ScriptValidationError(RuntimeError):
    """Raised when generated script fails hard channel rules after all retries."""

    def __init__(self, message: str, violations: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.violations = list(violations)


@dataclass
class ValidationResult:
    """Structured result of checking a ShortsScript against channel rules."""

    is_valid: bool
    violations: List[str] = field(default_factory=list)


def count_narration_chars(text: str) -> int:
    """Count non-whitespace characters in Japanese narration."""
    return len(re.sub(r"\s+", "", text))


def find_forbidden_japan_expressions(text: str) -> List[str]:
    """Return human-readable violation messages for any forbidden Japan comparison matches."""
    hits: List[str] = []
    if not text:
        return hits
    for label, pattern in FORBIDDEN_JAPAN_PATTERNS:
        found = pattern.findall(text)
        if found:
            # Extract actual matched substrings cleanly
            matched_samples = sorted({m.group(0) for m in pattern.finditer(text)})
            hits.append(f"{label}: {', '.join(matched_samples)}")
    return hits


def validate_script(script: ShortsScript, settings: Settings) -> ValidationResult:
    """Validate all absolute channel rules on a generated ShortsScript."""
    violations: List[str] = []

    # 1. Check Japan-comparison prohibition across ALL fields
    fields_to_check = [
        ("title", script.title),
        ("narration_ja", script.narration_ja),
        ("subtitles", " / ".join(script.subtitles)),
        ("observation_notes", " / ".join(script.observation_notes)),
        ("korean_expression.hangul", script.korean_expression.hangul),
        ("korean_expression.reading_ja", script.korean_expression.reading_ja),
        ("korean_expression.meaning_ja", script.korean_expression.meaning_ja),
        ("character_outfit_prompt", script.character_outfit_prompt),
        ("bg_image_prompt", script.bg_image_prompt),
        ("bg_video_prompt", script.bg_video_prompt),
        ("video_story_acts", " / ".join(script.video_story_acts)),
        ("tags", " / ".join(script.tags)),
    ]
    for field_name, content in fields_to_check:
        for hit in find_forbidden_japan_expressions(content):
            violations.append(f"[{field_name}] 일본 비교/언급 금지 규칙 위반 ({hit})")

    # 2. Title checks
    if not script.title:
        violations.append("[title] 제목이 비어 있습니다.")
    elif len(script.title) > 70:
        violations.append(f"[title] 제목이 너무 깁니다 ({len(script.title)}자 > 70자).")

    # 3. Narration length & signature branding checks
    char_count = count_narration_chars(script.narration_ja)
    if char_count < settings.narration_min_chars:
        violations.append(
            f"[narration_ja] 분량이 너무 짧습니다 ({char_count}자 < 최소 {settings.narration_min_chars}자)."
        )
    elif char_count > settings.narration_max_chars:
        violations.append(
            f"[narration_ja] 분량이 너무 깁니다 ({char_count}자 > 최대 {settings.narration_max_chars}자)."
        )
    if "観察記録" not in script.narration_ja:
        violations.append(
            "[narration_ja] 채널 시그니처 단어 '観察記録'이 빠졌습니다. 2번째 문장에 자연스럽게 포함하세요."
        )

    # 4. Subtitles checks
    if not (4 <= len(script.subtitles) <= 14):
        violations.append(
            f"[subtitles] 테ロップ 개수는 4~14개여야 합니다 (현재 {len(script.subtitles)}개)."
        )
    too_long_subs = [s for s in script.subtitles if len(s) > 24]
    if too_long_subs:
        violations.append(
            f"[subtitles] 너무 긴 테ロップ이 있습니다 (24자 초과): {too_long_subs[:3]}"
        )

    # 4a. Observation HUD notes checks
    if not (2 <= len(script.observation_notes) <= 5):
        violations.append(
            f"[observation_notes] 관찰 HUD 항목은 2~5개여야 합니다 (현재 {len(script.observation_notes)}개)."
        )
    too_long_notes = [n for n in script.observation_notes if len(n) > 24]
    if too_long_notes:
        violations.append(
            f"[observation_notes] 관찰 HUD 항목이 너무 깁니다 (24자 초과): {too_long_notes[:2]}"
        )

    # 4b. Korean expression lesson checks
    expr = script.korean_expression
    if not expr.hangul or not _HANGUL_RE.search(expr.hangul):
        violations.append("[korean_expression.hangul] 한글(가-힣)이 포함된 관련 한국어 표현이 필요합니다.")
    elif len(expr.hangul) > 22:
        violations.append(f"[korean_expression.hangul] 한국어 표현이 너무 깁니다 ({len(expr.hangul)}자 > 22자).")
    if not expr.reading_ja:
        violations.append("[korean_expression.reading_ja] 일본어 카타카나 발음 표기가 비어 있습니다.")
    if not expr.meaning_ja:
        violations.append("[korean_expression.meaning_ja] 한국어 표현의 일본어 뜻이 비어 있습니다.")
    elif len(expr.meaning_ja) > 30:
        violations.append(f"[korean_expression.meaning_ja] 일본어 뜻이 너무 깁니다 ({len(expr.meaning_ja)}자 > 30자).")

    if not script.character_outfit_prompt or len(script.character_outfit_prompt) < 8:
        violations.append(
            "[character_outfit_prompt] 상황·계절에 맞는 마시마로 복장/악세서리 프롬프트가 비어 있습니다."
        )
    else:
        bad_wearables = find_proportion_breaking_accessories(script.character_outfit_prompt)
        if bad_wearables:
            violations.append(
                "[character_outfit_prompt] 마시마로 비율을 변형시키는 목/어깨/몸통 의상·악세서리(또는 안경) 금지: "
                f"{', '.join(bad_wearables)} — 머리 위 모자·발 신발·손에 드는 소품만 사용하세요."
            )

    for idx, act_text in enumerate(script.video_story_acts, start=1):
        bad_act_wearables = find_proportion_breaking_accessories(act_text)
        if bad_act_wearables:
            violations.append(
                f"[video_story_acts[{idx}]] 비율 변형 의상/악세서리(또는 안경) 금지: "
                f"{', '.join(bad_act_wearables)} — 목도리·크로스백·코트·옷 대신 모자/신발/손에 드는 소품만 사용하세요."
            )

    # 5. Background image prompt checks (9:16 + bottom-right empty space)
    prompt_lower = script.bg_image_prompt.lower()
    if not any(cue in prompt_lower for cue in _ASPECT_CUES):
        violations.append(
            "[bg_image_prompt] 세로 9:16 비율(9:16 / vertical / portrait) 명시가 누락되었습니다."
        )
    if not any(cue in prompt_lower for cue in _BOTTOM_RIGHT_CUES):
        violations.append(
            "[bg_image_prompt] 우측 하단 캐릭터 배치용 여백(bottom-right empty/simple space) 명시가 누락되었습니다."
        )

    if not script.bg_video_prompt or len(script.bg_video_prompt) < 20:
        violations.append(
            "[bg_video_prompt] 마시마로 주인공의 9:16 1막 영상 프롬프트가 누락되었거나 너무 짧습니다."
        )
    min_acts = 3 if (settings.gemini_video_auto_match_duration or settings.gemini_video_extend_turns >= 2) else 1
    if len(script.video_story_acts) < min_acts:
        violations.append(
            f"[video_story_acts] 최소 {min_acts}개의 영상 스토리 프롬프트가 필요합니다 (현재 {len(script.video_story_acts)}개)."
        )

    # 6. Tags checks
    if len(script.tags) < 3:
        violations.append(f"[tags] 태그는 최소 3개 이상이어야 합니다 (현재 {len(script.tags)}개).")

    return ValidationResult(is_valid=not violations, violations=violations)


def _build_user_prompt(
    topic: NewsItem,
    settings: Settings,
    previous_violations: Optional[Sequence[str]] = None,
) -> str:
    published_str = topic.published_at.isoformat() if topic.published_at else "unknown"
    keywords_str = ", ".join(topic.matched_keywords) if topic.matched_keywords else "Korean daily life"
    season_context = get_korea_season_context()

    prompt = (
        "아래 한국 생활/문화 소재를 바탕으로 YouTube Shorts 관찰 보고서 대본 JSON을 생성하세요.\n\n"
        f"- 기사 제목: {topic.title}\n"
        f"- 요약: {topic.summary or '(요약 없음 — 제목의 문화/생활 현상을 객관적으로 관찰 설명)'}\n"
        f"- 출처: {topic.source}\n"
        f"- 게시일(UTC): {published_str}\n"
        f"- 현재 한국 날짜/계절(KST): {season_context}\n"
        f"- 키워드: {keywords_str}\n\n"
        f"- 목표 나레이션 분량: 공백 제외 약 {settings.narration_target_chars}자 "
        f"(허용 범위: {settings.narration_min_chars}~{settings.narration_max_chars}자)\n"
        "- 필수 조건 0 (단일 주제 집중 & 인과관계 연결): 원본 기사에 여러 소재(예: 무료 반찬 + 새벽배송 등)가 함께 언급돼 있더라도 **반드시 핵심 소재 딱 1개만 선택**해 제목·나레이션·자막·한국어 표현·3막 영상 전체를 그 1가지 소재로만 통일하세요. 1막에서 시작한 행동과 소품이 2막·3막으로 자연스럽게 이어져야 하며(예: 새벽배송 식자재를 개봉했다면 2막에서는 그 식자재로 집에서 보관·요리/식사, 3막에서 식사 마무리·출근), 뜬금없이 다른 장소(외식 등)로 튀거나 두 소재를 섞지 마세요.\n"
        "- 필수 조건 1: 일본과의 비교 및 '日本' 언급 절대 금지, 건조하고 차분한 뉴스/관찰 보고서 톤 유지.\n"
        "- 필수 조건 2: 나레이션 마지막 1~2문장에 주제와 직결된 실용 한국어 1표현(카타카나 발음 + 일본어 뜻)을 교육하는 마무리 포함 (`korean_expression` 필드에도 동일 표현 기입).\n"
        "- 필수 조건 3: 화면 중앙 `Observations:` HUD용 짧은 관찰 포인트 3개(`observation_notes`) 작성.\n"
        "- 필수 조건 4 (비율 보존 소품만 허용 — 목/어깨/몸통 착용물 절대 금지): 마시마로는 목·어깨·몸통이 없는 **순백 사각 본체(65%) + 짧은 검은 팔다리(35%) 1.5등신 비율**을 1~3막 끝까지 유지해야 합니다. **목도리(scarf)·크로스백(crossbody)·백팩 메기·앞치마·코트·자켓·파자마·옷 일체·안경 절대 금지**! 오직 비율이 변하지 않는 **① 머리 위 모자(비니·캡·버킷햇) ② 발 신발(슬리퍼·운동화·미니부츠) ③ 손에 드는 소품(손잡이 잡고 드는 토트백·우산·컵·핫팩)** 만 영어로 지정하세요(`character_outfit_prompt`, 예: 실내=작은 슬리퍼 → 외출=비니+미니부츠+손에 든 작은 토트백).\n"
        "- 메인 영상 15초 단일 완결 스토리보드(`bg_video_prompt` 및 `video_story_acts[0]`): 1.5등신 아담한 비율(흰 둥근사각 본체+짧은 검은 튜브 팔다리, 인간 몸통 없음, 맨얼굴·안경/코/눈썹 없음)을 끝까지 유지하는 3D 마시마로 캐릭터가 이번 주제에 맞는 실제 한국 공간에서 **`[0-5s]` 도입/발견 → `[5-11s]` 핵심 체험 → `[11-15s]` 마무리 및 카메라 정면 응시 + 한쪽 검은 손 따봉(thumbs-up)** 까지 하나의 끊김 없는 15초 완결 영상으로 연기하도록 작성하세요 (대화/오버레이 텍스트/HUD 금지, 상단 타이틀·머리 위 `+1`·하단 자막 여백 확보).\n"
        "- 배경 이미지 프롬프트(`bg_image_prompt`): 폴백용 9:16 세로 실사 한국 현장 사진, 주요 피사체 좌측/중앙좌측, 우측 하단(bottom-right) 여백 확보, 텍스트/HUD 금지.\n"
    )

    if previous_violations:
        violation_lines = "\n".join(f"  * {v}" for v in previous_violations)
        prompt += (
            "\n[중요: 이전 생성 결과에서 아래 규칙 위반이 감지되어 반려되었습니다. 반드시 모두 수정해 다시 생성하세요]\n"
            f"{violation_lines}\n"
        )

    return prompt


class ScriptGenerator:
    """Generates and validates ShortsScript JSON using Gemini Interactions API."""

    def __init__(self, settings: Settings, client: Optional[Any] = None) -> None:
        self.settings = settings
        self._use_vertex = False
        if client is not None:
            self.client = client
        else:
            self._use_vertex = is_vertex_enabled(settings)
            self.client = create_genai_client(settings, location=settings.vertex_location)

    def _request_once(
        self,
        topic: NewsItem,
        previous_violations: Optional[Sequence[str]] = None,
        temperature: float = 0.4,
        recent_korean_words: Optional[Sequence[str]] = None,
    ) -> ShortsScript:
        user_prompt = _build_user_prompt(
            topic=topic,
            settings=self.settings,
            previous_violations=previous_violations,
        )
        if recent_korean_words:
            blocked_str = ", ".join(w for w in recent_korean_words if w)
            if blocked_str:
                user_prompt += (
                    f"\n\n[RECENTLY TAUGHT KOREAN WORDS — DO NOT REPEAT ANY OF THESE]: {blocked_str}\n"
                    "Choose a FRESH, practical Korean word/phrase NOT in the list above."
                )
        if self._use_vertex:
            models_to_try = [self.settings.gemini_script_model]
            if self.settings.gemini_script_model != "gemini-3.8-flash":
                models_to_try.append("gemini-3.8-flash")
            last_exc: Optional[Exception] = None
            resp = None
            for model_name in models_to_try:
                try:
                    resp = self.client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_INSTRUCTION,
                            temperature=temperature,
                            response_mime_type="application/json",
                            response_schema=ShortsScript,
                        ),
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning("Vertex script call failed on %s (%s); trying fallback...", model_name, exc)
            if resp is None:
                raise RuntimeError(f"Vertex AI script generation failed: {last_exc}") from last_exc
            raw_json = (getattr(resp, "text", None) or "").strip()
            if not raw_json:
                raise ValueError("Vertex AI Gemini returned an empty text payload.")
            return ShortsScript.model_validate_json(raw_json)

        interaction = self.client.interactions.create(
            model=self.settings.gemini_script_model,
            system_instruction=SYSTEM_INSTRUCTION,
            input=user_prompt,
            generation_config={"temperature": temperature},
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ShortsScript.model_json_schema(),
            },
            store=False,
        )
        raw_json = (interaction.output_text or "").strip()
        if not raw_json:
            raise ValueError("Gemini API returned an empty output_text payload.")
        return ShortsScript.model_validate_json(raw_json)

    def generate_script(
        self,
        topic: NewsItem,
        *,
        recent_korean_words: Optional[Sequence[str]] = None,
    ) -> ShortsScript:
        """Generate a validated ShortsScript, automatically retrying on rule violations or repeated Korean words."""
        last_violations: List[str] = []
        max_attempts = max(1, self.settings.script_max_retries)
        recent_norm = {w.strip().replace(" ", "") for w in (recent_korean_words or []) if w and w.strip()}

        for attempt in range(1, max_attempts + 1):
            # Lower temperature on retries to enforce tighter compliance
            temperature = 0.4 if attempt == 1 else 0.2
            logger.info(
                "Generating script (attempt %d/%d) using model=%s for topic=%r",
                attempt,
                max_attempts,
                self.settings.gemini_script_model,
                topic.title,
            )

            try:
                script = self._request_once(
                    topic=topic,
                    previous_violations=last_violations or None,
                    temperature=temperature,
                    recent_korean_words=recent_korean_words,
                )
            except (ValidationError, ValueError) as exc:
                last_violations = [f"JSON 스키마 파싱 실패: {exc}"]
                logger.warning("Attempt %d schema parse failed: %s", attempt, exc)
                continue

            validation = validate_script(script, self.settings)
            if recent_norm and script.korean_expression.hangul.strip().replace(" ", "") in recent_norm:
                validation.violations.append(
                    f"[korean_expression.hangul] 최근 이미 가르친 단어 중복({script.korean_expression.hangul!r}) — 다른 새로운 실전 한국어 표현을 선택하세요."
                )
                validation.is_valid = False
            if validation.is_valid:
                logger.info(
                    "Script validated successfully (%d chars, %d subtitles).",
                    count_narration_chars(script.narration_ja),
                    len(script.subtitles),
                )
                return script

            last_violations = validation.violations
            logger.warning(
                "Attempt %d rejected by validator (%d issue(s)): %s",
                attempt,
                len(validation.violations),
                "; ".join(validation.violations),
            )

        raise ScriptValidationError(
            f"대본 생성이 {max_attempts}회 연속 검증에 실패했습니다: {'; '.join(last_violations)}",
            violations=last_violations,
        )


def _cli() -> None:
    import argparse
    import json
    from pipeline.rss_collector import RSSCollector

    parser = argparse.ArgumentParser(description="Run Step 2: RSS selection + Gemini script JSON generation.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use a built-in sample Korean lifestyle topic instead of fetching live RSS.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default="",
        help="Optional path to write the generated ShortsScript JSON.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_settings()

    if args.sample:
        topic = NewsItem(
            item_id="sample-cafe-tumbler-001",
            title="한국 카페에서 '아아' 주문 후 자리 맡기 문화, 노트북·가방 두고 가는 일상",
            summary="카페 테이블에 개인 소지품을 올려둔 채 주문하거나 잠시 자리를 비우는 풍경이 흔한 일상 문화로 관찰된다.",
            url="https://example.com/kr-cafe-culture-sample",
            source="Sample",
            matched_keywords=["카페", "문화", "일상"],
            score=10.0,
        )
    else:
        collector = RSSCollector(settings)
        topic = collector.select_best_topic()

    generator = ScriptGenerator(settings)
    script = generator.generate_script(topic)
    output_json = json.dumps(script.model_dump(mode="json"), ensure_ascii=False, indent=2)
    print(output_json)

    if args.save_json:
        from pathlib import Path

        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_json + "\n", encoding="utf-8")


if __name__ == "__main__":
    _cli()
