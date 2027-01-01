"""Parser for multi-dialect Chinese storyboard Markdown scripts targeting Wan 2.2 T2V-A14B."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any

UNIFIED_STYLE_STRING = (
    "cinematic, warm soft light, Chinese historical atmosphere, vertical 9:16, "
    "no text, no watermark, no Buddha statue close-up, "
    "people seen from behind or as distant silhouettes"
)

COMPLIANCE_NEGATIVE_PROMPT = (
    "readable text, letters, calligraphy, watermark, logo, Buddha statue close-up, "
    "distorted hands, extra fingers, modern cars, neon signs, "
    "low quality, blurry, jittery camera, oversaturated, anime, 3d render"
)

_STYLE_STRIP_RE = re.compile(
    r"(?:,\s*)?(?:\+STYLE|cinematic,\s*warm soft light,\s*Chinese historical atmosphere,\s*"
    r"vertical 9:16,\s*no text,\s*no watermark,\s*no Buddha statue close-up,\s*"
    r"(?:people seen from behind or as distant silhouettes|backs/silhouettes for people))",
    flags=re.IGNORECASE,
)


@dataclass(slots=True)
class ShotSpec:
    """Single storyboard shot normalized for Wan 2.2 T2V generation and subtitle assembly."""

    shot_id: int
    timestamp: str
    start_s: float
    end_s: float
    duration_s: float
    is_60s: bool
    narration: str
    visual_zh: str
    prompt_zh: str
    prompt_en: str
    camera_motion: str
    motion_en: str
    subtitle_raw: str
    subtitle_lines: list[str]
    t2v_prompt: str
    negative_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class StorySpec:
    """Full story specification parsed from a batch Markdown script."""

    story_id: int
    title: str
    dialect: str
    narration_60s: str
    narration_3min: str
    shots: list[ShotSpec] = field(default_factory=list)
    tts_pronunciation_notes: str = ""
    music_notes: str = ""
    titles: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    comment_hook: str = ""
    verification_notes: str = ""

    @property
    def shots_60s(self) -> list[ShotSpec]:
        return [s for s in self.shots if s.is_60s]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["shot_count_3min"] = len(self.shots)
        data["shot_count_60s"] = len(self.shots_60s)
        data["char_count_60s"] = _count_spoken_chars(self.narration_60s)
        data["char_count_3min"] = _count_spoken_chars(self.narration_3min)
        return data


@dataclass(slots=True)
class StoryboardBatch:
    """Top-level container for parsed storyboard stories."""

    source_path: str
    unified_style: str
    negative_prompt: str
    stories: list[StorySpec]

    def get_story(self, story_id: int) -> StorySpec:
        for story in self.stories:
            if story.story_id == story_id:
                return story
        available = [s.story_id for s in self.stories]
        raise KeyError(f"Story {story_id} not found in storyboard. Available IDs: {available}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "unified_style": self.unified_style,
            "negative_prompt": self.negative_prompt,
            "story_count": len(self.stories),
            "stories": [s.to_dict() for s in self.stories],
        }


def _count_spoken_chars(text: str) -> int:
    cleaned = re.sub(r"[\s，。！？；：、“”‘’（）()—…《》·,.;:!?\"'`\-/\\]+", "", text)
    return len(cleaned)


def _sanitize_model_refs(text: str) -> str:
    return re.sub(r"\bWan\s*[·/]\s*[A-Za-z0-9.\-]+\b", "Wan 2.2", text, flags=re.IGNORECASE)


def _parse_timestamp_range(raw: str) -> tuple[str, float, float, bool]:
    is_60s = "★" in raw
    ts_clean = raw.replace("★", "").strip()
    m = re.search(r"(\d+):(\d{2})\s*[–\-—~至]\s*(\d+):(\d{2})", ts_clean)
    if not m:
        return ts_clean, 0.0, 6.0, is_60s
    start_s = int(m.group(1)) * 60 + int(m.group(2))
    end_s = int(m.group(3)) * 60 + int(m.group(4))
    if end_s <= start_s:
        end_s = start_s + 6
    return ts_clean, float(start_s), float(end_s), is_60s


def _clean_narration_block(block: str) -> str:
    lines: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            line = line[1:].strip()
        if line.startswith("<!--") or line.startswith("---"):
            break
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def _split_bilingual_prompt(raw: str) -> tuple[str, str]:
    text = raw.strip()
    # Try " / " separator first (Dialects 1-4 and 5-8), then "；" / ";" (Dialect 9-12)
    if " / " in text:
        parts = text.split(" / ", 1)
        prompt_zh, prompt_en = parts[0].strip(), parts[1].strip()
    elif "/" in text and re.search(r"[\u4e00-\u9fff]", text.split("/", 1)[0]) and re.search(r"[A-Za-z]", text.split("/", 1)[1]):
        parts = text.split("/", 1)
        prompt_zh, prompt_en = parts[0].strip(), parts[1].strip()
    elif "；" in text and re.search(r"[A-Za-z]", text.split("；", 1)[1]):
        parts = text.split("；", 1)
        prompt_zh, prompt_en = parts[0].strip(), parts[1].strip()
    elif ";" in text and re.search(r"[A-Za-z]", text.split(";", 1)[1]):
        parts = text.split(";", 1)
        prompt_zh, prompt_en = parts[0].strip(), parts[1].strip()
    else:
        prompt_zh = text
        prompt_en = text

    prompt_en = prompt_en.replace("+STYLE", UNIFIED_STYLE_STRING).strip()
    prompt_en = re.sub(r"\s{2,}", " ", prompt_en)
    return prompt_zh, prompt_en


def _build_t2v_prompt(prompt_en: str, motion_en: str) -> str:
    # Strip any embedded style/placeholder so UNIFIED_STYLE_STRING appears once at the end.
    visual = _STYLE_STRIP_RE.sub("", prompt_en).strip(" ,;.")
    visual = visual.replace("+STYLE", "").strip(" ,;.")
    motion = _sanitize_model_refs(motion_en).strip(" ,;.")
    parts = [p for p in (visual, motion, UNIFIED_STYLE_STRING) if p]
    return ", ".join(parts)


def _split_subtitle_lines(raw: str) -> list[str]:
    text = raw.strip()
    if not text or text in {"—", "-", "无"}:
        return []
    parts = re.split(r"[／/\n]+", text)
    return [p.strip() for p in parts if p.strip()]


def _extract_narration_section(body: str, marker: str) -> str:
    """Extract 60s or 3min narration across all three Markdown formatting dialects."""
    if marker == "60s":
        patterns = [
            # Dialect 1-4: ### 60 秒版...
            r"(?ms)^###\s*60\s*秒版[^\n]*\n(.*?)(?=^#{2,4}\s|\Z)",
            # Dialect 5-8: #### 60 秒版...
            r"(?ms)^####\s*60\s*秒版[^\n]*\n(.*?)(?=^#{2,4}\s|\Z)",
            # Dialect 9-12: **60 秒版...**
            r"(?ms)^\*\*60\s*秒版[^\n]*\*\*\s*\n(.*?)(?=^\*\*3\s*分钟版|^#{2,4}\s|\Z)",
        ]
    else:
        patterns = [
            r"(?ms)^###\s*3\s*分钟版[^\n]*\n(.*?)(?=^#{2,4}\s|\Z)",
            r"(?ms)^####\s*3\s*分钟版[^\n]*\n(.*?)(?=^#{2,4}\s|\Z)",
            r"(?ms)^\*\*3\s*分钟版[^\n]*\*\*\s*\n(.*?)(?=^#{2,4}\s|^\*\*(?:制作|核查|分镜)|\Z)",
        ]
    for pat in patterns:
        m = re.search(pat, body)
        if m:
            cleaned = _clean_narration_block(m.group(1))
            if cleaned:
                return cleaned
    return ""


def _parse_table_rows(body: str) -> tuple[list[list[str]], str]:
    """Find the storyboard Markdown table and return data rows plus the preceding blockquote."""
    lines = body.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("|") or "时间戳" not in stripped:
            continue
        # Expect separator line right after header
        if idx + 1 >= len(lines) or not re.match(r"^\|\s*:?-{2,}", lines[idx + 1].strip()):
            continue

        # Capture up to 10 lines before the table for Dialect 5-8 "保留镜 1、2、..." cues
        ctx_start = max(0, idx - 10)
        context_before = "\n".join(lines[ctx_start:idx])

        rows: list[list[str]] = []
        j = idx + 2
        while j < len(lines):
            row_line = lines[j].strip()
            if not row_line.startswith("|"):
                break
            cells = [c.strip() for c in row_line.strip("|").split("|")]
            if len(cells) >= 7:
                rows.append(cells[:7])
            j += 1
        return rows, context_before
    return [], ""


def _extract_60s_shot_ids_from_context(context: str) -> set[int]:
    """Parse Dialect 5-8 blockquote lines like `保留镜 1、2、4、6` or `取 1、5–7 镜`."""
    ids: set[int] = set()
    for m in re.finditer(r"(?:保留镜|60\s*秒版[^\n]*?镜)\s*[:：]?\s*([0-9、,，\s–\-—]+)", context):
        chunk = m.group(1)
        for token in re.split(r"[、,，\s]+", chunk):
            token = token.strip()
            if not token:
                continue
            rm = re.match(r"^(\d+)\s*[–\-—]\s*(\d+)$", token)
            if rm:
                lo, hi = int(rm.group(1)), int(rm.group(2))
                ids.update(range(lo, hi + 1))
            elif token.isdigit():
                ids.add(int(token))
    return ids


def _extract_bullet_field(section: str, label_pattern: str) -> str:
    m = re.search(rf"(?ms)^[-*]\s*\*\*(?:{label_pattern})\*\*\s*[:：]\s*(.+?)(?=^[-*]\s*\*\*|\Z)", section)
    if not m:
        return ""
    return re.sub(r"\s+", " ", m.group(1)).strip()


def _parse_titles(raw: str) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"[①②③④⑤]|\s*\d+[.、]\s*", raw)
    return [p.strip(" ｜|;；") for p in parts if p.strip(" ｜|;；")]


def _parse_tags(raw: str) -> list[str]:
    if not raw:
        return []
    tags = re.findall(r"#[^\s#，,、]+", raw)
    return tags if tags else [t.strip() for t in re.split(r"[\s，,、]+", raw) if t.strip()]


def _extract_production_notes(body: str) -> dict[str, Any]:
    m = re.search(r"(?ms)^#{2,4}\s*4?\s*[.、]?\s*制作说明[^\n]*\n(.*?)(?=^#{2,4}\s*5?\s*[.、]?\s*核查说明|\Z)", body)
    prod = m.group(1) if m else ""
    m_ver = re.search(r"(?ms)^#{2,4}\s*5?\s*[.、]?\s*核查说明[^\n]*\n(.*?)(?=^#{1,2}\s|\Z)", body)
    ver = m_ver.group(1).strip() if m_ver else ""
    return {
        "tts_pronunciation_notes": _extract_bullet_field(prod, r"TTS\s*读音清单|读音清单|TTS\s*读音"),
        "music_notes": _extract_bullet_field(prod, r"音乐|配乐"),
        "titles": _parse_titles(_extract_bullet_field(prod, r"标题\s*3\s*选|标题建议|标题")),
        "tags": _parse_tags(_extract_bullet_field(prod, r"标签|话题标签")),
        "comment_hook": _extract_bullet_field(prod, r"评论区钩子|互动钩子|评论钩子"),
        "verification_notes": ver,
    }


def _split_stories(markdown: str) -> list[tuple[int, str, str, str]]:
    """Split Markdown into (story_id, title, dialect, body) blocks across all 3 dialects."""
    # Match either:
    # - Dialect 1-4: "# 故事 1 · 一片叶子上的书：贝叶经与“绿叶信”"
    # - Dialect 5-12: "## 5. 白马寺：中国第一座佛寺"
    header_re = re.compile(
        r"(?m)^(?P<hash>#{1,2})\s*(?:故事\s*(?P<id1>\d+)\s*[·・:：.\-—]\s*(?P<t1>.+)|(?P<id2>\d+)\s*[.、·]\s*(?P<t2>[^\n]+))$"
    )
    matches = list(header_re.finditer(markdown))
    # Filter out section headers inside a story like "## 1. 历史背景详解" / "## 2. 旁白稿"
    non_story_keywords = ("历史背景", "旁白稿", "分镜表", "制作说明", "核查说明", "本次扩写", "附：", "通用制作")
    filtered: list[tuple[re.Match[str], int, str]] = []
    for m in matches:
        sid = int(m.group("id1") or m.group("id2"))
        title = (m.group("t1") or m.group("t2")).strip()
        if m.group("id2") and any(title.startswith(k) for k in non_story_keywords):
            continue
        if not (1 <= sid <= 50):
            continue
        filtered.append((m, sid, title))

    blocks: list[tuple[int, str, str, str]] = []
    for idx, (m, sid, title) in enumerate(filtered):
        start = m.end()
        end = filtered[idx + 1][0].start() if idx + 1 < len(filtered) else len(markdown)
        body = markdown[start:end]
        if m.group("id1"):
            dialect = "stories_1_4"
        elif re.search(r"(?m)^####\s*60\s*秒版", body):
            dialect = "stories_5_8"
        else:
            dialect = "stories_9_12"
        blocks.append((sid, title, dialect, body))
    return blocks


def parse_storyboard_markdown(path: Path) -> StoryboardBatch:
    """Parse a multi-story Markdown storyboard script into structured StorySpec objects."""
    raw_text = path.read_text(encoding="utf-8")
    raw_text = _sanitize_model_refs(raw_text)

    stories: list[StorySpec] = []
    for sid, title, dialect, body in _split_stories(raw_text):
        narration_60s = _extract_narration_section(body, "60s")
        narration_3min = _extract_narration_section(body, "3min")
        table_rows, context_before = _parse_table_rows(body)

        # Fallback for Dialect 5-8 where 60s retention IDs live in the blockquote before the table
        # or right after the table.
        ctx_ids = _extract_60s_shot_ids_from_context(context_before)
        if not ctx_ids:
            after_match = re.search(r"(?m)^>[^\n]*(?:60\s*秒版|保留镜)[^\n]*$", body)
            if after_match:
                ctx_ids = _extract_60s_shot_ids_from_context(after_match.group(0))

        shots: list[ShotSpec] = []
        for idx, cells in enumerate(table_rows, start=1):
            ts_raw, narration, visual_zh, prompt_cell, camera_motion, motion_en, subtitle_raw = cells
            ts_clean, start_s, end_s, has_star = _parse_timestamp_range(ts_raw)
            prompt_zh, prompt_en = _split_bilingual_prompt(prompt_cell)
            is_60s = has_star or (idx in ctx_ids)
            shots.append(
                ShotSpec(
                    shot_id=idx,
                    timestamp=ts_clean,
                    start_s=start_s,
                    end_s=end_s,
                    duration_s=round(end_s - start_s, 3),
                    is_60s=is_60s,
                    narration=narration.strip(),
                    visual_zh=visual_zh.strip(),
                    prompt_zh=prompt_zh,
                    prompt_en=prompt_en,
                    camera_motion=camera_motion.strip(),
                    motion_en=motion_en.strip(),
                    subtitle_raw=subtitle_raw.strip(),
                    subtitle_lines=_split_subtitle_lines(subtitle_raw),
                    t2v_prompt=_build_t2v_prompt(prompt_en, motion_en),
                    negative_prompt=COMPLIANCE_NEGATIVE_PROMPT,
                )
            )

        # Guarantee at least one 60s shot if a parsed story has table rows
        if shots and not any(s.is_60s for s in shots):
            for s in shots[: min(10, len(shots))]:
                s.is_60s = True

        notes = _extract_production_notes(body)
        stories.append(
            StorySpec(
                story_id=sid,
                title=title,
                dialect=dialect,
                narration_60s=narration_60s,
                narration_3min=narration_3min,
                shots=shots,
                tts_pronunciation_notes=notes["tts_pronunciation_notes"],
                music_notes=notes["music_notes"],
                titles=notes["titles"],
                tags=notes["tags"],
                comment_hook=notes["comment_hook"],
                verification_notes=notes["verification_notes"],
            )
        )

    stories.sort(key=lambda s: s.story_id)
    return StoryboardBatch(
        source_path=str(path),
        unified_style=UNIFIED_STYLE_STRING,
        negative_prompt=COMPLIANCE_NEGATIVE_PROMPT,
        stories=stories,
    )
