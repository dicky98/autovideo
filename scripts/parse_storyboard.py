#!/usr/bin/env python3
"""Parse a batch Buddhist cultural stories Markdown storyboard into normalized JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autovideo.storyboard import parse_storyboard_markdown  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse storyboard Markdown to Wan 2.2 JSON spec.")
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "storyboards" / "batch2_buddhist_stories.md",
        help="Input storyboard Markdown path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "storyboards" / "batch2_parsed.json",
        help="Output parsed JSON path.",
    )
    args = parser.parse_args()

    batch = parse_storyboard_markdown(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(batch.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Parsed {len(batch.stories)} stories from {args.input} -> {args.output}")
    print(f"{'ID':>2}  {'Dialect':<12}  {'3min':>4}  {'60s':>3}  {'Chars60':>7}  {'Chars3m':>7}  Title")
    print("-" * 92)
    style_leftovers = 0
    for s in batch.stories:
        d = s.to_dict()
        for shot in s.shots:
            if "+STYLE" in shot.t2v_prompt or "+STYLE" in shot.prompt_en:
                style_leftovers += 1
        print(
            f"{s.story_id:>2}  {s.dialect:<12}  {d['shot_count_3min']:>4}  {d['shot_count_60s']:>3}  "
            f"{d['char_count_60s']:>7}  {d['char_count_3min']:>7}  {s.title}"
        )
    if style_leftovers:
        print(f"ERROR: found {style_leftovers} unexpanded +STYLE markers!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
