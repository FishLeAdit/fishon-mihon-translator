"""Step 4: turn Manga109-s into data/scenes.jsonl, one phone-sized page per line.

  python -m teacher.make_scenes
  python -m teacher.make_scenes --add 2000     (later: keeps the old pages, adds new training pages)

{"split": "train", "book": "...", "page": "012R", "ja": ["line 1", "line 2"]}

- Each image is two facing pages. They are cut apart, because the phone sees one page at a time.
- The lines are put in reading order, with the same rules as the app's ReadingOrder.kt.
- The text is written the way the phone's OCR writes it: "!" and "..." instead of the full-width signs.
- Whole series go to dev, so the student is never checked on a story it trained on.
- Pages are taken from every book in turn, so the first 250 are as varied as all 500.
"""
import argparse
import json
import random
import re
import unicodedata
import xml.etree.ElementTree as ElementTree
from collections import defaultdict
from pathlib import Path

FOLDER = "data/Manga109s_released_2026_05_21/Manga109s_released_2026_05_21/annotations"


def clean(text):
    text = "".join(unicodedata.normalize("NFKC", text).split())  # the OCR never writes spaces
    text = re.sub(r"\.{2,}", "...", text)
    return re.sub(r"・{4,}", "・・・", text)


def split(boxes, slack, start, end):
    """Groups of boxes with a gap between them. start and end pick the axis."""
    groups, group_end = [], 0
    for box in sorted(boxes, key=lambda b: b[start]):
        low, high = box[start] + slack, box[end] - slack
        if not groups or low > group_end:
            groups.append([box])
            group_end = high
        else:
            groups[-1].append(box)
            group_end = max(group_end, high)
    return groups


def reading_order(boxes, slack):
    """Rows top to bottom, then columns right to left. A box is (left, top, right, bottom, text)."""
    if len(boxes) <= 1:
        return boxes
    rows = split(boxes, slack, 1, 3)
    if len(rows) > 1:
        return [box for row in rows for box in reading_order(row, slack)]
    columns = split(boxes, slack, 0, 2)
    if len(columns) > 1:
        return [box for column in reversed(columns) for box in reading_order(column, slack)]
    return sorted(boxes, key=lambda b: (-(b[0] + b[2]), b[1]))


def pages(path):
    """Yields (name, lines) for each single page of a book, right page first."""
    for image in ElementTree.parse(path).getroot().iter("page"):
        middle, height = int(image.get("width")) / 2, int(image.get("height"))
        halves = {"R": [], "L": []}
        for text in image.iter("text"):
            left, top, right, bottom = (int(text.get(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            line = clean(text.text or "")
            if any(c.isalnum() for c in line):  # the app doesn't send lines without letters
                side = "R" if (left + right) / 2 > middle else "L"
                halves[side].append((left, top, right, bottom, line))
        for side, boxes in halves.items():
            ordered = reading_order(boxes, slack=height * 0.015)
            yield f"{int(image.get('index')):03}{side}", [box[4] for box in ordered]


def test_lines():
    """The longer lines of OpenMantra. Short ones like "えっ" turn up in every manga."""
    books = json.loads(Path("data/open-mantra/annotation.json").read_text(encoding="utf-8"))
    lines = {clean(t["text_ja"]) for b in books for p in b["pages"] for t in p["text"]}
    return {line for line in lines if len(line) >= 10}


def in_turn(books, count, rng):
    """Takes one random page from each book, then a second one from each, until there are enough."""
    piles = [rng.sample(scenes, len(scenes)) for scenes in books]
    picked = []
    while len(picked) < count and any(piles):
        for pile in rng.sample(piles, len(piles)):
            if pile and len(picked) < count:
                picked.append(pile.pop())
    return picked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(FOLDER))
    parser.add_argument("--count", type=int, default=500, help="pages in total, dev included")
    parser.add_argument("--add", type=int, help="keep the pages we have and add N training pages")
    parser.add_argument("--dev-pages", type=int, default=25)
    parser.add_argument("--dev-series", type=int, default=5, help="series kept out of training")
    parser.add_argument("--min-lines", type=int, default=2)
    parser.add_argument("--max-lines", type=int, default=20)
    args = parser.parse_args()
    output = Path("data/scenes.jsonl")
    old = []
    if args.add:
        old = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    test, leaks, series = test_lines(), 0, defaultdict(list)
    files = sorted(args.data.glob("*.xml"))
    if not files:
        raise SystemExit(f"No .xml files in {args.data}")
    for path in files:
        scenes = []
        for page, lines in pages(path):
            if not args.min_lines <= len(lines) <= args.max_lines:
                continue
            if test.intersection(lines):
                leaks += 1
                continue
            scenes.append({"book": path.stem, "page": page, "ja": lines})
        series[path.stem.split("_vol")[0]].append(scenes)  # LoveHina_vol01 and _vol14 stay together

    # Its own seed, so asking for more pages later keeps the same dev series
    held_back = set(random.Random(109).sample(sorted(series), args.dev_series))
    rng = random.Random(1)
    train_books = [b for s in sorted(series) if s not in held_back for b in series[s]]
    if args.add:
        # The same seed deals the old pages first, so ask for old + new and drop the old ones
        used = {(s["book"], s["page"]) for s in old}
        count = sum(s["split"] == "train" for s in old) + args.add
        dealt = in_turn(train_books, count, rng)
        parts = {"train": [s for s in dealt if (s["book"], s["page"]) not in used]}
        if len(parts["train"]) != args.add:
            print(f"Note: asked for {args.add} new pages, got {len(parts['train'])}")
    else:
        parts = {
            "train": in_turn(train_books, args.count - args.dev_pages, rng),
            "dev": in_turn([b for s in sorted(held_back) for b in series[s]], args.dev_pages, rng),
        }

    with open(output, "w", encoding="utf-8") as file:
        new = [{"split": name, **scene} for name, scenes in parts.items() for scene in scenes]
        for scene in old + new:
            file.write(json.dumps(scene, ensure_ascii=False) + "\n")

    for name, scenes in parts.items():
        lengths = [len(line) for s in scenes for line in s["ja"]]
        short = sum(n <= 4 for n in lengths) / len(lengths)
        print(f"{name}: {len(scenes)} pages from {len({s['book'] for s in scenes})} books, "
              f"{len(lengths)} lines, {short:.0%} of them 4 characters or shorter")
    print(f"dev series: {', '.join(sorted(held_back))}")
    print(f"{leaks} pages dropped for sharing a line with OpenMantra. Saved to {output}")


if __name__ == "__main__":
    main()
