"""Detect manga text, number it in reading order and OCR it.

Install:  pip install transformers torch torchvision pillow manga-ocr
Server:   llama-server on port 9931 (see SERVER below)
Run:      python detect_bubbles.py pages
          python detect_bubbles.py pages --threshold 0.3
Results are saved in pages/boxes/.
"""
import argparse
import json
import re
import time
import unicodedata
import urllib.request
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from manga_ocr import MangaOcr
from transformers import pipeline

MODEL = "ogkalu/comic-text-and-bubble-detector"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SERVER = "http://localhost:9931/v1/chat/completions"
SYSTEM = """You are a professional Japanese-to-English manga translator. Translate the input lines into natural, idiomatic English dialogue and narration that fits speech bubbles.

Context and continuity:
- Lines are provided in reading order as a continuous scene.
- A sentence or clause may split across lines. Preserve the flow without inventing facts from missing panels.
- Infer omitted subjects, objects, and pronouns from surrounding lines and speaker register.

Names and honorifics:
- Romanize personal names and nicknames used to address or refer to characters instead of translating their literal meaning.
- Keep Japanese honorifics (-san, -kun, -chan, -sama, -sensei) attached to romanized names unless the prompt specifies localizing them.

Register and tone:
- Match speaker register: rude or blunt stays rude, keigo/polite stays polite, dialect or slang stays punchy without becoming caricatured.
- Do not censor, sanitize, or soften profanity, insults, or adult phrasing.
- Keep sound effects (SFX) brief and readable; leave pure visual/untranslatable grunts in brackets only if no natural English equivalent exists.

Output contract:
- Preserve exact line count: one output line per input line.
- Prefix each line with its original line number/ID (e.g., `1: ...`), matching the input format.
- Output ONLY the translated lines. No preamble, notes, explanations, or markdown fences."""


def ask(text):
    body = {"temperature": 0, "max_tokens": 512, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text}]}
    request = urllib.request.Request(
        SERVER, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def translate_batch(lines):
    """Return exactly one translation per input line."""
    if not lines:
        return []
    reply = ask("\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1)))
    found = {}
    for row in reply.splitlines():
        match = re.match(r"\s*(\d+)[.)]\s*(.+)", row)
        if match:
            found[int(match[1])] = match[2].strip()
    if sorted(found) == list(range(1, len(lines) + 1)):
        return [found[i] for i in range(1, len(lines) + 1)]
    # Numbers are missing or wrong, so translate one line at a time instead
    print("  (batch reply didn't match, retrying line by line)")
    return [ask(line) for line in lines]

def translate(lines):
    result = list(lines)   # a copy, dots stay as they are
    real = [i for i, line in enumerate(lines) if re.search(r"\w", line)]
    english = translate_batch([lines[i] for i in real])
    for i, text in zip(real, english):
        result[i] = text
    return result


def merge_overlaps(boxes, limit=0.5):
    """Merge text boxes that mostly cover each other. A box is (x1, y1, x2, y2)."""
    boxes = list(boxes)
    i = 0
    while i < len(boxes):
        j = i + 1
        while j < len(boxes):
            a, b = boxes[i], boxes[j]
            w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
            h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
            if smaller and w * h / smaller > limit:
                boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                del boxes[j]
                j = i + 1  # the box grew, so check the others again
            else:
                j += 1
        i += 1
    return boxes


def split(boxes, axis, slack):
    """Split boxes into groups separated by a gap along one axis (0 = x, 1 = y)."""
    groups, end = [], None
    for box in sorted(boxes, key=lambda b: b[axis]):
        lo, hi = box[axis] + slack, box[axis + 2] - slack
        if end is None or lo > end:
            groups.append([box])
            end = hi
        else:
            groups[-1].append(box)
            end = max(end, hi)
    return groups


def reading_order(boxes, slack):
    """Manga order: rows top to bottom, then columns right to left, recursively."""
    if len(boxes) <= 1:
        return list(boxes)
    rows = split(boxes, 1, slack)
    if len(rows) > 1:
        return [b for row in rows for b in reading_order(row, slack)]
    columns = split(boxes, 0, slack)
    if len(columns) > 1:
        return [b for col in reversed(columns) for b in reading_order(col, slack)]
    # Boxes are tangled: take the rightmost first, then the higher one
    return sorted(boxes, key=lambda b: (-(b[0] + b[2]), b[1]))

def clean(text):
    """Swap characters the default font can't draw (they show up as squares)."""
    text = unicodedata.normalize("NFKC", text)  # full-width dots and ! become normal ones
    return text.replace("\u2014", "-").replace("\u2013", "-")


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def inside(box, bubble):
    """True if the middle of the text box lies inside the bubble."""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return bubble[0] <= x <= bubble[2] and bubble[1] <= y <= bubble[3]


def layout_area(box, boxes, bubbles, page_width, min_width=130):
    """Choose where the English goes. Returns (area, needs_background)."""
    for bubble in bubbles:
        if inside(box, bubble) and sum(inside(other, bubble) for other in boxes) == 1:
            # The only text in this bubble, so use the bubble minus a margin
            mx = (bubble[2] - bubble[0]) * 0.12
            my = (bubble[3] - bubble[1]) * 0.12
            return (min(box[0], bubble[0] + mx), min(box[1], bubble[1] + my),
                    max(box[2], bubble[2] - mx), max(box[3], bubble[3] - my)), False
    x1, y1, x2, y2 = box
    extra = (min_width - (x2 - x1)) / 2
    if extra > 0:
        wide = (max(0, x1 - extra), y1, min(page_width, x2 + extra), y2)
        if not any(other != box and overlaps(wide, other) for other in boxes):
            return wide, True
    return box, False


def wrap(draw, text, font, width):
    rows = [""]
    for word in text.split():
        trial = (rows[-1] + " " + word).strip()
        if draw.textlength(trial, font=font) <= width or not rows[-1]:
            rows[-1] = trial
        else:
            rows.append(word)
    return "\n".join(rows)

def fit(draw, text, box):
    x1, y1, x2, y2 = box
    for size in range(32, 9, -2):
        font = ImageFont.load_default(size)
        wrapped = wrap(draw, text, font, x2 - x1)
        l, t, r, b = draw.multiline_textbbox((0, 0), wrapped, font=font)
        if r - l <= x2 - x1 and b - t <= y2 - y1:
            break
    return wrapped, font


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="folder containing manga pages")
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()

    if not args.folder.is_dir():
        raise SystemExit(f"Not a folder: {args.folder}")
    pages = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not pages:
        raise SystemExit(f"No images found in {args.folder}")

    device = 0 if torch.cuda.is_available() else -1
    print("Running on", "GPU" if device == 0 else "CPU")
    detect = pipeline("object-detection", model=MODEL, device=device)

    ocr = MangaOcr()
    output = args.folder / "boxes"
    output.mkdir(exist_ok=True)

    for path in pages:
        page = Image.open(path).convert("RGB")
        start = time.perf_counter()
        results = detect(page, threshold=args.threshold)
        seconds = time.perf_counter() - start

        texts, bubbles, counts = [], [], {}
        for r in results:
            label, b = r["label"], r["box"]
            counts[label] = counts.get(label, 0) + 1
            box = (b["xmin"], b["ymin"], b["xmax"], b["ymax"])
            if label == "bubble":
                bubbles.append(box)
            else:
                texts.append(box)

        ordered = reading_order(merge_overlaps(texts), slack=page.height * 0.015)
        print(f"{path.name}: {counts} in {seconds:.2f}s")

        # Read every crop BEFORE drawing, so the outlines don't confuse the OCR
        lines = [ocr(page.crop(box)) for box in ordered]
        start = time.perf_counter()
        english = translate(lines)
        print(f"  translated in {time.perf_counter() - start:.2f}s")
        for number, (japanese, result) in enumerate(zip(lines, english), 1):
            print(f"  {number}. {japanese}  ->  {result}")

        draw = ImageDraw.Draw(page)
        # Erase every box first, so a later white fill can't cover earlier English
        for box, line in zip(ordered, lines):
            if not re.search(r"\w", line):
                continue  # leave dots and !? as they are
            pad = 3
            x1, y1, x2, y2 = box
            draw.rounded_rectangle(
                (x1 - pad, y1 - pad, x2 + pad, y2 + pad), radius=20, fill="white")

        for box, line, result in zip(ordered, lines, english):
            if not re.search(r"\w", line):
                continue
            area, needs_background = layout_area(box, ordered, bubbles, page.width)
            x1, y1, x2, y2 = area
            wrapped, font = fit(draw, clean(result), area)
            left, top, right, bottom = draw.multiline_textbbox(
                (0, 0), wrapped, font=font, align="center")
            # Give half the leftover space to each side
            x = x1 + ((x2 - x1) - (right - left)) / 2 - left
            y = y1 + ((y2 - y1) - (bottom - top)) / 2 - top
            if needs_background:
                # A widened box can reach over the art, so put white behind the words
                draw.rounded_rectangle(
                    (x + left - 4, y + top - 4, x + right + 4, y + bottom + 4),
                    radius=8, fill="white")
            draw.multiline_text((x, y), wrapped, font=font, fill="black", align="center")

        # Keep the original extension in the name so page.jpg and page.png don't collide
        page.save(output / f"{path.stem}_{path.suffix[1:]}.png")


if __name__ == "__main__":
    main()