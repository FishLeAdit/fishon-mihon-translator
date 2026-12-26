"""Step 4: have the teacher translate data/scenes.jsonl into data/train.jsonl and data/dev.jsonl.

  llama-server -hf tencent/Hy-MT3-7B-GGUF:Q4_K_M --port 9931
  python -m teacher.make_pairs --limit 5     (a quick try)
  python -m teacher.make_pairs               (the rest)

Every page is saved as soon as it's done. Stop with Ctrl+C, run it again, and it carries on.
Pages that fail a check go to data/rejected.jsonl with the reason, so they can be read too.
"""
import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from common.checks import skipped
from common.prompt import number, parse
from scoring.score import ask

DATA = Path("data")
EXTRA_NUMBER = re.compile(r"\d+[.):]\s")  # "1. 1. Hello" leaves "1. Hello" after parse()
LOOP = re.compile(r"(.{6,}?)\1{3,}")  # the same 6 or more characters, 4 times in a row


def read(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def problem(japanese, english):
    """Why this page can't be used for training, or None if it looks fine."""
    if english is None:
        return "numbers don't match"
    seen = {}
    for ja, en in zip(japanese, english):
        if skipped(ja, en):
            return skipped(ja, en)
        if EXTRA_NUMBER.match(en) and not ja[0].isdigit():
            return "extra number"
        if LOOP.search(en):
            return "loops"
        if len(en) > 60 + 6 * len(ja):
            return "far too long"
        if len(en) > 15 and seen.setdefault(en, ja) != ja:
            return "same English for different lines"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://127.0.0.1:9931")
    parser.add_argument("--limit", type=int, help="stop after N new pages")
    args = parser.parse_args()

    with urllib.request.urlopen(f"{args.server}/v1/models", timeout=10) as response:
        teacher = Path(json.load(response)["data"][0]["id"]).name
    print(f"Teacher: {teacher}")

    outputs = {name: DATA / f"{name}.jsonl" for name in ("train", "dev", "rejected")}
    done = {(r["book"], r["page"]) for path in outputs.values() for r in read(path)}
    todo = [s for s in read(DATA / "scenes.jsonl") if (s["book"], s["page"]) not in done]
    todo = todo[: args.limit]
    print(f"{len(done)} pages already done, {len(todo)} to go")

    rejected, start = 0, time.perf_counter()
    for count, scene in enumerate(todo, 1):
        reply = ask(f"{args.server}/v1/chat/completions", number(scene["ja"]), "app")
        english = parse(reply, len(scene["ja"]))
        reason = problem(scene["ja"], english)

        record = {"book": scene["book"], "page": scene["page"], "teacher": teacher, "ja": scene["ja"]}
        if reason:
            rejected += 1
            record.update(split=scene["split"], reason=reason, reply=reply)
        else:
            record["en"] = english
        with open(outputs["rejected" if reason else scene["split"]], "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

        left = (time.perf_counter() - start) / count * (len(todo) - count) / 60
        print(f"\r{count}/{len(todo)} pages, {rejected} rejected, {left:.0f} min left   ",
              end="", flush=True)
    print()


if __name__ == "__main__":
    main()
