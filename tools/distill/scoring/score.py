"""Score whatever model llama-server is running, on OpenMantra.

It feeds the dataset's own Japanese text, so this measures the translator alone, not the OCR.

  git clone https://github.com/mantra-inc/open-mantra-dataset data/open-mantra
  llama-server -m MODEL.gguf --port 9931        (or: llama serve ...)
  python -m scoring.score --name hy-mt3
  python -m scoring.score --name cat --prompt cat     (CAT needs its own prompt)
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

from common.prompt import messages, number, parse


def ask(url, text, style):
    body = {"temperature": 0, "max_tokens": 1024, "messages": messages(text, style)}
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.load(response)["choices"][0]["message"]["content"]
    # llama-server leaves CAT's end marker in the text. The phone never shows it
    return reply.strip().removesuffix("</s>").strip()


def translate(url, lines, style):
    """One translation per line, and whether the numbered reply failed. Same steps as Translator.kt."""
    # Lines without letters (dots, !?) stay as they are
    real = [i for i, line in enumerate(lines) if any(c.isalnum() for c in line)]
    result = list(lines)
    if not real:
        return result, False
    asked = [lines[i] for i in real]
    english = parse(ask(url, number(asked), style), len(asked))
    failed = english is None
    if failed:
        english = [ask(url, ja, style) for ja in asked]
    for i, text in zip(real, english):
        result[i] = text
    return result, failed


def pages(path):
    for book in json.loads(path.read_text(encoding="utf-8")):
        for page in book["pages"]:
            lines = [(t["text_ja"].replace("\n", ""), t["text_en"].replace("\n", " "))
                     for t in page["text"]]
            if lines:
                yield f"{book['book_title']}/{page['page_index']}", lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="label for the result files")
    parser.add_argument("--data", type=Path, default=Path("data/open-mantra/annotation.json"))
    # 127.0.0.1, not localhost, which adds about 2 s per request on Windows
    parser.add_argument("--url", default="http://127.0.0.1:9931/v1/chat/completions")
    parser.add_argument("--prompt", choices=["app", "cat"], default="app",
                        help="app: our system prompt. cat: CAT's own short prompt")
    parser.add_argument("--limit", type=int, help="only the first N pages, for a quick try")
    args = parser.parse_args()

    records, fallbacks, start = [], 0, time.perf_counter()
    todo = list(pages(args.data))[: args.limit]
    for done, (page, lines) in enumerate(todo, 1):
        english, failed = translate(args.url, [ja for ja, _ in lines], args.prompt)
        fallbacks += failed
        records += [{"page": page, "ja": ja, "ref": ref, "out": out}
                    for (ja, ref), out in zip(lines, english)]
        print(f"\r{done}/{len(todo)} pages", end="", flush=True)

    seconds = time.perf_counter() - start
    outputs = [r["out"] for r in records]
    references = [[r["ref"] for r in records]]
    chrf = CHRF().corpus_score(outputs, references).score
    bleu = BLEU().corpus_score(outputs, references).score
    summary = (f"| {args.name} | {len(todo)} | {len(records)} | {chrf:.1f} | {bleu:.1f} | "
               f"{fallbacks} | {seconds / len(todo):.1f} |")

    results = Path("results")
    results.mkdir(exist_ok=True)
    (results / f"{args.name}.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(results / "results.md", "a", encoding="utf-8") as table:
        table.write(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
