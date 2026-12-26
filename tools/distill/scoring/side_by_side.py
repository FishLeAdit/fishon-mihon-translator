"""Pick random lines and show two models next to each other, for reading by hand.

  python -m scoring.side_by_side hy-mt3 cat

Writes data/side-by-side.md, which git ignores: OpenMantra's text is CC BY-NC.
"""
import argparse
import json
import random
from pathlib import Path


def load(name):
    return json.loads(Path(f"results/{name}.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1, help="same seed, same lines")
    parser.add_argument("--min-length", type=int, default=8, help="skip shorter Japanese lines")
    args = parser.parse_args()

    a, b = load(args.a), load(args.b)
    if [(r["page"], r["ja"]) for r in a] != [(r["page"], r["ja"]) for r in b]:
        raise SystemExit("The two files don't hold the same lines")

    choices = [i for i, r in enumerate(a) if len(r["ja"]) >= args.min_length]
    picked = sorted(random.Random(args.seed).sample(choices, min(args.count, len(choices))))

    text = [f"# {args.a} and {args.b}", ""]
    for number, i in enumerate(picked, 1):
        text.append(f"## {number}. {a[i]['page']}")
        if i and a[i - 1]["page"] == a[i]["page"]:
            text.append(f"- Line before: {a[i - 1]['ja']} ({a[i - 1]['ref']})")
        text += [f"- **Japanese: {a[i]['ja']}**", f"- Human: {a[i]['ref']}",
                 f"- {args.a}: {' '.join(a[i]['out'].split())}",
                 f"- {args.b}: {' '.join(b[i]['out'].split())}", ""]
    output = Path("data/side-by-side.md")
    output.write_text("\n".join(text), encoding="utf-8")
    print(f"{len(picked)} lines written to {output}")


if __name__ == "__main__":
    main()
