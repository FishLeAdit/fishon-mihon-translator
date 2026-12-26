"""Count the lines and pages a model skipped. chrF hardly notices these, a reader does.

  python -m scoring.skipped hy-mt3 cat
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common.checks import skipped


def main():
    for name in sys.argv[1:]:
        records = json.loads(Path(f"results/{name}.json").read_text(encoding="utf-8"))
        pages, reasons = defaultdict(list), Counter()
        for r in records:
            if any(c.isalnum() for c in r["ja"]):  # the lines the app sends
                reason = skipped(r["ja"], r["out"])
                pages[r["page"]].append(reason)
                reasons[reason] += reason is not None
        lines = sum(map(len, pages.values()))
        count = sum(reasons.values())
        whole = [page for page, found in pages.items() if all(found)]
        print(f"{name}: {count} of {lines} lines skipped ({count / lines:.1%}), "
              f"{len(whole)} of {len(pages)} pages skipped entirely")
        for reason, n in reasons.most_common():
            if n:
                print(f"  {n} {reason}")


if __name__ == "__main__":
    main()
