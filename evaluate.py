"""Score the finder on every page, leave-one-out.

Each labeled page is searched with the cut-outs from all the OTHER pages,
never its own. A page counts as a hit when one of the four boxes the
program marks overlaps Waldo's true box by IoU >= 0.5. The stricter count,
Waldo as the #1 box, is printed too. Page 16 has no Waldo, so the right
answer there is NOT FOUND.

    python evaluate.py           # prints a table, writes docs/results.json
"""
import json
import time
from pathlib import Path

import cv2

from find import FOUND_SCORE, PAGES, load_labels, load_templates
from scan import iou, scan


def main():
    labels = load_labels()
    pages = sorted((p.name for p in PAGES.glob("*.jpg")), key=lambda n: int(Path(n).stem))
    rows = []
    print(f"{'page':>5} {'result':>12} {'score':>6} {'Waldo ranked':>13} {'sec':>5}")

    # Search every page with every other page's cut-out.
    for page in pages:
        scene = cv2.imread(str(PAGES / page))
        templates = load_templates(labels, leave_out=page)
        t0 = time.time()
        spots = scan(scene, templates, top_k=10)
        seconds = time.time() - t0

        # Where does the true Waldo sit in the ranked list? (None = not in the top 10)
        truth = labels.get(page)
        rank = None
        if truth is not None:
            rank = next((i + 1 for i, s in enumerate(spots) if iou(s["box"], truth) >= 0.5), None)
        found = spots[0]["score"] >= FOUND_SCORE
        if truth is None:
            result = "correct" if not found else "false alarm"
        else:
            result = "hit" if rank and rank <= 4 else "miss"

        rows.append({"page": page, "result": result, "found": found, "rank": rank,
                     "score": round(spots[0]["score"], 3), "seconds": round(seconds, 1), "truth": truth,
                     "top": [{**s, "box": list(s["box"])} for s in spots[:4]]})
        print(f"{Path(page).stem:>5} {result:>12} {rows[-1]['score']:6.3f} "
              f"{str(rank) if rank else '-':>13} {seconds:5.1f}", flush=True)

    # Summary: on the pages that have Waldo, how often he is in the four boxes, and how often he is #1.
    with_waldo = [r for r in rows if r["truth"] is not None]
    n = len(with_waldo)
    top4 = sum(r["result"] == "hit" for r in with_waldo)
    first = sum(r["rank"] == 1 for r in with_waldo)
    print(f"\nWaldo in the top 4: {top4} / {n} ({top4 / n:.0%})    Waldo is #1: {first} / {n} ({first / n:.0%})")
    json.dump({"found_score": FOUND_SCORE, "top4": top4, "first": first, "pages": n, "rows": rows},
              open("docs/results.json", "w"), indent=1)
    print("wrote docs/results.json")


if __name__ == "__main__":
    main()
