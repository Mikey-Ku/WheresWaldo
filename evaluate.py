"""Run the finder over every scene in data/scenes and score it.

A scene with a planted Waldo counts as a hit when the best box overlaps the
true box by IoU >= 0.5. An "absent" scene counts as correct when the best
score is under FOUND_SCORE.

    python evaluate.py            # prints a table, writes docs/results.json
"""
import json
import time

import cv2

from find import FOUND_SCORE
from scan import iou, scan


def main():
    ref = cv2.imread("data/reference/waldo.png")
    truth = json.load(open("data/truth.json"))
    results = {}
    print(f"{'variant':9s} {'hits':>7s} {'score':>6s} {'margin':>7s} {'sec':>5s}")
    # Score every scene of every variant with the same scan.
    for variant, pages in truth.items():
        rows = []
        for page, box in pages.items():
            scene = cv2.imread(f"data/scenes/{variant}/{page}")
            t0 = time.time()
            r = scan(scene, ref)
            r["seconds"] = round(time.time() - t0, 2)
            r["page"] = page
            r["truth"] = box
            # absent scenes are right when the scan says NOT FOUND; planted
            # scenes are right when the box overlaps the truth by half or more
            if box is None:
                r["correct"] = r["score"] < FOUND_SCORE
            else:
                r["iou"] = round(iou(r["box"], box), 3)
                r["correct"] = r["iou"] >= 0.5
            rows.append(r)
        # One line per variant: hits, mean score, mean margin, mean time.
        n = len(rows)
        hits = sum(r["correct"] for r in rows)
        score = sum(r["score"] for r in rows) / n
        margin = sum(r["margin"] for r in rows) / n
        secs = sum(r["seconds"] for r in rows) / n
        print(f"{variant:9s} {hits:>3d}/{n:<3d} {score:6.2f} {margin:7.2f} {secs:5.1f}", flush=True)
        results[variant] = {"hits": hits, "n": n, "mean_score": round(score, 3),
                            "mean_margin": round(margin, 3), "rows": rows}
    json.dump(results, open("docs/results.json", "w"), indent=1)
    print("wrote docs/results.json")


if __name__ == "__main__":
    main()
