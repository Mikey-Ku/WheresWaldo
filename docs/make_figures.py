"""Figures for the report, made from the real program output.

    python docs/make_figures.py     # run evaluate.py first; reads docs/results.json

Writes docs/report_figures/:
    collection.png      every Waldo cut-out in the collection, enlarged
    result_hit.jpg      a page where #1 is Waldo
    result_ranked.jpg   a page where Waldo is in the top 4 but not #1
    result_absent.jpg   page 16, which has no Waldo
    confidence.png      the #1 score on every page, against the confidence line
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so find.py imports from docs/
from find import CONFIDENT_SCORE, PAGES, draw, load_labels, load_templates  # noqa: E402

OUT = Path("docs/report_figures")
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.iterdir():               # start from an empty folder
    old.unlink()

labels = load_labels()
results = json.load(open("docs/results.json"))
rows = {r["page"]: r for r in results["rows"]}

# 1. The collection: every cut-out at the same height, with its page number.
tiles = []
for page, image in load_templates(labels).items():
    big = cv2.resize(image, (int(160 * image.shape[1] / image.shape[0]), 160), interpolation=cv2.INTER_NEAREST)
    label = np.full((36, big.shape[1], 3), 255, np.uint8)
    cv2.putText(label, f"page {Path(page).stem}", (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    tiles.append(cv2.copyMakeBorder(np.vstack([big, label]), 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
half = (len(tiles) + 1) // 2
row1, row2 = tiles[:half], tiles[half:]
width = lambda r: sum(t.shape[1] for t in r)
W = max(width(row1), width(row2))
pad = lambda r: cv2.copyMakeBorder(np.hstack(r), 0, 0, 0, W - width(r), cv2.BORDER_CONSTANT, value=(255, 255, 255))
cv2.imwrite(str(OUT / "collection.png"), np.vstack([pad(row1), pad(row2)]))


# 2-4. Program output on three pages, redrawn from the saved results.
def save(page, name):
    scene = cv2.imread(str(PAGES / page))
    spots = [{**s, "box": tuple(s["box"])} for s in rows[page]["top"]]
    img = draw(scene, spots, labels.get(page))
    img = cv2.resize(img, None, fx=1800 / img.shape[1], fy=1800 / img.shape[1], interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{name}: page {page}, {rows[page]['result']}, Waldo ranked {rows[page]['rank']}")


hit = next(r["page"] for r in results["rows"] if r["rank"] == 1)
ranked = next((r["page"] for r in results["rows"] if r["rank"] and 1 < r["rank"] <= 4), None)
save(hit, "result_hit.jpg")
if ranked:
    save(ranked, "result_ranked.jpg")
save("16.jpg", "result_absent.jpg")

# 5. Confidence: the #1 score on every page, green when Waldo is in the four boxes, red when he is not.
fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
for i, r in enumerate(results["rows"]):
    if r["truth"] is None:
        color, marker = "gray", "s"          # page 16: no Waldo on the page
    else:
        color, marker = ("tab:green", "o") if r["result"] == "FOUND" else ("tab:red", "o")
    ax.plot(i, r["score"], marker, color=color, ms=8)
ax.axhline(CONFIDENT_SCORE, ls="--", color="black", lw=1)
ax.text(-0.4, CONFIDENT_SCORE + 0.08, f"high confidence line ({CONFIDENT_SCORE})", ha="left", fontsize=8)
ax.set_xticks(range(len(rows)), [Path(r["page"]).stem for r in results["rows"]], fontsize=8)
ax.set_xlabel("page")
ax.set_ylabel("#1 score (z-score)")
ax.plot([], [], "o", color="tab:green", label="FOUND (Waldo in the top 4)")
ax.plot([], [], "o", color="tab:red", label="MISSED")
ax.plot([], [], "s", color="gray", label="page with no Waldo")
ax.set_ylim(4.5, 8.9)
ax.legend(loc="upper center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "confidence.png")
print("figures written to", OUT)
