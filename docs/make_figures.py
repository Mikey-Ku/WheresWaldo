"""Figures for the report: the planted variants, and score against tilt."""
import json
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

truth = json.load(open("data/truth.json"))
results = json.load(open("docs/results.json"))

# 1. the same planted Waldo on page 5 across the variants
strips = []
for v in ["plain", "small", "rotate", "blur", "dark", "occluded"]:
    x, y, w, h = truth[v]["5.jpg"]
    im = cv2.imread(f"data/scenes/{v}/5.jpg")
    c = im[max(0, y - 20):y + h + 20, max(0, x - 20):x + w + 20].copy()
    c = cv2.resize(c, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(c, (0, 0), (c.shape[1] - 1, 36), (255, 255, 255), -1)
    cv2.putText(c, v, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    strips.append(c)
H = max(s.shape[0] for s in strips)
strips = [cv2.copyMakeBorder(s, 0, H - s.shape[0], 0, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for s in strips]
cv2.imwrite("docs/report_figures/variants_page5.jpg", cv2.hconcat(strips), [cv2.IMWRITE_JPEG_QUALITY, 92])

# 2. score against tilt for the rotate variant
pts = []
for r in results["rotate"]["rows"]:
    rng = random.Random(f"rotate/{r['page']}")
    rng.uniform(1.0, 1.0)                      # the size draw comes first in make_dataset
    angle = abs(rng.uniform(-15, 15))
    pts.append((angle, r["score"], r["correct"]))
fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
for a, s, ok in pts:
    ax.plot(a, s, "o", color="tab:green" if ok else "tab:red", ms=7)
ax.axhline(0.70, ls="--", color="gray", lw=1)
ax.text(14.9, 0.715, "NOT FOUND line (0.70)", ha="right", va="bottom", fontsize=8, color="gray")
ax.set_xlabel("tilt of the planted Waldo (degrees)")
ax.set_ylabel("best score on the page")
ax.set_ylim(0.3, 1.02)
ax.set_xlim(-0.5, 15.5)
ax.plot([], [], "o", color="tab:green", label="box on Waldo")
ax.plot([], [], "o", color="tab:red", label="box on a lookalike")
ax.legend(loc="upper right", fontsize=8)
ax.set_title("A tilted pattern is a different pattern", fontsize=10)
fig.tight_layout()
fig.savefig("docs/report_figures/rotation_curve.png")

# 3. the example outputs, already made by find.py
import shutil
shutil.copy("docs/example_plain_5.jpg", "docs/report_figures/output_plain_5.jpg")
shutil.copy("docs/example_absent_5.jpg", "docs/report_figures/output_absent_5.jpg")
shutil.copy("docs/reference_8x.png", "docs/report_figures/reference_8x.png")
print("figures written")
