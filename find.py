"""Find Waldo on one page and show the result.

    python find.py data/pages/5.jpg              # opens a window
    python find.py data/pages/5.jpg --out r.jpg --no-show

The cut-out collection is Waldo's head from every labeled page in
data/labels.json, except the page being searched (searching a page with its
own cut-out would be a lookup, not a search).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from scan import scan

LABELS = Path("data/labels.json")
PAGES = Path("data/pages")
CONFIDENT_SCORE = 6.5    # best z-score at or above this is reported as high confidence (see README)
COLORS = [(0, 0, 255), (0, 140, 255), (0, 200, 255), (200, 120, 0)]   # BGR: #1 red, then orange, yellow, blue


def load_labels():
    return {k: v for k, v in json.loads(LABELS.read_text()).items() if not k.startswith("_")}


def load_templates(labels, leave_out=None):
    """Cut Waldo's head out of every labeled page except leave_out."""
    templates = {}
    for page, (x, y, w, h) in labels.items():
        if page == leave_out:
            continue
        image = cv2.imread(str(PAGES / page))
        templates[page] = image[y:y + h, x:x + w].copy()
    return templates


def draw(scene, spots, truth=None):
    """Full page with the candidates numbered on it, and their zoomed views on the right."""
    # 1. The full page: numbered boxes (#1 thickest), and the true box in green if known.
    page = scene.copy()
    if truth is not None:
        x, y, w, h = truth
        cv2.rectangle(page, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 180, 0), 4)
    for i, spot in reversed(list(enumerate(spots))):
        x, y, w, h = spot["box"]
        cv2.rectangle(page, (x, y), (x + w, y + h), COLORS[i], 6 if i == 0 else 3)
        cv2.putText(page, str(i + 1), (x, max(30, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, COLORS[i], 4)

    # 2. The side panel: each candidate zoomed in, with its number and score.
    tiles = []
    for i, spot in enumerate(spots):
        x, y, w, h = spot["box"]
        pad = max(w, h) // 2
        crop = scene[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        crop = cv2.resize(crop, (260, int(260 * crop.shape[0] / crop.shape[1])), interpolation=cv2.INTER_CUBIC)
        label = np.full((50, 260, 3), 255, np.uint8)
        cv2.putText(label, f"#{i + 1}  score {spot['score']:.2f}", (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS[i], 2)
        tiles.append(cv2.copyMakeBorder(np.vstack([label, crop]), 0, 12, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    panel = np.vstack(tiles)

    # 3. Put them side by side at the same height.
    scale = panel.shape[0] / page.shape[0] if panel.shape[0] > page.shape[0] else 1.0
    page = cv2.resize(page, None, fx=scale, fy=scale)
    panel = cv2.copyMakeBorder(panel, 0, max(0, page.shape[0] - panel.shape[0]), 0, 0,
                               cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return np.hstack([page, np.full((page.shape[0], 16, 3), 255, np.uint8), panel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("--out", help="write the marked-up page here")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    # 1. Load the page and the cut-out collection (minus this page's own cut-out).
    scene = cv2.imread(args.page)
    labels = load_labels()
    name = Path(args.page).name
    templates = load_templates(labels, leave_out=name)

    # 2. Scan the page with every cut-out and time it.
    t0 = time.time()
    spots = scan(scene, templates)
    seconds = time.time() - t0

    # 3. Report the best spots and how confident the program is.
    print(f"page {args.page}  ({scene.shape[1]}x{scene.shape[0]}, {len(templates)} cut-outs, {seconds:.1f} s)")
    for i, spot in enumerate(spots):
        print(f"  #{i + 1}  box {spot['box']}  score {spot['score']:.3f}  (cut-out from page {spot['template']})")
    best = spots[0]["score"]
    if best >= CONFIDENT_SCORE:
        print(f"HIGH CONFIDENCE: best score {best:.2f}; Waldo should be in one of the numbered boxes, most likely #1")
    else:
        print(f"LOW CONFIDENCE: best score {best:.2f} is under {CONFIDENT_SCORE}; check all four boxes, "
              "and Waldo may not be on this page")

    # 4. Draw the result; save it and/or show it in a window.
    out = draw(scene, spots, labels.get(name))
    if args.out:
        cv2.imwrite(args.out, out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not args.no_show:
        view = cv2.resize(out, None, fx=min(1.0, 1600 / out.shape[1]), fy=min(1.0, 1600 / out.shape[1]))
        cv2.imshow("find", view)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
