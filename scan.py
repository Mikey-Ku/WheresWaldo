"""The whole method: scan the page with every Waldo cut-out we have.

We have a collection of cut-outs of Waldo's head, one from each labeled
page. Each cut-out is slid over the page at every position and at several
sizes, and every spot gets a match score (normalized cross-correlation).
That score is then turned into a z-score: how many standard deviations the
spot is above a typical spot on this page for this cut-out and size. The
spots with the highest z-scores, from any cut-out, are the answer.
"""
import cv2
import numpy as np

SIZES = np.linspace(0.6, 1.4, 9)   # each cut-out tried from 0.6x to 1.4x its size
PEAKS_PER_MAP = 3                  # best spots kept from each cut-out at each size


def scan(scene, templates, top_k=4, sizes=SIZES):
    """Return the top_k best spots on the scene, best first.

    templates is a dict {name: image}. Each spot is
    {"box": (x, y, w, h), "score": float, "template": name}, where score is
    the z-score described at the top of this file.
    """
    # 1. Slide every cut-out over the page at every size and keep its best spots.
    spots = []
    for name, template in templates.items():
        for s in sizes:
            interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
            t = cv2.resize(template, None, fx=s, fy=s, interpolation=interp)
            h, w = t.shape[:2]
            if h >= scene.shape[0] or w >= scene.shape[1]:
                continue
            scores = cv2.matchTemplate(scene, t, cv2.TM_CCOEFF_NORMED)
            scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
            # z-score: compare each spot with the rest of this page, so a small
            # cut-out that matches clutter everywhere does not win by default
            scores = (scores - scores.mean()) / (scores.std() + 1e-9)
            for _ in range(PEAKS_PER_MAP):
                _, high, _, (x, y) = cv2.minMaxLoc(scores)
                spots.append({"box": (x, y, w, h), "score": float(high), "template": name})
                # blank this spot so the next pick is somewhere else
                scores[max(0, y - h):y + h, max(0, x - w):x + w] = -np.inf

    # 2. Sort every spot from every cut-out by score; the highest wins.
    spots.sort(key=lambda spot: spot["score"], reverse=True)

    # 3. Keep the top_k that do not overlap a better one (the same Waldo
    #    found by several cut-outs should count once).
    best = []
    for spot in spots:
        if all(iou(spot["box"], kept["box"]) <= 0.3 for kept in best):
            best.append(spot)
        if len(best) == top_k:
            break
    return best


def iou(a, b):
    """Overlap of two (x, y, w, h) boxes: intersection over union."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)
