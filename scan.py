"""The whole method: a brute-force scan.

Slide the reference picture over the scene at every position and at every
size in SIZES. Score each spot with normalized cross-correlation (how well
the pattern of light and dark matches, ignoring overall brightness). The
best-scoring spot wins. Confidence is that score, and the margin is how far
it is ahead of the best spot anywhere else on the page.
"""
import cv2
import numpy as np

SIZES = np.linspace(0.5, 1.5, 11)   # reference scaled from half size to 1.5x


def scan(scene, reference, sizes=SIZES):
    """Return {"box": (x, y, w, h), "score": float, "margin": float}."""
    maps = []
    for s in sizes:
        ref = cv2.resize(reference, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = ref.shape[:2]
        if h >= scene.shape[0] or w >= scene.shape[1]:
            continue
        scores = cv2.matchTemplate(scene, ref, cv2.TM_CCOEFF_NORMED)
        maps.append((scores, w, h))

    # best spot over every position and size
    best_score, best_box = -1.0, None
    for scores, w, h in maps:
        _, high, _, (x, y) = cv2.minMaxLoc(scores)
        if high > best_score:
            best_score, best_box = float(high), (x, y, w, h)

    # runner-up: best score anywhere that does not overlap the winner
    bx, by, bw, bh = best_box
    runner_up = -1.0
    for scores, w, h in maps:
        s = scores.copy()
        s[max(0, by - h):by + bh, max(0, bx - w):bx + bw] = -1.0
        runner_up = max(runner_up, float(s.max()))

    return {"box": best_box, "score": best_score, "margin": best_score - runner_up}


def iou(a, b):
    """Overlap of two (x, y, w, h) boxes: intersection over union."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)
