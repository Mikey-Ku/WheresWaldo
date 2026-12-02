"""Build the test set: plant the reference Waldo into each of the 19 book
pages at a known spot, once per difficulty variant.

The pages stay as they are, crowds, lookalikes and the hand-drawn Waldo
included, so the planted one has to be picked out of real clutter.

    python make_dataset.py        # writes data/scenes/<variant>/<page>.jpg and data/truth.json
"""
import json
import os
import random

import cv2
import numpy as np

PAGES = "data/pages"
OUT = "data/scenes"
REFERENCE = "data/reference/waldo.png"

# name -> how the planted copy differs from the reference
VARIANTS = {
    "plain":    dict(),
    "size":     dict(size=(0.6, 1.4)),      # random size in this range
    "small":    dict(size=(0.5, 0.5)),
    "rotate":   dict(angle=(-15, 15)),
    "blur":     dict(blur=1.5),             # Gaussian blur, sigma in pixels
    "dark":     dict(gain=0.7),             # 70 percent brightness
    "occluded": dict(occlude=0.3),          # a third of him covered by a patch of page
    "absent":   dict(absent=True),          # nothing planted: the finder should say NOT FOUND
}


def place(scene, sprite, x, y, mask):
    h, w = sprite.shape[:2]
    region = scene[y:y + h, x:x + w]
    region[mask] = sprite[mask]


def plant(scene, ref, spec, rng):
    """Return (scene with Waldo planted, true box) or (scene, None) if absent."""
    scene = scene.copy()
    if spec.get("absent"):
        return scene, None

    sprite = ref.copy()
    mask = np.ones(sprite.shape[:2], dtype=bool)

    # size: shrink or enlarge the copy
    lo, hi = spec.get("size", (1.0, 1.0))
    s = rng.uniform(lo, hi)
    if s != 1.0:
        sprite = cv2.resize(sprite, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        mask = np.ones(sprite.shape[:2], dtype=bool)

    # rotation: tilt the copy, keeping the whole thing inside its box
    if "angle" in spec:
        a = rng.uniform(*spec["angle"])
        h, w = sprite.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(w * cos + h * sin), int(w * sin + h * cos)
        m[0, 2] += nw / 2 - w / 2
        m[1, 2] += nh / 2 - h / 2
        sprite = cv2.warpAffine(sprite, m, (nw, nh))
        mask = cv2.warpAffine(mask.astype(np.uint8), m, (nw, nh)).astype(bool)

    # brightness: dim the copy
    if "gain" in spec:
        sprite = np.clip(sprite.astype(np.float32) * spec["gain"], 0, 255).astype(np.uint8)

    # position: a random spot that keeps the copy fully on the page
    h, w = sprite.shape[:2]
    H, W = scene.shape[:2]
    x, y = rng.randint(0, W - w - 1), rng.randint(0, H - h - 1)

    if "occlude" in spec:
        # cover the lower part of him with a patch taken elsewhere on the page
        cut = int(h * spec["occlude"])
        px, py = rng.randint(0, W - w - 1), rng.randint(0, H - cut - 1)
        patch = scene[py:py + cut, px:px + w].copy()
        sprite[h - cut:, :] = patch
        mask[h - cut:, :] = True

    place(scene, sprite, x, y, mask)

    # blur: soften the whole scene after planting, so the copy blurs with it
    if "blur" in spec:
        scene = cv2.GaussianBlur(scene, (0, 0), spec["blur"])

    return scene, [int(x), int(y), int(w), int(h)]


def main():
    ref = cv2.imread(REFERENCE)
    # page 1 is where the reference was cut from, so its own Waldo would score
    # a perfect 1.0; it is left out of the test
    pages = sorted(f for f in os.listdir(PAGES) if f.endswith(".jpg") and f != "1.jpg")
    truth = {}
    for name, spec in VARIANTS.items():
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        truth[name] = {}
        for page in pages:
            rng = random.Random(f"{name}/{page}")   # same scene every run
            scene = cv2.imread(f"{PAGES}/{page}")
            out, box = plant(scene, ref, spec, rng)
            cv2.imwrite(f"{OUT}/{name}/{page}", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
            truth[name][page] = box
        print(f"{name:9s} {len(pages)} scenes")
    json.dump(truth, open("data/truth.json", "w"), indent=1)
    print("wrote data/truth.json")


if __name__ == "__main__":
    main()
