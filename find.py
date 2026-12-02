"""Find the reference picture in a scene.

    python find.py data/scenes/plain/5.jpg            # uses data/reference/waldo.png
    python find.py scene.jpg --reference other.png --out result.png --no-show
"""
import argparse
import time

import cv2

from scan import scan

FOUND_SCORE = 0.70   # below this the best spot is probably not him (see README)


def draw(scene, result):
    """Red box on the best spot, a zoomed inset of it, and the score as a label."""
    x, y, w, h = result["box"]
    out = scene.copy()
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 3)
    # zoomed inset in the top-left corner
    pad = 20
    crop = scene[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    inset = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    ih, iw = inset.shape[:2]
    out[10:10 + ih, 10:10 + iw] = inset
    cv2.rectangle(out, (10, 10), (10 + iw, 10 + ih), (0, 0, 255), 2)
    # score and margin written under the inset
    label = f"score {result['score']:.2f}  margin {result['margin']:.2f}"
    cv2.rectangle(out, (10, 10 + ih), (10 + max(iw, 330), 10 + ih + 40), (255, 255, 255), -1)
    cv2.putText(out, label, (14, 10 + ih + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--reference", default="data/reference/waldo.png")
    ap.add_argument("--out", help="write the marked-up scene here")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    # 1. Load the scene and the picture we are looking for.
    scene = cv2.imread(args.scene)
    reference = cv2.imread(args.reference)

    # 2. Run the scan and time it.
    t0 = time.time()
    result = scan(scene, reference)
    seconds = time.time() - t0

    # 3. Report the best spot, its score, and the verdict.
    x, y, w, h = result["box"]
    verdict = "FOUND" if result["score"] >= FOUND_SCORE else "NOT FOUND (best spot is weak)"
    print(f"scene {args.scene}  ({scene.shape[1]}x{scene.shape[0]}, {seconds:.1f} s)")
    print(f"best spot: x={x} y={y} w={w} h={h}")
    print(f"score {result['score']:.3f}   margin over runner-up {result['margin']:.3f}")
    print(verdict)

    # 4. Draw the result; save it and/or show it in a window.
    out = draw(scene, result)
    if args.out:
        cv2.imwrite(args.out, out)
    if not args.no_show:
        view = cv2.resize(out, None, fx=min(1.0, 1400 / out.shape[1]), fy=min(1.0, 1400 / out.shape[1]))
        cv2.imshow("find", view)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
