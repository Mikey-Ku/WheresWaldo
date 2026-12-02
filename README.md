# WheresWaldo

Given a picture of Waldo, find him in a crowded page by brute force:
slide the picture over every position at every size, score each spot by
how well the pattern matches, and take the best one. One method, one
score, nothing stacked on top.

![example](docs/example_plain_5.jpg)

## How it works

`scan.py` is the whole method, about forty lines:

1. Resize the reference picture to eleven sizes, from half size to one
   and a half times.
2. For each size, slide it across the scene one pixel at a time. At every
   spot compute the normalized cross-correlation between the picture and
   the patch of scene under it (OpenCV `matchTemplate`, `TM_CCOEFF_NORMED`).
   This compares the *pattern* of light and dark, so overall brightness
   does not matter; a perfect match scores 1.0, no relation scores 0.
3. The best-scoring spot over all positions and sizes is the answer.
4. **Confidence** is that score. The **margin** is how far it is ahead
   of the best spot anywhere else on the page. A score under 0.70 is
   reported as NOT FOUND.

`find.py` runs the scan on one scene and draws the result: a red box on
the best spot, a zoomed inset of it, and the score and margin.

```bash
python find.py data/scenes/plain/5.jpg          # marks the spot, prints score and margin
python find.py some_scene.jpg --reference data/reference/waldo.png --out result.png
```

## The test set

There is no public set of pages where Waldo is drawn the same way twice;
in the books he is redrawn every page on purpose. So the test set is
built: the reference picture (cut from page 1, `data/reference/waldo.png`,
28 by 74 pixels) is planted into each of the other 18 book pages at a
random spot. The pages keep their crowds, striped lookalikes and their own
hand-drawn Waldo, so the planted one has to be picked out of real clutter.
Page 1 is left out because the reference was cut from it.

Each page is planted once per variant (`python make_dataset.py`, same
scenes every run):

| Variant  | What changes                                   |
|----------|------------------------------------------------|
| plain    | nothing                                        |
| size     | random size between 0.6x and 1.4x              |
| small    | half size                                      |
| rotate   | tilted up to 15 degrees either way             |
| blur     | whole scene blurred, sigma 1.5 px              |
| dark     | planted copy at 70 percent brightness          |
| occluded | lower third covered by a patch of the page     |
| absent   | nothing planted; the right answer is NOT FOUND |

`evaluate.py` runs the scan over every scene and prints hits, mean score
and mean margin per variant. A hit means the best box overlaps the true
box by IoU >= 0.5; for `absent`, correct means the best score came in
under 0.70.

## Layout

```
scan.py                 the method: brute-force scan, score, margin
find.py                 run it on one scene, draw the result
make_dataset.py         plant the reference into the pages, one scene per variant
evaluate.py             hit rate and confidence per variant
data/reference/waldo.png  the picture we look for
data/pages/             the 19 book pages (Hey-Waldo dataset, see data/pages/SOURCE.md)
data/scenes/            generated test scenes (not committed; rebuild with make_dataset.py)
data/truth.json         where each planted Waldo is
docs/                   example output and the figures used in the report
```

## Setup

```bash
uv venv .venv && uv pip install -r requirements.txt --python .venv/bin/python
.venv/bin/python make_dataset.py
.venv/bin/python evaluate.py
```

Pages come from the Hey-Waldo dataset (ODbL); the artwork belongs to its
copyright holders.
