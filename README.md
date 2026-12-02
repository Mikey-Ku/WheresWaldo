# WheresWaldo

Given a picture of Waldo, find him in a crowded page by brute force:
slide the picture over every position at every size, score each spot by
how well the pattern matches, and take the best one. One method, one
score, nothing stacked on top.

![example](docs/example_plain_5.jpg)

## The method

`scan.py` is the whole thing, about forty lines:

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

```bash
python find.py data/scenes/plain/5.jpg          # marks the spot, prints score and margin
python find.py some_scene.jpg --reference data/reference/waldo.png --out result.png
```

## The test set

There is no public set of pages where Waldo is drawn the same way twice;
in the books he is redrawn every page on purpose. So the test set is
built: the reference picture (cut from page 1, `data/reference/waldo.png`,
28 by 74 pixels) is planted into each of the 19 book pages at a random
spot. The pages keep their crowds, striped lookalikes and their own
hand-drawn Waldo, so the planted one has to be picked out of real clutter.

Each page is planted once per variant, 152 scenes in all
(`python make_dataset.py`, same scenes every run):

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

## Results

| Variant  | Hits        | Mean score | Mean margin | Seconds per page |
|----------|-------------|-----------:|------------:|-----------------:|
| plain    | 18 / 18     | 0.99       | 0.60        | 0.3 |
| size     | 18 / 18     | 0.84       | 0.45        | 0.3 |
| small    | 18 / 18     | 0.98       | 0.59        | 0.3 |
| rotate   | 13 / 18     | 0.58       | 0.19        | 0.3 |
| blur     | 18 / 18     | 0.77       | 0.32        | 0.3 |
| dark     | 18 / 18     | 0.99       | 0.60        | 0.3 |
| occluded | 18 / 18     | 0.77       | 0.37        | 0.3 |
| absent   | 18 / 18     | 0.39       | 0.01        | 0.3 |

A hit means the best box overlaps the true box by IoU >= 0.5. For
`absent`, correct means the best score came in under 0.70.
Full per-scene numbers are in [docs/results.json](docs/results.json).

**What the numbers say.**

- Position, size, brightness, blur and a covered lower third do not bother
  the scan. Size is handled by trying eleven sizes; brightness is handled
  by the normalization in the score; blur and occlusion lower the score
  but the right spot still wins by a wide margin.
- Pages with nothing planted never score above 0.47, and every planted
  copy that is not tilted scores above 0.70, so one fixed line separates
  "there" from "not there" with no overlap.
- Rotation is the one weakness, and it fails gracefully. The score drops
  steadily with tilt: about 0.9 at 2 degrees, under the 0.70 line at
  3 degrees (right box, but reported as NOT FOUND), about 0.5 at 7 degrees,
  and past 11 degrees a lookalike wins. A correlation scan compares pixels
  in place, so a tilted pattern simply is a different pattern. Trying a
  few tilted copies of the reference, the way sizes are tried, would fix
  this at the cost of more scanning.
- Page 1 is left out because the reference was cut from it, and its own
  Waldo would score a perfect 1.0.
- One caveat on the test set: the reference carries a sliver of its yellow
  page-1 backdrop, so part of what gets matched is that backdrop. A
  reference cut with a tighter outline would be a fairer picture.

## What this does not do: the real books

The same scan was tried on the real hand-drawn Waldo, with cut-outs taken
from other pages of the books as the reference:

| Reference picture                         | Pages found |
|-------------------------------------------|-------------|
| Cut from the same page (what online demos do) | 18 / 18 |
| Cut from a different page                 | 0 / 18      |
| Same picture planted into the pages (this project) | 18 / 18 |

Every online "find Waldo with template matching" demo cuts the reference
out of the very page it then searches, which is a lookup, not a search.
With a reference from any other page the plain scan finds nobody: Waldo
is redrawn each time, and the true spot loses to a striped lookalike by a
few hundredths every time. Pattern matching needs the pattern to be the
same, so this project tests exactly that case and says so.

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
docs/                   example output and results
```

## Setup

```bash
uv venv .venv && uv pip install -r requirements.txt --python .venv/bin/python
.venv/bin/python make_dataset.py
.venv/bin/python evaluate.py
```

Pages come from the Hey-Waldo dataset (ODbL); the artwork belongs to its
copyright holders.
