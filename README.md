# WheresWaldo

Find Waldo on a crowded Where's Waldo page with plain image processing and
no trained model. The program scans the page with a collection of cut-outs
of Waldo's head taken from other pages, scores every spot for how well it
matches, and marks the best four spots. Waldo counts as found when he is
in one of those four boxes.

![example](docs/report_figures/result_hit.jpg)

## How it works

`scan.py` is the whole method:

1. **The collection.** `data/labels.json` holds a box around Waldo's head
   on each of 19 pages. Cutting those boxes out gives 19 small pictures of
   Waldo, each drawn a little differently. When a page is searched, its own
   cut-out is left out, so the program never searches a page with a copy of
   the Waldo it is looking for.
2. **Many sizes.** Waldo is not the same size on every page, so each
   cut-out is tried at nine sizes, from 0.6 to 1.4 times its own size.
3. **Slide and score.** Each cut-out, at each size, is slid across the page
   one pixel at a time. Every spot gets a normalized cross-correlation score
   (OpenCV `matchTemplate`, `TM_CCOEFF_NORMED`), which compares the pattern
   of light and dark and ignores overall brightness.
4. **Compare with the rest of the page.** Each score is turned into a
   z-score: how many standard deviations the spot is above a typical spot on
   this page. This keeps a small cut-out, which matches clutter everywhere,
   from winning just by being small.
5. **Highest score wins.** Every spot from every cut-out goes into one list,
   sorted by z-score. Spots that overlap a better one are dropped, so the
   same place found by several cut-outs counts once. The top four are kept.
6. **Confidence.** The #1 spot's z-score is the confidence. At 6.5 or above
   the program reports high confidence: Waldo should be in one of the four
   boxes, most likely #1. Below that it reports low confidence: check all
   four boxes, and Waldo may not be on the page at all.

`find.py` runs this on one page. It draws the four best spots, numbered,
on the full page, and shows each one zoomed in beside it with its score.
If the page is labeled, Waldo's true box is drawn in green.

```bash
python find.py data/pages/9.jpg                      # opens a window
python find.py data/pages/9.jpg --out result.jpg --no-show
```

`evaluate.py` runs every page the same way. Waldo counts as FOUND when he
is in one of the four boxes and MISSED when he is not; it also reports how
often he is #1.

## Layout

```
scan.py                 the method: scan with every cut-out, z-score, top spots
find.py                 run it on one page and draw the result
evaluate.py             run every page, leave-one-out
data/pages/             the 20 book pages (where each came from: data/pages/SOURCE.md)
data/labels.json        Waldo's box on each page (page 16 has no Waldo)
docs/make_figures.py    the figures used in the report
docs/report_figures/    those figures
```

## Setup

```bash
uv venv .venv && uv pip install -r requirements.txt --python .venv/bin/python
.venv/bin/python find.py data/pages/9.jpg
.venv/bin/python evaluate.py
```

The Where's Waldo artwork belongs to its copyright holders; see
`data/pages/SOURCE.md` for where each page came from.
