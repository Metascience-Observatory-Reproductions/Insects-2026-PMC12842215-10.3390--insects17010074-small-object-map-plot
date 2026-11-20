"""Read the 120 plotted dots of Figure 9 (PDF page 18) out of the article PDF.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--insects17010074.pdf (open access, CC BY 4.0, not redistributed with this repository).
Writes two CSV files that the other scripts read:

  axes.csv     the tick marks of the figure: y ticks (PDF y coordinate, label = mAP-small) and
               x ticks (PDF x coordinate, label = model)
  <name>.csv   one row per dot, in the order the PDF draws them: model, dot number (1-15), PDF x and y
               (pt), the value read off the y axis (mAP-small) and the x position in model units
               (the model's tick mark is at 1, 2, ..., 8)

How it works: every dot is a stroked circle (four Bezier curves, 3.2 pt wide); its centre is the
centre of its bounding box. The y axis is calibrated from the nine tick marks 0.40 ... 0.56 (a short
horizontal line next to a numeric label): mAP-small = a + b * y_pt, by least squares. The x axis
is calibrated from the eight tick marks below the plot (model k at x_tick[k]; the spacing is uniform).

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--insects17010074.pdf"
OUT = HERE / "Insects-2026-PMC12842215-10.3390--insects17010074-small-object-map-plot.csv"
AXES = HERE / "axes.csv"
PAGE = 18
MODELS = ["YOLOv8n", "YOLOv11n", "YOLOX-Tiny", "MobileNetV3", "MobileViT", "EfficientDet-D0",
          "Tiny-DETR", "Light-HortiNet"]


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    text = page.get_text()
    missing = [m for m in MODELS if m not in text]
    assert not missing, f"model labels not found on page {PAGE}: {missing}"
    words = page.get_text("words")
    dots, yticks, xticks = [], [], set()
    for d in page.get_drawings(extended=True):
        if "rect" not in d or "items" not in d:
            continue
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if d["type"] == "s" and abs(r.width - 3.2) < 0.3 and abs(r.height - 3.2) < 0.3 and ops[0] == "c":
            dots.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d["type"] in ("s", "fs") and r.height == 0 and 1 < r.width < 4:
            yticks.append((r.x0, r.y0))
        elif d["type"] in ("s", "fs") and r.width == 0 and 1 < r.height < 7:
            xticks.add(round(r.x0, 3))
    ylab = []
    for x, y in yticks:
        lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - y) < 4 and x - 20 < w[2] < x + 1
               and re.fullmatch(r"0\.\d\d", w[4])]
        if lab:
            ylab.append((y, float(lab[0])))
    ylab.sort()
    xt = sorted(xticks)
    assert len(dots) == 120 and len(ylab) == 9 and len(xt) == 8, (len(dots), len(ylab), len(xt))
    yy = np.array([t[0] for t in ylab])
    vv = np.array([t[1] for t in ylab])
    b, a = np.polyfit(yy, vv, 1)
    print(f"y axis: mAP-small = {a:.6f} + {b:.8f} * y_pt, largest tick residual {np.abs(a + b * yy - vv).max():.2e}")
    xt = np.array(xt)
    print(f"x axis: ticks {xt[0]:.3f} ... {xt[-1]:.3f}, spacing {np.diff(xt).mean():.4f} pt "
          f"(range {np.diff(xt).min():.4f}-{np.diff(xt).max():.4f})")
    sp, x1 = np.diff(xt).mean(), xt[0]
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "tick_pt", "tick_label"])
        for y, v in ylab:
            w.writerow(["y", f"{y:.5f}", f"{v:.2f}"])
        for x, m in zip(xt, MODELS):
            w.writerow(["x", f"{x:.5f}", m])
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "dot", "draw_order", "x_pt", "y_pt", "mAP-small", "x_position"])
        for i, (x, y) in enumerate(dots):
            k = i // 15
            w.writerow([MODELS[k], i % 15 + 1, i + 1, f"{x:.5f}", f"{y:.5f}", f"{a + b * y:.8f}",
                        f"{1 + (x - x1) / sp:.6f}"])
    # each run of 15 dots must sit around its own model's tick mark
    for k in range(8):
        xs = [d[0] for d in dots[15 * k:15 * k + 15]]
        assert abs(np.mean(xs) - xt[k]) < 4, (k, np.mean(xs), xt[k])
    print(f"wrote {OUT.name}: 120 dots in 8 models of 15; wrote {AXES.name}")


if __name__ == "__main__":
    main()
