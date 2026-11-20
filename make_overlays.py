"""Overlay the generated values on Figure 9 of the article PDF (page 18).

Left: the figure as published. Right: the same figure with
  - a red ring around every dot that replay.py reproduces (both its height and its horizontal offset),
  - a black cross at the generated position (height = mean + 0.01 z, x = model number + 0.06 z),
  - a grey ring around every dot that is not reproduced (none in this figure),
  - each model's group labelled with its stream positions and constants.

Writes overlays/figure_9_overlay.png and a close-up overlays/figure_9_zoom_light-hortinet.png.
Needs PyMuPDF, NumPy and matplotlib. Run replay.py and extract_figure_points.py first (compare.csv, axes.csv).
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--insects17010074.pdf"
DOTS = HERE / "Insects-2026-PMC12842215-10.3390--insects17010074-small-object-map-plot.csv"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
PT_Y, PT_X = 15.4237, 46.2169
TOL_Y, TOL_X = 0.001 / PT_Y * 0.02, 0.001 / PT_X      # as in replay.py
MEANS = [0.463, 0.478, 0.441, 0.418, 0.456, 0.449, 0.432, 0.536]
RED = "#d62728"


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    dots = list(csv.DictReader(open(DOTS, encoding="utf-8")))
    comp = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
    ax = list(csv.DictReader(open(HERE / "axes.csv")))
    yt = np.array([[float(a["tick_pt"]), float(a["tick_label"])] for a in ax if a["axis"] == "y"])
    xt = np.array([float(a["tick_pt"]) for a in ax if a["axis"] == "x"])
    b, a = np.polyfit(yt[:, 0], yt[:, 1], 1)                  # mAP-small = a + b * y_pt
    sp = np.diff(xt).mean()
    X, Y, XG, YG, ok = [], [], [], [], []
    for d, c in zip(dots, comp):
        assert (d["model"], d["dot"]) == (c["model"], c["dot"])
        X.append(float(d["x_pt"]))
        Y.append(float(d["y_pt"]))
        XG.append(xt[0] + (float(c["x_position_generated"]) - 1) * sp)       # generated value -> PDF x (pt)
        YG.append((float(c["mAP-small_generated"]) - a) / b)                 # generated value -> PDF y (pt)
        ok.append(abs(float(c["mAP-small_diff"])) <= TOL_Y and abs(float(c["x_position_diff"])) <= TOL_X)
    X, Y, XG, YG, ok = map(np.array, (X, Y, XG, YG, ok))
    maxd = max(max(abs(float(c["mAP-small_diff"])) for c in comp), 0)

    page = fitz.open(str(PDF))[17]
    clip = fitz.Rect(150, 100, 582, 292)
    img = render(page, clip)
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), dpi=200)
    for a_ in axs:
        a_.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        a_.set_xlim(clip.x0, clip.x1)
        a_.set_ylim(clip.y1, clip.y0 - 24)      # white band above the figure for the labels
        a_.axis("off")
    axs[0].set_title("Figure 9 as published", fontsize=11)
    axs[1].set_title(f"Figure 9: {int(ok.sum())} of {len(ok)} dots reproduced by "
                     f"np.random.seed(0); np.random.normal()", fontsize=11)
    r = axs[1]
    r.scatter(X[~ok], Y[~ok], s=40, facecolors="none", edgecolors="0.55", linewidths=0.8)
    r.scatter(X[ok], Y[ok], s=44, facecolors="none", edgecolors=RED, linewidths=0.9)
    r.scatter(XG[ok], YG[ok], s=22, marker="+", color="black", linewidths=0.8)
    for k in range(8):
        r.annotate(f"y draws {15 * k}-{15 * k + 14}\n{MEANS[k]} + 0.01 z\nx draws {120 + 15 * k}-{134 + 15 * k}\n"
                   f"{k + 1} + 0.06 z", (xt[k], 98), ha="center", va="bottom", fontsize=4.6, color=RED,
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=RED, lw=0.4, alpha=0.95))
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.075, f"max |published - generated| in this figure: {maxd:.1e} mAP-small units "
             f"({maxd / 0.02 * PT_Y:.5f} pt) in height; "
             f"{max(abs(float(c['x_position_diff'])) for c in comp):.1e} model units in x", ha="center",
             fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.13, wspace=0.02)
    fig.savefig(OUT / "figure_9_overlay.png")
    plt.close(fig)

    # close-up of the last (densest) group
    s = slice(105, 120)
    zc = fitz.Rect(X[s].min() - 8, Y[s].min() - 8, X[s].max() + 8, Y[s].max() + 8)
    fz, az = plt.subplots(figsize=(4.2, 4.2 * zc.height / zc.width + 0.6), dpi=250)
    az.imshow(render(page, zc), extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    az.scatter(X[s], Y[s], s=110, facecolors="none", edgecolors=RED, linewidths=0.8)
    az.scatter(XG[s], YG[s], s=70, marker="+", color="black", linewidths=0.8)
    az.set_xlim(zc.x0, zc.x1)
    az.set_ylim(zc.y1, zc.y0)
    az.axis("off")
    az.set_title("Figure 9, Light-HortiNet (close-up)\nred ring = published dot, black + = 0.536 + 0.01 z, 8 + 0.06 z",
                 fontsize=7)
    fz.tight_layout()
    fz.savefig(OUT / "figure_9_zoom_light-hortinet.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
