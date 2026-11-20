"""Supporting observations for the Figure 9 reproduction. Needs numpy, scipy and PyMuPDF; run replay.py first.

Run:  python checks.py
"""

import csv
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Insects-2026-PMC12842215-10.3390--insects17010074-small-object-map-plot.csv"
PDF = HERE / "sources" / "10.3390--insects17010074.pdf"
MODELS = ["YOLOv8n", "YOLOv11n", "YOLOX-Tiny", "MobileNetV3", "MobileViT", "EfficientDet-D0", "Tiny-DETR",
          "Light-HortiNet"]
MEANS = [0.463, 0.478, 0.441, 0.418, 0.456, 0.449, 0.432, 0.536]
# Table 3, column "mAP-Small": mean and the number after the +/- sign, as printed
TABLE3 = [(0.463, 0.012), (0.478, 0.011), (0.441, 0.014), (0.418, 0.016), (0.456, 0.013), (0.449, 0.015),
          (0.432, 0.017), (0.536, 0.009)]
PT_Y, PT_X = 15.4237, 46.2169
TOL_Y, TOL_X = 0.001 / PT_Y * 0.02, 0.001 / PT_X

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
Y = np.array([float(r["mAP-small"]) for r in rows]).reshape(8, 15)
X = np.array([float(r["x_position"]) for r in rows]).reshape(8, 15)
YPT = np.array([float(r["y_pt"]) for r in rows]).reshape(8, 15)
Z = np.random.RandomState(0).standard_normal(5000)

print("1. Reading the PDF (extract_figure_points.py)")
ax = list(csv.DictReader(open(HERE / "axes.csv")))
yt = np.array([[float(a["tick_pt"]), float(a["tick_label"])] for a in ax if a["axis"] == "y"])
xt = np.array([float(a["tick_pt"]) for a in ax if a["axis"] == "x"])
b, a = np.polyfit(yt[:, 0], yt[:, 1], 1)
print(f"   {len(rows)} dots in {len(MODELS)} models of 15; y axis {len(yt)} ticks, {PT_Y:.4f} pt per 0.02 "
      f"(fitted {0.02 / -b:.4f}), largest tick residual {np.abs(a + b * yt[:, 0] - yt[:, 1]).max():.1e} mAP-small; "
      f"x ticks spaced {np.diff(xt).min():.4f}-{np.diff(xt).max():.4f} pt")

print("2. Unconstrained fit of each block to its draws (value = loc + scale * z)")
for name, V, zs, ref_loc, ref_sc in (("mAP-small", Y, Z[:120], MEANS, 0.01), ("x position", X, Z[120:240],
                                                                         list(range(1, 9)), 0.06)):
    out = []
    for k in range(8):
        A = np.vstack([np.ones(15), zs[15 * k:15 * k + 15]]).T
        loc, sc = np.linalg.lstsq(A, V[k], rcond=None)[0]
        out.append((loc - ref_loc[k], sc - ref_sc))
    print(f"   {name}: largest |loc - round value| {max(abs(o[0]) for o in out):.1e}; "
          f"largest |scale - {ref_sc}| {max(abs(o[1]) for o in out):.1e}")

print("3. Controls")
for name, V, tol, w in (("mAP-small", (Y - np.array(MEANS)[:, None]).ravel(), TOL_Y, 120),
                        ("x position", (X - np.arange(1, 9)[:, None]).ravel(), TOL_X, 120)):
    # best fit of all 120 values to any window of the stream, by correlation, over every start position
    cors = np.array([abs(np.corrcoef(Z[s:s + w], V)[0, 1]) for s in range(len(Z) - w)])
    order = np.argsort(cors)[::-1]
    print(f"   {name}: |r| with 120 consecutive draws: {cors[order[0]]:.9f} at start {order[0]}; "
          f"best other start {cors[order[1]]:.3f} (start {order[1]}), over {len(cors)} start positions")
g = (np.repeat(MEANS, 15) + 0.01 * Z[:120])
print(f"   rounding the generated heights to 3 decimals leaves "
      f"{int((np.abs(np.round(g, 3) - Y.ravel()) < TOL_Y).sum())} of 120 within tolerance (the values are unrounded)")
hits = [int((np.abs((np.repeat(MEANS, 15) + 0.01 * np.random.RandomState(s).standard_normal(120)) - Y.ravel()) < TOL_Y).sum())
        for s in range(1, 201)]
print(f"   same recipe with seeds 1-200: most heights within tolerance {max(hits)} of 120")

print("4. Table 3 (mean +/- SD of mAP-Small) against the plotted dots")
tab_means_ok = all(round(m, 3) == t[0] for m, t in zip(MEANS, TABLE3))
print(f"   the generating means are exactly the Table 3 means: {tab_means_ok}")
sm, ss = Y.mean(axis=1), Y.std(axis=1, ddof=1)
print("   model: Table 3 mean +/- SD | mean, SD of the 15 plotted dots | generator SD (always 0.01)")
for k in range(8):
    print(f"   {MODELS[k]}: {TABLE3[k][0]:.3f} +/- {TABLE3[k][1]:.3f} | {sm[k]:.4f}, {ss[k]:.4f}")
print(f"   dots' mean minus Table 3 mean: {np.round(sm - np.array([t[0] for t in TABLE3]), 4).tolist()}")
print(f"   dots' SD minus Table 3 SD: {np.round(ss - np.array([t[1] for t in TABLE3]), 4).tolist()}; "
      f"{int(sum(abs(s - t[1]) < 0.0005 for s, t in zip(ss, TABLE3)))} of 8 within 0.0005")

print("5. The boxes of Figure 9 are drawn from the same dots (PDF box geometry against the generated values)")
page = fitz.open(str(PDF))[17]
boxes, meds, caps = [], [], []                      # box edges (y0, y1), median y, whisker caps (y, x)
for d in page.get_drawings(extended=True):
    if "rect" not in d or "items" not in d:
        continue
    r = d["rect"]
    if d["type"] == "f" and len(d["items"]) == 4 and r.width < 60:
        boxes.append((r.y0, r.y1))
    elif d["type"] == "s" and r.height == 0 and 3.5 <= r.width < 40:
        (meds if d["color"][0] == 1.0 else caps).append((r.y0, r.x0))
gen = np.repeat(MEANS, 15).reshape(8, 15) + 0.01 * Z[:120].reshape(8, 15)
topt = lambda v: (v - a) / b                        # axis value -> PDF y (pt)
err = []
for k in range(8):
    v = gen[k]
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()   # whiskers: extreme data within 1.5 IQR
    mine = sorted(c[0] for c in caps if abs(c[1] - xt[k]) < 8)
    assert len(mine) == 2
    got = [boxes[k][0], boxes[k][1], meds[k][0], mine[0], mine[1]]
    exp = [topt(q3), topt(q1), topt(med), topt(hi), topt(lo)]
    err += [abs(g - e) for g, e in zip(got, exp)]
print(f"   {len(boxes)} boxes: upper quartile, lower quartile, median and the two whisker ends of every box "
      f"({len(err)} edges) agree with np.percentile of the generated values to within {max(err):.5f} pt")

print("6. Other vector dots and other figures in the PDF")
doc = fitz.open(str(PDF))
for pn, p in enumerate(doc, 1):
    n = sum(1 for d in p.get_drawings(extended=True) if "rect" in d and "items" in d and d["items"]
            and d["items"][0][0] == "c" and d["rect"].width < 8)
    im = len(p.get_images())
    if n or im:
        print(f"   page {pn}: {n} small circles, {im} raster images")
print("   (Figure 9 is the only figure drawn as vector dots; Figures 2, 7 and 8 are raster images.)")

print("7. Does the screen's kit coordinate set sit among these dots?")
kit = HERE / "rngdetect_replay_kit" / "published_values.csv"
if kit.exists():
    kv = [float(r["published"]) for r in csv.DictReader(open(kit))]
    ys = YPT.ravel()
    found = sum(np.abs(ys - v).min() < 2e-5 for v in kv)
    print(f"   {found} of {len(kv)} kit coordinates equal a y coordinate read here (to 2e-5 pt)")
else:
    print("   rngdetect_replay_kit/ not present")
