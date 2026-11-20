"""Regenerate the 240 plotted positions of Figure 9 from NumPy's np.random.seed(0); np.random.normal().

Paper: "Lightweight Vision-Transformer Network for Early Insect Pest Identification in Greenhouse
Agricultural Environments", Insects 17(1), 74, 2026. https://doi.org/10.3390/insects17010074

Figure 9 ("Small-object detection performance comparison") is a box plot with one dot per value,
15 dots for each of 8 models. extract_figure_points.py reads each dot's position out of the vector
graphics of the article PDF and writes the CSV next to this script. The recipe that regenerates them:

    np.random.seed(0)
    mAP-small   = [np.random.normal(mu, 0.01, 15) for mu in (0.463, 0.478, 0.441, 0.418, 0.456, 0.449, 0.432, 0.536)]
    x position  = [np.random.normal(k, 0.06, 15) for k in 1..8]      # drawn after all 8 mAP-small blocks

i.e. standard-normal draws 0-119 give the heights (y axis) and draws 120-239 the horizontal offsets (x axis).
The means are the values printed in Table 3, "mAP-Small" column.

A dot position in a PDF has no printed digits: it is stored to about 1e-5 pt (float32). The comparison
uses a tolerance of 0.001 pt: TOL_Y = 0.001 pt in mAP-small units, TOL_X = 0.001 pt in model units.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Insects-2026-PMC12842215-10.3390--insects17010074-small-object-map-plot.csv"
MEANS = [0.463, 0.478, 0.441, 0.418, 0.456, 0.449, 0.432, 0.536]
SD_Y, SD_X, N = 0.01, 0.06, 15
PT_Y = 15.4237      # pt per 0.02 mAP-small unit on this axis (tick spacing, see axes.csv)
PT_X = 46.2169      # pt per model step
TOL_Y = 0.001 / PT_Y * 0.02
TOL_X = 0.001 / PT_X


def main():
    np.random.seed(0)
    y = [np.random.normal(mu, SD_Y, N) for mu in MEANS]                   # stream positions 0-119
    x = [np.random.normal(k, SD_X, N) for k in range(1, 9)]               # stream positions 120-239
    # the same numbers as one stream of 240 standard normals (the legacy generator keeps the cached half of a pair)
    z = np.random.RandomState(0).standard_normal(240)
    assert np.array_equal(np.concatenate(y), np.repeat(MEANS, N) + SD_Y * z[:120])
    assert np.allclose(np.concatenate(x), np.repeat(np.arange(1, 9), N) + SD_X * z[120:], rtol=0, atol=1e-15)

    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    assert len(rows) == 120
    out, bad, dy, dx = [], 0, 0.0, 0.0
    for i, r in enumerate(rows):
        k, j = divmod(i, N)
        gy, gx = float(y[k][j]), float(x[k][j])
        py, px = float(r["mAP-small"]), float(r["x_position"])
        ey, ex = py - gy, px - gx
        dy, dx = max(dy, abs(ey)), max(dx, abs(ex))
        bad += abs(ey) > TOL_Y
        bad += abs(ex) > TOL_X
        out.append({"model": r["model"], "dot": r["dot"], "stream_position_y": i, "stream_position_x": 120 + i,
                    "mAP-small_published": r["mAP-small"], "mAP-small_generated": repr(gy),
                    "mAP-small_diff": f"{ey:.2e}",
                    "x_position_published": r["x_position"], "x_position_generated": repr(gx),
                    "x_position_diff": f"{ex:.2e}"})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    n = 2 * len(rows) - bad
    print(f"largest difference: mAP-small {dy:.2e} ({dy / 0.02 * PT_Y:.5f} pt), x position {dx:.2e} ({dx * PT_X:.5f} pt)")
    print(f"{n} of {2 * len(rows)} Figure 9 positions (120 mAP-small heights, 120 horizontal offsets) "
          f"within 0.001 pt of np.random.seed(0); np.random.normal() draws")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
