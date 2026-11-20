# Reproducing data in "Lightweight Vision–Transformer Network for Early Insect Pest Identification in Greenhouse Agricultural Environments" with a random number generator

**Summary**

- The 120 dots of Figure 9 (mAP-small of 8 detection models, 15 dots each) have heights equal to `mean + 0.01 z`, and horizontal positions equal to `model number + 0.06 z`, for the standard normals `z` of NumPy's `np.random.seed(0)` followed by `np.random.normal()` calls. `python replay.py` reproduces all 240 positions (120 heights, 120 horizontal offsets) to within 0.001 pt.
- Heights are the first 120 draws of the stream (15 per model, models in plotting order), horizontal offsets the next 120. The eight means are exactly the "mAP-Small" means printed in Table 3 (0.463, 0.478, 0.441, 0.418, 0.456, 0.449, 0.432, 0.536); the SD is 0.01 for every model.
- The caption calls the figure "Small-object detection performance comparison", and Table 3 gives the same quantity as "mean ± standard deviation". The article never says the plotted values were simulated and does not say what a dot is.
- The match is to dot positions in a vector figure (resolution about 1e-5 pt), not to printed digits. The largest difference is 0.00003 pt in height. No other start position among 4,880 tested matches (item 3).
- The printed Table 3 SDs (0.009–0.017) are not the SDs of the 15 plotted dots (item 4).

## Paper

Hong W, Ling S, Zhu P, Wang Z, Zhao R, Liu Y, Dong M. "Lightweight Vision–Transformer Network for Early Insect Pest Identification in Greenhouse Agricultural Environments". *Insects* 2026; 17(1): 74.
DOI: [10.3390/insects17010074](https://doi.org/10.3390/insects17010074) · Europe PMC: [PMC12842215](https://europepmc.org/article/PMC/PMC12842215)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 9 (PDF page 18) is a box plot, one box per model (YOLOv8n, YOLOv11n, YOLOX-Tiny, MobileNetV3, MobileViT, EfficientDet-D0, Tiny-DETR, and the proposed Light-HortiNet), y axis "mAP-small", with one dot per value (15 dots per model) scattered sideways over each box. All 120 dots are vector circles in the article PDF.

- Figure 9 caption: "Small-object detection performance comparison."
- Section 4.3: "From the perspective of mathematical characteristics, small-object detection tasks inherently require the preservation of more local high-frequency information in high-dimensional feature spaces and the avoidance of excessive smoothing of feature energy during multi-scale mapping, as shown in Figure 9."
- Table 3 caption: "Small-object detection performance comparison with efficiency metrics. Data are presented as mean ± standard deviation." Section 4.3 says of it: "Through unified small-object sample partitioning and consistent inference settings, model stability and recall capability in fine-grained recognition tasks were systematically measured."
- Section 4.1.2 (Hyperparameter Settings): "five-fold cross-validation was introduced, where the dataset was partitioned into five subsets", with f=5 cycles (the formula is typeset, not plain text). Fifteen dots per model is not five.
- Data Availability Statement: "The original contributions presented in this study are included in the article. Further inquiries can be directed to the corresponding author."
- The only randomness described is in image augmentation (Section 3.2, "random perturbations of brightness, contrast, saturation, and hue", "random crop and resize"). Nothing is said about random numbers for the results.

## Finding

```python
import numpy as np

np.random.seed(0)
models = ["YOLOv8n", "YOLOv11n", "YOLOX-Tiny", "MobileNetV3", "MobileViT", "EfficientDet-D0", "Tiny-DETR",
          "Light-HortiNet"]
means = [0.463, 0.478, 0.441, 0.418, 0.456, 0.449, 0.432, 0.536]    # Table 3, mAP-Small column
y = {m: np.random.normal(mu, 0.01, 15) for m, mu in zip(models, means)}              # draws 0-119: mAP-small
x = {m: np.random.normal(k, 0.06, 15) for k, m in enumerate(models, 1)}              # draws 120-239: x position
for m in models:
    print(m, y[m][:3], x[m][:3])
```

- Each model's 15 heights are 15 consecutive standard normals scaled by 0.01 and centred on its Table 3 mean; the eight blocks follow one another from draw 0 to 119, in plotting order. The PDF draws the dots in the same order.
- The horizontal position of each dot is its model number (1–8, the tick marks) plus 0.06 times the next 120 draws (120–239). The screen found only the heights; the horizontal offsets were found here (the sideways "jitter").
- Values are unrounded: rounding the generated heights to 3 decimals leaves none of the 120 within tolerance (item 3).
- Standard deviation 0.01 and offset scale 0.06 are not tuned: an unconstrained fit gives them to within 7e-9 and 4e-7 (item 2).
- The paper does not state that the values were simulated.

**Tolerance.** `extract_figure_points.py` reads each dot's centre from the PDF's vector graphics and converts it with the tick marks (heights: nine ticks, residual 1e-8; positions: eight ticks). A dot position has no printed digits and is stored to about 1e-5 pt, so `replay.py` uses 0.001 pt (0.0000013 mAP-small units; 0.00002 model units), about 0.03% of the 3.2 pt dot. The screen's replay kit uses a float32-sized tolerance (1e-8) and so reports "0 reproduced"; with the 0.001 pt tolerance the largest differences are 3.4e-08 mAP-small (0.00003 pt) and 6.0e-06 model units (0.00028 pt).

`python replay.py` (NumPy only) ends with:

```
240 of 240 Figure 9 positions (120 mAP-small heights, 120 horizontal offsets) within 0.001 pt of np.random.seed(0); np.random.normal() draws
```

## Published vs generated values

First, second and last dot of each model; `compare.csv` has all 120 dots. `published` is read off the figure's axes, `generated` is the exact generator output.

<table>
<tr><th rowspan="2">model</th><th rowspan="2">dot</th><th rowspan="2">draws (y, x)</th><th colspan="3">mAP-small (y axis)</th><th colspan="3">x position (model units)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>YOLOv8n</td><td>1</td><td>0, 120</td><td>0.480641</td><td>0.480641</td><td>6.54e-09</td><td>1.02259</td><td>1.02259</td><td>1.47e-06</td></tr>
<tr><td>YOLOv8n</td><td>2</td><td>1, 121</td><td>0.467002</td><td>0.467002</td><td>7.92e-09</td><td>0.93404</td><td>0.93404</td><td>1.05e-06</td></tr>
<tr><td>YOLOv8n</td><td>15</td><td>14, 134</td><td>0.467439</td><td>0.467439</td><td>-1.23e-08</td><td>0.96185</td><td>0.96185</td><td>7.65e-07</td></tr>
<tr><td>YOLOv11n</td><td>1</td><td>15, 135</td><td>0.481337</td><td>0.481337</td><td>6.73e-09</td><td>2.04059</td><td>2.04059</td><td>1.00e-06</td></tr>
<tr><td>YOLOv11n</td><td>2</td><td>16, 136</td><td>0.492941</td><td>0.492941</td><td>9.27e-09</td><td>2.03460</td><td>2.03460</td><td>5.51e-07</td></tr>
<tr><td>YOLOv11n</td><td>15</td><td>29, 149</td><td>0.492694</td><td>0.492694</td><td>-1.77e-08</td><td>1.97231</td><td>1.97230</td><td>1.08e-06</td></tr>
<tr><td>YOLOX-Tiny</td><td>1</td><td>30, 150</td><td>0.442549</td><td>0.442549</td><td>5.74e-09</td><td>2.99591</td><td>2.99591</td><td>4.96e-07</td></tr>
<tr><td>YOLOX-Tiny</td><td>2</td><td>31, 151</td><td>0.444782</td><td>0.444782</td><td>1.48e-08</td><td>3.10280</td><td>3.10280</td><td>4.37e-07</td></tr>
<tr><td>YOLOX-Tiny</td><td>15</td><td>44, 164</td><td>0.435903</td><td>0.435903</td><td>-8.18e-09</td><td>2.92647</td><td>2.92647</td><td>1.31e-07</td></tr>
<tr><td>MobileNetV3</td><td>1</td><td>45, 165</td><td>0.413619</td><td>0.413619</td><td>3.02e-09</td><td>4.05066</td><td>4.05066</td><td>2.21e-07</td></tr>
<tr><td>MobileNetV3</td><td>2</td><td>46, 166</td><td>0.405472</td><td>0.405472</td><td>1.36e-08</td><td>3.93999</td><td>3.93999</td><td>9.21e-07</td></tr>
<tr><td>MobileNetV3</td><td>15</td><td>59, 179</td><td>0.414373</td><td>0.414373</td><td>1.17e-08</td><td>4.00105</td><td>4.00105</td><td>2.50e-07</td></tr>
<tr><td>MobileViT</td><td>1</td><td>60, 180</td><td>0.449275</td><td>0.449275</td><td>4.48e-09</td><td>4.97876</td><td>4.97876</td><td>-1.37e-06</td></tr>
<tr><td>MobileViT</td><td>2</td><td>61, 181</td><td>0.452404</td><td>0.452404</td><td>1.62e-09</td><td>4.91750</td><td>4.91750</td><td>-9.22e-07</td></tr>
<tr><td>MobileViT</td><td>15</td><td>74, 194</td><td>0.460023</td><td>0.460023</td><td>-6.41e-09</td><td>5.03140</td><td>5.03140</td><td>4.00e-07</td></tr>
<tr><td>EfficientDet-D0</td><td>1</td><td>75, 195</td><td>0.442152</td><td>0.442152</td><td>9.09e-10</td><td>5.98971</td><td>5.98971</td><td>-1.22e-06</td></tr>
<tr><td>EfficientDet-D0</td><td>2</td><td>76, 196</td><td>0.440292</td><td>0.440292</td><td>1.49e-09</td><td>6.04631</td><td>6.04631</td><td>-1.43e-06</td></tr>
<tr><td>EfficientDet-D0</td><td>15</td><td>89, 209</td><td>0.459545</td><td>0.459545</td><td>2.73e-09</td><td>5.99411</td><td>5.99411</td><td>2.34e-08</td></tr>
<tr><td>Tiny-DETR</td><td>1</td><td>90, 210</td><td>0.427968</td><td>0.427968</td><td>9.47e-09</td><td>7.05461</td><td>7.05461</td><td>-1.73e-06</td></tr>
<tr><td>Tiny-DETR</td><td>2</td><td>91, 211</td><td>0.444224</td><td>0.444224</td><td>9.30e-09</td><td>7.01903</td><td>7.01903</td><td>-1.09e-06</td></tr>
<tr><td>Tiny-DETR</td><td>15</td><td>104, 224</td><td>0.420269</td><td>0.420269</td><td>2.41e-08</td><td>6.90755</td><td>6.90755</td><td>-1.18e-06</td></tr>
<tr><td>Light-HortiNet</td><td>1</td><td>105, 225</td><td>0.555436</td><td>0.555436</td><td>-1.86e-09</td><td>8.00379</td><td>8.00380</td><td>-2.72e-06</td></tr>
<tr><td>Light-HortiNet</td><td>2</td><td>106, 226</td><td>0.531864</td><td>0.531864</td><td>-1.02e-08</td><td>8.00939</td><td>8.00939</td><td>-3.39e-06</td></tr>
<tr><td>Light-HortiNet</td><td>15</td><td>119, 239</td><td>0.545222</td><td>0.545222</td><td>-1.67e-08</td><td>8.04061</td><td>8.04061</td><td>-5.48e-06</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated value. Grey ring: a dot that is not reproduced (none in this figure). `python make_overlays.py` draws them from `compare.csv`.

![Figure 9: 120 of 120 dots reproduced](overlays/figure_9_overlay.png)
Figure 9 of Hong et al. 2026 (CC BY 4.0), with markers added.

![Figure 9, Light-HortiNet, close-up](overlays/figure_9_zoom_light-hortinet.png)
Close-up of Figure 9 of Hong et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Reading the PDF.** 120 dots in 8 models of 15; the y axis calibrates to 15.4237 pt per 0.02 with a largest tick residual of 1.0e-08 mAP-small units; the x ticks are 46.2160–46.2170 pt apart.
2. **Unconstrained fit.** Each block fitted to its 15 draws: locations within 1.9e-08 of the round Table 3 means and scales within 6.7e-09 of 0.01 (heights); within 4.8e-06 of the model number and 4.0e-07 of 0.06 (positions).
3. **Controls.** Across 4,880 start positions (0–4879) of the stream, the correlation of the 120 heights (minus the means) with 120 consecutive draws is 1.000000000 at start 0, and at most 0.311 elsewhere; the horizontal offsets give 0.999999999 at start 120 and at most 0.314 elsewhere. Seeds 1–200 with the same recipe put at most 1 of 120 heights within tolerance. Rounding the generated heights to 3 decimals leaves 0 of 120 within tolerance.
4. **Table 3 against the dots.** The means used for generation equal the Table 3 means in all 8 models. The mean of the 15 plotted dots differs from the Table 3 mean by −0.0034 to +0.0072 and their sample SD (0.0069–0.0127) differs from the printed SD (0.009–0.017) by −0.0091 to +0.0017; none of the 8 SDs agree within 0.0005.
5. **The boxes are drawn from the same dots.** For each of the 8 boxes, the quartile edges, the median line and both whisker ends (40 edges) lie within 0.00001 pt of `np.percentile` and the 1.5 × IQR whisker rule applied to the generated values.
6. **Other figures.** Figure 9 is the only figure drawn as vector dots (pages 1 and 9 hold 12 and 1 small circles, not data). Figures 2, 7 and 8 are raster images and cannot be checked this way.
7. **The screen's kit coordinates.** All 120 coordinates of the kit (111 claimed, 9 held at the column's bound) equal a y coordinate read here, to 2e-5 pt.

## Not explained

- **What a dot is.** The paper does not say whether the 15 dots per model are repeated runs, folds, bootstrap resamples or something else; five-fold cross-validation is mentioned, which does not by itself give 15 values.
- **Table 3 SDs and the other tables.** The printed SDs do not match the plotted dots (item 4). Table 3's other columns and Tables 2 and 4–8 were not matched to a generator; the replay was not extended to them, because their values are 3-decimal means ± SD with no per-run values to test.
- **Figures 2, 7, 8.** Raster images; not tested.
- **How the values reached the figure.** A match does not say. The article does not disclose a simulation, and does not give the underlying per-run values.

## Technical notes

- NumPy's legacy `np.random.normal` is `loc + scale *` a polar-method standard normal and caches the second value of each pair, so eight consecutive calls of 15 draws are the same as one stream of 240 standard normals (`replay.py` asserts this). The detector labelled the stream `numpy_legacy:normal:even`, seed 0, positions 0–119.

## Open checks

- The authors' plotting script or the per-run detection scores would show what the dots are.
- The vector figure source would show the cause of the 3e-8 residuals (probably float32 coordinates in the PDF).

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12842215.1/PMC12842215.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(0)`, then `189.37962817909485 + -7.711835684655271 * np.random.standard_normal(15)` | — | 0–14 | 0 of 14 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12842215.1/PMC12842215.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(0)`, then `177.81187445528846 + -7.711831632453871 * np.random.standard_normal(30)` | — | 15–29 | 0 of 14 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12842215.1/PMC12842215.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(0)`, then `206.34565556220466 + -7.711834707359497 * np.random.standard_normal(45)` | — | 30–44 | 0 of 13 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12842215.1/PMC12842215.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(0)`, then `224.08286767038243 + -7.711830818325942 * np.random.standard_normal(60)` | — | 45–59 | 0 of 15 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12842215.1/PMC12842215.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(0)`, then `194.77791000207947 + -7.711834250107475 * np.random.standard_normal(75)` | — | 60–74 | 0 of 13 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12842215.1/PMC12842215.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(0)`, then `200.17618674880097 + -7.711834142228456 * np.random.standard_normal(90)` | — | 75–89 | 0 of 13 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12842215.1/PMC12842215.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(0)`, then `213.28629780993558 + -7.711832540844852 * np.random.standard_normal(105)` | — | 90–104 | 0 of 15 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12842215.1/PMC12842215.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(0)`, then `133.08325856137625 + -7.711836724358293 * np.random.standard_normal(120)` | — | 105–119 | 0 of 14 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Insects-2026-PMC12842215-10.3390--insects17010074-small-object-map-plot.csv` | the 120 dots read from Figure 9: model, dot (drawing order), PDF x and y (pt), value on the y axis, x position in model units |
| `axes.csv` | y-axis and x-axis tick marks (PDF coordinate and label) used for the calibration |
| `extract_figure_points.py` | reads the dots and axes from the article PDF (PyMuPDF; `sources/10.3390--insects17010074.pdf`) |
| `replay.py` | regenerates the 240 positions (NumPy only) and writes `compare.csv` |
| `compare.csv` | published, generated (exact) and difference for each dot, with its stream positions |
| `checks.py` | the supporting observations (needs PyMuPDF) |
| `make_overlays.py`, `overlays/` | the figure overlays above (PyMuPDF, matplotlib; reads `compare.csv` and `sources/10.3390--insects17010074.pdf`) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python extract_figure_points.py   # optional: rebuilds the CSV from sources/10.3390--insects17010074.pdf
python make_overlays.py           # optional: redraws overlays/ (needs the same PDF)
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding statement). "This research was funded by the Modern Agricultural Industrial Technology System Beijing Innovation Team (BAIC08-2025-YJ03)."
