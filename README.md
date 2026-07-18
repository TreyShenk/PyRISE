# PyRISE

A Python implementation of the **RISE** spectrum sensing algorithm — *Real-time Image processing for Spectral Energy detection and localization* (Tung et al., 2026).

PyRISE treats a radio spectrogram as an image and runs a lightweight classical computer vision pipeline to detect and localize signals in the time-frequency plane — no ML, no prior knowledge of signal types required.

> **Disclosure:** This codebase is AI-generated, written under the guidance of a DSP engineer. The algorithm faithfully follows the paper; the Python architecture and API are designed for experimentation and clarity rather than real-time performance.

---

![PyRISE demo output](demo_output.png)

*Synthetic demo: four injected signal blocks (green dashed = ground truth, red = RISE detections).*

---

## Pipeline

PyRISE runs four stages on a 2D time-frequency plot of shape `(T, F)`:

1. **Noise floor estimation** — time-averages the TF plot to a 1D PSD, then estimates the noise floor. Pluggable: use the built-in Savitzky-Golay smoother or drop in arPLS (or any callable you write).
2. **Adaptive binarization** — applies Otsu thresholding independently to each frequency column. No manual threshold tuning.
3. **Morphological operations** — 2D closing, 2D opening, then horizontal 1D opening to fill signal gaps and suppress noise speckles.
4. **Connected component labeling** — extracts a bounding box `(t0, t1, f0, f1)` for each detected energy block.

## Installation

**Tested on Python 3.10, 3.11, 3.12, 3.13, and 3.14.**

### From GitHub (recommended)

```bash
pip install git+https://github.com/TreyShenk/PyRISE.git
```

With the optional arPLS noise floor estimator:

```bash
pip install "pyrise[arpls] @ git+https://github.com/TreyShenk/PyRISE.git"
```

Using [uv](https://docs.astral.sh/uv/):

```bash
uv add git+https://github.com/TreyShenk/PyRISE.git
uv add "git+https://github.com/TreyShenk/PyRISE.git[arpls]"  # with arPLS
```

### From source

```bash
git clone git@github.com:TreyShenk/PyRISE.git
cd PyRISE
uv sync              # core deps
uv sync --extra arpls  # with arPLS support
```

## Usage

> **Note:** `tf_plot` must be in **linear power** (not dB). Convert with `10 ** (tf_db / 10)`.

### Basic detection

```python
import numpy as np
from pyrise import RISE

rise = RISE()
boxes = rise.run(tf_plot)  # tf_plot: np.ndarray shape (T, F), linear power

for b in boxes:
    print(f"Signal at t=[{b.t0},{b.t1}] f=[{b.f0},{b.f1}] (bin indices)")
```

### Swap the noise floor estimator

The `noise_floor_fn` parameter accepts any callable `(psd: np.ndarray) -> np.ndarray`:

```python
from functools import partial
from pyrise import RISE, sg_noise_floor, arpls_noise_floor

# Savitzky-Golay with a wider window (default)
rise = RISE(noise_floor_fn=partial(sg_noise_floor, window_length=21))

# arPLS — per-frequency baseline, better for sloped/shaped noise floors
rise = RISE(noise_floor_fn=arpls_noise_floor)

# Roll your own
def median_floor(psd):
    return np.full_like(psd, np.median(psd))

rise = RISE(noise_floor_fn=median_floor)
```

### Visualization

```python
from pyrise import plot_detections
import matplotlib.pyplot as plt

fig = plot_detections(tf_plot, boxes)

# With physical axis labels (MHz / ms)
fig = plot_detections(tf_plot, boxes, fs=100e6, fft_size=1024)

plt.show()
```

### Inspect the pipeline step by step

To see how the time-frequency image evolves through each stage, use `trace()`
instead of `run()`. It runs the identical computation but returns a
`PipelineTrace` holding every intermediate array:

```python
from pyrise import RISE, save_pipeline_steps

rise = RISE()
trace = rise.trace(tf_plot)   # same result as run(), plus all intermediates
boxes = trace.boxes           # trace.boxes == rise.run(tf_plot)

# Every stage is available as a plain array:
trace.psd            # (F,) time-averaged PSD
trace.noise_floor    # (F,) estimated floor
trace.active_mask    # (F,) bool — which frequency columns survived pruning
trace.binary         # (T, F) bool — after per-column Otsu
trace.closed         # (T, F) bool — after 2D closing
trace.opened         # (T, F) bool — after 2D opening
trace.cleaned        # (T, F) bool — after horizontal 1D opening
```

Render every stage as images — one PNG per step plus a single multi-panel
overview (`pipeline_overview.png`):

```python
paths = save_pipeline_steps(trace, "steps_out", fs=100e6, fft_size=1024)
# writes 01_input.png … 07_detections.png + pipeline_overview.png
```

Or get the matplotlib figures directly without saving:

```python
from pyrise import plot_pipeline_steps, plot_pipeline_overview

figs = plot_pipeline_steps(trace)        # dict: {"01_input": Figure, ...}
overview = plot_pipeline_overview(trace) # single contact-sheet Figure
```

The demo can dump the steps for you:

```bash
uv run python demo.py --save-steps steps_out
```

For a narrated, run-it-yourself version, see
[`pipeline_walkthrough.ipynb`](pipeline_walkthrough.ipynb) — it builds an example
TF image and displays every stage inline.

### Evaluate against ground truth

If you have labeled data, pass ground-truth boxes to the metrics module:

```python
from pyrise import BoundingBox, detection_metrics, metrics_curve, plot_metrics_curve

gt_boxes = [
    BoundingBox(t0=40, t1=140, f0=50, f1=80),
    BoundingBox(t0=80, t1=120, f0=130, f1=200),
]

# Metrics at a single IoU threshold
result = detection_metrics(gt_boxes, detected_boxes, iou_threshold=0.5)
print(f"Pd={result.pd:.2f}  Pfa={result.pfa:.2f}  mean IoU={result.mean_iou:.2f}  F1={result.f1:.2f}")

# Metrics across a range of IoU thresholds (0.1 → 0.9)
curve = metrics_curve(gt_boxes, detected_boxes)
fig = plot_metrics_curve(curve)
plt.show()
```

`detection_metrics` follows the paper's matching rule exactly: each ground-truth box
independently checks whether *any* detection overlaps it above the threshold, and each
detection independently checks whether *any* ground-truth box covers it. This is not
optimal assignment — a single detection can validate multiple ground-truth boxes.

### Run the demo

```bash
uv run python demo.py
```

Generates a synthetic TF plot with four injected signal blocks, runs RISE, and saves `demo_output.png`.

## API Reference

### `RISE(noise_floor_fn, *, psd_offset, otsu_scale, se_size_2d, se_size_1d)`

| Parameter | Default | Description |
|---|---|---|
| `noise_floor_fn` | `sg_noise_floor` | Noise floor estimator. Any `(psd) -> noise_floor` callable. |
| `psd_offset` | `0.0` | Additive offset (linear power) above the noise floor for column pruning. Raise to suppress false alarms. |
| `otsu_scale` | `1.0` | Multiplicative bias on the per-column Otsu detection threshold (`power > otsu_scale * otsu_threshold`). `> 1` = stricter (lower Pfa/Pd), `< 1` = looser (higher Pd/Pfa). Sweep it to trace a detection ROC curve. See below. |
| `se_size_2d` | `3` | Side length of the square 2D morphological structuring element. |
| `se_size_1d` | `3` | Length of the horizontal 1D structuring element. |

**Two sensitivity controls, at different granularities.** `psd_offset` gates whole
frequency columns on their time-averaged PSD *mean* (coarse — decides which columns
are considered at all). `otsu_scale` biases the per-cell decision *within* surviving
columns (fine — the actual detection threshold). Default `otsu_scale=1.0` leaves the
paper's tuning-free Otsu decision exactly unchanged; it's equivalent to a
`10·log10(otsu_scale)` dB offset above the automatic threshold.

```python
# Stricter detection — fewer false alarms
rise = RISE(otsu_scale=2.0)     # +3 dB above the Otsu threshold

# Sweep the detection threshold to trace a Pd/Pfa (ROC) curve
for k in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
    boxes = RISE(otsu_scale=k).run(tf_plot)
    ...  # feed boxes + ground truth into detection_metrics
```

**`RISE.run(tf_plot) -> list[BoundingBox]`** — runs the full pipeline. Input must be shape `(T, F)` in linear power.

**`RISE.trace(tf_plot) -> PipelineTrace`** — same computation as `run`, but returns every intermediate stage for inspection or visualization. `rise.run(x)` is exactly `rise.trace(x).boxes`.

### `PipelineTrace`

Frozen dataclass holding one run's intermediates. Fields: `tf_plot`, `psd`, `noise_floor`, `threshold`, `active_mask` (all `(F,)` except `tf_plot`), `binary`, `closed`, `opened`, `cleaned` (all `(T, F)` bool), and `boxes` (the final detections).

### `BoundingBox(t0, t1, f0, f1)`

Frozen dataclass. All fields are inclusive bin indices. Convert to physical units:

```python
dt = fft_size / fs          # seconds per time bin
df = fs / fft_size          # Hz per frequency bin

t_start = box.t0 * dt
f_center = (box.f0 + box.f1) / 2 * df
```

### `plot_detections(tf_plot, boxes, *, ax, db, vmin, vmax, cmap, box_color, fs, fft_size, title)`

Plots the spectrogram with bounding boxes overlaid. Pass `fs` and `fft_size` for physical axis labels (MHz / ms). Returns the `matplotlib.Figure`.

### `plot_pipeline_steps(trace, *, fs, fft_size, cmap) -> dict[str, Figure]`

Renders each pipeline stage as its own figure. Returns an ordered dict keyed by step name (`"01_input"` … `"07_detections"`).

### `plot_pipeline_overview(trace, *, fs, fft_size, cmap) -> Figure`

Renders all stages as a single multi-panel contact sheet.

### `save_pipeline_steps(trace, out_dir, *, overview=True, fs, fft_size, cmap, dpi=150) -> list[Path]`

Writes each stage to `out_dir` as `01_input.png … 07_detections.png`, plus `pipeline_overview.png` when `overview=True`. Creates the directory if needed and returns the paths written.

---

### `detection_metrics(gt_boxes, pred_boxes, iou_threshold=0.5) -> EvalResult`

Computes performance metrics at a single IoU threshold using the paper's matching rule.

| Field | Description |
|---|---|
| `pd` | Probability of detection — `Nt / Ngt`. Fraction of GT signals covered by at least one detection above threshold. |
| `pfa` | Probability of false alarm — `Nf / Nd`. Fraction of detections not covering any GT signal above threshold. |
| `mean_iou` | Mean of `max_j IoU(gt_i, pred_j)` over all GT boxes. Misses contribute 0, so `mean_iou ≤ pd`. |
| `f1` | Harmonic mean of precision (`1 − pfa`) and recall (`pd`). |
| `n_gt`, `n_det` | Number of ground-truth and detected boxes. |
| `iou_threshold` | The threshold value used. |

### `metrics_curve(gt_boxes, pred_boxes, thresholds=None) -> dict`

Sweeps `detection_metrics` over a range of IoU thresholds (default: `np.linspace(0.1, 0.9, 17)`).
Returns a dict with keys `"thresholds"`, `"pd"`, `"pfa"`, `"mean_iou"`, `"f1"` — all 1-D arrays.
The IoU matrix is computed once and reused across all thresholds.

### `plot_metrics_curve(curve, *, ax, title) -> Figure`

Plots Pd, Pfa, and F1 vs IoU threshold from a `metrics_curve` result. Returns the `matplotlib.Figure`.

### `iou(a, b) -> float` / `iou_matrix(gt_boxes, pred_boxes) -> np.ndarray`

Low-level building blocks. `iou_matrix` returns shape `(Ngt, Nd)` — the I matrix from the paper.

## Reference

> Chung-Hsuan Tung, Zhenzhou Qi, Tingjun Chen. *RISE: Real-time Image Processing for Spectral Energy Detection and Localization.* arXiv:2603.20481, 2026.
>
> Open-source C++ implementation: https://github.com/functions-lab/rise
