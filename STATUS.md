# STATUS — Pipeline Step Visualization (`save-steps`)

**Goal:** Let a user watch the time-frequency (TF) image evolve through the RISE
pipeline by capturing every intermediate stage as data and rendering each as an
image — individual per-step PNGs **and** a single multi-panel "contact sheet".

**Design principle:** Separate *capturing* intermediates (pipeline concern, pure
data) from *rendering* them (vis concern, matplotlib + file I/O). The core
algorithm must not import matplotlib or touch the filesystem.

**Non-negotiables:**
- `RISE.run()` public API, return type, and outputs stay **unchanged**.
- No new dependencies (matplotlib and skimage/scipy already present).
- One code path: `run()` is implemented in terms of the trace, no logic duplicated.

---

## The 7 steps to visualize

| # | Frame name        | Source field            | Shape       | Renderer                          |
|---|-------------------|-------------------------|-------------|-----------------------------------|
| 1 | `01_input`        | `tf_plot`               | (T, F)      | dB spectrogram (imshow)           |
| 2 | `02_noisefloor`   | `psd`/`noise_floor`/`threshold` | (F,) | **1-D line plot**, pruned cols shaded |
| 3 | `03_binary`       | `binary`                | (T, F) bool | binary image (grayscale)          |
| 4 | `04_closed`       | `closed`                | (T, F) bool | binary image                      |
| 5 | `05_opened`       | `opened`                | (T, F) bool | binary image                      |
| 6 | `06_cleaned`      | `cleaned`               | (T, F) bool | binary image                      |
| 7 | `07_detections`   | `tf_plot` + `boxes`     | (T, F)      | spectrogram + boxes               |

Plus `pipeline_overview.png` — all 7 as a subplot grid.

> The `02_noisefloor` frame is the highest-value debug view: it's where you
> actually *see why* a frequency column was pruned. Make it clear — plot PSD,
> noise floor, and threshold together; shade/mark the pruned (inactive) columns.

---

## 1. `src/pyrise/pipeline.py` — ✅ DONE

Verified: `RISE().run(x) == RISE().trace(x).boxes`; all trace field shapes/dtypes
correct ((F,) 1-D fields, (T,F) bool image fields).

### 1a. Add `PipelineTrace` dataclass — ✅
Frozen dataclass capturing every intermediate. Place near `BoundingBox`.

```python
@dataclass(frozen=True)
class PipelineTrace:
    """Every intermediate produced by one RISE.run(), for inspection/visualization."""
    tf_plot: np.ndarray       # (T, F) input, linear power
    psd: np.ndarray           # (F,) time-averaged PSD
    noise_floor: np.ndarray   # (F,) estimated floor
    threshold: np.ndarray     # (F,) noise_floor + psd_offset
    active_mask: np.ndarray   # (F,) bool — columns surviving the prune
    binary: np.ndarray        # (T, F) bool — after per-column Otsu
    closed: np.ndarray        # (T, F) bool — after 2-D closing
    opened: np.ndarray        # (T, F) bool — after 2-D opening
    cleaned: np.ndarray       # (T, F) bool — after horizontal 1-D opening
    boxes: list[BoundingBox]  # final detections
```

### 1b. Refactor pruning to expose `noise_floor` and `threshold` — ✅
`_prune_columns` (currently pipeline.py:129-132) computes `noise_floor` and
`threshold` as locals. Split so the trace can capture them. Suggested:

```python
def _prune_columns(self, psd):
    noise_floor = self.noise_floor_fn(psd)
    threshold = noise_floor + self.psd_offset
    active_mask = psd >= threshold
    return noise_floor, threshold, active_mask
```
Update `run()`/`trace()` call sites accordingly.

### 1c. Split `_morphological_ops` into three captured stages — ✅
Currently (pipeline.py:145-153) collapses close→open→hopen into one `result`.
Return all three so each is a frame:

```python
def _morphological_ops(self, binary):
    se_2d = np.ones((self.se_size_2d, self.se_size_2d), dtype=bool)
    se_1d = np.ones((1, self.se_size_1d), dtype=bool)
    closed  = ndi.binary_closing(binary, structure=se_2d)
    opened  = ndi.binary_opening(closed,  structure=se_2d)
    cleaned = ndi.binary_opening(opened,  structure=se_1d)
    return closed, opened, cleaned
```

### 1d. Add `trace()` as the single code path — ✅
```python
def trace(self, tf_plot: np.ndarray) -> PipelineTrace:
    """Run the full pipeline and capture every intermediate stage."""
    psd = self._estimate_psd(tf_plot)
    noise_floor, threshold, active_mask = self._prune_columns(psd)
    binary = self._binarize(tf_plot, active_mask)
    closed, opened, cleaned = self._morphological_ops(binary)
    boxes = self._extract_bboxes(cleaned)
    return PipelineTrace(
        tf_plot=tf_plot, psd=psd, noise_floor=noise_floor, threshold=threshold,
        active_mask=active_mask, binary=binary, closed=closed, opened=opened,
        cleaned=cleaned, boxes=boxes,
    )

def run(self, tf_plot: np.ndarray) -> list[BoundingBox]:
    # (keep existing docstring)
    return self.trace(tf_plot).boxes
```

---

## 2. `src/pyrise/vis.py` — ✅ DONE

Verified end-to-end via `demo.py --save-steps`: 8 PNGs written; noise-floor panel
and contact sheet visually inspected and correct. Implementation note: added
`_to_db`, `_tf_extent`, `_add_boxes` shared helpers; per-panel `_draw_*` helpers
shared between per-step figures and the overview grid (`_STEP_ORDER` is the single
source of truth for step keys/titles/order).

### 2a. Extract a shared imshow helper — ✅
`plot_detections` (vis.py:66-97) has inline extent/physical-units/dB logic. Pull
the reusable bits into a private helper so step renderers don't duplicate it:

```python
def _tf_extent(T, F, fs, fft_size):
    """Return (extent, xlabel, ylabel) in physical units if fs+fft_size given, else bins."""
    ...
```
Refactor `plot_detections` to use it (behavior unchanged).

### 2b. ✅ `plot_pipeline_steps(trace, *, fs=None, fft_size=None, cmap="viridis") -> dict[str, Figure]`
Returns an ordered mapping `{"01_input": fig, "02_noisefloor": fig, ...}`.
- `01_input`: dB spectrogram (reuse dB conversion + `_tf_extent`).
- `02_noisefloor`: **1-D line plot** vs frequency bin — plot `psd`, `noise_floor`,
  `threshold` (dB scale is fine, use `10*log10(max(x,1e-12))`); shade x-ranges
  where `active_mask` is False (pruned). Legend + axis labels.
- `03`–`06` (`binary`/`closed`/`opened`/`cleaned`): grayscale binary via imshow
  (`cmap="gray"`), same extent helper, titled with the op name.
- `07_detections`: call existing `plot_detections(trace.tf_plot, trace.boxes, ...)`.

### 2c. ✅ `plot_pipeline_overview(trace, *, fs=None, fft_size=None) -> Figure`
Same 7 panels arranged as a subplot grid (e.g. 3×3 with detections spanning the
bottom, or 4×2). Reuse the same per-panel drawing logic — factor each panel into
a `_draw_*(ax, trace, ...)` so both `plot_pipeline_steps` and the overview call
identical code.

### 2d. ✅ `save_pipeline_steps(trace, out_dir, *, overview=True, fs=None, fft_size=None, dpi=150) -> list[Path]`
- Create `out_dir` (`Path(out_dir).mkdir(parents=True, exist_ok=True)`).
- Save each step fig as `NN_name.png`; if `overview`, also `pipeline_overview.png`.
- `plt.close(fig)` after each save to avoid leaking figures.
- Return the list of written paths.

---

## 3. `src/pyrise/__init__.py` — ✅ DONE
Export and add to `__all__`: `PipelineTrace`, `plot_pipeline_steps`,
`plot_pipeline_overview`, `save_pipeline_steps`.

---

## 4. `demo.py` — ✅ DONE
Add `argparse` with `--save-steps DIR` (optional). When present:
```python
trace = rise.trace(tf_plot)
paths = save_pipeline_steps(trace, args.save_steps, fs=..., fft_size=...)
print(f"Wrote {len(paths)} step images to {args.save_steps}")
```
When absent, demo behaves exactly as today (still writes `demo_output.png`).

---

## 5. Tests — ✅ DONE (approach changed from plan)
**Deviation:** the plan called for a new `tests/test_trace.py` under pytest, but
the project has no pytest dependency and no `tests/` dir — `noxfile.py` runs an
inline `SMOKE_TEST` string across all 5 Python versions. To stay in-convention
(and keep the multi-version matrix), the trace tests were **added to that smoke
test** instead of introducing pytest. Coverage matches the original intent:
- `RISE().run(x) == RISE().trace(x).boxes` (single code path holds). ✅
- `trace()` field shapes: `psd/noise_floor/threshold/active_mask` are `(F,)`;
  `binary/closed/opened/cleaned` are `(T, F)` and `bool` dtype. ✅
- `save_pipeline_steps` writes 8 files (7 steps + overview) to a temp dir. ✅
- `matplotlib.use("Agg")` set at the top of the smoke test for headless runs. ✅

Verified passing on Python 3.14 locally; runs on 3.10–3.14 via `nox`.

---

## 6. `README.md` — ✅ DONE
Added an "Inspect the pipeline step by step" section after Visualization
(`rise.trace()`, `save_pipeline_steps`, `plot_pipeline_steps` /
`plot_pipeline_overview`, and the `--save-steps` demo flag), plus API-reference
entries for `RISE.trace`, `PipelineTrace`, and the three new vis functions.

---

## Build order (suggested)
1. pipeline.py — `PipelineTrace`, refactors, `trace()`, `run()` rewrite. Verify `run` output unchanged. ✅
2. vis.py — helper extraction + `plot_pipeline_steps` + overview + `save_pipeline_steps`. ✅
3. __init__.py exports. ✅
4. demo.py `--save-steps`; run it, eyeball the 8 PNGs. ✅
5. tests + README. ✅

## Decisions made
- **Delivery:** both per-step PNGs AND contact sheet. ✅
- **Morphology granularity:** split all three (close/open/hopen). ✅
- **Tests:** extended the existing `noxfile.py` smoke test (project convention)
  rather than adding a pytest `tests/` dir. ✅

---

# ✅ FEATURE COMPLETE (2026-07-18)

All 6 sections implemented and verified. `RISE.run()` behavior unchanged; new
`trace()` capture layer + step/overview/save vis functions added; smoke test
passing on 3.14 (matrix 3.10–3.14 via nox); README documented.

## 7. `pipeline_walkthrough.ipynb` — ✅ DONE (added post-plan by request)
Jupyter notebook that builds an example TF image, runs `trace()`, and displays
the pipeline overview + all 7 steps inline, plus data-level inspection of each
stage. Executed with `nbconvert` so outputs (8 figures) are embedded; validated
with `nbformat`, zero execution errors. Demo title bug also fixed
("arPLS" → "Savitzky-Golay") and unused `arpls_noise_floor` import dropped from
`demo.py`.

## 8. `otsu_scale` detection-threshold knob — ✅ DONE (2026-07-18)
Added a tunable sensitivity dial on the actual detection stage. Before this, the
only sensitivity control was `psd_offset`, a coarse column-level gate on the PSD
*mean* — there was no way to bias the per-cell Otsu decision or trace a detection
ROC curve.
- New `RISE(otsu_scale=1.0)` param: `binary[:, f] = col > thresh * otsu_scale`
  (`pipeline.py` `_binarize`). `>1` stricter (lower Pfa/Pd), `<1` looser.
- Multiplicative-in-linear-power by design: `1.0` reproduces the paper's
  tuning-free Otsu output *exactly* (verified); equals a `10·log10(scale)` dB
  offset above the Otsu threshold.
- Complementary to `psd_offset` (coarse column gate vs. fine per-cell bias).
- Smoke test: default parity + monotonic on-pixel count over `k ∈ {0.5,1.0,2.0}`.
- README API table + "two sensitivity controls" note + ROC-sweep snippet.
- **Next version bump: 0.2.0 → 0.3.0** (new public param, backward compatible).

## Future directions (not yet started)
Candidate follow-ups if we return to this:
- **Detection ROC helper** — a `detection_roc(gt, tf, scales=...)` that sweeps
  `otsu_scale` and returns Pd/Pfa arrays (mirrors `metrics_curve` over IoU). The
  `otsu_scale` knob makes this now possible; a helper + plot would close the loop.
- **Animated output** — stitch the per-step PNGs into a GIF/MP4 (`--animate`).
- **Interactive viewer** — a small matplotlib slider / ipywidgets stepper over
  `PipelineTrace` stages instead of static PNGs.
- **Per-column Otsu threshold overlay** — expose the per-column thresholds in the
  trace and visualize them (currently only the binary result is captured).
- **Physical units in the noise-floor panel** — it's always in frequency *bins*;
  could honor `fs`/`fft_size` like the image panels do.

---

# 9. IQ processor + TorchSig validation path — ✅ IMPLEMENTED, NOT YET COMMITTED (2026-07-18, v0.4.0)

Two additions (approved plan in `~/.claude/plans/i-like-where-this-synchronous-eclipse.md`):

- **`src/pyrise/iq.py`** — `iq_to_tf(iq, *, fs, fft_size, hop, window)`: thin wrapper over
  `scipy.signal.ShortTimeFFT` (`fft_mode="centered"`, bin 0 = −fs/2) → `(T, F)` linear power.
  Bumped `scipy>=1.12`.
- **`src/pyrise/interop.py`** — `boxes_from_signal_metadata`, `boxes_from_yolo`,
  `torchsig_sample_to_rise`. **Duck-typed, no torchsig import** → core stays torchsig-free.
- **`validate_torchsig.py` + `torchsig_validation.ipynb`** — verified end-to-end against **real
  TorchSig 2.1.1** (installed ephemerally via `uv run --with torchsig`; NOT added to
  pyproject/lock — that would drag in the torch stack, 43→102 packages).
- Smoke test extended (IQ tone→bin→detect, exact interop conversions); README updated; version
  0.3.0 → 0.4.0; lock synced (lean, 43 packages).

**Deviation from plan:** no `torchsig` extra in pyproject (documented git-install instead);
notebook kept its embedded outputs (runs cleanly).

**Still TODO for this feature:** commit/ship v0.4.0 (branch → PR → merge). Not done yet because the
investigation below is more important to record first.

---

# 10. RISE performance on real (TorchSig) data — FINDINGS & BACKLOG (deferred)

Investigating a bad example plot (RISE detecting noise-only regions; GT seemingly not matching).

## TorchSig labels verified CORRECT ✅
- Measured band-energy tracks `snr_db` across all sampled signals (49 dB → +32 dB over noise;
  4 dB → +3.7 dB, barely above noise). Verification scripts were in scratchpad (not kept).
- The "GT box over a dark region" concern = a **genuinely low-SNR signal** (~1–7 dB), near the
  noise floor and near-invisible when a strong neighbor stretches the color scale. Label is right.
- **Signals only occupy the center half of the band** (`±fs/4`, bins 128–384 for F=512): TorchSig
  default runs at **2× oversampling**, leaving **noise-only guard bands** at the edges. No signal
  exceeds ±fs/2 → no aliasing; our frequency mapping (`iq_to_tf` centered + `boxes_from_*`) is correct.

## RISE failure diagnosis
The guard-band false alarms are really a **column-pruning failure**, and it's a *coupled* problem:
1. **Per-column Otsu always finds a split — even on pure noise** (noise is unimodal; Otsu forces a
   ~50/50 split → speckle). The design relies on pruning to ensure Otsu only sees signal columns.
2. **Column *mean* is a weak discriminator** — across 512 columns, some noise means clear the
   `noise_floor + psd_offset` gate and some weak-signal means don't; one scalar can't separate them.
3. **Large SEs amplify the leak** — modulation texture (QAM/OFDM) forced `se≈13`, but a 13×13
   *closing* fuses a few leaked noise specks into a big false blob. The knob that fixes fragmentation
   manufactures the false boxes. → texture ⇒ big SE ⇒ leaks become blobs.

## Improvement options (complementary, not competing)
- **Pooling (preprocess):** average-pool the TF in time/freq → dissolves modulation texture (signal
  region solid again ⇒ back to `se=3`, breaking the coupling) AND raises per-cell SNR. Non-invasive.
- **CFAR binarization:** threshold at `power > noise_floor[f] × margin` instead of per-column Otsu →
  noise stays empty by construction, controlled false-alarm rate. Reuses existing noise-floor estimators.
- **Robust column pruning:** keep a column only on genuine bimodal separation / temporal persistence.
  Cheaper patch on the existing prune stage.
- Likely endgame = **pooling + one noise-rejection method**.

## Evaluation gap to fix FIRST
Current Pd counts **every** GT signal, including 1–4 dB ones that are **physically undetectable**.
→ **Stratify Pd by SNR** (e.g. Pd for >10 dB, >20 dB) and report Pfa separately, so "improvement"
becomes measurable (drive Pfa↓ and Pd-for-detectable↑) instead of chasing an impossible Pd=1.

## Design constraint (user)
Tension: this is meant to be a **faithful implementation of the published RISE algorithm** — don't
want to drastically change it — *but* it has to actually work to be useful. **Resolution:** keep the
paper-faithful pipeline as the **default**; add any improvement as **opt-in, pluggable** pieces
(mirror the existing `noise_floor_fn` design — e.g. a `binarizer` strategy Otsu[default]/CFAR, and an
optional preprocessing hook). Faithful port stays intact; practical variants layer on top.

## Recommended sequence (when we return)
1. Fix the eval — SNR-stratified Pd + Pfa in the harness (small; makes everything after measurable).
2. Pooling — biggest structural win, non-invasive; may let us drop back to `se=3`.
3. CFAR — add only if noise rejection is still insufficient after pooling.

_Status: DEFERRED — user undecided on direction; revisit later._
