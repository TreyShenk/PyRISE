import nox

# Use uv to create virtualenvs — it can auto-download Python versions as needed.
nox.options.default_venv_backend = "uv"

PYTHONS = ["3.10", "3.11", "3.12", "3.13", "3.14"]

SMOKE_TEST = """
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: no display needed for the figure tests

import numpy as np
from pyrise import (
    RISE, BoundingBox, PipelineTrace, sg_noise_floor, arpls_noise_floor,
    plot_detections, save_pipeline_steps,
    iou, iou_matrix, detection_metrics, metrics_curve, EvalResult,
    iq_to_tf, boxes_from_signal_metadata, boxes_from_yolo, torchsig_sample_to_rise,
)

# Synthetic TF plot with one injected signal block
rng = np.random.default_rng(0)
tf = rng.exponential(1.0, size=(100, 64))
tf[30:60, 20:40] += 20.0

# Default SG noise floor
boxes_sg = RISE(psd_offset=1.0).run(tf)
assert len(boxes_sg) >= 1, f"SG: expected >=1 detection, got {len(boxes_sg)}"

# arPLS noise floor
boxes_arpls = RISE(noise_floor_fn=arpls_noise_floor, psd_offset=1.0).run(tf)
assert len(boxes_arpls) >= 1, f"arPLS: expected >=1 detection, got {len(boxes_arpls)}"

# BoundingBox is frozen
b = boxes_sg[0]
try:
    b.t0 = 0
    raise AssertionError("BoundingBox should be frozen")
except AttributeError:
    pass

# Metrics — ground truth matches the injected block
gt = [BoundingBox(t0=30, t1=59, f0=20, f1=39)]

# iou: perfect self-overlap should be 1.0
assert iou(gt[0], gt[0]) == 1.0, "self-IoU must be 1.0"
assert iou(gt[0], BoundingBox(0, 5, 0, 5)) == 0.0, "non-overlapping IoU must be 0.0"

# detection_metrics at loose threshold should detect the signal
result = detection_metrics(gt, boxes_sg, iou_threshold=0.3)
assert isinstance(result, EvalResult)
assert result.pd == 1.0, f"expected pd=1.0, got {result.pd}"
assert 0.0 <= result.pfa <= 1.0
assert 0.0 <= result.mean_iou <= 1.0
assert 0.0 <= result.f1 <= 1.0

# metrics_curve returns consistent-length arrays
curve = metrics_curve(gt, boxes_sg)
n = len(curve["thresholds"])
assert all(len(curve[k]) == n for k in ("pd", "pfa", "mean_iou", "f1"))

# --- Pipeline trace / step visualization -------------------------------------
rise = RISE(psd_offset=1.0)
tr = rise.trace(tf)
assert isinstance(tr, PipelineTrace)

# run() is the single code path: run == trace().boxes
assert rise.run(tf) == tr.boxes, "run() must equal trace().boxes"

# 1-D fields have shape (F,); 2-D image fields have shape (T, F) and bool dtype
T, F = tf.shape
for name in ("psd", "noise_floor", "threshold", "active_mask"):
    arr = getattr(tr, name)
    assert arr.shape == (F,), f"{name}: expected ({F},), got {arr.shape}"
assert tr.active_mask.dtype == bool
for name in ("binary", "closed", "opened", "cleaned"):
    arr = getattr(tr, name)
    assert arr.shape == (T, F), f"{name}: expected {(T, F)}, got {arr.shape}"
    assert arr.dtype == bool, f"{name}: expected bool, got {arr.dtype}"

# save_pipeline_steps writes 7 per-step PNGs + 1 overview = 8 files
with tempfile.TemporaryDirectory() as d:
    paths = save_pipeline_steps(tr, d)
    assert len(paths) == 8, f"expected 8 images, got {len(paths)}"
    assert all(Path(p).is_file() for p in paths), "all step images must exist on disk"
    assert (Path(d) / "pipeline_overview.png").is_file(), "overview must be written"

# --- otsu_scale detection-threshold knob -------------------------------------
# Default 1.0 must exactly reproduce the unscaled result.
assert RISE(psd_offset=1.0).run(tf) == RISE(psd_offset=1.0, otsu_scale=1.0).run(tf)
# Raising otsu_scale is stricter: on-pixel count must be monotonically non-increasing.
on_pixels = [int(RISE(psd_offset=1.0, otsu_scale=k).trace(tf).binary.sum())
             for k in (0.5, 1.0, 2.0)]
assert on_pixels[0] >= on_pixels[1] >= on_pixels[2], f"otsu_scale not monotonic: {on_pixels}"

# edge cases: no detections → pd=0, pfa=0; no GT → pd=0, pfa=1
r_no_det = detection_metrics(gt, [])
assert r_no_det.pd == 0.0 and r_no_det.pfa == 0.0
r_no_gt = detection_metrics([], boxes_sg)
assert r_no_gt.pd == 0.0 and r_no_gt.pfa == 1.0

# --- IQ -> TF processor -------------------------------------------------------
fs, fft_size, N = 1_000_000.0, 256, 100_000
rng2 = np.random.default_rng(0)
iq = (rng2.standard_normal(N) + 1j * rng2.standard_normal(N)).astype(np.complex64) * 0.3
tt = np.arange(N)
burst = (tt > 0.3 * N) & (tt < 0.7 * N)
iq[burst] += np.exp(2j * np.pi * 200_000 / fs * tt[burst]).astype(np.complex64) * 3.0

tf_iq = iq_to_tf(iq, fs=fs, fft_size=fft_size)
assert tf_iq.ndim == 2 and tf_iq.shape[1] == fft_size, f"iq_to_tf shape {tf_iq.shape}"
assert np.isrealobj(tf_iq) and (tf_iq >= 0).all(), "iq_to_tf must be real, non-negative"
# +200 kHz on a centered spectrum -> bin round((f+fs/2)/fs*fft_size)
exp_bin = round((200_000 + fs / 2) / fs * fft_size)
assert abs(int(tf_iq.mean(axis=0).argmax()) - exp_bin) <= 1, "tone not at expected bin"

# otsu_scale is scale-invariant -> the right sensitivity knob for un-normalized IQ power
class _MD:
    def __init__(s, cf, bw, st, dur):
        s.center_freq = cf; s.bandwidth = bw
        s.start_in_samples = st; s.duration_in_samples = dur
gt_iq = boxes_from_signal_metadata(
    [_MD(200_000, 50_000, int(0.3 * N), int(0.4 * N))],
    fs=fs, fft_size=fft_size, n_samples=N, n_time_frames=tf_iq.shape[0],
)
det_iq = RISE(otsu_scale=3.0).run(tf_iq)
r_iq = detection_metrics(gt_iq, det_iq, iou_threshold=0.1)
assert r_iq.pd == 1.0, f"IQ signal not detected: pd={r_iq.pd}"

# --- interop converters (exact, deterministic) --------------------------------
box_md = boxes_from_signal_metadata(
    [_MD(100, 40, 200, 500)], fs=1000, fft_size=100, n_samples=1000, n_time_frames=50,
)
assert box_md == [BoundingBox(t0=10, t1=35, f0=58, f1=62)], box_md

# to_dict() fallback must agree with attribute access
class _MDDict:
    def __init__(s, d): s._d = d
    def to_dict(s): return s._d
box_dict = boxes_from_signal_metadata(
    [_MDDict(dict(center_freq=100, bandwidth=40, start_in_samples=200, duration_in_samples=500))],
    fs=1000, fft_size=100, n_samples=1000, n_time_frames=50,
)
assert box_dict == box_md, "to_dict fallback disagrees with attribute access"

# YOLO normalized -> same bins; and the 4-tuple form
box_yolo = boxes_from_yolo([(0, 0.45, 0.60, 0.5, 0.04)], n_time_frames=50, fft_size=100)
assert box_yolo == box_md, box_yolo
assert boxes_from_yolo([(0.45, 0.60, 0.5, 0.04)], n_time_frames=50, fft_size=100) == box_md

# convenience wrapper reproduces iq_to_tf + boxes_from_signal_metadata
tf_w, gt_w = torchsig_sample_to_rise(
    iq, [_MD(200_000, 50_000, int(0.3 * N), int(0.4 * N))], fs=fs, fft_size=fft_size,
)
assert tf_w.shape == tf_iq.shape and gt_w == gt_iq

print(f"Python {sys.version[:6]}  SG={len(boxes_sg)} box(es)  arPLS={len(boxes_arpls)} box(es)  pd={result.pd:.2f}  pfa={result.pfa:.2f}  f1={result.f1:.2f}  iq+interop OK")
"""


@nox.session(python=PYTHONS)
def tests(session: nox.Session) -> None:
    """Smoke-test pyrise against each supported Python version."""
    session.install(".[arpls]")
    session.run("python", "-c", SMOKE_TEST)
