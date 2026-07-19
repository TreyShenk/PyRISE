"""Adapters for feeding externally generated, labeled RF signals into RISE.

The functions here convert third-party signal metadata (notably TorchSig's
``SignalMetadata`` objects) into RISE :class:`~pyrise.pipeline.BoundingBox`
ground truth, so detections can be scored with :mod:`pyrise.metrics`.

Nothing in this module imports TorchSig — the converters are **duck-typed** on
the numeric fields of a metadata object, so PyRISE never depends on TorchSig.
TorchSig is used only as a signal source in the validation script/notebook; the
core package stays TorchSig-free.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from pyrise.iq import iq_to_tf
from pyrise.pipeline import BoundingBox


def _get(md: Any, name: str) -> float:
    """Read ``name`` from a metadata object, falling back to ``to_dict()``.

    Attribute access varies slightly across TorchSig versions, so we try a plain
    attribute first and fall back to the ``to_dict()`` mapping if present.
    """
    if hasattr(md, name):
        return getattr(md, name)
    if hasattr(md, "to_dict"):
        d = md.to_dict()
        if name in d:
            return d[name]
    raise AttributeError(f"metadata object has no field {name!r}")


def _freq_to_bin(f_hz: float, fs: float, fft_size: int) -> float:
    """Map a frequency in Hz to a fractional bin on a centered spectrum.

    Matches :func:`pyrise.iq.iq_to_tf` (``fft_mode="centered"``), where bin 0 =
    ``-fs/2`` and the band spans ``[-fs/2, +fs/2)``.
    """
    return (f_hz + fs / 2.0) / fs * fft_size


def boxes_from_signal_metadata(
    metadata: Iterable[Any],
    *,
    fs: float,
    fft_size: int,
    n_samples: int,
    n_time_frames: int,
) -> list[BoundingBox]:
    """Convert TorchSig ``SignalMetadata`` objects to RISE bounding boxes.

    Parameters
    ----------
    metadata:
        Iterable of per-signal metadata objects — in practice a wideband
        sample's ``component_signals``. Each must expose ``center_freq`` and
        ``bandwidth`` (Hz) plus ``start_in_samples`` and ``duration_in_samples``
        (samples), either as attributes or via ``to_dict()``.
    fs:
        Sample rate in Hz (must match the value passed to :func:`iq_to_tf`).
    fft_size:
        FFT size / number of frequency bins ``F``.
    n_samples:
        Total number of IQ samples in the record (used to map sample indices to
        time-frame fractions).
    n_time_frames:
        Number of STFT frames ``T`` in the produced TF plot
        (``tf_plot.shape[0]``).

    Returns
    -------
    list[BoundingBox]
        One inclusive-bin-index box per input signal, clipped to the TF plot.

    Notes
    -----
    Time is mapped by **sample fraction** (``start/n_samples * T``) rather than
    by hop count, which is robust to the edge padding :class:`ShortTimeFFT`
    applies. This is accurate to about ±1 frame at the record edges.
    """
    boxes: list[BoundingBox] = []
    for md in metadata:
        center = float(_get(md, "center_freq"))
        bw = float(_get(md, "bandwidth"))
        start = float(_get(md, "start_in_samples"))
        duration = float(_get(md, "duration_in_samples"))

        f0f = _freq_to_bin(center - bw / 2.0, fs, fft_size)
        f1f = _freq_to_bin(center + bw / 2.0, fs, fft_size)
        t0f = start / n_samples * n_time_frames
        t1f = (start + duration) / n_samples * n_time_frames

        f0 = int(np.clip(round(f0f), 0, fft_size - 1))
        f1 = int(np.clip(round(f1f), 0, fft_size - 1))
        t0 = int(np.clip(round(t0f), 0, n_time_frames - 1))
        t1 = int(np.clip(round(t1f), 0, n_time_frames - 1))

        boxes.append(
            BoundingBox(t0=min(t0, t1), t1=max(t0, t1), f0=min(f0, f1), f1=max(f0, f1))
        )
    return boxes


def boxes_from_yolo(
    yolo_labels: Iterable[Any],
    *,
    n_time_frames: int,
    fft_size: int,
) -> list[BoundingBox]:
    """Convert normalized YOLO detection labels to RISE bounding boxes.

    Parameters
    ----------
    yolo_labels:
        Iterable of ``(class_index, x_center, y_center, width, height)`` tuples
        in normalized ``[0, 1]`` coordinates, where the x-axis is time and the
        y-axis is frequency (TorchSig's ``YOLOLabel`` convention). A leading
        ``class_index`` is optional — 4-tuples ``(xc, yc, w, h)`` are accepted.
    n_time_frames:
        Number of time frames ``T`` (x-axis scale).
    fft_size:
        Number of frequency bins ``F`` (y-axis scale).

    Returns
    -------
    list[BoundingBox]
        Inclusive-bin-index boxes clipped to the TF plot.
    """
    boxes: list[BoundingBox] = []
    for label in yolo_labels:
        vals = tuple(label)
        if len(vals) == 5:
            _, xc, yc, w, h = vals
        elif len(vals) == 4:
            xc, yc, w, h = vals
        else:
            raise ValueError(
                f"yolo label must have 4 or 5 elements, got {len(vals)}"
            )

        t0 = int(np.clip(round((xc - w / 2.0) * n_time_frames), 0, n_time_frames - 1))
        t1 = int(np.clip(round((xc + w / 2.0) * n_time_frames), 0, n_time_frames - 1))
        f0 = int(np.clip(round((yc - h / 2.0) * fft_size), 0, fft_size - 1))
        f1 = int(np.clip(round((yc + h / 2.0) * fft_size), 0, fft_size - 1))

        boxes.append(
            BoundingBox(t0=min(t0, t1), t1=max(t0, t1), f0=min(f0, f1), f1=max(f0, f1))
        )
    return boxes


def torchsig_sample_to_rise(
    data: np.ndarray,
    metadata: Iterable[Any],
    *,
    fs: float,
    fft_size: int,
    hop: int | None = None,
    window: str = "hann",
) -> tuple[np.ndarray, list[BoundingBox]]:
    """Turn a TorchSig IQ sample + metadata into ``(tf_plot, gt_boxes)``.

    Computes the TF plot with PyRISE's own :func:`iq_to_tf` (TorchSig is only a
    signal source) and converts the per-signal metadata to ground-truth boxes.
    The result drops straight into ``RISE.run(tf_plot)`` and
    :func:`~pyrise.metrics.detection_metrics`.

    Parameters
    ----------
    data:
        1-D complex IQ array for the sample.
    metadata:
        Iterable of per-signal metadata (a sample's ``component_signals``).
    fs, fft_size, hop, window:
        Passed through to :func:`iq_to_tf`.

    Returns
    -------
    tuple[np.ndarray, list[BoundingBox]]
        The ``(T, F)`` linear-power TF plot and the ground-truth boxes.
    """
    tf_plot = iq_to_tf(data, fs=fs, fft_size=fft_size, hop=hop, window=window)
    boxes = boxes_from_signal_metadata(
        metadata,
        fs=fs,
        fft_size=fft_size,
        n_samples=int(np.asarray(data).shape[0]),
        n_time_frames=tf_plot.shape[0],
    )
    return tf_plot, boxes
