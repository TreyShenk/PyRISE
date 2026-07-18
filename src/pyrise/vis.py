from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from pyrise.pipeline import BoundingBox, PipelineTrace


def _to_db(x: np.ndarray) -> np.ndarray:
    """Convert linear power to dB, clamping to avoid ``log10(0)``."""
    return 10 * np.log10(np.maximum(x, 1e-12))


def _tf_extent(
    T: int, F: int, fs: float | None, fft_size: int | None
) -> tuple[list[float], str, str]:
    """Compute the imshow ``extent`` and axis labels for a TF image.

    If both ``fs`` and ``fft_size`` are given, axes are in physical units
    (MHz / ms); otherwise they are in bin indices. Time is axis 0 (rows,
    vertical), frequency is axis 1 (columns, horizontal), origin at top-left.
    """
    if fs is not None and fft_size is not None:
        dt = fft_size / fs  # seconds per time bin
        df = fs / fft_size  # Hz per frequency bin
        extent = [0, F * df / 1e6, T * dt * 1e3, 0]
        return extent, "Frequency (MHz)", "Time (ms)"
    return [0, F, T, 0], "Frequency (bin)", "Time (bin)"


def _add_boxes(
    ax: plt.Axes,
    boxes: list[BoundingBox],
    *,
    fs: float | None,
    fft_size: int | None,
    box_color: str = "red",
    box_linewidth: float = 1.5,
) -> None:
    """Overlay bounding-box rectangles on ``ax``, in the same units as extent."""
    use_physical = fs is not None and fft_size is not None
    df = fs / fft_size if use_physical else 1.0
    dt = fft_size / fs if use_physical else 1.0
    fscale = df / 1e6 if use_physical else 1.0
    tscale = dt * 1e3 if use_physical else 1.0

    for box in boxes:
        x0 = box.f0 * fscale
        y0 = box.t0 * tscale
        width = (box.f1 - box.f0 + 1) * fscale
        height = (box.t1 - box.t0 + 1) * tscale
        ax.add_patch(
            mpatches.Rectangle(
                (x0, y0),
                width,
                height,
                linewidth=box_linewidth,
                edgecolor=box_color,
                facecolor="none",
            )
        )



def plot_detections(
    tf_plot: np.ndarray,
    boxes: list[BoundingBox],
    *,
    ax: plt.Axes | None = None,
    db: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "viridis",
    box_color: str = "red",
    box_linewidth: float = 1.5,
    fs: float | None = None,
    fft_size: int | None = None,
    title: str = "RISE Detections",
) -> plt.Figure:
    """Plot a time-frequency spectrogram with detected bounding boxes overlaid.

    Parameters
    ----------
    tf_plot:
        2-D array of shape (T, F) in **linear power**. Time is axis 0,
        frequency is axis 1 — the same convention as :meth:`RISE.run`.
    boxes:
        Bounding boxes returned by :meth:`RISE.run`.
    ax:
        Existing ``Axes`` to draw on. If ``None``, a new figure and axes are
        created and returned.
    db:
        If ``True`` (default), convert the TF plot to dB before display:
        ``10 * log10(tf_plot)``. Pass ``False`` to display in linear power.
    vmin, vmax:
        Color scale limits. Passed directly to ``imshow``. If ``None``,
        matplotlib chooses them automatically.
    cmap:
        Colormap name for the spectrogram image.
    box_color:
        Edge color for the bounding box rectangles.
    box_linewidth:
        Line width for the bounding box rectangles.
    fs:
        Sampling rate in Hz. If provided together with ``fft_size``, the
        frequency axis is labeled in MHz and the time axis in milliseconds.
    fft_size:
        FFT size (number of frequency bins). Required alongside ``fs`` to
        compute physical axis labels.
    title:
        Axes title.

    Returns
    -------
    plt.Figure
        The figure containing the plot.
    """
    display = _to_db(tf_plot) if db else tf_plot
    units = "dB" if db else "linear"

    T, F = tf_plot.shape
    extent, xlabel, ylabel = _tf_extent(T, F, fs, fft_size)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.get_figure()

    im = ax.imshow(
        display,
        aspect="auto",
        origin="upper",
        extent=extent,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    fig.colorbar(im, ax=ax, label=f"Power ({units})", pad=0.02)

    _add_boxes(
        ax,
        boxes,
        fs=fs,
        fft_size=fft_size,
        box_color=box_color,
        box_linewidth=box_linewidth,
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    return fig


# ----------------------------------------------------------------------
# Pipeline step visualization
# ----------------------------------------------------------------------

# Ordered (key, human title) for every pipeline frame. Keys double as the
# numbered PNG filenames written by save_pipeline_steps.
_STEP_ORDER = [
    ("01_input", "1. Input spectrogram (dB)"),
    ("02_noisefloor", "2. Noise floor & column pruning"),
    ("03_binary", "3. Otsu binarization"),
    ("04_closed", "4. Morphology: closing"),
    ("05_opened", "5. Morphology: opening"),
    ("06_cleaned", "6. Morphology: horizontal opening"),
    ("07_detections", "7. Detections"),
]


def _draw_spectrogram(
    ax: plt.Axes,
    tf_plot: np.ndarray,
    title: str,
    *,
    fs: float | None,
    fft_size: int | None,
    cmap: str,
    colorbar: bool = True,
) -> None:
    T, F = tf_plot.shape
    extent, xlabel, ylabel = _tf_extent(T, F, fs, fft_size)
    im = ax.imshow(
        _to_db(tf_plot),
        aspect="auto",
        origin="upper",
        extent=extent,
        cmap=cmap,
        interpolation="nearest",
    )
    if colorbar:
        ax.get_figure().colorbar(im, ax=ax, label="Power (dB)", pad=0.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def _draw_mask(
    ax: plt.Axes,
    mask: np.ndarray,
    title: str,
    *,
    fs: float | None,
    fft_size: int | None,
) -> None:
    T, F = mask.shape
    extent, xlabel, ylabel = _tf_extent(T, F, fs, fft_size)
    ax.imshow(
        mask,
        aspect="auto",
        origin="upper",
        extent=extent,
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def _draw_noisefloor(ax: plt.Axes, trace: PipelineTrace) -> None:
    freq = np.arange(trace.psd.shape[0])
    psd_db = _to_db(trace.psd)
    nf_db = _to_db(trace.noise_floor)
    thr_db = _to_db(trace.threshold)

    ax.plot(freq, psd_db, color="steelblue", lw=1.0, label="PSD")
    ax.plot(freq, nf_db, color="seagreen", lw=1.2, label="Noise floor")
    ax.plot(freq, thr_db, color="darkorange", lw=1.0, ls="--", label="Threshold")

    # Shade pruned (inactive) columns.
    lo = float(min(psd_db.min(), nf_db.min(), thr_db.min()))
    hi = float(max(psd_db.max(), nf_db.max(), thr_db.max()))
    ax.fill_between(
        freq,
        lo,
        hi,
        where=~trace.active_mask,
        step="mid",
        color="crimson",
        alpha=0.12,
        label="Pruned columns",
    )
    ax.set_ylim(lo, hi)
    ax.set_xlim(freq[0], freq[-1])
    ax.set_xlabel("Frequency (bin)")
    ax.set_ylabel("Power (dB)")
    ax.set_title("2. Noise floor & column pruning")
    ax.legend(loc="upper right", fontsize="small")


def _draw_step(
    key: str,
    title: str,
    ax: plt.Axes,
    trace: PipelineTrace,
    *,
    fs: float | None,
    fft_size: int | None,
    cmap: str,
    colorbar: bool = True,
) -> None:
    """Render a single named pipeline step onto ``ax``."""
    if key == "01_input":
        _draw_spectrogram(
            ax, trace.tf_plot, title, fs=fs, fft_size=fft_size, cmap=cmap,
            colorbar=colorbar,
        )
    elif key == "02_noisefloor":
        _draw_noisefloor(ax, trace)
    elif key == "03_binary":
        _draw_mask(ax, trace.binary, title, fs=fs, fft_size=fft_size)
    elif key == "04_closed":
        _draw_mask(ax, trace.closed, title, fs=fs, fft_size=fft_size)
    elif key == "05_opened":
        _draw_mask(ax, trace.opened, title, fs=fs, fft_size=fft_size)
    elif key == "06_cleaned":
        _draw_mask(ax, trace.cleaned, title, fs=fs, fft_size=fft_size)
    elif key == "07_detections":
        _draw_spectrogram(
            ax, trace.tf_plot, title, fs=fs, fft_size=fft_size, cmap=cmap,
            colorbar=colorbar,
        )
        _add_boxes(ax, trace.boxes, fs=fs, fft_size=fft_size)
    else:  # pragma: no cover - guard against typos in _STEP_ORDER
        raise ValueError(f"unknown pipeline step: {key!r}")


def plot_pipeline_steps(
    trace: PipelineTrace,
    *,
    fs: float | None = None,
    fft_size: int | None = None,
    cmap: str = "viridis",
) -> dict[str, plt.Figure]:
    """Render each pipeline stage as its own figure.

    Parameters
    ----------
    trace:
        A :class:`~pyrise.pipeline.PipelineTrace` from :meth:`RISE.trace`.
    fs, fft_size:
        Pass both to label image axes in physical units (MHz / ms). Otherwise
        axes are in bin indices.
    cmap:
        Colormap for the spectrogram panels.

    Returns
    -------
    dict[str, plt.Figure]
        Ordered mapping from step key (e.g. ``"01_input"``) to its figure.
    """
    figs: dict[str, plt.Figure] = {}
    for key, title in _STEP_ORDER:
        fig, ax = plt.subplots(figsize=(10, 5))
        _draw_step(key, title, ax, trace, fs=fs, fft_size=fft_size, cmap=cmap)
        fig.tight_layout()
        figs[key] = fig
    return figs


def plot_pipeline_overview(
    trace: PipelineTrace,
    *,
    fs: float | None = None,
    fft_size: int | None = None,
    cmap: str = "viridis",
) -> plt.Figure:
    """Render all pipeline stages as a single multi-panel contact sheet.

    Parameters
    ----------
    trace:
        A :class:`~pyrise.pipeline.PipelineTrace` from :meth:`RISE.trace`.
    fs, fft_size:
        Pass both for physical axis units (MHz / ms).
    cmap:
        Colormap for the spectrogram panels.

    Returns
    -------
    plt.Figure
        A figure with one subplot per step (colorbars omitted to reduce clutter).
    """
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    flat = list(axes.flat)
    for (key, title), ax in zip(_STEP_ORDER, flat):
        _draw_step(
            key, title, ax, trace, fs=fs, fft_size=fft_size, cmap=cmap,
            colorbar=False,
        )
    # Blank the spare panels (7 steps in a 3x3 grid leaves 2 unused).
    for ax in flat[len(_STEP_ORDER):]:
        ax.set_axis_off()
    fig.suptitle("RISE pipeline", fontsize=14)
    fig.tight_layout()
    return fig


def save_pipeline_steps(
    trace: PipelineTrace,
    out_dir: str | Path,
    *,
    overview: bool = True,
    fs: float | None = None,
    fft_size: int | None = None,
    cmap: str = "viridis",
    dpi: int = 150,
) -> list[Path]:
    """Save each pipeline stage as a numbered PNG in ``out_dir``.

    Writes ``01_input.png`` … ``07_detections.png`` and, when ``overview`` is
    True, ``pipeline_overview.png``. The directory is created if needed.

    Parameters
    ----------
    trace:
        A :class:`~pyrise.pipeline.PipelineTrace` from :meth:`RISE.trace`.
    out_dir:
        Destination directory (created with parents if missing).
    overview:
        Also write the multi-panel contact sheet. Default True.
    fs, fft_size:
        Pass both for physical axis units (MHz / ms).
    cmap:
        Colormap for the spectrogram panels.
    dpi:
        Resolution of the saved PNGs.

    Returns
    -------
    list[Path]
        Paths written, in order.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    figs = plot_pipeline_steps(trace, fs=fs, fft_size=fft_size, cmap=cmap)
    for key, fig in figs.items():
        path = out / f"{key}.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    if overview:
        fig = plot_pipeline_overview(trace, fs=fs, fft_size=fft_size, cmap=cmap)
        path = out / "pipeline_overview.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    return written


def plot_metrics_curve(
    curve: dict,
    *,
    ax: plt.Axes | None = None,
    title: str = "Detection Performance",
) -> plt.Figure:
    """Plot Pd, Pfa, and F1 as functions of IoU threshold.

    Parameters
    ----------
    curve:
        Dict returned by :func:`~pyrise.metrics.metrics_curve`, containing
        ``"thresholds"``, ``"pd"``, ``"pfa"``, and ``"f1"`` arrays.
    ax:
        Existing ``Axes`` to draw on. If ``None``, a new figure and axes are
        created and returned.
    title:
        Axes title.

    Returns
    -------
    plt.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.get_figure()

    thresholds = curve["thresholds"]
    ax.plot(thresholds, curve["pd"],  color="steelblue",  linestyle="-",  label="Pd (detection rate)")
    ax.plot(thresholds, curve["pfa"], color="darkorange",  linestyle="--", label="Pfa (false alarm rate)")
    ax.plot(thresholds, curve["f1"],  color="seagreen",   linestyle=":",  label="F1")

    ax.set_xlim(thresholds[0], thresholds[-1])
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("IoU Threshold")
    ax.set_ylabel("Probability")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig
