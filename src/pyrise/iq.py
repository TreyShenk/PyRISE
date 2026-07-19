from __future__ import annotations

import numpy as np
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import get_window


def iq_to_tf(
    iq: np.ndarray,
    *,
    fs: float,
    fft_size: int,
    hop: int | None = None,
    window: str = "hann",
) -> np.ndarray:
    """Convert complex IQ samples into a time-frequency power plot for RISE.

    A thin wrapper over :class:`scipy.signal.ShortTimeFFT` that produces the
    exact array RISE expects: shape ``(T, F)`` (time × frequency), **linear
    power** (``|STFT|**2``), non-negative and real.

    The STFT is taken in ``fft_mode="centered"`` (two-sided, fft-shifted), which
    is the correct convention for complex baseband IQ: the full band spans
    ``[-fs/2, +fs/2)`` and frequency **bin 0 corresponds to -fs/2**.

    Parameters
    ----------
    iq:
        1-D array of complex baseband samples.
    fs:
        Sample rate in Hz.
    fft_size:
        FFT length — becomes the number of frequency bins ``F``.
    hop:
        Number of samples between successive STFT frames. Defaults to
        ``fft_size // 4`` (75% overlap).
    window:
        Any window name accepted by :func:`scipy.signal.windows.get_window`.

    Returns
    -------
    np.ndarray
        Real, non-negative array of shape ``(T, F)`` in linear power, ready to
        pass to :meth:`RISE.run` / :meth:`RISE.trace`.

    Notes
    -----
    Because the spectrum is centered, frequency bin ``f`` maps to
    ``-fs/2 + f * (fs / fft_size)`` Hz. The :func:`~pyrise.vis.plot_detections`
    physical-axis labeling assumes bin 0 = 0 Hz, so its frequency labels carry a
    constant ``-fs/2`` offset for IQ-derived plots. Detection works in bin
    indices and is unaffected.
    """
    iq = np.asarray(iq)
    if iq.ndim != 1:
        raise ValueError(f"iq must be 1-D, got shape {iq.shape}")
    if hop is None:
        hop = max(1, fft_size // 4)

    win = get_window(window, fft_size, fftbins=True)
    sft = ShortTimeFFT(win, hop=hop, fs=fs, fft_mode="centered")
    stft = sft.stft(iq)          # shape (F, T), complex
    return (np.abs(stft) ** 2).T  # shape (T, F), linear power
