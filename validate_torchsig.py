"""Validate RISE against TorchSig-generated wideband signals.

Generates a small wideband (multi-signal) dataset with TorchSig, runs each
sample through RISE, and scores detections against the ground-truth bounding
boxes TorchSig provides. TorchSig is used purely as a labeled signal source —
the TF plot is computed by PyRISE's own ``iq_to_tf`` and the ground truth is
converted with ``boxes_from_signal_metadata``.

TorchSig is an optional, heavy dependency (pulls in torch/torchaudio). Install
it separately — see the README. Run:

    python validate_torchsig.py --n 50 --fft-size 1024 --otsu-scale 3.0

Note
----
TorchSig's dataset-construction API shifts between versions. The generation is
isolated in ``build_dataset`` / ``iter_samples`` below; if your installed
TorchSig differs, that is the only part to adjust — the RISE side is stable.
"""

from __future__ import annotations

import argparse

import numpy as np

from pyrise import RISE, detection_metrics, torchsig_sample_to_rise


def build_dataset(max_signals: int = 4):
    """Construct a small TorchSig wideband iterable dataset.

    Returns an iterable that yields ``Signal`` objects (``target_labels=None``),
    each exposing ``.data`` (complex IQ) and ``.component_signals`` (per-signal
    ``SignalMetadata``). Isolated here because this is the version-sensitive part
    of the TorchSig API — verified against **TorchSig 2.1.1**.

    The default config is narrowband (one signal per sample); we copy it and set
    ``num_signals_max`` to get a wideband/detection scenario.
    """
    try:
        from torchsig.utils.defaults import TorchSigDefaults
        from torchsig.datasets.datasets import TorchSigIterableDataset
        from torchsig.transforms.impairments import Impairments
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "TorchSig is required for validate_torchsig.py. Install it per the "
            "README (editable git clone), e.g.:\n"
            "    git clone https://github.com/TorchDSP/torchsig.git\n"
            "    pip install -e ./torchsig"
        ) from exc

    # default_dataset_metadata is a plain dict; copy and make it wideband.
    metadata = dict(TorchSigDefaults().default_dataset_metadata)
    metadata["num_signals_min"] = 1
    metadata["num_signals_max"] = max_signals

    impairments = Impairments(level=0)

    # target_labels=None -> yields Signal objects (data + component_signals).
    dataset = TorchSigIterableDataset(
        metadata=metadata,
        transforms=[impairments.dataset_transforms],
        component_transforms=[impairments.signal_transforms],
        target_labels=None,
    )
    return dataset


def iter_samples(dataset, n):
    """Yield ``(iq, metadata_list, fs)`` for the first ``n`` samples."""
    for _, sample in zip(range(n), dataset):
        iq = np.asarray(sample.data)
        metadata = list(getattr(sample, "component_signals", []))
        # Sample rate lives on the per-signal metadata (complex baseband).
        fs = float(metadata[0].sample_rate) if metadata else 1.0
        yield iq, metadata, fs


def main() -> None:
    p = argparse.ArgumentParser(description="Validate RISE against TorchSig signals.")
    p.add_argument("--n", type=int, default=50, help="number of samples to score")
    p.add_argument("--fft-size", type=int, default=512, help="STFT size / freq bins")
    p.add_argument("--hop", type=int, default=None, help="STFT hop (default fft_size//4)")
    p.add_argument("--se-size", type=int, default=13,
                   help="morphological structuring-element size (larger bridges modulation "
                        "texture in real wideband signals)")
    p.add_argument("--psd-offset", type=float, default=5.0,
                   help="RISE psd_offset (in noise-floor units, since the TF is normalized)")
    p.add_argument("--otsu-scale", type=float, default=1.0, help="RISE otsu_scale")
    p.add_argument("--iou-threshold", type=float, default=0.3, help="IoU match threshold")
    p.add_argument("--max-signals", type=int, default=4, help="max signals per sample (wideband)")
    args = p.parse_args()

    rise = RISE(
        psd_offset=args.psd_offset,
        otsu_scale=args.otsu_scale,
        se_size_2d=args.se_size,
        se_size_1d=args.se_size,
    )
    dataset = build_dataset(max_signals=args.max_signals)

    pds, pfas, f1s, n_gt_total, n_det_total, scored = [], [], [], 0, 0, 0
    for iq, metadata, fs in iter_samples(dataset, args.n):
        if not metadata:
            continue  # skip noise-only samples (no ground truth)
        tf_plot, gt = torchsig_sample_to_rise(
            iq, metadata, fs=fs, fft_size=args.fft_size, hop=args.hop,
        )
        # IQ-derived TF power is un-normalized; scale so the noise floor ~ 1 so
        # psd_offset is in meaningful units.
        tf_plot = tf_plot / np.median(tf_plot)
        det = rise.run(tf_plot)
        r = detection_metrics(gt, det, iou_threshold=args.iou_threshold)
        pds.append(r.pd); pfas.append(r.pfa); f1s.append(r.f1)
        n_gt_total += r.n_gt; n_det_total += r.n_det; scored += 1

    if scored == 0:
        print("No samples with ground truth were scored.")
        return

    print(f"Scored {scored} sample(s)  (IoU >= {args.iou_threshold}, "
          f"fft_size={args.fft_size}, se_size={args.se_size}, psd_offset={args.psd_offset})")
    print(f"  mean Pd  = {np.mean(pds):.3f}")
    print(f"  mean Pfa = {np.mean(pfas):.3f}")
    print(f"  mean F1  = {np.mean(f1s):.3f}")
    print(f"  totals: {n_gt_total} ground-truth, {n_det_total} detected")


if __name__ == "__main__":
    main()
