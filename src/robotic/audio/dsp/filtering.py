"""Filtering helpers for audio processors."""

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt


def apply_band_limit(
    signal: np.ndarray,
    *,
    sample_rate: int,
    low_frequency_hz: float,
    high_frequency_hz: float,
    order: int,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter to a mono signal."""
    if signal.ndim != 1:
        raise ValueError(
            f"signal must be 1D, got array with ndim={signal.ndim}."
        )
    if order < 1:
        raise ValueError(f"order must be at least 1, got {order!r}.")
    if low_frequency_hz <= 0.0:
        raise ValueError(
            "low_frequency_hz must be positive, "
            f"got {low_frequency_hz!r}."
        )
    if high_frequency_hz <= low_frequency_hz:
        raise ValueError(
            f"high_frequency_hz ({high_frequency_hz!r}) must be greater "
            f"than low_frequency_hz ({low_frequency_hz!r})."
        )

    nyquist = sample_rate / 2.0
    if high_frequency_hz >= nyquist:
        raise ValueError(
            f"high_frequency_hz ({high_frequency_hz!r}) must be less "
            f"than the Nyquist frequency ({nyquist!r})."
        )

    sos = butter(
        order,
        [low_frequency_hz, high_frequency_hz],
        btype="band",
        fs=sample_rate,
        output="sos",
    )
    signal_float64 = signal.astype(np.float64, copy=False)
    if len(signal_float64) <= 3 * (2 * len(sos) + 1):
        return sosfilt(sos, signal_float64)
    return sosfiltfilt(sos, signal_float64)

