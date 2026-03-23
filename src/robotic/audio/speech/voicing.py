"""Voiced/unvoiced and pitch-estimation helpers."""

import numpy as np

_MIN_ENERGY = 1e-8


def estimate_pitch_period_samples(
    frame: np.ndarray,
    *,
    sample_rate: int,
    min_frequency_hz: float = 70.0,
    max_frequency_hz: float = 350.0,
) -> int | None:
    """Estimate the dominant pitch period of a frame."""
    if frame.ndim != 1:
        raise ValueError(
            f"frame must be 1D, got array with ndim={frame.ndim}."
        )
    if min_frequency_hz <= 0.0:
        raise ValueError(
            "min_frequency_hz must be positive, "
            f"got {min_frequency_hz!r}."
        )
    if max_frequency_hz <= min_frequency_hz:
        raise ValueError(
            f"max_frequency_hz ({max_frequency_hz!r}) must be greater "
            f"than min_frequency_hz ({min_frequency_hz!r})."
        )

    centered = frame.astype(np.float64, copy=False) - float(np.mean(frame))
    energy = float(np.dot(centered, centered))
    if energy <= _MIN_ENERGY:
        return None

    min_lag = max(1, int(sample_rate / max_frequency_hz))
    max_lag = min(len(centered) - 1, int(sample_rate / min_frequency_hz))
    if min_lag > max_lag:
        return None

    autocorrelation = np.correlate(centered, centered, mode="full")[
        len(centered) - 1 :
    ]
    search_region = autocorrelation[min_lag : max_lag + 1]
    if len(search_region) == 0:
        return None
    peak_index = int(np.argmax(search_region))
    return min_lag + peak_index


def is_voiced_frame(
    frame: np.ndarray,
    *,
    sample_rate: int,
    min_frequency_hz: float = 70.0,
    max_frequency_hz: float = 350.0,
    min_peak_ratio: float = 0.3,
) -> tuple[bool, int | None]:
    """Return whether a frame is voiced and its pitch period."""
    if frame.ndim != 1:
        raise ValueError(
            f"frame must be 1D, got array with ndim={frame.ndim}."
        )
    if not (0.0 < min_peak_ratio < 1.0):
        raise ValueError(
            f"min_peak_ratio must be in (0.0, 1.0), got {min_peak_ratio!r}."
        )

    centered = frame.astype(np.float64, copy=False) - float(np.mean(frame))
    energy = float(np.dot(centered, centered))
    if energy <= _MIN_ENERGY:
        return False, None

    pitch_period = estimate_pitch_period_samples(
        centered,
        sample_rate=sample_rate,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
    )
    if pitch_period is None:
        return False, None

    autocorrelation = np.correlate(centered, centered, mode="full")[
        len(centered) - 1 :
    ]
    peak_ratio = float(autocorrelation[pitch_period] / autocorrelation[0])
    if peak_ratio < min_peak_ratio:
        return False, None
    return True, pitch_period

