"""Harmonic-structure analysis helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import librosa
import numpy as np
from scipy import signal as scipy_signal

from robotic.audio.validate import validate_floating_array

if TYPE_CHECKING:
    from robotic.audio.types import Floating1dNpArray

_EPSILON: Final = np.finfo(np.float64).eps


def hnr_db_from_signal(
    signal: np.ndarray,
    *,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    pitch_frequency_range_hz: tuple[float, float] = (80.0, 400.0),
) -> Floating1dNpArray:
    """Estimate per-frame HNR in dB with an autocorrelation proxy.

    Parameters
    ----------
    signal : np.ndarray
        Mono signal to analyze.
    sample_rate : int
        Signal sample rate in Hz.
    frame_length : int
        Number of samples in each analysis frame.
    hop_length : int
        Number of samples between consecutive frames.
    pitch_frequency_range_hz : tuple[float, float], optional
        Inclusive pitch-search range as ``(minimum_hz, maximum_hz)``.

    Returns
    -------
    np.ndarray
        Per-frame HNR values in dB.
    """
    mono_signal = _validate_mono_signal(signal)
    _validate_sample_rate(sample_rate)
    _validate_frame_parameters(
        frame_length=frame_length,
        hop_length=hop_length,
        signal_length=len(mono_signal),
    )
    f0_min_hz, f0_max_hz = _validate_pitch_frequency_range_hz(
        pitch_frequency_range_hz
    )

    framed_signal = librosa.util.frame(
        mono_signal,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    window = np.hanning(frame_length)[:, np.newaxis]
    centered_frames = (
        framed_signal - np.mean(framed_signal, axis=0, keepdims=True)
    ) * window

    min_lag = max(1, int(sample_rate / f0_max_hz))
    max_lag = min(frame_length - 1, int(sample_rate / f0_min_hz))
    if min_lag >= max_lag:
        return cast("Floating1dNpArray", np.full(0, np.nan, dtype=np.float64))

    hnr_values_db: list[float] = []
    for frame in centered_frames.T:
        autocorrelation = scipy_signal.correlate(frame, frame, mode="full")
        positive_lags = autocorrelation[frame_length - 1 :]
        zero_lag = positive_lags[0]
        if zero_lag <= _EPSILON:
            continue

        harmonic_ratio = np.max(positive_lags[min_lag : max_lag + 1]) / zero_lag
        clipped_ratio = float(np.clip(harmonic_ratio, _EPSILON, 1.0 - _EPSILON))
        hnr_values_db.append(
            10.0 * np.log10(clipped_ratio / (1.0 - clipped_ratio))
        )

    return cast(
        "Floating1dNpArray",
        np.asarray(hnr_values_db, dtype=np.float64),
    )


def mean_hnr_db(
    signal: np.ndarray,
    *,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    pitch_frequency_range_hz: tuple[float, float] = (80.0, 400.0),
) -> float:
    """Estimate the mean HNR in dB for a mono signal."""
    hnr_values_db = hnr_db_from_signal(
        signal,
        sample_rate=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        pitch_frequency_range_hz=pitch_frequency_range_hz,
    )
    if hnr_values_db.size == 0:
        return float("nan")
    return float(np.mean(hnr_values_db))


def _validate_mono_signal(signal: np.ndarray) -> np.ndarray:
    validate_floating_array(
        signal,
        name="signal",
        allow_dimensions=(1,),
        allow_finite=False,
        allow_nan=False,
        allow_empty=False,
    )
    return signal.astype(np.float64, copy=False)


def _validate_sample_rate(sample_rate: int) -> None:
    if sample_rate < 1:
        raise ValueError(
            f"sample_rate must be at least 1, got {sample_rate!r}."
        )


def _validate_frame_parameters(
    *,
    frame_length: int,
    hop_length: int,
    signal_length: int,
) -> None:
    if frame_length < 1:
        raise ValueError(
            f"frame_length must be at least 1, got {frame_length!r}."
        )
    if hop_length < 1:
        raise ValueError(
            f"hop_length must be at least 1, got {hop_length!r}."
        )
    if signal_length < frame_length:
        raise ValueError(
            "signal must contain at least frame_length samples, "
            f"got signal_length={signal_length!r}, "
            f"frame_length={frame_length!r}."
        )


def _validate_pitch_frequency_range_hz(
    pitch_frequency_range_hz: tuple[float, float],
) -> tuple[float, float]:
    f0_min_hz, f0_max_hz = pitch_frequency_range_hz
    if f0_min_hz <= 0.0:
        raise ValueError(
            "pitch_frequency_range_hz lower bound must be positive, "
            f"got {f0_min_hz!r}."
        )
    if f0_max_hz <= f0_min_hz:
        raise ValueError(
            "pitch_frequency_range_hz upper bound must be greater than "
            f"lower bound, got {pitch_frequency_range_hz!r}."
        )
    return f0_min_hz, f0_max_hz
