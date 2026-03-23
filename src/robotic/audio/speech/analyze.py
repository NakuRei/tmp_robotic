"""LPC-based speech analysis helpers."""

from typing import Final

import numpy as np

from robotic.audio.dsp.frame import frame_signal

from .model import LpcFrameAnalysis
from .voicing import is_voiced_frame

_ENERGY_FLOOR: Final = 1e-8


def analyze_lpc_frames(  # noqa: PLR0913
    signal: np.ndarray,
    *,
    sample_rate: int,
    prediction_order: int,
    frame_size: int,
    hop_size: int,
    pre_emphasis: float,
) -> list[LpcFrameAnalysis]:
    """Analyze a mono signal into LPC frame parameters."""
    if signal.ndim != 1:
        raise ValueError(
            f"signal must be 1D, got array with ndim={signal.ndim}."
        )
    if prediction_order < 1:
        raise ValueError(
            f"prediction_order must be at least 1, got {prediction_order!r}."
        )
    if frame_size <= prediction_order:
        raise ValueError(
            f"frame_size ({frame_size!r}) must be greater than "
            f"prediction_order ({prediction_order!r})."
        )
    if not (0.0 <= pre_emphasis < 1.0):
        raise ValueError(
            f"pre_emphasis must be in [0.0, 1.0), got {pre_emphasis!r}."
        )

    window = np.hanning(frame_size).astype(np.float64)
    raw_frames = frame_signal(
        signal.astype(np.float64, copy=False),
        frame_size=frame_size,
        hop_size=hop_size,
        window=np.ones(frame_size, dtype=np.float64),
    )
    windowed_frames = frame_signal(
        signal.astype(np.float64, copy=False),
        frame_size=frame_size,
        hop_size=hop_size,
        window=window,
    )

    analyses: list[LpcFrameAnalysis] = []
    for raw_frame, windowed_frame in zip(
        raw_frames,
        windowed_frames,
        strict=True,
    ):
        emphasized_frame = _apply_pre_emphasis(
            windowed_frame,
            coefficient=pre_emphasis,
        )
        is_voiced, pitch_period = is_voiced_frame(
            raw_frame,
            sample_rate=sample_rate,
        )
        coefficients, gain = _estimate_lpc_coefficients(
            emphasized_frame,
            prediction_order=prediction_order,
        )
        analyses.append(
            LpcFrameAnalysis(
                coefficients=coefficients,
                gain=gain,
                is_voiced=is_voiced,
                pitch_period_samples=pitch_period,
            )
        )
    return analyses


def _apply_pre_emphasis(
    frame: np.ndarray,
    *,
    coefficient: float,
) -> np.ndarray:
    if coefficient == 0.0:
        return frame.astype(np.float64, copy=True)
    emphasized = frame.astype(np.float64, copy=True)
    emphasized[1:] -= coefficient * frame[:-1]
    return emphasized


def _estimate_lpc_coefficients(
    frame: np.ndarray,
    *,
    prediction_order: int,
) -> tuple[np.ndarray, float]:
    centered = frame.astype(np.float64, copy=False) - float(np.mean(frame))
    autocorrelation = np.correlate(centered, centered, mode="full")[
        len(centered) - 1 : len(centered) + prediction_order
    ]
    autocorrelation[0] += _ENERGY_FLOOR
    if autocorrelation[0] <= _ENERGY_FLOOR:
        return np.zeros(prediction_order, dtype=np.float64), 0.0

    coefficients = np.zeros(prediction_order + 1, dtype=np.float64)
    coefficients[0] = 1.0
    error = float(autocorrelation[0])

    for order_idx in range(1, prediction_order + 1):
        reflection_numerator = float(autocorrelation[order_idx])
        if order_idx > 1:
            reflection_numerator += float(
                np.dot(
                    coefficients[1:order_idx],
                    autocorrelation[order_idx - 1 : 0 : -1],
                )
            )

        reflection = -reflection_numerator / error
        previous = coefficients.copy()
        coefficients[order_idx] = reflection
        if order_idx > 1:
            coefficients[1:order_idx] = (
                previous[1:order_idx]
                + reflection * previous[order_idx - 1 : 0 : -1]
            )

        error *= max(1.0 - reflection * reflection, _ENERGY_FLOOR)

    gain = float(np.sqrt(max(error, _ENERGY_FLOOR)))
    return coefficients[1:], gain
