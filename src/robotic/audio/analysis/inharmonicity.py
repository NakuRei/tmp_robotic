"""Inharmonicity analysis helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, cast

import librosa
import numpy as np

from robotic.audio.validate import validate_floating_array

if TYPE_CHECKING:
    from robotic.audio.types import Floating1dNpArray

_EPSILON: Final = np.finfo(np.float64).eps
_MIN_SPECTRUM_BINS: Final = 2


@dataclass(frozen=True)
class InharmonicityConfig:
    """Configuration for inharmonicity analysis."""

    pitch_frequency_range_hz: tuple[float, float] = (80.0, 400.0)
    max_harmonics: int = 8
    harmonic_tolerance_ratio: float = 0.04

    def __post_init__(self) -> None:
        """Validate configuration values."""
        _validate_pitch_frequency_range_hz(self.pitch_frequency_range_hz)
        _validate_max_harmonics(self.max_harmonics)
        _validate_harmonic_tolerance_ratio(self.harmonic_tolerance_ratio)


def inharmonicity_from_signal(
    signal: np.ndarray,
    *,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    analysis_config: InharmonicityConfig | None = None,
) -> Floating1dNpArray:
    """Estimate per-frame inharmonicity from a mono signal.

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
    analysis_config : InharmonicityConfig | None, optional
        Optional inharmonicity-analysis settings. When omitted, the
        defaults match the previous example-local implementation.

    Returns
    -------
    np.ndarray
        Per-frame inharmonicity values.
    """
    mono_signal = _validate_mono_signal(signal)
    _validate_sample_rate(sample_rate)
    _validate_frame_parameters(
        frame_length=frame_length,
        hop_length=hop_length,
        signal_length=len(mono_signal),
    )
    config = (
        InharmonicityConfig() if analysis_config is None else analysis_config
    )
    f0_min_hz, f0_max_hz = config.pitch_frequency_range_hz

    magnitude = np.abs(
        librosa.stft(
            mono_signal,
            n_fft=frame_length,
            hop_length=hop_length,
            win_length=frame_length,
            window="hann",
            center=False,
        )
    )
    fundamental_frequencies_hz = librosa.yin(
        mono_signal,
        fmin=f0_min_hz,
        fmax=f0_max_hz,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        center=False,
    )
    frequencies_hz = librosa.fft_frequencies(
        sr=sample_rate,
        n_fft=frame_length,
    )
    frequency_resolution_hz = (
        frequencies_hz[1] - frequencies_hz[0]
        if frequencies_hz.size >= _MIN_SPECTRUM_BINS
        else 0.0
    )

    inharmonicity_values: list[float] = []
    n_frames = min(magnitude.shape[1], fundamental_frequencies_hz.shape[0])
    for frame_index in range(n_frames):
        fundamental_hz = float(fundamental_frequencies_hz[frame_index])
        if not np.isfinite(fundamental_hz) or fundamental_hz <= 0.0:
            continue

        frame_power = magnitude[:, frame_index] ** 2
        harmonic_frequencies_hz = fundamental_hz * np.arange(
            1,
            config.max_harmonics + 1,
            dtype=np.float64,
        )
        harmonic_frequencies_hz = harmonic_frequencies_hz[
            harmonic_frequencies_hz <= frequencies_hz[-1]
        ]
        if harmonic_frequencies_hz.size == 0:
            continue

        analysis_mask = (frequencies_hz >= fundamental_hz) & (
            frequencies_hz <= harmonic_frequencies_hz[-1]
        )
        if not np.any(analysis_mask):
            continue

        harmonic_mask = np.zeros_like(frequencies_hz, dtype=bool)
        for harmonic_hz in harmonic_frequencies_hz:
            tolerance_hz = max(
                1.5 * frequency_resolution_hz,
                config.harmonic_tolerance_ratio * harmonic_hz,
            )
            harmonic_mask |= (
                np.abs(frequencies_hz - harmonic_hz) <= tolerance_hz
            )

        total_energy = float(np.sum(frame_power[analysis_mask]))
        harmonic_energy = float(
            np.sum(frame_power[analysis_mask & harmonic_mask])
        )
        if total_energy <= _EPSILON:
            continue

        inharmonicity_values.append(
            (total_energy - harmonic_energy) / total_energy
        )

    return cast(
        "Floating1dNpArray",
        np.asarray(inharmonicity_values, dtype=np.float64),
    )


def mean_inharmonicity(
    signal: np.ndarray,
    *,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    analysis_config: InharmonicityConfig | None = None,
) -> float:
    """Estimate the mean inharmonicity for a mono signal."""
    inharmonicity_values = inharmonicity_from_signal(
        signal,
        sample_rate=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
        analysis_config=analysis_config,
    )
    if inharmonicity_values.size == 0:
        return float("nan")
    return float(np.mean(inharmonicity_values))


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


def _validate_max_harmonics(max_harmonics: int) -> None:
    if max_harmonics < 1:
        raise ValueError(
            f"max_harmonics must be at least 1, got {max_harmonics!r}."
        )


def _validate_harmonic_tolerance_ratio(
    harmonic_tolerance_ratio: float,
) -> None:
    if harmonic_tolerance_ratio <= 0.0:
        raise ValueError(
            "harmonic_tolerance_ratio must be positive, "
            f"got {harmonic_tolerance_ratio!r}."
        )
