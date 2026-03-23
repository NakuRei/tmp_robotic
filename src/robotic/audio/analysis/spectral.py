"""Spectral analysis helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import librosa
import numpy as np
from scipy import signal as scipy_signal

from robotic.audio.validate import validate_floating_array

if TYPE_CHECKING:
    from robotic.audio.types import Floating1dNpArray

_POWER_FLOOR: Final = 1.0e-10
_DB_FLOOR: Final = np.finfo(np.float64).eps


def spectrum_power_from_signal(
    signal: np.ndarray,
    *,
    sample_rate: int,
) -> tuple[Floating1dNpArray, Floating1dNpArray]:
    """Compute the one-sided power spectrum from a mono signal."""
    mono_signal = _validate_mono_signal(signal)
    _validate_sample_rate(sample_rate)

    frequencies_hz, spectrum_power = scipy_signal.periodogram(
        mono_signal,
        fs=sample_rate,
        window="hann",
        scaling="spectrum",
    )
    return (
        cast(
            "Floating1dNpArray",
            frequencies_hz.astype(np.float64, copy=False),
        ),
        cast(
            "Floating1dNpArray",
            spectrum_power.astype(np.float64, copy=False),
        ),
    )


def spectrum_db(
    spectrum_power: np.ndarray,
    *,
    epsilon: float = _DB_FLOOR,
) -> Floating1dNpArray:
    """Convert a non-negative power spectrum to dB."""
    _validate_spectrum_power(spectrum_power)
    _validate_epsilon(epsilon)
    return cast(
        "Floating1dNpArray",
        (10.0 * np.log10(np.maximum(spectrum_power, epsilon))).astype(
            np.float64,
            copy=False,
        ),
    )


def spectrum_db_from_signal(
    signal: np.ndarray,
    *,
    sample_rate: int,
    epsilon: float = _DB_FLOOR,
) -> tuple[Floating1dNpArray, Floating1dNpArray]:
    """Compute the one-sided power spectrum in dB from a mono signal."""
    frequencies_hz, power_spectrum = spectrum_power_from_signal(
        signal,
        sample_rate=sample_rate,
    )
    return frequencies_hz, spectrum_db(power_spectrum, epsilon=epsilon)


def spectral_flatness(
    spectrogram: np.ndarray,
    *,
    power: float = 2.0,
    epsilon: float = _POWER_FLOOR,
) -> Floating1dNpArray:
    """Compute per-frame spectral flatness from a non-negative spectrogram.

    Parameters
    ----------
    spectrogram : np.ndarray
        Spectrogram with shape ``(n_frequency_bins, n_frames)``.
    power : float, optional
        Exponent applied to ``spectrogram`` before measuring flatness.
    epsilon : float, optional
        Positive floor applied before logarithms and division.

    Returns
    -------
    np.ndarray
        Spectral flatness for each frame with shape ``(n_frames,)``.
    """
    _validate_spectrogram(spectrogram)
    _validate_power(power)
    _validate_epsilon(epsilon)

    powered_spectrogram = np.maximum(
        spectrogram.astype(np.float64, copy=False),
        0.0,
    ) ** power
    clipped_power = np.maximum(
        powered_spectrogram,
        epsilon,
    )
    geometric_mean = np.exp(np.mean(np.log(clipped_power), axis=0))
    arithmetic_mean = np.mean(clipped_power, axis=0)
    flatness = geometric_mean / arithmetic_mean
    return cast(
        "Floating1dNpArray",
        flatness.astype(np.float64, copy=False),
    )


def spectral_flatness_db(
    spectrogram: np.ndarray,
    *,
    power: float = 2.0,
    epsilon: float = _POWER_FLOOR,
) -> Floating1dNpArray:
    """Compute per-frame spectral flatness in dB."""
    flatness = spectral_flatness(
        spectrogram,
        power=power,
        epsilon=epsilon,
    )
    return cast(
        "Floating1dNpArray",
        (10.0 * np.log10(np.maximum(flatness, _DB_FLOOR))).astype(
            np.float64,
            copy=False,
        ),
    )


def spectral_flatness_from_signal(
    signal: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    center: bool = True,
) -> Floating1dNpArray:
    """Compute per-frame spectral flatness from a mono signal."""
    mono_signal = _validate_mono_signal(signal)
    _validate_stft_parameters(
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
    )

    stft = librosa.stft(
        mono_signal,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=center,
    )
    magnitude_spectrogram = np.abs(stft)
    return spectral_flatness(
        magnitude_spectrogram,
        power=2.0,
        epsilon=_POWER_FLOOR,
    )


def spectral_flatness_db_from_signal(
    signal: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    center: bool = True,
) -> Floating1dNpArray:
    """Compute per-frame spectral flatness in dB from a mono signal."""
    flatness = spectral_flatness_from_signal(
        signal,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        center=center,
    )
    return cast(
        "Floating1dNpArray",
        (10.0 * np.log10(np.maximum(flatness, _DB_FLOOR))).astype(
            np.float64,
            copy=False,
        ),
    )


def mean_spectral_flatness_db(
    signal: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    center: bool = True,
) -> float:
    """Compute the mean spectral flatness in dB for a mono signal."""
    flatness_db = spectral_flatness_db_from_signal(
        signal,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        center=center,
    )
    return float(np.mean(flatness_db))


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


def _validate_spectrum_power(spectrum_power: np.ndarray) -> None:
    validate_floating_array(
        spectrum_power,
        name="spectrum_power",
        allow_dimensions=(1,),
        allow_finite=False,
        allow_nan=False,
        allow_empty=False,
    )
    if np.any(spectrum_power < 0.0):
        raise ValueError("spectrum_power must not contain negatives.")


def _validate_spectrogram(spectrogram: np.ndarray) -> None:
    validate_floating_array(
        spectrogram,
        name="spectrogram",
        allow_dimensions=(2,),
        allow_finite=False,
        allow_nan=False,
        allow_empty=False,
    )
    if np.any(spectrogram < 0.0):
        raise ValueError("spectrogram must not contain negatives.")


def _validate_stft_parameters(
    *,
    n_fft: int,
    hop_length: int,
    win_length: int | None,
) -> None:
    if n_fft < 1:
        raise ValueError(f"n_fft must be at least 1, got {n_fft!r}.")
    if hop_length < 1:
        raise ValueError(
            f"hop_length must be at least 1, got {hop_length!r}."
        )
    if win_length is not None and win_length < 1:
        raise ValueError(
            f"win_length must be at least 1, got {win_length!r}."
        )
    if win_length is not None and win_length > n_fft:
        raise ValueError(
            "win_length must be less than or equal to n_fft, "
            f"got win_length={win_length!r}, n_fft={n_fft!r}."
        )


def _validate_epsilon(epsilon: float) -> None:
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be positive, got {epsilon!r}.")


def _validate_power(power: float) -> None:
    if power <= 0.0:
        raise ValueError(f"power must be positive, got {power!r}.")
