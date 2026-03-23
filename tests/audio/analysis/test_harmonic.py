"""Tests for HNR analysis helpers."""

from __future__ import annotations

import librosa
import numpy as np
import pytest
from scipy import signal as scipy_signal

from robotic.audio.analysis.harmonic import hnr_db_from_signal, mean_hnr_db

_EPSILON = np.finfo(np.float64).eps


def _legacy_hnr_db_from_signal(
    signal: np.ndarray,
    *,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    pitch_frequency_range_hz: tuple[float, float] = (80.0, 400.0),
) -> np.ndarray:
    frames = librosa.util.frame(
        signal,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    window = np.hanning(frame_length)[:, np.newaxis]
    centered_frames = (frames - np.mean(frames, axis=0, keepdims=True)) * window

    f0_min_hz, f0_max_hz = pitch_frequency_range_hz
    min_lag = max(1, int(sample_rate / f0_max_hz))
    max_lag = min(frame_length - 1, int(sample_rate / f0_min_hz))
    if min_lag >= max_lag:
        return np.full(0, np.nan, dtype=np.float64)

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

    return np.asarray(hnr_values_db, dtype=np.float64)


class TestHnr:
    """Tests for HNR helpers."""

    def test_hnr_db_from_signal_matches_legacy_implementation(self) -> None:
        rng = np.random.default_rng(0)
        signal = rng.standard_normal(4096).astype(np.float64)

        expected = _legacy_hnr_db_from_signal(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )
        actual = hnr_db_from_signal(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )

        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_mean_hnr_db_is_scale_invariant(self) -> None:
        rng = np.random.default_rng(1)
        signal = rng.standard_normal(4096).astype(np.float64)

        reference = mean_hnr_db(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )
        scaled = mean_hnr_db(
            signal * 7.5,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )

        assert scaled == pytest.approx(reference)

    def test_periodic_signal_has_higher_hnr_than_noise(self) -> None:
        sample_rate = 16000
        duration_sec = 0.5
        n_samples = int(sample_rate * duration_sec)
        time = np.arange(n_samples, dtype=np.float64) / sample_rate
        periodic_signal = np.sin(2.0 * np.pi * 220.0 * time)
        rng = np.random.default_rng(2)
        noise_signal = rng.standard_normal(n_samples).astype(np.float64)

        periodic_hnr = mean_hnr_db(
            periodic_signal,
            sample_rate=sample_rate,
            frame_length=512,
            hop_length=128,
        )
        noise_hnr = mean_hnr_db(
            noise_signal,
            sample_rate=sample_rate,
            frame_length=512,
            hop_length=128,
        )

        assert periodic_hnr > noise_hnr

    def test_mean_hnr_db_matches_per_frame_mean(self) -> None:
        rng = np.random.default_rng(3)
        signal = rng.standard_normal(2048).astype(np.float64)

        frame_values = hnr_db_from_signal(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )
        mean_value = mean_hnr_db(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )

        assert mean_value == pytest.approx(float(np.mean(frame_values)))

    def test_mean_hnr_db_returns_nan_when_lag_search_is_invalid(self) -> None:
        signal = np.ones(64, dtype=np.float64)

        value = mean_hnr_db(
            signal,
            sample_rate=16000,
            frame_length=32,
            hop_length=8,
        )

        assert np.isnan(value)


class TestHnrValidation:
    """Validation tests for HNR helpers."""

    @pytest.mark.parametrize(
        ("sample_rate", "frame_length", "hop_length", "match"),
        [
            (0, 128, 64, "sample_rate must be at least 1"),
            (16000, 0, 64, "frame_length must be at least 1"),
            (16000, 128, 0, "hop_length must be at least 1"),
        ],
    )
    def test_hnr_db_from_signal_rejects_invalid_parameters(
        self,
        sample_rate: int,
        frame_length: int,
        hop_length: int,
        match: str,
    ) -> None:
        signal = np.ones(512, dtype=np.float64)

        with pytest.raises(ValueError, match=match):
            hnr_db_from_signal(
                signal,
                sample_rate=sample_rate,
                frame_length=frame_length,
                hop_length=hop_length,
            )

    def test_hnr_db_from_signal_rejects_short_signal(self) -> None:
        signal = np.ones(32, dtype=np.float64)

        with pytest.raises(
            ValueError,
            match="signal must contain at least frame_length samples",
        ):
            hnr_db_from_signal(
                signal,
                sample_rate=16000,
                frame_length=64,
                hop_length=16,
            )

    @pytest.mark.parametrize(
        ("pitch_frequency_range_hz", "match"),
        [
            ((0.0, 400.0), "lower bound must be positive"),
            ((400.0, 80.0), "upper bound must be greater than lower bound"),
        ],
    )
    def test_hnr_db_from_signal_rejects_invalid_pitch_range(
        self,
        pitch_frequency_range_hz: tuple[float, float],
        match: str,
    ) -> None:
        signal = np.ones(512, dtype=np.float64)

        with pytest.raises(ValueError, match=match):
            hnr_db_from_signal(
                signal,
                sample_rate=16000,
                frame_length=128,
                hop_length=64,
                pitch_frequency_range_hz=pitch_frequency_range_hz,
            )

    def test_hnr_db_from_signal_rejects_non_mono_input(self) -> None:
        signal = np.ones((8, 2), dtype=np.float64)

        with pytest.raises(ValueError, match="must have dimensions in"):
            hnr_db_from_signal(
                signal,
                sample_rate=16000,
                frame_length=8,
                hop_length=4,
            )
