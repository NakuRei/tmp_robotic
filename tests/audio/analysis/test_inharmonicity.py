"""Tests for inharmonicity analysis helpers."""

from __future__ import annotations

import librosa
import numpy as np
import pytest

from robotic.audio.analysis.inharmonicity import (
    InharmonicityConfig,
    inharmonicity_from_signal,
    mean_inharmonicity,
)

_EPSILON = np.finfo(np.float64).eps
_MIN_SPECTRUM_BINS = 2


def _legacy_inharmonicity_from_signal(
    signal: np.ndarray,
    *,
    sample_rate: int,
    frame_length: int,
    hop_length: int,
    analysis_config: InharmonicityConfig | None = None,
) -> np.ndarray:
    config = (
        InharmonicityConfig() if analysis_config is None else analysis_config
    )
    magnitude = np.abs(
        librosa.stft(
            signal,
            n_fft=frame_length,
            hop_length=hop_length,
            win_length=frame_length,
            window="hann",
            center=False,
        )
    )
    f0_min_hz, f0_max_hz = config.pitch_frequency_range_hz
    fundamental_frequencies_hz = librosa.yin(
        signal,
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

    return np.asarray(inharmonicity_values, dtype=np.float64)


class TestInharmonicity:
    """Tests for inharmonicity helpers."""

    def test_inharmonicity_from_signal_matches_legacy_implementation(
        self,
    ) -> None:
        rng = np.random.default_rng(0)
        signal = rng.standard_normal(4096).astype(np.float64)

        expected = _legacy_inharmonicity_from_signal(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )
        actual = inharmonicity_from_signal(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )

        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_mean_inharmonicity_is_scale_invariant(self) -> None:
        rng = np.random.default_rng(1)
        signal = rng.standard_normal(4096).astype(np.float64)

        reference = mean_inharmonicity(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )
        scaled = mean_inharmonicity(
            signal * 7.5,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )

        assert scaled == pytest.approx(reference)

    def test_harmonic_signal_has_lower_inharmonicity_than_noise(self) -> None:
        sample_rate = 16000
        duration_sec = 0.5
        n_samples = int(sample_rate * duration_sec)
        time = np.arange(n_samples, dtype=np.float64) / sample_rate
        harmonic_signal = (
            np.sin(2.0 * np.pi * 220.0 * time)
            + 0.2 * np.sin(2.0 * np.pi * 440.0 * time)
        )
        rng = np.random.default_rng(2)
        noise_signal = rng.standard_normal(n_samples).astype(np.float64)

        harmonic_value = mean_inharmonicity(
            harmonic_signal,
            sample_rate=sample_rate,
            frame_length=512,
            hop_length=128,
        )
        noise_value = mean_inharmonicity(
            noise_signal,
            sample_rate=sample_rate,
            frame_length=512,
            hop_length=128,
        )

        assert harmonic_value < noise_value

    def test_mean_inharmonicity_matches_per_frame_mean(self) -> None:
        rng = np.random.default_rng(3)
        signal = rng.standard_normal(2048).astype(np.float64)

        frame_values = inharmonicity_from_signal(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )
        mean_value = mean_inharmonicity(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )

        assert mean_value == pytest.approx(float(np.mean(frame_values)))

    def test_mean_inharmonicity_returns_nan_when_no_frames_are_usable(
        self,
    ) -> None:
        signal = np.zeros(512, dtype=np.float64)

        value = mean_inharmonicity(
            signal,
            sample_rate=16000,
            frame_length=256,
            hop_length=64,
        )

        assert np.isnan(value)


class TestInharmonicityValidation:
    """Validation tests for inharmonicity helpers."""

    @pytest.mark.parametrize(
        ("sample_rate", "frame_length", "hop_length", "match"),
        [
            (0, 128, 64, "sample_rate must be at least 1"),
            (16000, 0, 64, "frame_length must be at least 1"),
            (16000, 128, 0, "hop_length must be at least 1"),
        ],
    )
    def test_inharmonicity_from_signal_rejects_invalid_parameters(
        self,
        sample_rate: int,
        frame_length: int,
        hop_length: int,
        match: str,
    ) -> None:
        signal = np.ones(512, dtype=np.float64)

        with pytest.raises(ValueError, match=match):
            inharmonicity_from_signal(
                signal,
                sample_rate=sample_rate,
                frame_length=frame_length,
                hop_length=hop_length,
            )

    def test_inharmonicity_from_signal_rejects_short_signal(self) -> None:
        signal = np.ones(32, dtype=np.float64)

        with pytest.raises(
            ValueError,
            match="signal must contain at least frame_length samples",
        ):
            inharmonicity_from_signal(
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
    def test_inharmonicity_config_rejects_invalid_pitch_range(
        self,
        pitch_frequency_range_hz: tuple[float, float],
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            InharmonicityConfig(
                pitch_frequency_range_hz=pitch_frequency_range_hz,
            )

    def test_inharmonicity_from_signal_rejects_non_mono_input(self) -> None:
        signal = np.ones((8, 2), dtype=np.float64)

        with pytest.raises(ValueError, match="must have dimensions in"):
            inharmonicity_from_signal(
                signal,
                sample_rate=16000,
                frame_length=8,
                hop_length=4,
            )

    def test_inharmonicity_config_rejects_invalid_max_harmonics(self) -> None:
        with pytest.raises(
            ValueError,
            match="max_harmonics must be at least 1",
        ):
            InharmonicityConfig(max_harmonics=0)

    def test_inharmonicity_config_rejects_invalid_tolerance_ratio(
        self,
    ) -> None:
        with pytest.raises(
            ValueError,
            match="harmonic_tolerance_ratio must be positive",
        ):
            InharmonicityConfig(harmonic_tolerance_ratio=0.0)
