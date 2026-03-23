"""Tests for spectral analysis helpers."""

import librosa
import numpy as np
import pytest
from scipy import signal as scipy_signal

from robotic.audio.analysis.spectral import (
    mean_spectral_flatness_db,
    spectral_flatness,
    spectral_flatness_db,
    spectral_flatness_db_from_signal,
    spectral_flatness_from_signal,
    spectrum_db,
    spectrum_db_from_signal,
    spectrum_power_from_signal,
)


class TestSpectrum:
    """Tests for spectrum helpers."""

    def test_spectrum_power_from_signal_matches_scipy_periodogram(
        self,
    ) -> None:
        rng = np.random.default_rng(0)
        signal = rng.standard_normal(4096).astype(np.float64)

        expected_freqs_hz, expected_power = scipy_signal.periodogram(
            signal,
            fs=16000,
            window="hann",
            scaling="spectrum",
        )
        actual_freqs_hz, actual_power = spectrum_power_from_signal(
            signal,
            sample_rate=16000,
        )

        np.testing.assert_allclose(
            actual_freqs_hz,
            expected_freqs_hz,
            atol=1e-12,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            actual_power,
            expected_power,
            atol=1e-12,
            rtol=1e-12,
        )

    def test_spectrum_db_matches_log_transformed_power(self) -> None:
        rng = np.random.default_rng(1)
        power_spectrum = rng.random(65, dtype=np.float64)

        expected = 10.0 * np.log10(power_spectrum)
        actual = spectrum_db(power_spectrum)

        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_spectrum_db_from_signal_matches_power_pipeline(self) -> None:
        rng = np.random.default_rng(2)
        signal = rng.standard_normal(4096).astype(np.float64)

        expected_freqs_hz, power_spectrum = spectrum_power_from_signal(
            signal,
            sample_rate=16000,
        )
        expected_db = spectrum_db(power_spectrum)
        actual_freqs_hz, actual_db = spectrum_db_from_signal(
            signal,
            sample_rate=16000,
        )

        np.testing.assert_allclose(
            actual_freqs_hz,
            expected_freqs_hz,
            atol=1e-12,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            actual_db,
            expected_db,
            atol=1e-12,
            rtol=1e-12,
        )


class TestSpectralFlatness:
    """Tests for spectral flatness helpers."""

    def test_spectral_flatness_matches_librosa_for_power_spectrogram(
        self,
    ) -> None:
        rng = np.random.default_rng(0)
        signal = rng.standard_normal(4096).astype(np.float64)
        stft = librosa.stft(
            signal,
            n_fft=256,
            hop_length=64,
            center=False,
        )
        power_spectrogram = np.abs(stft) ** 2

        expected = librosa.feature.spectral_flatness(S=power_spectrogram)[0]
        actual = spectral_flatness(power_spectrogram)

        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_spectral_flatness_from_signal_matches_librosa(
        self,
    ) -> None:
        rng = np.random.default_rng(1)
        signal = rng.standard_normal(4096).astype(np.float64)

        expected = librosa.feature.spectral_flatness(
            y=signal,
            n_fft=256,
            hop_length=64,
            center=False,
        )[0]
        actual = spectral_flatness_from_signal(
            signal,
            n_fft=256,
            hop_length=64,
            center=False,
        )

        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_spectral_flatness_db_matches_log_transformed_flatness(
        self,
    ) -> None:
        rng = np.random.default_rng(2)
        power_spectrogram = rng.random((65, 12), dtype=np.float64)

        expected = 10.0 * np.log10(spectral_flatness(power_spectrogram))
        actual = spectral_flatness_db(power_spectrogram)

        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_mean_spectral_flatness_db_is_scale_invariant(self) -> None:
        rng = np.random.default_rng(3)
        signal = rng.standard_normal(4096).astype(np.float64)

        reference = mean_spectral_flatness_db(
            signal,
            n_fft=256,
            hop_length=64,
            center=False,
        )
        scaled = mean_spectral_flatness_db(
            signal * 7.5,
            n_fft=256,
            hop_length=64,
            center=False,
        )

        assert scaled == pytest.approx(reference)

    def test_white_noise_is_flatter_than_sine_wave(self) -> None:
        sample_rate = 16000
        duration_sec = 0.5
        n_samples = int(sample_rate * duration_sec)
        time = np.arange(n_samples, dtype=np.float64) / sample_rate
        sine_signal = np.sin(2.0 * np.pi * 220.0 * time)
        rng = np.random.default_rng(4)
        noise_signal = rng.standard_normal(n_samples).astype(np.float64)

        sine_flatness = mean_spectral_flatness_db(
            sine_signal,
            n_fft=512,
            hop_length=128,
            center=False,
        )
        noise_flatness = mean_spectral_flatness_db(
            noise_signal,
            n_fft=512,
            hop_length=128,
            center=False,
        )

        assert noise_flatness > sine_flatness


class TestSpectralFlatnessValidation:
    """Validation tests for spectral flatness helpers."""

    @pytest.mark.parametrize(
        ("sample_rate", "match"),
        [
            (0, "sample_rate must be at least 1"),
            (-1, "sample_rate must be at least 1"),
        ],
    )
    def test_spectrum_power_from_signal_rejects_invalid_sample_rate(
        self,
        sample_rate: int,
        match: str,
    ) -> None:
        signal = np.ones(512, dtype=np.float64)

        with pytest.raises(ValueError, match=match):
            spectrum_power_from_signal(
                signal,
                sample_rate=sample_rate,
            )

    def test_spectrum_power_from_signal_rejects_non_mono_input(
        self,
    ) -> None:
        signal = np.ones((8, 2), dtype=np.float64)

        with pytest.raises(ValueError, match="must have dimensions in"):
            spectrum_power_from_signal(
                signal,
                sample_rate=16000,
            )

    @pytest.mark.parametrize(
        ("power_spectrum", "match"),
        [
            (
                np.array([1.0, -1.0], dtype=np.float64),
                "must not contain negatives",
            ),
            (
                np.ones((8, 2), dtype=np.float64),
                "must have dimensions in",
            ),
        ],
    )
    def test_spectrum_db_rejects_invalid_power_spectrum(
        self,
        power_spectrum: np.ndarray,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            spectrum_db(power_spectrum)

    @pytest.mark.parametrize(
        ("power_spectrogram", "match"),
        [
            (
                np.array([[1.0, -1.0]], dtype=np.float64),
                "must not contain negatives",
            ),
            (
                np.ones((8,), dtype=np.float64),
                "must have dimensions in",
            ),
        ],
    )
    def test_spectral_flatness_rejects_invalid_power_spectrogram(
        self,
        power_spectrogram: np.ndarray,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            spectral_flatness(power_spectrogram)

    @pytest.mark.parametrize(
        ("n_fft", "hop_length", "win_length", "match"),
        [
            (0, 64, None, "n_fft must be at least 1"),
            (128, 0, None, "hop_length must be at least 1"),
            (
                128,
                64,
                256,
                "win_length must be less than or equal to n_fft",
            ),
        ],
    )
    def test_spectral_flatness_from_signal_rejects_invalid_parameters(
        self,
        n_fft: int,
        hop_length: int,
        win_length: int | None,
        match: str,
    ) -> None:
        signal = np.ones(512, dtype=np.float64)

        with pytest.raises(ValueError, match=match):
            spectral_flatness_from_signal(
                signal,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
            )

    def test_spectral_flatness_from_signal_rejects_non_mono_input(
        self,
    ) -> None:
        signal = np.ones((8, 2), dtype=np.float64)

        with pytest.raises(ValueError, match="must have dimensions in"):
            spectral_flatness_from_signal(
                signal,
                n_fft=8,
                hop_length=4,
            )

    def test_spectral_flatness_db_from_signal_matches_signal_mean(
        self,
    ) -> None:
        rng = np.random.default_rng(5)
        signal = rng.standard_normal(2048).astype(np.float64)

        frame_values = spectral_flatness_db_from_signal(
            signal,
            n_fft=256,
            hop_length=64,
            center=False,
        )
        mean_value = mean_spectral_flatness_db(
            signal,
            n_fft=256,
            hop_length=64,
            center=False,
        )

        assert mean_value == pytest.approx(float(np.mean(frame_values)))
