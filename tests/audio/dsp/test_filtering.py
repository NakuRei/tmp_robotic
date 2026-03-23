"""Tests for band-limiting helpers."""

import numpy as np
import pytest
from scipy.signal import periodogram

from robotic.audio.dsp.filtering import apply_band_limit

SAMPLE_RATE = 16000


class TestApplyBandLimit:
    """Tests for :func:`apply_band_limit`."""

    def test_apply_band_limit_rejects_invalid_band_edges(self) -> None:
        signal = np.ones(64, dtype=np.float64)

        with pytest.raises(ValueError, match="low_frequency_hz"):
            apply_band_limit(
                signal,
                sample_rate=SAMPLE_RATE,
                low_frequency_hz=0.0,
                high_frequency_hz=3400.0,
                order=4,
            )

        with pytest.raises(ValueError, match="greater than"):
            apply_band_limit(
                signal,
                sample_rate=SAMPLE_RATE,
                low_frequency_hz=3400.0,
                high_frequency_hz=3400.0,
                order=4,
            )

    def test_apply_band_limit_attenuates_out_of_band_energy(self) -> None:
        duration_sec = 0.25
        n_samples = int(SAMPLE_RATE * duration_sec)
        time = np.arange(n_samples) / SAMPLE_RATE
        in_band = np.sin(2 * np.pi * 1000.0 * time)
        out_of_band = 0.5 * np.sin(2 * np.pi * 6000.0 * time)
        signal = (in_band + out_of_band).astype(np.float64)

        filtered = apply_band_limit(
            signal,
            sample_rate=SAMPLE_RATE,
            low_frequency_hz=300.0,
            high_frequency_hz=3400.0,
            order=4,
        )

        frequencies, power = periodogram(filtered, fs=SAMPLE_RATE)
        in_band_mask = (frequencies >= 900.0) & (frequencies <= 1100.0)
        out_of_band_mask = (frequencies >= 5800.0) & (
            frequencies <= 6200.0
        )
        in_band_energy = float(power[in_band_mask].sum())
        out_of_band_energy = float(power[out_of_band_mask].sum())

        assert in_band_energy > out_of_band_energy * 20.0
