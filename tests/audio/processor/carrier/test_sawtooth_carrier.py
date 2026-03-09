"""Tests for :class:`~robotic.audio.processor.carrier.SawtoothCarrier`."""

import numpy as np
import pytest

from robotic.audio.processor.carrier import SawtoothCarrier

SAMPLE_RATE = 16000


class TestInit:
    """Tests for constructor validation."""

    def test_rejects_zero_frequency(self) -> None:
        with pytest.raises(ValueError, match="frequency_hz"):
            SawtoothCarrier(frequency_hz=0.0)

    def test_rejects_negative_frequency(self) -> None:
        with pytest.raises(ValueError, match="frequency_hz"):
            SawtoothCarrier(frequency_hz=-100.0)

    def test_accepts_positive_frequency(self) -> None:
        carrier = SawtoothCarrier(frequency_hz=120.0)
        assert callable(carrier)


class TestCall:
    """Tests for waveform generation."""

    def test_returns_correct_shape(self) -> None:
        carrier = SawtoothCarrier(frequency_hz=120.0)

        result = carrier(n_samples=800, sample_rate=SAMPLE_RATE)

        assert result.shape == (800,)

    def test_returns_float64(self) -> None:
        carrier = SawtoothCarrier(frequency_hz=120.0)

        result = carrier(n_samples=800, sample_rate=SAMPLE_RATE)

        assert result.dtype == np.float64

    def test_values_within_unit_range(self) -> None:
        carrier = SawtoothCarrier(frequency_hz=120.0)

        result = carrier(
            n_samples=SAMPLE_RATE,
            sample_rate=SAMPLE_RATE,
        )

        assert np.max(np.abs(result)) <= 1.0

    def test_is_not_silent(self) -> None:
        carrier = SawtoothCarrier(frequency_hz=120.0)

        result = carrier(
            n_samples=SAMPLE_RATE,
            sample_rate=SAMPLE_RATE,
        )

        assert np.max(np.abs(result)) > 0.0

    def test_different_frequencies_produce_different_output(
        self,
    ) -> None:
        r1 = SawtoothCarrier(frequency_hz=100.0)(
            n_samples=800, sample_rate=SAMPLE_RATE
        )
        r2 = SawtoothCarrier(frequency_hz=200.0)(
            n_samples=800, sample_rate=SAMPLE_RATE
        )

        assert not np.array_equal(r1, r2)
