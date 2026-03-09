"""Tests for :class:`~robotic.audio.processor.ring_modulator.RingModulator`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.ring_modulator import RingModulator

SAMPLE_RATE = 16000


def _make_audio(
    duration_sec: float = 0.1,
    freq_hz: float = 440.0,
    n_channels: int = 1,
) -> AudioContainer:
    """Create a sine-wave AudioContainer."""
    n_samples = int(SAMPLE_RATE * duration_sec)
    t = np.arange(n_samples) / SAMPLE_RATE
    mono = np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    signal = np.column_stack([mono] * n_channels)
    return AudioContainer(
        signal=signal,
        sample_rate=SAMPLE_RATE,
    )


class TestInit:
    """Tests for constructor validation."""

    def test_rejects_zero_carrier_frequency(self) -> None:
        with pytest.raises(ValueError, match="carrier_frequency_hz"):
            RingModulator(carrier_frequency_hz=0.0)

    def test_rejects_negative_carrier_frequency(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="carrier_frequency_hz"):
            RingModulator(carrier_frequency_hz=-100.0)

    def test_rejects_mix_below_zero(self) -> None:
        with pytest.raises(ValueError, match="mix"):
            RingModulator(carrier_frequency_hz=200.0, mix=-0.1)

    def test_rejects_mix_above_one(self) -> None:
        with pytest.raises(ValueError, match="mix"):
            RingModulator(carrier_frequency_hz=200.0, mix=1.1)

    def test_accepts_valid_parameters(self) -> None:
        processor = RingModulator(carrier_frequency_hz=200.0, mix=0.5)
        assert processor.name == "RingModulator"


class TestProcess:
    """Tests for :meth:`RingModulator.process`."""

    def test_preserves_shape(self) -> None:
        audio = _make_audio()
        processor = RingModulator(carrier_frequency_hz=200.0)

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape

    def test_preserves_sample_rate(self) -> None:
        audio = _make_audio()
        processor = RingModulator(carrier_frequency_hz=200.0)

        result = processor.process(audio)

        assert result.sample_rate == audio.sample_rate

    def test_preserves_dtype(self) -> None:
        audio = _make_audio()
        processor = RingModulator(carrier_frequency_hz=200.0)

        result = processor.process(audio)

        assert result.signal.dtype == audio.signal.dtype

    def test_signal_differs_from_original(self) -> None:
        audio = _make_audio()
        processor = RingModulator(carrier_frequency_hz=200.0)

        result = processor.process(audio)

        assert not np.array_equal(result.signal, audio.signal)

    def test_mix_zero_returns_original(self) -> None:
        audio = _make_audio()
        processor = RingModulator(carrier_frequency_hz=200.0, mix=0.0)

        result = processor.process(audio)

        np.testing.assert_allclose(
            result.signal,
            audio.signal,
            atol=1e-7,
        )

    def test_mix_one_is_fully_modulated(self) -> None:
        """With mix=1.0, output equals signal * carrier."""
        audio = _make_audio()
        n_samples = audio.n_samples
        t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
        carrier = np.sin(2.0 * np.pi * 200.0 * t).astype(np.float32)
        expected = audio.signal * carrier[:, np.newaxis]

        processor = RingModulator(carrier_frequency_hz=200.0, mix=1.0)
        result = processor.process(audio)

        np.testing.assert_allclose(
            result.signal,
            expected,
            atol=1e-7,
        )

    def test_mix_half_blends_correctly(self) -> None:
        audio = _make_audio()
        n_samples = audio.n_samples
        t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
        carrier = np.sin(2.0 * np.pi * 200.0 * t).astype(np.float32)
        modulated = audio.signal * carrier[:, np.newaxis]
        expected = 0.5 * modulated + 0.5 * audio.signal

        processor = RingModulator(carrier_frequency_hz=200.0, mix=0.5)
        result = processor.process(audio)

        np.testing.assert_allclose(
            result.signal,
            expected,
            atol=1e-6,
        )

    def test_output_bounded_by_input_amplitude(self) -> None:
        """Ring modulation should not amplify beyond the original peak."""
        audio = _make_audio()
        processor = RingModulator(carrier_frequency_hz=200.0, mix=1.0)

        result = processor.process(audio)

        assert (
            np.max(np.abs(result.signal)) <= np.max(np.abs(audio.signal)) + 1e-7
        )

    def test_stereo_audio(self) -> None:
        audio = _make_audio(n_channels=2)
        processor = RingModulator(carrier_frequency_hz=200.0)

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape

    def test_silence_remains_silent(self) -> None:
        """Ring modulating silence should produce silence."""
        n_samples = int(SAMPLE_RATE * 0.1)
        signal = np.zeros((n_samples, 1), dtype=np.float32)
        audio = AudioContainer(signal=signal, sample_rate=SAMPLE_RATE)
        processor = RingModulator(carrier_frequency_hz=200.0)

        result = processor.process(audio)

        np.testing.assert_array_equal(
            result.signal,
            np.zeros_like(signal),
        )
