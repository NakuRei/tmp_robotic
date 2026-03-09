"""Tests for :class:`~robotic.audio.processor.vocoder.ChannelVocoder`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.carrier import (
    SawtoothCarrier,
    SineCarrier,
)
from robotic.audio.processor.vocoder import ChannelVocoder

SAMPLE_RATE = 16000
_BELOW_NYQUIST: tuple[float, float] = (80.0, 7000.0)
_SAWTOOTH_120 = SawtoothCarrier(frequency_hz=120.0)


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

    def test_rejects_n_bands_below_one(self) -> None:
        with pytest.raises(ValueError, match="n_bands"):
            ChannelVocoder(_SAWTOOTH_120, n_bands=0)

    def test_rejects_non_positive_lower_frequency(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="lower bound"):
            ChannelVocoder(
                _SAWTOOTH_120,
                frequency_range_hz=(0.0, 7000.0),
            )

    def test_rejects_upper_le_lower_frequency(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="upper bound"):
            ChannelVocoder(
                _SAWTOOTH_120,
                frequency_range_hz=(5000.0, 5000.0),
            )

    def test_rejects_non_positive_envelope_smoothing(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="envelope_smoothing_ms"):
            ChannelVocoder(
                _SAWTOOTH_120,
                envelope_smoothing_ms=0.0,
            )

    def test_rejects_mix_below_zero(self) -> None:
        with pytest.raises(ValueError, match="mix"):
            ChannelVocoder(_SAWTOOTH_120, mix=-0.1)

    def test_rejects_mix_above_one(self) -> None:
        with pytest.raises(ValueError, match="mix"):
            ChannelVocoder(_SAWTOOTH_120, mix=1.1)

    def test_accepts_valid_parameters(self) -> None:
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            n_bands=8,
            frequency_range_hz=(100.0, 7000.0),
            envelope_smoothing_ms=5.0,
            mix=0.5,
        )
        assert processor.name == "ChannelVocoder"


class TestProcess:
    """Tests for :meth:`ChannelVocoder.process`."""

    def test_preserves_shape(self) -> None:
        audio = _make_audio()
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape

    def test_preserves_sample_rate(self) -> None:
        audio = _make_audio()
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        assert result.sample_rate == audio.sample_rate

    def test_preserves_dtype(self) -> None:
        audio = _make_audio()
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        assert result.signal.dtype == audio.signal.dtype

    def test_signal_differs_from_original(self) -> None:
        audio = _make_audio()
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        assert not np.array_equal(result.signal, audio.signal)

    def test_mix_zero_returns_original(self) -> None:
        audio = _make_audio()
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=_BELOW_NYQUIST,
            mix=0.0,
        )

        result = processor.process(audio)

        np.testing.assert_allclose(
            result.signal,
            audio.signal,
            atol=1e-7,
        )

    def test_rejects_upper_frequency_above_nyquist(
        self,
    ) -> None:
        """Upper frequency >= Nyquist should raise at process time."""
        audio = _make_audio()
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=(80.0, 8000.0),
        )

        with pytest.raises(ValueError, match="Nyquist"):
            processor.process(audio)

    def test_stereo_audio(self) -> None:
        audio = _make_audio(n_channels=2)
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape

    def test_silence_remains_silent(self) -> None:
        """Vocoding silence should produce silence."""
        n_samples = int(SAMPLE_RATE * 0.1)
        signal = np.zeros((n_samples, 1), dtype=np.float32)
        audio = AudioContainer(signal=signal, sample_rate=SAMPLE_RATE)
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        np.testing.assert_allclose(
            result.signal,
            np.zeros_like(signal),
            atol=1e-7,
        )

    def test_output_peak_does_not_exceed_input(
        self,
    ) -> None:
        """Normalization should keep output peak <= input peak."""
        audio = _make_audio(duration_sec=0.2)
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        input_peak = np.max(np.abs(audio.signal))
        output_peak = np.max(np.abs(result.signal))
        assert output_peak <= input_peak + 1e-6

    def test_different_n_bands_produce_different_output(
        self,
    ) -> None:
        audio = _make_audio(duration_sec=0.2)
        r1 = ChannelVocoder(
            _SAWTOOTH_120,
            n_bands=4,
            frequency_range_hz=_BELOW_NYQUIST,
        ).process(audio)
        r2 = ChannelVocoder(
            _SAWTOOTH_120,
            n_bands=16,
            frequency_range_hz=_BELOW_NYQUIST,
        ).process(audio)

        assert not np.array_equal(r1.signal, r2.signal)

    def test_single_band(self) -> None:
        """n_bands=1 should still produce valid output."""
        audio = _make_audio()
        processor = ChannelVocoder(
            _SAWTOOTH_120,
            n_bands=1,
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape
        assert np.all(np.isfinite(result.signal))

    def test_sine_carrier_differs_from_sawtooth(
        self,
    ) -> None:
        """Different carrier waveforms should produce different output."""
        audio = _make_audio(duration_sec=0.2)
        sawtooth_result = ChannelVocoder(
            SawtoothCarrier(frequency_hz=120.0),
            frequency_range_hz=_BELOW_NYQUIST,
        ).process(audio)
        sine_result = ChannelVocoder(
            SineCarrier(frequency_hz=120.0),
            frequency_range_hz=_BELOW_NYQUIST,
        ).process(audio)

        assert not np.array_equal(sawtooth_result.signal, sine_result.signal)

    def test_custom_carrier_waveform(self) -> None:
        """A user-defined carrier should be accepted."""

        class ConstantCarrier:
            def __call__(
                self,
                *,
                n_samples: int,
                sample_rate: int,  # noqa: ARG002
            ) -> np.ndarray:
                return np.ones(n_samples)

        audio = _make_audio()
        processor = ChannelVocoder(
            ConstantCarrier(),
            frequency_range_hz=_BELOW_NYQUIST,
        )

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape
