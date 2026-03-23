"""Tests for :class:`robotic.audio.processor.LpcVocoder`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.lpc_vocoder import LpcVocoder

SAMPLE_RATE = 16000


def _make_audio(*, n_channels: int = 1) -> AudioContainer:
    duration_sec = 0.25
    n_samples = int(SAMPLE_RATE * duration_sec)
    time = np.arange(n_samples) / SAMPLE_RATE
    mono = np.sin(2.0 * np.pi * 180.0 * time).astype(np.float32)
    signal = np.column_stack([mono] * n_channels)
    return AudioContainer(signal=signal, sample_rate=SAMPLE_RATE)


class TestInit:
    """Tests for constructor validation."""

    def test_lpc_vocoder_rejects_invalid_constructor_arguments(self) -> None:
        with pytest.raises(ValueError, match="prediction_order"):
            LpcVocoder(prediction_order=0)
        with pytest.raises(ValueError, match="frame_duration_ms"):
            LpcVocoder(frame_duration_ms=0.0)
        with pytest.raises(ValueError, match="frame_hop_ms"):
            LpcVocoder(frame_hop_ms=0.0)
        with pytest.raises(ValueError, match="pre_emphasis"):
            LpcVocoder(pre_emphasis=1.0)
        with pytest.raises(ValueError, match="mix"):
            LpcVocoder(mix=-0.1)


class TestProcess:
    """Tests for :meth:`LpcVocoder.process`."""

    def test_lpc_vocoder_mix_zero_is_passthrough(self) -> None:
        audio = _make_audio()
        processor = LpcVocoder(mix=0.0)

        result = processor.process(audio)

        np.testing.assert_array_equal(result.signal, audio.signal)

    def test_lpc_vocoder_preserves_shape_and_sample_rate(self) -> None:
        audio = _make_audio(n_channels=2)
        processor = LpcVocoder()

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape
        assert result.sample_rate == audio.sample_rate
        assert result.signal.dtype == audio.signal.dtype

    def test_lpc_vocoder_produces_deterministic_output(self) -> None:
        audio = _make_audio()
        processor = LpcVocoder()

        result_1 = processor.process(audio)
        result_2 = processor.process(audio)

        np.testing.assert_allclose(result_1.signal, result_2.signal, atol=1e-7)

