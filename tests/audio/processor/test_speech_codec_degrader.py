"""Tests for :class:`robotic.audio.processor.SpeechCodecDegrader`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.lpc_vocoder import LpcVocoder
from robotic.audio.processor.speech_codec_degrader import SpeechCodecDegrader
from robotic.audio.processor.voice_band_limiter import VoiceBandLimiter

SAMPLE_RATE = 16000


def _make_audio(*, n_channels: int = 1) -> AudioContainer:
    duration_sec = 0.25
    n_samples = int(SAMPLE_RATE * duration_sec)
    time = np.arange(n_samples) / SAMPLE_RATE
    mono = (
        0.7 * np.sin(2.0 * np.pi * 180.0 * time)
        + 0.3 * np.sin(2.0 * np.pi * 220.0 * time)
    ).astype(np.float32)
    signal = np.column_stack([mono] * n_channels)
    return AudioContainer(signal=signal, sample_rate=SAMPLE_RATE)


class TestInit:
    """Tests for constructor validation."""

    def test_speech_codec_degrader_rejects_invalid_constructor_arguments(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="quantization_bits"):
            SpeechCodecDegrader(quantization_bits=0)
        with pytest.raises(ValueError, match="mix"):
            SpeechCodecDegrader(mix=1.1)
        with pytest.raises(ValueError, match="greater than"):
            SpeechCodecDegrader(voice_band_hz=(3400.0, 3400.0))


class TestProcess:
    """Tests for :meth:`SpeechCodecDegrader.process`."""

    def test_speech_codec_degrader_mix_zero_is_passthrough(self) -> None:
        audio = _make_audio()
        processor = SpeechCodecDegrader(mix=0.0)

        result = processor.process(audio)

        np.testing.assert_array_equal(result.signal, audio.signal)

    def test_speech_codec_degrader_preserves_shape_and_sample_rate(
        self,
    ) -> None:
        audio = _make_audio(n_channels=2)
        processor = SpeechCodecDegrader()

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape
        assert result.sample_rate == audio.sample_rate
        assert result.signal.dtype == audio.signal.dtype

    def test_speech_codec_degrader_combines_band_limit_lpc_and_quantization(
        self,
    ) -> None:
        audio = _make_audio()
        processor = SpeechCodecDegrader(quantization_bits=4)

        result = processor.process(audio)
        band_limited_only = VoiceBandLimiter().process(audio)
        lpc_only = LpcVocoder().process(audio)

        assert not np.array_equal(result.signal, audio.signal)
        assert not np.array_equal(result.signal, band_limited_only.signal)
        assert not np.array_equal(result.signal, lpc_only.signal)
