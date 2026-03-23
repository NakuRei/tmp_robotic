"""Tests for :class:`robotic.audio.processor.VoiceBandLimiter`."""

import numpy as np

from robotic.audio.model import AudioContainer
from robotic.audio.processor.voice_band_limiter import VoiceBandLimiter

SAMPLE_RATE = 16000


def _make_audio(*, n_channels: int = 1) -> AudioContainer:
    n_samples = int(SAMPLE_RATE * 0.2)
    time = np.arange(n_samples) / SAMPLE_RATE
    mono = (
        np.sin(2.0 * np.pi * 1000.0 * time)
        + 0.5 * np.sin(2.0 * np.pi * 6000.0 * time)
    ).astype(np.float32)
    signal = np.column_stack([mono] * n_channels)
    return AudioContainer(signal=signal, sample_rate=SAMPLE_RATE)


class TestProcess:
    """Tests for :meth:`VoiceBandLimiter.process`."""

    def test_voice_band_limiter_preserves_shape_and_sample_rate(self) -> None:
        audio = _make_audio(n_channels=2)
        processor = VoiceBandLimiter()

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape
        assert result.sample_rate == audio.sample_rate
        assert result.signal.dtype == audio.signal.dtype

    def test_voice_band_limiter_is_deterministic(self) -> None:
        audio = _make_audio()
        processor = VoiceBandLimiter()

        result_1 = processor.process(audio)
        result_2 = processor.process(audio)

        np.testing.assert_allclose(result_1.signal, result_2.signal, atol=1e-7)

