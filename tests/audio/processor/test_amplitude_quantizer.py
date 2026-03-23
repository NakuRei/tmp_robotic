"""Tests for :class:`robotic.audio.processor.AmplitudeQuantizer`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.amplitude_quantizer import AmplitudeQuantizer

SAMPLE_RATE = 16000


def _make_audio() -> AudioContainer:
    signal = np.linspace(-1.0, 1.0, 256, dtype=np.float32)[:, np.newaxis]
    return AudioContainer(signal=signal, sample_rate=SAMPLE_RATE)


class TestInit:
    """Tests for constructor validation."""

    def test_rejects_invalid_constructor_arguments(self) -> None:
        with pytest.raises(ValueError, match="bits"):
            AmplitudeQuantizer(bits=0)
        with pytest.raises(ValueError, match="mix"):
            AmplitudeQuantizer(mix=1.1)


class TestProcess:
    """Tests for :meth:`AmplitudeQuantizer.process`."""

    def test_amplitude_quantizer_mix_zero_is_passthrough(self) -> None:
        audio = _make_audio()
        processor = AmplitudeQuantizer(bits=4, mix=0.0)

        result = processor.process(audio)

        np.testing.assert_array_equal(result.signal, audio.signal)

    def test_amplitude_quantizer_full_wet_changes_signal(self) -> None:
        audio = _make_audio()
        processor = AmplitudeQuantizer(bits=3, mix=1.0)

        result = processor.process(audio)

        assert not np.array_equal(result.signal, audio.signal)

