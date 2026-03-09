"""Tests for :class:`robotic.audio.processor.base.Passthrough`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.base import Passthrough


@pytest.fixture
def audio_container() -> AudioContainer:
    """Return a minimal stereo AudioContainer for testing."""
    signal = np.array([[0.1, -0.1], [0.5, -0.5]], dtype=np.float32)
    return AudioContainer(signal=signal, sample_rate=16000)


class TestProcess:
    """Tests for :meth:`Passthrough.process`."""

    def test_returns_same_instance(
        self, audio_container: AudioContainer
    ) -> None:
        processor = Passthrough()

        result = processor.process(audio_container)

        assert result is audio_container


class TestName:
    """Tests for :attr:`Passthrough.name`."""

    def test_returns_class_name(self) -> None:
        processor = Passthrough()

        assert processor.name == "Passthrough"
