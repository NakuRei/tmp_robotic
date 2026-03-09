"""Tests for :class:`robotic.audio.processor.wrapper.AudioProcessorChain`."""

from typing import override

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.base import AudioProcessor, Passthrough
from robotic.audio.processor.wrapper import AudioProcessorChain


@pytest.fixture
def audio_container() -> AudioContainer:
    """Return a minimal stereo AudioContainer for testing."""
    signal = np.array([[0.1, -0.1], [0.5, -0.5]], dtype=np.float32)
    return AudioContainer(signal=signal, sample_rate=16000)


class _RecordingProcessor(AudioProcessor):
    """Test double that appends its call_id to call_log on each process call."""

    def __init__(self, call_log: list[int], call_id: int) -> None:
        super().__init__()
        self._call_log = call_log
        self._call_id = call_id

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        self._call_log.append(self._call_id)
        return audio_container


class TestProcess:
    """Tests for :meth:`AudioProcessorChain.process`."""

    def test_empty_chain_returns_same_instance(
        self, audio_container: AudioContainer
    ) -> None:
        chain = AudioProcessorChain([])

        result = chain.process(audio_container)

        assert result is audio_container

    def test_single_processor_delegates_to_processor(
        self, audio_container: AudioContainer
    ) -> None:
        chain = AudioProcessorChain([Passthrough()])

        result = chain.process(audio_container)

        assert result is audio_container

    def test_processors_are_applied_in_order(
        self, audio_container: AudioContainer
    ) -> None:
        call_log: list[int] = []
        chain = AudioProcessorChain(
            [
                _RecordingProcessor(call_log, 1),
                _RecordingProcessor(call_log, 2),
                _RecordingProcessor(call_log, 3),
            ]
        )

        chain.process(audio_container)

        assert call_log == [1, 2, 3]


class TestName:
    """Tests for :attr:`AudioProcessorChain.name`."""

    def test_returns_class_name(self) -> None:
        chain = AudioProcessorChain([])

        assert chain.name == "AudioProcessorChain"
