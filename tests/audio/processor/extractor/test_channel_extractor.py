"""Tests for ChannelExtractor."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.extractor import ChannelExtractor


@pytest.fixture
def multichannel_container() -> AudioContainer:
    """Return a 3-channel AudioContainer with known sample values."""
    signal = np.array(
        [
            [0.1, -0.2, 0.3],
            [0.4, -0.5, 0.6],
            [0.7, -0.8, 0.9],
        ],
        dtype=np.float32,
    )
    return AudioContainer(signal=signal, sample_rate=16000)


class TestInit:
    """Tests for :meth:`ChannelExtractor.__init__` validation."""

    def test_negative_channel_raises_value_error(self) -> None:
        with pytest.raises(
            ValueError,
            match="channel must be non-negative",
        ):
            ChannelExtractor(channel=-1)


class TestProcess:
    """Tests for :meth:`ChannelExtractor.process`."""

    def test_extracts_requested_channel(
        self, multichannel_container: AudioContainer
    ) -> None:
        processor = ChannelExtractor(channel=1)

        result = processor.process(multichannel_container)

        expected = multichannel_container.signal[:, 1:2]
        np.testing.assert_allclose(result.signal, expected)

    def test_output_has_single_channel(
        self, multichannel_container: AudioContainer
    ) -> None:
        processor = ChannelExtractor(channel=2)

        result = processor.process(multichannel_container)

        assert result.signal.shape == (multichannel_container.n_samples, 1)

    def test_preserves_sample_rate(
        self, multichannel_container: AudioContainer
    ) -> None:
        processor = ChannelExtractor(channel=0)

        result = processor.process(multichannel_container)

        assert result.sample_rate == multichannel_container.sample_rate

    def test_preserves_dtype(
        self, multichannel_container: AudioContainer
    ) -> None:
        processor = ChannelExtractor(channel=0)

        result = processor.process(multichannel_container)

        assert result.signal.dtype == multichannel_container.signal.dtype

    def test_returns_new_audio_container_instance(
        self, multichannel_container: AudioContainer
    ) -> None:
        processor = ChannelExtractor(channel=0)

        result = processor.process(multichannel_container)

        assert result is not multichannel_container

    def test_extracted_signal_does_not_share_memory_with_input(
        self, multichannel_container: AudioContainer
    ) -> None:
        processor = ChannelExtractor(channel=2)

        result = processor.process(multichannel_container)

        assert not np.shares_memory(
            result.signal,
            multichannel_container.signal,
        )

    def test_out_of_range_channel_raises_value_error(
        self, multichannel_container: AudioContainer
    ) -> None:
        processor = ChannelExtractor(channel=3)

        with pytest.raises(
            ValueError,
            match="out of range",
        ):
            processor.process(multichannel_container)


class TestName:
    """Tests for :attr:`ChannelExtractor.name`."""

    def test_returns_class_name(self) -> None:
        processor = ChannelExtractor(channel=0)

        assert processor.name == "ChannelExtractor"
