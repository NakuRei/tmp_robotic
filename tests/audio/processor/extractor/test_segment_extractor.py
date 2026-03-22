"""Tests for :class:`robotic.audio.processor.extractor.SegmentExtractor`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.extractor import SegmentExtractor

# 10 seconds of mono audio at 100 Hz: 1000 samples.
# Values are 0.001 * index so each sample is uniquely identified.
_SAMPLE_RATE = 100
_N_SAMPLES = 1000


@pytest.fixture
def audio_container() -> AudioContainer:
    """Return a 10-second mono AudioContainer with linearly increasing."""
    signal = (np.arange(_N_SAMPLES, dtype=np.float32) * 0.001).reshape(-1, 1)
    return AudioContainer(signal=signal, sample_rate=_SAMPLE_RATE)


class TestInit:
    """Tests for :meth:`SegmentExtractor.__init__` validation."""

    def test_negative_start_sec_raises_value_error(self) -> None:
        with pytest.raises(
            ValueError,
            match="start_sec must be non-negative",
        ):
            SegmentExtractor(start_sec=-0.1)

    def test_end_sec_not_greater_than_start_sec_raises_value_error(
        self,
    ) -> None:
        with pytest.raises(
            ValueError,
            match="end_sec must be greater than start_sec",
        ):
            SegmentExtractor(start_sec=2.0, end_sec=2.0)


class TestProcess:
    """Tests for :meth:`SegmentExtractor.process`."""

    def test_entire_signal_is_extracted_when_no_bounds_given(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentExtractor()

        result = processor.process(audio_container)

        np.testing.assert_allclose(result.signal, audio_container.signal)
        assert result.sample_rate == audio_container.sample_rate

    def test_extracted_signal_does_not_share_memory_with_input(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentExtractor(start_sec=2.0, end_sec=5.0)

        result = processor.process(audio_container)

        assert not np.shares_memory(result.signal, audio_container.signal)

    def test_start_segment_is_extracted(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentExtractor(start_sec=0.0, end_sec=3.0)

        result = processor.process(audio_container)

        np.testing.assert_allclose(result.signal, audio_container.signal[:300])

    def test_end_segment_is_extracted(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentExtractor(start_sec=7.0)

        result = processor.process(audio_container)

        np.testing.assert_allclose(result.signal, audio_container.signal[700:])

    def test_middle_segment_is_extracted(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentExtractor(start_sec=2.0, end_sec=5.0)

        result = processor.process(audio_container)

        np.testing.assert_allclose(
            result.signal,
            audio_container.signal[200:500],
        )

    def test_end_sec_beyond_signal_is_clamped_to_signal_end(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentExtractor(start_sec=7.0, end_sec=20.0)

        result = processor.process(audio_container)

        np.testing.assert_allclose(result.signal, audio_container.signal[700:])

    def test_start_sec_beyond_signal_raises_value_error(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentExtractor(start_sec=20.0)

        with pytest.raises(
            ValueError,
            match="selected segment is empty",
        ):
            processor.process(audio_container)

    def test_rounding_makes_segment_empty_raises_value_error(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentExtractor(start_sec=1.004, end_sec=1.005)

        with pytest.raises(
            ValueError,
            match="selected segment is empty",
        ):
            processor.process(audio_container)


class TestName:
    """Tests for :attr:`SegmentExtractor.name`."""

    def test_returns_class_name(self) -> None:
        processor = SegmentExtractor()

        assert processor.name == "SegmentExtractor"
