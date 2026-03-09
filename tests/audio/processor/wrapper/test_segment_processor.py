"""Tests for :class:`robotic.audio.processor.wrapper.SegmentProcessor`."""

from typing import override

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.base import AudioProcessor
from robotic.audio.processor.wrapper import SegmentProcessor

# 10 seconds of mono audio at 100 Hz: 1000 samples.
# Values are 0.001 * index so each sample is uniquely identified.
_SAMPLE_RATE = 100
_N_SAMPLES = 1000


@pytest.fixture
def audio_container() -> AudioContainer:
    """Return a 10-second mono AudioContainer with linearly increasing."""
    signal = (np.arange(_N_SAMPLES, dtype=np.float32) * 0.001).reshape(-1, 1)
    return AudioContainer(signal=signal, sample_rate=_SAMPLE_RATE)


class _GainDoubler(AudioProcessor):
    """Test double that multiplies every sample by 2.0."""

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        return AudioContainer(
            signal=audio_container.signal * 2.0,
            sample_rate=audio_container.sample_rate,
        )


class _SampleDropper(AudioProcessor):
    """Test double that removes the last sample, changing n_samples."""

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        return AudioContainer(
            signal=audio_container.signal[:-1],
            sample_rate=audio_container.sample_rate,
        )


class TestInit:
    """Tests for :meth:`SegmentProcessor.__init__` validation."""

    def test_negative_start_sec_raises_value_error(self) -> None:
        with pytest.raises(
            ValueError,
            match="start_sec must be non-negative",
        ):
            SegmentProcessor(
                _GainDoubler(),
                start_sec=-0.1,
            )

    def test_end_sec_not_greater_than_start_sec_raises_value_error(
        self,
    ) -> None:
        with pytest.raises(
            ValueError,
            match="end_sec must be greater than start_sec",
        ):
            SegmentProcessor(
                _GainDoubler(),
                start_sec=2.0,
                end_sec=2.0,
            )


class TestProcess:
    """Tests for :meth:`SegmentProcessor.process`."""

    def test_entire_signal_is_processed_when_no_bounds_given(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentProcessor(_GainDoubler())

        result = processor.process(audio_container)

        np.testing.assert_allclose(result.signal, audio_container.signal * 2.0)

    def test_start_segment_is_processed(
        self, audio_container: AudioContainer
    ) -> None:
        # start_sec=0.0, end_sec=3.0 → samples [0, 300) are doubled.
        processor = SegmentProcessor(_GainDoubler(), start_sec=0.0, end_sec=3.0)

        result = processor.process(audio_container)

        np.testing.assert_allclose(
            result.signal[:300], audio_container.signal[:300] * 2.0
        )
        np.testing.assert_allclose(
            result.signal[300:], audio_container.signal[300:]
        )

    def test_end_segment_is_processed(
        self, audio_container: AudioContainer
    ) -> None:
        # start_sec=7.0, end_sec=None → samples [700, 1000) are doubled.
        processor = SegmentProcessor(_GainDoubler(), start_sec=7.0)

        result = processor.process(audio_container)

        np.testing.assert_allclose(
            result.signal[:700], audio_container.signal[:700]
        )
        np.testing.assert_allclose(
            result.signal[700:], audio_container.signal[700:] * 2.0
        )

    def test_middle_segment_is_processed_and_surroundings_are_unchanged(
        self, audio_container: AudioContainer
    ) -> None:
        # start_sec=2.0, end_sec=5.0 → samples [200, 500) are doubled.
        processor = SegmentProcessor(_GainDoubler(), start_sec=2.0, end_sec=5.0)

        result = processor.process(audio_container)

        np.testing.assert_allclose(
            result.signal[:200], audio_container.signal[:200]
        )
        np.testing.assert_allclose(
            result.signal[200:500], audio_container.signal[200:500] * 2.0
        )
        np.testing.assert_allclose(
            result.signal[500:], audio_container.signal[500:]
        )

    def test_signal_length_and_sample_rate_are_preserved(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentProcessor(_GainDoubler(), start_sec=1.0, end_sec=4.0)

        result = processor.process(audio_container)

        assert result.n_samples == audio_container.n_samples
        assert result.sample_rate == audio_container.sample_rate

    def test_start_sec_beyond_signal_returns_same_instance(
        self, audio_container: AudioContainer
    ) -> None:
        # start_sec=20.0 → start = min(2000, 1000) = 1000 = end → same instance.
        processor = SegmentProcessor(_GainDoubler(), start_sec=20.0)

        result = processor.process(audio_container)

        assert result is audio_container

    def test_end_sec_beyond_signal_is_clamped_to_signal_end(
        self, audio_container: AudioContainer
    ) -> None:
        # end_sec=20.0 → end = min(2000, 1000) = 1000; entire signal processed.
        processor = SegmentProcessor(
            _GainDoubler(), start_sec=0.0, end_sec=20.0
        )

        result = processor.process(audio_container)

        np.testing.assert_allclose(result.signal, audio_container.signal * 2.0)

    def test_rounding_makes_segment_empty_returns_same_instance(
        self, audio_container: AudioContainer
    ) -> None:
        # start=round(1.004 * 100)=100,
        # end=round(1.005 * 100)=100 (round-half-to-even)
        # → start >= end → same instance.
        processor = SegmentProcessor(
            _GainDoubler(), start_sec=1.004, end_sec=1.005
        )

        result = processor.process(audio_container)

        assert result is audio_container

    def test_inner_processor_changing_sample_count_raises_value_error(
        self, audio_container: AudioContainer
    ) -> None:
        processor = SegmentProcessor(
            _SampleDropper(), start_sec=2.0, end_sec=5.0
        )

        with pytest.raises(
            ValueError,
            match="The inner processor changed the segment length",
        ):
            processor.process(audio_container)


class TestName:
    """Tests for :attr:`SegmentProcessor.name`."""

    def test_returns_class_name(self) -> None:
        processor = SegmentProcessor(_GainDoubler())

        assert processor.name == "SegmentProcessor"
