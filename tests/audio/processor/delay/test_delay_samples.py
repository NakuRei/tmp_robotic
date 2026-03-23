"""Tests for :class:`robotic.audio.processor.delay.DelaySamples`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.delay import DelaySamples


@pytest.fixture
def stereo_container() -> AudioContainer:
    """Return a stereo container with known sample values."""
    signal = np.array(
        [
            [0.1, -0.1],
            [0.2, -0.2],
            [0.3, -0.3],
            [0.4, -0.4],
        ],
        dtype=np.float32,
    )
    return AudioContainer(signal=signal, sample_rate=16000)


class TestInit:
    """Tests for :class:`DelaySamples` construction."""

    def test_negative_delay_raises_value_error(self) -> None:
        with pytest.raises(
            ValueError,
            match="delay_samples must be non-negative",
        ):
            DelaySamples(-1)


class TestProcess:
    """Tests for :meth:`DelaySamples.process`."""

    @pytest.mark.parametrize(
        ("delay_samples", "expected_signal"),
        [
            (
                0,
                np.array(
                    [
                        [0.1, -0.1],
                        [0.2, -0.2],
                        [0.3, -0.3],
                        [0.4, -0.4],
                    ],
                    dtype=np.float32,
                ),
            ),
            (
                2,
                np.array(
                    [
                        [0.0, 0.0],
                        [0.0, 0.0],
                        [0.1, -0.1],
                        [0.2, -0.2],
                    ],
                    dtype=np.float32,
                ),
            ),
        ],
    )
    def test_front_pads_and_truncates_tail_by_default(
        self,
        stereo_container: AudioContainer,
        delay_samples: int,
        expected_signal: np.ndarray,
    ) -> None:
        processor = DelaySamples(delay_samples)

        result = processor.process(stereo_container)

        np.testing.assert_allclose(result.signal, expected_signal)

    def test_can_preserve_the_delayed_tail(self) -> None:
        processor = DelaySamples(2, trim_tail=False)
        audio_container = AudioContainer(
            signal=np.array(
                [
                    [0.1, -0.1],
                    [0.2, -0.2],
                    [0.3, -0.3],
                    [0.4, -0.4],
                ],
                dtype=np.float32,
            ),
            sample_rate=16000,
        )

        result = processor.process(audio_container)

        expected_signal = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.1, -0.1],
                [0.2, -0.2],
                [0.3, -0.3],
                [0.4, -0.4],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(result.signal, expected_signal)

    def test_sample_rate_is_preserved(
        self,
        stereo_container: AudioContainer,
    ) -> None:
        processor = DelaySamples(2)

        result = processor.process(stereo_container)

        assert result.sample_rate == stereo_container.sample_rate

    def test_signal_shape_is_preserved(
        self,
        stereo_container: AudioContainer,
    ) -> None:
        processor = DelaySamples(3)

        result = processor.process(stereo_container)

        assert result.signal.shape == stereo_container.signal.shape

    def test_signal_shape_grows_when_trim_tail_is_false(
        self,
        stereo_container: AudioContainer,
    ) -> None:
        processor = DelaySamples(3, trim_tail=False)

        result = processor.process(stereo_container)

        assert result.signal.shape == (7, 2)

    def test_returns_new_audio_container_instance(
        self,
        stereo_container: AudioContainer,
    ) -> None:
        processor = DelaySamples(0)

        result = processor.process(stereo_container)

        assert result is not stereo_container


class TestName:
    """Tests for :attr:`DelaySamples.name`."""

    def test_returns_class_name(self) -> None:
        processor = DelaySamples(1)

        assert processor.name == "DelaySamples"
