"""Tests for :class:`robotic.audio.processor.gain.GainDb`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.gain import GainDb


@pytest.fixture
def stereo_container() -> AudioContainer:
    """Return a stereo AudioContainer with known sample values."""
    signal = np.array([[0.1, -0.2], [0.4, -0.8]], dtype=np.float32)
    return AudioContainer(signal=signal, sample_rate=16000)


class TestProcess:
    """Tests for :meth:`GainDb.process`."""

    def test_zero_db_leaves_signal_unchanged(
        self, stereo_container: AudioContainer
    ) -> None:
        processor = GainDb(0.0)

        result = processor.process(stereo_container)

        np.testing.assert_allclose(result.signal, stereo_container.signal)

    def test_positive_20db_amplifies_signal_by_10(
        self, stereo_container: AudioContainer
    ) -> None:
        # 10^(20/20) = 10.0
        processor = GainDb(20.0)

        result = processor.process(stereo_container)

        np.testing.assert_allclose(
            result.signal, stereo_container.signal * 10.0, rtol=1e-5
        )

    def test_negative_20db_attenuates_signal_by_10(
        self, stereo_container: AudioContainer
    ) -> None:
        # 10^(-20/20) = 0.1
        processor = GainDb(-20.0)

        result = processor.process(stereo_container)

        np.testing.assert_allclose(
            result.signal, stereo_container.signal * 0.1, rtol=1e-5
        )

    def test_sample_rate_is_preserved(
        self, stereo_container: AudioContainer
    ) -> None:
        processor = GainDb(6.0)

        result = processor.process(stereo_container)

        assert result.sample_rate == stereo_container.sample_rate

    def test_signal_shape_is_preserved(
        self, stereo_container: AudioContainer
    ) -> None:
        processor = GainDb(6.0)

        result = processor.process(stereo_container)

        assert result.signal.shape == stereo_container.signal.shape

    def test_returns_new_audio_container_instance(
        self, stereo_container: AudioContainer
    ) -> None:
        processor = GainDb(0.0)

        result = processor.process(stereo_container)

        assert result is not stereo_container


class TestName:
    """Tests for :attr:`GainDb.name`."""

    def test_returns_class_name(self) -> None:
        processor = GainDb(0.0)

        assert processor.name == "GainDb"
