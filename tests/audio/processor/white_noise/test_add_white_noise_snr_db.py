"""Tests for :class:`robotic.audio.processor.white_noise.AddWhiteNoiseSnrDb`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.white_noise import AddWhiteNoiseSnrDb


@pytest.fixture
def mono_container() -> AudioContainer:
    """Return a mono container with stable non-zero signal power."""
    time_sec = np.arange(4096, dtype=np.float32) / 16000.0
    signal = np.sin(2.0 * np.pi * 220.0 * time_sec).reshape(-1, 1)
    return AudioContainer(signal=signal, sample_rate=16000)


class TestInit:
    """Tests for :class:`AddWhiteNoiseSnrDb` construction."""

    @pytest.mark.parametrize("snr_db", [np.inf, -np.inf, np.nan])
    def test_non_finite_snr_raises_value_error(self, snr_db: float) -> None:
        with pytest.raises(ValueError, match="snr_db must be finite"):
            AddWhiteNoiseSnrDb(snr_db)


class TestProcess:
    """Tests for :meth:`AddWhiteNoiseSnrDb.process`."""

    def test_adds_noise_at_requested_snr(
        self,
        mono_container: AudioContainer,
    ) -> None:
        processor = AddWhiteNoiseSnrDb(20.0, seed=0)

        result = processor.process(mono_container)

        noise = result.signal - mono_container.signal
        signal_power = float(np.mean(np.square(mono_container.signal)))
        noise_power = float(np.mean(np.square(noise)))
        achieved_snr_db = 10.0 * np.log10(signal_power / noise_power)
        assert achieved_snr_db == pytest.approx(20.0, abs=0.35)

    def test_seed_makes_output_deterministic(
        self,
        mono_container: AudioContainer,
    ) -> None:
        processor = AddWhiteNoiseSnrDb(20.0, seed=7)

        result_first = processor.process(mono_container)
        result_second = processor.process(mono_container)

        np.testing.assert_allclose(result_first.signal, result_second.signal)

    def test_zero_signal_remains_silent(self) -> None:
        processor = AddWhiteNoiseSnrDb(20.0, seed=0)
        audio_container = AudioContainer(
            signal=np.zeros((8, 2), dtype=np.float32),
            sample_rate=16000,
        )

        result = processor.process(audio_container)

        np.testing.assert_array_equal(result.signal, audio_container.signal)

    def test_sample_rate_is_preserved(
        self,
        mono_container: AudioContainer,
    ) -> None:
        processor = AddWhiteNoiseSnrDb(20.0, seed=0)

        result = processor.process(mono_container)

        assert result.sample_rate == mono_container.sample_rate

    def test_signal_shape_is_preserved(
        self,
        mono_container: AudioContainer,
    ) -> None:
        processor = AddWhiteNoiseSnrDb(20.0, seed=0)

        result = processor.process(mono_container)

        assert result.signal.shape == mono_container.signal.shape

    def test_returns_new_audio_container_instance(
        self,
        mono_container: AudioContainer,
    ) -> None:
        processor = AddWhiteNoiseSnrDb(20.0, seed=0)

        result = processor.process(mono_container)

        assert result is not mono_container


class TestName:
    """Tests for :attr:`AddWhiteNoiseSnrDb.name`."""

    def test_returns_class_name(self) -> None:
        processor = AddWhiteNoiseSnrDb(20.0, seed=0)

        assert processor.name == "AddWhiteNoiseSnrDb"
