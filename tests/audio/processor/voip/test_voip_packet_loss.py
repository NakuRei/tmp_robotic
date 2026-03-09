"""Tests for :class:`~robotic.audio.processor.voip.VoipPacketLoss`."""

import numpy as np
import pytest

from robotic.audio.model import AudioContainer
from robotic.audio.processor.concealment import (
    SilenceConcealment,
)
from robotic.audio.processor.loss_model import (
    IndependentPacketLoss,
)
from robotic.audio.processor.voip import VoipPacketLoss

SAMPLE_RATE = 16000


def _make_audio(
    duration_sec: float = 0.1,
    freq_hz: float = 440.0,
) -> AudioContainer:
    """Create a mono sine-wave AudioContainer."""
    n_samples = int(SAMPLE_RATE * duration_sec)
    t = np.arange(n_samples) / SAMPLE_RATE
    signal = np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    return AudioContainer(
        signal=signal.reshape(-1, 1),
        sample_rate=SAMPLE_RATE,
    )


class TestInit:
    """Tests for constructor validation."""

    def test_rejects_non_positive_frame_duration(
        self,
    ) -> None:
        model = IndependentPacketLoss(loss_rate=0.1, seed=0)

        with pytest.raises(ValueError, match="frame_duration_ms"):
            VoipPacketLoss(model, frame_duration_ms=0.0)

    def test_rejects_negative_crossfade(self) -> None:
        model = IndependentPacketLoss(loss_rate=0.1, seed=0)

        with pytest.raises(ValueError, match="crossfade_ms"):
            VoipPacketLoss(model, crossfade_ms=-1.0)

    def test_rejects_crossfade_ge_frame_duration(
        self,
    ) -> None:
        model = IndependentPacketLoss(loss_rate=0.1, seed=0)

        with pytest.raises(ValueError, match="crossfade_ms"):
            VoipPacketLoss(
                model,
                frame_duration_ms=20.0,
                crossfade_ms=20.0,
            )


class TestProcess:
    """Tests for :meth:`VoipPacketLoss.process`."""

    def test_preserves_shape(self) -> None:
        audio = _make_audio()
        processor = VoipPacketLoss(
            IndependentPacketLoss(loss_rate=0.3, seed=0),
        )

        result = processor.process(audio)

        assert result.signal.shape == audio.signal.shape

    def test_preserves_sample_rate(self) -> None:
        audio = _make_audio()
        processor = VoipPacketLoss(
            IndependentPacketLoss(loss_rate=0.3, seed=0),
        )

        result = processor.process(audio)

        assert result.sample_rate == audio.sample_rate

    def test_no_change_when_no_loss(self) -> None:
        audio = _make_audio()
        processor = VoipPacketLoss(
            IndependentPacketLoss(loss_rate=0.0, seed=0),
        )

        result = processor.process(audio)

        np.testing.assert_array_equal(result.signal, audio.signal)

    def test_signal_differs_when_loss_occurs(self) -> None:
        audio = _make_audio()
        processor = VoipPacketLoss(
            IndependentPacketLoss(loss_rate=0.5, seed=0),
        )

        result = processor.process(audio)

        assert not np.array_equal(result.signal, audio.signal)

    def test_silence_concealment_produces_zeros_in_lost_frames(
        self,
    ) -> None:
        """With 100 % loss and silence concealment, all audio should be zero."""
        audio = _make_audio()
        processor = VoipPacketLoss(
            IndependentPacketLoss(loss_rate=1.0, seed=0),
            concealment=SilenceConcealment(),
            crossfade_ms=0.0,
        )

        result = processor.process(audio)

        np.testing.assert_array_equal(
            result.signal,
            np.zeros_like(audio.signal),
        )

    def test_crossfade_smooths_transitions(self) -> None:
        """Signal with crossfade should differ from without."""
        audio = _make_audio(duration_sec=0.2)
        loss = IndependentPacketLoss(loss_rate=0.3, seed=42)

        no_fade = VoipPacketLoss(loss, crossfade_ms=0.0)
        with_fade = VoipPacketLoss(
            IndependentPacketLoss(loss_rate=0.3, seed=42),
            crossfade_ms=5.0,
        )

        r1 = no_fade.process(audio)
        r2 = with_fade.process(audio)

        if np.array_equal(r1.signal, audio.signal):
            pytest.skip("No loss occurred with this seed")

        assert not np.array_equal(r1.signal, r2.signal)

    def test_stereo_audio(self) -> None:
        """Verify multichannel audio is handled correctly."""
        n_samples = int(SAMPLE_RATE * 0.1)
        t = np.arange(n_samples) / SAMPLE_RATE
        left = np.sin(2 * np.pi * 300 * t).astype(np.float32)
        right = np.sin(2 * np.pi * 500 * t).astype(np.float32)
        signal = np.column_stack([left, right])
        audio = AudioContainer(signal=signal, sample_rate=SAMPLE_RATE)

        processor = VoipPacketLoss(
            IndependentPacketLoss(loss_rate=0.3, seed=0),
        )

        result = processor.process(audio)

        assert result.signal.shape == (n_samples, 2)
