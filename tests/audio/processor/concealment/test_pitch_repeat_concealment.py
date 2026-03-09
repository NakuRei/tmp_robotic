"""Tests for PitchRepeatConcealment."""

import numpy as np
import pytest

from robotic.audio.processor.concealment import (
    PacketLossConcealment,
    PitchRepeatConcealment,
)

SAMPLE_RATE = 16000
FRAME_SIZE = 320  # 20 ms at 16 kHz


def _make_sine_frame(
    freq_hz: float = 200.0,
    n_channels: int = 1,
) -> np.ndarray:
    """Create a mono sine-wave frame for testing."""
    t = np.arange(FRAME_SIZE) / SAMPLE_RATE
    sine = np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    return np.tile(sine.reshape(-1, 1), (1, n_channels))


class TestInit:
    """Tests for constructor validation."""

    def test_rejects_decay_zero(self) -> None:
        with pytest.raises(ValueError, match="decay_per_frame"):
            PitchRepeatConcealment(decay_per_frame=0.0)

    def test_rejects_decay_above_one(self) -> None:
        with pytest.raises(ValueError, match="decay_per_frame"):
            PitchRepeatConcealment(decay_per_frame=1.5)

    def test_rejects_non_positive_min_pitch(self) -> None:
        with pytest.raises(ValueError, match="min_pitch_hz"):
            PitchRepeatConcealment(min_pitch_hz=0.0)

    def test_rejects_max_pitch_le_min_pitch(self) -> None:
        with pytest.raises(ValueError, match="max_pitch_hz"):
            PitchRepeatConcealment(min_pitch_hz=300.0, max_pitch_hz=200.0)


class TestConceal:
    """Tests for :meth:`PitchRepeatConcealment.conceal`."""

    def test_returns_correct_shape(self) -> None:
        strategy = PitchRepeatConcealment()
        frame = _make_sine_frame(n_channels=2)

        result = strategy.conceal(
            last_good_frame=frame,
            actual_size=160,
            sample_rate=SAMPLE_RATE,
            consecutive_loss_count=1,
        )

        assert result.shape == (160, 2)

    def test_preserves_dtype(self) -> None:
        strategy = PitchRepeatConcealment()
        frame = _make_sine_frame().astype(np.float64)

        result = strategy.conceal(
            last_good_frame=frame,
            actual_size=FRAME_SIZE,
            sample_rate=SAMPLE_RATE,
            consecutive_loss_count=1,
        )

        assert result.dtype == np.float64

    def test_cumulative_attenuation_decreases(self) -> None:
        """Successive lost frames should be progressively quieter."""
        strategy = PitchRepeatConcealment(decay_per_frame=0.8)
        frame = _make_sine_frame()

        rms_values = []
        for count in range(1, 5):
            concealed = strategy.conceal(
                last_good_frame=frame,
                actual_size=FRAME_SIZE,
                sample_rate=SAMPLE_RATE,
                consecutive_loss_count=count,
            )
            rms = float(np.sqrt(np.mean(concealed.astype(float) ** 2)))
            rms_values.append(rms)

        for i in range(len(rms_values) - 1):
            assert rms_values[i] > rms_values[i + 1], (
                f"RMS at count={i + 1} ({rms_values[i]:.4f}) "
                f"should exceed count={i + 2} "
                f"({rms_values[i + 1]:.4f})"
            )

    def test_output_not_all_zeros_for_nonzero_input(
        self,
    ) -> None:
        strategy = PitchRepeatConcealment()
        frame = _make_sine_frame()

        result = strategy.conceal(
            last_good_frame=frame,
            actual_size=FRAME_SIZE,
            sample_rate=SAMPLE_RATE,
            consecutive_loss_count=1,
        )

        assert not np.all(result == 0.0)

    def test_output_zeros_for_zero_input(self) -> None:
        strategy = PitchRepeatConcealment()
        frame = np.zeros((FRAME_SIZE, 1), dtype=np.float32)

        result = strategy.conceal(
            last_good_frame=frame,
            actual_size=FRAME_SIZE,
            sample_rate=SAMPLE_RATE,
            consecutive_loss_count=1,
        )

        assert np.all(result == 0.0)


class TestPitchDetection:
    """Verify pitch period estimation on known signals."""

    def test_detects_known_pitch(self) -> None:
        """A 200 Hz sine at 16 kHz has an 80-sample period."""
        strategy = PitchRepeatConcealment()
        frame = _make_sine_frame(freq_hz=200.0)

        result = strategy.conceal(
            last_good_frame=frame,
            actual_size=FRAME_SIZE,
            sample_rate=SAMPLE_RATE,
            consecutive_loss_count=1,
        )

        expected_period = SAMPLE_RATE // 200
        # The repeated waveform should be periodic at ~80
        # samples. Check by autocorrelating the output.
        sig = result[:, 0].astype(np.float64)
        sig -= sig.mean()
        autocorr = np.correlate(sig, sig, mode="full")
        center = len(sig) - 1
        # Look for a strong peak near lag=80.
        search_start = expected_period - 5
        search_end = expected_period + 5
        region = autocorr[center + search_start : center + search_end + 1]
        peak_lag = search_start + int(np.argmax(region))

        assert abs(peak_lag - expected_period) <= 2


class TestProtocolConformance:
    """Verify structural typing conformance."""

    def test_is_packet_loss_concealment(self) -> None:
        strategy = PitchRepeatConcealment()

        assert isinstance(strategy, PacketLossConcealment)
