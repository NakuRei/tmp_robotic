"""Tests for SilenceConcealment."""

import numpy as np

from robotic.audio.processor.concealment import (
    PacketLossConcealment,
    SilenceConcealment,
)


class TestConceal:
    """Tests for :meth:`SilenceConcealment.conceal`."""

    def test_returns_zeros(self) -> None:
        strategy = SilenceConcealment()
        frame = np.ones((320, 1), dtype=np.float32)

        result = strategy.conceal(
            last_good_frame=frame,
            actual_size=320,
            sample_rate=16000,
            consecutive_loss_count=1,
        )

        assert np.all(result == 0.0)

    def test_returns_correct_shape(self) -> None:
        strategy = SilenceConcealment()
        frame = np.ones((320, 2), dtype=np.float32)

        result = strategy.conceal(
            last_good_frame=frame,
            actual_size=160,
            sample_rate=16000,
            consecutive_loss_count=1,
        )

        assert result.shape == (160, 2)

    def test_preserves_dtype(self) -> None:
        strategy = SilenceConcealment()
        frame = np.ones((320, 1), dtype=np.float64)

        result = strategy.conceal(
            last_good_frame=frame,
            actual_size=320,
            sample_rate=16000,
            consecutive_loss_count=1,
        )

        assert result.dtype == np.float64


class TestProtocolConformance:
    """Verify structural typing conformance."""

    def test_is_packet_loss_concealment(self) -> None:
        strategy = SilenceConcealment()

        assert isinstance(strategy, PacketLossConcealment)
