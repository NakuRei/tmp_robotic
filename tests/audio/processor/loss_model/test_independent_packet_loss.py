"""Tests for IndependentPacketLoss."""

import numpy as np
import pytest

from robotic.audio.processor.loss_model import (
    IndependentPacketLoss,
    PacketLossModel,
)


class TestInit:
    """Tests for constructor validation."""

    def test_rejects_loss_rate_below_zero(self) -> None:
        with pytest.raises(ValueError, match="loss_rate"):
            IndependentPacketLoss(loss_rate=-0.1)

    def test_rejects_loss_rate_above_one(self) -> None:
        with pytest.raises(ValueError, match="loss_rate"):
            IndependentPacketLoss(loss_rate=1.1)

    def test_accepts_boundary_values(self) -> None:
        IndependentPacketLoss(loss_rate=0.0)
        IndependentPacketLoss(loss_rate=1.0)


class TestGenerateLossMask:
    """Tests for :meth:`IndependentPacketLoss.generate_loss_mask`."""

    def test_returns_bool_array(self) -> None:
        model = IndependentPacketLoss(loss_rate=0.5, seed=0)

        mask = model.generate_loss_mask(10)

        assert mask.dtype == np.bool_

    def test_returns_correct_shape(self) -> None:
        model = IndependentPacketLoss(loss_rate=0.5, seed=0)

        mask = model.generate_loss_mask(42)

        assert mask.shape == (42,)

    def test_all_lost_when_rate_is_one(self) -> None:
        model = IndependentPacketLoss(loss_rate=1.0, seed=0)

        mask = model.generate_loss_mask(100)

        assert np.all(mask)

    def test_none_lost_when_rate_is_zero(self) -> None:
        model = IndependentPacketLoss(loss_rate=0.0, seed=0)

        mask = model.generate_loss_mask(100)

        assert not np.any(mask)

    def test_reproducible_with_same_seed(self) -> None:
        a = IndependentPacketLoss(loss_rate=0.3, seed=42)
        b = IndependentPacketLoss(loss_rate=0.3, seed=42)

        assert np.array_equal(
            a.generate_loss_mask(100),
            b.generate_loss_mask(100),
        )


class TestProtocolConformance:
    """Verify structural typing conformance."""

    def test_is_packet_loss_model(self) -> None:
        model = IndependentPacketLoss(loss_rate=0.1)

        assert isinstance(model, PacketLossModel)
