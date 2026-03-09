"""Tests for GilbertElliottPacketLoss."""

import numpy as np
import pytest

from robotic.audio.processor.loss_model import (
    GilbertElliottPacketLoss,
    PacketLossModel,
)


class TestInit:
    """Tests for constructor validation."""

    def test_rejects_loss_rate_zero(self) -> None:
        with pytest.raises(ValueError, match="loss_rate"):
            GilbertElliottPacketLoss(loss_rate=0.0)

    def test_rejects_loss_rate_one(self) -> None:
        with pytest.raises(ValueError, match="loss_rate"):
            GilbertElliottPacketLoss(loss_rate=1.0)

    def test_rejects_negative_loss_rate(self) -> None:
        with pytest.raises(ValueError, match="loss_rate"):
            GilbertElliottPacketLoss(loss_rate=-0.1)

    def test_rejects_burst_length_below_one(self) -> None:
        with pytest.raises(ValueError, match="mean_burst_length"):
            GilbertElliottPacketLoss(loss_rate=0.1, mean_burst_length=0.5)


class TestGenerateLossMask:
    """Tests for :meth:`GilbertElliottPacketLoss.generate_loss_mask`."""

    def test_returns_bool_array(self) -> None:
        model = GilbertElliottPacketLoss(loss_rate=0.1, seed=0)

        mask = model.generate_loss_mask(100)

        assert mask.dtype == np.bool_

    def test_returns_correct_shape(self) -> None:
        model = GilbertElliottPacketLoss(loss_rate=0.1, seed=0)

        mask = model.generate_loss_mask(42)

        assert mask.shape == (42,)

    def test_reproducible_with_same_seed(self) -> None:
        a = GilbertElliottPacketLoss(loss_rate=0.1, seed=99)
        b = GilbertElliottPacketLoss(loss_rate=0.1, seed=99)

        assert np.array_equal(
            a.generate_loss_mask(200),
            b.generate_loss_mask(200),
        )

    def test_produces_bursts(self) -> None:
        """Verify consecutive losses occur (burst behaviour)."""
        model = GilbertElliottPacketLoss(
            loss_rate=0.15,
            mean_burst_length=5.0,
            seed=42,
        )

        mask = model.generate_loss_mask(2000)
        lost_indices = np.where(mask)[0]

        if len(lost_indices) < 2:
            pytest.skip("No losses generated in this run")

        consecutive_diffs = np.diff(lost_indices)
        has_consecutive = np.any(consecutive_diffs == 1)
        assert has_consecutive, (
            "Expected consecutive lost frames (bursts) but none were found."
        )

    def test_average_loss_rate_approximately_correct(
        self,
    ) -> None:
        """Verify long-run loss rate is near the requested value."""
        target = 0.10
        model = GilbertElliottPacketLoss(loss_rate=target, seed=123)

        mask = model.generate_loss_mask(200_000)
        observed = float(mask.mean())

        assert abs(observed - target) < 0.03, (
            f"Expected ~{target}, got {observed:.4f}"
        )


class TestProtocolConformance:
    """Verify structural typing conformance."""

    def test_is_packet_loss_model(self) -> None:
        model = GilbertElliottPacketLoss(loss_rate=0.1)

        assert isinstance(model, PacketLossModel)
