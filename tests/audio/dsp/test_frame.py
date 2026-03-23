"""Tests for frame slicing and overlap-add helpers."""

import numpy as np

from robotic.audio.dsp.frame import frame_signal, overlap_add


class TestFrameSignal:
    """Tests for :func:`frame_signal`."""

    def test_frame_signal_and_overlap_add_round_trip_preserves_length(
        self,
    ) -> None:
        signal = np.linspace(-1.0, 1.0, 96, dtype=np.float64)
        window = np.hamming(32).astype(np.float64)

        frames = frame_signal(
            signal,
            frame_size=32,
            hop_size=16,
            window=window,
        )
        reconstructed = overlap_add(
            frames,
            hop_size=16,
            window=window,
            output_length=len(signal),
        )

        assert len(reconstructed) == len(signal)
        np.testing.assert_allclose(reconstructed, signal, atol=1e-10)


class TestOverlapAdd:
    """Tests for :func:`overlap_add`."""

    def test_overlap_add_with_window_normalization_restores_constant_signal(
        self,
    ) -> None:
        signal = np.ones(80, dtype=np.float64)
        window = np.hamming(20).astype(np.float64)

        frames = frame_signal(
            signal,
            frame_size=20,
            hop_size=10,
            window=window,
        )
        reconstructed = overlap_add(
            frames,
            hop_size=10,
            window=window,
            output_length=len(signal),
        )

        np.testing.assert_allclose(reconstructed, signal, atol=1e-10)

