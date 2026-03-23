"""Tests for LPC frame synthesis."""

import numpy as np

from robotic.audio.speech.model import LpcFrameAnalysis
from robotic.audio.speech.synthesize import synthesize_lpc_frames

SAMPLE_RATE = 16000


class TestSynthesizeLpcFrames:
    """Tests for :func:`synthesize_lpc_frames`."""

    def test_synthesize_lpc_frames_returns_requested_output_length(
        self,
    ) -> None:
        analyses = [
            LpcFrameAnalysis(
                coefficients=np.array([0.5, -0.1], dtype=np.float64),
                gain=0.1,
                is_voiced=True,
                pitch_period_samples=80,
            )
        ]

        synthesized = synthesize_lpc_frames(
            analyses,
            sample_rate=SAMPLE_RATE,
            frame_size=320,
            hop_size=160,
            output_length=500,
        )

        assert len(synthesized) == 500

    def test_synthesize_lpc_frames_produces_finite_signal_for_mixed_voicing(
        self,
    ) -> None:
        analyses = [
            LpcFrameAnalysis(
                coefficients=np.array([0.4, -0.2], dtype=np.float64),
                gain=0.1,
                is_voiced=True,
                pitch_period_samples=90,
            ),
            LpcFrameAnalysis(
                coefficients=np.array([0.2, 0.1], dtype=np.float64),
                gain=0.05,
                is_voiced=False,
                pitch_period_samples=None,
            ),
        ]

        synthesized = synthesize_lpc_frames(
            analyses,
            sample_rate=SAMPLE_RATE,
            frame_size=320,
            hop_size=160,
            output_length=640,
        )

        assert np.all(np.isfinite(synthesized))
        assert np.any(np.abs(synthesized) > 0.0)

