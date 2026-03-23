"""Tests for LPC frame analysis."""

import numpy as np

from robotic.audio.speech.analyze import analyze_lpc_frames

SAMPLE_RATE = 16000


class TestAnalyzeLpcFrames:
    """Tests for :func:`analyze_lpc_frames`."""

    def test_analyze_lpc_frames_returns_stable_coefficients_for_voiced_input(
        self,
    ) -> None:
        duration_sec = 0.2
        n_samples = int(SAMPLE_RATE * duration_sec)
        time = np.arange(n_samples) / SAMPLE_RATE
        signal = np.sin(2.0 * np.pi * 180.0 * time).astype(np.float64)

        analyses = analyze_lpc_frames(
            signal,
            sample_rate=SAMPLE_RATE,
            prediction_order=12,
            frame_size=320,
            hop_size=160,
            pre_emphasis=0.95,
        )

        assert len(analyses) > 0
        assert any(analysis.is_voiced for analysis in analyses)
        for analysis in analyses:
            assert analysis.coefficients.shape == (12,)
            assert np.all(np.isfinite(analysis.coefficients))
            assert np.isfinite(analysis.gain)

    def test_analyze_lpc_frames_marks_noise_as_unvoiced(self) -> None:
        rng = np.random.default_rng(0)
        signal = rng.standard_normal(3200).astype(np.float64)

        analyses = analyze_lpc_frames(
            signal,
            sample_rate=SAMPLE_RATE,
            prediction_order=12,
            frame_size=320,
            hop_size=160,
            pre_emphasis=0.95,
        )

        voiced_count = sum(analysis.is_voiced for analysis in analyses)
        assert voiced_count <= len(analyses) // 3

