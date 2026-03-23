"""Tests for speech voicing helpers."""

import numpy as np

from robotic.audio.speech.voicing import (
    estimate_pitch_period_samples,
    is_voiced_frame,
)

SAMPLE_RATE = 16000


class TestEstimatePitchPeriodSamples:
    """Tests for :func:`estimate_pitch_period_samples`."""

    def test_pitch_estimation_detects_known_periodic_frame_within_tolerance(
        self,
    ) -> None:
        frequency_hz = 200.0
        n_samples = 320
        time = np.arange(n_samples) / SAMPLE_RATE
        frame = np.sin(2.0 * np.pi * frequency_hz * time)

        pitch_period = estimate_pitch_period_samples(
            frame,
            sample_rate=SAMPLE_RATE,
        )

        assert pitch_period is not None
        assert abs(pitch_period - 80) <= 2


class TestIsVoicedFrame:
    """Tests for :func:`is_voiced_frame`."""

    def test_voicing_decision_separates_periodic_and_noise_frames(
        self,
    ) -> None:
        time = np.arange(320) / SAMPLE_RATE
        periodic = np.sin(2.0 * np.pi * 180.0 * time)
        noise = np.random.default_rng(1234).standard_normal(320)

        periodic_voiced, periodic_pitch = is_voiced_frame(
            periodic,
            sample_rate=SAMPLE_RATE,
        )
        noise_voiced, noise_pitch = is_voiced_frame(
            noise,
            sample_rate=SAMPLE_RATE,
        )

        assert periodic_voiced is True
        assert periodic_pitch is not None
        assert noise_voiced is False
        assert noise_pitch is None

