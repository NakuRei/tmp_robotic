"""Tests for no-reference robotic segment detection."""

from __future__ import annotations

import warnings
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy.io.wavfile import WavFileWarning

from robotic.audio.detection.no_reference_segment import (
    NoReferenceCalibrationClip,
    NoReferenceSegmentDetector,
)
from robotic.audio.detection.reference_segment import (
    compute_detection_metrics,
)
from robotic.audio.model import AudioContainer
from robotic.audio.processor.carrier import SawtoothCarrier
from robotic.audio.processor.gain import GainDb
from robotic.audio.processor.ring_modulator import RingModulator
from robotic.audio.processor.vocoder import ChannelVocoder
from robotic.audio.processor.white_noise import AddWhiteNoiseSnrDb
from robotic.audio.processor.wrapper import SegmentProcessor

pytestmark = pytest.mark.filterwarnings(
    "ignore:Chunk \\(non-data\\) not understood, skipping it\\.:"
    "scipy.io.wavfile.WavFileWarning"
)

_FIXTURE_PATHS = (
    Path("data/sample_voice/02.femal.wav"),
    Path("data/sample_voice/02.male.wav"),
    Path("data/sample_voice/seigen10byou_01.wav"),
)
_POSITIVE_CALIBRATION_MIXES = (1.0, 0.3)
_RING_PRIMARY_FIXTURE = Path("data/sample_voice/02.femal.wav")
_VOCODER_PRIMARY_FIXTURE = Path("data/sample_voice/02.male.wav")
_SECOND_SAMPLE_RATE_FIXTURE = Path("data/sample_voice/seigen10byou_01.wav")


@cache
def _load_audio_container(path: Path) -> AudioContainer:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        return AudioContainer.from_wav(path)


def _processing_intervals(
    duration_sec: float,
) -> tuple[tuple[float, float], ...]:
    return (
        (duration_sec * 0.18, duration_sec * 0.33),
        (duration_sec * 0.56, duration_sec * 0.74),
    )


def _load_signal(path: Path) -> tuple[np.ndarray, int]:
    audio = _load_audio_container(path)
    return audio.signal[:, 0].astype(np.float64), audio.sample_rate


def _apply_ring_modulation(
    path: Path,
    *,
    mix: float = 1.0,
) -> tuple[np.ndarray, int, tuple[tuple[float, float], ...]]:
    audio = _load_audio_container(path)
    intervals_sec = _processing_intervals(audio.duration_sec)
    processed = audio
    for start_sec, end_sec in intervals_sec:
        processed = SegmentProcessor(
            RingModulator(120.0, mix=mix),
            start_sec=start_sec,
            end_sec=end_sec,
        ).process(processed)
    return (
        processed.signal[:, 0].astype(np.float64),
        processed.sample_rate,
        intervals_sec,
    )


def _apply_vocoder(
    path: Path,
    *,
    mix: float = 1.0,
) -> tuple[np.ndarray, int, tuple[tuple[float, float], ...]]:
    audio = _load_audio_container(path)
    intervals_sec = _processing_intervals(audio.duration_sec)
    processed = audio
    vocoder = ChannelVocoder(
        SawtoothCarrier(120.0),
        n_bands=10,
        mix=mix,
    )
    for start_sec, end_sec in intervals_sec:
        processed = SegmentProcessor(
            vocoder,
            start_sec=start_sec,
            end_sec=end_sec,
        ).process(processed)
    return (
        processed.signal[:, 0].astype(np.float64),
        processed.sample_rate,
        intervals_sec,
    )


def _apply_gain_only(path: Path) -> tuple[np.ndarray, int]:
    audio = _load_audio_container(path)
    processed = GainDb(2.0).process(audio)
    return processed.signal[:, 0].astype(np.float64), processed.sample_rate


def _apply_white_noise(path: Path) -> tuple[np.ndarray, int]:
    audio = _load_audio_container(path)
    processed = AddWhiteNoiseSnrDb(40.0, seed=0).process(audio)
    return processed.signal[:, 0].astype(np.float64), processed.sample_rate


def _build_calibration_clips() -> list[NoReferenceCalibrationClip]:
    clips: list[NoReferenceCalibrationClip] = []
    for fixture_path in _FIXTURE_PATHS:
        clean_signal, sample_rate = _load_signal(fixture_path)
        gain_signal, _ = _apply_gain_only(fixture_path)
        noise_signal, _ = _apply_white_noise(fixture_path)
        for mix in _POSITIVE_CALIBRATION_MIXES:
            ring_signal, _, ring_intervals_sec = _apply_ring_modulation(
                fixture_path,
                mix=mix,
            )
            vocoder_signal, _, vocoder_intervals_sec = _apply_vocoder(
                fixture_path,
                mix=mix,
            )
            clips.extend(
                [
                    NoReferenceCalibrationClip(
                        signal=ring_signal,
                        sample_rate=sample_rate,
                        positive_intervals_sec=ring_intervals_sec,
                    ),
                    NoReferenceCalibrationClip(
                        signal=vocoder_signal,
                        sample_rate=sample_rate,
                        positive_intervals_sec=vocoder_intervals_sec,
                    ),
                ]
            )
        clips.extend(
            [
                NoReferenceCalibrationClip(
                    signal=clean_signal,
                    sample_rate=sample_rate,
                ),
                NoReferenceCalibrationClip(
                    signal=gain_signal,
                    sample_rate=sample_rate,
                ),
                NoReferenceCalibrationClip(
                    signal=noise_signal,
                    sample_rate=sample_rate,
                ),
            ]
        )
    return clips


def _metrics_for_intervals(
    detector: NoReferenceSegmentDetector,
    signal: np.ndarray,
    *,
    sample_rate: int,
    intervals_sec: tuple[tuple[float, float], ...],
) -> tuple[float, float]:
    result = detector.detect_intervals(
        signal,
        sample_rate=sample_rate,
    )
    metrics = compute_detection_metrics(
        result.frame_score.frame_center_times_sec,
        result.detected_intervals_sec,
        intervals_sec,
    )
    return metrics.precision, metrics.recall


@pytest.fixture(scope="module")
def calibrated_detector() -> NoReferenceSegmentDetector:
    """Return a detector calibrated on sample_voice synthetic fixtures."""
    return NoReferenceSegmentDetector.from_calibration_clips(
        _build_calibration_clips()
    )


class TestCalibrate:
    """Tests for detector calibration."""

    def test_requires_positive_frames(self) -> None:
        signal, sample_rate = _load_signal(_RING_PRIMARY_FIXTURE)
        detector = NoReferenceSegmentDetector()

        with pytest.raises(
            ValueError,
            match="must contain positive frames",
        ):
            detector.calibrate(
                [
                    NoReferenceCalibrationClip(
                        signal=signal,
                        sample_rate=sample_rate,
                    )
                ]
            )


class TestDetectIntervals:
    """Tests for :meth:`NoReferenceSegmentDetector.detect_intervals`."""

    def test_raises_when_detector_is_not_calibrated(self) -> None:
        signal, sample_rate = _load_signal(_RING_PRIMARY_FIXTURE)
        detector = NoReferenceSegmentDetector()

        with pytest.raises(
            ValueError,
            match="detector is not calibrated",
        ):
            detector.detect_intervals(signal, sample_rate=sample_rate)

    def test_matches_ring_ground_truth_on_primary_fixture(
        self,
        calibrated_detector: NoReferenceSegmentDetector,
    ) -> None:
        signal, sample_rate, intervals_sec = _apply_ring_modulation(
            _RING_PRIMARY_FIXTURE
        )

        precision, recall = _metrics_for_intervals(
            calibrated_detector,
            signal,
            sample_rate=sample_rate,
            intervals_sec=intervals_sec,
        )

        assert precision >= 0.95
        assert recall >= 0.55

    def test_matches_ring_ground_truth_on_primary_fixture_at_mix_0_3(
        self,
        calibrated_detector: NoReferenceSegmentDetector,
    ) -> None:
        signal, sample_rate, intervals_sec = _apply_ring_modulation(
            _RING_PRIMARY_FIXTURE,
            mix=0.3,
        )

        precision, recall = _metrics_for_intervals(
            calibrated_detector,
            signal,
            sample_rate=sample_rate,
            intervals_sec=intervals_sec,
        )

        assert precision >= 0.98
        assert recall >= 0.85

    def test_matches_vocoder_ground_truth_on_primary_fixture(
        self,
        calibrated_detector: NoReferenceSegmentDetector,
    ) -> None:
        signal, sample_rate, intervals_sec = _apply_vocoder(
            _VOCODER_PRIMARY_FIXTURE
        )

        precision, recall = _metrics_for_intervals(
            calibrated_detector,
            signal,
            sample_rate=sample_rate,
            intervals_sec=intervals_sec,
        )

        assert precision >= 0.95
        assert recall >= 0.85

    def test_matches_vocoder_ground_truth_on_primary_fixture_at_mix_0_3(
        self,
        calibrated_detector: NoReferenceSegmentDetector,
    ) -> None:
        signal, sample_rate, intervals_sec = _apply_vocoder(
            _VOCODER_PRIMARY_FIXTURE,
            mix=0.3,
        )

        precision, recall = _metrics_for_intervals(
            calibrated_detector,
            signal,
            sample_rate=sample_rate,
            intervals_sec=intervals_sec,
        )

        assert precision >= 0.98
        assert recall >= 0.84

    def test_supports_second_sample_rate_fixture(
        self,
        calibrated_detector: NoReferenceSegmentDetector,
    ) -> None:
        signal, sample_rate, intervals_sec = _apply_vocoder(
            _SECOND_SAMPLE_RATE_FIXTURE
        )

        precision, recall = _metrics_for_intervals(
            calibrated_detector,
            signal,
            sample_rate=sample_rate,
            intervals_sec=intervals_sec,
        )

        assert precision >= 0.94
        assert recall >= 0.75

    def test_supports_second_sample_rate_fixture_at_mix_0_3(
        self,
        calibrated_detector: NoReferenceSegmentDetector,
    ) -> None:
        signal, sample_rate, intervals_sec = _apply_vocoder(
            _SECOND_SAMPLE_RATE_FIXTURE,
            mix=0.3,
        )

        precision, recall = _metrics_for_intervals(
            calibrated_detector,
            signal,
            sample_rate=sample_rate,
            intervals_sec=intervals_sec,
        )

        assert precision >= 0.98
        assert recall >= 0.83

    @pytest.mark.parametrize(
        ("fixture_path", "variant"),
        [
            (_RING_PRIMARY_FIXTURE, "clean"),
            (_RING_PRIMARY_FIXTURE, "gain"),
            (_VOCODER_PRIMARY_FIXTURE, "noise"),
            (_SECOND_SAMPLE_RATE_FIXTURE, "clean"),
        ],
    )
    def test_does_not_flag_clean_or_simple_negative_variants(
        self,
        calibrated_detector: NoReferenceSegmentDetector,
        fixture_path: Path,
        variant: str,
    ) -> None:
        signal: np.ndarray
        sample_rate: int
        if variant == "clean":
            signal, sample_rate = _load_signal(fixture_path)
        elif variant == "gain":
            signal, sample_rate = _apply_gain_only(fixture_path)
        elif variant == "noise":
            signal, sample_rate = _apply_white_noise(fixture_path)
        else:  # pragma: no cover
            raise AssertionError(f"unexpected variant: {variant}")

        result = calibrated_detector.detect_intervals(
            signal,
            sample_rate=sample_rate,
        )

        assert result.detected_intervals_sec == []
