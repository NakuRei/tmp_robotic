"""Tests for reference-available robotic segment detection."""

from __future__ import annotations

import warnings
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.io.wavfile import WavFileWarning

from robotic.audio.detection.reference_segment import (
    ReferenceSegmentDetector,
    compute_detection_metrics,
)
from robotic.audio.model import AudioContainer
from robotic.audio.processor import (
    AddWhiteNoiseSnrDb,
    AmplitudeQuantizer,
    AudioProcessor,
    AudioProcessorChain,
    ChannelVocoder,
    DelaySamples,
    LpcVocoder,
    RingModulator,
    SawtoothCarrier,
    SegmentProcessor,
    SpeechCodecDegrader,
    VoiceBandLimiter,
)

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.filterwarnings(
    "ignore:Chunk \\(non-data\\) not understood, skipping it\\.:"
    "scipy.io.wavfile.WavFileWarning"
)

_INTERVALS = ((0.40, 0.65), (1.20, 1.45))
_PRIMARY_FIXTURE = Path("data/sample_voice/02.male.wav")
_SECONDARY_FIXTURE = Path("data/sample_voice/seigen10byou_01.wav")
_FIXTURE_PATHS = (_PRIMARY_FIXTURE, _SECONDARY_FIXTURE)
_GLOBAL_DELAY_SEC = 0.015
_NOISE_SNR_DB = 40.0


@cache
def _load_audio_container(path: Path) -> AudioContainer:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        return AudioContainer.from_wav(path)


def _load_reference_signal(path: Path) -> tuple[np.ndarray, int]:
    audio = _load_audio_container(path)
    return audio.signal[:, 0].astype(np.float64), audio.sample_rate


def _build_ring_modulator() -> RingModulator:
    return RingModulator(80.0, mix=0.8)


def _build_channel_vocoder() -> ChannelVocoder:
    return ChannelVocoder(
        SawtoothCarrier(120.0),
        n_bands=10,
        mix=0.8,
    )


def _build_voice_band_limiter() -> VoiceBandLimiter:
    return VoiceBandLimiter(
        low_frequency_hz=300.0,
        high_frequency_hz=3400.0,
    )


def _build_amplitude_quantizer() -> AmplitudeQuantizer:
    return AmplitudeQuantizer(bits=3, mix=0.8)


def _build_lpc_vocoder() -> LpcVocoder:
    return LpcVocoder(
        prediction_order=16,
        frame_duration_ms=20.0,
        frame_hop_ms=10.0,
        pre_emphasis=0.95,
        mix=0.5,
    )


def _build_speech_codec_degrader() -> SpeechCodecDegrader:
    return SpeechCodecDegrader(
        prediction_order=12,
        frame_duration_ms=20.0,
        frame_hop_ms=10.0,
        voice_band_hz=(300.0, 3400.0),
        quantization_bits=6,
        pre_emphasis=0.95,
        mix=0.5,
    )


_DETECTABLE_PROCESSOR_FACTORIES = (
    pytest.param(_build_ring_modulator, id="ring_modulator"),
    pytest.param(_build_channel_vocoder, id="channel_vocoder"),
    pytest.param(_build_voice_band_limiter, id="voice_band_limiter"),
    pytest.param(_build_amplitude_quantizer, id="amplitude_quantizer"),
    pytest.param(_build_lpc_vocoder, id="lpc_vocoder"),
    pytest.param(_build_speech_codec_degrader, id="speech_codec_degrader"),
)


def _build_robotic_target(
    reference_path: Path,
    *,
    processor_factory: Callable[[], AudioProcessor] = _build_ring_modulator,
) -> tuple[np.ndarray, int]:
    audio = _load_audio_container(reference_path)
    processed = AudioProcessorChain(
        [
            SegmentProcessor(
                processor_factory(),
                start_sec=start_sec,
                end_sec=end_sec,
            )
            for start_sec, end_sec in _INTERVALS
        ]
    ).process(audio)
    return processed.signal[:, 0].astype(np.float64), processed.sample_rate


def _apply_delay(
    signal: np.ndarray,
    *,
    delay_samples: int,
    sample_rate: int,
) -> np.ndarray:
    delayed_audio = DelaySamples(delay_samples).process(
        AudioContainer(
            signal=signal.reshape(-1, 1),
            sample_rate=sample_rate,
        )
    )
    return delayed_audio.signal[:, 0]


def _apply_white_noise(
    signal: np.ndarray,
    *,
    snr_db: float,
    seed: int,
    sample_rate: int,
) -> np.ndarray:
    noisy_audio = AddWhiteNoiseSnrDb(
        snr_db,
        seed=seed,
    ).process(
        AudioContainer(
            signal=signal.reshape(-1, 1),
            sample_rate=sample_rate,
        )
    )
    return noisy_audio.signal[:, 0]


def _metrics_for_intervals(
    detector: ReferenceSegmentDetector,
    reference_signal: np.ndarray,
    target_signal: np.ndarray,
    *,
    sample_rate: int,
) -> tuple[float, float]:
    result = detector.detect_intervals(
        reference_signal,
        target_signal,
        sample_rate=sample_rate,
    )
    metrics = compute_detection_metrics(
        result.frame_score.frame_center_times_sec,
        result.detected_intervals_sec,
        _INTERVALS,
    )
    return metrics.precision, metrics.recall


class TestEstimateGlobalOffsetSamples:
    """Tests for global offset estimation on paired speech fixtures."""

    @pytest.mark.parametrize(
        "fixture_path",
        [_PRIMARY_FIXTURE, _SECONDARY_FIXTURE],
    )
    def test_detects_known_positive_delay_on_speech_fixture(
        self,
        fixture_path: Path,
    ) -> None:
        reference_signal, sample_rate = _load_reference_signal(fixture_path)
        delay_samples = round(sample_rate * _GLOBAL_DELAY_SEC)
        delayed_target = _apply_delay(
            reference_signal,
            delay_samples=delay_samples,
            sample_rate=sample_rate,
        )
        detector = ReferenceSegmentDetector()

        estimated_delay = detector.estimate_global_offset_samples(
            reference_signal,
            delayed_target,
            sample_rate=sample_rate,
        )

        allowed_error = round(
            detector.config.envelope_hop_sec * sample_rate
        )
        assert abs(estimated_delay - delay_samples) <= allowed_error


class TestDetectIntervals:
    """Tests for :meth:`ReferenceSegmentDetector.detect_intervals`."""

    @pytest.mark.parametrize("fixture_path", _FIXTURE_PATHS)
    def test_matches_ground_truth_on_real_speech_fixture(
        self,
        fixture_path: Path,
    ) -> None:
        reference_signal, sample_rate = _load_reference_signal(fixture_path)
        target_signal, _ = _build_robotic_target(fixture_path)
        detector = ReferenceSegmentDetector()

        precision, recall = _metrics_for_intervals(
            detector,
            reference_signal,
            target_signal,
            sample_rate=sample_rate,
        )

        assert precision >= 0.85
        assert recall >= 0.85

    @pytest.mark.parametrize(
        "processor_factory",
        _DETECTABLE_PROCESSOR_FACTORIES,
    )
    def test_detects_supported_robotic_processors_on_primary_fixture(
        self,
        processor_factory: Callable[[], AudioProcessor],
    ) -> None:
        reference_signal, sample_rate = _load_reference_signal(
            _PRIMARY_FIXTURE
        )
        target_signal, _ = _build_robotic_target(
            _PRIMARY_FIXTURE,
            processor_factory=processor_factory,
        )
        delayed_target = _apply_delay(
            target_signal,
            delay_samples=round(sample_rate * _GLOBAL_DELAY_SEC),
            sample_rate=sample_rate,
        )
        noisy_target = _apply_white_noise(
            delayed_target,
            snr_db=_NOISE_SNR_DB,
            seed=0,
            sample_rate=sample_rate,
        )
        detector = ReferenceSegmentDetector()

        precision, recall = _metrics_for_intervals(
            detector,
            reference_signal,
            noisy_target,
            sample_rate=sample_rate,
        )

        assert precision >= 0.80
        assert recall >= 0.80

    @pytest.mark.parametrize("fixture_path", _FIXTURE_PATHS)
    def test_remains_stable_with_global_offset(
        self,
        fixture_path: Path,
    ) -> None:
        reference_signal, sample_rate = _load_reference_signal(fixture_path)
        target_signal, _ = _build_robotic_target(fixture_path)
        delayed_target = _apply_delay(
            target_signal,
            delay_samples=round(sample_rate * _GLOBAL_DELAY_SEC),
            sample_rate=sample_rate,
        )
        detector = ReferenceSegmentDetector()

        precision, recall = _metrics_for_intervals(
            detector,
            reference_signal,
            delayed_target,
            sample_rate=sample_rate,
        )

        assert precision >= 0.83
        assert recall >= 0.83

    @pytest.mark.parametrize("fixture_path", _FIXTURE_PATHS)
    def test_remains_stable_with_noise(
        self,
        fixture_path: Path,
    ) -> None:
        reference_signal, sample_rate = _load_reference_signal(fixture_path)
        target_signal, _ = _build_robotic_target(fixture_path)
        delayed_target = _apply_delay(
            target_signal,
            delay_samples=round(sample_rate * _GLOBAL_DELAY_SEC),
            sample_rate=sample_rate,
        )
        noisy_target = _apply_white_noise(
            delayed_target,
            snr_db=_NOISE_SNR_DB,
            seed=0,
            sample_rate=sample_rate,
        )
        detector = ReferenceSegmentDetector()

        precision, recall = _metrics_for_intervals(
            detector,
            reference_signal,
            noisy_target,
            sample_rate=sample_rate,
        )

        assert precision >= 0.80
        assert recall >= 0.83

    @pytest.mark.parametrize("fixture_path", _FIXTURE_PATHS)
    def test_does_not_flag_entire_signal_for_gain_only_change(
        self,
        fixture_path: Path,
    ) -> None:
        reference_signal, sample_rate = _load_reference_signal(fixture_path)
        gain_only_target = _apply_delay(
            reference_signal * 1.1,
            delay_samples=round(sample_rate * _GLOBAL_DELAY_SEC),
            sample_rate=sample_rate,
        )
        detector = ReferenceSegmentDetector()

        result = detector.detect_intervals(
            reference_signal,
            gain_only_target,
            sample_rate=sample_rate,
        )

        assert result.detected_intervals_sec == []

    def test_generalizes_to_second_speech_fixture(self) -> None:
        reference_signal, sample_rate = _load_reference_signal(
            _SECONDARY_FIXTURE
        )
        target_signal, _ = _build_robotic_target(_SECONDARY_FIXTURE)
        delayed_target = _apply_delay(
            target_signal,
            delay_samples=round(sample_rate * _GLOBAL_DELAY_SEC),
            sample_rate=sample_rate,
        )
        noisy_target = _apply_white_noise(
            delayed_target,
            snr_db=_NOISE_SNR_DB,
            seed=0,
            sample_rate=sample_rate,
        )
        detector = ReferenceSegmentDetector()

        precision, recall = _metrics_for_intervals(
            detector,
            reference_signal,
            noisy_target,
            sample_rate=sample_rate,
        )

        assert precision >= 0.85
        assert recall >= 0.85
