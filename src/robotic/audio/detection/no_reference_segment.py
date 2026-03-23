"""Calibration-based no-reference robotic segment detection."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, cast, final

import librosa
import numpy as np

from robotic.audio.analysis.spectral import (
    spectral_flatness as compute_spectral_flatness,
)
from robotic.audio.validate import validate_floating_array

if TYPE_CHECKING:
    from collections.abc import Sequence

_EPSILON = 1.0e-8
_DISTANCE_BATCH_SIZE = 256


@dataclasses.dataclass(frozen=True)
class NoReferenceSegmentDetectionConfig:
    """Configuration for no-reference robotic segment detection.

    Parameters
    ----------
    frame_length_sec : float
        Analysis frame length used for frame-level acoustic features.
    hop_length_sec : float
        Hop length between adjacent analysis frames.
    n_mfcc : int
        Number of MFCC coefficients appended to the feature vector.
    yin_fmin_hz : float
        Lower bound for frame-wise YIN pitch estimation.
    yin_fmax_hz : float
        Upper bound for frame-wise YIN pitch estimation.
    negative_threshold_quantile : float
        Quantile of negative calibration scores used as the seed
        threshold.
    grow_threshold_ratio : float
        Ratio used to derive the hysteresis grow threshold from the seed
        threshold.
    smoothing_frames : int
        Width of the moving-average smoother applied to frame scores.
    minimum_interval_sec : float
        Minimum detected interval duration to keep.
    positive_bank_size : int
        Maximum number of positive exemplar frames retained after
        calibration.
    negative_bank_size : int
        Maximum number of negative exemplar frames retained after
        calibration.
    """

    frame_length_sec: float = 0.04
    hop_length_sec: float = 0.01
    n_mfcc: int = 8
    yin_fmin_hz: float = 80.0
    yin_fmax_hz: float = 400.0
    negative_threshold_quantile: float = 0.97
    grow_threshold_ratio: float = 0.65
    smoothing_frames: int = 7
    minimum_interval_sec: float = 0.12
    positive_bank_size: int = 300
    negative_bank_size: int = 600

    def __post_init__(self) -> None:
        """Validate configuration values."""
        _validate_positive(self.frame_length_sec, name="frame_length_sec")
        _validate_positive(self.hop_length_sec, name="hop_length_sec")
        if self.n_mfcc < 1:
            raise ValueError(f"n_mfcc must be at least 1, got {self.n_mfcc}.")
        _validate_positive(self.yin_fmin_hz, name="yin_fmin_hz")
        _validate_positive(self.yin_fmax_hz, name="yin_fmax_hz")
        if self.yin_fmax_hz <= self.yin_fmin_hz:
            raise ValueError(
                "yin_fmax_hz must be greater than yin_fmin_hz."
            )
        _validate_quantile(
            self.negative_threshold_quantile,
            name="negative_threshold_quantile",
        )
        if not (0.0 < self.grow_threshold_ratio <= 1.0):
            raise ValueError(
                "grow_threshold_ratio must be in (0.0, 1.0], "
                f"got {self.grow_threshold_ratio!r}."
            )
        if self.smoothing_frames < 1:
            raise ValueError(
                "smoothing_frames must be at least 1, "
                f"got {self.smoothing_frames}."
            )
        _validate_positive(
            self.minimum_interval_sec,
            name="minimum_interval_sec",
        )
        if self.positive_bank_size < 1:
            raise ValueError(
                "positive_bank_size must be at least 1, "
                f"got {self.positive_bank_size}."
            )
        if self.negative_bank_size < 1:
            raise ValueError(
                "negative_bank_size must be at least 1, "
                f"got {self.negative_bank_size}."
            )


@dataclasses.dataclass(frozen=True)
class NoReferenceCalibrationClip:
    """Labeled clip used to calibrate the no-reference detector."""

    signal: np.ndarray
    sample_rate: int
    positive_intervals_sec: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        """Validate calibration data."""
        _validate_sample_rate(self.sample_rate)
        _validate_mono_signal(self.signal, name="signal")
        _validate_intervals(self.positive_intervals_sec)


@dataclasses.dataclass(frozen=True)
class NoReferenceCalibration:
    """Calibration artifacts used by the no-reference detector."""

    feature_mean: np.ndarray
    feature_scale: np.ndarray
    positive_bank: np.ndarray
    negative_bank: np.ndarray
    seed_threshold: float
    grow_threshold: float


@dataclasses.dataclass(frozen=True)
class FrameRoboticnessScore:
    """Frame-wise roboticness score and hysteresis masks."""

    frame_center_times_sec: np.ndarray
    roboticness_score: np.ndarray
    seed_threshold: float
    grow_threshold: float
    seed_frames: np.ndarray
    grown_frames: np.ndarray


@dataclasses.dataclass(frozen=True)
class NoReferenceSegmentDetectionResult:
    """Detection output for one no-reference target signal."""

    frame_score: FrameRoboticnessScore
    detected_intervals_sec: list[tuple[float, float]]


@final
class NoReferenceSegmentDetector:
    """Detect robotic intervals from target audio alone.

    The detector is calibrated from labeled synthetic examples. During
    inference it only needs the target audio:

    1. Extract frame-level acoustic features.
    2. Standardize them with negative-class calibration statistics.
    3. Compare each frame to positive and negative exemplar banks.
    4. Convert frame scores to intervals via hysteresis thresholding.
    """

    def __init__(
        self,
        config: NoReferenceSegmentDetectionConfig | None = None,
        *,
        calibration: NoReferenceCalibration | None = None,
    ) -> None:
        """Initialize the detector."""
        self._config = (
            config
            if config is not None
            else NoReferenceSegmentDetectionConfig()
        )
        self._calibration = calibration

    @property
    def config(self) -> NoReferenceSegmentDetectionConfig:
        """Return the detector configuration."""
        return self._config

    @property
    def calibration(self) -> NoReferenceCalibration | None:
        """Return the current detector calibration."""
        return self._calibration

    @classmethod
    def from_calibration_clips(
        cls,
        calibration_clips: Sequence[NoReferenceCalibrationClip],
        *,
        config: NoReferenceSegmentDetectionConfig | None = None,
    ) -> NoReferenceSegmentDetector:
        """Build a detector calibrated from labeled clips."""
        detector = cls(config)
        detector.calibrate(calibration_clips)
        return detector

    def calibrate(
        self,
        calibration_clips: Sequence[NoReferenceCalibrationClip],
    ) -> NoReferenceCalibration:
        """Calibrate the detector from labeled synthetic clips."""
        calibration = _build_calibration(
            calibration_clips,
            config=self._config,
        )
        self._calibration = calibration
        return calibration

    def detect_intervals(
        self,
        target_signal: np.ndarray,
        *,
        sample_rate: int,
    ) -> NoReferenceSegmentDetectionResult:
        """Detect robotic intervals from target audio only."""
        calibration = self._require_calibration()
        signal = _validate_mono_signal(target_signal, name="target_signal")
        _validate_sample_rate(sample_rate)

        frame_times_sec, feature_matrix = _extract_frame_features(
            signal,
            sample_rate=sample_rate,
            config=self._config,
        )
        standardized_features = _standardize_features(
            feature_matrix,
            mean=calibration.feature_mean,
            scale=calibration.feature_scale,
        )
        roboticness_score = _compute_frame_scores(
            standardized_features,
            positive_bank=calibration.positive_bank,
            negative_bank=calibration.negative_bank,
        )
        smoothed_score = _smooth_score(
            roboticness_score,
            smoothing_frames=self._config.smoothing_frames,
        )
        seed_frames = smoothed_score >= calibration.seed_threshold
        grown_frames = _hysteresis_threshold(
            smoothed_score,
            seed_threshold=calibration.seed_threshold,
            grow_threshold=calibration.grow_threshold,
        )
        detected_intervals_sec = _merge_detected_frames_to_intervals(
            frame_times_sec,
            grown_frames,
            hop_length_sec=self._config.hop_length_sec,
            minimum_interval_sec=self._config.minimum_interval_sec,
        )
        frame_score = FrameRoboticnessScore(
            frame_center_times_sec=frame_times_sec,
            roboticness_score=smoothed_score,
            seed_threshold=calibration.seed_threshold,
            grow_threshold=calibration.grow_threshold,
            seed_frames=seed_frames,
            grown_frames=grown_frames,
        )
        return NoReferenceSegmentDetectionResult(
            frame_score=frame_score,
            detected_intervals_sec=detected_intervals_sec,
        )

    def _require_calibration(self) -> NoReferenceCalibration:
        calibration = self._calibration
        if calibration is None:
            raise ValueError(
                "detector is not calibrated; call calibrate(...) first."
            )
        return calibration


def _build_calibration(
    calibration_clips: Sequence[NoReferenceCalibrationClip],
    *,
    config: NoReferenceSegmentDetectionConfig,
) -> NoReferenceCalibration:
    if not calibration_clips:
        raise ValueError("calibration_clips must not be empty.")

    positive_features: list[np.ndarray] = []
    negative_features: list[np.ndarray] = []
    for clip in calibration_clips:
        frame_times_sec, feature_matrix = _extract_frame_features(
            clip.signal,
            sample_rate=clip.sample_rate,
            config=config,
        )
        positive_mask = _frames_from_intervals(
            frame_times_sec,
            clip.positive_intervals_sec,
        )
        if np.any(positive_mask):
            positive_features.append(feature_matrix[positive_mask])
        if np.any(~positive_mask):
            negative_features.append(feature_matrix[~positive_mask])

    if not positive_features:
        raise ValueError("calibration_clips must contain positive frames.")
    if not negative_features:
        raise ValueError("calibration_clips must contain negative frames.")

    positive_matrix = np.vstack(positive_features)
    negative_matrix = np.vstack(negative_features)
    feature_mean = np.mean(negative_matrix, axis=0)
    feature_scale = np.std(negative_matrix, axis=0) + _EPSILON
    standardized_positive = _standardize_features(
        positive_matrix,
        mean=feature_mean,
        scale=feature_scale,
    )
    standardized_negative = _standardize_features(
        negative_matrix,
        mean=feature_mean,
        scale=feature_scale,
    )
    positive_bank = _select_feature_bank(
        standardized_positive,
        max_size=config.positive_bank_size,
    )
    negative_bank = _select_feature_bank(
        standardized_negative,
        max_size=config.negative_bank_size,
    )
    negative_scores = _compute_frame_scores(
        standardized_negative,
        positive_bank=positive_bank,
        negative_bank=negative_bank,
    )
    seed_threshold = float(
        np.quantile(
            negative_scores,
            config.negative_threshold_quantile,
        )
    )
    grow_threshold = seed_threshold * config.grow_threshold_ratio
    return NoReferenceCalibration(
        feature_mean=feature_mean.astype(np.float64, copy=False),
        feature_scale=feature_scale.astype(np.float64, copy=False),
        positive_bank=positive_bank,
        negative_bank=negative_bank,
        seed_threshold=seed_threshold,
        grow_threshold=grow_threshold,
    )


def _extract_frame_features(
    signal: np.ndarray,
    *,
    sample_rate: int,
    config: NoReferenceSegmentDetectionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    frame_length = _seconds_to_positive_samples(
        config.frame_length_sec,
        sample_rate=sample_rate,
        name="frame_length_sec",
    )
    hop_length = _seconds_to_positive_samples(
        config.hop_length_sec,
        sample_rate=sample_rate,
        name="hop_length_sec",
    )
    n_fft = _next_power_of_two(frame_length)

    stft = np.abs(
        librosa.stft(
            signal,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=frame_length,
            center=True,
        )
    )
    power = stft**2
    spectral_flatness_values = np.log(
        np.maximum(
            compute_spectral_flatness(power),
            _EPSILON,
        )
    )
    spectral_centroid = np.log1p(
        librosa.feature.spectral_centroid(
            S=stft,
            sr=sample_rate,
        )[0]
    )
    spectral_bandwidth = np.log1p(
        librosa.feature.spectral_bandwidth(
            S=stft,
            sr=sample_rate,
        )[0]
    )
    spectral_rolloff = np.log1p(
        librosa.feature.spectral_rolloff(
            S=stft,
            sr=sample_rate,
            roll_percent=0.85,
        )[0]
    )
    zero_crossing_rate = librosa.feature.zero_crossing_rate(
        signal,
        frame_length=n_fft,
        hop_length=hop_length,
        center=True,
    )[0]
    rms = np.log1p(
        librosa.feature.rms(
            S=stft,
            frame_length=n_fft,
        )[0]
    )
    spectral_flux = np.log1p(
        np.sqrt(
            np.sum(
                np.diff(
                    stft,
                    axis=1,
                    prepend=stft[:, :1],
                )
                ** 2,
                axis=0,
            )
        )
    )
    yin_frequency = np.log(
        np.maximum(
            librosa.yin(
                signal,
                fmin=config.yin_fmin_hz,
                fmax=config.yin_fmax_hz,
                sr=sample_rate,
                frame_length=n_fft,
                hop_length=hop_length,
            ),
            _EPSILON,
        )
    )
    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(power + _EPSILON),
        n_mfcc=config.n_mfcc,
    )
    frame_times_sec = librosa.frames_to_time(
        np.arange(stft.shape[1]),
        sr=sample_rate,
        hop_length=hop_length,
        n_fft=n_fft,
    )
    feature_matrix = np.vstack(
        [
            spectral_flatness_values,
            spectral_centroid,
            spectral_bandwidth,
            spectral_rolloff,
            zero_crossing_rate,
            rms,
            spectral_flux,
            yin_frequency,
            *mfcc,
        ]
    ).T
    n_frames = min(len(frame_times_sec), feature_matrix.shape[0])
    return (
        frame_times_sec[:n_frames].astype(np.float64, copy=False),
        feature_matrix[:n_frames].astype(np.float64, copy=False),
    )


def _standardize_features(
    feature_matrix: np.ndarray,
    *,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    standardized = (feature_matrix - mean) / np.maximum(scale, _EPSILON)
    return cast(
        "np.ndarray",
        standardized.astype(np.float64, copy=False),
    )


def _select_feature_bank(
    feature_matrix: np.ndarray,
    *,
    max_size: int,
) -> np.ndarray:
    if len(feature_matrix) <= max_size:
        return feature_matrix.astype(np.float64, copy=False)
    indices = np.linspace(
        0,
        len(feature_matrix) - 1,
        num=max_size,
    ).round()
    return cast("np.ndarray", feature_matrix[indices.astype(int)])


def _compute_frame_scores(
    feature_matrix: np.ndarray,
    *,
    positive_bank: np.ndarray,
    negative_bank: np.ndarray,
) -> np.ndarray:
    scores: list[np.ndarray] = []
    start = 0
    while start < len(feature_matrix):
        batch = feature_matrix[start : start + _DISTANCE_BATCH_SIZE]
        positive_distance = _nearest_bank_distance(batch, bank=positive_bank)
        negative_distance = _nearest_bank_distance(batch, bank=negative_bank)
        scores.append(negative_distance - positive_distance)
        start += _DISTANCE_BATCH_SIZE
    return np.concatenate(scores).astype(np.float64)


def _nearest_bank_distance(
    feature_matrix: np.ndarray,
    *,
    bank: np.ndarray,
) -> np.ndarray:
    squared_distance = (feature_matrix[:, np.newaxis, :] - bank) ** 2
    mean_squared_distance = np.mean(squared_distance, axis=2)
    nearest_distance = np.sqrt(np.min(mean_squared_distance, axis=1))
    return cast(
        "np.ndarray",
        nearest_distance.astype(np.float64, copy=False),
    )


def _smooth_score(
    score: np.ndarray,
    *,
    smoothing_frames: int,
) -> np.ndarray:
    if smoothing_frames == 1:
        return score
    kernel = np.ones(smoothing_frames, dtype=np.float64) / smoothing_frames
    smoothed = np.convolve(score, kernel, mode="same")
    return smoothed.astype(np.float64, copy=False)


def _hysteresis_threshold(
    score: np.ndarray,
    *,
    seed_threshold: float,
    grow_threshold: float,
) -> np.ndarray:
    seed_mask = score >= seed_threshold
    grow_mask = score >= grow_threshold
    grown_mask = np.zeros_like(seed_mask)

    index = 0
    while index < len(score):
        if not seed_mask[index]:
            index += 1
            continue

        left = index
        while left > 0 and grow_mask[left - 1]:
            left -= 1

        right = index + 1
        while right < len(score) and grow_mask[right]:
            right += 1

        grown_mask[left:right] = True
        index = right

    return grown_mask


def _merge_detected_frames_to_intervals(
    frame_times_sec: np.ndarray,
    detected_frames: np.ndarray,
    *,
    hop_length_sec: float,
    minimum_interval_sec: float,
) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    half_hop = hop_length_sec / 2.0
    index = 0

    while index < len(detected_frames):
        if not detected_frames[index]:
            index += 1
            continue

        start_sec = max(0.0, float(frame_times_sec[index] - half_hop))
        end_index = index + 1
        while end_index < len(detected_frames) and detected_frames[end_index]:
            end_index += 1
        end_sec = float(frame_times_sec[end_index - 1] + half_hop)
        if end_sec - start_sec >= minimum_interval_sec:
            intervals.append((start_sec, end_sec))
        index = end_index

    return intervals


def _frames_from_intervals(
    frame_times_sec: np.ndarray,
    intervals_sec: tuple[tuple[float, float], ...],
) -> np.ndarray:
    labels = np.zeros(len(frame_times_sec), dtype=bool)
    for start_sec, end_sec in intervals_sec:
        labels |= (frame_times_sec >= start_sec) & (frame_times_sec <= end_sec)
    return labels


def _validate_positive(value: float, *, name: str) -> None:
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}.")


def _validate_quantile(value: float, *, name: str) -> None:
    if not (0.0 < value < 1.0):
        raise ValueError(f"{name} must be in (0.0, 1.0), got {value!r}.")


def _validate_sample_rate(sample_rate: int) -> None:
    if sample_rate <= 0:
        raise ValueError(
            f"sample_rate must be positive, got {sample_rate!r}."
        )


def _validate_mono_signal(
    signal: np.ndarray,
    *,
    name: str,
) -> np.ndarray:
    validate_floating_array(
        signal,
        name=name,
        allow_dimensions=(1,),
        allow_finite=False,
        allow_nan=False,
        allow_empty=False,
    )
    return signal.astype(np.float64, copy=False)


def _validate_intervals(
    intervals_sec: tuple[tuple[float, float], ...],
) -> None:
    previous_end_sec = 0.0
    for index, (start_sec, end_sec) in enumerate(intervals_sec):
        if start_sec < 0.0:
            raise ValueError(
                "positive interval start_sec must be non-negative, "
                f"got {start_sec!r} at index {index}."
            )
        if end_sec <= start_sec:
            raise ValueError(
                "positive interval end_sec must be greater than start_sec, "
                f"got {(start_sec, end_sec)!r}."
            )
        if index > 0 and start_sec < previous_end_sec:
            raise ValueError("positive intervals must not overlap.")
        previous_end_sec = end_sec


def _seconds_to_positive_samples(
    value_sec: float,
    *,
    sample_rate: int,
    name: str,
) -> int:
    samples = round(value_sec * sample_rate)
    if samples <= 0:
        raise ValueError(
            f"{name} must yield a positive sample count, got {samples}."
        )
    return samples


def _next_power_of_two(value: int) -> int:
    return 1 << int(np.ceil(np.log2(max(value, 2))))
