"""Reference-available robotic segment detection."""

from __future__ import annotations

import dataclasses
from typing import cast, final

import numpy as np
from scipy import signal as scipy_signal

from robotic.audio.validate import validate_floating_array

_EPSILON = 1.0e-8


@dataclasses.dataclass(frozen=True)
class ReferenceSegmentDetectionConfig:
    """Configuration for reference-available robotic segment detection.

    Parameters
    ----------
    frame_length_sec : float
        Analysis frame length used for frame-wise correlation scoring.
    hop_length_sec : float
        Hop length between adjacent analysis frames.
    envelope_window_sec : float
        RMS-envelope window for coarse offset estimation.
    envelope_hop_sec : float
        Hop length for the coarse RMS-envelope correlation stage.
    alignment_search_sec : float
        Maximum absolute global offset searched during coarse alignment.
    seed_quantile : float
        Quantile used for the high hysteresis threshold.
    grow_quantile : float
        Quantile used for the low hysteresis threshold.
    seed_score_floor : float
        Minimum absolute value for the high hysteresis threshold.
    grow_score_floor : float
        Minimum absolute value for the low hysteresis threshold.
    minimum_interval_sec : float
        Minimum detected interval duration to keep.
    """

    frame_length_sec: float = 0.04
    hop_length_sec: float = 0.01
    envelope_window_sec: float = 0.02
    envelope_hop_sec: float = 0.005
    alignment_search_sec: float = 0.20
    seed_quantile: float = 0.90
    grow_quantile: float = 0.75
    seed_score_floor: float = 0.05
    grow_score_floor: float = 0.01
    minimum_interval_sec: float = 0.08

    def __post_init__(self) -> None:
        """Validate configuration values."""
        _validate_positive(self.frame_length_sec, name="frame_length_sec")
        _validate_positive(self.hop_length_sec, name="hop_length_sec")
        _validate_positive(
            self.envelope_window_sec,
            name="envelope_window_sec",
        )
        _validate_positive(self.envelope_hop_sec, name="envelope_hop_sec")
        _validate_positive(
            self.alignment_search_sec,
            name="alignment_search_sec",
        )
        _validate_positive(
            self.minimum_interval_sec,
            name="minimum_interval_sec",
        )
        _validate_quantile(self.seed_quantile, name="seed_quantile")
        _validate_quantile(self.grow_quantile, name="grow_quantile")
        if self.grow_quantile > self.seed_quantile:
            raise ValueError(
                "grow_quantile must be less than or equal to seed_quantile."
            )
        _validate_non_negative(
            self.seed_score_floor,
            name="seed_score_floor",
        )
        _validate_non_negative(
            self.grow_score_floor,
            name="grow_score_floor",
        )
        if self.grow_score_floor > self.seed_score_floor:
            raise ValueError(
                "grow_score_floor must be less than or equal to "
                "seed_score_floor."
            )


@dataclasses.dataclass(frozen=True)
class FrameCorrelationScore:
    """Frame-wise correlation distance and hysteresis thresholds."""

    frame_center_times_sec: np.ndarray
    correlation_distance: np.ndarray
    seed_threshold: float
    grow_threshold: float
    seed_frames: np.ndarray
    grown_frames: np.ndarray


@dataclasses.dataclass(frozen=True)
class DetectionMetrics:
    """Frame-level precision and recall summary."""

    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float


@dataclasses.dataclass(frozen=True)
class ReferenceSegmentDetectionResult:
    """Detection output for a paired reference and target signal."""

    estimated_offset_samples: int
    estimated_offset_sec: float
    frame_score: FrameCorrelationScore
    detected_intervals_sec: list[tuple[float, float]]


@final
class ReferenceSegmentDetector:
    """Detect robotic intervals from a paired reference and target.

    The detector assumes the reference and target contain the same
    utterance, possibly with a global delay and mild environmental or
    device mismatch. Detection is performed by:

    1. Estimating a coarse global offset from RMS envelopes.
    2. Refining that offset at sample resolution via waveform
       correlation on the overlapping region.
    3. Computing frame-wise correlation distance after alignment.
    4. Applying hysteresis thresholding and interval merging.
    """

    def __init__(
        self,
        config: ReferenceSegmentDetectionConfig | None = None,
    ) -> None:
        """Initialize the detector."""
        self._config = (
            config
            if config is not None
            else ReferenceSegmentDetectionConfig()
        )

    @property
    def config(self) -> ReferenceSegmentDetectionConfig:
        """Return the detector configuration."""
        return self._config

    def estimate_global_offset_samples(
        self,
        reference_signal: np.ndarray,
        target_signal: np.ndarray,
        *,
        sample_rate: int,
    ) -> int:
        """Estimate the target delay relative to the reference.

        A positive result means the target starts later than the
        reference by that many samples.
        """
        reference = _validate_mono_signal(
            reference_signal,
            name="reference_signal",
        )
        target = _validate_mono_signal(target_signal, name="target_signal")
        _validate_sample_rate(sample_rate)

        envelope_window = _seconds_to_positive_samples(
            self._config.envelope_window_sec,
            sample_rate=sample_rate,
            name="envelope_window_sec",
        )
        envelope_hop = _seconds_to_positive_samples(
            self._config.envelope_hop_sec,
            sample_rate=sample_rate,
            name="envelope_hop_sec",
        )

        reference_envelope = _compute_rms_envelope(
            reference,
            window_samples=envelope_window,
            hop_samples=envelope_hop,
        )
        target_envelope = _compute_rms_envelope(
            target,
            window_samples=envelope_window,
            hop_samples=envelope_hop,
        )

        max_lag_frames = round(
            self._config.alignment_search_sec * sample_rate / envelope_hop
        )
        coarse_offset = _estimate_coarse_offset(
            reference_envelope,
            target_envelope,
            max_lag_frames=max_lag_frames,
            hop_samples=envelope_hop,
        )

        refine_range = range(
            coarse_offset - envelope_hop,
            coarse_offset + envelope_hop + 1,
        )
        return max(
            refine_range,
            key=lambda offset: _correlation_score_for_offset(
                reference,
                target,
                offset,
            ),
        )

    def detect_intervals(
        self,
        reference_signal: np.ndarray,
        target_signal: np.ndarray,
        *,
        sample_rate: int,
    ) -> ReferenceSegmentDetectionResult:
        """Detect robotic intervals in the target signal."""
        reference = _validate_mono_signal(
            reference_signal,
            name="reference_signal",
        )
        target = _validate_mono_signal(target_signal, name="target_signal")
        _validate_sample_rate(sample_rate)

        offset_samples = self.estimate_global_offset_samples(
            reference,
            target,
            sample_rate=sample_rate,
        )
        aligned_reference, aligned_target, target_start_sample = (
            _align_by_offset(
                reference,
                target,
                offset_samples=offset_samples,
            )
        )

        frame_length = _seconds_to_positive_samples(
            self._config.frame_length_sec,
            sample_rate=sample_rate,
            name="frame_length_sec",
        )
        hop_length = _seconds_to_positive_samples(
            self._config.hop_length_sec,
            sample_rate=sample_rate,
            name="hop_length_sec",
        )
        correlation_distance = _compute_correlation_distance(
            aligned_reference,
            aligned_target,
            frame_length=frame_length,
            hop_length=hop_length,
        )

        seed_threshold = max(
            float(
                np.quantile(
                    correlation_distance,
                    self._config.seed_quantile,
                )
            ),
            self._config.seed_score_floor,
        )
        grow_threshold = max(
            float(
                np.quantile(
                    correlation_distance,
                    self._config.grow_quantile,
                )
            ),
            self._config.grow_score_floor,
        )

        seed_frames = correlation_distance >= seed_threshold
        grown_frames = _hysteresis_threshold(
            correlation_distance,
            seed_threshold=seed_threshold,
            grow_threshold=grow_threshold,
        )
        frame_times = _frame_center_times_sec(
            n_frames=len(correlation_distance),
            hop_length=hop_length,
            frame_length=frame_length,
            sample_rate=sample_rate,
            target_start_sample=target_start_sample,
        )
        detected_intervals = _merge_detected_frames_to_intervals(
            frame_times,
            grown_frames,
            hop_length_sec=self._config.hop_length_sec,
            minimum_interval_sec=self._config.minimum_interval_sec,
        )
        frame_score = FrameCorrelationScore(
            frame_center_times_sec=frame_times,
            correlation_distance=correlation_distance,
            seed_threshold=seed_threshold,
            grow_threshold=grow_threshold,
            seed_frames=seed_frames,
            grown_frames=grown_frames,
        )
        return ReferenceSegmentDetectionResult(
            estimated_offset_samples=offset_samples,
            estimated_offset_sec=offset_samples / sample_rate,
            frame_score=frame_score,
            detected_intervals_sec=detected_intervals,
        )


def compute_detection_metrics(
    frame_times_sec: np.ndarray,
    predicted_intervals_sec: tuple[tuple[float, float], ...]
    | list[tuple[float, float]],
    truth_intervals_sec: tuple[tuple[float, float], ...]
    | list[tuple[float, float]],
) -> DetectionMetrics:
    """Compute frame-level precision and recall for detected intervals."""
    predicted_frames = _frames_from_intervals(
        frame_times_sec,
        predicted_intervals_sec,
    )
    truth_frames = _frames_from_intervals(
        frame_times_sec,
        truth_intervals_sec,
    )
    true_positive = int(np.sum(predicted_frames & truth_frames))
    false_positive = int(np.sum(predicted_frames & ~truth_frames))
    false_negative = int(np.sum(~predicted_frames & truth_frames))

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator
        if precision_denominator > 0
        else 0.0
    )
    recall = (
        true_positive / recall_denominator
        if recall_denominator > 0
        else 0.0
    )
    return DetectionMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=precision,
        recall=recall,
    )


def _validate_positive(value: float, *, name: str) -> None:
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}.")


def _validate_non_negative(value: float, *, name: str) -> None:
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")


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


def _compute_rms_envelope(
    signal: np.ndarray,
    *,
    window_samples: int,
    hop_samples: int,
) -> np.ndarray:
    frames = _frame_signal(
        signal,
        frame_length=window_samples,
        hop_length=hop_samples,
    )
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return _standardize(rms)


def _estimate_coarse_offset(
    reference_envelope: np.ndarray,
    target_envelope: np.ndarray,
    *,
    max_lag_frames: int,
    hop_samples: int,
) -> int:
    correlation = scipy_signal.correlate(
        target_envelope,
        reference_envelope,
        mode="full",
    )
    lags = scipy_signal.correlation_lags(
        len(target_envelope),
        len(reference_envelope),
        mode="full",
    )
    valid_mask = np.abs(lags) <= max_lag_frames
    best_index = int(np.argmax(correlation[valid_mask]))
    coarse_lag_frames = int(lags[valid_mask][best_index])
    return coarse_lag_frames * hop_samples


def _correlation_score_for_offset(
    reference_signal: np.ndarray,
    target_signal: np.ndarray,
    offset_samples: int,
) -> float:
    reference_overlap, target_overlap, _ = _align_by_offset(
        reference_signal,
        target_signal,
        offset_samples=offset_samples,
    )
    return _normalized_correlation(reference_overlap, target_overlap)


def _align_by_offset(
    reference_signal: np.ndarray,
    target_signal: np.ndarray,
    *,
    offset_samples: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    if offset_samples >= 0:
        target_start_sample = offset_samples
        reference_overlap = reference_signal[
            : len(reference_signal) - offset_samples
        ]
        target_overlap = target_signal[offset_samples:]
    else:
        target_start_sample = 0
        reference_overlap = reference_signal[-offset_samples:]
        target_overlap = target_signal[: len(target_signal) + offset_samples]

    overlap_length = min(len(reference_overlap), len(target_overlap))
    if overlap_length <= 0:
        raise ValueError("reference and target do not overlap after alignment.")

    return (
        reference_overlap[:overlap_length],
        target_overlap[:overlap_length],
        target_start_sample,
    )


def _normalized_correlation(
    left_signal: np.ndarray,
    right_signal: np.ndarray,
) -> float:
    if len(left_signal) == 0 or len(right_signal) == 0:
        return float("-inf")

    left_centered = left_signal - np.mean(left_signal)
    right_centered = right_signal - np.mean(right_signal)
    denominator = np.linalg.norm(left_centered) * np.linalg.norm(
        right_centered
    )
    if denominator <= _EPSILON:
        return float("-inf")
    correlation = float(np.dot(left_centered, right_centered) / denominator)
    return float(np.clip(correlation, -1.0, 1.0))


def _compute_correlation_distance(
    reference_signal: np.ndarray,
    target_signal: np.ndarray,
    *,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    reference_frames = _frame_signal(
        reference_signal,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    target_frames = _frame_signal(
        target_signal,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    reference_centered = reference_frames - np.mean(
        reference_frames,
        axis=1,
        keepdims=True,
    )
    target_centered = target_frames - np.mean(
        target_frames,
        axis=1,
        keepdims=True,
    )
    numerator = np.sum(reference_centered * target_centered, axis=1)
    denominator = np.linalg.norm(reference_centered, axis=1) * np.linalg.norm(
        target_centered,
        axis=1,
    )
    correlation = np.ones_like(numerator)
    np.divide(
        numerator,
        denominator,
        out=correlation,
        where=denominator > _EPSILON,
    )
    distance = 1.0 - np.clip(correlation, -1.0, 1.0)
    return cast("np.ndarray", distance.astype(np.float64, copy=False))


def _frame_signal(
    signal: np.ndarray,
    *,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    if len(signal) < frame_length:
        raise ValueError(
            "signal is shorter than one analysis frame; "
            f"got {len(signal)} samples and frame_length={frame_length}."
        )
    windows = np.lib.stride_tricks.sliding_window_view(signal, frame_length)
    return windows[::hop_length]


def _standardize(signal: np.ndarray) -> np.ndarray:
    signal_mean = np.mean(signal)
    signal_std = np.std(signal)
    standardized = (signal - signal_mean) / max(
        float(signal_std),
        _EPSILON,
    )
    return cast(
        "np.ndarray",
        standardized.astype(np.float64, copy=False),
    )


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


def _frame_center_times_sec(
    *,
    n_frames: int,
    hop_length: int,
    frame_length: int,
    sample_rate: int,
    target_start_sample: int,
) -> np.ndarray:
    frame_offsets = (
        np.arange(n_frames, dtype=np.float64) * hop_length
        + frame_length / 2.0
        + target_start_sample
    )
    return frame_offsets / sample_rate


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
    intervals_sec: tuple[tuple[float, float], ...]
    | list[tuple[float, float]],
) -> np.ndarray:
    labels = np.zeros(len(frame_times_sec), dtype=bool)
    for start_sec, end_sec in intervals_sec:
        labels |= (frame_times_sec >= start_sec) & (frame_times_sec <= end_sec)
    return labels
