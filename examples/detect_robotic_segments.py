"""Detect robotic segments made by ring modulation or vocoder.

This detector does not classify *which* effect was used.  It only
detects where robotic processing is present.

The method compares each target file to a clean reference recording
of the same utterance and measures frame-wise normalized delta RMS:

1. Split both reference and target into short overlapping frames.
2. Compute RMS of frame difference (target - reference).
3. Normalize by reference RMS for level invariance.
4. Threshold and merge consecutive frames into time intervals.
5. Report precision/recall against known robotic intervals.

Usage
-----
    uv run python examples/detect_robotic_segments.py
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

import robotic

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_EPSILON = 1.0e-8


@dataclasses.dataclass(frozen=True)
class RobotEffectDetectionConfig:
    """Configuration for method-agnostic robotic-segment detection.

    Attributes
    ----------
    reference_filepath : Path
        Clean source recording used as reference.
    target_filepaths : tuple[Path, ...]
        Files that may contain robotic processing.
    ground_truth_intervals_sec : tuple[tuple[float, float], ...]
        Ground-truth robotic intervals as ``(start_sec, end_sec)``.
    frame_length_sec : float
        Frame length for delta-RMS measurement.
    hop_length_sec : float
        Hop length between adjacent frames.
    channel : int
        0-based channel index to analyze.
    normalized_delta_threshold : float
        Detection threshold on normalized delta RMS.
    minimum_interval_sec : float
        Minimum detected interval duration to keep.
    required_precision : float
        Minimum acceptable precision.
    required_recall : float
        Minimum acceptable recall.

    Examples
    --------
    >>> cfg = RobotEffectDetectionConfig(
    ...     reference_filepath=Path("data/g_08.wav"),
    ...     target_filepaths=(
    ...         Path("data/robotic_ring_modulator.wav"),
    ...         Path("data/robotic_vocoder.wav"),
    ...     ),
    ... )
    >>> len(cfg.target_filepaths)
    2
    """

    reference_filepath: Path = Path("data/g_08.wav")
    target_filepaths: tuple[Path, ...] = (
        Path("data/robotic_ring_modulator.wav"),
        Path("data/robotic_vocoder.wav"),
    )
    ground_truth_intervals_sec: tuple[tuple[float, float], ...] = (
        (5.0, 7.0),
        (10.0, 12.0),
    )
    frame_length_sec: float = 0.04
    hop_length_sec: float = 0.01
    channel: int = 0
    normalized_delta_threshold: float = 0.10
    minimum_interval_sec: float = 0.08
    required_precision: float = 0.80
    required_recall: float = 0.80


DETECTION_CONFIG = RobotEffectDetectionConfig()


@dataclasses.dataclass(frozen=True)
class FrameDeltaScore:
    """Frame-wise normalized difference between target and reference."""

    frame_center_times_sec: np.ndarray
    normalized_delta_rms: np.ndarray


@dataclasses.dataclass(frozen=True)
class DetectionMetrics:
    """Frame-level precision/recall summary."""

    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float


@dataclasses.dataclass(frozen=True)
class FileDetectionResult:
    """Detection output for one target file."""

    filepath: Path
    frame_score: FrameDeltaScore
    target_signal: np.ndarray
    detected_intervals_sec: list[tuple[float, float]]
    metrics: DetectionMetrics


def compute_f1_score(metrics: DetectionMetrics) -> float:
    """Compute F1 score from precision and recall."""
    denominator = metrics.precision + metrics.recall
    if denominator == 0.0:
        return 0.0
    return 2.0 * metrics.precision * metrics.recall / denominator


def aggregate_metrics(
    results: list[FileDetectionResult],
) -> DetectionMetrics:
    """Aggregate file-level metrics with micro averaging."""
    true_positive = sum(item.metrics.true_positive for item in results)
    false_positive = sum(item.metrics.false_positive for item in results)
    false_negative = sum(item.metrics.false_negative for item in results)

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (
        true_positive / precision_denominator
        if precision_denominator > 0
        else 0.0
    )
    recall = (
        true_positive / recall_denominator if recall_denominator > 0 else 0.0
    )
    return DetectionMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=precision,
        recall=recall,
    )


def load_mono_channel(
    filepath: Path,
    *,
    channel: int,
) -> tuple[np.ndarray, int]:
    """Load one channel from WAV as ``float64`` mono signal."""
    audio = robotic.audio.model.AudioContainer.from_wav(filepath)
    if audio.n_channels <= channel:
        msg = (
            f"{filepath.name} has {audio.n_channels} channel(s); "
            f"requested channel {channel} is out of range."
        )
        raise ValueError(msg)
    return audio.signal[:, channel].astype(np.float64), audio.sample_rate


def compute_frame_delta_scores(
    reference_signal: np.ndarray,
    target_signal: np.ndarray,
    *,
    sample_rate: int,
    frame_length_sec: float,
    hop_length_sec: float,
) -> FrameDeltaScore:
    """Compute frame-wise normalized delta RMS."""
    if len(reference_signal) != len(target_signal):
        msg = (
            "Reference and target must have equal sample count, "
            f"got {len(reference_signal)} and {len(target_signal)}."
        )
        raise ValueError(msg)

    frame_length = round(frame_length_sec * sample_rate)
    hop_length = round(hop_length_sec * sample_rate)
    if frame_length <= 0 or hop_length <= 0:
        msg = (
            "frame_length_sec and hop_length_sec must yield positive "
            f"samples, got frame_length={frame_length}, hop={hop_length}."
        )
        raise ValueError(msg)

    frame_times: list[float] = []
    scores: list[float] = []

    start = 0
    n_samples = len(target_signal)
    while start + frame_length <= n_samples:
        end = start + frame_length
        ref_frame = reference_signal[start:end]
        tgt_frame = target_signal[start:end]
        delta_frame = tgt_frame - ref_frame

        delta_rms = float(np.sqrt(np.mean(delta_frame**2)))
        reference_rms = float(np.sqrt(np.mean(ref_frame**2)))
        normalized_score = delta_rms / max(reference_rms, _EPSILON)

        frame_center_sec = (start + frame_length / 2.0) / sample_rate
        frame_times.append(frame_center_sec)
        scores.append(normalized_score)
        start += hop_length

    return FrameDeltaScore(
        frame_center_times_sec=np.array(frame_times, dtype=np.float64),
        normalized_delta_rms=np.array(scores, dtype=np.float64),
    )


def frames_from_intervals(
    frame_times_sec: np.ndarray,
    intervals_sec: tuple[tuple[float, float], ...],
) -> np.ndarray:
    """Convert interval annotations to frame-level labels."""
    labels = np.zeros(len(frame_times_sec), dtype=bool)
    for start_sec, end_sec in intervals_sec:
        labels |= (frame_times_sec >= start_sec) & (frame_times_sec <= end_sec)
    return labels


def merge_detected_frames_to_intervals(
    frame_times_sec: np.ndarray,
    detected_frames: np.ndarray,
    *,
    hop_length_sec: float,
    minimum_interval_sec: float,
) -> list[tuple[float, float]]:
    """Merge consecutive detected frames to time intervals."""
    intervals: list[tuple[float, float]] = []
    half_hop = hop_length_sec / 2.0
    i = 0
    n_frames = len(detected_frames)

    while i < n_frames:
        if not detected_frames[i]:
            i += 1
            continue

        start_sec = max(0.0, frame_times_sec[i] - half_hop)
        j = i + 1
        while j < n_frames and detected_frames[j]:
            j += 1
        end_sec = frame_times_sec[j - 1] + half_hop

        if end_sec - start_sec >= minimum_interval_sec:
            intervals.append((start_sec, end_sec))
        i = j

    return intervals


def compute_precision_recall(
    predicted_frames: np.ndarray,
    truth_frames: np.ndarray,
) -> DetectionMetrics:
    """Compute frame-level precision and recall."""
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
        true_positive / recall_denominator if recall_denominator > 0 else 0.0
    )

    return DetectionMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        precision=precision,
        recall=recall,
    )


def evaluate_target_file(
    target_filepath: Path,
    *,
    reference_signal: np.ndarray,
    sample_rate: int,
    config: RobotEffectDetectionConfig,
) -> FileDetectionResult:
    """Run robotic-segment detection for one target audio file."""
    target_signal, target_sample_rate = load_mono_channel(
        target_filepath,
        channel=config.channel,
    )
    if target_sample_rate != sample_rate:
        msg = (
            f"Sample-rate mismatch for {target_filepath.name}: "
            f"reference={sample_rate}, target={target_sample_rate}."
        )
        raise ValueError(msg)

    frame_score = compute_frame_delta_scores(
        reference_signal,
        target_signal,
        sample_rate=sample_rate,
        frame_length_sec=config.frame_length_sec,
        hop_length_sec=config.hop_length_sec,
    )

    detected_frames = (
        frame_score.normalized_delta_rms >= config.normalized_delta_threshold
    )
    detected_intervals = merge_detected_frames_to_intervals(
        frame_score.frame_center_times_sec,
        detected_frames,
        hop_length_sec=config.hop_length_sec,
        minimum_interval_sec=config.minimum_interval_sec,
    )

    predicted_frames = frames_from_intervals(
        frame_score.frame_center_times_sec,
        tuple(detected_intervals),
    )
    truth_frames = frames_from_intervals(
        frame_score.frame_center_times_sec,
        config.ground_truth_intervals_sec,
    )
    metrics = compute_precision_recall(predicted_frames, truth_frames)

    return FileDetectionResult(
        filepath=target_filepath,
        frame_score=frame_score,
        target_signal=target_signal,
        detected_intervals_sec=detected_intervals,
        metrics=metrics,
    )


def shade_intervals(
    axis: Axes,
    intervals_sec: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    *,
    color: str,
    alpha: float,
    label: str,
) -> None:
    """Draw shaded time intervals on a matplotlib axis."""
    is_first = True
    for start_sec, end_sec in intervals_sec:
        axis.axvspan(
            start_sec,
            end_sec,
            color=color,
            alpha=alpha,
            label=label if is_first else "_",
        )
        is_first = False


def save_detection_figure(
    result: FileDetectionResult,
    *,
    reference_signal: np.ndarray,
    sample_rate: int,
    config: RobotEffectDetectionConfig,
    output_directory: Path,
) -> Path:
    """Save a figure that visualizes robotic-segment detection."""
    output_directory.mkdir(parents=True, exist_ok=True)
    output_filepath = output_directory / f"{result.filepath.stem}_detection.png"

    target_signal = result.target_signal
    score = result.frame_score
    signal_time_sec = (
        np.arange(len(target_signal), dtype=np.float64) / sample_rate
    )

    figure, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    waveform_axis = axes[0]
    delta_axis = axes[1]
    score_axis = axes[2]

    # 1) Reference and target waveforms with time regions.
    waveform_axis.plot(
        signal_time_sec,
        reference_signal,
        color="green",
        linewidth=0.45,
        alpha=0.5,
        label="Reference (Clean)",
    )
    waveform_axis.plot(
        signal_time_sec,
        target_signal,
        color="orange",
        linewidth=0.5,
        alpha=0.5,
        label="Target (Processed)",
    )
    shade_intervals(
        waveform_axis,
        config.ground_truth_intervals_sec,
        color="seagreen",
        alpha=0.18,
        label="Ground Truth",
    )
    shade_intervals(
        waveform_axis,
        result.detected_intervals_sec,
        color="tomato",
        alpha=0.20,
        label="Detected",
    )
    waveform_axis.set_ylabel("Amplitude")
    waveform_axis.set_title(
        f"{result.filepath.name}: Robotic Segment Detection"
    )
    waveform_axis.legend(loc="upper right")

    # 2) Absolute sample delta from clean reference.
    absolute_delta = np.abs(target_signal - reference_signal)
    delta_axis.plot(
        signal_time_sec,
        absolute_delta,
        color="darkorange",
        linewidth=0.5,
    )
    shade_intervals(
        delta_axis,
        config.ground_truth_intervals_sec,
        color="seagreen",
        alpha=0.15,
        label="Ground Truth",
    )
    shade_intervals(
        delta_axis,
        result.detected_intervals_sec,
        color="tomato",
        alpha=0.15,
        label="Detected",
    )
    delta_axis.set_ylabel("Absolute Delta")
    delta_axis.legend(loc="upper right")

    # 3) Frame score with decision threshold.
    score_axis.plot(
        score.frame_center_times_sec,
        score.normalized_delta_rms,
        color="darkorchid",
        linewidth=1.0,
        label="Normalized Delta RMS",
    )
    score_axis.axhline(
        config.normalized_delta_threshold,
        color="black",
        linewidth=1.0,
        linestyle="--",
        label=f"Threshold ({config.normalized_delta_threshold:.2f})",
    )
    shade_intervals(
        score_axis,
        config.ground_truth_intervals_sec,
        color="seagreen",
        alpha=0.15,
        label="Ground Truth",
    )
    shade_intervals(
        score_axis,
        result.detected_intervals_sec,
        color="tomato",
        alpha=0.15,
        label="Detected",
    )
    score_axis.set_xlabel("Time (s)")
    score_axis.set_ylabel("Frame Score")
    score_axis.legend(loc="upper right")
    score_axis.grid(axis="y", linewidth=0.5, alpha=0.6)

    figure.tight_layout()
    figure.savefig(output_filepath, dpi=150)
    plt.close(figure)
    return output_filepath


def print_detection_result(result: FileDetectionResult) -> None:
    """Print detected intervals and precision/recall for one file."""
    print(f"\n[{result.filepath.name}]")
    if result.detected_intervals_sec:
        print("Detected intervals:")
        for index, (start_sec, end_sec) in enumerate(
            result.detected_intervals_sec,
            start=1,
        ):
            print(f"  {index}. {start_sec:.2f}s - {end_sec:.2f}s")
    else:
        print("Detected intervals: none")

    metrics = result.metrics
    print(
        f"Precision={metrics.precision:.2%}, "
        f"Recall={metrics.recall:.2%},"
        f" F1={compute_f1_score(metrics):.2%} "
        f"(TP={metrics.true_positive}, "
        f"FP={metrics.false_positive}, "
        f"FN={metrics.false_negative})"
    )


def build_metrics_markdown(
    *,
    results: list[FileDetectionResult],
    combined_metrics: DetectionMetrics,
    config: RobotEffectDetectionConfig,
) -> str:
    """Build markdown text for detection metrics report.

    Examples
    --------
    >>> cfg = RobotEffectDetectionConfig()
    >>> report = build_metrics_markdown(
    ...     results=[],
    ...     combined_metrics=DetectionMetrics(0, 0, 0, 0.0, 0.0),
    ...     config=cfg,
    ... )
    >>> report.startswith("# Robotic Detection Metrics")
    True
    """
    lines = [
        "# Robotic Detection Metrics",
        "",
        "## Configuration",
        "",
        f"- Reference: `{config.reference_filepath}`",
        (
            "- Targets: "
            + ", ".join(f"`{target}`" for target in config.target_filepaths)
        ),
        f"- Threshold: `{config.normalized_delta_threshold:.2f}`",
        (
            f"- Frame/Hop: `{config.frame_length_sec * 1000.0:.0f}ms` / "
            f"`{config.hop_length_sec * 1000.0:.0f}ms`"
        ),
        "",
        "## Per-File Metrics",
        "",
        "| Target | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for item in results:
        metrics = item.metrics
        lines.append(
            f"| {item.filepath.name} | {metrics.true_positive}"
            f" | {metrics.false_positive} | {metrics.false_negative}"
            f" | {metrics.precision:.2%} | {metrics.recall:.2%}"
            f" | {compute_f1_score(metrics):.2%} |"
        )

    lines.extend(
        [
            "",
            "## Combined Metrics (Micro)",
            "",
            "| Scope | TP | FP | FN | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            (
                f"| Combined | {combined_metrics.true_positive}"
                f" | {combined_metrics.false_positive}"
                f" | {combined_metrics.false_negative}"
                f" | {combined_metrics.precision:.2%}"
                f" | {combined_metrics.recall:.2%}"
                f" | {compute_f1_score(combined_metrics):.2%} |"
            ),
            "",
            "## Requirement Check",
            "",
            (f"- Required precision >= {config.required_precision:.0%}"),
            f"- Required recall >= {config.required_recall:.0%}",
        ]
    )
    return "\n".join(lines) + "\n"


def save_metrics_markdown(
    *,
    results: list[FileDetectionResult],
    combined_metrics: DetectionMetrics,
    config: RobotEffectDetectionConfig,
    output_filepath: Path,
) -> None:
    """Save a markdown report that contains metrics tables."""
    report_text = build_metrics_markdown(
        results=results,
        combined_metrics=combined_metrics,
        config=config,
    )
    output_filepath.parent.mkdir(parents=True, exist_ok=True)
    output_filepath.write_text(report_text, encoding="utf-8")


def main() -> None:
    """Run method-agnostic robotic-segment detection and evaluation."""
    config = DETECTION_CONFIG
    reference_signal, sample_rate = load_mono_channel(
        config.reference_filepath,
        channel=config.channel,
    )

    print("Reference:", config.reference_filepath)
    print("Targets:")
    for target in config.target_filepaths:
        print(f"  - {target}")
    print(
        f"Threshold={config.normalized_delta_threshold:.2f}, "
        f"frame={config.frame_length_sec * 1000.0:.0f}ms, "
        f"hop={config.hop_length_sec * 1000.0:.0f}ms"
    )
    print("Figure output directory: examples/robotic_detection_plots")

    evaluation_results: list[FileDetectionResult] = []
    figure_output_directory = Path("examples/robotic_detection_plots")
    for target_filepath in config.target_filepaths:
        result = evaluate_target_file(
            target_filepath,
            reference_signal=reference_signal,
            sample_rate=sample_rate,
            config=config,
        )
        evaluation_results.append(result)
        print_detection_result(result)
        figure_filepath = save_detection_figure(
            result,
            reference_signal=reference_signal,
            sample_rate=sample_rate,
            config=config,
            output_directory=figure_output_directory,
        )
        print(f"Figure saved: {figure_filepath}")

    combined_metrics = aggregate_metrics(evaluation_results)
    combined_f1 = compute_f1_score(combined_metrics)
    print(
        "\n[Combined Micro Metrics] "
        f"Precision={combined_metrics.precision:.2%}, "
        f"Recall={combined_metrics.recall:.2%}, "
        f"F1={combined_f1:.2%} "
        f"(TP={combined_metrics.true_positive}, "
        f"FP={combined_metrics.false_positive}, "
        f"FN={combined_metrics.false_negative})"
    )

    markdown_output_filepath = figure_output_directory / "detection_metrics.md"
    save_metrics_markdown(
        results=evaluation_results,
        combined_metrics=combined_metrics,
        config=config,
        output_filepath=markdown_output_filepath,
    )
    print(f"Markdown report saved: {markdown_output_filepath}")

    precision_ok = all(
        result.metrics.precision >= config.required_precision
        for result in evaluation_results
    )
    recall_ok = all(
        result.metrics.recall >= config.required_recall
        for result in evaluation_results
    )
    if not (precision_ok and recall_ok):
        msg = (
            "\nDetection requirement not met: "
            f"precision >= {config.required_precision:.0%}, "
            f"recall >= {config.required_recall:.0%}."
        )
        raise SystemExit(msg)

    print(
        "\nRequirement satisfied: all targets achieved "
        f"precision >= {config.required_precision:.0%} "
        f"and recall >= {config.required_recall:.0%}."
    )


if __name__ == "__main__":
    main()
