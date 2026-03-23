"""Compare reference-available robotic segment detection across processors.

Usage
-----
    uv run python examples/detect_robotic_segments_reference.py
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from scipy.io.wavfile import WavFileWarning

from robotic.audio.detection.reference_segment import (
    DetectionMetrics,
    ReferenceSegmentDetectionResult,
    ReferenceSegmentDetector,
    compute_detection_metrics,
)
from robotic.audio.model import AudioContainer
from robotic.audio.processor import (
    AddWhiteNoiseSnrDb,
    AmplitudeQuantizer,
    AudioProcessor,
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

    from matplotlib.axes import Axes

_REFERENCE_FILEPATH = Path("data/sample_voice/02.male.wav")
_INTERVALS = ((0.40, 0.65), (1.20, 1.45))
_GLOBAL_DELAY_SEC = 0.015
_NOISE_SNR_DB = 40.0
_OUTPUT_DIRECTORY = Path("outputs/detect_robotic_segments_reference")
_AUDIO_OUTPUT_DIRECTORY = _OUTPUT_DIRECTORY / "audio"
_FIGURE_OUTPUT_DIRECTORY = _OUTPUT_DIRECTORY / "figures"
_SUMMARY_OUTPUT_PATH = _OUTPUT_DIRECTORY / "summary.json"


@dataclasses.dataclass(frozen=True)
class ProcessorVariantSpec:
    """Processor configuration evaluated by the example."""

    label: str
    output_stem: str
    parameter_summary: str
    build_processor: Callable[[], AudioProcessor]


@dataclasses.dataclass(frozen=True)
class WaveformComparisonData:
    """Signals used to draw the waveform comparison figure."""

    reference_signal: np.ndarray
    robotic_target_signal: np.ndarray
    detection_input_signal: np.ndarray
    aligned_reference_signal: np.ndarray
    aligned_target_signal: np.ndarray
    sample_rate: int
    aligned_start_sample: int


@dataclasses.dataclass(frozen=True)
class DetectionFigureData:
    """Inputs required to render the detection figure."""

    reference_signal: np.ndarray
    target_signal: np.ndarray
    sample_rate: int
    result: ReferenceSegmentDetectionResult


@dataclasses.dataclass(frozen=True)
class VariantArtifactData:
    """Signals and detection outputs persisted for one variant."""

    reference_signal: np.ndarray
    target_signal: np.ndarray
    detection_input_signal: np.ndarray
    aligned_reference_signal: np.ndarray
    aligned_target_signal: np.ndarray
    aligned_start_sample: int
    sample_rate: int
    detection_result: ReferenceSegmentDetectionResult


@dataclasses.dataclass(frozen=True)
class SavedVariantArtifacts:
    """Files written for one processor variant."""

    reference_audio_path: Path
    robotic_target_audio_path: Path
    detection_input_audio_path: Path
    aligned_reference_audio_path: Path
    aligned_target_audio_path: Path
    detection_figure_path: Path
    waveform_figure_path: Path


@dataclasses.dataclass(frozen=True)
class VariantEvaluationResult:
    """Detection outcome and saved artifacts for one processor variant."""

    variant: ProcessorVariantSpec
    detection_result: ReferenceSegmentDetectionResult
    metrics: DetectionMetrics
    artifacts: SavedVariantArtifacts


def _build_ring_modulator() -> AudioProcessor:
    return RingModulator(30.0, mix=0.3)


def _build_channel_vocoder() -> AudioProcessor:
    return ChannelVocoder(
        SawtoothCarrier(100.0),
        n_bands=10,
        mix=0.3,
    )


def _build_voice_band_limiter() -> AudioProcessor:
    return VoiceBandLimiter(
        low_frequency_hz=300.0,
        high_frequency_hz=3400.0,
    )


def _build_amplitude_quantizer() -> AudioProcessor:
    return AmplitudeQuantizer(bits=3, mix=0.3)


def _build_lpc_vocoder() -> AudioProcessor:
    return LpcVocoder(
        prediction_order=16,
        frame_duration_ms=20.0,
        frame_hop_ms=10.0,
        pre_emphasis=0.95,
        mix=0.5,
    )


def _build_speech_codec_degrader() -> AudioProcessor:
    return SpeechCodecDegrader(
        prediction_order=12,
        frame_duration_ms=20.0,
        frame_hop_ms=10.0,
        voice_band_hz=(300.0, 3400.0),
        quantization_bits=6,
        pre_emphasis=0.95,
        mix=0.5,
    )


_PROCESSOR_VARIANTS = (
    ProcessorVariantSpec(
        label="RingModulator",
        output_stem="ring_modulator",
        parameter_summary="carrier=30 Hz, mix=0.3",
        build_processor=_build_ring_modulator,
    ),
    ProcessorVariantSpec(
        label="ChannelVocoder",
        output_stem="channel_vocoder",
        parameter_summary=("carrier=100 Hz sawtooth, n_bands=10, mix=0.3"),
        build_processor=_build_channel_vocoder,
    ),
    ProcessorVariantSpec(
        label="VoiceBandLimiter",
        output_stem="voice_band_limiter",
        parameter_summary="voice_band_hz=(300, 3400)",
        build_processor=_build_voice_band_limiter,
    ),
    ProcessorVariantSpec(
        label="AmplitudeQuantizer",
        output_stem="amplitude_quantizer",
        parameter_summary="bits=3, mix=0.3",
        build_processor=_build_amplitude_quantizer,
    ),
    ProcessorVariantSpec(
        label="LpcVocoder",
        output_stem="lpc_vocoder",
        parameter_summary=(
            "prediction_order=16, frame=20 ms, hop=10 ms, mix=0.5"
        ),
        build_processor=_build_lpc_vocoder,
    ),
    ProcessorVariantSpec(
        label="SpeechCodecDegrader",
        output_stem="speech_codec_degrader",
        parameter_summary=(
            "prediction_order=12, frame=20 ms, hop=10 ms, bits=6, mix=0.5"
        ),
        build_processor=_build_speech_codec_degrader,
    ),
)


def load_audio_container(path: Path) -> AudioContainer:
    """Load a WAV fixture while ignoring incidental scipy warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        return AudioContainer.from_wav(path)


def extract_mono_signal(audio_container: AudioContainer) -> np.ndarray:
    """Return the first channel as float64 mono."""
    return audio_container.signal[:, 0].astype(np.float64, copy=False)


def build_robotic_target(
    reference_audio: AudioContainer,
    *,
    variant: ProcessorVariantSpec,
) -> AudioContainer:
    """Apply one robotic processor to the configured target intervals."""
    processed = reference_audio
    for start_sec, end_sec in _INTERVALS:
        processed = SegmentProcessor(
            variant.build_processor(),
            start_sec=start_sec,
            end_sec=end_sec,
        ).process(processed)
    return processed


def build_detection_input(target_audio: AudioContainer) -> AudioContainer:
    """Add the shared delay and white noise used for detection input."""
    delayed_audio = DelaySamples(
        round(target_audio.sample_rate * _GLOBAL_DELAY_SEC)
    ).process(target_audio)
    return AddWhiteNoiseSnrDb(
        _NOISE_SNR_DB,
        seed=0,
    ).process(delayed_audio)


def save_mono_signal(
    signal: np.ndarray,
    *,
    sample_rate: int,
    output_filepath: Path,
) -> Path:
    """Save a mono signal as a float32 WAV file."""
    audio = AudioContainer(
        signal=signal.astype(np.float32).reshape(-1, 1),
        sample_rate=sample_rate,
    )
    audio.save_to_wav(output_filepath)
    return output_filepath


def align_signals_by_offset(
    reference_signal: np.ndarray,
    target_signal: np.ndarray,
    *,
    offset_samples: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align reference and target by the estimated global offset."""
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
    return (
        reference_overlap[:overlap_length],
        target_overlap[:overlap_length],
        target_start_sample,
    )


def shade_intervals(
    axis: Axes,
    intervals_sec: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    *,
    color: str,
    alpha: float,
    label: str,
) -> None:
    """Draw shaded time intervals on a plot."""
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
    *,
    variant: ProcessorVariantSpec,
    figure_data: DetectionFigureData,
    output_directory: Path,
) -> Path:
    """Save a figure showing waveform, delta, and detection score."""
    output_directory.mkdir(parents=True, exist_ok=True)
    output_filepath = output_directory / "reference_detection.png"

    signal_time_sec = (
        np.arange(len(figure_data.target_signal), dtype=np.float64)
        / figure_data.sample_rate
    )
    aligned_reference, aligned_target, target_start_sample = (
        align_signals_by_offset(
            figure_data.reference_signal,
            figure_data.target_signal,
            offset_samples=figure_data.result.estimated_offset_samples,
        )
    )
    aligned_time_sec = (
        np.arange(len(aligned_target), dtype=np.float64) + target_start_sample
    ) / figure_data.sample_rate
    absolute_delta = np.abs(aligned_target - aligned_reference)
    score = figure_data.result.frame_score

    figure, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=False)
    waveform_axis = axes[0]
    delta_axis = axes[1]
    score_axis = axes[2]

    waveform_axis.plot(
        signal_time_sec,
        figure_data.reference_signal,
        color="seagreen",
        linewidth=0.6,
        alpha=0.55,
        label="Reference",
    )
    waveform_axis.plot(
        signal_time_sec,
        figure_data.target_signal,
        color="darkorange",
        linewidth=0.6,
        alpha=0.55,
        label="Target",
    )
    shade_intervals(
        waveform_axis,
        _INTERVALS,
        color="seagreen",
        alpha=0.16,
        label="Ground Truth",
    )
    shade_intervals(
        waveform_axis,
        figure_data.result.detected_intervals_sec,
        color="tomato",
        alpha=0.18,
        label="Detected",
    )
    waveform_axis.set_ylabel("Amplitude")
    waveform_axis.set_title(
        f"{variant.label}: reference vs. delayed/noisy target"
    )
    waveform_axis.legend(loc="upper right")

    delta_axis.plot(
        aligned_time_sec,
        absolute_delta,
        color="firebrick",
        linewidth=0.7,
        label="|Aligned target - aligned reference|",
    )
    shade_intervals(
        delta_axis,
        _INTERVALS,
        color="seagreen",
        alpha=0.14,
        label="Ground Truth",
    )
    shade_intervals(
        delta_axis,
        figure_data.result.detected_intervals_sec,
        color="tomato",
        alpha=0.16,
        label="Detected",
    )
    delta_axis.set_ylabel("Absolute Delta")
    delta_axis.set_title(
        f"{variant.label}: aligned absolute delta "
        f"({figure_data.result.estimated_offset_sec * 1000.0:.1f} ms offset)"
    )
    delta_axis.legend(loc="upper right")

    score_axis.plot(
        score.frame_center_times_sec,
        score.correlation_distance,
        color="darkorchid",
        linewidth=1.0,
        label="Correlation Distance",
    )
    score_axis.axhline(
        score.seed_threshold,
        color="black",
        linewidth=1.0,
        linestyle="--",
        label=f"Seed threshold ({score.seed_threshold:.3f})",
    )
    score_axis.axhline(
        score.grow_threshold,
        color="gray",
        linewidth=1.0,
        linestyle=":",
        label=f"Grow threshold ({score.grow_threshold:.3f})",
    )
    shade_intervals(
        score_axis,
        _INTERVALS,
        color="seagreen",
        alpha=0.14,
        label="Ground Truth",
    )
    shade_intervals(
        score_axis,
        figure_data.result.detected_intervals_sec,
        color="tomato",
        alpha=0.16,
        label="Detected",
    )
    score_axis.set_xlabel("Time (s)")
    score_axis.set_ylabel("Frame Score")
    score_axis.set_title(f"{variant.label}: frame-wise detection score")
    score_axis.grid(axis="y", linewidth=0.5, alpha=0.5)
    score_axis.legend(loc="upper right")

    figure.tight_layout()
    figure.savefig(output_filepath, dpi=150)
    plt.close(figure)
    return output_filepath


def save_waveform_comparison_figure(
    *,
    variant: ProcessorVariantSpec,
    waveform_data: WaveformComparisonData,
    output_directory: Path,
) -> Path:
    """Save a vertically stacked waveform comparison figure."""
    output_directory.mkdir(parents=True, exist_ok=True)
    output_filepath = output_directory / "waveform_comparison.png"

    full_time_sec = (
        np.arange(len(waveform_data.reference_signal), dtype=np.float64)
        / waveform_data.sample_rate
    )
    aligned_time_sec = (
        np.arange(
            len(waveform_data.aligned_reference_signal),
            dtype=np.float64,
        )
        + waveform_data.aligned_start_sample
    ) / waveform_data.sample_rate

    figure, axes = plt.subplots(5, 1, figsize=(14, 11), sharex=False)
    row_specs = [
        (
            axes[0],
            "Reference",
            full_time_sec,
            waveform_data.reference_signal,
            None,
            "Reference fixture",
        ),
        (
            axes[1],
            "Robotic Target",
            full_time_sec,
            waveform_data.robotic_target_signal,
            waveform_data.reference_signal,
            "Robotic target vs. reference",
        ),
        (
            axes[2],
            "Detection Input",
            full_time_sec,
            waveform_data.detection_input_signal,
            waveform_data.reference_signal,
            "Delayed/noisy detection input vs. reference",
        ),
        (
            axes[3],
            "Aligned Reference",
            aligned_time_sec,
            waveform_data.aligned_reference_signal,
            None,
            "Reference after overlap alignment",
        ),
        (
            axes[4],
            "Aligned Target",
            aligned_time_sec,
            waveform_data.aligned_target_signal,
            waveform_data.aligned_reference_signal,
            "Aligned target vs. aligned reference",
        ),
    ]

    for axis, ylabel, times, primary, overlay, title in row_specs:
        if overlay is not None:
            axis.plot(
                times,
                overlay,
                color="seagreen",
                linewidth=0.55,
                alpha=0.45,
                label="Reference",
            )
        axis.plot(
            times,
            primary,
            color="darkorange" if overlay is not None else "steelblue",
            linewidth=0.65,
            alpha=0.85,
            label=ylabel,
        )
        shade_intervals(
            axis,
            _INTERVALS,
            color="seagreen",
            alpha=0.10,
            label="Ground Truth",
        )
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="x", linewidth=0.4, alpha=0.4)
        axis.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    figure.suptitle(f"{variant.label}: waveform comparison", y=0.995)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    figure.savefig(output_filepath, dpi=150)
    plt.close(figure)
    return output_filepath


def compute_f1_score(metrics: DetectionMetrics) -> float:
    """Compute F1 score from detection precision and recall."""
    denominator = metrics.precision + metrics.recall
    if denominator == 0.0:
        return 0.0
    return 2.0 * metrics.precision * metrics.recall / denominator


def save_variant_artifacts(
    *,
    variant: ProcessorVariantSpec,
    artifact_data: VariantArtifactData,
) -> SavedVariantArtifacts:
    """Write audio and figure artifacts for one processor variant."""
    audio_output_directory = _AUDIO_OUTPUT_DIRECTORY / variant.output_stem
    figure_output_directory = _FIGURE_OUTPUT_DIRECTORY / variant.output_stem

    reference_audio_path = save_mono_signal(
        artifact_data.reference_signal,
        sample_rate=artifact_data.sample_rate,
        output_filepath=audio_output_directory / "reference.wav",
    )
    robotic_target_audio_path = save_mono_signal(
        artifact_data.target_signal,
        sample_rate=artifact_data.sample_rate,
        output_filepath=audio_output_directory / "robotic_target.wav",
    )
    detection_input_audio_path = save_mono_signal(
        artifact_data.detection_input_signal,
        sample_rate=artifact_data.sample_rate,
        output_filepath=audio_output_directory / "detection_input.wav",
    )
    aligned_reference_audio_path = save_mono_signal(
        artifact_data.aligned_reference_signal,
        sample_rate=artifact_data.sample_rate,
        output_filepath=audio_output_directory / "aligned_reference.wav",
    )
    aligned_target_audio_path = save_mono_signal(
        artifact_data.aligned_target_signal,
        sample_rate=artifact_data.sample_rate,
        output_filepath=audio_output_directory / "aligned_target.wav",
    )
    detection_figure_path = save_detection_figure(
        variant=variant,
        figure_data=DetectionFigureData(
            reference_signal=artifact_data.reference_signal,
            target_signal=artifact_data.detection_input_signal,
            sample_rate=artifact_data.sample_rate,
            result=artifact_data.detection_result,
        ),
        output_directory=figure_output_directory,
    )
    waveform_figure_path = save_waveform_comparison_figure(
        variant=variant,
        waveform_data=WaveformComparisonData(
            reference_signal=artifact_data.reference_signal,
            robotic_target_signal=artifact_data.target_signal,
            detection_input_signal=artifact_data.detection_input_signal,
            aligned_reference_signal=artifact_data.aligned_reference_signal,
            aligned_target_signal=artifact_data.aligned_target_signal,
            sample_rate=artifact_data.sample_rate,
            aligned_start_sample=artifact_data.aligned_start_sample,
        ),
        output_directory=figure_output_directory,
    )
    return SavedVariantArtifacts(
        reference_audio_path=reference_audio_path,
        robotic_target_audio_path=robotic_target_audio_path,
        detection_input_audio_path=detection_input_audio_path,
        aligned_reference_audio_path=aligned_reference_audio_path,
        aligned_target_audio_path=aligned_target_audio_path,
        detection_figure_path=detection_figure_path,
        waveform_figure_path=waveform_figure_path,
    )


def evaluate_variant(
    reference_audio: AudioContainer,
    *,
    variant: ProcessorVariantSpec,
    detector: ReferenceSegmentDetector,
) -> VariantEvaluationResult:
    """Build one target, run detection, and save its artifacts."""
    reference_signal = extract_mono_signal(reference_audio)
    target_audio = build_robotic_target(reference_audio, variant=variant)
    target_signal = extract_mono_signal(target_audio)
    detection_input_audio = build_detection_input(target_audio)
    detection_input_signal = extract_mono_signal(detection_input_audio)

    detection_result = detector.detect_intervals(
        reference_signal,
        detection_input_signal,
        sample_rate=reference_audio.sample_rate,
    )
    aligned_reference_signal, aligned_target_signal, aligned_start_sample = (
        align_signals_by_offset(
            reference_signal,
            detection_input_signal,
            offset_samples=detection_result.estimated_offset_samples,
        )
    )
    metrics = compute_detection_metrics(
        detection_result.frame_score.frame_center_times_sec,
        detection_result.detected_intervals_sec,
        _INTERVALS,
    )
    artifacts = save_variant_artifacts(
        variant=variant,
        artifact_data=VariantArtifactData(
            reference_signal=reference_signal,
            target_signal=target_signal,
            detection_input_signal=detection_input_signal,
            aligned_reference_signal=aligned_reference_signal,
            aligned_target_signal=aligned_target_signal,
            aligned_start_sample=aligned_start_sample,
            sample_rate=reference_audio.sample_rate,
            detection_result=detection_result,
        ),
    )
    return VariantEvaluationResult(
        variant=variant,
        detection_result=detection_result,
        metrics=metrics,
        artifacts=artifacts,
    )


def serialize_intervals(
    intervals_sec: tuple[tuple[float, float], ...] | list[tuple[float, float]],
) -> list[list[float]]:
    """Convert interval tuples into JSON-serializable lists."""
    return [[start_sec, end_sec] for start_sec, end_sec in intervals_sec]


def save_summary_report(results: list[VariantEvaluationResult]) -> Path:
    """Persist a machine-readable summary of all processor variants."""
    _OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    summary = {
        "reference_filepath": str(_REFERENCE_FILEPATH),
        "ground_truth_intervals_sec": serialize_intervals(_INTERVALS),
        "global_delay_sec": _GLOBAL_DELAY_SEC,
        "noise_snr_db": _NOISE_SNR_DB,
        "variants": [
            {
                "label": item.variant.label,
                "output_stem": item.variant.output_stem,
                "parameter_summary": item.variant.parameter_summary,
                "estimated_offset_samples": (
                    item.detection_result.estimated_offset_samples
                ),
                "estimated_offset_sec": (
                    item.detection_result.estimated_offset_sec
                ),
                "detected_intervals_sec": serialize_intervals(
                    item.detection_result.detected_intervals_sec
                ),
                "precision": item.metrics.precision,
                "recall": item.metrics.recall,
                "f1_score": compute_f1_score(item.metrics),
                "true_positive": item.metrics.true_positive,
                "false_positive": item.metrics.false_positive,
                "false_negative": item.metrics.false_negative,
                "artifacts": {
                    "reference_audio_path": str(
                        item.artifacts.reference_audio_path
                    ),
                    "robotic_target_audio_path": str(
                        item.artifacts.robotic_target_audio_path
                    ),
                    "detection_input_audio_path": str(
                        item.artifacts.detection_input_audio_path
                    ),
                    "aligned_reference_audio_path": str(
                        item.artifacts.aligned_reference_audio_path
                    ),
                    "aligned_target_audio_path": str(
                        item.artifacts.aligned_target_audio_path
                    ),
                    "detection_figure_path": str(
                        item.artifacts.detection_figure_path
                    ),
                    "waveform_figure_path": str(
                        item.artifacts.waveform_figure_path
                    ),
                },
            }
            for item in results
        ],
    }
    _SUMMARY_OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return _SUMMARY_OUTPUT_PATH


def print_intervals(
    intervals_sec: list[tuple[float, float]],
) -> None:
    """Print detected intervals in a stable human-readable format."""
    if not intervals_sec:
        print("  - none")
        return
    for start_sec, end_sec in intervals_sec:
        print(f"  - {start_sec:.3f}s to {end_sec:.3f}s")


def print_variant_result(item: VariantEvaluationResult) -> None:
    """Print detection details and saved artifact paths."""
    f1_score = compute_f1_score(item.metrics)
    print(f"[{item.variant.label}] {item.variant.parameter_summary}")
    print(
        "Estimated global offset: "
        f"{item.detection_result.estimated_offset_samples} samples "
        f"({item.detection_result.estimated_offset_sec * 1000.0:.1f} ms)"
    )
    print("Detected intervals:")
    print_intervals(item.detection_result.detected_intervals_sec)
    print(
        f"Precision={item.metrics.precision:.3f}, "
        f"Recall={item.metrics.recall:.3f}, "
        f"F1={f1_score:.3f}, "
        f"TP={item.metrics.true_positive}, "
        f"FP={item.metrics.false_positive}, "
        f"FN={item.metrics.false_negative}"
    )
    print("Audio saved:")
    print(f"  - {item.artifacts.reference_audio_path}")
    print(f"  - {item.artifacts.robotic_target_audio_path}")
    print(f"  - {item.artifacts.detection_input_audio_path}")
    print(f"  - {item.artifacts.aligned_reference_audio_path}")
    print(f"  - {item.artifacts.aligned_target_audio_path}")
    print("Figures saved:")
    print(f"  - {item.artifacts.detection_figure_path}")
    print(f"  - {item.artifacts.waveform_figure_path}")
    print()


def main() -> None:
    """Run reference-available robotic segment detection."""
    reference_audio = load_audio_container(_REFERENCE_FILEPATH)
    detector = ReferenceSegmentDetector()
    results = [
        evaluate_variant(
            reference_audio,
            variant=variant,
            detector=detector,
        )
        for variant in _PROCESSOR_VARIANTS
    ]
    summary_output_path = save_summary_report(results)

    print(f"Reference: {_REFERENCE_FILEPATH}")
    print(
        "Perturbations: "
        f"delay={_GLOBAL_DELAY_SEC * 1000.0:.0f} ms, "
        f"white-noise SNR={_NOISE_SNR_DB:.0f} dB"
    )
    print(
        "Ground truth intervals: "
        + ", ".join(
            f"{start_sec:.2f}s-{end_sec:.2f}s"
            for start_sec, end_sec in _INTERVALS
        )
    )
    print()

    for item in results:
        print_variant_result(item)

    print("Summary:")
    for item in results:
        print(
            f"  - {item.variant.label}: "
            f"precision={item.metrics.precision:.3f}, "
            f"recall={item.metrics.recall:.3f}, "
            f"f1={compute_f1_score(item.metrics):.3f}"
        )
    print(f"Summary report saved: {summary_output_path}")


if __name__ == "__main__":
    main()
