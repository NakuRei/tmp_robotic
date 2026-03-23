"""Detect robotic segments without a paired clean reference.

Usage
-----
    uv run python examples/detect_robotic_segments_no_reference.py
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from scipy.io.wavfile import WavFileWarning

from robotic.audio.detection.no_reference_segment import (
    NoReferenceCalibrationClip,
    NoReferenceSegmentDetectionResult,
    NoReferenceSegmentDetector,
)
from robotic.audio.detection.reference_segment import (
    DetectionMetrics,
    compute_detection_metrics,
)
from robotic.audio.model import AudioContainer
from robotic.audio.processor import (
    AddWhiteNoiseSnrDb,
    ChannelVocoder,
    GainDb,
    RingModulator,
    SawtoothCarrier,
    SegmentExtractor,
    SegmentProcessor,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_SAMPLE_VOICE_PATHS = (
    Path("data/sample_voice/02.femal.wav"),
    Path("data/sample_voice/02.male.wav"),
    Path("data/sample_voice/seigen10byou_01.wav"),
)
_CALIBRATION_MIXES = (1.0, 0.3)
_EVALUATION_MIXES = (1.0, 0.3)
_ARTIFACT_OUTPUT_DIRECTORY = Path(
    "outputs/detect_robotic_segments_no_reference"
)
_FIGURE_OUTPUT_DIRECTORY = _ARTIFACT_OUTPUT_DIRECTORY / "figures"
_AUDIO_OUTPUT_DIRECTORY = _ARTIFACT_OUTPUT_DIRECTORY / "audio"


@dataclass(frozen=True)
class TargetOutputSpec:
    """Naming information for one reported detection target."""

    label: str
    output_stem: str


@dataclass(frozen=True)
class SavedDetectionArtifacts:
    """Saved files produced for one detection result."""

    figure_path: Path
    full_audio_path: Path
    segment_paths: list[Path]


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


def _apply_ring_modulation(
    path: Path,
    *,
    mix: float,
) -> NoReferenceCalibrationClip:
    audio = _load_audio_container(path)
    intervals_sec = _processing_intervals(audio.duration_sec)
    processed = audio
    for start_sec, end_sec in intervals_sec:
        processed = SegmentProcessor(
            RingModulator(120.0, mix=mix),
            start_sec=start_sec,
            end_sec=end_sec,
        ).process(processed)
    return NoReferenceCalibrationClip(
        signal=processed.signal[:, 0].astype(np.float64),
        sample_rate=processed.sample_rate,
        positive_intervals_sec=intervals_sec,
    )


def _apply_vocoder(
    path: Path,
    *,
    mix: float,
) -> NoReferenceCalibrationClip:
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
    return NoReferenceCalibrationClip(
        signal=processed.signal[:, 0].astype(np.float64),
        sample_rate=processed.sample_rate,
        positive_intervals_sec=intervals_sec,
    )


def _apply_gain_only(path: Path) -> NoReferenceCalibrationClip:
    audio = _load_audio_container(path)
    processed = GainDb(2.0).process(audio)
    return NoReferenceCalibrationClip(
        signal=processed.signal[:, 0].astype(np.float64),
        sample_rate=processed.sample_rate,
    )


def _apply_white_noise(path: Path) -> NoReferenceCalibrationClip:
    audio = _load_audio_container(path)
    processed = AddWhiteNoiseSnrDb(40.0, seed=0).process(audio)
    return NoReferenceCalibrationClip(
        signal=processed.signal[:, 0].astype(np.float64),
        sample_rate=processed.sample_rate,
    )


def _build_calibration_clips() -> list[NoReferenceCalibrationClip]:
    clips: list[NoReferenceCalibrationClip] = []
    for fixture_path in _SAMPLE_VOICE_PATHS:
        audio = _load_audio_container(fixture_path)
        for mix in _CALIBRATION_MIXES:
            clips.extend(
                [
                    _apply_ring_modulation(fixture_path, mix=mix),
                    _apply_vocoder(fixture_path, mix=mix),
                ]
            )
        clips.extend(
            [
                NoReferenceCalibrationClip(
                    signal=audio.signal[:, 0].astype(np.float64),
                    sample_rate=audio.sample_rate,
                ),
                _apply_gain_only(fixture_path),
                _apply_white_noise(fixture_path),
            ]
        )
    return clips


def _mix_output_suffix(mix: float) -> str:
    return f"mix_{str(mix).replace('.', '_')}"


def _shade_intervals(
    axis: Axes,
    intervals_sec: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    *,
    color: str,
    alpha: float,
    label: str,
) -> None:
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


def _save_detection_figure(
    *,
    output_stem: str,
    clip: NoReferenceCalibrationClip,
    result: NoReferenceSegmentDetectionResult,
) -> Path:
    _FIGURE_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    output_path = _FIGURE_OUTPUT_DIRECTORY / f"{output_stem}.png"
    signal_time_sec = (
        np.arange(len(clip.signal), dtype=np.float64) / clip.sample_rate
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(14, 7),
        sharex=True,
    )
    waveform_axis = axes[0]
    score_axis = axes[1]

    waveform_axis.plot(
        signal_time_sec,
        clip.signal,
        color="steelblue",
        linewidth=0.55,
        label="Target",
    )
    _shade_intervals(
        waveform_axis,
        clip.positive_intervals_sec,
        color="green",
        alpha=0.18,
        label="Ground Truth",
    )
    _shade_intervals(
        waveform_axis,
        result.detected_intervals_sec,
        color="tomato",
        alpha=0.20,
        label="Detected",
    )
    waveform_axis.set_ylabel("Amplitude")
    waveform_axis.set_title("Waveform")
    waveform_axis.legend(loc="upper right")
    waveform_axis.grid(alpha=0.25)

    score_axis.plot(
        result.frame_score.frame_center_times_sec,
        result.frame_score.roboticness_score,
        color="black",
        linewidth=1.0,
        label="Roboticness score",
    )
    score_axis.axhline(
        result.frame_score.seed_threshold,
        color="tomato",
        linestyle="--",
        linewidth=1.0,
        label="Seed threshold",
    )
    score_axis.axhline(
        result.frame_score.grow_threshold,
        color="orange",
        linestyle=":",
        linewidth=1.0,
        label="Grow threshold",
    )
    _shade_intervals(
        score_axis,
        clip.positive_intervals_sec,
        color="green",
        alpha=0.18,
        label="Ground Truth",
    )
    _shade_intervals(
        score_axis,
        result.detected_intervals_sec,
        color="tomato",
        alpha=0.20,
        label="Detected",
    )
    score_axis.set_xlabel("Time [s]")
    score_axis.set_ylabel("Score")
    score_axis.set_title("Frame Score")
    score_axis.legend(loc="upper right")
    score_axis.grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def _clip_to_audio_container(
    clip: NoReferenceCalibrationClip,
) -> AudioContainer:
    return AudioContainer(
        signal=clip.signal[:, np.newaxis].astype(np.float32, copy=False),
        sample_rate=clip.sample_rate,
    )


def _save_full_audio(
    *,
    output_stem: str,
    clip: NoReferenceCalibrationClip,
) -> Path:
    _AUDIO_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    output_path = _AUDIO_OUTPUT_DIRECTORY / f"{output_stem}.wav"
    _clip_to_audio_container(clip).save_to_wav(output_path)
    return output_path


def _save_detected_segments(
    *,
    output_stem: str,
    clip: NoReferenceCalibrationClip,
    result: NoReferenceSegmentDetectionResult,
) -> list[Path]:
    segment_directory = _AUDIO_OUTPUT_DIRECTORY / output_stem
    segment_directory.mkdir(parents=True, exist_ok=True)
    audio = _clip_to_audio_container(clip)
    output_paths: list[Path] = []

    for index, (start_sec, end_sec) in enumerate(
        result.detected_intervals_sec,
        start=1,
    ):
        segment = SegmentExtractor(
            start_sec=start_sec,
            end_sec=end_sec,
        ).process(audio)
        output_path = segment_directory / f"segment_{index:02d}.wav"
        segment.save_to_wav(output_path)
        output_paths.append(output_path)

    return output_paths


def _save_detection_metadata(
    *,
    spec: TargetOutputSpec,
    clip: NoReferenceCalibrationClip,
    result: NoReferenceSegmentDetectionResult,
    metrics: DetectionMetrics,
    artifacts: SavedDetectionArtifacts,
) -> Path:
    _ARTIFACT_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    output_path = _ARTIFACT_OUTPUT_DIRECTORY / f"{spec.output_stem}.json"
    metadata = {
        "label": spec.label,
        "sample_rate_hz": clip.sample_rate,
        "duration_sec": len(clip.signal) / clip.sample_rate,
        "ground_truth_intervals_sec": [
            [float(start_sec), float(end_sec)]
            for start_sec, end_sec in clip.positive_intervals_sec
        ],
        "detected_intervals_sec": [
            [float(start_sec), float(end_sec)]
            for start_sec, end_sec in result.detected_intervals_sec
        ],
        "precision": metrics.precision,
        "recall": metrics.recall,
        "figure_path": str(artifacts.figure_path),
        "full_audio_path": str(artifacts.full_audio_path),
        "segment_paths": [str(path) for path in artifacts.segment_paths],
    }
    output_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def _report_target(
    detector: NoReferenceSegmentDetector,
    *,
    label: str,
    output_stem: str,
    clip: NoReferenceCalibrationClip,
) -> None:
    result = detector.detect_intervals(
        clip.signal,
        sample_rate=clip.sample_rate,
    )
    metrics = compute_detection_metrics(
        result.frame_score.frame_center_times_sec,
        result.detected_intervals_sec,
        clip.positive_intervals_sec,
    )
    spec = TargetOutputSpec(label=label, output_stem=output_stem)
    figure_path = _save_detection_figure(
        output_stem=output_stem,
        clip=clip,
        result=result,
    )
    full_audio_path = _save_full_audio(
        output_stem=output_stem,
        clip=clip,
    )
    segment_paths = _save_detected_segments(
        output_stem=output_stem,
        clip=clip,
        result=result,
    )
    artifacts = SavedDetectionArtifacts(
        figure_path=figure_path,
        full_audio_path=full_audio_path,
        segment_paths=segment_paths,
    )
    metadata_path = _save_detection_metadata(
        spec=spec,
        clip=clip,
        result=result,
        metrics=metrics,
        artifacts=artifacts,
    )
    print(f"{label}:")
    print(f"  detected_intervals={result.detected_intervals_sec}")
    print(f"  precision={metrics.precision:.3f}")
    print(f"  recall={metrics.recall:.3f}")
    print(f"  figure={figure_path}")
    print(f"  full_audio={full_audio_path}")
    print(f"  segments={segment_paths}")
    print(f"  metadata={metadata_path}")


def main() -> None:
    """Run the no-reference robotic-segment example."""
    detector = NoReferenceSegmentDetector.from_calibration_clips(
        _build_calibration_clips()
    )

    for fixture_path in _SAMPLE_VOICE_PATHS:
        for mix in _EVALUATION_MIXES:
            mix_suffix = _mix_output_suffix(mix)
            _report_target(
                detector,
                label=f"{fixture_path.name} / ring / mix={mix}",
                output_stem=f"{fixture_path.stem}_ring_{mix_suffix}",
                clip=_apply_ring_modulation(fixture_path, mix=mix),
            )
            _report_target(
                detector,
                label=f"{fixture_path.name} / vocoder / mix={mix}",
                output_stem=f"{fixture_path.stem}_vocoder_{mix_suffix}",
                clip=_apply_vocoder(fixture_path, mix=mix),
            )


if __name__ == "__main__":
    main()
