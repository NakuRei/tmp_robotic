"""Compare continuous robotic-speech processors on the same segment.

The script loads one mono segment, applies the newly added continuous
speech processors, and saves comparison figures and WAV files under
``outputs/compare_continuous_robotic_processors/``.

Compared processors
-------------------
- ``VoiceBandLimiter``
- ``AmplitudeQuantizer``
- ``RingModulator``
- ``ChannelVocoder``
- ``LpcVocoder``
- ``SpeechCodecDegrader``

Generated figures
-----------------
- waveform / spectrum / spectrogram comparison
- mean HNR summary
- spectral-flatness summary
- inharmonicity summary
- RMS-delta summary

Usage
-----
    uv run python examples/compare_continuous_robotic_processors.py
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as scipy_signal

import robotic
from robotic.audio.analysis import harmonic as harmonic_analysis
from robotic.audio.analysis import inharmonicity as inharmonicity_analysis
from robotic.audio.analysis import spectral as spectral_analysis
from robotic.audio.processor.extractor import ChannelExtractor, SegmentExtractor

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_EPSILON = np.finfo(np.float64).eps
_REFERENCE_COLOR = "0.75"
_BAND_LIMIT_COLOR = "steelblue"
_QUANTIZER_COLOR = "darkorange"
_RING_MOD_COLOR = "slateblue"
_CHANNEL_VOCODER_COLOR = "mediumpurple"
_LPC_COLOR = "seagreen"
_CODEC_COLOR = "crimson"
_SPECTROGRAM_CMAP = "magma"
_MIN_SPECTRAL_SAMPLES = 2
_F0_MIN_HZ = 80.0
_F0_MAX_HZ = 400.0


@dataclasses.dataclass(frozen=True)
class ComparisonConfig:
    """Configuration for continuous-processor comparison."""

    filepath: Path = Path("data/sample_voice/02.male.wav")
    start_sec: float = 0.0
    end_sec: float | None = None
    channel: int = 0
    n_fft: int = 2048
    hop_length: int = 512
    display_max_frequency_hz: float = 4000.0
    voice_band_hz: tuple[float, float] = (300.0, 3400.0)
    quantization_bits: int = 6
    ring_modulator_carrier_frequency_hz: float = 30.0
    ring_modulator_mix: float = 0.3
    vocoder_carrier_frequency_hz: float = 100.0
    vocoder_n_bands: int = 16
    vocoder_frequency_range_hz: tuple[float, float] = (80.0, 3400.0)
    vocoder_envelope_smoothing_ms: float = 10.0
    vocoder_mix: float = 0.3
    lpc_prediction_order: int = 16
    lpc_frame_duration_ms: float = 20.0
    lpc_frame_hop_ms: float = 10.0
    lpc_pre_emphasis: float = 0.95
    codec_prediction_order: int = 12
    codec_frame_duration_ms: float = 20.0
    codec_frame_hop_ms: float = 10.0
    codec_pre_emphasis: float = 0.95
    output_directory: Path = Path(
        "outputs/compare_continuous_robotic_processors"
    )
    output_filepath: Path | None = None
    show_plots: bool = False

    def __post_init__(self) -> None:
        """Validate configuration values and resolve defaults."""
        self._validate_segment_selection()
        self._validate_spectral_settings()
        self._validate_processor_settings()
        self._resolve_output_path()

    def _validate_segment_selection(self) -> None:
        """Validate segment bounds and channel selection."""
        if self.start_sec < 0.0:
            msg = f"start_sec must be non-negative, got {self.start_sec}."
            raise ValueError(msg)
        if self.end_sec is not None and self.end_sec <= self.start_sec:
            msg = (
                f"end_sec ({self.end_sec}) must be greater than "
                f"start_sec ({self.start_sec})."
            )
            raise ValueError(msg)
        if self.channel < 0:
            msg = f"channel must be non-negative, got {self.channel}."
            raise ValueError(msg)

    def _validate_spectral_settings(self) -> None:
        """Validate shared spectral-analysis settings."""
        if self.n_fft <= 0:
            msg = f"n_fft must be positive, got {self.n_fft}."
            raise ValueError(msg)
        if self.hop_length <= 0:
            msg = f"hop_length must be positive, got {self.hop_length}."
            raise ValueError(msg)
        if self.hop_length >= self.n_fft:
            msg = (
                "hop_length must be smaller than n_fft, "
                f"got hop_length={self.hop_length}, n_fft={self.n_fft}."
            )
            raise ValueError(msg)
        if self.display_max_frequency_hz <= 0.0:
            msg = (
                "display_max_frequency_hz must be positive, "
                f"got {self.display_max_frequency_hz}."
            )
            raise ValueError(msg)

    def _validate_processor_settings(self) -> None:
        """Validate processor-specific configuration values."""
        self._validate_quantizer_settings()
        self._validate_ring_modulator_settings()
        self._validate_vocoder_settings()
        self._validate_lpc_settings()

    def _validate_quantizer_settings(self) -> None:
        """Validate quantizer-related settings."""
        if self.quantization_bits < 1:
            msg = (
                "quantization_bits must be at least 1, "
                f"got {self.quantization_bits}."
            )
            raise ValueError(msg)

    def _validate_ring_modulator_settings(self) -> None:
        """Validate ring-modulator settings."""
        if self.ring_modulator_carrier_frequency_hz <= 0.0:
            msg = (
                "ring_modulator_carrier_frequency_hz must be positive, "
                f"got {self.ring_modulator_carrier_frequency_hz}."
            )
            raise ValueError(msg)
        if not (0.0 <= self.ring_modulator_mix <= 1.0):
            msg = (
                "ring_modulator_mix must be in [0.0, 1.0], "
                f"got {self.ring_modulator_mix}."
            )
            raise ValueError(msg)

    def _validate_vocoder_settings(self) -> None:
        """Validate channel-vocoder settings."""
        if self.vocoder_carrier_frequency_hz <= 0.0:
            msg = (
                "vocoder_carrier_frequency_hz must be positive, "
                f"got {self.vocoder_carrier_frequency_hz}."
            )
            raise ValueError(msg)
        if self.vocoder_n_bands < 1:
            msg = (
                "vocoder_n_bands must be at least 1, "
                f"got {self.vocoder_n_bands}."
            )
            raise ValueError(msg)
        vocoder_low_hz, vocoder_high_hz = self.vocoder_frequency_range_hz
        if vocoder_low_hz <= 0.0:
            msg = (
                "vocoder_frequency_range_hz lower bound must be positive, "
                f"got {vocoder_low_hz}."
            )
            raise ValueError(msg)
        if vocoder_high_hz <= vocoder_low_hz:
            msg = (
                "vocoder_frequency_range_hz upper bound must be greater "
                f"than lower bound, got {self.vocoder_frequency_range_hz!r}."
            )
            raise ValueError(msg)
        if self.vocoder_envelope_smoothing_ms <= 0.0:
            msg = (
                "vocoder_envelope_smoothing_ms must be positive, "
                f"got {self.vocoder_envelope_smoothing_ms}."
            )
            raise ValueError(msg)
        if not (0.0 <= self.vocoder_mix <= 1.0):
            msg = f"vocoder_mix must be in [0.0, 1.0], got {self.vocoder_mix}."
            raise ValueError(msg)

    def _validate_lpc_settings(self) -> None:
        """Validate LPC-based processor settings."""
        if self.lpc_prediction_order < 1:
            msg = (
                "lpc_prediction_order must be at least 1, "
                f"got {self.lpc_prediction_order}."
            )
            raise ValueError(msg)
        if self.codec_prediction_order < 1:
            msg = (
                "codec_prediction_order must be at least 1, "
                f"got {self.codec_prediction_order}."
            )
            raise ValueError(msg)

    def _resolve_output_path(self) -> None:
        """Populate the default comparison-figure output path."""
        if self.output_filepath is None:
            object.__setattr__(
                self,
                "output_filepath",
                self.output_directory / "comparison.png",
            )


@dataclasses.dataclass(frozen=True)
class VariantSpec:
    """Processing specification for one comparison row."""

    label: str
    filename: str
    color: str
    processor: robotic.audio.processor.AudioProcessor | None


@dataclasses.dataclass(frozen=True)
class VariantAnalysis:
    """Analysis results for one original or processed signal."""

    label: str
    filename: str
    color: str
    audio: robotic.audio.model.AudioContainer
    times_sec: np.ndarray
    spectrum_freqs_hz: np.ndarray
    spectrum_db: np.ndarray
    spectrogram_freqs_hz: np.ndarray
    spectrogram_times_sec: np.ndarray
    spectrogram_db: np.ndarray
    mean_hnr_db: float
    mean_flatness_db: float
    mean_inharmonicity: float
    rms_delta: float
    peak_delta: float


CONFIG = ComparisonConfig()


def load_extracted_audio(
    config: ComparisonConfig,
) -> robotic.audio.model.AudioContainer:
    """Load one channel from a WAV file via extractor processors."""
    audio = robotic.audio.model.AudioContainer.from_wav(config.filepath)
    extracted_segment = SegmentExtractor(
        start_sec=config.start_sec,
        end_sec=config.end_sec,
    ).process(audio)
    return ChannelExtractor(channel=config.channel).process(extracted_segment)


def build_variant_specs(config: ComparisonConfig) -> list[VariantSpec]:
    """Build processor variants to compare on the same input segment."""
    low_hz, high_hz = config.voice_band_hz
    return [
        VariantSpec(
            label="Original",
            filename="original.wav",
            color=_REFERENCE_COLOR,
            processor=None,
        ),
        VariantSpec(
            label="VoiceBandLimiter",
            filename="voice_band_limiter.wav",
            color=_BAND_LIMIT_COLOR,
            processor=robotic.audio.processor.VoiceBandLimiter(
                low_frequency_hz=low_hz,
                high_frequency_hz=high_hz,
            ),
        ),
        VariantSpec(
            label="AmplitudeQuantizer",
            filename="amplitude_quantizer.wav",
            color=_QUANTIZER_COLOR,
            processor=robotic.audio.processor.AmplitudeQuantizer(
                bits=config.quantization_bits,
                mix=0.5,
            ),
        ),
        VariantSpec(
            label="RingModulator",
            filename="ring_modulator.wav",
            color=_RING_MOD_COLOR,
            processor=robotic.audio.processor.RingModulator(
                carrier_frequency_hz=config.ring_modulator_carrier_frequency_hz,
                mix=config.ring_modulator_mix,
            ),
        ),
        VariantSpec(
            label="ChannelVocoder",
            filename="channel_vocoder.wav",
            color=_CHANNEL_VOCODER_COLOR,
            processor=robotic.audio.processor.ChannelVocoder(
                carrier_waveform=robotic.audio.processor.SawtoothCarrier(
                    frequency_hz=config.vocoder_carrier_frequency_hz,
                ),
                n_bands=config.vocoder_n_bands,
                frequency_range_hz=config.vocoder_frequency_range_hz,
                envelope_smoothing_ms=config.vocoder_envelope_smoothing_ms,
                mix=config.vocoder_mix,
            ),
        ),
        VariantSpec(
            label="LpcVocoder",
            filename="lpc_vocoder.wav",
            color=_LPC_COLOR,
            processor=robotic.audio.processor.LpcVocoder(
                prediction_order=config.lpc_prediction_order,
                frame_duration_ms=config.lpc_frame_duration_ms,
                frame_hop_ms=config.lpc_frame_hop_ms,
                pre_emphasis=config.lpc_pre_emphasis,
                mix=0.5,
            ),
        ),
        VariantSpec(
            label="SpeechCodecDegrader",
            filename="speech_codec_degrader.wav",
            color=_CODEC_COLOR,
            processor=robotic.audio.processor.SpeechCodecDegrader(
                prediction_order=config.codec_prediction_order,
                frame_duration_ms=config.codec_frame_duration_ms,
                frame_hop_ms=config.codec_frame_hop_ms,
                voice_band_hz=config.voice_band_hz,
                quantization_bits=config.quantization_bits,
                pre_emphasis=config.codec_pre_emphasis,
                mix=0.3,
            ),
        ),
    ]


def resolve_spectral_window(
    signal_length: int,
    *,
    n_fft: int,
    hop_length: int,
) -> tuple[int, int]:
    """Resolve an STFT window that remains valid for short signals."""
    if signal_length < _MIN_SPECTRAL_SAMPLES:
        msg = (
            "Signal must contain at least "
            f"{_MIN_SPECTRAL_SAMPLES} samples for spectral analysis, "
            f"got {signal_length}."
        )
        raise ValueError(msg)

    window_length = min(n_fft, signal_length)
    effective_hop_length = min(hop_length, max(window_length - 1, 1))
    overlap_length = window_length - effective_hop_length
    return window_length, overlap_length


def compute_spectrogram_db(
    audio_container: robotic.audio.model.AudioContainer,
    *,
    n_fft: int,
    hop_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a spectrogram in dB for single-channel audio."""
    window_length, overlap_length = resolve_spectral_window(
        audio_container.n_samples,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    freqs_hz, times_sec, power = scipy_signal.spectrogram(
        audio_container.signal,
        fs=audio_container.sample_rate,
        window="hann",
        nperseg=window_length,
        noverlap=overlap_length,
        detrend=False,
        scaling="spectrum",
        mode="psd",
        axis=0,
    )
    spectrogram_db = 10.0 * np.log10(np.maximum(power[:, 0, :], _EPSILON))
    return freqs_hz, times_sec, spectrogram_db


def extract_mono_signal(
    audio_container: robotic.audio.model.AudioContainer,
) -> np.ndarray:
    """Return a float64 mono view of a single-channel audio container."""
    return audio_container.signal[:, 0].astype(np.float64, copy=False)


def resolve_feature_window(
    audio_container: robotic.audio.model.AudioContainer,
    *,
    n_fft: int,
    hop_length: int,
) -> tuple[int, int]:
    """Resolve a valid window length and hop length for frame features."""
    window_length, overlap_length = resolve_spectral_window(
        audio_container.n_samples,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    return window_length, window_length - overlap_length


def build_variant_analyses(
    config: ComparisonConfig,
) -> list[VariantAnalysis]:
    """Build analysis results for the original and each processor."""
    original_audio = load_extracted_audio(config)
    variants: list[VariantAnalysis] = []

    for spec in build_variant_specs(config):
        audio = (
            original_audio
            if spec.processor is None
            else spec.processor.process(original_audio)
        )
        mono_signal = extract_mono_signal(audio)
        spectrum_freqs_hz, spectrum_db = (
            spectral_analysis.spectrum_db_from_signal(
                mono_signal,
                sample_rate=audio.sample_rate,
            )
        )
        (
            spectrogram_freqs_hz,
            spectrogram_times_sec,
            spectrogram_db,
        ) = compute_spectrogram_db(
            audio,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
        )
        delta = audio.signal - original_audio.signal
        times_sec = np.arange(audio.n_samples, dtype=np.float64) / (
            audio.sample_rate
        )
        window_length, effective_hop_length = resolve_feature_window(
            audio,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
        )
        variants.append(
            VariantAnalysis(
                label=spec.label,
                filename=spec.filename,
                color=spec.color,
                audio=audio,
                times_sec=times_sec,
                spectrum_freqs_hz=spectrum_freqs_hz,
                spectrum_db=spectrum_db,
                spectrogram_freqs_hz=spectrogram_freqs_hz,
                spectrogram_times_sec=spectrogram_times_sec,
                spectrogram_db=spectrogram_db,
                mean_hnr_db=harmonic_analysis.mean_hnr_db(
                    mono_signal,
                    sample_rate=audio.sample_rate,
                    frame_length=window_length,
                    hop_length=effective_hop_length,
                    pitch_frequency_range_hz=(_F0_MIN_HZ, _F0_MAX_HZ),
                ),
                mean_flatness_db=spectral_analysis.mean_spectral_flatness_db(
                    mono_signal,
                    n_fft=window_length,
                    hop_length=effective_hop_length,
                    center=False,
                ),
                mean_inharmonicity=inharmonicity_analysis.mean_inharmonicity(
                    mono_signal,
                    sample_rate=audio.sample_rate,
                    frame_length=window_length,
                    hop_length=effective_hop_length,
                ),
                rms_delta=float(np.sqrt(np.mean(delta**2))),
                peak_delta=float(np.max(np.abs(delta))),
            )
        )

    return variants


def plot_variants(
    config: ComparisonConfig,
    variants: list[VariantAnalysis],
) -> Figure:
    """Plot waveform, spectrum, and spectrogram for all variants."""
    reference = variants[0]
    figure, axes = plt.subplots(
        len(variants),
        3,
        figsize=(14, 2.6 * len(variants)),
        sharex="col",
        constrained_layout=True,
    )
    axes_2d = np.atleast_2d(axes)

    display_mask = (
        reference.spectrum_freqs_hz <= config.display_max_frequency_hz
    )
    global_spectrogram_min_db = min(
        float(np.min(variant.spectrogram_db)) for variant in variants
    )
    global_spectrogram_max_db = max(
        float(np.max(variant.spectrogram_db)) for variant in variants
    )

    for row_index, variant in enumerate(variants):
        waveform_ax = axes_2d[row_index, 0]
        spectrum_ax = axes_2d[row_index, 1]
        spectrogram_ax = axes_2d[row_index, 2]

        waveform_ax.plot(
            reference.times_sec,
            extract_mono_signal(reference.audio),
            color=_REFERENCE_COLOR,
            linewidth=0.8,
            label="Original" if row_index == 0 else None,
        )
        waveform_ax.plot(
            variant.times_sec,
            extract_mono_signal(variant.audio),
            color=variant.color,
            linewidth=0.8,
            label=variant.label if row_index == 0 else None,
        )
        waveform_ax.grid(axis="y", linewidth=0.4, alpha=0.5)

        spectrum_ax.plot(
            reference.spectrum_freqs_hz[display_mask],
            reference.spectrum_db[display_mask],
            color=_REFERENCE_COLOR,
            linewidth=0.8,
            label="Original" if row_index == 0 else None,
        )
        spectrum_ax.plot(
            variant.spectrum_freqs_hz[display_mask],
            variant.spectrum_db[display_mask],
            color=variant.color,
            linewidth=0.8,
            label=variant.label if row_index == 0 else None,
        )
        spectrum_ax.grid(axis="y", linewidth=0.4, alpha=0.5)

        mesh = spectrogram_ax.pcolormesh(
            variant.spectrogram_times_sec,
            variant.spectrogram_freqs_hz,
            variant.spectrogram_db,
            shading="auto",
            cmap=_SPECTROGRAM_CMAP,
            vmin=global_spectrogram_min_db,
            vmax=global_spectrogram_max_db,
        )
        spectrogram_ax.set_ylim(0.0, config.display_max_frequency_hz)

        if row_index == 0:
            waveform_ax.set_title("Waveform")
            spectrum_ax.set_title("Magnitude spectrum")
            spectrogram_ax.set_title("Spectrogram")

        label_text = variant.label
        if row_index > 0:
            label_text += (
                f"\nRMS Δ={variant.rms_delta:.3f}"
                f"\nPeak Δ={variant.peak_delta:.3f}"
            )
        waveform_ax.set_ylabel(label_text, fontsize=9)

    axes_2d[-1, 0].set_xlabel("Time (s)")
    axes_2d[-1, 1].set_xlabel("Frequency (Hz)")
    axes_2d[-1, 2].set_xlabel("Time (s)")
    axes_2d[0, 0].legend(loc="upper right", fontsize=8)
    figure.colorbar(
        mesh,
        ax=axes_2d[:, 2],
        label="Power (dB)",
    )
    if config.end_sec is None:
        time_range_text = f"{config.start_sec:.2f} s - end"
    else:
        time_range_text = f"{config.start_sec:.2f} s - {config.end_sec:.2f} s"
    figure.suptitle(
        "Continuous robotic-processor comparison\n"
        f"{config.filepath.name}  "
        f"{time_range_text},  "
        f"channel {config.channel}",
        fontsize=13,
    )
    return figure


def plot_metric_summary(
    variants: list[VariantAnalysis],
    *,
    values: list[float],
    title: str,
    ylabel: str,
    subtitle: str,
) -> Figure:
    """Plot one scalar comparison metric as a bar chart."""
    labels = [variant.label for variant in variants]
    colors = [variant.color for variant in variants]

    figure, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    bars = ax.bar(labels, values, color=colors)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.tick_params(axis="x", rotation=20)
    figure.suptitle(subtitle, fontsize=11)

    finite_values = [value for value in values if np.isfinite(value)]
    if finite_values:
        value_range = max(finite_values) - min(finite_values)
        text_offset = max(0.02 * max(np.abs(finite_values)), 0.05 * value_range)
    else:
        text_offset = 0.0

    for bar, value in zip(bars, values, strict=True):
        if np.isfinite(value):
            annotation = f"{value:.2f}"
            text_y = value + text_offset
        else:
            annotation = "n/a"
            text_y = 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            text_y,
            annotation,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    return figure


def plot_hnr_summary(variants: list[VariantAnalysis]) -> Figure:
    """Plot mean HNR values for all variants."""
    return plot_metric_summary(
        variants,
        values=[variant.mean_hnr_db for variant in variants],
        title="Mean HNR by processor",
        ylabel="HNR (dB)",
        subtitle="Lower values indicate weaker harmonic structure.",
    )


def plot_flatness_summary(variants: list[VariantAnalysis]) -> Figure:
    """Plot mean spectral flatness values for all variants."""
    return plot_metric_summary(
        variants,
        values=[variant.mean_flatness_db for variant in variants],
        title="Mean spectral flatness by processor",
        ylabel="Spectral flatness (dB)",
        subtitle="Values closer to 0 dB indicate a flatter spectrum.",
    )


def plot_inharmonicity_summary(
    variants: list[VariantAnalysis],
) -> Figure:
    """Plot mean inharmonicity values for all variants."""
    return plot_metric_summary(
        variants,
        values=[variant.mean_inharmonicity for variant in variants],
        title="Mean inharmonicity by processor",
        ylabel="Inharmonicity",
        subtitle="Higher values indicate peaks farther from harmonic ratios.",
    )


def plot_rms_delta_summary(variants: list[VariantAnalysis]) -> Figure:
    """Plot RMS deltas against the original signal."""
    return plot_metric_summary(
        variants,
        values=[variant.rms_delta for variant in variants],
        title="RMS difference from original",
        ylabel="RMS Δ",
        subtitle="Higher values indicate larger sample-domain change.",
    )


def main() -> None:
    """Run the comparison and save figures and WAV files."""
    variants = build_variant_analyses(CONFIG)
    CONFIG.output_directory.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        output_filepath = CONFIG.output_directory / variant.filename
        variant.audio.save_to_wav(output_filepath)
        print(f"Saved audio -> {output_filepath}")

    if CONFIG.output_filepath is None:
        msg = "Expected default comparison output path to be resolved."
        raise RuntimeError(msg)

    figures_to_save: list[tuple[Figure, Path]] = [
        (plot_variants(CONFIG, variants), CONFIG.output_filepath),
        (
            plot_hnr_summary(variants),
            CONFIG.output_directory / "hnr_summary.png",
        ),
        (
            plot_flatness_summary(variants),
            CONFIG.output_directory / "spectral_flatness_summary.png",
        ),
        (
            plot_inharmonicity_summary(variants),
            CONFIG.output_directory / "inharmonicity_summary.png",
        ),
        (
            plot_rms_delta_summary(variants),
            CONFIG.output_directory / "rms_delta_summary.png",
        ),
    ]

    for figure, output_filepath in figures_to_save:
        output_filepath.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_filepath, dpi=150)
        print(f"Saved figure -> {output_filepath}")

    if not CONFIG.show_plots:
        for figure, _ in figures_to_save:
            plt.close(figure)
        return

    plt.show()
    for figure, _ in figures_to_save:
        plt.close(figure)


if __name__ == "__main__":
    main()
