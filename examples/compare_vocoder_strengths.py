"""Compare channel-vocoder mix strengths on the same speech segment.

The script loads one mono segment, applies the channel vocoder with
multiple dry/wet ``mix`` values, and plots the results side by side:

- waveform
- magnitude spectrum
- spectrogram
- carrier-harmonic analysis figure for vocoder evidence
- HNR summary figure
- spectral-flatness summary figure
- inharmonicity summary figure
- carrier-harmonic-energy summary figure
- WAV files under ``outputs/compare_vocoder_strengths/``

Usage
-----
    uv run python examples/compare_vocoder_strengths.py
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
_VARIANT_COLOR = "steelblue"
_SPECTRUM_COLOR = "tomato"
_SPECTROGRAM_CMAP = "magma"
_MIN_SPECTRAL_SAMPLES = 2
_MIN_SPECTRUM_BINS = 2
_F0_MIN_HZ = 80.0
_F0_MAX_HZ = 400.0


@dataclasses.dataclass(frozen=True)
class ComparisonConfig:
    """Configuration for the channel-vocoder comparison plot.

    Attributes
    ----------
    filepath : Path
        Path to the source WAV file.
    start_sec : float
        Segment start time in seconds.
    end_sec : float
        Segment end time in seconds.
    channel : int
        Zero-based channel index to analyse.
    carrier_frequency_hz : float
        Fundamental frequency of the vocoder carrier in Hz.
    n_bands : int
        Number of vocoder analysis/synthesis bands.
    frequency_range_hz : tuple[float, float]
        Frequency range of the vocoder filter bank in Hz.
    envelope_smoothing_ms : float
        Envelope-smoothing time constant in milliseconds.
    mixes : tuple[float, ...]
        Dry/wet blend ratios to compare.
    n_fft : int
        FFT size used for the spectrum and spectrogram.
    hop_length : int
        Analysis hop size in samples.
    output_filepath : Path | None
        File path for saving the comparison figure. If ``None``,
        defaults to ``output_directory / "comparison.png"``.
    analysis_output_filepath : Path | None
        File path for saving the carrier-harmonic analysis figure.
        If ``None``, defaults to
        ``output_directory / "carrier_harmonic_analysis.png"``.
    output_directory : Path
        Directory for saving the compared WAV files.
    analysis_max_frequency_hz : float
        Upper frequency bound for the carrier-harmonic figure.
    analysis_harmonic_count : int
        Number of carrier harmonics to highlight in the analysis figure.
    """

    filepath: Path = Path("data/sample_voice/02.male.wav")
    start_sec: float = 0.0
    end_sec: float | None = None
    channel: int = 0
    carrier_frequency_hz: float = 100.0
    n_bands: int = 16
    frequency_range_hz: tuple[float, float] = (80.0, 8000.0)
    envelope_smoothing_ms: float = 10.0
    mixes: tuple[float, ...] = (0.15, 0.30, 0.60, 1.0)
    n_fft: int = 2048
    hop_length: int = 512
    output_filepath: Path | None = None
    analysis_output_filepath: Path | None = None
    output_directory: Path = Path("outputs/compare_vocoder_strengths")
    analysis_max_frequency_hz: float = 2000.0
    analysis_harmonic_count: int = 20

    def __post_init__(self) -> None:
        """Validate configuration values."""
        self._validate_segment_selection()
        self._validate_vocoder_settings()
        self._validate_mixing_and_fft()
        self._validate_analysis_settings()
        self._resolve_output_paths()

    def _validate_segment_selection(self) -> None:
        """Validate selected segment bounds and channel index."""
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

    def _validate_vocoder_settings(self) -> None:
        """Validate vocoder carrier and filter-bank settings."""
        if self.carrier_frequency_hz <= 0.0:
            msg = (
                "carrier_frequency_hz must be positive, "
                f"got {self.carrier_frequency_hz}."
            )
            raise ValueError(msg)
        if self.n_bands < 1:
            msg = f"n_bands must be at least 1, got {self.n_bands}."
            raise ValueError(msg)
        low_hz, high_hz = self.frequency_range_hz
        if low_hz <= 0.0:
            msg = (
                "frequency_range_hz lower bound must be positive, "
                f"got {low_hz}."
            )
            raise ValueError(msg)
        if high_hz <= low_hz:
            msg = (
                "frequency_range_hz upper bound must be greater than "
                f"lower bound, got {self.frequency_range_hz!r}."
            )
            raise ValueError(msg)
        if self.envelope_smoothing_ms <= 0.0:
            msg = (
                "envelope_smoothing_ms must be positive, "
                f"got {self.envelope_smoothing_ms}."
            )
            raise ValueError(msg)

    def _validate_mixing_and_fft(self) -> None:
        """Validate mix values and spectral-analysis settings."""
        if not self.mixes:
            msg = "mixes must contain at least one value."
            raise ValueError(msg)
        invalid_mixes = [mix for mix in self.mixes if not (0.0 <= mix <= 1.0)]
        if invalid_mixes:
            msg = (
                f"mixes must be in the range [0.0, 1.0], got {invalid_mixes!r}."
            )
            raise ValueError(msg)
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

    def _validate_analysis_settings(self) -> None:
        """Validate settings for the carrier-harmonic analysis figure."""
        if self.analysis_max_frequency_hz <= 0.0:
            msg = (
                "analysis_max_frequency_hz must be positive, "
                f"got {self.analysis_max_frequency_hz}."
            )
            raise ValueError(msg)
        if self.analysis_harmonic_count <= 0:
            msg = (
                "analysis_harmonic_count must be positive, "
                f"got {self.analysis_harmonic_count}."
            )
            raise ValueError(msg)

    def _resolve_output_paths(self) -> None:
        """Populate default image output paths when omitted."""
        if self.output_filepath is None:
            object.__setattr__(
                self,
                "output_filepath",
                self.output_directory / "comparison.png",
            )
        if self.analysis_output_filepath is None:
            object.__setattr__(
                self,
                "analysis_output_filepath",
                self.output_directory / "carrier_harmonic_analysis.png",
            )


@dataclasses.dataclass(frozen=True)
class VariantAnalysis:
    """Analysis results for one original or processed signal."""

    label: str
    mix: float | None
    audio: robotic.audio.model.AudioContainer
    times_sec: np.ndarray
    spectrum_freqs_hz: np.ndarray
    spectrum_power: np.ndarray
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
    """Load one channel from a WAV file via extractor processors.

    Parameters
    ----------
    config : ComparisonConfig
        Segment and channel selection.

    Returns
    -------
    AudioContainer
        Single-channel extracted audio segment.
    """
    audio = robotic.audio.model.AudioContainer.from_wav(config.filepath)
    segment_extractor = SegmentExtractor(
        start_sec=config.start_sec,
        end_sec=config.end_sec,
    )
    channel_extractor = ChannelExtractor(channel=config.channel)

    extracted_segment = segment_extractor.process(audio)
    return channel_extractor.process(extracted_segment)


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


def integrate_band_power(
    freqs_hz: np.ndarray,
    power: np.ndarray,
    *,
    center_hz: float,
    bandwidth_hz: float,
) -> float:
    """Integrate spectrum power in a narrow band around one frequency."""
    band_mask = np.abs(freqs_hz - center_hz) <= bandwidth_hz / 2.0
    if np.any(band_mask):
        return float(np.sum(power[band_mask]))

    nearest_index = int(np.argmin(np.abs(freqs_hz - center_hz)))
    return float(power[nearest_index])


def compute_carrier_harmonic_energy_fraction(
    config: ComparisonConfig,
    harmonic_freqs_hz: np.ndarray,
    variant: VariantAnalysis,
) -> float:
    """Measure how much spectrum energy sits on carrier harmonics."""
    if variant.spectrum_freqs_hz.size < _MIN_SPECTRUM_BINS:
        return float("nan")

    display_mask = (
        variant.spectrum_freqs_hz >= config.carrier_frequency_hz
    ) & (variant.spectrum_freqs_hz <= config.analysis_max_frequency_hz)
    if not np.any(display_mask):
        return float("nan")

    frequency_resolution_hz = (
        variant.spectrum_freqs_hz[1] - variant.spectrum_freqs_hz[0]
    )
    bandwidth_hz = max(
        2.0 * frequency_resolution_hz,
        0.5 * config.carrier_frequency_hz,
    )

    harmonic_energy = 0.0
    for harmonic_freq_hz in harmonic_freqs_hz:
        harmonic_energy += integrate_band_power(
            variant.spectrum_freqs_hz,
            variant.spectrum_power,
            center_hz=float(harmonic_freq_hz),
            bandwidth_hz=bandwidth_hz,
        )

    total_energy = float(np.sum(variant.spectrum_power[display_mask]))
    if total_energy <= _EPSILON:
        return float("nan")
    return float(np.clip(harmonic_energy / total_energy, 0.0, 1.0))


def build_variant_analyses(
    config: ComparisonConfig,
) -> list[VariantAnalysis]:
    """Build analysis results for the original and each mix value."""
    original_audio = load_extracted_audio(config)

    analysed_audio: list[
        tuple[str, float | None, robotic.audio.model.AudioContainer]
    ] = [("Original", None, original_audio)]
    for mix in config.mixes:
        carrier = robotic.audio.processor.SawtoothCarrier(
            frequency_hz=config.carrier_frequency_hz,
        )
        vocoder = robotic.audio.processor.ChannelVocoder(
            carrier_waveform=carrier,
            n_bands=config.n_bands,
            frequency_range_hz=config.frequency_range_hz,
            envelope_smoothing_ms=config.envelope_smoothing_ms,
            mix=mix,
        )
        processed_audio = vocoder.process(original_audio)
        analysed_audio.append((f"mix={mix:.2f}", mix, processed_audio))

    variants: list[VariantAnalysis] = []
    for label, variant_mix, audio in analysed_audio:
        mono_signal = extract_mono_signal(audio)
        spectrum_freqs_hz, spectrum_power = (
            spectral_analysis.spectrum_power_from_signal(
                mono_signal,
                sample_rate=audio.sample_rate,
            )
        )
        spectrum_db = spectral_analysis.spectrum_db(
            spectrum_power,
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
                label=label,
                mix=variant_mix,
                audio=audio,
                times_sec=times_sec,
                spectrum_freqs_hz=spectrum_freqs_hz,
                spectrum_power=spectrum_power,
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


def select_carrier_harmonic_frequencies(
    config: ComparisonConfig,
) -> np.ndarray:
    """Select carrier-harmonic guide frequencies for vocoder analysis."""
    harmonic_numbers = np.arange(
        1,
        config.analysis_harmonic_count + 1,
        dtype=np.float64,
    )
    harmonic_freqs_hz = harmonic_numbers * config.carrier_frequency_hz
    return harmonic_freqs_hz[
        harmonic_freqs_hz <= config.analysis_max_frequency_hz
    ]


def plot_variants(
    config: ComparisonConfig,
    variants: list[VariantAnalysis],
) -> Figure:
    """Plot waveform, spectrum, and spectrogram for all variants."""
    n_rows = len(variants)
    figure, axes = plt.subplots(
        n_rows,
        3,
        figsize=(15, 2.9 * n_rows),
        sharex="col",
        constrained_layout=True,
    )
    axes_2d = np.atleast_2d(axes)
    reference = variants[0]

    waveform_limit = max(np.max(np.abs(item.audio.signal)) for item in variants)
    spectrum_min = min(np.min(item.spectrum_db) for item in variants)
    spectrum_max = max(np.max(item.spectrum_db) for item in variants)
    spectrogram_max = max(np.max(item.spectrogram_db) for item in variants)
    spectrogram_min = spectrogram_max - 80.0
    spectrogram_image = None

    for row_index, variant in enumerate(variants):
        waveform_ax = axes_2d[row_index, 0]
        spectrum_ax = axes_2d[row_index, 1]
        spectrogram_ax = axes_2d[row_index, 2]
        row_label = (
            variant.label
            if variant.mix is None
            else (
                f"{variant.label}\n"
                f"RMS Δ={variant.rms_delta:.4f}  "
                f"Peak Δ={variant.peak_delta:.4f}"
            )
        )

        if variant.mix is None:
            waveform_ax.plot(
                variant.times_sec,
                variant.audio.signal[:, 0],
                color=_VARIANT_COLOR,
                linewidth=0.8,
            )
            spectrum_ax.plot(
                variant.spectrum_freqs_hz,
                variant.spectrum_db,
                color=_SPECTRUM_COLOR,
                linewidth=0.8,
            )
        else:
            waveform_ax.plot(
                reference.times_sec,
                reference.audio.signal[:, 0],
                color=_REFERENCE_COLOR,
                linewidth=0.8,
            )
            waveform_ax.plot(
                variant.times_sec,
                variant.audio.signal[:, 0],
                color=_VARIANT_COLOR,
                linewidth=0.8,
            )
            spectrum_ax.plot(
                reference.spectrum_freqs_hz,
                reference.spectrum_db,
                color=_REFERENCE_COLOR,
                linewidth=0.8,
            )
            spectrum_ax.plot(
                variant.spectrum_freqs_hz,
                variant.spectrum_db,
                color=_SPECTRUM_COLOR,
                linewidth=0.8,
            )

        spectrogram_image = spectrogram_ax.pcolormesh(
            variant.spectrogram_times_sec,
            variant.spectrogram_freqs_hz,
            variant.spectrogram_db,
            shading="auto",
            cmap=_SPECTROGRAM_CMAP,
            vmin=spectrogram_min,
            vmax=spectrogram_max,
        )

        waveform_ax.set_ylim(-1.05 * waveform_limit, 1.05 * waveform_limit)
        waveform_ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        waveform_ax.set_ylabel("Amplitude")
        waveform_ax.text(
            -0.18,
            0.5,
            row_label,
            transform=waveform_ax.transAxes,
            va="center",
            ha="right",
            fontsize=9,
        )

        spectrum_ax.set_ylim(spectrum_min - 3.0, spectrum_max + 3.0)
        spectrum_ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        spectrum_ax.set_ylabel("Power (dB)")

        spectrogram_ax.set_ylabel("Frequency (Hz)")

    axes_2d[0, 0].set_title("Waveform (gray = original)")
    axes_2d[0, 1].set_title("Spectrum (gray = original)")
    axes_2d[0, 2].set_title("Spectrogram")

    axes_2d[-1, 0].set_xlabel("Time within segment (s)")
    axes_2d[-1, 1].set_xlabel("Frequency (Hz)")
    axes_2d[-1, 2].set_xlabel("Time within segment (s)")

    if spectrogram_image is None:
        msg = "Expected at least one spectrogram image to be created."
        raise RuntimeError(msg)

    figure.colorbar(
        spectrogram_image,
        ax=axes_2d[:, 2],
        label="Power (dB)",
    )
    if config.end_sec is None:
        time_range_text = f"{config.start_sec:.2f} s - end"
    else:
        time_range_text = f"{config.start_sec:.2f} s - {config.end_sec:.2f} s"
    figure.suptitle(
        "Channel vocoder comparison\n"
        f"{config.filepath.name}  "
        f"{time_range_text},  "
        f"channel {config.channel},  "
        f"carrier {config.carrier_frequency_hz:.1f} Hz,  "
        f"{config.n_bands} bands",
        fontsize=13,
    )
    return figure


def plot_carrier_harmonic_analysis(
    config: ComparisonConfig,
    variants: list[VariantAnalysis],
) -> Figure:
    """Plot spectrum evidence that highlights carrier harmonics."""
    reference = variants[0]
    processed_variants = variants[1:]
    harmonic_freqs_hz = select_carrier_harmonic_frequencies(config)

    figure, axes = plt.subplots(
        len(processed_variants),
        2,
        figsize=(14, 2.8 * len(processed_variants)),
        sharex=True,
        constrained_layout=True,
    )
    axes_2d = np.atleast_2d(axes)
    display_mask = (
        reference.spectrum_freqs_hz <= config.analysis_max_frequency_hz
    )

    for row_index, variant in enumerate(processed_variants):
        overlay_ax = axes_2d[row_index, 0]
        delta_ax = axes_2d[row_index, 1]
        delta_db = variant.spectrum_db - reference.spectrum_db
        show_harmonic_label = row_index == 0

        overlay_ax.plot(
            reference.spectrum_freqs_hz[display_mask],
            reference.spectrum_db[display_mask],
            color=_REFERENCE_COLOR,
            linewidth=0.8,
            label="Original" if row_index == 0 else None,
        )
        overlay_ax.plot(
            variant.spectrum_freqs_hz[display_mask],
            variant.spectrum_db[display_mask],
            color=_SPECTRUM_COLOR,
            linewidth=0.8,
            label=variant.label if row_index == 0 else None,
        )
        delta_ax.plot(
            variant.spectrum_freqs_hz[display_mask],
            delta_db[display_mask],
            color="black",
            linewidth=0.8,
        )
        delta_ax.axhline(0.0, color="0.7", linewidth=0.7, linestyle="--")

        for harmonic_freq_hz in harmonic_freqs_hz:
            overlay_ax.axvline(
                harmonic_freq_hz,
                color="0.6",
                linewidth=0.8,
                linestyle="--",
                label="Carrier harmonics" if show_harmonic_label else None,
            )
            delta_ax.axvline(
                harmonic_freq_hz,
                color="0.6",
                linewidth=0.8,
                linestyle="--",
            )
            show_harmonic_label = False

        overlay_ax.set_ylabel(variant.label)
        overlay_ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        delta_ax.grid(axis="y", linewidth=0.4, alpha=0.5)
        delta_ax.set_ylabel("Δ dB")

    axes_2d[0, 0].set_title("Spectrum with carrier-harmonic guides")
    axes_2d[0, 1].set_title("Spectrum change vs original")
    axes_2d[-1, 0].set_xlabel("Frequency (Hz)")
    axes_2d[-1, 1].set_xlabel("Frequency (Hz)")
    axes_2d[0, 0].legend(loc="upper right", fontsize=8)

    figure.suptitle(
        "Channel-vocoder evidence\n"
        "Dashed lines: expected carrier harmonics at multiples of "
        f"{config.carrier_frequency_hz:.1f} Hz",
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
    colors = [_REFERENCE_COLOR, *[_SPECTRUM_COLOR] * (len(variants) - 1)]

    figure, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    bars = ax.bar(labels, values, color=colors)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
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
            va = "bottom"
        else:
            annotation = "n/a"
            text_y = 0.0
            va = "bottom"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            text_y,
            annotation,
            ha="center",
            va=va,
            fontsize=9,
        )

    return figure


def plot_hnr_summary(variants: list[VariantAnalysis]) -> Figure:
    """Plot mean HNR values for all variants."""
    return plot_metric_summary(
        variants,
        values=[variant.mean_hnr_db for variant in variants],
        title="Mean HNR by variant",
        ylabel="HNR (dB)",
        subtitle="Lower values indicate weaker harmonic structure.",
    )


def plot_flatness_summary(variants: list[VariantAnalysis]) -> Figure:
    """Plot mean spectral flatness values for all variants."""
    return plot_metric_summary(
        variants,
        values=[variant.mean_flatness_db for variant in variants],
        title="Mean spectral flatness by variant",
        ylabel="Spectral flatness (dB)",
        subtitle="Values closer to 0 dB indicate a flatter spectrum.",
    )


def plot_inharmonicity_summary(variants: list[VariantAnalysis]) -> Figure:
    """Plot mean inharmonicity values for all variants."""
    return plot_metric_summary(
        variants,
        values=[variant.mean_inharmonicity for variant in variants],
        title="Mean inharmonicity by variant",
        ylabel="Inharmonicity",
        subtitle="Higher values indicate peaks farther from harmonic ratios.",
    )


def plot_carrier_harmonic_energy_summary(
    config: ComparisonConfig,
    variants: list[VariantAnalysis],
) -> Figure:
    """Plot carrier-harmonic energy fractions for all variants."""
    harmonic_freqs_hz = select_carrier_harmonic_frequencies(config)
    return plot_metric_summary(
        variants,
        values=[
            100.0
            * compute_carrier_harmonic_energy_fraction(
                config,
                harmonic_freqs_hz,
                variant,
            )
            for variant in variants
        ],
        title="Carrier-harmonic energy by variant",
        ylabel="Carrier-harmonic energy (%)",
        subtitle=(
            "Higher values indicate more energy concentrated at "
            "carrier harmonics."
        ),
    )


def main() -> None:
    """Run the comparison and show the figure."""
    variants = build_variant_analyses(CONFIG)
    CONFIG.output_directory.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        if variant.mix is None:
            filename = "original.wav"
        else:
            mix_token = f"{variant.mix:.2f}".replace(".", "p")
            filename = f"mix_{mix_token}.wav"
        output_filepath = CONFIG.output_directory / filename
        variant.audio.save_to_wav(output_filepath)
        print(f"Saved audio -> {output_filepath}")

    comparison_figure = plot_variants(CONFIG, variants)
    analysis_figure = plot_carrier_harmonic_analysis(CONFIG, variants)
    hnr_figure = plot_hnr_summary(variants)
    flatness_figure = plot_flatness_summary(variants)
    inharmonicity_figure = plot_inharmonicity_summary(variants)
    carrier_harmonic_energy_figure = plot_carrier_harmonic_energy_summary(
        CONFIG,
        variants,
    )
    if (
        CONFIG.output_filepath is None
        or CONFIG.analysis_output_filepath is None
    ):
        msg = "Expected default figure output paths to be resolved."
        raise RuntimeError(msg)

    figures_to_save: list[tuple[Figure, Path]] = [
        (comparison_figure, CONFIG.output_filepath),
        (analysis_figure, CONFIG.analysis_output_filepath),
        (hnr_figure, CONFIG.output_directory / "hnr_summary.png"),
        (
            flatness_figure,
            CONFIG.output_directory / "spectral_flatness_summary.png",
        ),
        (
            inharmonicity_figure,
            CONFIG.output_directory / "inharmonicity_summary.png",
        ),
        (
            carrier_harmonic_energy_figure,
            CONFIG.output_directory / "carrier_harmonic_energy_summary.png",
        ),
    ]

    for figure, output_filepath in figures_to_save:
        output_filepath.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_filepath, dpi=150)
        print(f"Saved figure -> {output_filepath}")

    for figure, _ in figures_to_save:
        plt.close(figure)


if __name__ == "__main__":
    main()
