"""Compute and plot spectral flatness of audio segments for comparison.

Spectral flatness (Wiener entropy) measures how noise-like vs. tone-like
a signal is:
  - 0 dB  → perfectly flat (white noise)
  - large negative dB → tonal / periodic signal

Usage
-----
    uv run python examples/plot_spectral_flatness.py
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

import librosa
import matplotlib.pyplot as plt
import numpy as np

import robotic

if TYPE_CHECKING:
    import matplotlib.axes

# ---------------------------------------------------------------------------
# Configuration — edit these values to change the analysis
# ---------------------------------------------------------------------------

# FFT window size (samples)
N_FFT = 2048

# Number of samples between successive STFT frames
HOP_LENGTH = 512

# Set to a Path to save the figure (e.g. Path("data/flatness.png")), or None
OUTPUT_FILEPATH: Path | None = None


@dataclasses.dataclass(frozen=True)
class SegmentConfig:
    """Configuration for one audio segment to analyse.

    Attributes
    ----------
    filepath : Path
        Path to the WAV file.
    start_sec : float
        Start of the segment in seconds (inclusive).
    end_sec : float | None
        End of the segment in seconds (exclusive).
        ``None`` means until the end of the file.
    channel : int
        Zero-based channel index to extract from the file.
    label : str
        Legend label shown in the plot.
    """

    filepath: Path
    start_sec: float = 0.0
    end_sec: float | None = None
    channel: int = 0
    label: str = ""

    def __post_init__(self) -> None:
        """Validate that end_sec is after start_sec."""
        if self.end_sec is not None and self.end_sec <= self.start_sec:
            msg = (
                f"end_sec ({self.end_sec}) must be greater than"
                f" start_sec ({self.start_sec})"
            )
            raise ValueError(msg)


# Define the segments to compare.
# Each SegmentConfig picks one channel from one file over a time range.
# Example: compare the first 5 s of channel 0 against seconds 10-15 of ch 1.
SEGMENTS: list[SegmentConfig] = [
    SegmentConfig(
        filepath=Path("data/g_08.wav"),
        start_sec=0.0,
        end_sec=5.0,
        channel=0,
        label="g_08 ch0  0-5 s",
    ),
    SegmentConfig(
        filepath=Path("data/g_08.wav"),
        start_sec=10.0,
        end_sec=15.0,
        channel=0,
        label="g_08 ch0  10-15 s",
    ),
]


# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------


def extract_mono_segment(
    seg: SegmentConfig,
) -> tuple[np.ndarray, int]:
    """Load a WAV file and return the requested mono segment.

    Parameters
    ----------
    seg : SegmentConfig
        Segment specification (file, time range, channel).

    Returns
    -------
    mono : np.ndarray
        1-D float64 array of audio samples for the requested segment.
    sample_rate : int
        Sample rate of the audio file in Hz.
    """
    audio = robotic.audio.model.AudioContainer.from_wav(seg.filepath)
    n_samples, n_channels = audio.signal.shape

    if seg.channel >= n_channels:
        msg = (
            f"{seg.filepath.name} has {n_channels} channel(s);"
            f" requested channel {seg.channel} does not exist."
        )
        raise ValueError(msg)

    sr = audio.sample_rate
    start_sample = int(seg.start_sec * sr)
    end_sample = n_samples if seg.end_sec is None else int(seg.end_sec * sr)
    end_sample = min(end_sample, n_samples)

    mono: np.ndarray = audio.signal[
        start_sample:end_sample, seg.channel
    ].astype(np.float64)
    return mono, sr


def compute_spectral_flatness_db(
    mono_signal: np.ndarray,
    *,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame spectral flatness in dB for a mono signal.

    Spectral flatness is defined as the ratio of the geometric mean to the
    arithmetic mean of the power spectrum.  Converting to dB
    (``10 * log10``) gives a value in ``(-inf, 0]``:
    - 0 dB  → flat spectrum (noise-like)
    - large negative dB → tonal / harmonic signal

    Parameters
    ----------
    mono_signal : np.ndarray
        1-D float array of audio samples.
    sample_rate : int
        Audio sample rate in Hz (used to convert frame indices to seconds).
    n_fft : int
        FFT window size (number of samples).
    hop_length : int
        Number of samples between successive frames.

    Returns
    -------
    times_sec : np.ndarray
        Centre time in seconds of each analysis frame, rebased to 0.
    flatness_db : np.ndarray
        Spectral flatness in dB, shape ``(n_frames,)``.
    """
    # librosa returns shape (1, n_frames)
    flatness: np.ndarray = librosa.feature.spectral_flatness(
        y=mono_signal,
        n_fft=n_fft,
        hop_length=hop_length,
        power=2.0,
    )[0]

    # Avoid log(0): librosa already clips internally, but guard explicitly.
    eps = np.finfo(float).eps
    flatness_db: np.ndarray = 10.0 * np.log10(np.maximum(flatness, eps))

    n_frames: int = flatness_db.shape[0]
    # Times are relative to the start of the segment (rebased to 0)
    times_sec: np.ndarray = librosa.frames_to_time(
        np.arange(n_frames),
        sr=sample_rate,
        hop_length=hop_length,
        n_fft=n_fft,
    )
    return times_sec, flatness_db


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_CHANNEL_COLORS = ["steelblue", "tomato", "seagreen", "darkorchid"]


def plot_spectral_flatness(
    ax: matplotlib.axes.Axes,
    times_sec: np.ndarray,
    flatness_db: np.ndarray,
    *,
    channel_index: int,
    label: str,
) -> None:
    """Draw a spectral-flatness curve on *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which to draw.
    times_sec : np.ndarray
        Frame centre times in seconds.
    flatness_db : np.ndarray
        Spectral flatness values in dB, shape ``(n_frames,)``.
    channel_index : int
        Zero-based channel index (controls colour selection).
    label : str
        Legend label for this curve.
    """
    color = _CHANNEL_COLORS[channel_index % len(_CHANNEL_COLORS)]
    ax.plot(times_sec, flatness_db, color=color, linewidth=0.8, label=label)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the spectral flatness comparison and plot."""
    if not SEGMENTS:
        msg = "SEGMENTS is empty — add at least one SegmentConfig."
        raise ValueError(msg)

    fig, ax = plt.subplots(figsize=(10, 4))
    max_duration = 0.0

    for idx, seg in enumerate(SEGMENTS):
        mono, sr = extract_mono_segment(seg)
        segment_duration = len(mono) / sr
        max_duration = max(max_duration, segment_duration)

        end_label = f"{seg.end_sec} s" if seg.end_sec is not None else "end"
        label = seg.label or (
            f"{seg.filepath.name} ch{seg.channel} {seg.start_sec}-{end_label}"
        )

        times_sec, flatness_db = compute_spectral_flatness_db(
            mono,
            sample_rate=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
        )
        mean_sf = float(np.mean(flatness_db))
        print(
            f"[{idx}] {label}"
            f"  ({segment_duration:.2f} s)"
            f"  mean = {mean_sf:.2f} dB"
        )
        plot_spectral_flatness(
            ax,
            times_sec,
            flatness_db,
            channel_index=idx,
            label=label,
        )

    ax.set_xlabel("Time within segment (s)")
    ax.set_ylabel("Spectral Flatness (dB)")
    ax.set_title("Spectral Flatness — segment comparison")
    ax.set_xlim(0.0, max_duration)
    ax.axhline(
        0,
        color="gray",
        linewidth=0.5,
        linestyle="--",
        label="0 dB (white noise)",
    )
    ax.legend(loc="lower right")
    ax.grid(axis="y", linewidth=0.4, alpha=0.6)
    fig.tight_layout()

    if OUTPUT_FILEPATH is not None:
        fig.savefig(OUTPUT_FILEPATH, dpi=150)
        print(f"Saved figure → {OUTPUT_FILEPATH}")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
