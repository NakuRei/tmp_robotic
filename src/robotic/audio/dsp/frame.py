"""Frame slicing and overlap-add helpers."""

from typing import Final

import numpy as np

_FRAMES_NDIM: Final = 2
_WEIGHT_EPSILON: Final = 1e-12


def frame_signal(
    signal: np.ndarray,
    *,
    frame_size: int,
    hop_size: int,
    window: np.ndarray,
) -> np.ndarray:
    """Slice a 1D signal into windowed frames.

    Parameters
    ----------
    signal : np.ndarray
        Input mono signal.
    frame_size : int
        Number of samples per frame.
    hop_size : int
        Advance between consecutive frames in samples.
    window : np.ndarray
        Analysis window with length ``frame_size``.

    Returns
    -------
    np.ndarray
        Windowed frames with shape ``(n_frames, frame_size)``.
    """
    if frame_size < 1:
        raise ValueError(
            f"frame_size must be at least 1, got {frame_size!r}."
        )
    if hop_size < 1:
        raise ValueError(f"hop_size must be at least 1, got {hop_size!r}.")
    if signal.ndim != 1:
        raise ValueError(
            f"signal must be 1D, got array with ndim={signal.ndim}."
        )
    if window.ndim != 1:
        raise ValueError(
            f"window must be 1D, got array with ndim={window.ndim}."
        )
    if len(window) != frame_size:
        raise ValueError(
            f"window length must equal frame_size ({frame_size}), "
            f"got {len(window)!r}."
        )

    n_samples = len(signal)
    if n_samples <= frame_size:
        n_frames = 1
    else:
        n_frames = 1 + int(np.ceil((n_samples - frame_size) / hop_size))

    padded_length = frame_size + hop_size * (n_frames - 1)
    padded_signal = np.pad(
        signal.astype(np.float64, copy=False),
        (0, padded_length - n_samples),
        mode="constant",
    )

    frames = np.empty((n_frames, frame_size), dtype=np.float64)
    window_float64 = window.astype(np.float64, copy=False)
    for frame_idx in range(n_frames):
        start = frame_idx * hop_size
        stop = start + frame_size
        frames[frame_idx] = padded_signal[start:stop] * window_float64
    return frames


def overlap_add(
    frames: np.ndarray,
    *,
    hop_size: int,
    window: np.ndarray,
    output_length: int,
) -> np.ndarray:
    """Reconstruct a signal from windowed frames.

    Parameters
    ----------
    frames : np.ndarray
        Windowed frames with shape ``(n_frames, frame_size)``.
    hop_size : int
        Advance between consecutive frames in samples.
    window : np.ndarray
        Window used during frame analysis or synthesis.
    output_length : int
        Requested output length in samples.

    Returns
    -------
    np.ndarray
        Reconstructed 1D signal trimmed to ``output_length`` samples.
    """
    if hop_size < 1:
        raise ValueError(f"hop_size must be at least 1, got {hop_size!r}.")
    if output_length < 0:
        raise ValueError(
            f"output_length must be non-negative, got {output_length!r}."
        )
    if frames.ndim != _FRAMES_NDIM:
        raise ValueError(
            "frames must be 2D, "
            f"got array with ndim={frames.ndim}."
        )
    if window.ndim != 1:
        raise ValueError(
            f"window must be 1D, got array with ndim={window.ndim}."
        )
    if frames.shape[1] != len(window):
        raise ValueError(
            "Each frame must have the same length as window. "
            f"Got frames.shape[1]={frames.shape[1]!r} and "
            f"len(window)={len(window)!r}."
        )

    if len(frames) == 0:
        return np.zeros(output_length, dtype=np.float64)

    frame_size = frames.shape[1]
    full_length = frame_size + hop_size * (len(frames) - 1)
    output = np.zeros(full_length, dtype=np.float64)
    weights = np.zeros(full_length, dtype=np.float64)
    window_float64 = window.astype(np.float64, copy=False)

    for frame_idx, frame in enumerate(frames):
        start = frame_idx * hop_size
        stop = start + frame_size
        output[start:stop] += frame.astype(np.float64, copy=False)
        weights[start:stop] += window_float64

    valid = weights > _WEIGHT_EPSILON
    output[valid] /= weights[valid]
    if output_length <= full_length:
        return output[:output_length]
    return np.pad(
        output,
        (0, output_length - full_length),
        mode="constant",
    )
