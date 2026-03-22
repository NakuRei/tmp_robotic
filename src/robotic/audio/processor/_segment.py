"""Helpers for processors that operate on time segments."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robotic.audio.model import AudioContainer


def validate_segment_bounds(
    *,
    start_sec: float,
    end_sec: float | None,
) -> None:
    """Validate a time interval expressed in seconds."""
    if start_sec < 0.0:
        raise ValueError(f"start_sec must be non-negative, got {start_sec!r}.")
    if end_sec is not None and end_sec <= start_sec:
        raise ValueError(
            f"end_sec must be greater than start_sec, "
            f"got end_sec={end_sec!r} and start_sec={start_sec!r}."
        )


def resolve_segment_sample_bounds(
    audio_container: AudioContainer,
    *,
    start_sec: float,
    end_sec: float | None,
) -> tuple[int, int]:
    """Convert time bounds in seconds to clamped sample bounds."""
    sample_rate = audio_container.sample_rate
    n_samples = audio_container.n_samples

    start = min(round(start_sec * sample_rate), n_samples)
    end = (
        min(round(end_sec * sample_rate), n_samples)
        if end_sec is not None
        else n_samples
    )
    return start, end
