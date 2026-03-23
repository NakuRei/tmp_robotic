"""LPC-based speech resynthesis helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
from scipy.signal import lfilter

from robotic.audio.dsp.frame import overlap_add

if TYPE_CHECKING:
    from .model import LpcFrameAnalysis

_NOISE_SEED: Final = 0


def synthesize_lpc_frames(
    analyses: list[LpcFrameAnalysis],
    *,
    sample_rate: int,
    frame_size: int,
    hop_size: int,
    output_length: int,
) -> np.ndarray:
    """Resynthesize a mono signal from LPC frame analyses."""
    if sample_rate < 1:
        raise ValueError(
            f"sample_rate must be at least 1, got {sample_rate!r}."
        )
    window = np.hanning(frame_size).astype(np.float64)
    if len(analyses) == 0:
        return np.zeros(output_length, dtype=np.float64)

    rng = np.random.default_rng(_NOISE_SEED)
    synthesized_frames = np.empty(
        (len(analyses), frame_size),
        dtype=np.float64,
    )
    for frame_idx, analysis in enumerate(analyses):
        excitation = _generate_excitation(
            frame_size=frame_size,
            analysis=analysis,
            rng=rng,
        )
        denominator = np.concatenate(
            (
                np.array([1.0], dtype=np.float64),
                analysis.coefficients.astype(np.float64, copy=False),
            )
        )
        synthesized = lfilter(
            [max(analysis.gain, 0.0)],
            denominator,
            excitation,
        )
        synthesized_frames[frame_idx] = synthesized * window

    return overlap_add(
        synthesized_frames,
        hop_size=hop_size,
        window=window,
        output_length=output_length,
    )


def _generate_excitation(
    *,
    frame_size: int,
    analysis: LpcFrameAnalysis,
    rng: np.random.Generator,
) -> np.ndarray:
    if analysis.is_voiced and analysis.pitch_period_samples is not None:
        period = max(1, analysis.pitch_period_samples)
        excitation = np.zeros(frame_size, dtype=np.float64)
        excitation[::period] = 1.0
        return excitation
    return rng.standard_normal(frame_size).astype(np.float64)
