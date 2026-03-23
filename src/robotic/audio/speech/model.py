"""Models for speech analysis and resynthesis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class LpcFrameAnalysis:
    """Analysis data for one LPC frame."""

    coefficients: np.ndarray
    gain: float
    is_voiced: bool
    pitch_period_samples: int | None
