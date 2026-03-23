"""Audio processor that applies LPC-based robotic resynthesis."""

from typing import final, override

import numpy as np
from scipy.signal import lfilter

from robotic.audio.model import AudioContainer
from robotic.audio.speech.analyze import analyze_lpc_frames
from robotic.audio.speech.synthesize import synthesize_lpc_frames

from .base import AudioProcessor


@final
class LpcVocoder(AudioProcessor):
    """Resynthesize speech from LPC frames and deterministic excitation."""

    def __init__(
        self,
        *,
        prediction_order: int = 16,
        frame_duration_ms: float = 20.0,
        frame_hop_ms: float = 10.0,
        pre_emphasis: float = 0.95,
        mix: float = 1.0,
    ) -> None:
        if prediction_order < 1:
            raise ValueError(
                "prediction_order must be at least 1, "
                f"got {prediction_order!r}."
            )
        if frame_duration_ms <= 0.0:
            raise ValueError(
                "frame_duration_ms must be positive, "
                f"got {frame_duration_ms!r}."
            )
        if frame_hop_ms <= 0.0:
            raise ValueError(
                f"frame_hop_ms must be positive, got {frame_hop_ms!r}."
            )
        if not (0.0 <= pre_emphasis < 1.0):
            raise ValueError(
                f"pre_emphasis must be in [0.0, 1.0), got {pre_emphasis!r}."
            )
        if not (0.0 <= mix <= 1.0):
            raise ValueError(f"mix must be in [0.0, 1.0], got {mix!r}.")
        super().__init__()
        self._prediction_order = prediction_order
        self._frame_duration_ms = frame_duration_ms
        self._frame_hop_ms = frame_hop_ms
        self._pre_emphasis = pre_emphasis
        self._mix = mix

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Apply LPC analysis/resynthesis to each channel."""
        signal = audio_container.signal
        sample_rate = audio_container.sample_rate
        frame_size = max(
            self._prediction_order + 1,
            round(sample_rate * self._frame_duration_ms / 1000.0),
        )
        hop_size = max(1, round(sample_rate * self._frame_hop_ms / 1000.0))

        reconstructed = np.empty_like(signal)
        for channel_idx in range(audio_container.n_channels):
            channel = signal[:, channel_idx].astype(np.float64, copy=False)
            analyses = analyze_lpc_frames(
                channel,
                sample_rate=sample_rate,
                prediction_order=self._prediction_order,
                frame_size=frame_size,
                hop_size=hop_size,
                pre_emphasis=self._pre_emphasis,
            )
            synthesized = synthesize_lpc_frames(
                analyses,
                sample_rate=sample_rate,
                frame_size=frame_size,
                hop_size=hop_size,
                output_length=audio_container.n_samples,
            )
            if self._pre_emphasis > 0.0:
                synthesized = lfilter(
                    [1.0],
                    [1.0, -self._pre_emphasis],
                    synthesized,
                )
            reconstructed[:, channel_idx] = _match_peak_amplitude(
                synthesized=synthesized,
                reference=channel,
            ).astype(signal.dtype)

        blended = self._mix * reconstructed + (1.0 - self._mix) * signal
        return AudioContainer(
            signal=blended.astype(signal.dtype),
            sample_rate=sample_rate,
        )


def _match_peak_amplitude(
    *,
    synthesized: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    synthesized_peak = float(np.max(np.abs(synthesized)))
    reference_peak = float(np.max(np.abs(reference)))
    if synthesized_peak == 0.0 or reference_peak == 0.0:
        return synthesized.astype(np.float64, copy=True)
    return synthesized * (reference_peak / synthesized_peak)
