"""Audio processor that narrows speech to a telephony-like band."""

from typing import final, override

import numpy as np

from robotic.audio.dsp.filtering import apply_band_limit
from robotic.audio.model import AudioContainer

from .base import AudioProcessor


@final
class VoiceBandLimiter(AudioProcessor):
    """Limit audio to a speech-oriented passband."""

    def __init__(
        self,
        *,
        low_frequency_hz: float = 300.0,
        high_frequency_hz: float = 3400.0,
        order: int = 4,
    ) -> None:
        if low_frequency_hz <= 0.0:
            raise ValueError(
                "low_frequency_hz must be positive, "
                f"got {low_frequency_hz!r}."
            )
        if high_frequency_hz <= low_frequency_hz:
            raise ValueError(
                f"high_frequency_hz ({high_frequency_hz!r}) must be greater "
                f"than low_frequency_hz ({low_frequency_hz!r})."
            )
        if order < 1:
            raise ValueError(f"order must be at least 1, got {order!r}.")
        super().__init__()
        self._low_frequency_hz = low_frequency_hz
        self._high_frequency_hz = high_frequency_hz
        self._order = order

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Apply speech-band limiting to each channel independently."""
        signal = audio_container.signal
        limited = np.empty_like(signal)
        for channel_idx in range(audio_container.n_channels):
            limited[:, channel_idx] = apply_band_limit(
                signal[:, channel_idx],
                sample_rate=audio_container.sample_rate,
                low_frequency_hz=self._low_frequency_hz,
                high_frequency_hz=self._high_frequency_hz,
                order=self._order,
            ).astype(signal.dtype)
        return AudioContainer(
            signal=limited,
            sample_rate=audio_container.sample_rate,
        )

