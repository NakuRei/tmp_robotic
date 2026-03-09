"""Audio processors that apply gain to the audio signal."""

from robotic.audio.model import AudioContainer

from .base import AudioProcessor


class GainDb(AudioProcessor):
    """An audio processor that applies gain in decibels to the audio signal."""

    def __init__(self, gain_db: float) -> None:
        super().__init__()
        self._gain_db = gain_db

    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Apply the gain to the audio signal."""
        gain_linear = 10 ** (self._gain_db / 20)
        processed_signal = audio_container.signal * gain_linear
        return AudioContainer(
            signal=processed_signal, sample_rate=audio_container.sample_rate
        )
