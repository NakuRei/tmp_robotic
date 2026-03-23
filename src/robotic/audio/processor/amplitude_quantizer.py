"""Audio processor that adds deterministic amplitude quantization."""

from typing import final, override

from robotic.audio.dsp.quantization import uniform_quantize
from robotic.audio.model import AudioContainer

from .base import AudioProcessor


@final
class AmplitudeQuantizer(AudioProcessor):
    """Uniformly quantize a signal with optional dry/wet blending."""

    def __init__(
        self,
        *,
        bits: int = 6,
        mix: float = 1.0,
    ) -> None:
        if bits < 1:
            raise ValueError(f"bits must be at least 1, got {bits!r}.")
        if not (0.0 <= mix <= 1.0):
            raise ValueError(f"mix must be in [0.0, 1.0], got {mix!r}.")
        super().__init__()
        self._bits = bits
        self._mix = mix

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Apply amplitude quantization to the input audio."""
        signal = audio_container.signal
        quantized = uniform_quantize(
            signal,
            bits=self._bits,
        ).astype(signal.dtype)
        blended = self._mix * quantized + (1.0 - self._mix) * signal
        return AudioContainer(
            signal=blended.astype(signal.dtype),
            sample_rate=audio_container.sample_rate,
        )

