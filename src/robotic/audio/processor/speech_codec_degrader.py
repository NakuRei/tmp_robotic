"""Audio processor that applies sustained speech-codec-like degradation."""

from typing import final, override

from robotic.audio.model import AudioContainer

from .amplitude_quantizer import AmplitudeQuantizer
from .base import AudioProcessor
from .lpc_vocoder import LpcVocoder
from .voice_band_limiter import VoiceBandLimiter


@final
class SpeechCodecDegrader(AudioProcessor):
    """Approximate a low-bitrate speech codec with sustained artifacts."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        prediction_order: int = 12,
        frame_duration_ms: float = 20.0,
        frame_hop_ms: float = 10.0,
        voice_band_hz: tuple[float, float] = (300.0, 3400.0),
        quantization_bits: int = 6,
        pre_emphasis: float = 0.95,
        mix: float = 1.0,
    ) -> None:
        if quantization_bits < 1:
            raise ValueError(
                "quantization_bits must be at least 1, "
                f"got {quantization_bits!r}."
            )
        if not (0.0 <= mix <= 1.0):
            raise ValueError(f"mix must be in [0.0, 1.0], got {mix!r}.")
        low_frequency_hz, high_frequency_hz = voice_band_hz
        self._band_limiter = VoiceBandLimiter(
            low_frequency_hz=low_frequency_hz,
            high_frequency_hz=high_frequency_hz,
        )
        self._vocoder = LpcVocoder(
            prediction_order=prediction_order,
            frame_duration_ms=frame_duration_ms,
            frame_hop_ms=frame_hop_ms,
            pre_emphasis=pre_emphasis,
            mix=1.0,
        )
        self._quantizer = AmplitudeQuantizer(
            bits=quantization_bits,
            mix=1.0,
        )
        super().__init__()
        self._mix = mix

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Apply a fixed speech-codec-style processing chain."""
        band_limited = self._band_limiter.process(audio_container)
        vocoded = self._vocoder.process(band_limited)
        quantized = self._quantizer.process(vocoded)
        blended = self._mix * quantized.signal + (
            1.0 - self._mix
        ) * audio_container.signal
        return AudioContainer(
            signal=blended.astype(audio_container.signal.dtype),
            sample_rate=audio_container.sample_rate,
        )
