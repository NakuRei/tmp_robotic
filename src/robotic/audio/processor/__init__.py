"""Audio processing package."""

from .amplitude_quantizer import AmplitudeQuantizer
from .base import AudioProcessor
from .carrier import CarrierWaveform, SawtoothCarrier, SineCarrier
from .concealment import (
    PacketLossConcealment,
    PitchRepeatConcealment,
    SilenceConcealment,
)
from .delay import DelaySamples
from .extractor import ChannelExtractor, SegmentExtractor
from .gain import GainDb
from .loss_model import (
    GilbertElliottPacketLoss,
    IndependentPacketLoss,
    PacketLossModel,
)
from .lpc_vocoder import LpcVocoder
from .ring_modulator import RingModulator
from .speech_codec_degrader import SpeechCodecDegrader
from .vocoder import ChannelVocoder
from .voice_band_limiter import VoiceBandLimiter
from .voip import VoipPacketLoss
from .white_noise import AddWhiteNoiseSnrDb
from .wrapper import AudioProcessorChain, SegmentProcessor

__all__ = [
    "AddWhiteNoiseSnrDb",
    "AmplitudeQuantizer",
    "AudioProcessor",
    "AudioProcessorChain",
    "CarrierWaveform",
    "ChannelExtractor",
    "ChannelVocoder",
    "DelaySamples",
    "GainDb",
    "GilbertElliottPacketLoss",
    "IndependentPacketLoss",
    "LpcVocoder",
    "PacketLossConcealment",
    "PacketLossModel",
    "PitchRepeatConcealment",
    "RingModulator",
    "SawtoothCarrier",
    "SegmentExtractor",
    "SegmentProcessor",
    "SilenceConcealment",
    "SineCarrier",
    "SpeechCodecDegrader",
    "VoiceBandLimiter",
    "VoipPacketLoss",
]
