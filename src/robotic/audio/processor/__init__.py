"""Audio processing package."""

from .base import AudioProcessor
from .carrier import CarrierWaveform, SawtoothCarrier, SineCarrier
from .concealment import (
    PacketLossConcealment,
    PitchRepeatConcealment,
    SilenceConcealment,
)
from .extractor import ChannelExtractor, SegmentExtractor
from .gain import GainDb
from .loss_model import (
    GilbertElliottPacketLoss,
    IndependentPacketLoss,
    PacketLossModel,
)
from .ring_modulator import RingModulator
from .vocoder import ChannelVocoder
from .voip import VoipPacketLoss
from .wrapper import AudioProcessorChain, SegmentProcessor

__all__ = [
    "AudioProcessor",
    "AudioProcessorChain",
    "CarrierWaveform",
    "ChannelExtractor",
    "ChannelVocoder",
    "GainDb",
    "GilbertElliottPacketLoss",
    "IndependentPacketLoss",
    "PacketLossConcealment",
    "PacketLossModel",
    "PitchRepeatConcealment",
    "RingModulator",
    "SawtoothCarrier",
    "SegmentExtractor",
    "SegmentProcessor",
    "SilenceConcealment",
    "SineCarrier",
    "VoipPacketLoss",
]
