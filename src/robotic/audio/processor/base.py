"""Base classes for audio processors."""

import abc
from typing import TYPE_CHECKING, final, override

if TYPE_CHECKING:
    from robotic.audio.model import AudioContainer


class AudioProcessor(abc.ABC):
    """Abstract base class for audio processors."""

    @abc.abstractmethod
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Process the input audio and return the processed audio.

        Parameters
        ----------
        audio_container : AudioContainer
            The input audio container to be processed.

        Returns
        -------
        AudioContainer
            The processed audio container.
        """

    @property
    def name(self) -> str:
        """Return the name of the audio processor."""
        return self.__class__.__name__


@final
class Passthrough(AudioProcessor):
    """An audio processor that returns the input audio without modification."""

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Return the input audio container without modification."""
        return audio_container
