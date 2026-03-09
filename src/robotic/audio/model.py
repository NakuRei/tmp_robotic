"""Audio related models."""

from typing import TYPE_CHECKING, final

import numpy as np
import pydantic

from . import cast as audio_cast
from . import io as audio_io
from . import validate as audio_validate
from .types import Floating2dNpArray  # noqa: TC001 for pydantic

if TYPE_CHECKING:
    from pathlib import Path


@final
class AudioContainer(pydantic.BaseModel):
    """Container for audio data and related information.

    Attributes
    ----------
    signal : Floating2dNpArray
        The audio signal data as a 2D NumPy array (n_samples, n_channels).
    sample_rate : int
        The sample rate of the audio signal in Hz.
    """

    model_config = pydantic.ConfigDict(
        frozen=True,
        arbitrary_types_allowed=True,  # To use numpy arrays
    )

    signal: Floating2dNpArray
    sample_rate: pydantic.PositiveInt

    @pydantic.field_validator("signal")
    @classmethod
    def validate_signal(cls, value: Floating2dNpArray) -> Floating2dNpArray:
        """Validate the audio signal."""
        audio_validate.validate_floating_array(
            value,
            name="signal",
            allow_dimensions=(2,),
            allow_finite=False,
            allow_nan=False,
            allow_empty=False,
        )
        return value

    @classmethod
    def from_wav(cls, filepath: Path | str) -> AudioContainer:
        """Create an AudioContainer from a WAV file.

        Parameters
        ----------
        filepath : Path | str
            The path to the WAV file.

        Returns
        -------
        AudioContainer
            An instance of AudioContainer.
        """
        signal, sample_rate = audio_io.wav.read(filepath)
        signal_float32 = audio_cast.to_float32(signal)
        return cls(signal=signal_float32, sample_rate=sample_rate)

    @property
    def n_samples(self) -> int:
        """Number of samples in the audio signal."""
        return int(self.signal.shape[0])

    @property
    def n_channels(self) -> int:
        """Number of channels in the audio signal."""
        return int(self.signal.shape[1])

    @property
    def duration_sec(self) -> float:
        """Duration of the audio signal in seconds."""
        return float(self.n_samples / self.sample_rate)

    def save_to_wav(self, filepath: Path | str) -> None:
        """Save the audio signal to a WAV file.

        Parameters
        ----------
        filepath : Path | str
            The path to save the WAV file.
        """
        if np.issubdtype(self.signal.dtype, np.floating):
            sig = audio_cast.to_float32(self.signal)
        else:
            sig = self.signal

        audio_io.wav.write(filepath, self.sample_rate, sig)
