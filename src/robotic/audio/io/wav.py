"""WAV file reading and writing utilities."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import scipy

if TYPE_CHECKING:
    from robotic.audio.types import Audio1dNpArray, Audio2dNpArray


def read(filepath: Path | str) -> tuple[Audio2dNpArray, int]:
    """Read a WAV file and return the audio data and sample rate.

    Parameters
    ----------
    filepath : Path | str
        The path to the WAV file.

    Returns
    -------
    tuple[Audio2dNpArray, int]
        A tuple containing the audio data and the sample rate.

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    ValueError
        If the audio data is in an unsupported format (e.g., unsigned integer).
    """
    if not isinstance(filepath, Path):
        filepath = Path(filepath)
    if not filepath.is_file():
        raise FileNotFoundError(f"File not found: {filepath}")

    sample_rate, data_raw = scipy.io.wavfile.read(filepath)
    data: np.ndarray[Any, Any] = np.array(data_raw)

    if data.ndim == 1:
        data = data[:, np.newaxis]
    assert data.ndim == 2  # noqa: PLR2004

    if np.issubdtype(data.dtype, np.unsignedinteger):
        raise ValueError("Unsigned integer audio data is not supported.")

    return data, sample_rate


_SUPPORTED_WAV_WRITE_DTYPES: Final[frozenset[np.dtype]] = frozenset(
    [
        np.dtype(np.int16),
        np.dtype(np.float32),
    ]
)


def write(
    filepath: Path | str,
    sample_rate: int,
    data: Audio1dNpArray | Audio2dNpArray,
) -> None:
    """Write audio data to a WAV file.

    Parameters
    ----------
    filepath : Path | str
        The path to the output WAV file.
    sample_rate : int
        The sample rate of the audio data.
    data : Audio1dNpArray | Audio2dNpArray
        The audio data to write. Must be either 1D (mono) or 2D (multi-channel).

    Raises
    ------
    ValueError
        If the audio data is empty or in an unsupported format.
    """
    if data.size == 0:
        raise ValueError("Audio data cannot be empty.")
    if data.dtype not in _SUPPORTED_WAV_WRITE_DTYPES:
        raise ValueError(
            f"Unsupported audio data type: {data.dtype}. "
            f"Supported types are: {_SUPPORTED_WAV_WRITE_DTYPES}"
        )

    if not isinstance(filepath, Path):
        filepath = Path(filepath)
    parent_dir = filepath.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    scipy.io.wavfile.write(
        filepath,
        sample_rate,
        cast("np.ndarray[Any, Any]", data),  # pyright: ignore[reportArgumentType]
    )
