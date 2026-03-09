"""Audio data type conversion utilities."""

from typing import TYPE_CHECKING, Final, overload

import numpy as np

if TYPE_CHECKING:
    from .types import (
        Audio1dNpArray,
        Audio2dNpArray,
        Float32NpArray1d,
        Float32NpArray2d,
        Int16NpArray1d,
        Int16NpArray2d,
    )


@overload
def to_float32(
    audio: Audio1dNpArray,
) -> Float32NpArray1d: ...


@overload
def to_float32(
    audio: Audio2dNpArray,
) -> Float32NpArray2d: ...


def to_float32(
    audio: Audio1dNpArray | Audio2dNpArray,
) -> Float32NpArray1d | Float32NpArray2d:
    """Convert audio to float32 format.

    Parameters
    ----------
    audio : Audio1dNpArray | Audio2dNpArray
        The input audio data.

    Returns
    -------
    Float32NpArray1d | Float32NpArray2d
        The converted audio data in float32 format.

    Raises
    ------
    ValueError
        If the input audio data type is unsupported.
    """
    audio_dtype: Final[np.dtype] = audio.dtype

    if np.issubdtype(audio_dtype, np.floating):
        return audio.astype(np.float32)

    if np.issubdtype(audio_dtype, np.integer):
        if np.issubdtype(audio_dtype, np.unsignedinteger):
            raise ValueError(
                f"Unsupported unsigned integer audio data type: {audio_dtype}"
            )
        bits: int = np.dtype(audio_dtype).itemsize * 8
        scale = np.float64(1 << (bits - 1))
        result = audio.astype(np.float64) / scale
        return result.astype(np.float32)

    raise ValueError(f"Unsupported audio data type: {audio_dtype}")


@overload
def to_int16(
    audio: Audio1dNpArray,
) -> Int16NpArray1d: ...


@overload
def to_int16(
    audio: Audio2dNpArray,
) -> Int16NpArray2d: ...


def to_int16(
    audio: Audio1dNpArray | Audio2dNpArray,
) -> Int16NpArray1d | Int16NpArray2d:
    """Convert audio to int16 format.

    Parameters
    ----------
    audio : Audio1dNpArray | Audio2dNpArray
        The input audio data.

    Returns
    -------
    Int16NpArray1d | Int16NpArray2d
        The converted audio data in int16 format.

    Raises
    ------
    ValueError
        If the input audio data type is unsupported.
    """
    if audio.dtype == np.int8:
        return audio.astype(np.int16) << 8
    if audio.dtype == np.int16:
        return audio  # type: ignore[return-value]
    if audio.dtype == np.int32:
        return (audio >> 16).astype(np.int16)  # type: ignore[operator, no-any-return]
    if audio.dtype == np.int64:
        return (audio >> 48).astype(np.int16)  # type: ignore[operator, no-any-return]

    if np.issubdtype(audio.dtype, np.floating):
        result = np.clip(audio * np.float64(32768.0), -32768, 32767)
        return result.astype(np.int16)

    raise ValueError(f"Unsupported audio data type: {audio.dtype}")
