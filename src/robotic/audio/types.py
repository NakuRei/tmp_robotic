"""Audio types."""

from typing import Any

import numpy as np

type FloatingNpArrayDataType = np.floating[Any]
type FloatingNpArrayDType = np.dtype[FloatingNpArrayDataType]
type Floating1dNpArray = np.ndarray[tuple[int], FloatingNpArrayDType]
type Floating2dNpArray = np.ndarray[
    tuple[int, int], FloatingNpArrayDType
]  # (n_samples, n_channels)
type FloatingNdNpArray = np.ndarray[tuple[int, ...], FloatingNpArrayDType]

type IntegerNpArrayDataType = np.integer[Any]
type IntegerNpArrayDType = np.dtype[IntegerNpArrayDataType]
type Integer1dNpArray = np.ndarray[tuple[int], IntegerNpArrayDType]
type Integer2dNpArray = np.ndarray[
    tuple[int, int], IntegerNpArrayDType
]  # (n_samples, n_channels)
type IntegerNdNpArray = np.ndarray[tuple[int, ...], IntegerNpArrayDType]

type AudioNpArrayDataType = FloatingNpArrayDataType | IntegerNpArrayDataType
type AudioNpArrayDType = np.dtype[AudioNpArrayDataType]
type Audio1dNpArray = np.ndarray[tuple[int], AudioNpArrayDType]
type Audio2dNpArray = np.ndarray[
    tuple[int, int], AudioNpArrayDType
]  # (n_samples, n_channels)
type AudioNdNpArray = np.ndarray[tuple[int, ...], AudioNpArrayDType]

type Int16NpArray1d = np.ndarray[tuple[int], np.dtype[np.int16]]
type Int16NpArray2d = np.ndarray[
    tuple[int, int], np.dtype[np.int16]
]  # (n_samples, n_channels)
type Float32NpArray1d = np.ndarray[tuple[int], np.dtype[np.float32]]
type Float32NpArray2d = np.ndarray[
    tuple[int, int], np.dtype[np.float32]
]  # (n_samples, n_channels)
