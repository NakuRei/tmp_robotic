"""Carrier waveform generators for channel vocoder synthesis.

A :class:`CarrierWaveform` produces a periodic signal that the
vocoder shapes with the modulator's spectral envelope.  Two
generators are provided:

- :class:`SawtoothCarrier` -- harmonically rich, the standard
  choice for classic vocoder timbres.
- :class:`SineCarrier` -- single harmonic; produces a thinner,
  ring-modulator-like effect.

Custom generators can be created by implementing the
:class:`CarrierWaveform` protocol.

Examples
--------
Using a sawtooth carrier at 120 Hz:

>>> carrier = SawtoothCarrier(frequency_hz=120.0)
>>> samples = carrier(n_samples=16000, sample_rate=16000)
>>> samples.shape
(16000,)
"""

from typing import Protocol, final

import numpy as np
from scipy.signal import sawtooth


class CarrierWaveform(Protocol):
    """Generate a carrier waveform for vocoder synthesis.

    Implementations must return a 1-D ``float64`` array of shape
    ``(n_samples,)`` with values nominally in ``[-1.0, 1.0]``.

    Examples
    --------
    A custom square-wave carrier:

    >>> class SquareCarrier:
    ...     def __init__(self, frequency_hz: float) -> None:
    ...         self._frequency_hz = frequency_hz
    ...
    ...     def __call__(
    ...         self,
    ...         *,
    ...         n_samples: int,
    ...         sample_rate: int,
    ...     ) -> np.ndarray:
    ...         t = np.arange(n_samples) / sample_rate
    ...         return np.sign(
    ...             np.sin(2 * np.pi * self._frequency_hz * t)
    ...         )
    """

    def __call__(
        self,
        *,
        n_samples: int,
        sample_rate: int,
    ) -> np.ndarray:
        """Return carrier samples.

        Parameters
        ----------
        n_samples : int
            Number of samples to generate.
        sample_rate : int
            Audio sample rate in Hz.

        Returns
        -------
        np.ndarray
            1-D array of shape ``(n_samples,)``.
        """
        ...


@final
class SawtoothCarrier:
    """Generate a sawtooth carrier waveform.

    Produces a full-bandwidth sawtooth wave that contains all
    integer harmonics, making it the standard carrier choice
    for channel vocoders.

    Parameters
    ----------
    frequency_hz : float
        Fundamental frequency of the sawtooth in Hz.
        Must be positive.

    Raises
    ------
    ValueError
        If ``frequency_hz`` is not positive.

    Examples
    --------
    >>> carrier = SawtoothCarrier(frequency_hz=120.0)
    >>> samples = carrier(n_samples=800, sample_rate=16000)
    >>> samples.shape
    (800,)
    """

    def __init__(self, frequency_hz: float) -> None:
        if frequency_hz <= 0.0:
            raise ValueError(
                f"frequency_hz must be positive, got {frequency_hz!r}."
            )
        self._frequency_hz = frequency_hz

    def __call__(
        self,
        *,
        n_samples: int,
        sample_rate: int,
    ) -> np.ndarray:
        """Return sawtooth carrier samples."""
        t = np.arange(n_samples, dtype=np.float64) / sample_rate
        return sawtooth(2.0 * np.pi * self._frequency_hz * t)


@final
class SineCarrier:
    """Generate a sine carrier waveform.

    Produces a pure tone with no harmonics.  When used as a
    vocoder carrier, this yields a thin, single-frequency
    timbre similar to ring modulation.

    Parameters
    ----------
    frequency_hz : float
        Frequency of the sine wave in Hz.
        Must be positive.

    Raises
    ------
    ValueError
        If ``frequency_hz`` is not positive.

    Examples
    --------
    >>> carrier = SineCarrier(frequency_hz=200.0)
    >>> samples = carrier(n_samples=800, sample_rate=16000)
    >>> samples.shape
    (800,)
    """

    def __init__(self, frequency_hz: float) -> None:
        if frequency_hz <= 0.0:
            raise ValueError(
                f"frequency_hz must be positive, got {frequency_hz!r}."
            )
        self._frequency_hz = frequency_hz

    def __call__(
        self,
        *,
        n_samples: int,
        sample_rate: int,
    ) -> np.ndarray:
        """Return sine carrier samples."""
        t = np.arange(n_samples, dtype=np.float64) / sample_rate
        return np.sin(2.0 * np.pi * self._frequency_hz * t)
