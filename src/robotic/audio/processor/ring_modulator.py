"""Audio processor that applies ring modulation."""

from typing import final, override

import numpy as np

from robotic.audio.model import AudioContainer

from .base import AudioProcessor


@final
class RingModulator(AudioProcessor):
    """Multiply the input signal by a sinusoidal carrier wave.

    Ring modulation produces sum and difference frequencies of the
    input and carrier signals, creating a metallic, inharmonic
    timbre often described as "robotic".

    The output for each sample is::

        out[n] = mix * (signal[n] * sin(2π * f_c * n / sr))
               + (1 - mix) * signal[n]

    where *f_c* is the carrier frequency and *sr* is the sample rate.

    Parameters
    ----------
    carrier_frequency_hz : float
        Frequency of the carrier sine wave in Hz.
        Must be positive.
    mix : float, optional
        Dry/wet blend ratio.  ``0.0`` outputs the original signal
        unchanged; ``1.0`` outputs the fully modulated signal.
        Default ``1.0``.

    Raises
    ------
    ValueError
        If ``carrier_frequency_hz`` is not positive or ``mix`` is
        outside ``[0.0, 1.0]``.

    Examples
    --------
    Apply 200 Hz ring modulation to an audio container:

    >>> from robotic.audio.processor.ring_modulator import (
    ...     RingModulator,
    ... )
    >>> processor = RingModulator(carrier_frequency_hz=200.0)
    >>> modulated = processor.process(audio_container)

    Half-wet blend:

    >>> processor = RingModulator(
    ...     carrier_frequency_hz=300.0, mix=0.5,
    ... )
    >>> blended = processor.process(audio_container)
    """

    def __init__(
        self,
        carrier_frequency_hz: float,
        *,
        mix: float = 1.0,
    ) -> None:
        if carrier_frequency_hz <= 0.0:
            raise ValueError(
                f"carrier_frequency_hz must be positive, "
                f"got {carrier_frequency_hz!r}."
            )
        if not (0.0 <= mix <= 1.0):
            raise ValueError(f"mix must be in [0.0, 1.0], got {mix!r}.")
        super().__init__()
        self._carrier_frequency_hz = carrier_frequency_hz
        self._mix = mix

    @override
    def process(
        self,
        audio_container: AudioContainer,
    ) -> AudioContainer:
        """Apply ring modulation to the input audio.

        Parameters
        ----------
        audio_container : AudioContainer
            Input audio.  Any sample rate and channel count are
            supported.

        Returns
        -------
        AudioContainer
            Ring-modulated audio.  Signal length, channel count,
            and sample rate are preserved.
        """
        signal = audio_container.signal
        sample_rate = audio_container.sample_rate
        n_samples = audio_container.n_samples

        t = np.arange(n_samples, dtype=np.float64) / sample_rate
        carrier = np.sin(2.0 * np.pi * self._carrier_frequency_hz * t).astype(
            signal.dtype
        )

        # Broadcast carrier (n_samples,) across all channels.
        modulated = signal * carrier[:, np.newaxis]

        blended = self._mix * modulated + (1.0 - self._mix) * signal

        return AudioContainer(
            signal=blended.astype(signal.dtype),
            sample_rate=sample_rate,
        )
