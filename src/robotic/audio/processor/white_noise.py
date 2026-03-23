"""Audio processor that adds white noise at a target SNR."""

from typing import final, override

import numpy as np

from robotic.audio.model import AudioContainer

from .base import AudioProcessor

__all__ = ["AddWhiteNoiseSnrDb"]


@final
class AddWhiteNoiseSnrDb(AudioProcessor):
    """Add white noise at a requested signal-to-noise ratio.

    The target SNR is computed from the mean signal power over all
    samples and channels in the input container.

    Parameters
    ----------
    snr_db : float
        Target signal-to-noise ratio in decibels. Must be finite.
    seed : int | None, optional
        Seed for deterministic noise generation. When provided, repeated
        calls with the same input produce the same noisy output.
        Default is ``None``.

    Raises
    ------
    ValueError
        If ``snr_db`` is not finite.
    """

    def __init__(
        self,
        snr_db: float,
        *,
        seed: int | None = None,
    ) -> None:
        if not np.isfinite(snr_db):
            raise ValueError(f"snr_db must be finite, got {snr_db!r}.")
        super().__init__()
        self._snr_db = snr_db
        self._seed = seed

    @override
    def process(
        self,
        audio_container: AudioContainer,
    ) -> AudioContainer:
        """Add white noise to the input audio.

        Parameters
        ----------
        audio_container : AudioContainer
            Input audio. Any channel count is supported.

        Returns
        -------
        AudioContainer
            Noisy audio with preserved sample count, channel count, and
            sample rate.
        """
        signal = audio_container.signal
        signal_power = float(np.mean(np.square(signal, dtype=np.float64)))
        noise_power = signal_power / (10.0 ** (self._snr_db / 10.0))
        noise = np.random.default_rng(self._seed).normal(
            0.0,
            np.sqrt(noise_power),
            size=signal.shape,
        )
        noisy_signal = signal + noise.astype(signal.dtype, copy=False)
        return AudioContainer(
            signal=noisy_signal.astype(signal.dtype, copy=False),
            sample_rate=audio_container.sample_rate,
        )
