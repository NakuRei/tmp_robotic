"""Audio processor that delays the signal by whole samples."""

from typing import final, override

import numpy as np

from robotic.audio.model import AudioContainer

from .base import AudioProcessor

__all__ = ["DelaySamples"]


@final
class DelaySamples(AudioProcessor):
    """Delay an audio signal by whole samples.

    The processor prepends zeros to the signal. By default it also
    truncates the tail so that the output keeps the same sample count,
    channel count, and sample rate as the input container.

    Parameters
    ----------
    delay_samples : int
        Number of samples to delay the signal by. Must be non-negative.
    trim_tail : bool, optional
        Whether to trim the tail after front-padding. When ``True``,
        the output keeps the same number of samples as the input.
        When ``False``, the delayed tail is preserved and the output
        grows by ``delay_samples`` samples. Default is ``True``.

    Raises
    ------
    ValueError
        If ``delay_samples`` is negative.
    """

    def __init__(
        self,
        delay_samples: int,
        *,
        trim_tail: bool = True,
    ) -> None:
        if delay_samples < 0:
            raise ValueError(
                "delay_samples must be non-negative, "
                f"got {delay_samples!r}."
            )
        super().__init__()
        self._delay_samples = delay_samples
        self._trim_tail = trim_tail

    @override
    def process(
        self,
        audio_container: AudioContainer,
    ) -> AudioContainer:
        """Delay the input audio by the configured sample count.

        Parameters
        ----------
        audio_container : AudioContainer
            Input audio. Any channel count is supported.

        Returns
        -------
        AudioContainer
            Delayed audio. The sample rate is preserved. The sample
            count is preserved only when ``trim_tail`` is ``True``.
        """
        padded_signal = np.pad(
            audio_container.signal,
            ((self._delay_samples, 0), (0, 0)),
            mode="constant",
        )
        if self._trim_tail:
            delayed_signal = padded_signal[: audio_container.n_samples]
        else:
            delayed_signal = padded_signal
        return AudioContainer(
            signal=delayed_signal,
            sample_rate=audio_container.sample_rate,
        )
