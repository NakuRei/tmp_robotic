"""Audio processors that extract subsets of the input audio."""

from typing import final, override

from robotic.audio.model import AudioContainer

from ._segment import resolve_segment_sample_bounds, validate_segment_bounds
from .base import AudioProcessor


@final
class ChannelExtractor(AudioProcessor):
    """Extract a single channel from multichannel audio.

    The returned audio always has exactly one channel and preserves the
    original sample count and sample rate.

    Parameters
    ----------
    channel : int, optional
        Zero-based channel index to extract. Default ``0``.

    Raises
    ------
    ValueError
        If ``channel`` is negative.

    Examples
    --------
    Extract the right channel from stereo audio:

    >>> processor = ChannelExtractor(channel=1)
    >>> right_channel = processor.process(audio_container)
    """

    def __init__(self, *, channel: int = 0) -> None:
        if channel < 0:
            raise ValueError(f"channel must be non-negative, got {channel!r}.")
        super().__init__()
        self._channel = channel

    @override
    def process(
        self,
        audio_container: AudioContainer,
    ) -> AudioContainer:
        """Extract the configured channel from the input audio.

        Parameters
        ----------
        audio_container : AudioContainer
            Input audio with one or more channels.

        Returns
        -------
        AudioContainer
            Audio containing only the selected channel with shape
            ``(n_samples, 1)``.

        Raises
        ------
        ValueError
            If the requested channel does not exist in the input audio.
        """
        if self._channel >= audio_container.n_channels:
            raise ValueError(
                f"channel {self._channel} is out of range for input with "
                f"{audio_container.n_channels} channel(s)."
            )

        extracted_signal = audio_container.signal[
            :,
            self._channel : self._channel + 1,
        ].copy()
        return AudioContainer(
            signal=extracted_signal,
            sample_rate=audio_container.sample_rate,
        )


@final
class SegmentExtractor(AudioProcessor):
    """Extract a specified time segment from audio.

    The extracted interval is ``[start_sec, end_sec)``. If ``end_sec`` is
    ``None``, the segment extends to the end of the signal.

    Examples
    --------
    Extract seconds 1.0-3.0 from an audio container:

    >>> processor = SegmentExtractor(start_sec=1.0, end_sec=3.0)
    >>> segment = processor.process(audio_container)
    """

    def __init__(
        self,
        *,
        start_sec: float = 0.0,
        end_sec: float | None = None,
    ) -> None:
        """Initialize the SegmentExtractor.

        Parameters
        ----------
        start_sec : float, optional
            Start of the extracted segment in seconds. Default is 0.0.
        end_sec : float | None, optional
            End of the extracted segment in seconds (exclusive).
            ``None`` means the end of the signal. Default is ``None``.

        Raises
        ------
        ValueError
            If ``start_sec`` is negative, or if ``end_sec`` is not
            greater than ``start_sec`` when provided.
        """
        validate_segment_bounds(
            start_sec=start_sec,
            end_sec=end_sec,
        )
        super().__init__()
        self._start_sec = start_sec
        self._end_sec = end_sec

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Extract the target segment from the input audio.

        Parameters
        ----------
        audio_container : AudioContainer
            Input audio.

        Returns
        -------
        AudioContainer
            Audio containing only the selected segment. Sample rate is
            preserved.

        Raises
        ------
        ValueError
            If the resolved segment is empty after clamping the time
            bounds to the input duration.
        """
        start, end = resolve_segment_sample_bounds(
            audio_container,
            start_sec=self._start_sec,
            end_sec=self._end_sec,
        )
        if start >= end:
            raise ValueError(
                "The selected segment is empty after clamping the time "
                "bounds to the input duration."
            )

        return AudioContainer(
            signal=audio_container.signal[start:end].copy(),
            sample_rate=audio_container.sample_rate,
        )
