"""Wrapper processors that combine or modify other audio processors."""

from typing import final, override

from robotic.audio.model import AudioContainer

from .base import AudioProcessor


@final
class AudioProcessorChain(AudioProcessor):
    """A chain of audio processors that are applied sequentially."""

    def __init__(self, processors: list[AudioProcessor]) -> None:
        super().__init__()
        self._processors = processors

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Process the input audio through the chain of processors."""
        for processor in self._processors:
            audio_container = processor.process(audio_container)
        return audio_container


@final
class SegmentProcessor(AudioProcessor):
    """Applies an inner processor only to a specified time segment.

    The region outside ``[start_sec, end_sec)`` is left unchanged.
    The inner processor must preserve the number of samples; if it changes
    the segment length a ``ValueError`` is raised at processing time.

    Examples
    --------
    Apply packet-loss simulation only to seconds 1.0-3.0:

    >>> processor = SegmentProcessor(
    ...     VoipPacketLoss(loss_rate=0.10, seed=42),
    ...     start_sec=1.0,
    ...     end_sec=3.0,
    ... )
    >>> degraded = processor.process(audio_container)
    """

    def __init__(
        self,
        processor: AudioProcessor,
        *,
        start_sec: float = 0.0,
        end_sec: float | None = None,
    ) -> None:
        """Initialize the SegmentProcessor.

        Parameters
        ----------
        processor : AudioProcessor
            The inner processor to apply within the segment.
        start_sec : float, optional
            Start of the target segment in seconds. Default is 0.0.
        end_sec : float | None, optional
            End of the target segment in seconds (exclusive).
            ``None`` means the end of the signal. Default is ``None``.

        Raises
        ------
        ValueError
            If ``start_sec`` is negative, or if ``end_sec`` is not
            greater than ``start_sec`` when provided.
        """
        if start_sec < 0.0:
            raise ValueError(
                f"start_sec must be non-negative, got {start_sec!r}."
            )
        if end_sec is not None and end_sec <= start_sec:
            raise ValueError(
                f"end_sec must be greater than start_sec, "
                f"got end_sec={end_sec!r} and start_sec={start_sec!r}."
            )
        super().__init__()
        self._processor = processor
        self._start_sec = start_sec
        self._end_sec = end_sec

    @override
    def process(self, audio_container: AudioContainer) -> AudioContainer:
        """Apply the inner processor to the specified segment.

        Parameters
        ----------
        audio_container : AudioContainer
            Input audio.

        Returns
        -------
        AudioContainer
            Audio with the inner processor applied only within
            ``[start_sec, end_sec)``.  Signal length and sample rate
            are preserved.

        Raises
        ------
        ValueError
            If the inner processor changes the number of samples in the
            segment.
        """
        sample_rate = audio_container.sample_rate
        n_samples = audio_container.n_samples

        start = min(round(self._start_sec * sample_rate), n_samples)
        end = (
            min(round(self._end_sec * sample_rate), n_samples)
            if self._end_sec is not None
            else n_samples
        )

        if start >= end:
            # Segment is empty or entirely out of range; nothing to process.
            return audio_container

        segment = AudioContainer(
            signal=audio_container.signal[start:end],
            sample_rate=sample_rate,
        )
        processed_segment = self._processor.process(segment)

        expected_len = end - start
        if processed_segment.n_samples != expected_len:
            raise ValueError(
                f"The inner processor changed the segment length from "
                f"{expected_len} to {processed_segment.n_samples} samples. "
                "SegmentProcessor requires the inner processor to preserve "
                "the number of samples."
            )

        result = audio_container.signal.copy()
        result[start:end] = processed_segment.signal
        return AudioContainer(signal=result, sample_rate=sample_rate)
