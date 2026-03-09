"""Packet loss concealment strategies for VoIP simulation.

A concealment strategy determines *how* to fill in audio for
frames lost during transmission.  Two strategies are provided:

- :class:`SilenceConcealment` -- fills gaps with silence (zeros).
- :class:`PitchRepeatConcealment` -- repeats the last pitch period
  with cumulative attenuation, closely matching real-world PLC
  as described in ITU-T G.711 Appendix I.
"""

from typing import Protocol, final, runtime_checkable

import numpy as np


@runtime_checkable
class PacketLossConcealment(Protocol):
    """Fill in audio for lost VoIP frames.

    Implementations receive the last successfully received frame
    and must return a replacement frame of the requested length.

    Examples
    --------
    Using pitch-period repetition:

    >>> strategy = PitchRepeatConcealment()
    >>> concealed = strategy.conceal(
    ...     last_good_frame=frame,
    ...     actual_size=320,
    ...     sample_rate=16000,
    ...     consecutive_loss_count=1,
    ... )
    """

    def conceal(
        self,
        *,
        last_good_frame: np.ndarray,
        actual_size: int,
        sample_rate: int,
        consecutive_loss_count: int,
    ) -> np.ndarray:
        """Generate a replacement frame for a lost packet.

        Parameters
        ----------
        last_good_frame : np.ndarray
            The most recently received frame, shape
            ``(frame_size, n_channels)``.
        actual_size : int
            Number of samples needed (may be shorter than
            ``frame_size`` for the final frame).
        sample_rate : int
            Audio sample rate in Hz.
        consecutive_loss_count : int
            How many frames have been consecutively lost
            (``1`` for the first lost frame in a burst).

        Returns
        -------
        np.ndarray
            Replacement audio, shape
            ``(actual_size, n_channels)``.
        """
        ...


@final
class SilenceConcealment:
    """Replace lost frames with silence (zeros).

    The simplest concealment strategy -- produces audible clicks
    and gaps at frame boundaries.  Useful as a baseline.

    Examples
    --------
    >>> strategy = SilenceConcealment()
    >>> concealed = strategy.conceal(
    ...     last_good_frame=np.zeros((320, 1), dtype=np.float32),
    ...     actual_size=320,
    ...     sample_rate=16000,
    ...     consecutive_loss_count=1,
    ... )
    >>> np.all(concealed == 0.0)
    np.True_
    """

    def conceal(
        self,
        *,
        last_good_frame: np.ndarray,
        actual_size: int,
        sample_rate: int,  # noqa: ARG002
        consecutive_loss_count: int,  # noqa: ARG002
    ) -> np.ndarray:
        """Return a frame of zeros."""
        n_channels = last_good_frame.shape[1]
        return np.zeros(
            (actual_size, n_channels),
            dtype=last_good_frame.dtype,
        )


@final
class PitchRepeatConcealment:
    """Pitch-period-aware waveform repetition with cumulative decay.

    Closely models real-world PLC (ITU-T G.711 Appendix I):

    1. Estimate the fundamental pitch period of the last good
       frame using autocorrelation.
    2. Repeat the last pitch period to fill the lost frame,
       preserving waveform continuity.
    3. Attenuate progressively: each consecutive lost frame is
       scaled by ``decay_per_frame ** consecutive_loss_count``.

    Parameters
    ----------
    decay_per_frame : float, optional
        Multiplicative factor applied per consecutive lost frame.
        Default ``0.9`` reduces amplitude by 10 % per lost frame.
    min_pitch_hz : float, optional
        Lower bound of the autocorrelation pitch search range.
        Default ``50.0`` Hz.
    max_pitch_hz : float, optional
        Upper bound of the autocorrelation pitch search range.
        Default ``500.0`` Hz.

    Raises
    ------
    ValueError
        If parameters are out of their valid ranges.

    Examples
    --------
    >>> strategy = PitchRepeatConcealment(decay_per_frame=0.85)
    >>> concealed = strategy.conceal(
    ...     last_good_frame=frame,
    ...     actual_size=320,
    ...     sample_rate=16000,
    ...     consecutive_loss_count=2,
    ... )
    """

    def __init__(
        self,
        *,
        decay_per_frame: float = 0.9,
        min_pitch_hz: float = 50.0,
        max_pitch_hz: float = 500.0,
    ) -> None:
        if not (0.0 < decay_per_frame <= 1.0):
            raise ValueError(
                f"decay_per_frame must be in (0.0, 1.0], "
                f"got {decay_per_frame!r}."
            )
        if min_pitch_hz <= 0.0:
            raise ValueError(
                f"min_pitch_hz must be positive, got {min_pitch_hz!r}."
            )
        if max_pitch_hz <= min_pitch_hz:
            raise ValueError(
                f"max_pitch_hz ({max_pitch_hz!r}) must be "
                f"greater than min_pitch_hz "
                f"({min_pitch_hz!r})."
            )
        self._decay_per_frame = decay_per_frame
        self._min_pitch_hz = min_pitch_hz
        self._max_pitch_hz = max_pitch_hz

    def conceal(
        self,
        *,
        last_good_frame: np.ndarray,
        actual_size: int,
        sample_rate: int,
        consecutive_loss_count: int,
    ) -> np.ndarray:
        """Generate a pitch-repeated frame with cumulative decay."""
        pitch_period = _estimate_pitch_period(
            last_good_frame[:, 0],
            sample_rate,
            min_pitch_hz=self._min_pitch_hz,
            max_pitch_hz=self._max_pitch_hz,
        )

        source = last_good_frame[-pitch_period:]
        repeats = (actual_size + pitch_period - 1) // pitch_period
        tiled = np.tile(source, (repeats, 1))[:actual_size]

        attenuation = self._decay_per_frame**consecutive_loss_count
        return (tiled * attenuation).astype(last_good_frame.dtype)


def _estimate_pitch_period(
    signal: np.ndarray,
    sample_rate: int,
    *,
    min_pitch_hz: float,
    max_pitch_hz: float,
) -> int:
    """Estimate pitch period in samples via autocorrelation.

    Compute the normalized autocorrelation of *signal* and return
    the lag (in samples) of the highest peak within the plausible
    pitch range ``[min_pitch_hz, max_pitch_hz]``.

    Parameters
    ----------
    signal : np.ndarray
        Single-channel audio frame (1-D).
    sample_rate : int
        Audio sample rate in Hz.
    min_pitch_hz : float
        Lower bound of the pitch search range.
    max_pitch_hz : float
        Upper bound of the pitch search range.

    Returns
    -------
    int
        Estimated pitch period in samples.  Falls back to half
        the frame length when the search range is invalid.
    """
    min_lag = max(1, int(sample_rate / max_pitch_hz))
    max_lag = min(
        len(signal) - 1,
        int(sample_rate / min_pitch_hz),
    )

    if min_lag >= max_lag:
        return max(len(signal) // 2, 1)

    sig = signal.astype(np.float64)
    sig -= sig.mean()

    autocorr = np.correlate(sig, sig, mode="full")
    center = len(sig) - 1
    candidates = autocorr[center + min_lag : center + max_lag + 1]

    if len(candidates) == 0:
        return max(len(signal) // 2, 1)

    return min_lag + int(np.argmax(candidates))
