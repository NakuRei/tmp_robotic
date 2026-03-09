"""Audio processor that simulates VoIP packet loss artifacts."""

from typing import TYPE_CHECKING, final, override

import numpy as np

from robotic.audio.model import AudioContainer

from .base import AudioProcessor
from .concealment import PitchRepeatConcealment

if TYPE_CHECKING:
    from .concealment import PacketLossConcealment
    from .loss_model import PacketLossModel


@final
class VoipPacketLoss(AudioProcessor):
    """Simulate VoIP packet-loss-induced robotic artifacts.

    During a voice call, audio is sent as a sequence of small
    RTP packets (typically 20 ms each).  When packets are lost or
    arrive too late, the receiver must *conceal* the gap.  This
    processor reproduces that effect by:

    1. Generating a loss mask with the supplied
       :class:`~.loss_model.PacketLossModel`.
    2. Replacing lost frames with the supplied
       :class:`~.concealment.PacketLossConcealment` strategy.
    3. Applying a raised-cosine crossfade at transitions between
       good and concealed frames to avoid discontinuity clicks.

    Parameters
    ----------
    loss_model : PacketLossModel
        Determines which frames are marked as lost.
    concealment : PacketLossConcealment or None, optional
        Strategy for filling in lost frames.  Defaults to
        :class:`~.concealment.PitchRepeatConcealment`.
    frame_duration_ms : float, optional
        Duration of each RTP frame in milliseconds.
        Default ``20.0``.
    crossfade_ms : float, optional
        Duration of the raised-cosine crossfade applied at
        transitions between good and concealed regions.
        Default ``5.0``.

    Raises
    ------
    ValueError
        If ``frame_duration_ms`` or ``crossfade_ms`` are invalid.

    Examples
    --------
    Simulate bursty 5 % loss with pitch-period PLC:

    >>> from robotic.audio.processor.concealment import (
    ...     PitchRepeatConcealment,
    ... )
    >>> from robotic.audio.processor.loss_model import (
    ...     GilbertElliottPacketLoss,
    ... )
    >>> processor = VoipPacketLoss(
    ...     loss_model=GilbertElliottPacketLoss(
    ...         loss_rate=0.05, seed=42,
    ...     ),
    ...     concealment=PitchRepeatConcealment(),
    ... )
    >>> degraded = processor.process(audio_container)
    """

    def __init__(
        self,
        loss_model: PacketLossModel,
        *,
        concealment: PacketLossConcealment | None = None,
        frame_duration_ms: float = 20.0,
        crossfade_ms: float = 5.0,
    ) -> None:
        if frame_duration_ms <= 0.0:
            raise ValueError(
                f"frame_duration_ms must be positive, "
                f"got {frame_duration_ms!r}."
            )
        if crossfade_ms < 0.0:
            raise ValueError(
                f"crossfade_ms must be non-negative, got {crossfade_ms!r}."
            )
        if crossfade_ms >= frame_duration_ms:
            raise ValueError(
                f"crossfade_ms ({crossfade_ms!r}) must be "
                f"less than frame_duration_ms "
                f"({frame_duration_ms!r})."
            )
        super().__init__()
        self._loss_model = loss_model
        self._concealment: PacketLossConcealment = (
            concealment if concealment is not None else PitchRepeatConcealment()
        )
        self._frame_duration_ms = frame_duration_ms
        self._crossfade_ms = crossfade_ms

    @override
    def process(
        self,
        audio_container: AudioContainer,
    ) -> AudioContainer:
        """Apply simulated packet loss and concealment.

        Parameters
        ----------
        audio_container : AudioContainer
            Input audio.  Any sample rate and channel count are
            supported.

        Returns
        -------
        AudioContainer
            Audio with simulated packet-loss artifacts.  Signal
            length and sample rate are preserved.
        """
        sample_rate = audio_container.sample_rate
        n_samples = audio_container.n_samples
        signal = audio_container.signal

        frame_size = max(
            1,
            round(sample_rate * self._frame_duration_ms / 1000),
        )
        n_frames = (n_samples + frame_size - 1) // frame_size

        loss_mask = self._loss_model.generate_loss_mask(n_frames)

        result = signal.copy()
        last_good_frame = np.zeros(
            (frame_size, signal.shape[1]),
            dtype=signal.dtype,
        )
        consecutive_lost = 0

        for frame_idx in range(n_frames):
            start = frame_idx * frame_size
            end = min(start + frame_size, n_samples)
            actual_size = end - start

            if loss_mask[frame_idx]:
                consecutive_lost += 1
                result[start:end] = self._concealment.conceal(
                    last_good_frame=last_good_frame,
                    actual_size=actual_size,
                    sample_rate=sample_rate,
                    consecutive_loss_count=consecutive_lost,
                )
            else:
                consecutive_lost = 0
                last_good_frame[:actual_size] = signal[start:end]
                if actual_size < frame_size:
                    last_good_frame[actual_size:] = 0.0

        crossfade_size = max(
            2,
            round(sample_rate * self._crossfade_ms / 1000),
        )
        _apply_boundary_crossfade(
            result=result,
            original=signal,
            loss_mask=loss_mask,
            frame_size=frame_size,
            crossfade_size=crossfade_size,
        )

        return AudioContainer(
            signal=result,
            sample_rate=sample_rate,
        )


def _apply_boundary_crossfade(
    *,
    result: np.ndarray,
    original: np.ndarray,
    loss_mask: np.ndarray,
    frame_size: int,
    crossfade_size: int,
) -> None:
    """Smooth transitions between good and concealed regions.

    Apply a raised-cosine crossfade at each boundary where the
    signal switches between original and concealed audio.
    Modifies *result* in-place.

    Parameters
    ----------
    result : np.ndarray
        Output signal with concealed frames already placed.
    original : np.ndarray
        Original (unmodified) input signal.
    loss_mask : np.ndarray
        Boolean mask from the loss model.
    frame_size : int
        Frame size in samples.
    crossfade_size : int
        Crossfade width in samples (must be >= 2).
    """
    n_samples = result.shape[0]
    n_frames = len(loss_mask)

    for frame_idx in range(1, n_frames):
        prev_lost = bool(loss_mask[frame_idx - 1])
        curr_lost = bool(loss_mask[frame_idx])
        if prev_lost == curr_lost:
            continue

        boundary = frame_idx * frame_size
        half = crossfade_size // 2
        cf_start = max(0, boundary - half)
        cf_end = min(n_samples, cf_start + crossfade_size)
        cf_len = cf_end - cf_start

        if cf_len < 2:  # noqa: PLR2004
            continue

        t = np.linspace(0.0, np.pi, cf_len)
        fade = ((1.0 - np.cos(t)) / 2.0).reshape(-1, 1)

        processed = result[cf_start:cf_end].copy()
        original_region = original[cf_start:cf_end]

        if curr_lost:
            # Good -> Lost: fade from original to concealed.
            blended = original_region * (1.0 - fade) + processed * fade
        else:
            # Lost -> Good: fade from concealed to original.
            blended = processed * (1.0 - fade) + original_region * fade

        result[cf_start:cf_end] = blended.astype(result.dtype)
