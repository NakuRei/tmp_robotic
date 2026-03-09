"""Packet loss models for VoIP degradation simulation.

A loss model determines *which* frames are lost during a simulated
VoIP call.  Two models are provided:

- :class:`IndependentPacketLoss` -- each frame is independently
  lost with a fixed probability (i.i.d.).
- :class:`GilbertElliottPacketLoss` -- a two-state Markov chain
  that produces bursty losses matching real-world network behaviour.
"""

from typing import TYPE_CHECKING, Protocol, final, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@runtime_checkable
class PacketLossModel(Protocol):
    """Determine which frames are lost in a VoIP simulation.

    Implementations must provide :meth:`generate_loss_mask` that
    returns a boolean array indicating lost frames.

    Examples
    --------
    Using the Gilbert-Elliott model:

    >>> model = GilbertElliottPacketLoss(
    ...     loss_rate=0.05, mean_burst_length=3.0, seed=42,
    ... )
    >>> mask = model.generate_loss_mask(n_frames=100)
    >>> mask.dtype
    dtype('bool')
    """

    def generate_loss_mask(
        self,
        n_frames: int,
    ) -> NDArray[np.bool_]:
        """Return a boolean mask where True marks a lost frame.

        Parameters
        ----------
        n_frames : int
            Number of frames in the audio.

        Returns
        -------
        NDArray[np.bool_]
            Boolean array of shape ``(n_frames,)``.
        """
        ...


@final
class IndependentPacketLoss:
    """Each frame is independently lost with a fixed probability.

    This is the simplest loss model (i.i.d. Bernoulli trials).
    It does **not** produce the bursty loss patterns observed in
    real networks and is mainly useful as a baseline.

    Parameters
    ----------
    loss_rate : float
        Probability of each frame being lost, in ``[0.0, 1.0]``.
    seed : int or None, optional
        Random seed for reproducibility.

    Raises
    ------
    ValueError
        If ``loss_rate`` is outside ``[0.0, 1.0]``.

    Examples
    --------
    >>> model = IndependentPacketLoss(loss_rate=0.1, seed=0)
    >>> mask = model.generate_loss_mask(10)
    """

    def __init__(
        self,
        loss_rate: float,
        *,
        seed: int | None = None,
    ) -> None:
        if not (0.0 <= loss_rate <= 1.0):
            raise ValueError(
                f"loss_rate must be in [0.0, 1.0], got {loss_rate!r}."
            )
        self._loss_rate = loss_rate
        self._rng = np.random.default_rng(seed)

    def generate_loss_mask(
        self,
        n_frames: int,
    ) -> NDArray[np.bool_]:
        """Return a boolean mask of independent losses."""
        return self._rng.random(n_frames) < self._loss_rate


@final
class GilbertElliottPacketLoss:
    """Two-state Markov chain model for bursty packet loss.

    Model the network as switching between two states:

    - **Good** -- frames are received successfully.
    - **Bad** -- frames are lost.

    Transition probabilities are derived from user-friendly
    parameters:

    - ``loss_rate`` controls the long-run fraction of lost
      frames (steady-state probability of the Bad state).
    - ``mean_burst_length`` controls how many consecutive frames
      are typically lost once a burst begins.

    Internally::

        p_bad_to_good = 1 / mean_burst_length
        p_good_to_bad = (loss_rate * p_bad_to_good
                         / (1 - loss_rate))

    Parameters
    ----------
    loss_rate : float
        Steady-state probability of being in the Bad state,
        in ``(0.0, 1.0)`` (exclusive).
    mean_burst_length : float, optional
        Average number of consecutive lost frames per burst.
        Must be ``>= 1.0``.  Default is ``3.0``.
    seed : int or None, optional
        Random seed for reproducibility.

    Raises
    ------
    ValueError
        If ``loss_rate`` is outside ``(0.0, 1.0)`` or
        ``mean_burst_length < 1.0``.

    Examples
    --------
    Simulate 5 % packet loss with average bursts of 3 frames:

    >>> model = GilbertElliottPacketLoss(
    ...     loss_rate=0.05, mean_burst_length=3.0, seed=42,
    ... )
    >>> mask = model.generate_loss_mask(n_frames=1000)
    """

    def __init__(
        self,
        loss_rate: float,
        *,
        mean_burst_length: float = 3.0,
        seed: int | None = None,
    ) -> None:
        if not (0.0 < loss_rate < 1.0):
            raise ValueError(
                f"loss_rate must be in (0.0, 1.0), got {loss_rate!r}."
            )
        if mean_burst_length < 1.0:
            raise ValueError(
                f"mean_burst_length must be >= 1.0, got {mean_burst_length!r}."
            )
        self._p_bad_to_good = 1.0 / mean_burst_length
        self._p_good_to_bad = (
            loss_rate * self._p_bad_to_good / (1.0 - loss_rate)
        )
        self._loss_rate = loss_rate
        self._rng = np.random.default_rng(seed)

    def generate_loss_mask(
        self,
        n_frames: int,
    ) -> NDArray[np.bool_]:
        """Return a boolean mask with bursty loss patterns."""
        mask = np.zeros(n_frames, dtype=np.bool_)
        in_bad_state = self._rng.random() < self._loss_rate

        for i in range(n_frames):
            # 1. Observe: loss is determined by current state.
            if in_bad_state:
                mask[i] = True

            # 2. Transition: state change for the next frame.
            if in_bad_state:
                if self._rng.random() < self._p_bad_to_good:
                    in_bad_state = False
            elif self._rng.random() < self._p_good_to_bad:
                in_bad_state = True

        return mask
