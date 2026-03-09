"""Audio processor that applies channel vocoder synthesis."""

from typing import TYPE_CHECKING, final, override

import numpy as np
from scipy.signal import butter, sosfilt

from robotic.audio.model import AudioContainer

from .base import AudioProcessor

if TYPE_CHECKING:
    from .carrier import CarrierWaveform

_BANDPASS_FILTER_ORDER = 4
_ENVELOPE_FILTER_ORDER = 2


@final
class ChannelVocoder(AudioProcessor):
    """Impose the spectral envelope of the input onto a carrier.

    A channel vocoder splits the modulator (input voice) and a
    carrier signal into frequency bands, extracts the amplitude
    envelope from each modulator band, and applies it to the
    corresponding carrier band.  The result is a characteristic
    "talking synthesizer" timbre.

    Processing pipeline:

    1. Generate the carrier via the supplied
       :class:`~.carrier.CarrierWaveform`.
    2. Divide modulator and carrier into ``n_bands``
       logarithmically spaced bands using Butterworth bandpass
       filters.
    3. Extract each modulator band's amplitude envelope via
       full-wave rectification and lowpass smoothing.
    4. Multiply each carrier band by its modulator envelope.
    5. Sum the modulated bands and normalize to match the
       input peak level.

    Parameters
    ----------
    carrier_waveform : CarrierWaveform
        Callable that generates the carrier signal.  Use
        :class:`~.carrier.SawtoothCarrier` for the classic
        vocoder timbre or :class:`~.carrier.SineCarrier` for
        a thinner, ring-modulator-like effect.
    n_bands : int, optional
        Number of analysis/synthesis bands.  Default ``16``.
    frequency_range_hz : tuple[float, float], optional
        ``(low, high)`` edge frequencies of the filter bank in
        Hz.  *low* must be positive and *high* must be strictly
        greater than *low*.  *high* must also be strictly less
        than the Nyquist frequency at processing time.
        Default ``(80.0, 8000.0)``.
    envelope_smoothing_ms : float, optional
        Time constant for envelope extraction in milliseconds.
        Smaller values preserve faster articulation; larger values
        produce a smoother, more "synthetic" output.
        Default ``10.0``.
    mix : float, optional
        Dry/wet blend.  ``0.0`` = original, ``1.0`` = fully
        vocoded.  Default ``1.0``.

    Raises
    ------
    ValueError
        If any constructor parameter is out of its valid range.
    ValueError
        At processing time, if the upper frequency is not
        strictly less than the Nyquist frequency.

    Examples
    --------
    Apply vocoder with a 120 Hz sawtooth carrier:

    >>> from robotic.audio.processor.carrier import (
    ...     SawtoothCarrier,
    ... )
    >>> from robotic.audio.processor.vocoder import (
    ...     ChannelVocoder,
    ... )
    >>> processor = ChannelVocoder(
    ...     SawtoothCarrier(frequency_hz=120.0),
    ... )
    >>> vocoded = processor.process(audio_container)

    Sine carrier with half-wet blend and 24 bands:

    >>> from robotic.audio.processor.carrier import (
    ...     SineCarrier,
    ... )
    >>> processor = ChannelVocoder(
    ...     SineCarrier(frequency_hz=200.0),
    ...     n_bands=24,
    ...     frequency_range_hz=(100.0, 7000.0),
    ...     mix=0.5,
    ... )
    >>> blended = processor.process(audio_container)
    """

    def __init__(
        self,
        carrier_waveform: CarrierWaveform,
        *,
        n_bands: int = 16,
        frequency_range_hz: tuple[float, float] = (
            80.0,
            8000.0,
        ),
        envelope_smoothing_ms: float = 10.0,
        mix: float = 1.0,
    ) -> None:
        if n_bands < 1:
            raise ValueError(f"n_bands must be at least 1, got {n_bands!r}.")
        min_freq, max_freq = frequency_range_hz
        if min_freq <= 0.0:
            raise ValueError(
                f"frequency_range_hz lower bound must be "
                f"positive, got {min_freq!r}."
            )
        if max_freq <= min_freq:
            raise ValueError(
                f"frequency_range_hz upper bound "
                f"({max_freq!r}) must be greater than "
                f"lower bound ({min_freq!r})."
            )
        if envelope_smoothing_ms <= 0.0:
            raise ValueError(
                f"envelope_smoothing_ms must be positive, "
                f"got {envelope_smoothing_ms!r}."
            )
        if not (0.0 <= mix <= 1.0):
            raise ValueError(f"mix must be in [0.0, 1.0], got {mix!r}.")
        super().__init__()
        self._carrier_waveform = carrier_waveform
        self._n_bands = n_bands
        self._min_frequency_hz = min_freq
        self._max_frequency_hz = max_freq
        self._envelope_smoothing_ms = envelope_smoothing_ms
        self._mix = mix

    @override
    def process(
        self,
        audio_container: AudioContainer,
    ) -> AudioContainer:
        """Apply channel vocoder synthesis.

        Parameters
        ----------
        audio_container : AudioContainer
            Input audio used as the modulator.  Any sample rate
            and channel count are supported.

        Returns
        -------
        AudioContainer
            Vocoded audio.  Signal length, channel count, and
            sample rate are preserved.

        Raises
        ------
        ValueError
            If the upper edge of ``frequency_range_hz`` is not
            strictly less than the Nyquist frequency of the input.
        """
        signal = audio_container.signal
        sample_rate = audio_container.sample_rate
        n_samples = audio_container.n_samples
        n_channels = audio_container.n_channels
        nyquist = sample_rate / 2.0

        if self._max_frequency_hz >= nyquist:
            raise ValueError(
                f"frequency_range_hz upper bound "
                f"({self._max_frequency_hz!r}) must be less "
                f"than the Nyquist frequency ({nyquist!r}) "
                f"for sample rate {sample_rate}."
            )

        carrier_1d = self._carrier_waveform(
            n_samples=n_samples,
            sample_rate=sample_rate,
        ).astype(signal.dtype)

        band_edges = np.geomspace(
            self._min_frequency_hz,
            self._max_frequency_hz,
            self._n_bands + 1,
        )

        envelope_cutoff_hz = 1000.0 / (
            2.0 * np.pi * self._envelope_smoothing_ms
        )

        result = np.zeros_like(signal)

        for band_idx in range(self._n_bands):
            low = float(band_edges[band_idx])
            high = float(band_edges[band_idx + 1])

            bp_sos = butter(
                _BANDPASS_FILTER_ORDER,
                [low, high],
                btype="band",
                fs=sample_rate,
                output="sos",
            )
            env_sos = butter(
                _ENVELOPE_FILTER_ORDER,
                envelope_cutoff_hz,
                btype="low",
                fs=sample_rate,
                output="sos",
            )

            carrier_band = sosfilt(bp_sos, carrier_1d)

            for ch in range(n_channels):
                mod_band = sosfilt(bp_sos, signal[:, ch])
                envelope = sosfilt(env_sos, np.abs(mod_band))
                result[:, ch] += carrier_band * envelope

        _normalize_peak_inplace(result, signal)

        blended = self._mix * result + (1.0 - self._mix) * signal

        return AudioContainer(
            signal=blended.astype(signal.dtype),
            sample_rate=sample_rate,
        )


def _normalize_peak_inplace(
    result: np.ndarray,
    reference: np.ndarray,
) -> None:
    """Scale *result* so its peak matches *reference* peak.

    Operates in-place.  Does nothing when either signal is
    all-zero.

    Parameters
    ----------
    result : np.ndarray
        Signal to normalize (modified in-place).
    reference : np.ndarray
        Signal whose peak amplitude is the target level.
    """
    input_peak = float(np.max(np.abs(reference)))
    output_peak = float(np.max(np.abs(result)))
    if output_peak > 0.0 and input_peak > 0.0:
        result *= input_peak / output_peak
