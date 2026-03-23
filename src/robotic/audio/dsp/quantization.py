"""Quantization helpers for audio processors."""

import numpy as np


def uniform_quantize(
    signal: np.ndarray,
    *,
    bits: int,
) -> np.ndarray:
    """Uniformly quantize a floating-point signal."""
    if bits < 1:
        raise ValueError(f"bits must be at least 1, got {bits!r}.")

    signal_float64 = signal.astype(np.float64, copy=False)
    peak = float(np.max(np.abs(signal_float64)))
    if peak == 0.0:
        return signal_float64.copy()

    levels = 2**bits
    normalized = np.clip(signal_float64 / peak, -1.0, 1.0)
    step = 2.0 / (levels - 1)
    quantized = np.round((normalized + 1.0) / step) * step - 1.0
    return np.asarray(
        np.clip(quantized, -1.0, 1.0) * peak,
        dtype=np.float64,
    )
