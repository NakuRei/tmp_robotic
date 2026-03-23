"""Tests for quantization helpers."""

import numpy as np
import pytest

from robotic.audio.dsp.quantization import uniform_quantize


class TestUniformQuantize:
    """Tests for :func:`uniform_quantize`."""

    def test_uniform_quantize_rejects_invalid_bit_depth(self) -> None:
        with pytest.raises(ValueError, match="bits"):
            uniform_quantize(np.ones(8, dtype=np.float64), bits=0)

    def test_uniform_quantize_reduces_number_of_unique_levels(self) -> None:
        signal = np.linspace(-1.0, 1.0, 257, dtype=np.float64)

        quantized = uniform_quantize(signal, bits=3)

        assert len(np.unique(quantized)) <= 8
        assert len(np.unique(quantized)) < len(np.unique(signal))

