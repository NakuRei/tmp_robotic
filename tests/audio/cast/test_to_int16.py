"""Tests for :func:`robotic.audio.cast.to_int16`."""

from typing import Any

import numpy as np
import pytest

from robotic.audio.cast import to_int16


class TestWithSignedIntegerInput:
    """Tests for ``to_int16`` with signed integer input."""

    def test_int8_is_left_shifted_by_8_bits(self) -> None:
        audio = np.array([-128, -1, 0, 1, 127], dtype=np.int8)

        result = to_int16(audio)

        expected = np.array(
            [-32768, -256, 0, 256, 32512],
            dtype=np.int16,
        )
        assert result.dtype == np.int16
        np.testing.assert_array_equal(result, expected)

    def test_int16_returns_same_array_instance(self) -> None:
        audio = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)

        result = to_int16(audio)

        assert result is audio
        assert result.dtype == np.int16
        np.testing.assert_array_equal(result, audio)

    @pytest.mark.parametrize(
        ("dtype", "shift_bits", "samples"),
        [
            (
                np.int32,
                16,
                [-(1 << 31), -(1 << 16), -1, 0, 1 << 16, (1 << 31) - 1],
            ),
            (
                np.int64,
                48,
                [-(1 << 63), -(1 << 48), -1, 0, 1 << 48, (1 << 63) - 1],
            ),
        ],
    )
    def test_wide_integer_is_right_shifted(
        self,
        dtype: type[np.signedinteger[Any]],
        shift_bits: int,
        samples: list[int],
    ) -> None:
        audio = np.array(samples, dtype=dtype)

        result = to_int16(audio)

        expected = np.array(
            [sample >> shift_bits for sample in samples],
            dtype=np.int16,
        )
        assert result.dtype == np.int16
        np.testing.assert_array_equal(result, expected)


class TestWithFloatingInput:
    """Tests for ``to_int16`` with floating-point input."""

    def test_is_scaled_and_clipped_to_int16_range(self) -> None:
        audio = np.array(
            [
                -1.5,
                -1.0,
                -0.5,
                -1.0 / 32768.0,
                0.0,
                1.0 / 32768.0,
                0.5,
                1.0,
                1.5,
            ],
            dtype=np.float64,
        )

        result = to_int16(audio)

        expected = np.array(
            [-32768, -32768, -16384, -1, 0, 1, 16384, 32767, 32767],
            dtype=np.int16,
        )
        assert result.dtype == np.int16
        np.testing.assert_array_equal(result, expected)

    def test_2d_input_preserves_shape(self) -> None:
        audio = np.array(
            [[-1.0, -0.5, 0.0], [1.0 / 32768.0, 0.5, 1.0]],
            dtype=np.float32,
        )

        result = to_int16(audio)

        expected = np.array(
            [[-32768, -16384, 0], [1, 16384, 32767]],
            dtype=np.int16,
        )
        assert result.shape == audio.shape
        assert result.dtype == np.int16
        np.testing.assert_array_equal(result, expected)


class TestWithInvalidInput:
    """Tests for ``to_int16`` with unsupported input types."""

    @pytest.mark.parametrize("dtype", [np.uint8, np.bool_, np.complex64])
    def test_unsupported_dtype_raises_value_error(
        self,
        dtype: type[np.generic],
    ) -> None:
        audio = np.array([0, 1], dtype=dtype)

        with pytest.raises(ValueError, match="Unsupported audio data type"):
            to_int16(audio)  # pyright: ignore[reportArgumentType, reportCallIssue]
