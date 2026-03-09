"""Tests for :func:`robotic.audio.cast.to_float32`."""

from typing import Any

import numpy as np
import pytest

from robotic.audio.cast import to_float32


class TestWithFloatingInput:
    """Tests for ``to_float32`` with floating-point input."""

    def test_casts_to_float32(self) -> None:
        audio = np.array([[0.1, -0.25], [0.5, -1.0]], dtype=np.float64)

        result = to_float32(audio)

        assert result.dtype == np.float32
        np.testing.assert_allclose(result, audio.astype(np.float32))


class TestWithSignedIntegerInput:
    """Tests for ``to_float32`` with signed integer input."""

    @pytest.mark.parametrize(
        ("dtype", "bits"),
        [
            (np.int8, 8),
            (np.int16, 16),
            (np.int32, 32),
            (np.int64, 64),
        ],
    )
    def test_boundaries_are_scaled_into_float32(
        self,
        dtype: type[np.signedinteger[Any]],
        bits: int,
    ) -> None:
        scale = 1 << (bits - 1)
        min_value = -scale
        max_value = scale - 1
        audio = np.array([min_value, -1, 0, 1, max_value], dtype=dtype)

        result = to_float32(audio)

        expected = np.array(
            [-1.0, -1.0 / scale, 0.0, 1.0 / scale, max_value / scale],
            dtype=np.float32,
        )
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, expected)

    def test_2d_input_preserves_shape(self) -> None:
        audio = np.array(
            [[-32768, -1, 0], [1, 16384, 32767]],
            dtype=np.int16,
        )

        result = to_float32(audio)

        expected = np.array(
            [
                [-1.0, -1.0 / 32768.0, 0.0],
                [1.0 / 32768.0, 0.5, 32767.0 / 32768.0],
            ],
            dtype=np.float32,
        )
        assert result.shape == audio.shape
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, expected)


class TestWithInvalidInput:
    """Tests for ``to_float32`` with unsupported input types."""

    @pytest.mark.parametrize(
        "dtype",
        [np.uint8, np.uint16, np.uint32, np.uint64],
    )
    def test_unsigned_integer_raises_value_error(
        self,
        dtype: type[np.unsignedinteger[Any]],
    ) -> None:
        audio = np.array([0, 1], dtype=dtype)

        with pytest.raises(
            ValueError,
            match="Unsupported unsigned integer audio data type",
        ):
            to_float32(audio)

    @pytest.mark.parametrize("dtype", [np.bool_, np.complex64])
    def test_unsupported_dtype_raises_value_error(
        self,
        dtype: type[np.generic],
    ) -> None:
        audio = np.array([0, 1], dtype=dtype)

        with pytest.raises(ValueError, match="Unsupported audio data type"):
            to_float32(audio)  # pyright: ignore[reportCallIssue, reportArgumentType]
