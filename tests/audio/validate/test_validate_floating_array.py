"""Tests for :func:`robotic.audio.validate.validate_floating_array`."""

import numpy as np
import pytest

from robotic.audio.validate import validate_floating_array


class TestTypeValidation:
    """Tests for ``validate_floating_array`` type checks."""

    def test_non_numpy_raises_type_error(self) -> None:
        with pytest.raises(
            TypeError,
            match="signal must be a numpy array",
        ):
            validate_floating_array([0.1, -0.1], "signal")

    def test_integer_dtype_raises_type_error(self) -> None:
        signal = np.array([[1, 2], [3, 4]], dtype=np.int16)

        with pytest.raises(
            TypeError,
            match="signal must have a floating-point data type",
        ):
            validate_floating_array(signal, "signal", allow_dimensions=(2,))


class TestDimensionValidation:
    """Tests for ``validate_floating_array`` dimension checks."""

    def test_passes_with_allowed_dimensions(self) -> None:
        signal = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)

        validate_floating_array(signal, "signal", allow_dimensions=(2,))

    def test_passes_without_dimension_limit(self) -> None:
        signal = np.zeros((1, 2, 3), dtype=np.float32)

        validate_floating_array(signal, "signal")

    def test_disallowed_dimension_raises_value_error(self) -> None:
        signal = np.array([0.1, -0.2], dtype=np.float32)

        with pytest.raises(
            ValueError,
            match=r"signal must have dimensions in \(2,\), got 1",
        ):
            validate_floating_array(signal, "signal", allow_dimensions=(2,))


class TestFiniteAndNanValidation:
    """Tests for ``validate_floating_array`` finite and NaN checks."""

    def test_infinite_raises_value_error(self) -> None:
        signal = np.array([[0.0, np.inf]], dtype=np.float32)

        with pytest.raises(
            ValueError,
            match="signal must be finite, but contains non-finite values",
        ):
            validate_floating_array(signal, "signal")

    def test_nan_raises_value_error(self) -> None:
        signal = np.array([np.nan, 1.0], dtype=np.float32)

        with pytest.raises(
            ValueError,
            match="signal must not contain NaN values",
        ):
            validate_floating_array(signal, "signal", allow_finite=True)

    def test_nan_passes_when_allowed(self) -> None:
        signal = np.array([np.nan, 1.0], dtype=np.float32)

        validate_floating_array(
            signal,
            "signal",
            allow_finite=True,
            allow_nan=True,
        )

    def test_infinite_passes_when_non_finite_allowed(self) -> None:
        signal = np.array([np.inf, -np.inf], dtype=np.float32)

        validate_floating_array(signal, "signal", allow_finite=True)


class TestEmptyArrayValidation:
    """Tests for ``validate_floating_array`` empty array checks."""

    def test_empty_raises_value_error(self) -> None:
        signal = np.array([], dtype=np.float32)

        with pytest.raises(
            ValueError,
            match="signal must not be empty",
        ):
            validate_floating_array(signal, "signal", allow_dimensions=(1,))

    def test_empty_passes_when_allowed(self) -> None:
        signal = np.array([], dtype=np.float32)

        validate_floating_array(
            signal,
            "signal",
            allow_dimensions=(1,),
            allow_empty=True,
        )
