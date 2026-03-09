"""Validation utilities."""

import numpy as np


def validate_floating_array(  # noqa: PLR0913
    value: object,
    name: str,
    *,
    allow_dimensions: tuple[int, ...] | None = None,
    allow_finite: bool = False,
    allow_nan: bool = False,
    allow_empty: bool = False,
) -> None:
    """Validate that the input is a floating-point numpy array.

    Parameters
    ----------
    value : object
        The value to validate.
    name : str
        The name of the value, used in error messages.
    allow_dimensions : tuple[int, ...] | None, optional
        Allowed dimensions of the array. If None, any number of dimensions
        is allowed.
    allow_finite : bool, optional
        Whether to allow non-finite values (inf, -inf). Default is False.
    allow_nan : bool, optional
        Whether to allow NaN values. Default is False.
    allow_empty : bool, optional
        Whether to allow empty arrays. Default is False.

    Raises
    ------
    TypeError
        If the value is not a numpy array or does not have a floating-point
        data type.
    ValueError
        If the array does not have allowed dimensions, contains non-finite
        values when not allowed, contains NaN values when not allowed, or is
        empty when not allowed.
    """
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(value)}")

    array: np.ndarray = value  # pyright: ignore[reportUnknownVariableType]

    if allow_dimensions is not None and array.ndim not in allow_dimensions:
        raise ValueError(
            f"{name} must have dimensions in {allow_dimensions}, "
            f"got {array.ndim}"
        )
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(
            f"{name} must have a floating-point data type, got {array.dtype}"
        )

    if not allow_finite and not np.isfinite(array).all():
        raise ValueError(
            f"{name} must be finite, but contains non-finite values"
        )
    if not allow_nan and np.isnan(array).any():
        raise ValueError(f"{name} must not contain NaN values")
    if not allow_empty and array.size == 0:
        raise ValueError(f"{name} must not be empty")
