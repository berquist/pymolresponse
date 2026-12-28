"""Tests for functions in pymolresponse.utils."""

import numpy as np
import pytest

from pymolresponse import utils


def test_splitter_default() -> None:
    """Does the splitter remove empty fields by default properly?"""
    fixed_splitter = utils.Splitter((4, 3, 5, 6, 10, 10, 10, 10, 10, 10))
    line_full = "  60  H 10  s        0.14639   0.00000   0.00000  -0.00000  -0.00000   0.00000"
    line_truncated = "   1  C 1   s       -0.00000  -0.00000   0.00000"
    ref_full = [
        "60",
        "H",
        "10",
        "s",
        "0.14639",
        "0.00000",
        "0.00000",
        "-0.00000",
        "-0.00000",
        "0.00000",
    ]
    ref_truncated = ["1", "C", "1", "s", "-0.00000", "-0.00000", "0.00000"]
    tokens_full = fixed_splitter.split(line_full)
    tokens_truncated = fixed_splitter.split(line_truncated)
    assert ref_full == tokens_full
    assert ref_truncated == tokens_truncated


def test_splitter_no_truncation() -> None:
    """Does the splitter return even the empty fields when asked?"""
    fixed_splitter = utils.Splitter((4, 3, 5, 6, 10, 10, 10, 10, 10, 10))
    line = "   1  C 1   s       -0.00000  -0.00000   0.00000"
    ref_not_truncated = ["1", "C", "1", "s", "-0.00000", "-0.00000", "0.00000", "", "", ""]
    tokens_not_truncated = fixed_splitter.split(line, truncate=False)
    assert ref_not_truncated == tokens_not_truncated


@pytest.mark.parametrize("dtype", [int, float, complex])
def test_flip_triangle_sign(dtype: type) -> None:
    """Does flipping the sign work for all kinds of numbers?"""
    mat = np.array([[1, 2], [3, 4]], dtype=dtype)
    lower = np.array([[-1, 2], [-3, -4]], dtype=dtype)
    upper = np.array([[-1, -2], [3, -4]], dtype=dtype)
    if dtype is complex:
        # Are the real and imaginary parts both flipped?
        mat, lower, upper = (m * (1 + 2j) for m in (mat, lower, upper))
    for triangle, ref in (("lower", lower), ("upper", upper)):
        res = utils.flip_triangle_sign(mat, triangle)
        # The dtype shouldn't change.
        assert res.dtype == mat.dtype
        np.testing.assert_array_equal(res, ref)
