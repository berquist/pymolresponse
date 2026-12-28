"""Tests for functions in pymolresponse.helpers."""

import numpy as np
import pytest

from pymolresponse import helpers


def test_get_isotopic_masses() -> None:
    """Is the mass of the most abundant isotope used?"""
    np.testing.assert_allclose(helpers.get_isotopic_masses([1, 8]), [1.00783, 15.99491], atol=1e-5)


def test_get_isotopic_masses_not_naturally_occurring() -> None:
    """Is there a clear error for an element without a most abundant isotope?"""
    with pytest.raises(ValueError, match="no naturally occurring isotopes"):
        # Technetium
        helpers.get_isotopic_masses([43])


def test_mat_uhf_to_packed_rohf() -> None:
    """Are the alpha and beta contributions to each ROHF pair summed?

    Use the smallest system where the alpha and beta excitations differ, with
    2 alpha electrons and 1 beta electron in 3 orbitals:

    | Orbital | Alpha    | Beta     | ROHF role       |
    | ------- | -------- | -------- | --------------- |
    | 1       | occupied | occupied | doubly occupied |
    | 2       | occupied | virtual  | singly occupied |
    | 3       | virtual  | virtual  | virtual         |

    A pair that isn't an excitation for one of the spins has no contribution
    from that spin:

    | ROHF pair | Alpha                | Beta                     | Sum |
    | --------- | -------------------- | ------------------------ | --- |
    | (1, 2)    | none (2 is occupied) | 10                       | 10  |
    | (1, 3)    | 1                    | 20                       | 21  |
    | (2, 3)    | 2                    | none (2 is not occupied) | 2   |

    The alpha values are units and the beta values are tens, so an incorrect
    sum shows which contribution is wrong.
    """
    # nocc_a, nvirt_a, nocc_b, nvirt_b
    occupations = (2, 1, 1, 2)
    # Rows are occupied and columns are virtual: pairs (1, 3), (2, 3)
    mat_alpha = np.array([[1.0], [2.0]])
    # pairs (1, 2), (1, 3)
    mat_beta = np.array([[10.0, 20.0]])
    indices_display_rohf = [(1, 2), (1, 3), (2, 3)]
    packed = helpers.mat_uhf_to_packed_rohf(mat_alpha, mat_beta, indices_display_rohf, occupations)
    np.testing.assert_allclose(packed, [10.0, 21.0, 2.0])
