"""Tests for functions in pymolresponse.integrals."""

import numpy as np

import pyscf

from pymolresponse.data import REFDIR
from pymolresponse.integrals import parse_aoproper


def test_parse_aoproper() -> None:
    """Do integrals parsed from DALTON match those calculated with PySCF?"""
    aoproper = REFDIR / "r_lih_hf_sto-3g" / "dalton_response_rpa_singlet" / "AOPROPER"
    parsed = parse_aoproper(str(aoproper))

    mol = pyscf.gto.M(atom="Li 0 0 0; H 0 0 1.5949", basis="sto-3g", verbose=0)
    overlap = mol.intor("int1e_ovlp")
    dipole_z = mol.intor("int1e_r")[2]

    assert parsed["OVERLAP"]["shape"] == "SYMMETRI"
    assert parsed["OVERLAP"]["nbasis"] == mol.nao
    np.testing.assert_allclose(parsed["OVERLAP"]["integrals"], overlap, atol=1.0e-6)
    np.testing.assert_allclose(parsed["ZDIPLEN"]["integrals"], dipole_z, atol=1.0e-6)

    velocity_z = parsed["ZDIPVEL"]["integrals"]
    assert parsed["ZDIPVEL"]["shape"] == "ANTISYMM"
    np.testing.assert_allclose(velocity_z, -velocity_z.T, atol=1.0e-14)
    np.testing.assert_allclose(abs(velocity_z), abs(mol.intor("int1e_ipovlp")[2]), atol=1.0e-6)
