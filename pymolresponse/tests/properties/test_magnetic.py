"""Tests for magnetic property calculations."""

import numpy as np
import pytest

import psi4
import pyscf

from pymolresponse import cphf, solvers, utils
from pymolresponse.core import Hamiltonian, Program, Spin
from pymolresponse.interfaces.psi4 import molecules as molecules_psi4
from pymolresponse.interfaces.psi4.utils import (
    mocoeffs_from_psi4wfn,
    moenergies_from_psi4wfn,
    occupations_from_psi4wfn,
)
from pymolresponse.interfaces.pyscf import molecules
from pymolresponse.interfaces.pyscf.utils import occupations_from_pyscf_mol
from pymolresponse.properties import magnetic


# These were generated using DALTON.
ref_magnetizability_rhf = np.array(
    [
        [9.491770490066, -0.000297478459, -2.237615614426],
        [-0.000297478459, 51.486607258336, 0.010790985557],
        [-2.237615614426, 0.010790985557, 11.943759880337],
    ]
)

ref_magnetizability_rohf = np.array(
    [
        [10.730460126094, -0.031625404934, -2.412066190731],
        [-0.031625404934, 50.874378111410, -0.064676119234],
        [-2.412066190731, -0.064676119234, 13.770943967357],
    ]
)


def test_magnetizability_rhf() -> None:
    mol = molecules.molecule_glycine_sto3g()
    mol.build()

    mf = pyscf.scf.RHF(mol)
    mf.scf()

    C = utils.fix_mocoeffs_shape(mf.mo_coeff)
    E = utils.fix_moenergies_shape(mf.mo_energy)
    occupations = occupations_from_pyscf_mol(mol, C)

    calculator_common = magnetic.Magnetizability(
        Program.PySCF, mol, cphf.CPHF(solvers.ExactInv(C, E, occupations))
    )
    calculator_common.form_operators()
    calculator_common.run(hamiltonian=Hamiltonian.RPA, spin=Spin.singlet)
    calculator_common.form_results()
    ref_eigvals, _ref_iso, _ = utils.tensor_printer(ref_magnetizability_rhf)
    res_eigvals, _res_iso, _ = utils.tensor_printer(calculator_common.magnetizability)
    thresh_eigval = 1.0e-3
    for i in range(3):
        assert abs(ref_eigvals[i] - res_eigvals[i]) < thresh_eigval

    # TODO it isn't so simple; there are actually many more terms
    # present when using London orbitals.
    # calculator_giao = magnetic.Magnetizability(mol, C, E, occupations, hamiltonian='rpa', spin='singlet', use_giao=True)
    # calculator_giao.form_operators()
    # calculator_giao.run()
    # calculator_giao.form_results()


def test_magnetizability_uhf() -> None:
    mol = molecules.molecule_glycine_sto3g()
    mol.charge = 1
    mol.spin = 1
    mol.build()

    mf = pyscf.scf.uhf.UHF(mol)
    mf.scf()

    assert isinstance(mf.mo_coeff, np.ndarray)
    assert isinstance(mf.mo_energy, np.ndarray)
    C = utils.fix_mocoeffs_shape(mf.mo_coeff)
    E = utils.fix_moenergies_shape(mf.mo_energy)
    occupations = occupations_from_pyscf_mol(mol, C)

    calculator_common = magnetic.Magnetizability(
        Program.PySCF, mol, cphf.CPHF(solvers.ExactInv(C, E, occupations))
    )
    calculator_common.form_operators()
    calculator_common.run(hamiltonian=Hamiltonian.RPA, spin=Spin.singlet)
    calculator_common.form_results()
    ref_eigvals, _ref_iso, _ = utils.tensor_printer(ref_magnetizability_rohf)
    res_eigvals, _res_iso, _ = utils.tensor_printer(calculator_common.magnetizability)
    thresh_eigval = 1.0e-1
    for i in range(3):
        assert abs(ref_eigvals[i] - res_eigvals[i]) < thresh_eigval


# These were generated with this program.
ref_electronicgtensor_tiny = np.array(
    [[1.15894158e-05, 0.0, 0.0], [0.0, 1.15894158e-05, 0.0], [0.0, 0.0, 0.0]]
)
ref_electronicgtensor_small = np.array(
    [
        [2.68449088e-03, -7.88488679e-04, -1.71222252e-04],
        [-6.68698723e-04, 2.61494786e-03, -4.68601905e-05],
        [-1.67939714e-04, 1.02402038e-05, 4.19142287e-03],
    ]
)
ref_electronicgtensor_large = np.array(
    [
        [0.30798458, -0.07215188, 0.07146523],
        [-0.07215626, 0.82904402, -0.52638538],
        [0.07145804, -0.5263783, 0.82010589],
    ]
)


def test_electronicgtensor_tiny() -> None:
    mol = molecules.molecule_lih_cation_sto3g()
    mol.build()

    mf = pyscf.scf.uhf.UHF(mol)
    mf.scf()

    assert isinstance(mf.mo_coeff, np.ndarray)
    assert isinstance(mf.mo_energy, np.ndarray)
    C = utils.fix_mocoeffs_shape(mf.mo_coeff)
    E = utils.fix_moenergies_shape(mf.mo_energy)
    occupations = occupations_from_pyscf_mol(mol, C)

    gtensor_calculator = magnetic.ElectronicGTensor(
        Program.PySCF, mol, cphf.CPHF(solvers.ExactInv(C, E, occupations))
    )
    gtensor_calculator.form_operators()
    gtensor_calculator.run(hamiltonian=Hamiltonian.RPA, spin=Spin.singlet)
    gtensor_calculator.form_results()

    print(ref_electronicgtensor_tiny)
    print(gtensor_calculator.g_oz_soc_1)

    assert np.all(
        np.equal(
            np.sign(ref_electronicgtensor_tiny),
            np.sign(utils.screen(gtensor_calculator.g_oz_soc_1)),
        )
    )


def test_electronicgtensor_small() -> None:
    mol = molecules.molecule_bc2h4_neutral_radical_sto3g()
    mol.build()

    mf = pyscf.scf.uhf.UHF(mol)
    mf.scf()

    assert isinstance(mf.mo_coeff, np.ndarray)
    assert isinstance(mf.mo_energy, np.ndarray)
    C = utils.fix_mocoeffs_shape(mf.mo_coeff)
    E = utils.fix_moenergies_shape(mf.mo_energy)
    occupations = occupations_from_pyscf_mol(mol, C)

    gtensor_calculator = magnetic.ElectronicGTensor(
        Program.PySCF, mol, cphf.CPHF(solvers.ExactInv(C, E, occupations))
    )
    gtensor_calculator.form_operators()
    gtensor_calculator.run(hamiltonian=Hamiltonian.RPA, spin=Spin.singlet)
    gtensor_calculator.form_results()

    print(ref_electronicgtensor_small)
    print(gtensor_calculator.g_oz_soc_1)

    assert np.all(
        np.equal(np.sign(ref_electronicgtensor_small), np.sign(gtensor_calculator.g_oz_soc_1))
    )


# def test_electronicgtensor_large() -> None:

#     mol = molecules.molecule_0w4a_dication_321g()
#     mol.build()

#     mf = pyscf.scf.uhf.UHF(mol)
#     mf.scf()

#     assert isinstance(mf.mo_coeff, np.ndarray)
#     assert isinstance(mf.mo_energy, np.ndarray)
#     C = utils.fix_mocoeffs_shape(mf.mo_coeff)
#     E = utils.fix_moenergies_shape(mf.mo_energy)
#     occupations = occupations_from_pyscf_mol(mol, C)

#     gtensor_calculator = magnetic.ElectronicGTensor(mol, C, E, occupations, hamiltonian='rpa', spin='singlet')
#     gtensor_calculator.form_operators()
#     gtensor_calculator.run()
#     gtensor_calculator.form_results()

#     print(ref_electronicgtensor_large)
#     print(gtensor_calculator.g_oz_soc_1)

#     assert np.all(np.equal(np.sign(ref_electronicgtensor_large),
#                            np.sign(gtensor_calculator.g_oz_soc_1)))

#     return


@pytest.mark.parametrize("use_giao", [False, True], ids=["common_gauge", "giao"])
def test_magnetizability_psi4_matches_pyscf(use_giao: bool) -> None:
    """Test that Psi4 and PySCF integrals give the same magnetizability.

    With GIAOs, this is only the part that comes from the angular momentum
    integrals.
    """
    # This has no symmetry, so no part of the tensor is zero.
    mol_psi4 = molecules_psi4.molecule_glycine_sto3g()
    psi4.set_options({"scf_type": "pk", "e_convergence": 1e-11, "d_convergence": 1e-11})
    _, wfn = psi4.energy("hf", return_wfn=True, molecule=mol_psi4)
    C_psi4 = mocoeffs_from_psi4wfn(wfn)
    E_psi4 = moenergies_from_psi4wfn(wfn)
    occupations_psi4 = occupations_from_psi4wfn(wfn)
    calculator_psi4 = magnetic.Magnetizability(
        Program.Psi4,
        mol_psi4,
        cphf.CPHF(
            solvers.ExactInv(
                C_psi4,
                E_psi4,
                occupations_psi4,
            )
        ),
        use_giao=use_giao,
    )

    mol_pyscf = molecules.molecule_glycine_sto3g()
    mol_pyscf.build()
    # Psi4 moves the center of mass to the origin, and the common gauge result
    # depends on the position.
    mol_pyscf.set_geom_(np.asarray(mol_psi4.geometry()), unit="Bohr")
    mf = pyscf.scf.RHF(mol_pyscf)
    mf.conv_tol = 1e-13
    mf.kernel()
    C_pyscf = utils.fix_mocoeffs_shape(mf.mo_coeff)
    E_pyscf = utils.fix_moenergies_shape(mf.mo_energy)
    occupations_pyscf = occupations_from_pyscf_mol(mol_pyscf, C_pyscf)
    calculator_pyscf = magnetic.Magnetizability(
        Program.PySCF,
        mol_pyscf,
        cphf.CPHF(
            solvers.ExactInv(
                C_pyscf,
                E_pyscf,
                occupations_pyscf,
            )
        ),
        use_giao=use_giao,
    )

    for calculator in (calculator_psi4, calculator_pyscf):
        calculator.form_operators()
        calculator.run(hamiltonian=Hamiltonian.RPA, spin=Spin.singlet)
        calculator.form_results()

    np.testing.assert_allclose(
        calculator_psi4.magnetizability, calculator_pyscf.magnetizability, rtol=0.0, atol=1.0e-6
    )
