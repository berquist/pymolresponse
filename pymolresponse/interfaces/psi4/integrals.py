from typing import TYPE_CHECKING, TypeAlias, overload

import numpy as np

import psi4

from pymolresponse.integrals import JK, IntegralLabel, Integrals


if TYPE_CHECKING:
    from pymolresponse.integrals import PropertyIntegrals


# Use the names of the MintsHelper methods
DIPOLE = IntegralLabel("ao_dipole")
DIPVEL = IntegralLabel("ao_nabla")
ANGMOM_COMMON_GAUGE = IntegralLabel("ao_angular_momentum")
# There is no method for this one
ANGMOM_GIAO = IntegralLabel("angmom_giao")


class IntegralsPsi4(Integrals):
    def __init__(self, wfn_or_mol: psi4.core.Molecule | psi4.core.Wavefunction) -> None:
        super().__init__()

        if isinstance(wfn_or_mol, psi4.core.Molecule):
            wfn = psi4.core.Wavefunction.build(wfn_or_mol, psi4.core.get_global_option("BASIS"))
        elif isinstance(wfn_or_mol, psi4.core.Wavefunction):
            wfn = wfn_or_mol
        else:
            raise TypeError
        self._mints = psi4.core.MintsHelper(wfn)

    def _compute(self, label: IntegralLabel) -> "PropertyIntegrals":
        if label == DIPOLE:
            return np.stack([np.asarray(Mc) for Mc in self._mints.ao_dipole()])
        elif label == DIPVEL:
            return np.stack([np.asarray(Mc) for Mc in self._mints.ao_nabla()])
        elif label == ANGMOM_COMMON_GAUGE:
            return np.stack([np.asarray(Lc) for Lc in self._mints.ao_angular_momentum()])
        elif label == ANGMOM_GIAO:
            return self._compute_angmom_giao()
        else:
            raise RuntimeError

    def _compute_angmom_giao(self) -> "PropertyIntegrals":
        """Compute angular momentum integrals with the origin at the center of each ket function.

        Moving the origin from 0 to R changes r x nabla to (r - R) x nabla.  The
        term to subtract is added here, because Psi4's angular momentum integrals
        are for -(r x nabla).
        """
        basisset = self._mints.basisset()
        geometry = np.asarray(basisset.molecule().geometry())
        centers = geometry[[basisset.function_to_center(i) for i in range(basisset.nbf())]]
        angmom = self._compute(ANGMOM_COMMON_GAUGE)
        nabla = self._compute(DIPVEL)
        # The last axis of nabla is the ket.
        return angmom + np.cross(centers.T[:, np.newaxis, :], nabla, axis=0)


Matrix: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.floating]]


@overload
def compute_jk(
    jk: psi4.core.JK,
    C_left: Matrix,
    C_right: Matrix | list[Matrix] | tuple[Matrix, ...] | None = None,
) -> tuple[Matrix, Matrix]: ...
@overload
def compute_jk(
    jk: psi4.core.JK,
    C_left: list[Matrix] | tuple[Matrix, ...],
    C_right: Matrix | list[Matrix] | tuple[Matrix, ...] | None = None,
) -> tuple[list[Matrix], list[Matrix]]: ...
# Taken from Psi4NumPy's helper_HF.py
def compute_jk(
    jk: psi4.core.JK,
    C_left: Matrix | list[Matrix] | tuple[Matrix, ...],
    C_right: Matrix | list[Matrix] | tuple[Matrix, ...] | None = None,
) -> tuple[Matrix, Matrix] | tuple[list[Matrix], list[Matrix]]:
    """
    A python wrapper for a Psi4 JK object to consume and produce NumPy arrays.

    Computes the following matrices:
    D = C_left C_right.T
    J_pq = (pq|rs) D_rs
    K_pq = (pr|qs) D_rs

    Parameters
    ----------
    jk : psi4.core.JK
        A initialized Psi4 JK object
    C_left : list of array_like or a array_like object
        Orbitals used to compute the JK object with
    C_right : list of array_like (optional, None)
        Optional C_right orbitals, otherwise it is assumed C_right == C_left

    Returns
    -------
    JK : tuple of ndarray
        Returns the J and K objects

    Notes
    -----
    This function uses the Psi4 JK object and will compute the initialized JK type (DF, PK, OUT_OF_CORE, etc)


    Examples
    --------
    ndocc = 5
    nbf = 15

    Cocc = np.random.rand(nbf, ndocc)

    jk = psi4.core.JK.build(wfn.basisset())
    jk.set_memory(int(1.25e8))  # 1GB
    jk.initialize()
    jk.print_header()


    J, K = compute_jk(jk, Cocc)

    J_list, K_list = compute_jk(jk, [Cocc, Cocc])
    """
    # Clear out the matrices
    jk.C_clear()

    # Not isinstance(..., np.ndarray), because anything array-like is allowed.
    list_input = isinstance(C_left, (list, tuple))
    Cs_left = C_left if list_input else [C_left]

    for c in Cs_left:
        mat = psi4.core.Matrix.from_array(c)
        jk.C_left_add(mat)

    # Do we have C_right?
    if C_right is not None:
        Cs_right = C_right if isinstance(C_right, (list, tuple)) else [C_right]

        if len(Cs_left) != len(Cs_right):
            msg = "JK: length of left and right matrices is not equal"
            raise ValueError(msg)

        for c in Cs_right:
            mat = psi4.core.Matrix.from_array(c)
            jk.C_right_add(mat)

    # Compute the JK
    jk.compute()

    # Unpack
    J = []
    K = []
    for n in range(len(Cs_left)):
        J.append(np.array(jk.J()[n]))
        K.append(np.array(jk.K()[n]))

    jk.C_clear()

    # Duck type the return
    if list_input:
        return (J, K)
    else:
        return (J[0], K[0])


class JKPsi4(JK):
    def __init__(self, wfn) -> None:
        super().__init__()

        self._jk = psi4.core.JK.build(wfn.basisset())
        self._jk.initialize()

    def compute_from_density(
        self, D: np.ndarray
    ) -> tuple[
        np.ndarray[tuple[int, int], np.dtype[np.floating]],
        np.ndarray[tuple[int, int], np.dtype[np.floating]],
    ]:
        raise NotImplementedError

    def compute_from_mocoeffs(
        self,
        C_left: np.ndarray[tuple[int, int], np.dtype[np.floating]],
        C_right: np.ndarray[tuple[int, int], np.dtype[np.floating]] | None = None,
    ) -> tuple[
        np.ndarray[tuple[int, int], np.dtype[np.floating]],
        np.ndarray[tuple[int, int], np.dtype[np.floating]],
    ]:
        # TODO is would be good to understand why this doesn't work.
        #
        # self._jk.finalize()
        # self._jk.initialize()
        # self._jk.C_clear()
        # self._jk.C_left_add(psi4.core.Matrix.from_array(C_left))
        # if C_right is not None:
        #     if len(C_left) != len(C_right):
        #         raise ValueError(
        #             "JK: length of left and right MO coefficient matrices is not equal"
        #         )
        #     self._jk.C_right_add(psi4.core.Matrix.from_array(C_right))
        # self._jk.compute()
        # self._jk.C_clear()
        # return self._jk.J()[0].np, self._jk.K()[0].np
        return compute_jk(self._jk, C_left, C_right)
