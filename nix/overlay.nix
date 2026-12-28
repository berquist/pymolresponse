# Adds our packages to every Python package set.  pymolresponse needs cclib and
# Psi4, so it only evaluates in a set that has them, such as NixOS-QChem's
# qchem.python3.pkgs.
{ nixpkgs-pytest-ty }:
_final: prev: {
  pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
    (pyfinal: _pyprev: {
      blocked-matrix-utils = pyfinal.callPackage ./blocked-matrix-utils.nix { };
      daltools = pyfinal.callPackage ./daltools.nix { };
      fortran-binary = pyfinal.callPackage ./fortran-binary.nix { };
      pymolresponse = pyfinal.callPackage ./pymolresponse.nix { };
      pytest-ty =
        pyfinal.callPackage "${nixpkgs-pytest-ty}/pkgs/development/python-modules/pytest-ty"
          { };
    })
  ];
}
