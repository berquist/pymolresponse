# Adds our packages to every Python package set.  pymolresponse needs cclib and
# Psi4, so it only evaluates in a set that has them, such as NixOS-QChem's
# qchem.python3.pkgs.
{ nixpkgs-pytest-ty, pytest-ty }:
_final: prev: {
  pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
    (pyfinal: _pyprev: {
      blocked-matrix-utils = pyfinal.callPackage ./blocked-matrix-utils.nix { };
      daltools = pyfinal.callPackage ./daltools.nix { };
      fortran-binary = pyfinal.callPackage ./fortran-binary.nix { };
      pymolresponse = pyfinal.callPackage ./pymolresponse.nix { };
      pytest-ty =
        (pyfinal.callPackage "${nixpkgs-pytest-ty}/pkgs/development/python-modules/pytest-ty" { })
        .overridePythonAttrs
          (old: {
            src = pytest-ty;
            # nixpkgs has an older uv-build
            postPatch = ''
              substituteInPlace pyproject.toml \
                --replace-fail "uv_build>=0.14.0,<0.15.0" "uv_build"
            '';
            # It uses the tag of the original source.
            meta = removeAttrs old.meta [ "changelog" ];
          });
    })
  ];
}
