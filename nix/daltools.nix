{
  lib,
  buildPythonPackage,
  fetchFromGitHub,
  setuptools,
  blocked-matrix-utils,
  fortran-binary,
  numpy,
  pytestCheckHook,
}:

buildPythonPackage {
  pname = "daltools";
  version = "1.1.8";
  pyproject = true;

  # The 1.1.8 release has no tag.  This is the commit that sets the version.
  src = fetchFromGitHub {
    owner = "vahtras";
    repo = "daltools";
    rev = "cb674b9fdb109c67d8ade78524f036b099fc0ef8";
    hash = "sha256-9O05n9eWm3f6yc6tnpxGw2atGm1GBeyWOSHZ3U25bE4=";
  };

  build-system = [ setuptools ];

  dependencies = [
    blocked-matrix-utils
    fortran-binary
    numpy
  ];

  nativeCheckInputs = [ pytestCheckHook ];

  pythonImportsCheck = [ "daltools" ];

  meta = {
    description = "Utilities for extracting data from Dalton quantum chemistry calculations";
    homepage = "https://github.com/vahtras/daltools";
    license = lib.licenses.gpl3Only;
  };
}
