{
  lib,
  buildPythonPackage,
  fetchFromGitHub,
  setuptools,
  numpy,
  scipy,
  hypothesis,
  pytestCheckHook,
}:

buildPythonPackage {
  pname = "blocked-matrix-utils";
  # Do not update to 1.1: it drops the `&` operator that daltools 1.1.8 uses.
  version = "1.0.9";
  pyproject = true;

  # The release has no tag.  This commit only changes tests after it, so that
  # they run with a current pytest.
  src = fetchFromGitHub {
    owner = "vahtras";
    repo = "util";
    rev = "b506fc2814c797b02ec1c6d3020f733ba0389780";
    hash = "sha256-On2ONxYWRGFnKDJJZ+d24ycqXy9WaBagWi7zjJ4y5lM=";
  };

  build-system = [ setuptools ];

  dependencies = [
    numpy
    scipy
  ];

  nativeCheckInputs = [
    hypothesis
    pytestCheckHook
  ];

  disabledTests = [
    # AttributeError: 'numpy.ndarray' object has no attribute 'order'
    "test_blocked_ravel"
    "test_mul_triangluar"
    "test_rephase_copy"
    "test_tranpose_diagonal_block"
    "test_tranpose_offdiagonal_block"
    "test_unblock"
    "test_unpack_as"
    # expects the repr of NumPy 1 scalars
    "test_str4"
  ];

  pythonImportsCheck = [ "util" ];

  meta = {
    description = "NumPy wrappers for blocked matrices";
    homepage = "https://github.com/vahtras/util";
    license = lib.licenses.mit;
  };
}
