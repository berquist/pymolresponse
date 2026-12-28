{
  lib,
  buildPythonPackage,
  fetchFromGitHub,
  setuptools,
  numpy,
  pytestCheckHook,
}:

buildPythonPackage rec {
  pname = "fortran-binary";
  version = "1.0.8";
  pyproject = true;

  src = fetchFromGitHub {
    owner = "vahtras";
    repo = "fortran-binary";
    tag = version;
    hash = "sha256-nH9ItG6JPDXxT67UWTzDFUkJf9LbKHS3O3AS7S5MwbA=";
  };

  build-system = [ setuptools ];

  # Imported, but not declared upstream.
  dependencies = [ numpy ];

  nativeCheckInputs = [ pytestCheckHook ];

  pythonImportsCheck = [ "fortran_binary" ];

  meta = {
    description = "Utility for reading Fortran binary files";
    homepage = "https://github.com/vahtras/fortran-binary";
    license = lib.licenses.gpl3Only;
  };
}
