{
  lib,
  buildPythonPackage,

  # build-system
  setuptools,
  versioningit,

  # dependencies
  cclib,
  numpy,
  periodictable,
  pint,
  scipy,

  # optional-dependencies
  build,
  daltools,
  numpydoc,
  psi4,
  pyscf,
  pytest,
  pytest-cov,
  pytest-ruff,
  pytest-ty,
  ruff,
  sphinx,
  sphinx-rtd-theme,
  twine,
  ty,

  # tests
  pytestCheckHook,
}:

buildPythonPackage (finalAttrs: {
  pname = "pymolresponse";
  # versioningit needs the Git history, which is not available in a Nix build.
  # Update this after a new tag.
  version = "0.3.2+unstable";
  pyproject = true;

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../LICENSE
      ../MANIFEST.in
      ../README.md
      ../pymolresponse
      ../pyproject.toml
      ../tools
    ];
  };

  # Without a Git repository, versioningit reads the version from PKG-INFO, as
  # it does for an sdist, but then it does not write _version.py.
  postPatch = ''
    printf 'Metadata-Version: 2.4\nName: %s\nVersion: %s\n' \
      '${finalAttrs.pname}' '${finalAttrs.version}' > PKG-INFO
    echo '__version__ = "${finalAttrs.version}"' > pymolresponse/_version.py
  '';

  build-system = [
    setuptools
    versioningit
  ];

  dependencies = [
    cclib
    numpy
    periodictable
    pint
    scipy
  ];

  optional-dependencies = {
    dev = [
      build
      twine
    ]
    ++ finalAttrs.passthru.optional-dependencies.docs
    ++ finalAttrs.passthru.optional-dependencies.test;
    docs = [
      numpydoc
      sphinx
      sphinx-rtd-theme
    ];
    test = [
      daltools
      psi4
      pyscf
      pytest
      pytest-cov
      pytest-ruff
      pytest-ty
      ruff
      ty
    ];
  };

  nativeCheckInputs = [ pytestCheckHook ] ++ finalAttrs.passthru.optional-dependencies.test;

  pythonImportsCheck = [ "pymolresponse" ];

  meta = {
    description = "Molecular frequency-dependent response properties for arbitrary operators";
    homepage = "https://github.com/berquist/pymolresponse";
    license = lib.licenses.bsd3;
  };
})
