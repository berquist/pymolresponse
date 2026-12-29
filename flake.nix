{
  description = "Molecular frequency-dependent response properties for arbitrary operators";

  inputs = {
    nixos-qchem.url = "github:Nix-QChem/NixOS-QChem";
    # So the NixOS-QChem binary cache can be used
    nixpkgs.follows = "nixos-qchem/nixpkgs";
    nixpkgs-pytest-ty = {
      url = "github:berquist/nixpkgs/pytest-ty";
      flake = false;
    };
    # Until failures without a traceback are in a release
    pytest-ty = {
      url = "github:berquist/pytest-ty/reduce-traceback";
      flake = false;
    };
    systems.url = "github:nix-systems/default";
    flake-utils = {
      url = "github:numtide/flake-utils";
      inputs.systems.follows = "systems";
    };
  };

  nixConfig = {
    extra-substituters = [ "https://nix-qchem.cachix.org" ];
    extra-trusted-public-keys = [
      "nix-qchem.cachix.org-1:ZjRh1PosWRj7qf3eukj4IxjhyXx6ZwJbXvvFk3o3Eos="
    ];
  };

  outputs =
    {
      self,
      nixpkgs,
      nixpkgs-pytest-ty,
      pytest-ty,
      nixos-qchem,
      flake-utils,
      ...
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [
            nixos-qchem.overlays.qchem
            self.overlays.default
          ];
        };
        inherit (pkgs.qchem) python3;
        inherit (python3.pkgs) pymolresponse;
        # NixOS-QChem supports only x86_64-linux.  This must not use `pkgs.lib`:
        # `pkgs` needs `self`, so that is an infinite recursion.
        ifQchem = nixpkgs.lib.optionalAttrs (system == "x86_64-linux");
      in
      {
        packages = ifQchem {
          default = pymolresponse;
          inherit pymolresponse;
          inherit (python3.pkgs) daltools pytest-ty;
        };

        checks = ifQchem { inherit pymolresponse; };

        devShells = {
          # Minimal for direnv
          default = pkgs.mkShell {
            packages = with pkgs; [
              pixi
              prek
              ty
              ruff
            ];
          };
        }
        // ifQchem {
          # Everything
          python = pkgs.mkShell {
            packages = [
              (python3.withPackages (
                _:
                pymolresponse.build-system ++ pymolresponse.dependencies ++ pymolresponse.optional-dependencies.dev
              ))
              pkgs.graphviz
              pkgs.just
              pkgs.prek
              pkgs.ty
            ];
            # The package can't be imported without this generated file.
            shellHook = ''
              if [[ -f pyproject.toml && ! -f pymolresponse/_version.py ]]; then
                python -m versioningit --write
              fi
            '';
          };
        };
      }
    )
    // {
      overlays.default = import ./nix/overlay.nix { inherit nixpkgs-pytest-ty pytest-ty; };
    };
}
