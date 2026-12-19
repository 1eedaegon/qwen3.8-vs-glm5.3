{
  description = "Thor benchmark tooling; host NVIDIA driver stays untouched";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/b40629efe5d6ec48dd1efba650c797ddbd39ace0";
  outputs = { self, nixpkgs }:
    let
      system = "aarch64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      python = pkgs.python3.withPackages (p: [ p.httpx p.huggingface-hub p.tokenizers p.pytest p.pytest-cov p.matplotlib ]);
      source = pkgs.lib.cleanSourceWith {
        src = ./.;
        filter = path: type: !(builtins.elem (baseNameOf path)
          [ ".venv" "runs" "__pycache__" ".pytest_cache" ".coverage" ".git" "result" "thorbench.egg-info" "scripts" ]);
      };
      launcher = module: pkgs.writeShellApplication {
        name = "thorbench-${module}";
        runtimeInputs = [ python pkgs.docker-client pkgs.git pkgs.cacert ];
        text = ''
          export PYTHONPATH=${source}
          export SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt
          exec ${python}/bin/python -m thorbench.${module} "$@"
        '';
      };
    in {
      packages.${system}.default = launcher "oneshot";
      apps.${system} = rec {
        oneshot = { type = "app"; program = "${launcher "oneshot"}/bin/thorbench-oneshot"; };
        campaign = { type = "app"; program = "${launcher "campaign"}/bin/thorbench-campaign"; };
        default = oneshot;
      };
      devShells.${system}.default = pkgs.mkShell {
        packages = [ python pkgs.docker-client pkgs.git ];
        shellHook = ''export PYTHONPATH="$PWD"'';
      };
      checks.${system}.unit = pkgs.runCommand "thorbench-tests" { nativeBuildInputs = [ python ]; } ''
        cp -r ${source} project
        chmod -R u+w project
        # The CPU-clock tests import this driver; keep all other run artifacts excluded.
        mkdir -p project/runs/round3-20261107/cpu-clock-experiment
        cp ${./runs/round3-20261107/cpu-clock-experiment/run.py} project/runs/round3-20261107/cpu-clock-experiment/run.py
        cd project
        export HOME="$TMPDIR/home"
        mkdir -p "$HOME"
        python -m pytest --cov=thorbench --cov-report=term-missing
        touch "$out"
      '';
    };
}
