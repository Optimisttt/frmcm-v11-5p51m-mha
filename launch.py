"""Launch checkout-local V11 5.51M training, smoke verification or final replay."""
import argparse
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "temp_v6_workdir"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("train", "preflight", "smoke", "replay"), required=True)
    parser.add_argument("--run", default="github_reproduction")
    parser.add_argument("--dependency-path", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", args.run):
        parser.error("Use a single alphanumeric run name")
    if args.run.startswith("strict_sionna64_"):
        parser.error("The frozen dataset directory is read-only")
    for path in args.dependency_path:
        sys.path.append(str(path.resolve(strict=True)))
    for folder in (Path(sys.prefix) / "bin", Path(sys.prefix) / "Library/bin",
                   Path(sys.prefix) / "Lib/site-packages/torch/lib"):
        if os.name == "nt" and folder.is_dir():
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
    from v11_paths import configure_runtime, resolve_output
    configure_runtime()
    import e_workspace_guard as guard
    guard.install()
    output = resolve_output(ROOT / "V11_Experiments/runs" / args.run)
    output.mkdir(parents=True, exist_ok=True)
    if args.task in ("train", "preflight"):
        import train_v11_frmcm_5p51m as trainer
        sys.argv = [str(PROJECT / "train_v11_frmcm_5p51m.py"), "--out", str(output), "--phase", args.task]
        trainer.main()
    else:
        import receiver
        receiver.run(output, replay=args.task == "replay")


if __name__ == "__main__":
    main()
