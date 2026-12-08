"""Run the SP-MHA or MQA add-on in this V11 5.51M repository."""
import argparse
import importlib
import os
from pathlib import Path
import re
import sys

ADDON = Path(__file__).resolve().parent
ROOT = ADDON.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("sp-mha", "mqa"), required=True)
    parser.add_argument("--task", choices=("preflight", "train", "smoke", "replay"), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--dependency-path", action="append", default=[], type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", args.run):
        parser.error("Use a single alphanumeric run name")
    if args.run.startswith("strict_sionna64_"):
        parser.error("The frozen dataset directory is read-only")

    sys.path[:0] = [str(ADDON / "src"), str(ROOT / "temp_v6_workdir"), str(ROOT)]
    for folder in args.dependency_path:
        sys.path.append(str(folder.resolve(strict=True)))
    if os.name == "nt":
        prefix = Path(sys.prefix)
        paths = [prefix / "bin", prefix / "Library/bin", prefix / "Lib/site-packages/torch/lib"]
        os.environ["PATH"] = os.pathsep.join([str(p) for p in paths if p.is_dir()] + [os.environ.get("PATH", "")])

    from v11_paths import configure_runtime, resolve_output
    configure_runtime()
    import e_workspace_guard as guard
    guard.install()

    architecture = args.architecture.replace("-", "_")
    out = resolve_output(ROOT / "V11_Experiments/runs" / f"{architecture}_{args.run}")
    out.mkdir(parents=True, exist_ok=True)
    if args.task in ("train", "preflight"):
        trainer = importlib.import_module(f"train_v11_frmcm_5p51m_{architecture}")
        sys.argv = [trainer.__file__, "--out", str(out)]
        if args.task == "preflight":
            sys.argv.append("--preflight-only")
        trainer.main()
    else:
        from variant_receiver import run
        run(out, architecture, replay=args.task == "replay")


if __name__ == "__main__":
    main()
