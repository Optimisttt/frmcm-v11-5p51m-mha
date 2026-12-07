"""Process-local E-drive routing for V10 artifacts, temporary files and caches."""
import json
import os
import sys
import tempfile
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_ROOT = WORKSPACE_ROOT / "V10_Experiments"
DEFAULT_RUN = EXPERIMENT_ROOT / "runs" / "v10_pilot_20261002"
RUNTIME_ROOT = EXPERIMENT_ROOT / "runtime"

CACHE_PATHS = {
    "MPLCONFIGDIR": RUNTIME_ROOT / "cache" / "matplotlib",
    "TORCH_HOME": RUNTIME_ROOT / "cache" / "torch",
    "TORCH_EXTENSIONS_DIR": RUNTIME_ROOT / "cache" / "torch_extensions",
    "TORCHINDUCTOR_CACHE_DIR": RUNTIME_ROOT / "cache" / "torchinductor",
    "TRITON_CACHE_DIR": RUNTIME_ROOT / "cache" / "triton",
    "CUDA_CACHE_PATH": RUNTIME_ROOT / "cache" / "cuda",
    "HF_HOME": RUNTIME_ROOT / "cache" / "huggingface",
    "HF_HUB_CACHE": RUNTIME_ROOT / "cache" / "huggingface" / "hub",
    "HF_DATASETS_CACHE": RUNTIME_ROOT / "cache" / "huggingface" / "datasets",
    "XDG_CACHE_HOME": RUNTIME_ROOT / "cache" / "xdg",
    "XDG_CONFIG_HOME": RUNTIME_ROOT / "config" / "xdg",
    "XDG_DATA_HOME": RUNTIME_ROOT / "data" / "xdg",
    "TFHUB_CACHE_DIR": RUNTIME_ROOT / "cache" / "tfhub",
    "KERAS_HOME": RUNTIME_ROOT / "cache" / "keras",
    "NUMBA_CACHE_DIR": RUNTIME_ROOT / "cache" / "numba",
    "PIP_CACHE_DIR": RUNTIME_ROOT / "cache" / "pip",
    "PYTHONPYCACHEPREFIX": RUNTIME_ROOT / "cache" / "pycache",
}

def resolve_output(path):
    """Reject outputs outside the dedicated E-drive experiment directory."""
    path = Path(path).expanduser().resolve()
    root = EXPERIMENT_ROOT.resolve()
    if os.name == "nt" and path.drive.upper() != "E:":
        raise ValueError("V10 outputs must be on E drive")
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("V10 outputs must stay inside V10_Experiments") from exc
    return path

def configure_runtime():
    if os.name == "nt" and WORKSPACE_ROOT.drive.upper() != "E:":
        raise RuntimeError("This workspace's experiment storage must stay on E drive")
    resolve_output(RUNTIME_ROOT)
    tmp = RUNTIME_ROOT / "tmp"
    for path in [tmp, RUNTIME_ROOT / "logs", EXPERIMENT_ROOT / "runs", *CACHE_PATHS.values()]:
        resolve_output(path)
        path.mkdir(parents=True, exist_ok=True)
    for key in ("TEMP", "TMP", "TMPDIR"):
        os.environ[key] = str(tmp)
    tempfile.tempdir = str(tmp)  # Also resets an already-cached tempfile location.
    for key, path in CACHE_PATHS.items():
        os.environ[key] = str(path)
    sys.pycache_prefix = str(CACHE_PATHS["PYTHONPYCACHEPREFIX"])
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    return {"experiment_root": str(EXPERIMENT_ROOT), "default_run": str(DEFAULT_RUN),
            "temp_directory": tempfile.gettempdir(),
            "cache_paths": {key: str(path) for key, path in CACHE_PATHS.items()}}

def check_routing():
    result = configure_runtime()
    with tempfile.NamedTemporaryFile(prefix="v10_routing_", delete=True) as probe:
        resolve_output(probe.name)
        result["temporary_file_probe_on_e"] = True
    for forbidden in (WORKSPACE_ROOT / "outside_v10_output", Path("C:/v10_output_should_not_exist")):
        try:
            resolve_output(forbidden)
        except ValueError:
            continue
        raise AssertionError("Output guard accepted a forbidden path")
    result["outside_output_paths_rejected"] = True
    import torch
    import matplotlib
    resolve_output(torch.hub.get_dir())
    resolve_output(matplotlib.get_configdir())
    resolve_output(matplotlib.get_cachedir())
    result["torch_hub_directory"] = torch.hub.get_dir()
    result["matplotlib_config_directory"] = matplotlib.get_configdir()
    result["matplotlib_cache_directory"] = matplotlib.get_cachedir()
    result["python_bytecode_directory"] = sys.pycache_prefix
    result["torch_version"] = str(torch.__version__)
    (RUNTIME_ROOT / "routing_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    check_routing()

