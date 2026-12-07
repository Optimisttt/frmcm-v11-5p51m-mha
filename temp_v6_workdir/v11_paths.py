"""V11 artifacts on E; reuse the established E-drive runtime cache."""
from v10_paths import WORKSPACE_ROOT, RUNTIME_ROOT, configure_runtime as configure_shared_runtime
from pathlib import Path
import os

EXPERIMENT_ROOT = WORKSPACE_ROOT / "V11_Experiments"
DEFAULT_RUN = EXPERIMENT_ROOT / "runs" / "v11_attention_20261003"
LOG_ROOT = EXPERIMENT_ROOT / "logs"

def resolve_output(path):
    path=Path(path).expanduser().resolve()
    if os.name=="nt" and path.drive.upper()!="E:":
        raise ValueError("V11 output must be on E drive")
    try:path.relative_to(EXPERIMENT_ROOT.resolve())
    except ValueError as exc:raise ValueError("V11 output must stay in V11_Experiments") from exc
    return path

def configure_runtime():
    info=configure_shared_runtime()
    resolve_output(DEFAULT_RUN)
    for path in [EXPERIMENT_ROOT/"runs",LOG_ROOT]:
        path.mkdir(parents=True,exist_ok=True)
    info["v11_experiment_root"]=str(EXPERIMENT_ROOT)
    info["v11_default_run"]=str(DEFAULT_RUN)
    info["note"]="Reuse existing E-drive runtime cache; V11 artifacts/logs in V11_Experiments."
    return info

