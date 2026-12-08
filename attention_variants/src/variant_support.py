"""Use the shared checkout assets and verify the training inputs for either variant."""
from pathlib import Path
import shutil

from v11_paths import configure_runtime, WORKSPACE_ROOT

configure_runtime()

import run_strict_part3 as p3

ADDON = WORKSPACE_ROOT / "attention_variants"
CORE = WORKSPACE_ROOT / "temp_v6_workdir"


def prepare_training(out, *, config, model_config, donor, donor_sha, mapping, trainer, variant_sources):
    if p3.sha_file(donor) != donor_sha:
        raise RuntimeError("The original 5.51M donor checkpoint is missing or does not match. Run git lfs pull.")
    dependencies = [Path(trainer), Path(__file__), ADDON / "launch.py"]
    dependencies += [ADDON / "src" / name for name in variant_sources]
    dependencies += [CORE / name for name in (
        "FRMCM.py", "v11_frmcm_5p51m.py", "train_frmcm_small_stage1.py", "train_v11_frmcm_5p51m.py",
        "v11_training_stages.py", "run_strict_part3.py", "fast_neural_backend.py",
        "compact_neural_backend.py", "neural_mimo_detector_v92.py", "neural_mimo_detector_v91.py",
        "neural_mimo_detector.py", "sionna_components.py", "kbest_detector.py", "v10_paths.py", "v11_paths.py",
        "e_workspace_guard.py",
    )]
    dependencies += [p3.SOURCE / name for name in ("phy.py", "pipeline.py", "data_manifest.json")]
    dependencies += [WORKSPACE_ROOT / "nnk/nnk.py", WORKSPACE_ROOT / "nnk/__init__.py"]
    hashes = {str(path): p3.sha_file(path) for path in dependencies}
    protocol = out / "protocol.json"
    if protocol.exists():
        stored = p3.read(protocol)
        if (stored["settings"] != config or stored["model_config"] != model_config or
                stored["source_sha256"] != hashes or stored["initialization"]["sha256"] != donor_sha):
            raise RuntimeError("This run's source, architecture or training configuration changed")
        return stored

    data_manifest = p3.read(p3.SOURCE / "data_manifest.json")["splits"]
    data = {}
    for split in ("train", "validation", "calibration"):
        path = p3.SOURCE / "data" / (split + ".npy")
        expected = data_manifest[split]
        if path.stat().st_size != expected["bytes"] or p3.sha_file(path) != expected["sha256"]:
            raise RuntimeError(f"Unexpected dataset contents: {split}. Run git lfs pull.")
        data[split] = dict(path=str(path), sha256=expected["sha256"], bytes=expected["bytes"])
    record = dict(settings=config, model_config=model_config, source_sha256=hashes, reused_data=data,
                  initialization=dict(path=str(donor), sha256=donor_sha, mapping=mapping),
                  teacher_used=False, test_pool_opened=False,
                  scope="Same original 5.51M warm start, FP32 front adaptation, calibration and Part2/Part3 training")
    snapshots = out / "sources"
    snapshots.mkdir(exist_ok=True)
    for path in dependencies:
        shutil.copyfile(path, snapshots / path.name)
    p3.dump(protocol, record)
    return record
