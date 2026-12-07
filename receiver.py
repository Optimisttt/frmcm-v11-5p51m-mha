"""Load the original frozen MHA and execute the strict V11 Part2/Part3 receiver."""
from pathlib import Path
import time

import numpy as np
import torch

import e_workspace_guard as guard
import run_strict_part3 as p3
from v11_frmcm_5p51m import FRMCM5p51MEstimator

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "checkpoints"


def load_models(link):
    front = FRMCM5p51MEstimator().to(link.device)
    receiver = p3.LearnedReceiver(link.mapper.constellation.points).to(link.device)
    backend = p3.make_backend(receiver, link.device)
    manifest = p3.read(ROOT / "artifacts.json")["files"]
    for model, name in ((front, "frmcm_best.pt"), (receiver, "receiver_best.pt"), (backend, "backend_best.pt")):
        path = ASSETS / name
        if p3.sha_file(path) != manifest[path.relative_to(ROOT).as_posix()]["sha256"]:
            raise RuntimeError(f"Invalid checkpoint: {path}. Run git lfs pull.")
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False)
    calibration = p3.read(ASSETS / "calibration.json")["points"]
    snrs = [point["ebno_db"] for point in calibration]
    log_errors = np.log([point["complex_coefficient_mse"] for point in calibration])
    variance = lambda snr: float(np.exp(np.interp(snr, snrs, log_errors)))
    return front, receiver, backend, variance


def run(out, *, replay):
    began = time.perf_counter()
    p3.initialize("cuda:0")
    link = p3.Link("cuda:0")
    front, receiver, backend, variance = load_models(link)
    snapshots = [p3.state_sha(model) for model in (front, receiver, backend)]
    historical = p3.read(ROOT / "results/test_results.json")
    data = p3.Pool(p3.SOURCE, "test" if replay else "validation", allow_test=replay)
    snrs = historical["snrs_db"] if replay else [12]
    results = []
    with torch.inference_mode():
        for snr in snrs:
            if replay:
                archive = ROOT / "results" / f"test_errors_{snr:02d}db.npz"
                with np.load(archive) as old:
                    expected = {stage: old["large_" + stage].copy() for stage in ("part2", "part3")}
                count = len(expected["part3"])
            else:
                count = 2
            counts = {"part2": [], "part3": []}
            for offset in range(0, count, 32):
                p3.seed(3026120100 + snr * 100000 + offset)
                batch = p3.prepare(link, front, receiver, data, np.arange(offset, min(offset + 32, count)),
                                   snr, variance)
                for name in counts:
                    logits = p3.predict(backend, receiver, batch, enabled=name == "part3")
                    pre, post = link.errors(batch["b"], batch["c"], logits)
                    counts[name].append(np.stack((pre, post), axis=1))
            for name, parts in counts.items():
                errors = np.concatenate(parts)
                pre_errors, post_errors = int(errors[:, 0].sum()), int(errors[:, 1].sum())
                blocks = int((errors[:, 1] > 0).sum())
                row = dict(ebno_db=snr, frames=count, receiver=name,
                           pre_ber=pre_errors / (count * 4 * 4320), post_ber=post_errors / (count * 4 * 2160),
                           bler=blocks / (count * 4), historical_frame_counts_equal=(
                               bool(np.array_equal(errors, expected[name])) if replay else None))
                results.append(row)
                print(row, flush=True)
    assert snapshots == [p3.state_sha(model) for model in (front, receiver, backend)]
    assert guard.report()["passed"]
    result = dict(passed=True, test_pool_opened=replay, points=results,
                  original_mha_parameters=sum(p.numel() for p in front.parameters()),
                  learned_backend_parameters=sum(p.numel() for p in backend.parameters()),
                  local_modules={name: str(Path(sys_module.__file__).resolve().relative_to(ROOT))
                                 for name, sys_module in (("link", __import__("phy")),
                                     ("frontend", __import__("v11_frmcm_5p51m")),
                                     ("backend", __import__("fast_neural_backend")))},
                  runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                               numpy=np.__version__, gpu=torch.cuda.get_device_name(0)),
                  seconds=time.perf_counter()-began)
    p3.dump(out / ("replay.json" if replay else "smoke.json"), result)
