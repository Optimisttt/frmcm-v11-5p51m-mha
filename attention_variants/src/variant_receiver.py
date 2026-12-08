"""Smoke test or replay the trained SP-MHA/MQA receiver on the shared V11 data."""
import importlib
import time

import numpy as np
import torch

import e_workspace_guard as guard
import run_strict_part3 as p3
from variant_support import ADDON


def load_models(link, architecture):
    module = importlib.import_module(f"v11_frmcm_5p51m_{architecture}")
    front_class = module.FRMCM5p51MSPEstimator if architecture == "sp_mha" else module.FRMCM5p51MMQAEstimator
    root = ADDON / "checkpoints" / architecture
    manifest = p3.read(ADDON / "artifacts.json")["files"]
    front = front_class().to(link.device)
    receiver = p3.LearnedReceiver(link.mapper.constellation.points).to(link.device)
    backend = p3.make_backend(receiver, link.device)
    paths = [(front, "frmcm_best.pt"), (receiver, "receiver_best.pt"), (backend, "backend_best.pt")]
    for model, filename in paths:
        path = root / filename
        if p3.sha_file(path) != manifest[path.relative_to(ADDON).as_posix()]["sha256"]:
            raise RuntimeError(f"Incorrect {filename}; run git lfs pull")
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"], strict=True)
        model.eval().requires_grad_(False)
    calibration_path = root / "calibration.json"
    assert p3.sha_file(calibration_path) == manifest[calibration_path.relative_to(ADDON).as_posix()]["sha256"]
    table = p3.read(calibration_path)
    assert table["frmcm_checkpoint_sha256"] == p3.sha_file(root / "frmcm_best.pt")
    assert table["frmcm_state_sha256"] == p3.state_sha(front)
    points = table["points"]
    xs = [point["ebno_db"] for point in points]
    ys = np.log([point["complex_coefficient_mse"] for point in points])
    variance = lambda snr: float(np.exp(np.interp(snr, xs, ys)))
    assert sum(p.numel() for p in front.parameters()) == module.EXPECTED_PARAMETERS
    return front, receiver, backend, variance


def decode(link, backend, receiver, batch, part3):
    logits = p3.predict(backend, receiver, batch, enabled=part3)
    pre, post = link.errors(batch["b"], batch["c"], logits)
    return np.stack((pre, post), axis=1)


def metrics(errors):
    frames = len(errors)
    return dict(frames=frames, codewords=frames * 4,
                pre_ber=int(errors[:, 0].sum()) / (frames * 4 * 4320),
                post_ber=int(errors[:, 1].sum()) / (frames * 4 * 2160),
                bler=int((errors[:, 1] > 0).sum()) / (frames * 4))


@torch.inference_mode()
def run(out, architecture, *, replay):
    began = time.perf_counter()
    p3.initialize("cuda:0")
    link = p3.Link("cuda:0")
    front, receiver, backend, variance = load_models(link, architecture)
    frozen = [p3.state_sha(model) for model in (front, receiver, backend)]
    if replay:
        data_file = p3.SOURCE / "data/test.npy"
        test_info = p3.read(p3.SOURCE / "data_manifest.json")["splits"]["test"]
        assert p3.sha_file(data_file) == test_info["sha256"]
    data = p3.Pool(p3.SOURCE, "test" if replay else "validation", allow_test=replay)
    rows = []
    if replay:
        historical = ADDON / "results/comparison"
        for snr in range(0, 21, 2):
            with np.load(historical / f"test_errors_{snr:02d}db.npz") as saved:
                expected = saved[architecture].copy()
            captured = []
            for offset in range(0, len(expected), 32):
                p3.seed(3026120100 + snr * 100000 + offset)
                ids = np.arange(offset, min(offset + 32, len(expected)))
                batch = p3.prepare(link, front, receiver, data, ids, snr, variance)
                captured.append(decode(link, backend, receiver, batch, True))
            actual = np.concatenate(captured)
            row = dict(ebno_db=snr, receiver="part3", **metrics(actual),
                       historical_frame_errors_equal=bool(np.array_equal(expected, actual)))
            rows.append(row)
            print(row, flush=True)
    else:
        snr = 12
        p3.seed(3026120100 + snr * 100000)
        batch = p3.prepare(link, front, receiver, data, np.arange(2), snr, variance)
        for part3 in (False, True):
            errors = decode(link, backend, receiver, batch, part3)
            row = dict(ebno_db=snr, receiver="part3" if part3 else "part2", **metrics(errors))
            rows.append(row)
            print(row, flush=True)
    assert frozen == [p3.state_sha(model) for model in (front, receiver, backend)]
    assert guard.report()["passed"]
    p3.dump(out / ("replay.json" if replay else "smoke.json"),
            dict(passed=True, architecture=architecture, points=rows, test_pool_opened=replay,
                 parameters=sum(p.numel() for p in front.parameters()), seconds=time.perf_counter()-began))
