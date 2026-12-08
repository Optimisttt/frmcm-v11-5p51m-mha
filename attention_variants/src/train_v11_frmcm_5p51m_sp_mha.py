"""Supervised SP-MHA migration of the trained V11 5.51M FRMCM."""
from v11_paths import configure_runtime, resolve_output, WORKSPACE_ROOT

RUNTIME = configure_runtime()

import e_workspace_guard as guard

guard.install()

import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch

import run_strict_part3 as p3
import v11_training_stages as common
from variant_support import prepare_training
from train_v11_frmcm_5p51m import reconcile
from v11_frmcm_5p51m_sp_mha import (
    EXPECTED_MAIN_MACS,
    EXPECTED_PARAMETERS,
    FRMCM5p51MSPEstimator,
    MODEL_CONFIG,
    load_fp32_state_dict,
)

BASELINE = WORKSPACE_ROOT / "checkpoints"
SOURCE_CHECKPOINT = BASELINE / "frmcm_best.pt"
SOURCE_SHA = "115e146f3e25d40c4d9ae9de92c9554ac617d4aa74643ae98e46e8b5b0dab526"
INIT_NAME = "frmcm_sp_mha_init_fp32_state_dict.pt"
EXPORT_NAME = "frmcm_sp_mha_trained_fp32_state_dict.pt"
SCALE_NAMES = ("Wq_scale", "Wk_scale", "Wv_scale")
CONFIG = {
    "stage1_steps": 6000,
    "stage2_steps": 8000,
    "batch_size": 8,
    "stage1_lr": 3e-4,
    "stage1_min_lr": 3e-5,
    "stage1_weight_decay": 1e-4,
    "stage1_gradient_clip": 1.0,
    "stage1_validation_every": 250,
    "stage1_validation_frames_per_snr": 256,
    "stage2_validation_every": 500,
    "stage2_validation_frames_per_snr": 128,
    "stage2_neural_lr": 1e-3,
    "stage2_constellation_lr": 1e-4,
    "training_ebno_db": [0.0, 20.0],
    "training": {
        "steps": 8000,
        "batch_size": 8,
        "detector_lr": 2e-4,
        "demapper_lr": 5e-5,
        "weight_decay": 1e-5,
        "gradient_clip": 1.0,
        "teacher": False,
        "distillation": False,
    },
}


def build_front(warm=False):
    state = p3.load(SOURCE_CHECKPOINT)["model"] if warm else None
    return FRMCM5p51MSPEstimator(state)


def prepare(out):
    return prepare_training(out, config=CONFIG, model_config=MODEL_CONFIG,
                            donor=SOURCE_CHECKPOINT, donor_sha=SOURCE_SHA,
                            mapping='Mean each Q, K, and V separately over four heads, including bias. All 144 head scalars start at one.', trainer=__file__,
                            variant_sources=('v11_frmcm_5p51m_sp_mha.py', 'v11_sp_mha.py'))


def check_conversion(model, original_state):
    converted = model.state_dict()
    original_keys = set(original_state)
    old_qkv_keys = {key for key in original_keys if ".attn.qkv." in key}
    for key in original_keys - old_qkv_keys:
        assert torch.equal(original_state[key], converted[key]), key
    mapped_keys = set()
    for index, block in enumerate(model.core.backbone.blocks):
        attention = block.attn
        prefix = f"core.backbone.blocks.{index}.attn."
        assert (attention.num_heads, attention.head_dim, attention.dim) == (4, 48, 192)
        for suffix in ("weight", "bias"):
            value = original_state[prefix + "qkv." + suffix]
            shape = (3, 4, 48, 192) if suffix == "weight" else (3, 4, 48)
            means = value.reshape(shape).mean(dim=1)
            for index, projection in enumerate(("q_proj", "k_proj", "v_proj")):
                key = prefix + projection + "." + suffix
                assert torch.equal(converted[key], means[index]), key
                mapped_keys.add(key)
        for name in SCALE_NAMES:
            key = prefix + name
            assert torch.equal(converted[key], torch.ones(4)), key
            mapped_keys.add(key)
    assert set(converted) == (original_keys - old_qkv_keys) | mapped_keys
    return len(original_keys - old_qkv_keys)


def preflight(out, link):
    completed = out / "conversion_verification.json"
    if completed.exists():
        check = p3.read(completed)
        assert check["passed"] and check["init_sha256"] == p3.sha_file(out / INIT_NAME)
        return

    p3.seed(2026120601)
    checkpoint = p3.load(SOURCE_CHECKPOINT)
    model = FRMCM5p51MSPEstimator(checkpoint["model"])
    copied_tensors = check_conversion(model, checkpoint["model"])
    p3.save(out / INIT_NAME, model.state_dict())
    model.to(link.device)
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())

    with torch.no_grad():
        full, truth = link.restore_h(common.pool("validation").get(np.arange(2), link.device))
        _, _, _, y, no = link.waveform(full, 12.0)
        hls = link.ls(y, no)[0]

    estimate = model(hls)
    loss = common.phy.normalized_nmse(estimate, truth)
    assert estimate.dtype == torch.complex64 and estimate.shape == hls.shape
    assert torch.isfinite(estimate).all() and torch.isfinite(loss)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    gradient_maxima = {}
    for name in SCALE_NAMES:
        grads = [getattr(block.attn, name).grad for block in model.core.backbone.blocks]
        gradient_maxima[name] = max(float(grad.abs().max()) for grad in grads)
        assert gradient_maxima[name] > 0

    model.eval().zero_grad(set_to_none=True)
    restored = load_fp32_state_dict(out / INIT_NAME, link.device)
    with torch.inference_mode():
        assert torch.equal(restored(hls), model(hls))

    complexity = common.count_operations(model, hls[:1])
    assert complexity["parameters"] == EXPECTED_PARAMETERS, complexity
    assert complexity["main_matrix_macs"] == EXPECTED_MAIN_MACS, complexity
    p3.dump(out / "complexity.json", complexity)
    p3.dump(completed, {
        "passed": True,
        "parameters": EXPECTED_PARAMETERS,
        "main_matrix_macs": EXPECTED_MAIN_MACS,
        "blocks_replaced": 12,
        "head_scalars": 144,
        "head_scalar_max_abs_gradient": gradient_maxima,
        "copied_tensors_exact": copied_tensors,
        "input_output": ["B", 1, 8, 1, 4, 14, 60],
        "finite_forward_backward": True,
        "strict_reload_bitwise_equal": True,
        "source_sha256": SOURCE_SHA,
        "init_sha256": p3.sha_file(out / INIT_NAME),
    })
    common.emit(out, "sp_mha_conversion_verified", parameters=EXPECTED_PARAMETERS,
                main_matrix_macs=EXPECTED_MAIN_MACS, head_scalar_max_abs_gradient=gradient_maxima)
    del model, restored, estimate, loss
    gc.collect()
    torch.cuda.empty_cache()


def train_front(out, link):
    done = out / "stage1_complete.json"
    if done.exists():
        assert p3.sha_file(out / "frmcm_best.pt") == p3.read(done)["checkpoint_sha256"]
        return

    reconcile(out, "stage1_train.csv", "frmcm_latest.pt", done.name)
    training = common.pool("train")
    validation = common.pool("validation")
    model = load_fp32_state_dict(out / INIT_NAME, link.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["stage1_lr"], weight_decay=CONFIG["stage1_weight_decay"]
    )
    steps = CONFIG["stage1_steps"]
    interval = CONFIG["stage1_validation_every"]
    frames = CONFIG["stage1_validation_frames_per_snr"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=CONFIG["stage1_min_lr"]
    )
    latest = out / "frmcm_latest.pt"
    start, best_step = 0, 0

    def save_best(step, metrics):
        p3.save(out / "frmcm_best.pt", {
            "model": model.state_dict(),
            "step": step,
            "validation": metrics,
            "source_checkpoint_sha256": SOURCE_SHA,
            "architecture": MODEL_CONFIG["architecture"],
        })

    if latest.exists():
        state = p3.load(latest)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best, best_step = state["step"], state["best"], state["best_step"]
        del state
    else:
        metrics = common.original.validate_frmcm(link, model, validation, frames)
        best = metrics["selection_mean_log_nmse"]
        p3.dump(out / "stage1_initial_validation.json", metrics)
        save_best(0, metrics)
        common.emit(out, "stage1_initial_validation", **metrics)

    began = time.perf_counter()
    recent_losses = []
    for step in range(start + 1, steps + 1):
        seed = 2026113000 + step
        p3.seed(seed)
        rng = np.random.default_rng(seed)
        snr = float(rng.uniform(*CONFIG["training_ebno_db"]))
        model.train()
        with torch.no_grad():
            ids = rng.integers(0, len(training), CONFIG["batch_size"])
            full, truth = link.restore_h(training.get(ids, link.device))
            _, _, _, y, no = link.waveform(full, snr)
            hls = link.ls(y, no)[0]
        optimizer.zero_grad(set_to_none=True)
        loss = common.phy.normalized_nmse(model(hls), truth)
        assert torch.isfinite(loss)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["stage1_gradient_clip"])
        assert torch.isfinite(grad)
        optimizer.step()
        scheduler.step()
        recent_losses.append(float(loss.detach()))
        elapsed = time.perf_counter() - began
        p3.append(out / "stage1_train.csv", {
            "step": step, "ebno_db": snr, "nmse": recent_losses[-1],
            "ls_nmse": float(common.phy.normalized_nmse(hls, truth)),
            "lr": optimizer.param_groups[0]["lr"], "seconds": elapsed,
        })
        if step % 50 == 0:
            common.emit(out, "stage1_train", step=step, total=steps,
                        recent_nmse=float(np.mean(recent_losses[-50:])), seconds=elapsed,
                        resources=p3.resources())
        if step % interval == 0:
            metrics = common.original.validate_frmcm(link, model, validation, frames)
            score = metrics["selection_mean_log_nmse"]
            if score < best:
                best, best_step = score, step
                save_best(step, metrics)
            p3.dump(out / f"stage1_validation_{step:05d}.json", metrics)
            p3.dump(out / f"head_scalars_{step:05d}.json", common.head_values(model))
            p3.save(latest, {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "step": step, "best": best, "best_step": best_step,
            })
            common.emit(out, "stage1_validation", step=step, best_step=best_step, **metrics)

    selected = p3.load(out / "frmcm_best.pt")
    p3.dump(done, {
        "trained_steps": steps, "best_step": selected["step"], "validation": selected["validation"],
        "checkpoint_sha256": p3.sha_file(out / "frmcm_best.pt"),
        "source_checkpoint_sha256": SOURCE_SHA, "test_pool_opened": False,
        "seconds_this_invocation": time.perf_counter() - began,
    })
    common.emit(out, "stage1_complete", best_step=selected["step"],
                selection_mean_log_nmse=selected["validation"]["selection_mean_log_nmse"])
    del model, optimizer, scheduler, selected
    gc.collect()
    torch.cuda.empty_cache()


def finalize(out, link, model, receiver, backend, variance, began):
    common.verify_training(out)
    assert p3.sha_file(SOURCE_CHECKPOINT) == SOURCE_SHA
    metrics = p3.validate(out, link, model, receiver, backend, variance, 128)
    p3.dump(out / "selected_validation.json", metrics)
    state = p3.load(out / "frmcm_best.pt")["model"]
    assert all(value.dtype == torch.float32 and torch.isfinite(value).all() for value in state.values())
    export = out / EXPORT_NAME
    p3.save(export, state)
    assert p3.state_sha(load_fp32_state_dict(export)) == p3.state_sha(model)
    p3.dump(out / "model_config.json", MODEL_CONFIG)
    p3.dump(out / "selected_head_scalars.json", common.head_values(model))

    route = guard.report()
    assert route["passed"]
    p3.dump(out / "training_routing_audit.json", dict(**route, runtime=RUNTIME))
    initial = p3.read(out / "stage1_initial_validation.json")["selection_mean_log_nmse"]
    stage1 = p3.read(out / "stage1_complete.json")
    step2 = p3.read(out / "stage2_complete.json")["best_step"]
    step3 = p3.read(out / "stage3_complete.json")["selected_step"]
    result = {
        "passed": True,
        "trained_steps": {"stage1": 6000, "stage2": 8000, "stage3": 8000},
        "selected_steps": {"stage1": stage1["best_step"], "stage2": step2, "stage3": step3},
        "parameters": EXPECTED_PARAMETERS,
        "main_matrix_macs": EXPECTED_MAIN_MACS,
        "stage1_initial_mean_log_nmse": initial,
        "stage1_selected_mean_log_nmse": stage1["validation"]["selection_mean_log_nmse"],
        "stage3_validation_bce": metrics["selection_mean_bce"],
        "source_checkpoint_unchanged": True,
        "teacher_used": False,
        "quantization": False,
        "test_pool_opened": False,
        "raw_fp32_export": EXPORT_NAME,
        "raw_fp32_export_bytes": export.stat().st_size,
        "checkpoint_sha256": {name: p3.sha_file(out / name) for name in (
            INIT_NAME, "frmcm_best.pt", "receiver_best.pt", "backend_best.pt", EXPORT_NAME
        )},
        "seconds_this_invocation": time.perf_counter() - began,
    }
    p3.dump(out / "three_stage_completion.json", result)
    common.emit(out, "three_stage_training_complete", **result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    out = resolve_output(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prepare(out)
    if (out / "three_stage_completion.json").exists():
        completed = p3.read(out / "three_stage_completion.json")
        assert completed["passed"]
        for name, digest in completed["checkpoint_sha256"].items():
            assert p3.sha_file(out / name) == digest
        common.emit(out, "already_trained")
        return

    p3.initialize("cuda:0")
    link = p3.Link("cuda:0")
    preflight(out, link)
    if args.preflight_only:
        return
    began = time.perf_counter()
    # The shared V11 training stages construct their frozen frontend through this factory.
    common.front = build_front
    train_front(out, link)
    common.calibrate(out, link)
    reconcile(out, "stage2_train.csv", "receiver_latest.pt", "stage2_complete.json")
    common.train_stage2(out, link, CONFIG)
    reconcile(out, "training.csv", "backend_latest.pt", "training_complete.json")
    model, receiver, backend, variance = common.train_stage3(out, link, CONFIG)
    finalize(out, link, model, receiver, backend, variance, began)


if __name__ == "__main__":
    main()
