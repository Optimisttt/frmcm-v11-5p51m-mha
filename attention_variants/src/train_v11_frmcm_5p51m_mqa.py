"""Supervised MQA migration of the trained V11 5.51M FRMCM."""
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
from v11_frmcm_5p51m import FRMCM5p51MEstimator
from v11_frmcm_5p51m_mqa import (
    EXPECTED_MAIN_MACS,
    EXPECTED_PARAMETERS,
    FRMCM5p51MMQAEstimator,
    MultiQueryAttention,
    MODEL_CONFIG,
    load_fp32_state_dict,
)

BASELINE = WORKSPACE_ROOT / "checkpoints"
SOURCE_CHECKPOINT = BASELINE / "frmcm_best.pt"
SOURCE_SHA = "115e146f3e25d40c4d9ae9de92c9554ac617d4aa74643ae98e46e8b5b0dab526"
INIT_NAME = "frmcm_mqa_init_fp32_state_dict.pt"
EXPORT_NAME = "frmcm_mqa_trained_fp32_state_dict.pt"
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
    return FRMCM5p51MMQAEstimator(state)


def prepare(out):
    return prepare_training(out, config=CONFIG, model_config=MODEL_CONFIG,
                            donor=SOURCE_CHECKPOINT, donor_sha=SOURCE_SHA,
                            mapping='Copy all query heads exactly. Average key and value projections, including biases, independently across four heads.', trainer=__file__,
                            variant_sources=('v11_frmcm_5p51m_mqa.py',))


def check_conversion(model, original_state):
    converted = model.state_dict()
    assert set(converted) == set(original_state)
    copied_tensors = 0
    expanded = dict(converted)
    for key, before in original_state.items():
        after = converted[key]
        if ".attn.qkv." not in key:
            assert torch.equal(before, after), key
            copied_tensors += 1
            continue
        original_q, original_k, original_v = before.split(192, dim=0)
        q, k, v = after.split((192, 48, 48), dim=0)
        assert torch.equal(q, original_q), key
        assert torch.equal(k, original_k.unflatten(0, (4, 48)).mean(0)), key
        assert torch.equal(v, original_v.unflatten(0, (4, 48)).mean(0)), key
        copies = (4,) + (1,) * (k.ndim - 1)
        expanded[key] = torch.cat((q, k.repeat(copies), v.repeat(copies)), dim=0)
    return copied_tensors, expanded


def preflight(out, link):
    completed = out / "conversion_verification.json"
    if completed.exists():
        check = p3.read(completed)
        assert check["passed"] and check["init_sha256"] == p3.sha_file(out / INIT_NAME)
        return

    p3.seed(2026120601)
    checkpoint = p3.load(SOURCE_CHECKPOINT)
    model = FRMCM5p51MMQAEstimator(checkpoint["model"])
    copied_tensors, expanded = check_conversion(model, checkpoint["model"])
    del checkpoint
    p3.save(out / INIT_NAME, model.state_dict())
    model.to(link.device)
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert all(isinstance(block.attn, MultiQueryAttention) for block in model.core.backbone.blocks)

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
    gradients = [0.0, 0.0, 0.0]
    for block in model.core.backbone.blocks:
        for index, grad in enumerate(block.attn.qkv.weight.grad.split((192, 48, 48))):
            gradients[index] = max(gradients[index], float(grad.abs().max()))
    assert all(value > 0 for value in gradients)
    model.eval().zero_grad(set_to_none=True)

    repeated = FRMCM5p51MEstimator()
    repeated.load_state_dict(expanded, strict=True)
    repeated.to(link.device).eval()
    restored = load_fp32_state_dict(out / INIT_NAME, link.device)
    with torch.inference_mode():
        migrated = model(hls)
        reference = repeated(hls)
        torch.testing.assert_close(migrated, reference, atol=5e-6, rtol=2e-5)
        assert torch.equal(restored(hls), migrated)
        equivalence_error = float((migrated - reference).abs().max())
    del repeated, restored, expanded, migrated, reference

    complexity = common.count_operations(model, hls[:1])
    qkv = [row for row in complexity["linears"] if row["name"].endswith(".attn.qkv")]
    assert len(qkv) == 12 and all(row["weight_shape"] == [288, 192] for row in qkv)
    # One QK and one AV multiplication per query head, even with shared KV.
    attention = sum(2 * tokens**2 * dim * batch
                    for batch, tokens, dim in (row["input_shape"] for row in qkv))
    complexity["attention_qk_av_macs"] = attention
    complexity["main_matrix_macs"] = complexity["linear_macs"] + attention
    assert complexity["parameters"] == EXPECTED_PARAMETERS, complexity
    assert complexity["main_matrix_macs"] == EXPECTED_MAIN_MACS, complexity
    p3.dump(out / "complexity.json", complexity)
    details = {
        "passed": True,
        "parameters": EXPECTED_PARAMETERS,
        "main_matrix_macs": EXPECTED_MAIN_MACS,
        "blocks_replaced": 12,
        "query_heads_per_block": 4,
        "kv_heads_per_block": 1,
        "all_query_weights_and_biases_copied_exactly": True,
        "q_k_v_max_abs_gradient": gradients,
        "copied_tensors_exact": copied_tensors,
        "finite_forward_backward": True,
        "strict_reload_bitwise_equal": True,
        "repeated_kv_mha_equivalence_max_abs_error": equivalence_error,
        "source_sha256": SOURCE_SHA,
        "init_sha256": p3.sha_file(out / INIT_NAME),
    }
    p3.dump(completed, details)
    common.emit(out, "mqa_conversion_verified", **details)
    del model, estimate, loss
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
