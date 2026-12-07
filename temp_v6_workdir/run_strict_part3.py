"""Train the report's unchanged two-layer learned backend on the strict PHY.

All simulation, coding, equalization, frozen front-end weights and channel
splits come from strict_sionna64_retrain_20261110. Only the learned detection
backend and demapper are optimized. No legacy receiver/teacher is loaded.
"""
from v11_paths import configure_runtime, resolve_output, WORKSPACE_ROOT
RUNTIME = configure_runtime()

import argparse
import copy
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
SOURCE = WORKSPACE_ROOT / "V11_Experiments/runs/strict_sionna64_retrain_20261110"
PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE))
from phy import (Link, Pool, Estimator60, LearnedReceiver, initialize, seed,
                 sha_file, state_sha, dump)
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import psutil
from fast_neural_backend import FastNeuralBackend
from neural_mimo_detector_v92 import UnfoldedMIMODetectorV92
from kbest_detector import ComplexKBest

SNRS = list(range(0, 21, 2))
VAL_SNRS = [0, 4, 8, 12, 16, 20]
NAMES = ["part2", "part3", "kbest1", "kbest16", "kbest64"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def save(path, value):
    temporary = Path(path).with_suffix(".writing.pt")
    torch.save(value, temporary)
    temporary.replace(path)


def event(out, phase, **values):
    row = dict(phase=phase, pid=os.getpid(), **values)
    dump(out / "progress.json", row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def append(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def resources():
    return dict(ram_available_gib=psutil.virtual_memory().available / 2**30,
                process_rss_mib=psutil.Process().memory_info().rss / 2**20,
                cuda_peak_mib=torch.cuda.max_memory_allocated() / 2**20)


class PositiveDemapper(nn.Module):
    """Same 3-128-128-6 ReLU network; exact new-part2 feature convention."""
    def __init__(self, neural):
        super().__init__()
        self.neural = copy.deepcopy(neural)

    def forward(self, x, variance):
        features = torch.stack((x.real, x.imag,
                                variance.clamp_min(1e-7).log10()), -1)
        return self.neural(features)


def make_backend(receiver, device):
    detector = UnfoldedMIMODetectorV92(
        num_tx=4, hidden_dims=(128, 128, 128), num_iterations=2,
        iteration_hidden_dims=(128, 96), max_log_variance_correction=2.)
    original = SimpleNamespace(detector=detector,
                               demapper=PositiveDemapper(receiver.neural))
    # Reuse the report's actual cached feature and unfolded update methods.
    # equalize()/FastReceiver are deliberately not used: official PHY supplies
    # the unit-gain-corrected initial x and effective variance.
    return FastNeuralBackend(original, depth=2, solve_size=8).to(device).requires_grad_(True)


def to_coded(llr):
    """[B, RE, stream*bit] -> [B, tx=1, stream, RE*bit], MSB first."""
    return llr.reshape(len(llr), 720, 4, 6).permute(0, 2, 1, 3).reshape(len(llr), 1, 4, 4320)


def from_coded(llr):
    return llr.reshape(len(llr), 4, 720, 6).permute(0, 2, 1, 3).reshape(len(llr), 720, 24)


def setup(device):
    initialize(device)
    link = Link(device)
    front = Estimator60().to(device)
    front.load_state_dict(load(SOURCE / "frmcm_best.pt")["model"], strict=True)
    front.eval().requires_grad_(False)
    receiver = LearnedReceiver(link.mapper.constellation.points).to(device)
    receiver.load_state_dict(load(SOURCE / "receiver_best.pt")["model"], strict=True)
    receiver.eval().requires_grad_(False)
    seed(2026111013)
    backend = make_backend(receiver, device)
    table = read(SOURCE / "calibration.json")["points"]
    xs = [row["ebno_db"] for row in table]
    ys = np.log([row["complex_coefficient_mse"] for row in table])
    variance = lambda snr: float(np.exp(np.interp(snr, xs, ys)))
    return link, front, receiver, backend, variance


def prepare(link, front, receiver, pool, indices, snr, variance):
    """Frozen simulation and official equalizer, on true data positions only."""
    with torch.no_grad():
        full, _ = link.restore_h(pool.get(indices, link.device))
        b, c, standard, y, no = link.waveform(full, snr)
        hls, _ = link.ls(y, no)
        hhat = front(hls)
        y = link.learned_y(c, standard, y, full, receiver)
        x, nu = link.equalizer(y, hhat, variance(snr), no)
        symbols = torch.tensor([s for s in range(14) if s not in (2, 11)], device=link.device)
        yd = link.remove(y)[:, 0].index_select(2, symbols).contiguous()
        hd = hhat[:, 0, :, 0].index_select(3, symbols).contiguous()
        x = x[:, 0].reshape(len(b), 4, 12, 60)
        nu = nu[:, 0].reshape(len(b), 4, 12, 60)
    return dict(b=b, c=c, y=yd, h=hd, x=x, nu=nu, no=no)


def predict(backend, receiver, batch, enabled=True):
    if enabled:
        native = backend.from_equalized(batch["y"], batch["h"], batch["x"],
                                        batch["nu"], receiver.points())["llr"]
        return to_coded(native)
    return receiver.demap(batch["x"], batch["nu"]).reshape(len(batch["b"]), 1, 4, 4320)


def frozen_hashes(front, receiver):
    return dict(frmcm=state_sha(front), receiver=state_sha(receiver))


def configuration(args, out):
    path = out / "protocol.json"
    if path.exists():
        cfg = read(path)
        assert cfg["training"]["steps"] == args.steps, "Resume requires unchanged step budget"
        assert cfg["training"]["batch_size"] == args.batch_size
        assert cfg["evaluation"]["batch_size"] == args.eval_batch_size
        assert cfg["evaluation"]["kbest_chunk"] == args.kbest_chunk
        for name, expected in cfg["source_sha256"].items():
            assert sha_file(WORKSPACE_ROOT/name) == expected, "Source changed since launch: " + name
        return cfg
    for flag in ("completion.json", "verification.json"):
        assert (SOURCE / flag).exists()
    upstream = read(SOURCE / "evaluation_lock.json")["frozen_artifacts_sha256"]
    for name, expected in upstream.items():
        assert sha_file(SOURCE / name) == expected, name
    files = [PROJECT / name for name in (
        "run_strict_part3.py", "fast_neural_backend.py", "compact_neural_backend.py",
        "neural_mimo_detector.py", "neural_mimo_detector_v91.py", "neural_mimo_detector_v92.py",
        "sionna_components.py", "train_frmcm_small_stage1.py", "FRMCM.py",
        "kbest_detector.py", "launch_v11.py", "v11_paths.py", "v10_paths.py")]
    files += [SOURCE / "phy.py"]
    sources = {str(p.relative_to(WORKSPACE_ROOT)): sha_file(p) for p in files}
    cfg = dict(experiment="Strict 64-point part3 migration, official LMMSE + original two-layer learned backend",
        upstream_run=str(SOURCE),
        architecture=dict(base_features=52, base_hidden=[128,128,128],
                          unfolded_layers=2, iteration_features=60, iteration_hidden=[128,96],
                          demapper=[3,128,128,6], backend_parameters=102230),
        physical_protocol=read(SOURCE / "protocol.json")["protocol"],
        initialization="Fresh detector with zero residual heads and zero unfolded gates; demapper warm-started from new part2",
        frozen="New part2 FRMCM and centered unit-energy 64-point constellation; no gradients into either",
        analytic_interface="Official unit-gain LMMSEEqualizer and independent FRMCM calibration; old biased equalizer is bypassed",
        training=dict(steps=args.steps, batch_size=args.batch_size,
                      detector_lr=2e-4, demapper_lr=5e-5, optimizer="AdamW", weight_decay=1e-5,
                      scheduler="Cosine to 10% of each initial LR", gradient_clip=1., snr=[0.,20.],
                      loss="BCEWithLogits on actual LDPC encoded bits, positive bit1 logits",
                      distillation=False, legacy_teacher_loaded=False,
                      validation_every=500, validation_snrs=VAL_SNRS, validation_frames_per_snr=128,
                      selection="Minimum held-out mean coded-bit BCE, including exact part2 initialization"),
        evaluation=dict(snrs=SNRS, receivers=NAMES, min_frames=2560, max_frames=25600,
                        target_error_codewords_each=1000, batch_size=args.eval_batch_size,
                        paired="Same channels, encoded bits, constellation, noise and frame count for all receivers at each SNR",
                        stopping="All receivers reach target after min frames or all reach cap",
                        kbest="Existing complex norm-ordered QR tree search, K=1/16/64; old P0/P1 LLR negated",
                        kbest_error_model="Receive-domain white covariance (N0 + 4*calibrated coefficient MSE)*I8, unit constellation power",
                        kbest_clip=20., kbest_chunk=args.kbest_chunk,
                        missing_counterhypotheses="Counted explicitly; saturated list LLRs retained, including K=1 limitation",
                        confidence="2000 complete-MIMO-frame bootstrap draws; paired differences, not independent-stream resampling"),
        data_manifest=read(SOURCE / "data_manifest.json"), upstream_hashes=upstream,
        source_sha256=sources, runtime=RUNTIME,
        preserved_file_sha256={str(p.relative_to(WORKSPACE_ROOT)):sha_file(p) for p in (
            WORKSPACE_ROOT/"reports/joint_estimation_demodulation_final_20261101/main.tex",
            WORKSPACE_ROOT/"reports/joint_estimation_demodulation_final_20261101/main.pdf",
            PROJECT/"outputs/v7_full/autoencoder_cdl.pt")},
        report_modified=False, software=dict(torch=torch.__version__, numpy=np.__version__,
                                            gpu=torch.cuda.get_device_name(0)))
    snapshot = out / "sources"
    snapshot.mkdir(exist_ok=True)
    for p in files:
        target = snapshot / p.relative_to(WORKSPACE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    dump(path, cfg)
    dump(out / "data_reuse_manifest.json", dict(source_run=str(SOURCE), copied_data=False,
        splits=cfg["data_manifest"]["splits"], reason="Read-only reuse of E-drive upstream channel pools; all new artifacts live in this run"))
    return cfg


def validate(out, link, front, receiver, backend, variance, count=128):
    backend.eval()
    pool = Pool(SOURCE, "validation")
    rows = []
    with torch.no_grad():
        for index, snr in enumerate(VAL_SNRS):
            seed(2026111100 + snr)
            totals = {name:dict(bce=0., pre=0, post=0, blocks=0) for name in ("part2", "part3")}
            for offset in range(0, count, 16):
                ids = np.arange(index*count+offset, index*count+min(offset+16,count))
                batch = prepare(link, front, receiver, pool, ids, snr, variance)
                for name in totals:
                    logits = predict(backend, receiver, batch, name=="part3")
                    pre, post = link.errors(batch["b"], batch["c"], logits)
                    t = totals[name]
                    t["bce"] += float(F.binary_cross_entropy_with_logits(logits,batch["c"],reduction="sum"))
                    t["pre"] += int(pre.sum()); t["post"] += int(post.sum())
                    t["blocks"] += int((post>0).sum())
            for name, t in totals.items():
                rows.append(dict(receiver=name, ebno_db=snr, frames=count,
                    bce=t["bce"]/(count*4*link.n), pre_ber=t["pre"]/(count*4*link.n),
                    post_ber=t["post"]/(count*4*link.k), bler=t["blocks"]/(count*4)))
    return dict(selection_mean_bce=float(np.mean([r["bce"] for r in rows if r["receiver"]=="part3"])),
                part2_mean_bce=float(np.mean([r["bce"] for r in rows if r["receiver"]=="part2"])), points=rows)


def preflight(out, link, front, receiver, backend, variance, cfg):
    path = out / "preflight.json"
    if path.exists():
        assert read(path)["passed"]
        return
    frozen = frozen_hashes(front,receiver)
    initial = copy.deepcopy(backend.state_dict())
    pool = Pool(SOURCE, "validation")
    seed(2026111014)
    batch = prepare(link,front,receiver,pool,np.arange(2),12.,variance)
    baseline = predict(backend,receiver,batch,False)
    candidate = predict(backend,receiver,batch,True)
    delta = float((candidate-baseline).abs().max())
    assert delta < 2e-5, delta
    assert torch.equal(to_coded(from_coded(batch["c"])),batch["c"])
    symbols = receiver.map(batch["c"]).reshape(2,4,12,60)
    data_idx = torch.tensor([s for s in range(14) if s not in (2,11)],device=link.device)
    grid = link.remove(link.grid(receiver.map(batch["c"])))[:,0].index_select(2,data_idx)
    assert torch.equal(grid,symbols), "Wrong data ordering"
    assert sum(p.numel() for p in backend.parameters()) == 102230
    assert len(backend.detector.iterations) == 2
    assert backend.detector.input_norm.normalized_shape == (52,)
    assert all(layer.input_norm.normalized_shape == (60,) for layer in backend.detector.iterations)
    # A genuine coded-bit round trip independent of neural prediction quality.
    decoded = link.decoder((batch["c"]*2-1)*20.)
    assert torch.equal(decoded,batch["b"])
    optimizer = torch.optim.Adam(backend.parameters(),lr=1e-4)
    losses=[]
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        logits = predict(backend,receiver,batch)
        loss = F.binary_cross_entropy_with_logits(logits,batch["c"])
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in backend.parameters())
        assert all(p.grad is None for p in front.parameters())
        assert all(p.grad is None for p in receiver.parameters())
        torch.nn.utils.clip_grad_norm_(backend.parameters(),1.)
        optimizer.step(); losses.append(float(loss.detach()))
    assert any(not torch.equal(initial[k],v) for k,v in backend.state_dict().items() if k.startswith("detector."))
    assert any(not torch.equal(initial[k],v) for k,v in backend.state_dict().items() if k.startswith("demapper."))
    backend.load_state_dict(initial)
    backend.zero_grad(set_to_none=True)
    assert frozen_hashes(front,receiver) == frozen
    # Ensure K-best's custom constellation, MSB labels and sign adapter work.
    labels = ((torch.arange(64,device=link.device)[:,None] >> torch.arange(5,-1,-1,device=link.device))&1).bool()
    detector = ComplexKBest(receiver.points(),labels,k=16,chunk_size=64,qr_backend="torch")
    indices = torch.tensor([[0,7,25,63],[3,14,35,52]],device=link.device)
    h = torch.zeros(2,8,4,device=link.device,dtype=torch.complex64)
    h[:,torch.arange(4),torch.arange(4)] = 1.
    y = (h@receiver.points()[indices].unsqueeze(-1)).squeeze(-1)
    llr, _ = detector.detect(y,h,{"noise":torch.full((2,),.01,device=link.device)})
    assert torch.equal((-llr["noise"]>0),labels[indices])
    result=dict(passed=True, initial_part2_llr_max_delta=delta, backend_parameters=102230,
        initialization_is_part2=True, original_52_60_features_and_two_layers=True,
        data_grid_and_coded_llr_roundtrip=True, ldpc_noiseless_roundtrip=True,
        detector_and_demapper_have_finite_trainable_gradients=True,
        frozen_frontend_and_constellation_unchanged=True,
        custom_kbest_labels_sign_and_noiseless_detection=True,
        gradient_probe_losses=losses, gradient_probe_state_restored=True,
        test_pool_opened=False, resources=resources())
    dump(path,result)
    event(out,"preflight_complete",**result)


def train(out,link,front,receiver,backend,variance,cfg):
    if (out/"training_complete.json").exists():
        backend.load_state_dict(load(out/"backend_best.pt")["model"])
        return
    frozen = frozen_hashes(front,receiver)
    settings=cfg["training"]
    optimizer=torch.optim.AdamW([dict(params=backend.detector.parameters(),lr=settings["detector_lr"]),
                                dict(params=backend.demapper.parameters(),lr=settings["demapper_lr"])],
                               weight_decay=settings["weight_decay"])
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda step:.1+.9*.5*(1+math.cos(math.pi*min(step,settings["steps"])/settings["steps"])))
    latest=out/"backend_latest.pt"
    start=0; best=float("inf"); best_step=0
    if latest.exists():
        value=load(latest); backend.load_state_dict(value["model"])
        optimizer.load_state_dict(value["optimizer"]); scheduler.load_state_dict(value["scheduler"])
        start,best,best_step=value["step"],value["best"],value["best_step"]
    else:
        metrics=validate(out,link,front,receiver,backend,variance)
        best=metrics["selection_mean_bce"]
        dump(out/"validation_00000.json",metrics)
        save(out/"backend_best.pt",dict(model=backend.state_dict(),step=0,validation=metrics))
    began=time.perf_counter()
    pool=Pool(SOURCE,"train")
    for step in range(start+1,settings["steps"]+1):
        seed(2026111200+step)
        rng=np.random.default_rng(2026111200+step)
        snr=float(rng.uniform(0,20))
        batch=prepare(link,front,receiver,pool,rng.integers(0,len(pool),settings["batch_size"]),snr,variance)
        backend.train(); optimizer.zero_grad(set_to_none=True)
        logits=predict(backend,receiver,batch)
        loss=F.binary_cross_entropy_with_logits(logits,batch["c"])
        assert torch.isfinite(loss)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(backend.parameters(),settings["gradient_clip"])
        assert torch.isfinite(grad)
        assert all(p.grad is None for p in front.parameters())
        assert all(p.grad is None for p in receiver.parameters())
        optimizer.step(); scheduler.step()
        append(out/"training.csv",dict(step=step,ebno_db=snr,bce=float(loss.detach()),
            detector_lr=optimizer.param_groups[0]["lr"],demapper_lr=optimizer.param_groups[1]["lr"],
            grad_norm=float(grad),seconds=time.perf_counter()-began))
        if step==1 or step%50==0:
            event(out,"training",step=step,total=settings["steps"],bce=float(loss.detach()),
                  best_step=best_step,seconds=time.perf_counter()-began,resources=resources())
        if step%500==0 or step==settings["steps"]:
            assert frozen_hashes(front,receiver)==frozen
            metrics=validate(out,link,front,receiver,backend,variance)
            dump(out/f"validation_{step:05d}.json",metrics)
            if metrics["selection_mean_bce"]<best:
                best,best_step=metrics["selection_mean_bce"],step
                save(out/"backend_best.pt",dict(model=backend.state_dict(),step=step,validation=metrics))
            event(out,"validation",step=step,best_step=best_step,mean_bce=metrics["selection_mean_bce"],
                  part2_mean_bce=metrics["part2_mean_bce"])
        if step%250==0 or step==settings["steps"]:
            save(latest,dict(model=backend.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),step=step,best=best,best_step=best_step))
    backend.load_state_dict(load(out/"backend_best.pt")["model"])
    assert frozen_hashes(front,receiver)==frozen
    dump(out/"training_complete.json",dict(trained_steps=settings["steps"],selected_step=best_step,
        selection_mean_bce=best,backend_checkpoint_sha256=sha_file(out/"backend_best.pt"),
        frozen_states=frozen,backend_state_sha256=state_sha(backend),
        test_pool_opened=False,teacher_used=False,resources=resources()))
    event(out,"training_complete",selected_step=best_step,validation_bce=best)


def bootstrap(pre,post,snr):
    # [receiver,frame,stream] -> [frame,receiver,metric], preserving correlations.
    values=np.stack([pre.sum(-1)/(4*4320),post.sum(-1)/(4*2160),(post>0).mean(-1)],-1).transpose(1,0,2)
    rng=np.random.default_rng(2026111400+snr)
    samples=[]
    for _ in range(200):
        ids=rng.integers(0,len(values),size=(10,len(values)))
        samples.append(values[ids].mean(1))
    samples=np.concatenate(samples)
    limits=np.quantile(samples,[.025,.975],axis=0)
    delta=samples[:,0]-samples[:,1]
    return limits,np.quantile(delta,[.025,.975],axis=0)


def evaluate(out,link,front,receiver,backend,variance,cfg):
    backend.eval().requires_grad_(False)
    frozen=frozen_hashes(front,receiver)
    lock=dict(frozen_states=frozen,backend_state_sha256=state_sha(backend),
              backend_checkpoint_sha256=sha_file(out/"backend_best.pt"))
    if (out/"evaluation_lock.json").exists():
        assert read(out/"evaluation_lock.json")==lock
    else:
        dump(out/"evaluation_lock.json",lock)
    pool=Pool(SOURCE,"test",allow_test=True)
    labels=((torch.arange(64,device=link.device)[:,None] >> torch.arange(5,-1,-1,device=link.device))&1).bool()
    detectors={k:ComplexKBest(receiver.points(),labels,k=k,chunk_size=cfg["evaluation"]["kbest_chunk"],qr_backend="numpy") for k in (1,16,64)}
    settings=cfg["evaluation"]
    rows=[]; paired=[]
    with torch.no_grad():
        for snr in SNRS:
            point=out/f"point_{snr:02d}db.json"
            if point.exists():
                saved=read(point); rows.extend(saved["rows"]); paired.append(saved["paired_part2_minus_part3"])
                continue
            partial=out/f"partial_{snr:02d}db.npz"
            pres=[]; posts=[]; missing_counts=np.zeros(5,dtype=np.int64); frames=0
            if partial.exists():
                with np.load(partial) as raw:
                    pres=[raw["pre"].copy()];posts=[raw["post"].copy()]
                    missing_counts=raw["missing"].copy();frames=pres[0].shape[1]
            began=time.perf_counter()
            while frames<settings["max_frames"]:
                count=min(settings["batch_size"],settings["max_frames"]-frames)
                # Batch seeds make resume bit-exact at saved whole-batch boundaries.
                seed(2026112000+snr*100000+frames)
                batch=prepare(link,front,receiver,pool,np.arange(frames,frames+count),snr,variance)
                outputs=[predict(backend,receiver,batch,False),predict(backend,receiver,batch,True)]
                y=batch["y"].permute(0,2,3,1).reshape(-1,8)
                h=batch["h"].permute(0,3,4,1,2).reshape(-1,8,4)
                qr=detectors[1]._prepare(y,h)
                covariance=float(batch["no"])+4*variance(snr)
                n0=torch.full((len(y),),covariance,device=link.device)
                for j,k in enumerate((1,16,64),2):
                    result,missing=detectors[k].detect(y,None,{"calibrated":n0},prepared=qr)
                    missing_counts[j]+=int(missing.sum())
                    outputs.append(to_coded(-result["calibrated"].reshape(count,720,24)))
                pre=[];post=[]
                for logits in outputs:
                    pe,po=link.errors(batch["b"],batch["c"],logits)
                    pre.append(pe);post.append(po)
                pres.append(np.stack(pre));posts.append(np.stack(post));frames+=count
                total_blocks=np.sum(np.concatenate(posts,axis=1)>0,axis=(1,2))
                stop=frames>=settings["min_frames"] and np.all(total_blocks>=settings["target_error_codewords_each"])
                if frames%256==0 or stop or frames==settings["max_frames"]:
                    temporary=partial.with_suffix(".writing.npz")
                    np.savez_compressed(temporary,pre=np.concatenate(pres,axis=1),post=np.concatenate(posts,axis=1),missing=missing_counts)
                    temporary.replace(partial)
                    event(out,"evaluation",ebno_db=snr,frames=frames,error_codewords=dict(zip(NAMES,map(int,total_blocks))),
                          seconds=time.perf_counter()-began,resources=resources())
                if stop:
                    break
            pre=np.concatenate(pres,axis=1);post=np.concatenate(posts,axis=1)
            raw_path=out/f"per_frame_errors_{snr:02d}db.npz"
            np.savez_compressed(raw_path,receivers=np.asarray(NAMES),pre_bit_errors=pre,post_bit_errors=post,
                                missing_counterhypotheses=missing_counts)
            limits,difference=bootstrap(pre,post,snr)
            point_rows=[]
            for i,name in enumerate(NAMES):
                row=dict(receiver=name,ebno_db=snr,frames=frames,codewords=frames*4,
                    coded_bits=frames*4*4320,information_bits=frames*4*2160,
                    pre_bit_errors=int(pre[i].sum()),post_bit_errors=int(post[i].sum()),
                    block_errors=int((post[i]>0).sum()),pre_ber=float(pre[i].sum()/(frames*4*4320)),
                    post_ber=float(post[i].sum()/(frames*4*2160)),bler=float((post[i]>0).mean()),
                    missing_counterhypothesis_fraction=float(missing_counts[i]/(frames*4*4320)),
                    confidence={name:limits[:,i,j].tolist() for j,name in enumerate(("pre_ber_95pct","post_ber_95pct","bler_95pct"))},
                    stop_reason="all_receivers_reached_target" if stop else "frame_cap",
                    raw_counts=raw_path.name)
                point_rows.append(row)
            pair=dict(ebno_db=snr,pre_ber_difference=point_rows[0]["pre_ber"]-point_rows[1]["pre_ber"],
                post_ber_difference=point_rows[0]["post_ber"]-point_rows[1]["post_ber"],
                bler_difference=point_rows[0]["bler"]-point_rows[1]["bler"],
                confidence95={name:difference[:,j].tolist() for j,name in enumerate(("pre_ber","post_ber","bler"))})
            dump(point,dict(rows=point_rows,paired_part2_minus_part3=pair,raw_sha256=sha_file(raw_path)))
            rows.extend(point_rows);paired.append(pair)
            dump(out/"results_partial.json",dict(rows=rows,paired_part2_minus_part3=paired))
    assert frozen_hashes(front,receiver)==frozen
    assert state_sha(backend)==lock["backend_state_sha256"]
    dump(out/"results.json",dict(rows=rows,paired_part2_minus_part3=paired))
    with (out/"results.csv").open("w",encoding="utf-8",newline="") as stream:
        fields=[key for key in rows[0] if key!="confidence"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:row[k] for k in fields} for row in rows)


def verify_and_report(out,link,front,receiver,backend,cfg):
    results=read(out/"results.json")
    rows=results["rows"]
    assert len(rows)==55 and len({(r["receiver"],r["ebno_db"]) for r in rows})==55
    for snr in SNRS:
        path=out/f"per_frame_errors_{snr:02d}db.npz"
        point=read(out/f"point_{snr:02d}db.json")
        assert sha_file(path)==point["raw_sha256"]
        with np.load(path) as raw:
            for i,name in enumerate(NAMES):
                row=next(r for r in rows if r["ebno_db"]==snr and r["receiver"]==name)
                assert int(raw["pre_bit_errors"][i].sum())==row["pre_bit_errors"]
                assert int(raw["post_bit_errors"][i].sum())==row["post_bit_errors"]
                assert int((raw["post_bit_errors"][i]>0).sum())==row["block_errors"]
                assert row["pre_ber"] == row["pre_bit_errors"]/row["coded_bits"]
                assert row["post_ber"] == row["post_bit_errors"]/row["information_bits"]
                assert row["bler"] == row["block_errors"]/row["codewords"]
    for name,expected in cfg["upstream_hashes"].items():
        assert sha_file(SOURCE/name)==expected
    for name,expected in cfg["preserved_file_sha256"].items():
        assert sha_file(WORKSPACE_ROOT/name)==expected
    for name,info in cfg["data_manifest"]["splits"].items():
        assert sha_file(SOURCE/info["path"])==info["sha256"], name
    fingerprints=[np.load(SOURCE/"data"/(name+"_fingerprints.npy")) for name in ("train","validation","calibration","test")]
    assert len(np.unique(np.concatenate(fingerprints)))==133792
    for name,expected in cfg["source_sha256"].items():
        assert sha_file(WORKSPACE_ROOT/name)==expected
        assert sha_file(out/"sources"/name)==expected
    trained=read(out/"training_complete.json")
    logs=list(csv.DictReader((out/"training.csv").open(encoding="utf-8")))
    assert set(range(1,cfg["training"]["steps"]+1)).issubset({int(r["step"]) for r in logs})
    validations=[read(p) for p in sorted(out.glob("validation_*.json"))]
    assert abs(min(v["selection_mean_bce"] for v in validations)-trained["selection_mean_bce"])<1e-12
    assert sha_file(out/"backend_best.pt")==trained["backend_checkpoint_sha256"]
    lock=read(out/"evaluation_lock.json")
    assert frozen_hashes(front,receiver)==lock["frozen_states"]
    assert state_sha(backend)==lock["backend_state_sha256"]
    verification=dict(all_55_points_present=True,metrics_recomputed_from_raw_errors=True,
        paired_frames_channels_bits_noise_constellation=True,
        independent_upstream_data_splits_verified=True,all_upstream_data_and_frozen_artifact_hashes_unchanged=True,
        full_training_step_count_verified=True,checkpoint_selected_only_by_validation=True,
        original_learned_architecture_preserved=True,official_lmmse_and_calibration_shared=True,
        test_not_used_for_training_or_selection=True,training_sources_and_snapshots_verified=True,
        no_legacy_teacher_or_distillation=True,report_modified=False)
    dump(out/"verification.json",verification)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors={"part2":"#2166ac","part3":"#b2182b","kbest1":"#999999","kbest16":"#4d9221","kbest64":"#222222"}
    fig,axes=plt.subplots(1,3,figsize=(15,4.7))
    for ax,metric in zip(axes,("pre_ber","post_ber","bler")):
        for name in NAMES:
            selected=sorted((r for r in rows if r["receiver"]==name),key=lambda r:r["ebno_db"])
            ax.semilogy(SNRS,[r[metric] for r in selected],marker="o",markersize=3,color=colors[name],label=name)
        ax.set(xlabel="Eb/N0 (dB)",ylabel=metric,xticks=SNRS)
        ax.grid(True,which="both",alpha=.25)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=5,frameon=False)
    fig.suptitle("Strict CDL-A | frozen new FRMCM and learned constellation | rate-1/2 LDPC")
    fig.tight_layout(rect=(0,.08,1,.94))
    fig.savefig(out/"receiver_comparison.png",dpi=200)
    fig.savefig(out/"receiver_comparison.svg")
    plt.close(fig)
    validations=sorted(out.glob("validation_*.json"))
    steps=[int(p.stem.split("_")[-1]) for p in validations]
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(steps,[read(p)["selection_mean_bce"] for p in validations],"o-",label="part3 validation BCE")
    ax.axhline(read(validations[0])["part2_mean_bce"],color="#2166ac",linestyle="--",label="frozen part2")
    ax.set(xlabel="Training step",ylabel="Mean coded-bit BCE");ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(out/"training_validation.png",dpi=180);plt.close(fig)
    final=[r for r in rows if r["ebno_db"]==20]
    lines=["# 新第三部分：严格协议下的两层检测解调后端", "",
        f"训练完成 {trained['trained_steps']} 步，验证集平均编码比特BCE选择第 {trained['selected_step']} 步。", "",
        "冻结新FRMCM与第二部分训后64点星座；官方LMMSE初值及独立校准误差方差共享。保留52维基底、两层60维展开及3-128-128-6解调器，后端102230参数。", "",
        "本轮使用真实LDPC编码比特BCE，无旧教师、无蒸馏；与历史报告的训练配方存在此明确差别。LLR为log(P1/P0)。", "",
        "## 20 dB最终测试（以下均为百分数）", "",
        "| 接收机 | 译码前BER | 译码后BER | 每流码字BLER | MIMO帧数 |",
        "|---|---:|---:|---:|---:|"]
    for row in final:
        lines.append(f"| {row['receiver']} | {100*row['pre_ber']:.6f}% | {100*row['post_ber']:.6f}% | {100*row['bler']:.6f}% | {row['frames']} |")
    lines += ["", "K-best复用相同训后星座和MSB标签，使用接收域(N0+4*MSE)I白协方差近似；K=1缺少相反比特候选，不能单独代表高质量软输出搜索基线。缺失比例已逐点保存。", "",
        "三个指标完整11点见results.csv/results.json；原始逐帧误码、成对bootstrap区间、校验记录、训练日志与源码快照均保留。停止规则为每点至少2560帧、各接收机累计1000错误流码字后停止，否则上限25600帧。", "",
        "原报告main.tex/main.pdf未修改。数据只读复用，全部新增产物在本运行目录；控制台日志在V11_Experiments/logs，缓存与临时文件在V10_Experiments/runtime。"]
    (out/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    dump(out/"completion.json",dict(status="complete",training_steps=trained["trained_steps"],selected_step=trained["selected_step"],
        result_rows=55,verification_sha256=sha_file(out/"verification.json"),results_sha256=sha_file(out/"results.json"),
        report_modified=False,resources=resources()))
    event(out,"complete",selected_step=trained["selected_step"],results=final)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=("preflight","train","eval","all"),default="all")
    parser.add_argument("--steps",type=int,default=8000)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--eval-batch-size",type=int,default=32)
    parser.add_argument("--kbest-chunk",type=int,default=512)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    out=resolve_output(args.out)
    assert out.is_relative_to((WORKSPACE_ROOT/"V11_Experiments/runs").resolve())
    out.mkdir(parents=True,exist_ok=True)
    # The OS lock, rather than progress.json, prevents duplicate live runs.
    import msvcrt
    lockfile=(out/"process.lock").open("a+b")
    lockfile.seek(0);lockfile.write(b"0");lockfile.flush();lockfile.seek(0)
    msvcrt.locking(lockfile.fileno(),msvcrt.LK_NBLCK,1)
    dump(out/"process.json",dict(pid=os.getpid(),started=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
    try:
        link,front,receiver,backend,variance=setup(args.device)
        cfg=configuration(args,out)
        preflight(out,link,front,receiver,backend,variance,cfg)
        if args.phase in ("train","all"):
            train(out,link,front,receiver,backend,variance,cfg)
        if args.phase in ("eval","all"):
            assert (out/"training_complete.json").exists()
            backend.load_state_dict(load(out/"backend_best.pt")["model"])
            evaluate(out,link,front,receiver,backend,variance,cfg)
            verify_and_report(out,link,front,receiver,backend,cfg)
    finally:
        lockfile.seek(0);msvcrt.locking(lockfile.fileno(),msvcrt.LK_UNLCK,1);lockfile.close()


if __name__=="__main__":
    main()
