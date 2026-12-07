"""Sequential, resumable two-stage training and paired five-configuration evaluation."""
from pathlib import Path
import argparse
import csv
import gc
import json
import math
import os
import shutil
import time

from phy import *
import psutil

SPLITS = {"train":(100000,2026111001), "validation":(4096,2026111002),
          "calibration":(4096,2026111003), "test":(25600,2026111004)}
VAL_SNRS = [0,4,8,12,16,20]


def resources():
    return dict(ram_available_gib=psutil.virtual_memory().available/2**30,
        process_rss_mib=psutil.Process().memory_info().rss/2**20,
        cuda_allocated_mib=torch.cuda.memory_allocated()/2**20,
        cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20)


def event(out, phase, **values):
    value = dict(phase=phase,**values)
    dump(out/"progress.json",value)
    print(json.dumps(value,ensure_ascii=False),flush=True)


def checkpoint(path, value):
    tmp = path.with_suffix(".writing.pt")
    torch.save(value,tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path,map_location="cpu",weights_only=False)


def append_csv(path, row):
    exists = path.exists()
    with path.open("a",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(row))
        if not exists: writer.writeheader()
        writer.writerow(row)


def configuration(args, out):
    settings = dict(stage1_steps=args.stage1_steps,stage2_steps=args.stage2_steps,
        batch_size=args.batch_size,eval_batch_size=args.eval_batch_size,
        stage1_validation_every=250,stage2_validation_every=500,
        stage1_validation_frames_per_snr=256,stage2_validation_frames_per_snr=128,
        stage1_lr=3e-4,stage2_neural_lr=1e-3,stage2_constellation_lr=1e-4,
        stage1_weight_decay=1e-4,stage2_weight_decay=0.,training_ebno_db=[0.,20.],
        snrs_db=SNRS,splits={k:dict(frames=n,seed=s) for k,(n,s) in SPLITS.items()},
        evaluation=dict(min_frames=2560,max_frames=25600,target_erroneous_codewords_each=1000,
            stopping="Same frames for all five receivers; all reach target after min frames, or cap"),
        protocol=dict(channel="Official Sionna CDL-A",delay_spread_s=1e-7,
            carrier_frequency_hz=2.6e9,direction="uplink",speed_m_per_s=0.,tx_antennas=4,
            rx_antennas=8,streams=4,fft_size=72,effective_subcarriers=60,ofdm_symbols=14,
            subcarrier_spacing_hz=15000,cyclic_prefix_length=6,guards=[5,6],dc_null=True,
            pilots="Official normalized Kronecker QPSK",pilot_indices=[2,11],pilot_nonzero_power=4.,
            data_bits_per_symbol=6,coderate=.5,coded_bits_per_stream=4320,information_bits_per_stream=2160,
            ls_interpolation="nn",noise="Official ebnodb2no(EbNo,6,0.5,resource_grid)",
            equalizer="Official Sionna LMMSEEqualizer",ldpc_iterations=20,
            mapper_labels="Official Gray square 64-QAM; learned points keep the same MSB-first bit indices",
            neural_llr="log(P(bit=1)/P(bit=0)); positive is bit 1; no sign adapter",
            constellation_energy="Centered, unit average energy for all learned-constellation updates"),
        training=dict(stage1="Warm-start original V7 FRMCM, train supervised active-bin NMSE",
            stage1_selection="Lowest mean log NMSE over held-out validation SNRs",
            stage2="Freeze selected FRMCM, jointly train fresh 3-128-128-6 neural demapper and Gray-initialized constellation",
            stage2_loss="BCEWithLogits on actual LDPC encoded bits; gradients through official PHY, not LDPC decoder",
            stage2_selection="Lowest mean coded-bit BCE over held-out validation SNRs",
            stage2_decoder="Official hard LDPC decoded BER and BLER logged at every validation",
            frmcm_adapter="Zero-pad 60->64 inside network, crop output to 60; valid bins only in loss/calibration",
            residual_scale=.05),
        software=dict(sionna=sionna.__version__,torch=str(torch.__version__),numpy=np.__version__,
            python=sys.version,device=torch.cuda.get_device_name(0),
            caveat="Official Sionna 2.2.0 eager sources; existing PyTorch 2.5.1 older than recommended 2.9"),
        provenance=dict(official_tutorial="https://nvlabs.github.io/sionna/phy/tutorials/notebooks/MIMO_OFDM_Transmissions_over_CDL.html",
            old_checkpoint=str(OLD_CHECKPOINT.relative_to(ROOT)),old_checkpoint_sha256=sha_file(OLD_CHECKPOINT)))
    path=out/"protocol.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==settings,"Do not change a running/frozen protocol"
    else:
        dump(path,settings)
        source=out/"sources";source.mkdir(exist_ok=True)
        paths=[PROJECT/"FRMCM.py",PROJECT/"train_frmcm_small_stage1.py",
            Path(__file__),Path(__file__).with_name("phy.py")]
        metadata={}
        for path in paths:
            shutil.copyfile(path,source/path.name)
            metadata[str(path.relative_to(ROOT))]=sha_file(path)
        for rel in ["channel/tr38901/cdl.py","channel/utils.py","channel/apply_ofdm_channel.py",
                    "ofdm/channel_estimation.py","ofdm/equalization.py","mimo/equalization.py",
                    "mapping.py","utils/misc.py","fec/ldpc/encoding.py","fec/ldpc/decoding.py"]:
            path=VENDOR/"sionna/phy"/rel
            metadata[str(path.relative_to(ROOT))]=sha_file(path)
        dump(out/"source_sha256.json",metadata)
    return settings


def preflight(out, link, cfg):
    path=out/"preflight.json"
    if path.exists(): return
    began=time.perf_counter();seed(2026111010)
    result={}
    with torch.no_grad():
        full,truth=link.draw_h(8)
        compact=truth[:,0,:,0,:,0,:].contiguous()
        restored,expanded=link.restore_h(compact)
        difference=(truth-expanded).abs()
        result["static_channel_all14_slices_bitwise_identical"]=torch.equal(truth,expanded)
        result["static_channel_max_abs_time_difference"]=float(difference.max())
        result["static_channel_reconstruction_nmse"]=float(normalized_nmse(expanded,truth))
        print("STATIC_CHECK",json.dumps(result),flush=True)
        assert torch.allclose(truth,expanded,atol=3e-6,rtol=3e-6)
        assert result["static_channel_reconstruction_nmse"]<1e-12
        result["different_frames_independent_values"]=not torch.equal(compact[0],compact[1])
        assert result["different_frames_independent_values"]
        b,c,standard,y,no=link.waveform(full,20)
        native_y=link.noiseless_channel(standard,full)
        restored_y=link.noiseless_channel(standard,restored)
        assert torch.allclose(native_y,restored_y,atol=1e-5,rtol=1e-5)
        result["active_only_storage_received_signal_nmse"]=float(normalized_nmse(restored_y,native_y))
        assert torch.equal(link.decoder((2*c-1)*20),b)
        assert torch.equal(link.app(link.mapper(c),torch.tensor(1e-4,device=link.device))>0,c.bool())
        result["official_ldpc_and_gray_mapping_roundtrips"]=True
        powers=link.rg.pilot_pattern.pilots.abs().square()
        assert torch.allclose(powers[powers>0],torch.full_like(powers[powers>0],4.))
        result["nonzero_pilot_power"]=float(powers[powers>0].mean())
        flat=torch.zeros_like(y);flat[:,0,:4]=standard[:,0]
        hls,err=link.ls(flat,torch.tensor(1e-5,device=link.device))
        llr=link.llr(flat,hls,err,torch.tensor(1e-5,device=link.device))
        pre,post=link.errors(b,c,llr)
        assert not pre.any() and not post.any()
        result["noiseless_flat_mimo_ls_lmmse_app_ldpc_zero_errors"]=True
    model=Estimator60(warm_start=True).to(link.device).train()
    torch.cuda.reset_peak_memory_stats()
    hls,_=link.ls(y,no)
    prediction=model(hls)
    loss=normalized_nmse(prediction,truth)
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    result["frmcm_60_adapter_backward_passed"]=True
    result["frmcm_trainable_parameters"]=sum(p.numel() for p in model.parameters())
    result["stage1_batch8_peak_cuda_mib"]=torch.cuda.max_memory_allocated()/2**20
    model.zero_grad(set_to_none=True);model.eval().requires_grad_(False)
    receiver=LearnedReceiver(link.mapper.constellation.points).to(link.device)
    with torch.no_grad(): estimate=model(hls)
    learned_y=link.learned_y(c,standard,y,full,receiver)
    with torch.no_grad():
        learned_hls,_=link.ls(learned_y,no)
        assert torch.equal(learned_hls,hls)
    result["learned_data_never_changes_pilot_ls"]=True
    torch.cuda.reset_peak_memory_stats()
    logits=link.llr(learned_y,estimate,.001,no,receiver)
    bce=F.binary_cross_entropy_with_logits(logits,c)
    bce.backward()
    assert receiver.raw_points.grad is not None and float(receiver.raw_points.grad.abs().sum())>0
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in receiver.neural.parameters())
    assert all(p.grad is None for p in model.parameters())
    result["stage2_gradient_reaches_constellation_and_neural_but_not_frozen_frmcm"]=True
    result["stage2_batch8_peak_cuda_mib"]=torch.cuda.max_memory_allocated()/2**20
    result["noise_variances"]={str(s):float(ebnodb2no(torch.tensor(float(s),device=link.device),6,.5,link.rg)) for s in SNRS}
    del full,truth,compact,restored,expanded,b,c,standard,y,no,flat,hls,err,llr,model,receiver,estimate,prediction,logits,bce,learned_y,learned_hls
    gc.collect();torch.cuda.empty_cache()
    rows=[]
    with torch.inference_mode():
        for snr in [0,10,20]:
            seed(2026111100+snr)
            totals=np.zeros((2,3),dtype=np.int64)
            for offset in range(0,256,32):
                h,truth=link.draw_h(32)
                b,c,_,y,no=link.waveform(h,snr)
                hls,err=link.ls(y,no)
                for idx,(name,estimate,variance) in enumerate([("perfect",truth,0.),("LS+fixed",hls,err)]):
                    pre,post=link.errors(b,c,link.llr(y,estimate,variance,no))
                    totals[idx]+=int(pre.sum()),int(post.sum()),int((post>0).sum())
            for idx,name in enumerate(["perfect","LS+fixed"]):
                row=dict(receiver=name,ebno_db=snr,frames=256,pre_ber=totals[idx,0]/(256*4*link.n),
                         post_ber=totals[idx,1]/(256*4*link.k),bler=totals[idx,2]/(256*4))
                rows.append(row);append_csv(out/"baseline_smoke.csv",row)
                event(out,"preflight_baselines",**row)
    result.update(baselines=rows,seconds=time.perf_counter()-began,resources=resources())
    dump(path,result);event(out,"preflight_complete",seconds=result["seconds"],resources=result["resources"])


def generate(out,link,cfg):
    complete=out/"data_manifest.json"
    if complete.exists(): return
    data=out/"data";data.mkdir(exist_ok=True)
    manifest=dict(storage="complex64 numpy memory maps, [frames,8,4,60]; one static true-H slice only",
                  split_disjointness="Independent Sionna seeds; exact frame SHA-256 duplicate rejection",splits={})
    seen=set()
    for name,(count,split_seed) in SPLITS.items():
        path=data/(name+".npy");meta=data/(name+"_manifest.json")
        if meta.exists():
            info=json.loads(meta.read_text(encoding="utf-8"))
            assert path.exists() and sha_file(path)==info["sha256"]
            fingerprints=np.load(data/(name+"_fingerprints.npy"))
            assert len(fingerprints)==count
            assert not seen.intersection(fingerprints.tolist())
            seen.update(fingerprints.tolist());manifest["splits"][name]=info
            continue
        seed(split_seed);start=time.perf_counter()
        array=np.lib.format.open_memmap(path,mode="w+",dtype=np.complex64,shape=(count,8,4,60))
        fingerprints=[]
        with torch.inference_mode():
            for offset in range(0,count,64):
                size=min(64,count-offset)
                _,truth=link.draw_h(size)
                compact=truth[:,0,:,0,:,0,:].contiguous()
                expanded=compact[:,None,:,None,:,None,:].expand_as(truth)
                assert torch.allclose(truth,expanded,atol=3e-6,rtol=3e-6)
                values=compact.cpu().numpy()
                for frame in values:
                    value=hashlib.sha256(frame.tobytes()).hexdigest()
                    if value in seen: raise RuntimeError("Duplicate true channel across or within split")
                    seen.add(value);fingerprints.append(value)
                array[offset:offset+size]=values
                if offset%4096==0:
                    array.flush();event(out,"generate",split=name,frames=offset+size,total=count,
                        seconds=time.perf_counter()-start,resources=resources())
        array.flush();del array
        np.save(data/(name+"_fingerprints.npy"),np.asarray(fingerprints,dtype="U64"))
        info=dict(frames=count,seed=split_seed,shape=[count,8,4,60],dtype="complex64",
                  path=str(path.relative_to(out)),sha256=sha_file(path),
                  seconds=time.perf_counter()-start,bytes=path.stat().st_size)
        dump(meta,info);manifest["splits"][name]=info
        event(out,"split_complete",split=name,frames=count,seconds=info["seconds"])
    manifest["unique_frame_fingerprints"]=len(seen)
    assert len(seen)==sum(n for n,_ in SPLITS.values())
    manifest["all_splits_pairwise_disjoint_exact_hashes"]=True
    manifest["test_sealed_for_model_selection"]=True
    dump(complete,manifest)


@torch.inference_mode()
def validate_frmcm(link,model,pool,count):
    model.eval();rows=[]
    for index,snr in enumerate(VAL_SNRS):
        seed(2026112000+snr)
        error=ls_error=energy=0.
        for offset in range(0,count,32):
            indices=np.arange(index*count+offset,index*count+min(offset+32,count))
            full,truth=link.restore_h(pool.get(indices,link.device))
            _,_,_,y,no=link.waveform(full,snr)
            hls,_=link.ls(y,no);estimate=model(hls)
            error+=float((estimate-truth).abs().square().sum())
            ls_error+=float((hls-truth).abs().square().sum())
            energy+=float(truth.abs().square().sum())
        rows.append(dict(ebno_db=snr,nmse=error/energy,ls_nmse=ls_error/energy,
                         nmse_db=10*math.log10(error/energy),ls_nmse_db=10*math.log10(ls_error/energy)))
    return dict(selection_mean_log_nmse=float(np.mean([math.log(r["nmse"]) for r in rows])),points=rows)


def stage1(out,link,cfg):
    complete=out/"stage1_complete.json"
    if complete.exists():
        assert sha_file(out/"frmcm_best.pt")==json.loads(complete.read_text(encoding="utf-8"))["checkpoint_sha256"]
        return
    snapshot=out/"training_sources"
    if not snapshot.exists():
        snapshot.mkdir()
        for path in [Path(__file__),Path(__file__).with_name("phy.py"),PROJECT/"FRMCM.py",PROJECT/"train_frmcm_small_stage1.py"]:
            shutil.copyfile(path,snapshot/path.name)
        dump(out/"training_source_sha256.json",{p.name:sha_file(p) for p in snapshot.iterdir()})
    train,val=Pool(out,"train"),Pool(out,"validation")
    model=Estimator60(warm_start=True).to(link.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["stage1_lr"],weight_decay=cfg["stage1_weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg["stage1_steps"],eta_min=cfg["stage1_lr"]*.1)
    start=0;best=float("inf");best_step=0
    latest=out/"frmcm_latest.pt"
    if latest.exists():
        saved=load(latest);model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"]);scheduler.load_state_dict(saved["scheduler"])
        start,best,best_step=saved["step"],saved["best"],saved["best_step"]
    else:
        initial=validate_frmcm(link,model,val,cfg["stage1_validation_frames_per_snr"])
        best=initial["selection_mean_log_nmse"]
        checkpoint(out/"frmcm_best.pt",dict(model=model.state_dict(),step=0,validation=initial,
            protocol_sha256=sha_file(out/"protocol.json"),warm_start_sha256=OLD_CHECKPOINT_SHA))
        dump(out/"stage1_initial_validation.json",initial)
        event(out,"stage1_initial_validation",**initial)
    began=time.perf_counter();losses=[]
    for step in range(start+1,cfg["stage1_steps"]+1):
        seed(2026113000+step);rng=np.random.default_rng(2026113000+step)
        ebno=float(rng.uniform(*cfg["training_ebno_db"]))
        model.train()
        with torch.no_grad():
            full,truth=link.restore_h(train.get(rng.integers(0,len(train),cfg["batch_size"]),link.device))
            _,_,_,y,no=link.waveform(full,ebno)
            hls,_=link.ls(y,no)
        optimizer.zero_grad(set_to_none=True)
        estimate=model(hls)
        loss=normalized_nmse(estimate,truth)
        assert torch.isfinite(loss),"Non-finite stage1 loss"
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        assert torch.isfinite(grad)
        optimizer.step();scheduler.step()
        value=float(loss.detach());losses.append(value)
        append_csv(out/"stage1_train.csv",dict(step=step,ebno_db=ebno,nmse=value,
            ls_nmse=float(normalized_nmse(hls,truth)),lr=optimizer.param_groups[0]["lr"],seconds=time.perf_counter()-began))
        if step%50==0:
            event(out,"stage1_train",step=step,total=cfg["stage1_steps"],recent_nmse=float(np.mean(losses[-50:])),
                elapsed_seconds=time.perf_counter()-began,resources=resources())
        if step%cfg["stage1_validation_every"]==0 or step==cfg["stage1_steps"]:
            metrics=validate_frmcm(link,model,val,cfg["stage1_validation_frames_per_snr"])
            improved=metrics["selection_mean_log_nmse"]<best
            if improved:
                best,best_step=metrics["selection_mean_log_nmse"],step
                checkpoint(out/"frmcm_best.pt",dict(model=model.state_dict(),step=step,validation=metrics,
                    protocol_sha256=sha_file(out/"protocol.json"),warm_start_sha256=OLD_CHECKPOINT_SHA))
            dump(out/f"stage1_validation_{step:05d}.json",metrics)
            checkpoint(latest,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),step=step,best=best,best_step=best_step))
            event(out,"stage1_validation",step=step,selected=improved,best_step=best_step,**metrics)
    selected=load(out/"frmcm_best.pt")
    dump(complete,dict(trained_steps=cfg["stage1_steps"],best_step=selected["step"],validation=selected["validation"],
        checkpoint="frmcm_best.pt",checkpoint_sha256=sha_file(out/"frmcm_best.pt"),
        seconds_this_invocation=time.perf_counter()-began,training_pool="train",selection_pool="validation",
        test_pool_opened=False,resources=resources()))
    del train,val,model,optimizer,scheduler;gc.collect();torch.cuda.empty_cache()


def selected_frmcm(out,link):
    model=Estimator60().to(link.device)
    model.load_state_dict(load(out/"frmcm_best.pt")["model"],strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def calibrate(out,link,cfg):
    path=out/"calibration.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))["frmcm_checkpoint_sha256"]==sha_file(out/"frmcm_best.pt")
        return
    pool=Pool(out,"calibration");model=selected_frmcm(out,link);before=state_sha(model)
    rows=[];start=time.perf_counter()
    partial=out/"calibration_partial.json"
    if partial.exists():rows=json.loads(partial.read_text(encoding="utf-8"))["points"]
    for snr in SNRS:
        if any(r["ebno_db"]==snr for r in rows):continue
        seed(2026114000+snr);error=ls_error=energy=0.;coefficients=0
        for offset in range(0,len(pool),cfg["eval_batch_size"]):
            full,truth=link.restore_h(pool.get(np.arange(offset,min(offset+cfg["eval_batch_size"],len(pool))),link.device))
            _,_,_,y,no=link.waveform(full,snr)
            hls,_=link.ls(y,no);estimate=model(hls)
            error+=float((estimate-truth).abs().square().sum())
            ls_error+=float((hls-truth).abs().square().sum())
            energy+=float(truth.abs().square().sum());coefficients+=truth.numel()
            if offset%1024==0:event(out,"calibration_progress",ebno_db=snr,frames=offset+len(truth),total=len(pool))
        row=dict(ebno_db=snr,frames=len(pool),complex_coefficient_mse=error/coefficients,
            nmse=error/energy,nmse_db=10*math.log10(error/energy),ls_nmse_db=10*math.log10(ls_error/energy))
        rows.append(row);dump(partial,dict(points=rows));event(out,"calibration_point",**row)
    assert state_sha(model)==before
    dump(path,dict(points=rows,frmcm_checkpoint_sha256=sha_file(out/"frmcm_best.pt"),frmcm_state_sha256=before,
        error_variance="One scalar mean complex-coefficient MSE per SNR, over all 60 valid bins",
        interpolation="Log-linear interpolation of frozen MSE table for continuous training SNR",
        split="calibration",test_pool_opened=False,seconds=time.perf_counter()-start))
    del model,pool;gc.collect();torch.cuda.empty_cache()


def calibrated_variance(out):
    values=json.loads((out/"calibration.json").read_text(encoding="utf-8"))
    rows=sorted(values["points"],key=lambda r:r["ebno_db"])
    x=[r["ebno_db"] for r in rows];y=np.log([r["complex_coefficient_mse"] for r in rows])
    return lambda snr:float(np.exp(np.interp(snr,x,y)))


@torch.inference_mode()
def validate_neural(link,model,receiver,pool,variance,count):
    model.eval();receiver.eval();rows=[]
    for index,snr in enumerate(VAL_SNRS):
        seed(2026115000+snr);bce_sum=0.;coded_count=0;pre_sum=post_sum=blocks=0
        for offset in range(0,count,32):
            indices=np.arange(2048+index*count+offset,2048+index*count+min(offset+32,count))
            full,_=link.restore_h(pool.get(indices,link.device))
            b,c,standard,y,no=link.waveform(full,snr)
            hls,_=link.ls(y,no);estimate=model(hls)
            learned=link.learned_y(c,standard,y,full,receiver)
            logits=link.llr(learned,estimate,variance(snr),no,receiver)
            bce_sum+=float(F.binary_cross_entropy_with_logits(logits,c,reduction="sum"));coded_count+=c.numel()
            pre,post=link.errors(b,c,logits)
            pre_sum+=int(pre.sum());post_sum+=int(post.sum());blocks+=int((post>0).sum())
        rows.append(dict(ebno_db=snr,frames=count,bce=bce_sum/coded_count,pre_ber=pre_sum/(count*4*link.n),
                         post_ber=post_sum/(count*4*link.k),bler=blocks/(count*4)))
    return dict(selection_mean_bce=float(np.mean([r["bce"] for r in rows])),points=rows)


def stage2(out,link,cfg):
    complete=out/"stage2_complete.json"
    if complete.exists():
        assert sha_file(out/"receiver_best.pt")==json.loads(complete.read_text(encoding="utf-8"))["checkpoint_sha256"]
        return
    train,val=Pool(out,"train"),Pool(out,"validation")
    model=selected_frmcm(out,link);frmcm_hash=state_sha(model);variance=calibrated_variance(out)
    seed(2026116000);receiver=LearnedReceiver(link.mapper.constellation.points).to(link.device)
    optimizer=torch.optim.Adam([dict(params=receiver.neural.parameters(),lr=cfg["stage2_neural_lr"]),
        dict(params=[receiver.raw_points],lr=cfg["stage2_constellation_lr"])],weight_decay=0.)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg["stage2_steps"],eta_min=1e-5)
    start=0;best=float("inf");best_step=0;latest=out/"receiver_latest.pt"
    if latest.exists():
        saved=load(latest);receiver.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"]);scheduler.load_state_dict(saved["scheduler"])
        start,best,best_step=saved["step"],saved["best"],saved["best_step"]
    began=time.perf_counter();losses=[]
    for step in range(start+1,cfg["stage2_steps"]+1):
        seed(2026117000+step);rng=np.random.default_rng(2026117000+step)
        ebno=float(rng.uniform(*cfg["training_ebno_db"]));receiver.train()
        with torch.no_grad():
            full,_=link.restore_h(train.get(rng.integers(0,len(train),cfg["batch_size"]),link.device))
            b,c,standard,y,no=link.waveform(full,ebno)
            hls,_=link.ls(y,no);estimate=model(hls)
        optimizer.zero_grad(set_to_none=True)
        learned=link.learned_y(c,standard,y,full,receiver)
        logits=link.llr(learned,estimate,variance(ebno),no,receiver)
        loss=F.binary_cross_entropy_with_logits(logits,c)
        assert torch.isfinite(loss),"Non-finite joint coded-bit BCE"
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(receiver.parameters(),5.)
        assert torch.isfinite(grad)
        assert all(p.grad is None for p in model.parameters())
        optimizer.step();scheduler.step();value=float(loss.detach());losses.append(value)
        append_csv(out/"stage2_train.csv",dict(step=step,ebno_db=ebno,bce=value,
            neural_lr=optimizer.param_groups[0]["lr"],constellation_lr=optimizer.param_groups[1]["lr"],
            seconds=time.perf_counter()-began))
        if step%50==0:event(out,"stage2_train",step=step,total=cfg["stage2_steps"],recent_bce=float(np.mean(losses[-50:])),
            elapsed_seconds=time.perf_counter()-began,resources=resources())
        if step%cfg["stage2_validation_every"]==0 or step==cfg["stage2_steps"]:
            assert state_sha(model)==frmcm_hash,"FRMCM changed during frozen phase"
            metrics=validate_neural(link,model,receiver,val,variance,cfg["stage2_validation_frames_per_snr"])
            improved=metrics["selection_mean_bce"]<best
            if improved:
                best,best_step=metrics["selection_mean_bce"],step
                checkpoint(out/"receiver_best.pt",dict(model=receiver.state_dict(),step=step,validation=metrics,
                    frmcm_state_sha256=frmcm_hash,frmcm_checkpoint_sha256=sha_file(out/"frmcm_best.pt"),
                    calibration_sha256=sha_file(out/"calibration.json"),protocol_sha256=sha_file(out/"protocol.json")))
            dump(out/f"stage2_validation_{step:05d}.json",metrics)
            checkpoint(latest,dict(model=receiver.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                step=step,best=best,best_step=best_step,frmcm_state_sha256=frmcm_hash))
            event(out,"stage2_validation",step=step,selected=improved,best_step=best_step,**metrics)
    assert state_sha(model)==frmcm_hash
    selected=load(out/"receiver_best.pt");receiver.load_state_dict(selected["model"])
    points=receiver.points().detach()
    assert abs(float(points.abs().square().mean())-1)<1e-5 and float(points.mean().abs())<1e-5
    dump(out/"learned_constellation.json",dict(points=[[float(p.real),float(p.imag)] for p in points],
        labels=[[(i>>j)&1 for j in range(5,-1,-1)] for i in range(64)],
        mean_power=float(points.abs().square().mean()),mean_abs=float(points.mean().abs())))
    dump(complete,dict(trained_steps=cfg["stage2_steps"],best_step=selected["step"],validation=selected["validation"],
        checkpoint="receiver_best.pt",checkpoint_sha256=sha_file(out/"receiver_best.pt"),frmcm_frozen_state_sha256=frmcm_hash,
        frmcm_unchanged=True,test_pool_opened=False,seconds_this_invocation=time.perf_counter()-began,resources=resources()))
    del train,val,model,receiver,optimizer,scheduler;gc.collect();torch.cuda.empty_cache()


def intervals(pre,post,link,snr):
    # Resample complete MIMO frames: four stream errors are correlated.
    values=np.stack([pre.sum(-1)/(4*link.n),post.sum(-1)/(4*link.k),
                     (post>0).mean(-1)],axis=-1).transpose(1,0,2)
    rng=np.random.default_rng(2026119000+snr);samples=[]
    for _ in range(100):
        ids=rng.integers(0,len(values),size=(10,len(values)))
        samples.append(values[ids].mean(1))
    limits=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
    return [{name:limits[:,i,j].tolist() for j,name in enumerate(["pre_ber_95pct","post_ber_95pct","bler_95pct"])}
            for i in range(len(NAMES))]


def draw_figures(out,rows,link,receiver):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":11,"svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False})
    labels={"perfect":"Perfect CSI + Gray 64-QAM + APP","LS+fixed":"LS + Gray 64-QAM + APP",
            "fixed":"FRMCM + Gray 64-QAM + APP","trained":"FRMCM + learned 64 points + NeuralDemapper",
            "LS+trn":"LS + learned 64 points + NeuralDemapper"}
    colors={"perfect":"#222222","LS+fixed":"#888888","fixed":"#2166ac","trained":"#b2182b","LS+trn":"#4d9221"}
    markers={"perfect":"v","LS+fixed":"s","fixed":"D","trained":"o","LS+trn":"^"}
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for ax,metric,title in zip(axes,["pre_ber","post_ber","bler"],["Pre-decoding BER","Post-decoding BER","BLER"]):
        for name in NAMES:
            selected=sorted([r for r in rows if r["receiver"]==name],key=lambda r:r["ebno_db"])
            ax.semilogy([r["ebno_db"] for r in selected],[r[metric] for r in selected],
                marker=markers[name],color=colors[name],markersize=4,linewidth=1.6,label=labels[name])
        ax.set(xlabel=r"$E_b/N_0$ (dB)",ylabel=title,title=title,xticks=SNRS,xlim=(-.5,20.5))
        ax.grid(True,which="both",alpha=.25)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="lower center",ncol=2,frameon=False,fontsize=9)
    fig.suptitle("Retrained receivers | CDL-A, FFT 72 / 60 active, 4 streams / 8 RX, rate-1/2 LDPC")
    fig.tight_layout(rect=(0,.17,1,.91))
    for ext in ["png","svg","pdf"]:fig.savefig(out/("five_receivers."+ext),dpi=220,facecolor="white")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,5.2))
    for name in NAMES:
        selected=sorted([r for r in rows if r["receiver"]==name],key=lambda r:r["ebno_db"])
        ax.semilogy([r["ebno_db"] for r in selected],[r["post_ber"] for r in selected],
            marker=markers[name],color=colors[name],label=labels[name],linewidth=1.6,markersize=4)
    ax.set(xlabel=r"$E_b/N_0$ (dB)",ylabel="Post-decoding BER",xticks=SNRS,xlim=(-.5,20.5))
    ax.grid(True,which="both",alpha=.25);ax.legend(fontsize=8,loc="lower left")
    ax.set_title("64-QAM / learned 64 points, rate-1/2 LDPC, CDL-A")
    fig.tight_layout()
    for ext in ["png","svg","pdf"]:fig.savefig(out/("figure5_candidate_post_ber."+ext),dpi=240,facecolor="white")
    plt.close(fig)
    standard=link.mapper.constellation.points.detach().cpu().numpy()
    learned=receiver.points().detach().cpu().numpy()
    fig,axes=plt.subplots(1,2,figsize=(9,4.5))
    for ax,points,title in zip(axes,[standard,learned],["Official Gray 64-QAM","Learned 64-point constellation"]):
        ax.scatter(points.real,points.imag,s=22)
        ax.set(xlabel="In-phase",ylabel="Quadrature",title=title,aspect="equal",xlim=(-1.7,1.7),ylim=(-1.7,1.7))
        ax.grid(True,alpha=.25)
    fig.tight_layout();fig.savefig(out/"constellations.png",dpi=220,facecolor="white");plt.close(fig)


def audit(out,rows,cfg,link):
    assert len(rows)==55 and {(r["receiver"],r["ebno_db"]) for r in rows}=={(n,s) for n in NAMES for s in SNRS}
    lock=json.loads((out/"evaluation_lock.json").read_text(encoding="utf-8"))
    for name,value in lock["frozen_artifacts_sha256"].items():assert sha_file(out/name)==value,name
    manifest=json.loads((out/"data_manifest.json").read_text(encoding="utf-8"))
    seen=set()
    for split,info in manifest["splits"].items():
        assert sha_file(out/info["path"])==info["sha256"],split
        fingerprints=np.load(out/"data"/(split+"_fingerprints.npy")).tolist()
        assert len(set(fingerprints))==info["frames"] and not seen.intersection(fingerprints)
        seen.update(fingerprints)
    for snr in SNRS:
        raw=np.load(out/f"per_frame_errors_{snr:02d}db.npz")
        assert raw["receivers"].tolist()==NAMES
        pre,post=raw["pre_bit_errors"],raw["post_bit_errors"]
        assert pre.shape==post.shape and pre.shape[0]==5 and pre.shape[2]==4
        assert ((pre>=0)&(pre<=link.n)).all() and ((post>=0)&(post<=link.k)).all()
        frames=pre.shape[1]
        assert cfg["evaluation"]["min_frames"]<=frames<=cfg["evaluation"]["max_frames"]
        for i,name in enumerate(NAMES):
            row=next(r for r in rows if r["ebno_db"]==snr and r["receiver"]==name)
            assert row["frames"]==frames and row["codewords"]==frames*4
            assert row["pre_bit_errors"]==int(pre[i].sum()) and row["post_bit_errors"]==int(post[i].sum())
            assert row["block_errors"]==int((post[i]>0).sum())
            assert row["pre_ber"]==int(pre[i].sum())/(frames*4*link.n)
            assert row["post_ber"]==int(post[i].sum())/(frames*4*link.k)
            assert row["bler"]==int((post[i]>0).sum())/(frames*4)
        assert frames==cfg["evaluation"]["max_frames"] or all(int((post[i]>0).sum())>=1000 for i in range(5))
    assert sha_file(OLD_CHECKPOINT)==OLD_CHECKPOINT_SHA
    training_hashes=json.loads((out/"training_source_sha256.json").read_text(encoding="utf-8"))
    for name,value in training_hashes.items():assert sha_file(out/"training_sources"/name)==value
    for name in ["phy.py","pipeline.py"]:assert sha_file(out/name)==training_hashes[name]
    for name in ["FRMCM.py","train_frmcm_small_stage1.py"]:assert sha_file(PROJECT/name)==training_hashes[name]
    original_sources=json.loads((out/"source_sha256.json").read_text(encoding="utf-8"))
    for name,value in original_sources.items():
        if "/vendor/sionna/" in name.replace("\\","/"):assert sha_file(ROOT/name)==value
    stage1_info=json.loads((out/"stage1_complete.json").read_text(encoding="utf-8"))
    stage2_info=json.loads((out/"stage2_complete.json").read_text(encoding="utf-8"))
    assert stage1_info["trained_steps"]==cfg["stage1_steps"] and stage2_info["trained_steps"]==cfg["stage2_steps"]
    assert not stage1_info["test_pool_opened"] and not stage2_info["test_pool_opened"] and stage2_info["frmcm_unchanged"]
    best1=load(out/"frmcm_best.pt");best2=load(out/"receiver_best.pt")
    all1=[(p,int(p.stem.split("_")[-1])) for p in out.glob("stage1_validation_*.json")]
    candidates=[(json.loads(p.read_text(encoding="utf-8"))["selection_mean_log_nmse"],step) for p,step in all1]
    candidates.append((json.loads((out/"stage1_initial_validation.json").read_text(encoding="utf-8"))["selection_mean_log_nmse"],0))
    assert best1["step"]==min(candidates)[1]
    candidates2=[(json.loads(p.read_text(encoding="utf-8"))["selection_mean_bce"],int(p.stem.split("_")[-1]))
                 for p in out.glob("stage2_validation_*.json")]
    assert best2["step"]==min(candidates2)[1]
    checks=dict(all_55_results_present=True,metrics_recomputed_from_raw_errors=True,
        all_five_receivers_share_mimo_frames_bits_channels_and_standardized_noise=True,
        four_channel_splits_pairwise_disjoint=True,channel_data_file_hashes_unchanged=True,
        selected_checkpoints_are_validation_minima=True,full_training_step_counts_verified=True,
        frozen_artifacts_unchanged_during_test=True,old_checkpoint_unchanged=True,
        training_and_evaluation_source_snapshots_verified=True,test_not_used_for_selection_or_calibration=True)
    dump(out/"verification.json",dict(checks=checks,requirements_completed=6,results_rows=55,
        test_channels=manifest["splits"]["test"]["frames"],unique_channels=len(seen),resources=resources()))


def write_report(out,rows):
    s1=json.loads((out/"stage1_complete.json").read_text(encoding="utf-8"))
    s2=json.loads((out/"stage2_complete.json").read_text(encoding="utf-8"))
    lines=["# Strict Sionna 72/60 retraining results","",
        "CDL-A, 100 ns, static 4 TX / 8 RX / 4 streams, FFT72/active60, 14 OFDM symbols, 15 kHz, CP6, official pilots [2,11].",
        "Official Eb/N0 energy conversion, rate-1/2 5G LDPC (n=4320, k=2160 per stream), official LMMSE and APP for standard constellations.",
        "",f"FRMCM: {s1['trained_steps']} fine-tuning steps; validation-selected step {s1['best_step']}.",
        f"Frozen-FRMCM joint constellation/NeuralDemapper: {s2['trained_steps']} steps; validation-selected step {s2['best_step']}.",
        "Calibration uses a separate channel split; final test is held out until all weights and calibration are frozen.",
        "", "| Eb/N0 (dB) | Receiver | Pre-decoding BER | Post-decoding BER | BLER | Frames |",
        "|---:|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['ebno_db']} | {row['receiver']} | {row['pre_ber']:.8g} | {row['post_ber']:.8g} | {row['bler']:.8g} | {row['frames']} |")
    lines.extend(["","All metrics above are fractions, not percentages. Pre BER counts encoded bits; post BER counts information bits; BLER counts a stream codeword.",
        "Frame-bootstrap 95% intervals, paired raw error counts, frozen artifact hashes, and verification are in results.json and verification.json.",
        "The two learned-constellation configurations share exactly the same trained constellation and neural demapper; only channel estimates/uncertainty differ.",
        "Perfect CSI uses standard Gray 64-QAM, so it is a channel-information reference and not a bound for a different learned constellation.",
        "Sionna 2.2.0 official sources run eagerly on existing PyTorch 2.5.1; this is older than the recommended PyTorch 2.9 environment.",
        "The linked tutorial publishes QPSK; these are 64-QAM extension results and should not be described as its published QPSK scores.",
        "Report main.tex/main.pdf are not modified. figure5_candidate_post_ber is a separately generated candidate with an explicit coded-BER axis.",""])
    (out/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")


@torch.inference_mode()
def evaluate(out,link,cfg):
    if (out/"completion.json").exists():return
    model=selected_frmcm(out,link);saved=load(out/"receiver_best.pt")
    receiver=LearnedReceiver(link.mapper.constellation.points).to(link.device)
    receiver.load_state_dict(saved["model"],strict=True);receiver.eval().requires_grad_(False)
    variance=calibrated_variance(out)
    artifacts=["frmcm_best.pt","receiver_best.pt","calibration.json","protocol.json","data_manifest.json"]
    lock=dict(frozen_artifacts_sha256={p:sha_file(out/p) for p in artifacts},
              frmcm_state_sha256=state_sha(model),receiver_state_sha256=state_sha(receiver),
              access_order="Test pool opened only after both training stages and independent calibration completed")
    path=out/"evaluation_lock.json"
    if path.exists():assert json.loads(path.read_text(encoding="utf-8"))==lock
    else:dump(path,lock)
    pool=Pool(out,"test",allow_test=True);rows=[]
    partial=out/"evaluation_partial";partial.mkdir(exist_ok=True)
    for snr in SNRS:
        result_path=out/f"point_{snr:02d}db.json"
        if result_path.exists():rows.extend(json.loads(result_path.read_text(encoding="utf-8"))["rows"]);continue
        pre_arrays=[];post_arrays=[];frames=0;began=time.perf_counter()
        noise_value=float(ebnodb2no(torch.tensor(float(snr),device=link.device),6,.5,link.rg))
        resume=partial/f"counts_{snr:02d}db.npz"
        if resume.exists():
            with np.load(resume) as raw:
                pre_arrays=[raw["pre_bit_errors"]];post_arrays=[raw["post_bit_errors"]]
                frames=pre_arrays[0].shape[1]
        totals=np.stack([(np.concatenate(post_arrays,axis=1)>0).sum(axis=(1,2)) if post_arrays else np.zeros(5,dtype=np.int64)])[0]
        while frames<cfg["evaluation"]["max_frames"]:
            if frames>=cfg["evaluation"]["min_frames"] and (totals>=1000).all():break
            size=min(cfg["eval_batch_size"],len(pool)-frames)
            seed(2026118000+snr*100000+frames)
            full,truth=link.restore_h(pool.get(np.arange(frames,frames+size),link.device))
            b,c,standard,y,no=link.waveform(full,snr)
            hls,ls_err=link.ls(y,no);estimate=model(hls)
            learned=link.learned_y(c,standard,y,full,receiver)
            if frames==0:
                learned_ls,_=link.ls(learned,no);assert torch.equal(learned_ls,hls)
            pre_batch=[];post_batch=[]
            for name,received,h,var,neural in [
                ("perfect",y,truth,0.,None),("LS+fixed",y,hls,ls_err,None),
                ("fixed",y,estimate,variance(snr),None),("trained",learned,estimate,variance(snr),receiver),
                ("LS+trn",learned,hls,ls_err,receiver)]:
                pre,post=link.errors(b,c,link.llr(received,h,var,no,neural))
                pre_batch.append(pre);post_batch.append(post)
            pre_batch,post_batch=np.stack(pre_batch),np.stack(post_batch)
            pre_arrays.append(pre_batch);post_arrays.append(post_batch);frames+=size
            totals+=(post_batch>0).sum(axis=(1,2))
            if frames%640==0 or frames==cfg["evaluation"]["max_frames"] or ((totals>=1000).all() and frames>=2560):
                np.savez_compressed(resume,pre_bit_errors=np.concatenate(pre_arrays,axis=1),
                    post_bit_errors=np.concatenate(post_arrays,axis=1))
                event(out,"evaluation",ebno_db=snr,frames=frames,block_errors=dict(zip(NAMES,map(int,totals))),
                    seconds=time.perf_counter()-began,resources=resources())
        pre,post=np.concatenate(pre_arrays,axis=1),np.concatenate(post_arrays,axis=1)
        raw_path=out/f"per_frame_errors_{snr:02d}db.npz"
        np.savez_compressed(raw_path,receivers=np.asarray(NAMES),pre_bit_errors=pre,post_bit_errors=post)
        bounds=intervals(pre,post,link,snr);point=[]
        for i,name in enumerate(NAMES):
            row=dict(receiver=name,ebno_db=snr,frames=frames,codewords=4*frames,
                coded_bits=4*frames*link.n,information_bits=4*frames*link.k,
                pre_bit_errors=int(pre[i].sum()),post_bit_errors=int(post[i].sum()),block_errors=int((post[i]>0).sum()),
                pre_ber=int(pre[i].sum())/(4*frames*link.n),post_ber=int(post[i].sum())/(4*frames*link.k),
                bler=int((post[i]>0).sum())/(4*frames),confidence=bounds[i],noise_variance=noise_value,
                frmcm_error_variance=variance(snr),raw_counts=raw_path.name,
                stop_reason="all_receivers_reached_target" if (totals>=1000).all() else "max_frames")
            point.append(row);event(out,"evaluation_point_complete",**{k:v for k,v in row.items() if k!="confidence"})
        dump(result_path,dict(rows=point,raw_sha256=sha_file(raw_path)));rows.extend(point)
        dump(out/"results_partial.json",dict(results=rows))
    assert state_sha(model)==lock["frmcm_state_sha256"] and state_sha(receiver)==lock["receiver_state_sha256"]
    dump(out/"results.json",dict(status="complete",protocol="protocol.json",results=rows))
    fields=[k for k in rows[0] if k!="confidence"]
    with (out/"results.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:v for k,v in r.items() if k!="confidence"} for r in rows)
    draw_figures(out,rows,link,receiver);audit(out,rows,cfg,link);write_report(out,rows)
    dump(out/"completion.json",dict(status="complete",stages_completed=6,configurations=NAMES,snrs_db=SNRS,
        result_rows=len(rows),verification_sha256=sha_file(out/"verification.json"),results_sha256=sha_file(out/"results.json"),
        report_modified=False,resources=resources()))
    event(out,"complete",result_rows=len(rows),resources=resources())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=["preflight","generate","stage1","calibrate","stage2","evaluate","all"],default="all")
    parser.add_argument("--stage1-steps",type=int,default=6000)
    parser.add_argument("--stage2-steps",type=int,default=8000)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--eval-batch-size",type=int,default=32)
    args=parser.parse_args();out=resolve_output(args.out);out.mkdir(parents=True,exist_ok=True)
    initialize();cfg=configuration(args,out);link=Link("cuda:0")
    event(out,"start",requested_phase=args.phase,resources=resources())
    preflight(out,link,cfg)
    if args.phase=="preflight":return
    generate(out,link,cfg)
    if args.phase=="generate":return
    # Training and evaluation functions are defined below, sharing this exact Link.
    stage1(out,link,cfg)
    if args.phase=="stage1":return
    calibrate(out,link,cfg)
    if args.phase=="calibrate":return
    stage2(out,link,cfg)
    if args.phase=="stage2":return
    evaluate(out,link,cfg)


if __name__=="__main__":main()
