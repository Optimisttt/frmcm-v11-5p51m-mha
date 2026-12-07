"""Reusable V11 calibration and receiver training stages for the original MHA."""
from v11_paths import configure_runtime,resolve_output,WORKSPACE_ROOT
RUNTIME=configure_runtime()
from e_workspace_guard import install,report as write_report,check as check_write
install()
import argparse,copy,csv,gc,hashlib,json,math,os,random,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import run_strict_part3 as part3
import phy
import pipeline as original

SOURCE=part3.SOURCE
SNRS=list(range(0,21,2))
VAL_SNRS=[0,4,8,12,16,20]
PROJECT=Path(__file__).resolve().parent

def dump(path,value):part3.dump(path,value)
def read(path):return part3.read(path)
def save(path,value):part3.save(path,value)
def load(path):return part3.load(path)
def emit(out,phase,**kw):
    row=dict(phase=phase,pid=os.getpid(),**kw)
    dump(out/"progress.json",row);print(json.dumps(row),flush=True)
def append(path,row):part3.append(path,row)
def pool(split):return part3.Pool(SOURCE,split)
def front(warm=False):raise RuntimeError("Install the original MHA factory before training")
def selected_front(out,device):
    model=front(False).to(device)
    model.load_state_dict(load(out/"frmcm_best.pt")["model"],strict=True)
    return model.eval().requires_grad_(False)
def rng_state():
    return dict(torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all(),
                numpy=np.random.get_state(),python=random.getstate())
def head_values(model):
    return {name:value.detach().cpu().tolist() for name,value in model.named_parameters()
            if name.endswith(("Wq_scale","Wk_scale","Wv_scale"))}
def resources():return part3.resources()

def count_operations(model,x):
    linear=[];attention=[];handles=[]
    for name,module in model.named_modules():
        if isinstance(module,nn.Linear):
            def hook(module,inputs,output,name=name):
                linear.append(dict(name=name,weight_shape=list(module.weight.shape),
                    input_shape=list(inputs[0].shape),macs=inputs[0].numel()*module.out_features))
            handles.append(module.register_forward_hook(hook))
        if type(module).__name__ in ("MaskedCausalAttention","SharedProjectionAttention"):
            def ahook(module,inputs):
                b,n,d=inputs[0].shape
                attention.append(2*b*n*n*d)
            handles.append(module.register_forward_pre_hook(ahook))
    with torch.no_grad():model(x)
    for h in handles:h.remove()
    return dict(parameters=sum(p.numel() for p in model.parameters()),linear_layers=len(linear),
        linear_macs=sum(r["macs"] for r in linear),attention_qk_av_macs=sum(attention),
        main_matrix_macs=sum(r["macs"] for r in linear)+sum(attention),linears=linear,
        scope="batch1; excludes normalization, scalar scaling, RoPE, softmax and other elementwise operators")

@torch.no_grad()
def calibrate(out,link):
    if (out/"calibration.json").exists():
        assert read(out/"calibration.json")["frmcm_checkpoint_sha256"]==part3.sha_file(out/"frmcm_best.pt");return
    data=pool("calibration");model=selected_front(out,link.device);before=part3.state_sha(model)
    rows=read(out/"calibration_partial.json")["points"] if (out/"calibration_partial.json").exists() else []
    began=time.perf_counter()
    for snr in SNRS:
        if any(r["ebno_db"]==snr for r in rows):continue
        part3.seed(2026114000+snr);error=ls_error=energy=0.;coefficients=0
        for offset in range(0,len(data),32):
            full,truth=link.restore_h(data.get(np.arange(offset,min(offset+32,len(data))),link.device))
            _,_,_,y,no=link.waveform(full,snr);hls=link.ls(y,no)[0];estimate=model(hls)
            error+=float((estimate-truth).abs().square().sum());energy+=float(truth.abs().square().sum())
            ls_error+=float((hls-truth).abs().square().sum());coefficients+=truth.numel()
            if offset%1024==0:emit(out,"calibration_progress",ebno_db=snr,frames=offset+len(truth),total=len(data))
        row=dict(ebno_db=snr,frames=len(data),complex_coefficient_mse=error/coefficients,
                 nmse=error/energy,nmse_db=10*math.log10(error/energy),ls_nmse_db=10*math.log10(ls_error/energy))
        rows.append(row);dump(out/"calibration_partial.json",dict(points=rows));emit(out,"calibration_point",**row)
    assert part3.state_sha(model)==before
    dump(out/"calibration.json",dict(points=rows,frmcm_checkpoint_sha256=part3.sha_file(out/"frmcm_best.pt"),
        frmcm_state_sha256=before,split="calibration",test_pool_opened=False,
        error_variance="mean complex-coefficient residual MSE on 60 active bins",
        interpolation="log-linear",seconds=time.perf_counter()-began))
    del data,model;gc.collect();torch.cuda.empty_cache()

def train_stage2(out,link,cfg):
    if (out/"stage2_complete.json").exists():
        assert read(out/"stage2_complete.json")["checkpoint_sha256"]==part3.sha_file(out/"receiver_best.pt");return
    data,val=pool("train"),pool("validation")
    model=selected_front(out,link.device);frozen=part3.state_sha(model)
    variance=original.calibrated_variance(out)
    part3.seed(2026116000)
    receiver=part3.LearnedReceiver(link.mapper.constellation.points).to(link.device)
    optimizer=torch.optim.Adam([dict(params=receiver.neural.parameters(),lr=1e-3),
        dict(params=[receiver.raw_points],lr=1e-4)],weight_decay=0.)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=8000,eta_min=1e-5)
    latest=out/"receiver_latest.pt";start=0;best=float("inf");best_step=0
    if latest.exists():
        ck=load(latest);receiver.load_state_dict(ck["model"],strict=True)
        optimizer.load_state_dict(ck["optimizer"]);scheduler.load_state_dict(ck["scheduler"])
        start,best,best_step=ck["step"],ck["best"],ck["best_step"]
        assert ck["frmcm_state_sha256"]==frozen
    began=time.perf_counter();recent=[]
    for step in range(start+1,8001):
        part3.seed(2026117000+step);rng=np.random.default_rng(2026117000+step)
        snr=float(rng.uniform(0,20));receiver.train()
        with torch.no_grad():
            full,_=link.restore_h(data.get(rng.integers(0,len(data),8),link.device))
            b,c,standard,y,no=link.waveform(full,snr);estimate=model(link.ls(y,no)[0])
        optimizer.zero_grad(set_to_none=True)
        learned=link.learned_y(c,standard,y,full,receiver)
        logits=link.llr(learned,estimate,variance(snr),no,receiver)
        loss=F.binary_cross_entropy_with_logits(logits,c);assert torch.isfinite(loss)
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(receiver.parameters(),5.)
        assert torch.isfinite(grad) and all(p.grad is None for p in model.parameters())
        optimizer.step();scheduler.step();recent.append(float(loss.detach()))
        append(out/"stage2_train.csv",dict(step=step,ebno_db=snr,bce=float(loss.detach()),
            neural_lr=optimizer.param_groups[0]["lr"],constellation_lr=optimizer.param_groups[1]["lr"],
            seconds=time.perf_counter()-began))
        if step%50==0:
            emit(out,"stage2_train",step=step,total=8000,recent_bce=float(np.mean(recent[-50:])),
                 seconds=time.perf_counter()-began,resources=resources())
        if step%500==0:
            assert part3.state_sha(model)==frozen
            metrics=original.validate_neural(link,model,receiver,val,variance,128)
            if metrics["selection_mean_bce"]<best:
                best,best_step=metrics["selection_mean_bce"],step
                save(out/"receiver_best.pt",dict(model=receiver.state_dict(),step=step,validation=metrics,
                    frmcm_state_sha256=frozen,calibration_sha256=part3.sha_file(out/"calibration.json")))
            dump(out/f"stage2_validation_{step:05d}.json",metrics)
            save(latest,dict(model=receiver.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),step=step,best=best,best_step=best_step,
                frmcm_state_sha256=frozen,rng=rng_state()))
            emit(out,"stage2_validation",step=step,best_step=best_step,**metrics)
    chosen=load(out/"receiver_best.pt");receiver.load_state_dict(chosen["model"],strict=True)
    points=receiver.points().detach()
    assert abs(float(points.abs().square().mean())-1)<1e-5 and float(points.mean().abs())<1e-5
    assert part3.state_sha(model)==frozen
    dump(out/"learned_constellation.json",dict(points=[[float(p.real),float(p.imag)] for p in points],
        labels=[[(i>>j)&1 for j in range(5,-1,-1)] for i in range(64)],
        mean_power=float(points.abs().square().mean()),mean_abs=float(points.mean().abs())))
    dump(out/"stage2_complete.json",dict(trained_steps=8000,best_step=chosen["step"],
        validation=chosen["validation"],checkpoint_sha256=part3.sha_file(out/"receiver_best.pt"),
        frmcm_frozen_state_sha256=frozen,frmcm_unchanged=True,test_pool_opened=False,
        seconds=time.perf_counter()-began))
    del model,receiver,optimizer,scheduler,data,val;gc.collect();torch.cuda.empty_cache()

def train_stage3(out,link,cfg):
    model=selected_front(out,link.device)
    receiver=part3.LearnedReceiver(link.mapper.constellation.points).to(link.device)
    receiver.load_state_dict(load(out/"receiver_best.pt")["model"],strict=True)
    receiver.eval().requires_grad_(False)
    variance=original.calibrated_variance(out)
    part3.seed(2026111013)
    backend=part3.make_backend(receiver,link.device)
    part3.preflight(out,link,model,receiver,backend,variance,cfg)
    emit(out,"stage3_begin",steps=8000,batch_size=8)
    part3.train(out,link,model,receiver,backend,variance,cfg)
    completion=read(out/"training_complete.json")
    assert completion["trained_steps"]==8000
    dump(out/"stage3_complete.json",completion)
    return model,receiver,backend,variance

def verify_training(out):
    expected={"stage1_train.csv":6000,"stage2_train.csv":8000,"training.csv":8000}
    verified={}
    for filename,total in expected.items():
        with (out/filename).open(encoding="utf-8",newline="") as fp:rows=list(csv.DictReader(fp))
        steps=[int(row["step"]) for row in rows]
        assert steps==list(range(1,total+1)),(filename,len(rows),steps[-1])
        verified[filename]=dict(rows=len(rows),first_step=1,last_step=total)
    s1=read(out/"stage1_complete.json");s2=read(out/"stage2_complete.json");s3=read(out/"stage3_complete.json")
    scores1=[(read(out/"stage1_initial_validation.json")["selection_mean_log_nmse"],0)]
    scores1 += [(read(path)["selection_mean_log_nmse"],int(path.stem.split("_")[-1])) for path in out.glob("stage1_validation_*.json")]
    scores2=[(read(path)["selection_mean_bce"],int(path.stem.split("_")[-1])) for path in out.glob("stage2_validation_*.json")]
    scores3=[(read(path)["selection_mean_bce"],int(path.stem.split("_")[-1])) for path in out.glob("validation_*.json")]
    assert (s1["validation"]["selection_mean_log_nmse"],s1["best_step"])==min(scores1)
    assert (s2["validation"]["selection_mean_bce"],s2["best_step"])==min(scores2)
    assert (s3["selection_mean_bce"],s3["selected_step"])==min(scores3)
    calibration=read(out/"calibration.json")
    assert len(calibration["points"])==11 and all(r["frames"]==4096 for r in calibration["points"])
    assert calibration["frmcm_checkpoint_sha256"]==part3.sha_file(out/"frmcm_best.pt")
    assert s2["frmcm_frozen_state_sha256"]==calibration["frmcm_state_sha256"]
    assert s3["frozen_states"]["frmcm"]==calibration["frmcm_state_sha256"]
    proto=read(out/"protocol.json")
    for path,expected_hash in proto["source_sha256"].items():assert part3.sha_file(Path(path))==expected_hash,path
    for entry in proto["reused_data"].values():assert part3.sha_file(Path(entry["path"]))==entry["sha256"]
    verification=dict(passed=True,complete_training_steps_verified=verified,all_validation_minima_verified=True,
        independent_calibration_4096_frames_each_11_points=True,
        frozen_frontend_and_constellation_verified=True,teacher_used=False,quantization=False,
        original_sources_and_training_data_unchanged=True,test_pool_opened=False)
    dump(out/"TRAINING_VERIFICATION.json",verification)
    return verification

