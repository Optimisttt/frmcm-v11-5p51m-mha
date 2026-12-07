"""Full supervised V11 training of the original-MHA 5.51M FRMCM."""
from v11_paths import configure_runtime, resolve_output, WORKSPACE_ROOT
RUNTIME=configure_runtime()
import e_workspace_guard as guard
guard.install()
import argparse,csv,gc,json,math,shutil,time
from pathlib import Path
import v11_training_stages as common
import run_strict_part3 as p3
import phy
import pipeline as original
import numpy as np
import torch
from v11_frmcm_5p51m import FRMCM5p51MEstimator,MODEL_CONFIG,EXPECTED_PARAMETERS,load_fp32_state_dict

PROJECT=Path(__file__).resolve().parent
INIT=WORKSPACE_ROOT/'checkpoints'
INIT_FILE=INIT/'frmcm_5p51m_fp32_init.pt'
INIT_SHA='62c88b49a3e492e8b096708e0321d9f8aa3ab21c015de615a721ade53c6fa132'
SOURCE=p3.SOURCE

def front(warm=False):
    return load_fp32_state_dict(INIT_FILE) if warm else FRMCM5p51MEstimator().float()
common.front=front

def prepare(out):
    cfg=dict(architecture=MODEL_CONFIG['architecture'],stage1_steps=6000,stage2_steps=8000,batch_size=8,
        stage1_lr=3e-4,stage1_weight_decay=1e-4,stage2_neural_lr=1e-3,stage2_constellation_lr=1e-4,
        training_ebno_db=[0.,20.],stage1_validation_every=250,stage2_validation_every=500,
        stage1_validation_frames_per_snr=256,stage2_validation_frames_per_snr=128,eval_batch_size=32,
        training=dict(steps=8000,batch_size=8,detector_lr=2e-4,demapper_lr=5e-5,weight_decay=1e-5,
                      gradient_clip=1.,teacher=False,distillation=False),
        final_evaluation=dict(split='test',snrs_db=list(range(0,21,2)),batch_size=32,min_frames=2560,
            max_frames=25600,target_error_codewords_each=1000,bootstrap_draws=2000,
            receivers=['small_part2','small_part3','large_part2','large_part3'],
            stopping='Common frames until all receivers reach error target after min_frames, or max_frames',
            seed_base=2026120100,models_selected_on='validation only; no retraining after final test'))
    paths=[Path(__file__),PROJECT/'v11_frmcm_5p51m.py',PROJECT/'v11_training_stages.py',
        PROJECT/'e_workspace_guard.py',PROJECT/'run_strict_part3.py',PROJECT/'FRMCM.py',
        PROJECT/'train_frmcm_small_stage1.py',
        PROJECT/'fast_neural_backend.py',PROJECT/'neural_mimo_detector_v92.py',SOURCE/'phy.py',SOURCE/'pipeline.py']
    hashes={str(path):p3.sha_file(path) for path in paths}
    assert p3.sha_file(INIT_FILE)==INIT_SHA
    if (out/'protocol.json').exists():
        old=p3.read(out/'protocol.json');assert old['settings']==cfg and old['source_sha256']==hashes
        return cfg
    reused={};manifest=p3.read(SOURCE/'data_manifest.json')
    for split in ['train','validation','calibration']:
        path=SOURCE/'data'/(split+'.npy');expected=manifest['splits'][split]
        assert p3.sha_file(path)==expected['sha256']
        reused[split]=dict(path=str(path),sha256=expected['sha256'],bytes=path.stat().st_size)
    protocol=dict(settings=cfg,model_config=MODEL_CONFIG,runtime=RUNTIME,source_sha256=hashes,
        reused_data=reused,data_copied=False,test_pool_opened=False,
        initialization=dict(path=str(INIT_FILE),sha256=INIT_SHA,source='exported random FP32 initialization; no V7 or large pretrained checkpoint'),
        source_physical_protocol=p3.read(SOURCE/'protocol.json')['protocol'],
        scope='V11 uplink 4Tx/8Rx; original independent QKV and RFF; FP32; no quantization or teacher',
        software=dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)),
        comparison_limit='Original 0.412M baseline used V7 warm start; 5.51M starts random. Equal budgets do not isolate scale from initialization.',
        resume='Per-step stateless seeds, optimizer/scheduler checkpoint and CSV rollback to saved step')
    p3.dump(out/'protocol.json',protocol)
    p3.dump(out/'data_reuse_manifest.json',dict(copied=False,splits=reused,test_pool_opened=False))
    snapshots=out/'sources';snapshots.mkdir(exist_ok=True)
    for path in paths:
        shutil.copyfile(path,snapshots/('reference_'+path.name if path.parent==SOURCE else path.name))
    shutil.copyfile(WORKSPACE_ROOT/'launch.py',snapshots/'launch.py')
    return cfg

def reconcile(out,csv_name,checkpoint_name,complete_name):
    if (out/complete_name).exists() or not (out/csv_name).exists():return
    saved=int(p3.load(out/checkpoint_name)['step']) if (out/checkpoint_name).exists() else 0
    with (out/csv_name).open(encoding='utf-8',newline='') as stream:
        reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
    kept=[row for row in rows if int(row['step'])<=saved]
    assert [int(row['step']) for row in kept]==list(range(1,saved+1))
    if len(kept)!=len(rows):
        temp=(out/csv_name).with_suffix('.writing.csv')
        with temp.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(kept)
        temp.replace(out/csv_name)
        common.emit(out,'resume_csv_reconciled',file=csv_name,saved_step=saved,dropped=len(rows)-len(kept))

def preflight(out,link):
    if (out/'large_preflight.json').exists():assert p3.read(out/'large_preflight.json')['passed'];return
    p3.seed(2026120101);model=front(True).to(link.device)
    assert sum(p.numel() for p in model.parameters())==EXPECTED_PARAMETERS
    assert all(p.dtype==torch.float32 for p in model.parameters())
    assert len(model.core.backbone.blocks)==12
    assert all(type(block.attn).__name__=='MaskedCausalAttention' and block.attn.qkv.weight.shape==(576,192) for block in model.core.backbone.blocks)
    assert not any('Wq_scale' in key for key in model.state_dict())
    before=p3.state_sha(model)
    full,truth=link.restore_h(common.pool('validation').get(np.arange(2),link.device))
    with torch.no_grad():
        _,_,_,y,no=link.waveform(full,12.);hls=link.ls(y,no)[0]
    loss=phy.normalized_nmse(model(hls),truth);loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.core.backbone.blocks[0].attn.qkv.weight.grad.abs().sum()>0
    model.zero_grad(set_to_none=True);model.eval()
    assert p3.state_sha(model)==before
    with torch.no_grad():sample=model(hls)
    clone=front(False).to(link.device);clone.load_state_dict(model.state_dict(),strict=True);clone.eval()
    with torch.no_grad():assert torch.equal(clone(hls),sample)
    ops=common.count_operations(model,hls[:1]);assert ops['parameters']==5510080 and ops['main_matrix_macs']==1468356096
    p3.dump(out/'complexity.json',ops)
    p3.dump(out/'large_preflight.json',dict(passed=True,parameters=EXPECTED_PARAMETERS,fp32=True,no_sp_mha=True,
        independent_qkv_all12_blocks=True,rff_preserved=True,finite_forward_backward=True,strict_reload_bitwise_equal=True,
        init_state_sha256=before,initialization_sha256=INIT_SHA,test_pool_opened=False))
    common.emit(out,'large_preflight_complete',parameters=EXPECTED_PARAMETERS,main_matrix_macs=ops['main_matrix_macs'])
    del model,clone,full,truth,hls,sample,loss;gc.collect();torch.cuda.empty_cache()

def stage1(out,link,cfg):
    if (out/'stage1_complete.json').exists():
        assert p3.sha_file(out/'frmcm_best.pt')==p3.read(out/'stage1_complete.json')['checkpoint_sha256'];return
    reconcile(out,'stage1_train.csv','frmcm_latest.pt','stage1_complete.json')
    train,val=common.pool('train'),common.pool('validation')
    model=front(True).to(link.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=6000,eta_min=3e-5)
    latest=out/'frmcm_latest.pt';start=0;best=float('inf');best_step=0
    if latest.exists():
        ck=p3.load(latest);model.load_state_dict(ck['model'],strict=True);optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler']);start,best,best_step=ck['step'],ck['best'],ck['best_step']
    else:
        metrics=original.validate_frmcm(link,model,val,256);best=metrics['selection_mean_log_nmse']
        p3.dump(out/'stage1_initial_validation.json',metrics)
        p3.save(out/'frmcm_best.pt',dict(model=model.state_dict(),step=0,validation=metrics,
            initialization_sha256=INIT_SHA,architecture=MODEL_CONFIG['architecture']))
        common.emit(out,'stage1_initial_validation',**metrics)
    began=time.perf_counter();recent=[]
    for step in range(start+1,6001):
        p3.seed(2026113000+step);rng=np.random.default_rng(2026113000+step)
        snr=float(rng.uniform(0,20));model.train()
        with torch.no_grad():
            full,truth=link.restore_h(train.get(rng.integers(0,len(train),8),link.device))
            _,_,_,y,no=link.waveform(full,snr);hls=link.ls(y,no)[0]
        optimizer.zero_grad(set_to_none=True);loss=phy.normalized_nmse(model(hls),truth)
        assert torch.isfinite(loss);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(grad)
        optimizer.step();scheduler.step();recent.append(float(loss.detach()))
        p3.append(out/'stage1_train.csv',dict(step=step,ebno_db=snr,nmse=float(loss.detach()),
            ls_nmse=float(phy.normalized_nmse(hls,truth)),lr=optimizer.param_groups[0]['lr'],seconds=time.perf_counter()-began))
        if step%50==0:common.emit(out,'stage1_train',step=step,total=6000,recent_nmse=float(np.mean(recent[-50:])),seconds=time.perf_counter()-began,resources=p3.resources())
        if step%250==0:
            metrics=original.validate_frmcm(link,model,val,256)
            if metrics['selection_mean_log_nmse']<best:
                best,best_step=metrics['selection_mean_log_nmse'],step
                p3.save(out/'frmcm_best.pt',dict(model=model.state_dict(),step=step,validation=metrics,
                    initialization_sha256=INIT_SHA,architecture=MODEL_CONFIG['architecture']))
            p3.dump(out/('stage1_validation_%05d.json'%step),metrics)
            p3.save(latest,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                step=step,best=best,best_step=best_step,rng=common.rng_state()))
            common.emit(out,'stage1_validation',step=step,best_step=best_step,**metrics)
    chosen=p3.load(out/'frmcm_best.pt')
    p3.dump(out/'stage1_complete.json',dict(trained_steps=6000,best_step=chosen['step'],validation=chosen['validation'],
        checkpoint_sha256=p3.sha_file(out/'frmcm_best.pt'),source='random exported 5.51M initialization',
        initialization_sha256=INIT_SHA,test_pool_opened=False,seconds=time.perf_counter()-began))
    del model,optimizer,scheduler,train,val;gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','train'],default='train');args=parser.parse_args()
    out=resolve_output(args.out);out.mkdir(parents=True,exist_ok=True)
    p3.initialize('cuda:0');cfg=prepare(out);link=p3.Link('cuda:0');preflight(out,link)
    if args.phase=='preflight':return
    if (out/'three_stage_completion.json').exists():
        assert p3.read(out/'three_stage_completion.json')['passed'];common.emit(out,'already_trained');return
    began=time.perf_counter()
    stage1(out,link,cfg);common.calibrate(out,link)
    reconcile(out,'stage2_train.csv','receiver_latest.pt','stage2_complete.json')
    common.train_stage2(out,link,cfg)
    reconcile(out,'training.csv','backend_latest.pt','training_complete.json')
    model,receiver,backend,variance=common.train_stage3(out,link,cfg)
    common.verify_training(out)
    assert p3.sha_file(INIT_FILE)==INIT_SHA
    metrics=p3.validate(out,link,model,receiver,backend,variance,128)
    p3.dump(out/'selected_validation.json',metrics)
    raw=p3.load(out/'frmcm_best.pt')['model']
    assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in raw.values())
    export=out/'frmcm_5p51m_trained_fp32_state_dict.pt';p3.save(export,raw)
    restored=load_fp32_state_dict(export)
    assert p3.state_sha(restored)==p3.state_sha(model)
    p3.dump(out/'model_config.json',MODEL_CONFIG)
    audit=guard.report();assert audit['passed'];p3.dump(out/'training_routing_audit.json',dict(**audit,runtime=RUNTIME))
    result=dict(passed=True,trained_steps=dict(stage1=6000,stage2=8000,stage3=8000),
        test_pool_opened=False,teacher_used=False,quantization=False,parameters=EXPECTED_PARAMETERS,
        initialization_unchanged=True,raw_fp32_export=export.name,raw_fp32_export_bytes=export.stat().st_size,
        checkpoint_sha256={name:p3.sha_file(out/name) for name in ['frmcm_best.pt','receiver_best.pt','backend_best.pt',export.name]},
        validation_bce=metrics['selection_mean_bce'],seconds_this_invocation=time.perf_counter()-began)
    p3.dump(out/'three_stage_completion.json',result)
    common.emit(out,'three_stage_training_complete',**result)

if __name__=='__main__':main()