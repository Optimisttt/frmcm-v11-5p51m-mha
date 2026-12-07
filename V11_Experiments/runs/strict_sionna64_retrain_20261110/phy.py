"""Shared strict 72/60 PHY for training, calibration, and all five receivers."""
from pathlib import Path
import hashlib
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / "temp_v6_workdir"
sys.path.insert(0, str(PROJECT))
from v11_paths import configure_runtime, resolve_output
configure_runtime()
sys.dont_write_bytecode = True
VENDOR = ROOT / "V10_Experiments/runtime/cache/sionna_2_2_official/vendor"
sys.path.insert(0, str(PROJECT / ".v9_vendor"))
sys.path.insert(0, str(VENDOR))

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import sionna
import sionna.phy
from sionna.phy.channel import ApplyOFDMChannel, cir_to_ofdm_channel, subcarrier_frequencies
from sionna.phy.channel.tr38901 import AntennaArray, CDL
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (ResourceGrid, ResourceGridMapper, RemoveNulledSubcarriers,
                            LSChannelEstimator, LMMSEEqualizer)
from sionna.phy.utils import ebnodb2no
from train_frmcm_small_stage1 import FRMCMSmallEstimator

OLD_CHECKPOINT = PROJECT / "outputs/v7_full/autoencoder_cdl.pt"
OLD_CHECKPOINT_SHA = "370c5670e8b8a4006cc1005e0b320d1ce8f28f0ae9e70d5ae55b2f87e42e0f4e"
SNRS = list(range(0, 21, 2))
NAMES = ["perfect", "LS+fixed", "fixed", "trained", "LS+trn"]


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".writing")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_sha(module):
    h = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        h.update(key.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seed(value):
    random.seed(value)
    np.random.seed(value % 2**32)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    sionna.phy.config.seed = value


def initialize(device="cuda:0"):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sionna.phy.config.device = device
    seed(42)


def normalized_nmse(estimate, truth):
    return (estimate-truth).abs().square().mean() / truth.abs().square().mean().clamp_min(1e-12)


class Estimator60(nn.Module):
    """Keep the original backbone; pad only its frequency interface, never the air interface."""
    def __init__(self, warm_start=False):
        super().__init__()
        self.core = FRMCMSmallEstimator()
        if warm_start:
            assert sha_file(OLD_CHECKPOINT) == OLD_CHECKPOINT_SHA
            old = torch.load(OLD_CHECKPOINT, mmap=True, map_location="cpu", weights_only=False)
            self.core.load_state_dict({k[6:]:v for k,v in old["model_state_dict"].items()
                                       if k.startswith("frmcm.")}, strict=True)

    def forward(self, hls):
        assert tuple(hls.shape[1:]) == (1, 8, 1, 4, 14, 60)
        return self.core(F.pad(hls, (0, 4)))[..., :60]


class LearnedReceiver(nn.Module):
    """Same 3 -> 128 -> 128 -> 6 neural architecture; official positive bit-1 logits."""
    def __init__(self, initial_points):
        super().__init__()
        self.raw_points = nn.Parameter(initial_points.detach().clone())
        self.neural = nn.Sequential(nn.Linear(3,128), nn.ReLU(), nn.Linear(128,128),
                                    nn.ReLU(), nn.Linear(128,6))

    def points(self):
        centered = self.raw_points - self.raw_points.mean()
        return centered / centered.abs().square().mean().clamp_min(1e-12).sqrt()

    def map(self, coded):
        bits = coded.reshape(*coded.shape[:-1], -1, 6).long()
        weights = 2 ** torch.arange(5,-1,-1,device=bits.device)
        return self.points()[(bits*weights).sum(-1)]

    def demap(self, x, variance):
        features = torch.stack((x.real, x.imag, torch.log10(variance.clamp_min(1e-7))), -1)
        return self.neural(features).reshape(*x.shape[:-1], -1)


class Link:
    def __init__(self, device):
        self.device = device
        self.rg = ResourceGrid(num_ofdm_symbols=14, fft_size=72, subcarrier_spacing=15e3,
            num_tx=1, num_streams_per_tx=4, cyclic_prefix_length=6, num_guard_carriers=[5,6],
            dc_null=True, pilot_pattern="kronecker", pilot_ofdm_symbol_indices=[2,11])
        self.n, self.k = int(self.rg.num_data_symbols)*6, int(self.rg.num_data_symbols)*3
        assert (self.n,self.k,self.rg.num_effective_subcarriers)==(4320,2160,60)
        common = dict(num_rows=1, polarization="dual", polarization_type="cross",
                      antenna_pattern="38.901", carrier_frequency=2.6e9)
        ut, bs = AntennaArray(num_cols=2,**common), AntennaArray(num_cols=4,**common)
        self.cdl = CDL("A",100e-9,2.6e9,ut,bs,"uplink",min_speed=0.,max_speed=0.)
        self.frequencies = subcarrier_frequencies(72,15e3)
        self.source = BinarySource()
        self.encoder = LDPC5GEncoder(self.k,self.n)
        self.decoder = LDPC5GDecoder(self.encoder,hard_out=True,num_iter=20)
        self.mapper = Mapper("qam",6)
        self.app = Demapper("app","qam",6)
        self.grid = ResourceGridMapper(self.rg)
        self.channel = ApplyOFDMChannel(add_awgn=True)
        self.noiseless_channel = ApplyOFDMChannel(add_awgn=False)
        self.remove = RemoveNulledSubcarriers(self.rg)
        self.ls = LSChannelEstimator(self.rg,interpolation_type="nn")
        self.equalizer = LMMSEEqualizer(self.rg,StreamManagement(np.array([[1]]),4))
        self.active = torch.as_tensor(self.rg.effective_subcarrier_ind,device=device)

    def draw_h(self, count):
        cir = self.cdl(count,14,1/self.rg.ofdm_symbol_duration)
        full = cir_to_ofdm_channel(self.frequencies,*cir,normalize=True)
        return full, self.remove(full)

    def restore_h(self, compact):
        assert tuple(compact.shape[1:]) == (8,4,60)
        h = compact[:,None,:,None,:,None,:].expand(-1,1,8,1,4,14,60)
        full = torch.zeros((*h.shape[:-1],72),dtype=h.dtype,device=h.device)
        full[...,self.active] = h
        return full,h

    def waveform(self, h_full, ebno):
        size = h_full.shape[0]
        no = ebnodb2no(torch.tensor(float(ebno),device=self.device),6,.5,self.rg)
        b = self.source([size,1,4,self.k])
        coded = self.encoder(b)
        standard = self.grid(self.mapper(coded))
        y = self.channel(standard,h_full,no)
        return b,coded,standard,y,no

    def learned_y(self, coded, standard, y, h_full, receiver):
        learned_grid = self.grid(receiver.map(coded))
        delta = learned_grid-standard
        return y+(h_full*delta.unsqueeze(1).unsqueeze(1)).sum(dim=(3,4))

    def llr(self, y, estimate, err_var, no, receiver=None):
        x,variance = self.equalizer(y,estimate,err_var,no)
        return self.app(x,variance) if receiver is None else receiver.demap(x,variance)

    def errors(self, b, coded, llr):
        assert llr.shape == coded.shape and torch.isfinite(llr).all()
        decoded = self.decoder(llr)
        pre = ((llr>0)!=coded.bool()).sum(-1).reshape(len(b),4)
        post = (decoded!=b).sum(-1).reshape(len(b),4)
        return pre.cpu().numpy().astype(np.int32),post.cpu().numpy().astype(np.int32)


class Pool:
    def __init__(self, out, split, allow_test=False):
        if split=="test" and not allow_test:
            raise RuntimeError("Final test data is sealed until all training/calibration are frozen")
        self.array = np.load(Path(out)/"data"/(split+".npy"),mmap_mode="r")
        self.split = split

    def get(self, indices, device):
        # Advanced indexing creates only a writable minibatch, never a full-pool torch buffer.
        batch = np.asarray(self.array[np.asarray(indices)],dtype=np.complex64)
        return torch.from_numpy(batch).to(device)

    def __len__(self):
        return len(self.array)
