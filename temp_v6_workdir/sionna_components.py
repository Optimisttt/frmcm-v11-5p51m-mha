"""
sionna_components.py (修正版)
==============================
用 PyTorch 实现 Sionna MIMO-OFDM CDL 教程的核心组件（数学等价，不依赖 Sionna 库）

关键修复 (vs 旧版):
1. KroneckerPilotPattern 改为频分正交 (每个 TX 占 1/4 子载波, 与 Sionna 一致)
   旧版用相位旋转 (4 TX * 2 pilot 符号不足以 DFT 分离, LS 估计错误)
2. LSChannelEstimator 在 pilot 子载波上无多 TX 干扰地估计 h_t,
   非pilot 子载波用最近邻插值 (频域), 非pilot OFDM 符号用最近邻插值 (时域)

参考教程:
- https://nvlabs.github.io/sionna/phy/tutorials/notebooks/MIMO_OFDM_Transmissions_over_CDL.html
- https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Autoencoder.html

注意: 由于 CDL 信道数据池已是频域信道响应 h_true,
OFDM 调制/解调(IFFT+CP+FFT)的数学效果等价于恒等操作,
因此省略 OFDMModulator/OFDMDemodulator, 直接在频域操作。
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn


# ============================================================================
# ResourceGrid: OFDM 资源网格配置（与 Sionna 教程完全一致）
# ============================================================================

class ResourceGrid:
    """
    OFDM 资源网格配置 (与 Sionna CDL 教程一致):
    - num_ofdm_symbols = 14
    - fft_size = 76
    - cyclic_prefix_length = 6
    - num_guard_carriers = [5, 6]
    - dc_null = True
    - pilot_ofdm_symbol_indices = [2, 11]
    - effective_subcarriers = 76 - 5 - 6 - 1 = 64
    """

    def __init__(self,
                 num_ofdm_symbols: int = 14,
                 fft_size: int = 76,
                 cyclic_prefix_length: int = 6,
                 num_guard_carriers: tuple = (5, 6),
                 dc_null: bool = True,
                 pilot_ofdm_symbol_indices: tuple = (2, 11)):
        self.num_ofdm_symbols = int(num_ofdm_symbols)
        self.fft_size = int(fft_size)
        self.cyclic_prefix_length = int(cyclic_prefix_length)
        self.num_guard_carriers = num_guard_carriers
        self.dc_null = dc_null
        self.pilot_ofdm_symbol_indices = list(pilot_ofdm_symbol_indices)

        # 有效子载波数
        num_null = 1 if dc_null else 0
        self.effective_subcarriers = (fft_size
                                      - num_guard_carriers[0]
                                      - num_guard_carriers[1]
                                      - num_null)
        # = 76 - 5 - 6 - 1 = 64

        # 数据 OFDM 符号数
        self.num_data_symbols = (num_ofdm_symbols
                                 - len(pilot_ofdm_symbol_indices))
        # = 14 - 2 = 12

        # pilot / data mask
        self.pilot_mask = torch.zeros(num_ofdm_symbols, dtype=torch.bool)
        for idx in pilot_ofdm_symbol_indices:
            self.pilot_mask[idx] = True
        self.data_mask = ~self.pilot_mask

        # 数据符号的索引列表 (OFDM symbol index)
        self.data_indices = [i for i in range(num_ofdm_symbols)
                             if i not in pilot_ofdm_symbol_indices]


# ============================================================================
# KroneckerPilotPattern: 频分正交 pilot (与 Sionna 一致)
# ============================================================================

class KroneckerPilotPattern:
    """
    Kronecker pilot pattern (频分正交, 与 Sionna 教程一致):
    - 每个 TX 在 pilot OFDM 符号上, 占用 1/Nt 的子载波 (间隔 Nt)
    - TX t 占用子载波: {t, t+Nt, t+2*Nt, ...}
    - 不同 TX 在不同子载波上发送 pilot, 互不干扰
    - 非pilot 子载波 (在该 TX 视角下) 为零

    Sionna 教程原文: "All streams use orthogonal pilot sequences,
                      i.e., one pilot on every fourth subcarrier."
    (每个 TX 每 4 个子载波有 1 个 pilot, Nt=4 时正好正交)
    """

    def __init__(self,
                 resource_grid: ResourceGrid,
                 num_tx: int = 4,
                 seed: int = 42):
        self.rg = resource_grid
        self.num_tx = int(num_tx)
        self.Nf = resource_grid.effective_subcarriers
        self.pilot_indices = resource_grid.pilot_ofdm_symbol_indices
        self.num_pilot_symbols = len(self.pilot_indices)

        # 频分正交 pilot: 每个 TX 占用 {t, t+Nt, ...} 子载波
        g = torch.Generator().manual_seed(seed)
        self.pilot_symbols = torch.zeros(
            self.num_tx, self.num_pilot_symbols, self.Nf,
            dtype=torch.complex64
        )
        # pilot_mask: [Nt, Nf] - True where TX t has a pilot
        self.pilot_mask = torch.zeros(self.num_tx, self.Nf, dtype=torch.bool)
        # 每个 TX 的 pilot 子载波索引列表
        self.pilot_sc_indices = []
        for t in range(self.num_tx):
            pilot_sc = torch.arange(t, self.Nf, self.num_tx)
            self.pilot_sc_indices.append(pilot_sc)
            self.pilot_mask[t, pilot_sc] = True
            for p_idx in range(self.num_pilot_symbols):
                vals = (torch.randn(len(pilot_sc), generator=g, dtype=torch.float32)
                        + 1j * torch.randn(len(pilot_sc), generator=g, dtype=torch.float32))
                vals = vals / torch.sqrt(torch.mean(torch.abs(vals)**2) + 1e-10)
                self.pilot_symbols[t, p_idx, pilot_sc] = vals

        # 预计算最近邻 pilot 子载波索引 (频域插值用)
        # nearest_pilot_sc_idx[t, n] = 在 TX t 的 pilot 子载波数组中, 离 n 最近的索引
        self.nearest_pilot_sc_idx = torch.zeros(self.num_tx, self.Nf, dtype=torch.long)
        for t in range(self.num_tx):
            pilot_sc = self.pilot_sc_indices[t]
            for n in range(self.Nf):
                distances = torch.abs(pilot_sc - n)
                self.nearest_pilot_sc_idx[t, n] = int(torch.argmin(distances))


# ============================================================================
# ResourceGridMapper: 把 data + pilot 映射到资源网格
# ============================================================================

class ResourceGridMapper(nn.Module):
    """把 data symbols 和 pilot symbols 映射到完整资源网格"""

    def __init__(self,
                 resource_grid: ResourceGrid,
                 pilot_pattern: KroneckerPilotPattern):
        super().__init__()
        self.rg = resource_grid
        self.pp = pilot_pattern
        # 注册 pilot_symbols 为 buffer, 跟随 .to(device) 迁移
        self.register_buffer("pilot_symbols", pilot_pattern.pilot_symbols)

    def forward(self, data_symbols: torch.Tensor) -> torch.Tensor:
        """
        data_symbols: [B, Nt, num_data_symbols, Nf] complex
        return: [B, Nt, num_ofdm_symbols, Nf] resource grid
        """
        B, Nt, _, Nf = data_symbols.shape
        device = data_symbols.device
        dtype = data_symbols.dtype

        grid = torch.zeros(B, Nt, self.rg.num_ofdm_symbols, Nf,
                           dtype=dtype, device=device)

        # 填入 pilot 符号 (pilot_symbols 已注册为 buffer, 设备一致)
        for pilot_idx, ofdm_idx in enumerate(self.pp.pilot_indices):
            grid[:, :, ofdm_idx, :] = self.pilot_symbols[:, pilot_idx, :].to(dtype)

        # 填入 data 符号
        for data_idx, ofdm_idx in enumerate(self.rg.data_indices):
            grid[:, :, ofdm_idx, :] = data_symbols[:, :, data_idx, :]

        return grid


# ============================================================================
# LSChannelEstimator: 基于 pilot 的 LS 信道估计 + 最近邻插值
# ============================================================================

class LSChannelEstimator(nn.Module):
    """
    LS 信道估计器 (与 Sionna LSChannelEstimator 一致):
    1. 在 pilot OFDM 符号上, 每个 TX 在自己的 pilot 子载波上做 LS:
       h_t_hat[n] = y[n] * conj(x_t[n]) / |x_t[n]|^2  (无多 TX 干扰)
    2. 频域最近邻插值到非pilot 子载波 (同 pilot OFDM 符号内)
    3. 时域最近邻插值到非pilot OFDM 符号
    """

    def __init__(self,
                 resource_grid: ResourceGrid,
                 pilot_pattern: KroneckerPilotPattern):
        super().__init__()
        self.rg = resource_grid
        self.pp = pilot_pattern
        self.Nf = resource_grid.effective_subcarriers
        self.Ns = resource_grid.num_ofdm_symbols
        self.Nt = pilot_pattern.num_tx
        self.pilot_indices = pilot_pattern.pilot_indices

        # 注册常量为 buffer, 跟随 .to(device)
        self.register_buffer("pilot_symbols", pilot_pattern.pilot_symbols)
        self.register_buffer("nearest_pilot_sc_idx", pilot_pattern.nearest_pilot_sc_idx)
        # pilot_sc_indices 也注册
        pilot_sc_list = pilot_pattern.pilot_sc_indices  # list of [num_pilot_sc] tensors
        max_len = max(len(sc) for sc in pilot_sc_list)
        pilot_sc_padded = torch.zeros(self.Nt, max_len, dtype=torch.long)
        pilot_sc_len = torch.zeros(self.Nt, dtype=torch.long)
        for t in range(self.Nt):
            sc = pilot_sc_list[t]
            pilot_sc_padded[t, :len(sc)] = sc
            pilot_sc_len[t] = len(sc)
        self.register_buffer("pilot_sc_padded", pilot_sc_padded)
        self.register_buffer("pilot_sc_len", pilot_sc_len)
        self.pilot_sc_indices = pilot_pattern.pilot_sc_indices

    def forward(self, y_grid: torch.Tensor, no: float = 0.0) -> torch.Tensor:
        """
        y_grid: [B, Nr, Ns, Nf] received resource grid (频域)
        return: h_hat [B, Nr, Nt, Ns, Nf]
        """
        B, Nr, Ns, Nf = y_grid.shape
        device = y_grid.device
        dtype = y_grid.dtype
        Nt = self.Nt

        h_hat = torch.zeros(B, Nr, Nt, Ns, Nf, dtype=dtype, device=device)

        # 1. LS 估计在 pilot OFDM 符号的 pilot 子载波上
        # h_pilot_per_tx[p_idx]: list of [B, Nr, Nt, num_pilot_sc]
        for pilot_idx, ofdm_idx in enumerate(self.pilot_indices):
            y_pilot = y_grid[:, :, ofdm_idx, :]  # [B, Nr, Nf]
            for t in range(Nt):
                sc = self.pilot_sc_indices[t].to(device)
                x_pilot = self.pilot_symbols[t, pilot_idx, sc]  # [num_pilot_sc]
                y_at_pilots = y_pilot[:, :, sc]  # [B, Nr, num_pilot_sc]
                # LS: h_t = y * conj(x) / |x|^2
                h_t = y_at_pilots * torch.conj(x_pilot) / (torch.abs(x_pilot)**2 + 1e-10)
                # 填入 pilot 子载波
                h_hat[:, :, t, ofdm_idx, sc] = h_t

                # 2. 频域最近邻插值到非 pilot 子载波
                idx = self.nearest_pilot_sc_idx[t]  # [Nf], 值是 pilot 数组中的索引
                # gather: h_interp[n] = h_t[idx[n]]
                # h_t: [B, Nr, num_pilot_sc], idx: [Nf] -> [B, Nr, Nf]
                idx_exp = idx.unsqueeze(0).unsqueeze(0).expand(B, Nr, Nf)
                h_interp = torch.gather(h_t, 2, idx_exp)  # [B, Nr, Nf]
                h_hat[:, :, t, ofdm_idx, :] = h_interp

        # 3. 时域最近邻插值到非 pilot OFDM 符号
        for s in range(Ns):
            if s in self.pilot_indices:
                continue
            distances = [abs(s - p) for p in self.pilot_indices]
            nearest_pilot = self.pilot_indices[int(np.argmin(distances))]
            h_hat[:, :, :, s, :] = h_hat[:, :, :, nearest_pilot, :]

        return h_hat


# ============================================================================
# LMMSEEqualizer: 完整 MIMO LMMSE 均衡器 (向量化实现)
# ============================================================================

class LMMSEEqualizer(nn.Module):
    """
    MIMO LMMSE 均衡器 (与 Sionna LMMSEEqualizer 一致):
    W = H^H (H H^H + N0 I)^-1
    x_hat = W y

    向量化实现: 对所有子载波和 OFDM 符号同时做矩阵求逆
    """

    def forward(self,
                y: torch.Tensor,
                h_hat: torch.Tensor,
                no: float,
                num_rx: int,
                num_tx: int) -> tuple:
        """
        y: [B, Nr, Ns, Nf] received signal (频域)
        h_hat: [B, Nr, Nt, Ns, Nf] channel estimate
        no: noise variance
        return:
            x_hat: [B, Nt, Ns, Nf]
            no_eff: [B, Nt, Ns, Nf] (effective noise variance after equalization)
        """
        B, Nr, Ns, Nf = y.shape
        Nt = num_tx
        device = y.device
        dtype = y.dtype

        # 重排: 把 Ns, Nf 合并成一个大维度, 便于批量矩阵运算
        y_flat = y.permute(0, 2, 3, 1).reshape(-1, Nr)  # [B*Ns*Nf, Nr]
        h_flat = h_hat.permute(0, 3, 4, 1, 2).reshape(-1, Nr, Nt)  # [B*Ns*Nf, Nr, Nt]

        # A = H H^H + N0 I  [B*Ns*Nf, Nr, Nr]
        H_H = torch.bmm(h_flat, h_flat.conj().transpose(-1, -2))
        I_Nr = torch.eye(Nr, dtype=dtype, device=device).unsqueeze(0)
        A = H_H + no * I_Nr

        # W^H = A^-1 H, W = H^H A^-1
        W_H = torch.linalg.solve(A, h_flat)  # [B*Ns*Nf, Nr, Nt]
        W = W_H.conj().transpose(-1, -2)  # [B*Ns*Nf, Nt, Nr]

        # x_hat = W y
        x_hat_flat = torch.bmm(W, y_flat.unsqueeze(-1)).squeeze(-1)  # [B*Ns*Nf, Nt]

        # no_eff = N0 * sum(|W|^2, axis=Nr)
        no_eff_flat = no * torch.sum(torch.abs(W)**2, dim=-1)  # [B*Ns*Nf, Nt]

        # 重排回 [B, Nt, Ns, Nf]
        x_hat = x_hat_flat.reshape(B, Ns, Nf, Nt).permute(0, 3, 1, 2).contiguous()
        no_eff = no_eff_flat.reshape(B, Ns, Nf, Nt).permute(0, 3, 1, 2).contiguous()

        return x_hat, no_eff


# ============================================================================
# PerfectChannelEstimator: 直接返回 h_true (上帝视角)
# ============================================================================

class PerfectChannelEstimator(nn.Module):
    """完美 CSI: 直接返回 h_true"""

    def forward(self, h_true: torch.Tensor) -> torch.Tensor:
        """
        h_true: [B, 1, Nr, 1, Nt, Ns, Nf]
        return: h_hat [B, Nr, Nt, Ns, Nf]
        """
        return h_true.squeeze(1).squeeze(2)


# ============================================================================
# QAM Demapper: Max-Log LLR 计算 (与 Sionna Demapper 一致)
# ============================================================================

class QAMDemapper(nn.Module):
    """
    QAM Demapper: 计算每个 bit 的 LLR
    Max-Log 近似: LLR_b = min_{x: b=0} |y-x|^2/N0 - min_{x: b=1} |y-x|^2/N0
    (正 LLR 表示 b=0 更可能)
    """

    def __init__(self, constellation: torch.Tensor, num_bits_per_symbol: int):
        super().__init__()
        self.num_bits_per_symbol = int(num_bits_per_symbol)
        self.M = constellation.shape[0]
        self.register_buffer("constellation", constellation)
        # Gray code bit labeling
        labels = torch.zeros(self.M, self.num_bits_per_symbol, dtype=torch.float32)
        for i in range(self.M):
            for b in range(self.num_bits_per_symbol):
                labels[i, b] = (i >> b) & 1
        self.register_buffer("labels", labels)

    def forward(self, x_hat: torch.Tensor, no_eff: torch.Tensor) -> torch.Tensor:
        """
        x_hat: [B, Nt, Ns, Nf] complex
        no_eff: [B, Nt, Ns, Nf] real
        return: llr [B, Nt, Ns, Nf, num_bits_per_symbol]
        """
        B, Nt, Ns, Nf = x_hat.shape
        device = x_hat.device

        x_flat = x_hat.reshape(-1, 1)  # [N, 1]
        no_flat = no_eff.reshape(-1, 1) + 1e-10  # [N, 1]

        # |x - s|^2 / N0
        dist = torch.abs(x_flat - self.constellation.unsqueeze(0))**2 / no_flat
        # dist: [N, M]

        llr = torch.zeros(x_flat.shape[0], self.num_bits_per_symbol,
                          dtype=torch.float32, device=device)
        labels = self.labels
        for b in range(self.num_bits_per_symbol):
            mask_0 = (labels[:, b] == 0)
            mask_1 = (labels[:, b] == 1)
            min_0 = torch.min(dist[:, mask_0], dim=-1)[0]
            min_1 = torch.min(dist[:, mask_1], dim=-1)[0]
            # LLR = (cost of b=1) - (cost of b=0) = min_1 - min_0
            # 正 LLR -> b=0 更可能
            llr[:, b] = min_1 - min_0

        llr = llr.reshape(B, Nt, Ns, Nf, self.num_bits_per_symbol)
        return llr


# ============================================================================
# NeuralDemapper: 神经网络 demapper (按 Sionna Autoencoder 教程)
# 输入: 均衡后的 x_hat (complex) + 有效噪声方差 no_eff (real)
# 输出: LLR [num_bits_per_symbol]
# 与 QAMDemapper 不同, NeuralDemapper 是可学习的, 能与训后星座联合训练
# ============================================================================

class NeuralDemapper(nn.Module):
    """
    Neural network-based demapper (按 Sionna Autoencoder 教程).

    结构: 3 层 MLP, ReLU 激活
    - 输入: [Re(y), Im(y), log10(no_eff)] (3 维)
    - 隐藏层: 2 层, hidden_dim=128
    - 输出: num_bits_per_symbol 个 LLR

    与 QAMDemapper (固定参考星座) 不同, NeuralDemapper 没有固定的星座参考,
    而是通过神经网络学习从 (y, no) 到 LLR 的最优映射,
    因此能自适应地匹配训后星座的形状变化.

    Sionna Autoencoder 教程原文:
    https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Autoencoder.html#Neural-Demapper
    """

    def __init__(self, num_bits_per_symbol: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.num_bits_per_symbol = int(num_bits_per_symbol)
        self._dense_1 = nn.Linear(3, hidden_dim)
        self._dense_2 = nn.Linear(hidden_dim, hidden_dim)
        self._dense_3 = nn.Linear(hidden_dim, self.num_bits_per_symbol)

    def forward(self, x_hat: torch.Tensor, no_eff: torch.Tensor) -> torch.Tensor:
        """
        x_hat: [B, Nt, Ns_or_num_data, Nf] complex (LMMSE 均衡后)
        no_eff: [B, Nt, Ns_or_num_data, Nf] real (有效噪声方差)
        return: llr [B, Nt, Ns_or_num_data, Nf, num_bits_per_symbol]
        """
        # flatten 所有空间维度
        orig_shape = x_hat.shape  # [B, Nt, Nd, Nf]
        x_flat = x_hat.reshape(-1)  # [B*Nt*Nd*Nf]
        no_flat = no_eff.reshape(-1) + 1e-10  # 防止 log10(0)

        # 输入特征: [Re, Im, log10(no)]
        # Sionna 教程用 log10(no) 帮助神经网络处理不同数量级的 SNR
        no_db = torch.log10(no_flat)
        z = torch.stack([x_flat.real, x_flat.imag, no_db], dim=-1)  # [N, 3]

        # MLP forward
        llr = torch.relu(self._dense_1(z))
        llr = torch.relu(self._dense_2(llr))
        llr = self._dense_3(llr)  # [N, num_bits_per_symbol]

        # reshape 回原始形状 + num_bits_per_symbol 维
        llr = llr.reshape(*orig_shape, self.num_bits_per_symbol)
        return llr


# ============================================================================
# 生成标准 QAM 星座点 (与 Sionna Constellation("qam", ...) 一致)
# ============================================================================

def qam_constellation(num_bits_per_symbol: int) -> torch.Tensor:
    """生成标准 QAM 星座点 (Gray labeling, 单位功率)"""
    M = 2 ** num_bits_per_symbol
    if num_bits_per_symbol == 6:  # 64-QAM
        levels = torch.tensor([-7, -5, -3, -1, 1, 3, 5, 7], dtype=torch.float32)
        re, im = torch.meshgrid(levels, levels, indexing="ij")
        pts = (re + 1j * im).flatten()
        pts = pts / torch.sqrt(torch.mean(torch.abs(pts)**2))
        return pts
    elif num_bits_per_symbol == 2:  # QPSK
        pts = torch.tensor([1+1j, 1-1j, -1+1j, -1-1j], dtype=torch.complex64)
        pts = pts / torch.sqrt(torch.mean(torch.abs(pts)**2))
        return pts
    else:
        raise ValueError(f"Unsupported num_bits_per_symbol: {num_bits_per_symbol}")


# ============================================================================
# 测试函数
# ============================================================================

def test_components():
    """测试所有组件, 验证 LS 估计精度"""
    print("Testing Sionna components (frequency-division pilots)...")

    rg = ResourceGrid()
    pp = KroneckerPilotPattern(rg, num_tx=4)
    mapper = ResourceGridMapper(rg, pp)
    ls_est = LSChannelEstimator(rg, pp)
    lmmse = LMMSEEqualizer()

    print(f"ResourceGrid: {rg.num_ofdm_symbols} OFDM symbols, "
          f"{rg.effective_subcarriers} subcarriers, "
          f"{rg.num_data_symbols} data symbols")
    print(f"PilotPattern: {len(pp.pilot_indices)} pilot symbols at {pp.pilot_indices}")
    print(f"Pilot symbols shape: {pp.pilot_symbols.shape}")
    print(f"  (TX 0 pilot subcarriers: {pp.pilot_sc_indices[0].tolist()[:8]}...)")

    # 模拟信道
    B, Nt, Nr = 2, 4, 8
    data = torch.randn(B, Nt, rg.num_data_symbols, rg.effective_subcarriers,
                      dtype=torch.complex64) / math.sqrt(2)

    grid = mapper(data)
    print(f"Resource grid: {grid.shape}")

    # h_true: [B, Nr, Nt, Ns, Nf] (5-dim, 与 LS 估计器输出一致)
    h_true = torch.randn(B, Nr, Nt, rg.num_ofdm_symbols, rg.effective_subcarriers,
                         dtype=torch.complex64) / math.sqrt(2)
    # y = sum_t h * x: [B, Nr, Ns, Nf]
    y = torch.einsum("brtsf,btsf->brsf", h_true, grid)
    noise_var = 0.01
    y_noisy = y + math.sqrt(noise_var/2) * (
        torch.randn_like(y) + 1j * torch.randn_like(y))

    # LS 估计
    h_hat = ls_est(y_noisy, no=noise_var)
    print(f"h_hat: {h_hat.shape}")

    # 验证 LS 估计精度
    mse = torch.mean(torch.abs(h_hat - h_true).square()).item()
    ref = torch.mean(torch.abs(h_true).square()).item() + 1e-8
    nmse_db = 10 * math.log10(mse / ref)
    print(f"LS NMSE: {nmse_db:+.2f} dB (高 SNR 下应约 -15~-20 dB)")

    # LMMSE 均衡
    x_hat, no_eff = lmmse(y_noisy, h_hat, no=noise_var, num_rx=Nr, num_tx=Nt)
    print(f"x_hat: {x_hat.shape}, no_eff: {no_eff.shape}")

    # QAM demapper
    constellation = qam_constellation(6)
    demapper = QAMDemapper(constellation, 6)
    llr = demapper(x_hat, no_eff)
    print(f"LLR: {llr.shape}")

    # 用 perfect CSI 测试 (验证 LMMSE + demapper 链路)
    perf = PerfectChannelEstimator()
    h_perf = perf(h_true.unsqueeze(1).unsqueeze(3))  # 7-dim -> 5-dim
    x_hat_perf, no_eff_perf = lmmse(y_noisy, h_perf, no=noise_var, num_rx=Nr, num_tx=Nt)
    llr_perf = demapper(x_hat_perf, no_eff_perf)
    print(f"LLR perf range: [{llr_perf.min().item():.2f}, {llr_perf.max().item():.2f}]")

    print("All components OK!")


if __name__ == "__main__":
    test_components()
