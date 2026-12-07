# V11 FRMCM 5.51M · Original MHA

复现 V11 的 5,510,080 参数 FRMCM。每头保留独立 Q、K、V，12 层、4 头、192 维，含 RFF 和 SwiGLU。模型接收导频 LS 信道估计，对 60 个有效子载波补到 64 并在输出裁回 60。

| 目录 | 内容 |
|---|---|
| temp_v6_workdir | 原版 FRMCM、三阶段训练、V11 Part3 检测及解映射代码 |
| checkpoints | FP32 初始与最佳前端权重、星座与解映射器、Part3 后端、误差方差表 |
| V11_Experiments/runs/strict_sionna64_retrain_20261110 | Sionna PHY、四个复杂信道数据集及数据清单 |
| results | 已保存的训练摘要、逐点测试数据、逐帧误码和图表 |

接收链路采用静态 CDL-A、4Tx/8Rx、4 流、64 阶学习星座、导频 LS、LMMSE 等化、两迭代 Part3 和 LDPC。四个数据划分分别有 100000、4096、4096、25600 个仿真信道。大文件通过 Git LFS 下载。

## 获取数据并准备环境

在 Windows 下将仓库放在 E 盘。安装支持本机 GPU 的 PyTorch 2.9.1 及配套 torchvision，然后在同一 Python 3.12 环境中运行：

    git lfs install --local
    git lfs pull
    python -m pip install -r requirements.txt

运行时缓存和实验输出写到 checkout 的 E 盘路径。工作目录的包配置沿用原始代码。预检还可用历史实验的本地依赖缓存，通过 --dependency-path 提供此缓存目录。

## 运行

    python -B launch.py --task smoke --run receiver_smoke
    python -B launch.py --task preflight --run train_frmcm_5p51m
    python -B launch.py --task train --run train_frmcm_5p51m
    python -B launch.py --task replay --run original_mha_replay

smoke 在验证集运行两个帧，验证前端、Part2、Part3 和 LDPC 输出。train 从收录的随机 FP32 初始化开始，原预算为 6000 / 8000 / 8000 步，使用相同 run 名续训。replay 读取已训练权重与独立 test 集，按历史的 11 个 SNR、帧数和种子重放 Part2 与 Part3，报告逐帧误码是否一致。历史实验使用 CUDA 11.8 / Torch 2.5.1 与本地 Sionna 2.2.0 代码，不同运行环境可能产生细微数值差异。

## 历史结果

原版 5.51M 的 20 dB 最终测试共 12384 个四流帧，Part3 译码后 BER 约 0.32364%，BLER 约 2.02277%。参见 [原实验报告](results/REPORT.md)、[完整点表](results/test_points.csv) 及 [文件 SHA-256 清单](artifacts.json)。
