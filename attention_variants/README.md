# V11 5.51M FRMCM 的 SP-MHA 与 MQA

两个变体均以 V11 的 5.51M 原版 FRMCM 为基座。基线提交为 **cc9b678**。两种前端都从仓库内 [原版 MHA 最佳权重](../checkpoints/frmcm_best.pt) 热启动，共用同一套 CDL-A 仿真信道数据。

| 前端 | Q/K/V 结构 | 参数 | 主要矩阵 MAC / 帧 | FP32 前端权重 |
|---|---|---:|---:|---:|
| 原版 MHA | 每头独立 Q、K、V | 5,510,080 | 1.468 G | 22.110 MB |
| SP-MHA | Q、K、V 各自跨四头共享，归一化后增加各头标量 | 4,509,712 | 1.244 G | 18.135 MB |
| MQA | 四个独立 Q 头，K 和 V 各自跨四头共享 | 4,843,072 | 1.319 G | 19.441 MB |

SP-MHA 转换时，对每层 Q、K、V 的权重和偏置分别沿头维取均值，头标量初始化为 1。MQA 逐项复制四个 Q 头，仅对 K 和 V 取均值。两个变体沿用 12 层、192 维、RFF、SwiGLU、60 有效子载波接口和同一 V11 接收链路，各自训练学习星座、解映射器和 Part3 后端。

## 文件清单

| 目录 | 内容 |
|---|---|
| SP-MHA 源码 | [模型与权重转换](src/v11_frmcm_5p51m_sp_mha.py) · [共享投影前向](src/v11_sp_mha.py) · [三阶段训练](src/train_v11_frmcm_5p51m_sp_mha.py) |
| MQA 源码 | [模型与权重转换](src/v11_frmcm_5p51m_mqa.py) · [三阶段训练](src/train_v11_frmcm_5p51m_mqa.py) |
| [运行入口](launch.py) | 转换检查、训练、接收链路烟测和独立测试重放 |
| [checkpoints/sp_mha](checkpoints/sp_mha) | SP-MHA 转换初始化、最佳前端、独立 FP32 权重、星座与解映射器、Part3 后端、标定表 |
| [checkpoints/mqa](checkpoints/mqa) | MQA 对应的初始化、权重、后端及标定表 |
| [results](results) | 各自训练验证、模型校验、结构复杂度和三架构独立测试 |
| [artifacts.json](artifacts.json) | 文件大小、SHA-256 和原版捐赠权重标识 |

新增 10 个 Git LFS 对象，约 113.74 MB。训练、验证、标定、测试继续使用仓库原有的四个 CDL-A 数据划分。初始与训练后权重均在本目录。重训入口会从原版最佳 checkpoint 重新执行对应转换和监督微调。

## 同帧独立测试

使用相同 H、比特和 AWGN。每个模型使用各自训练得到的星座、后端和方差表。测试覆盖 0～20 dB，步长 2 dB。20 dB 共 12,384 帧、49,536 个码字。

| 模型 | 20 dB NMSE | 译码后 BER | BLER | 错误码字 |
|---|---:|---:|---:|---:|
| 原版 MHA | −44.921 dB | 0.32364% | 2.02277% | 1,002 |
| SP-MHA | −45.576 dB | 0.31937% | 2.01066% | 996 |
| MQA | −45.564 dB | 0.31801% | 2.00057% | 991 |

20 dB 下 MQA 相对 SP-MHA 的 BLER 差为 −0.0101 个百分点，成对 95% 区间为 [−0.0303, +0.0101] 个百分点。MQA 在本机 FP32 前端更快，SP-MHA 的参数和权重文件更小。

[独立测试曲线](results/comparison/MQA_TEST.png) · [训练曲线](results/comparison/TRAINING_VALIDATION.png) · [33 组测试点](results/comparison/test_points.csv) · [成对区间及逐帧数据](results/comparison) · [时延原始记录](results/comparison/latency_comparison.json)

## 运行

在仓库根目录操作。Windows 下将仓库放在 E 盘。使用 Python 3.12、支持所用 NVIDIA GPU 的 PyTorch 2.9.1 及匹配的 torchvision。首次下载模型和数据需要安装 Git LFS。

    git lfs pull
    python -m pip install sionna-no-rt==2.2.0 timm==1.0.22 einops==0.8.1 psutil==5.9.8
    python -B attention_variants/launch.py --architecture sp-mha --task preflight --run reproduce
    python -B attention_variants/launch.py --architecture sp-mha --task train --run reproduce
    python -B attention_variants/launch.py --architecture mqa --task preflight --run reproduce
    python -B attention_variants/launch.py --architecture mqa --task train --run reproduce

preflight 检查转换、真实信道前向、反向及权重回读。train 执行 6000 步前端真实标签微调、独立方差标定、8000 步星座与解映射器训练、8000 步 Part3 后端训练。相同运行名可以继续训练。两个架构使用各自独立的输出目录。

    python -B attention_variants/launch.py --architecture sp-mha --task smoke --run receiver_smoke
    python -B attention_variants/launch.py --architecture mqa --task replay --run independent_replay

smoke 读取附带的最佳前端和后端，用验证集上的两个帧运行 Part2、Part3 和 LDPC。replay 在独立测试集上按历史帧数和种子重放 Part3，并逐帧比较错误计数。跨 GPU 和软件版本的数值可能有差异。本地历史环境可以通过 --dependency-path 指向已经存在的依赖缓存。
