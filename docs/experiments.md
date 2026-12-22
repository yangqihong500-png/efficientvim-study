# 仓库审计与实验记录总账（EfficientViM 课程复现项目）

> 本文件严格遵循《深度学习》指导书（步骤 03、9.3 实验记录模板、附录）与《人工智能》工程代码规范（5.2 实验可复现），全程记录硬件、软件环境、上游仓库审计及每一次正式实验的完整可追溯证据。

---

## 1. 硬件与基础环境快照

| 项目 | 记录值 | 证据来源 |
| :--- | :--- | :--- |
| **实验主机** | Windows 11 (`LAPTOP-I2TCFNV7`)，通过 Tailscale (`100.86.153.122`) 远程 SSH 连接 | `audit/nvidia_smi.txt` |
| **GPU** | NVIDIA GeForce RTX 4050 Laptop GPU（6141 MiB VRAM，105W TGP） | `nvidia-smi` |
| **NVIDIA 驱动 / CUDA 上限** | Driver `596.49` / CUDA `13.2` | `nvidia-smi` |
| **Python 版本** | Python 3.11（Windows 实际运行环境 `C:\Program Files\Python311`） | `pip install` 路径输出 |
| **深度学习框架** | `torch==2.5.1+cu121`，`torchvision==0.20.1+cu121` | `audit/official_forward.txt` |
| **关键辅助库** | `timm==1.0.32`，`fvcore==0.1.5.post20221221` | `pip install` 输出 |
| **磁盘余量** | D 盘 `D:\dl-efficientvim` 约 24.6 GB 可用 | `dir` |

---

## 2. 上游官方仓库审计（步骤 03）

| 审计项 | 记录值 |
| :--- | :--- |
| **官方仓库地址** | `https://github.com/mlvlab/EfficientViM` |
| **锁定 Commit 哈希** | `304340cb9c339b61669250d058525c9cdadd5e93` |
| **开源许可证** | `MIT License`（Copyright (c) 2024 MLVLab） |
| **本地参考目录** | Windows：`D:\dl-efficientvim\reference\EfficientViM`（仅审计参考，不混入自建仓库） |
| **依赖审计发现** | 官方 `requirements.txt` 包含 Linux 专属 `triton` 与过时 `timm==0.5.4`；经源码审查 `classification/models/EfficientViM.py` 完全为纯 PyTorch 实现，不依赖 `triton` 或 `mamba-ssm`，在 Windows + PyTorch 2.5.1+cu121 + timm 1.0.32 下可直接运行。 |

---

## 3. 层级 A 运行复核：官方 EfficientViM-M1 单批前向日志

- **执行时间**：2026-12-16
- **审计脚本**：`scripts/audit_official_forward.py`
- **日志文件**：Windows `D:\dl-efficientvim\audit\official_forward.txt`

### 3.1 关键测量结果与论文对照

| 指标 | 本机实测（RTX 4050） | 原论文表 3（ImageNet-1K） | 核对结论 |
| :--- | :---: | :---: | :--- |
| 参数量（Params） | **6.68 M** | 6.7 M | 完全一致 |
| 计算量（FLOPs @ 224×224） | **238.9 M** | 239 M | 完全一致 |

### 3.2 各 Stage 张量尺寸诊断（224×224 vs 32×32）

| 位置 | 224×224（论文原设置） | 32×32（直接喂入 CIFAR-100） | 诊断结论 |
| :--- | :--- | :--- | :--- |
| **After Stem (16× 下采样)** | `(2, 128, 14, 14)` ($L=196$) | `(2, 128, 2, 2)` ($L=4$) | **空间特征崩塌**，$N=49 \gg L=4$ 违背 HSM-SSD 压缩前提 |
| **Stage 1 输出 / 隐藏状态** | `out=(2,128,14,14)`, `h=(2,128,49)` | `out=(2,128,2,2)`, `h=(2,128,49)` | 同上 |
| **Stage 2 输入 / 隐藏状态** | `(2, 192, 7, 7)` ($L=49$), `h=(2,192,25)` | `(2, 192, 1, 1)` ($L=1$), `h=(2,192,25)` | **完全退化为 1×1 空间点**，DWConv 失效 |
| **Stage 3 输入 / 隐藏状态** | `(2, 320, 4, 4)` ($L=16$), `h=(2,320,9)` | `(2, 320, 1, 1)` ($L=1$), `h=(2,320,9)` | 完全失去多尺度空间交互 |

### 3.3 课程规模 CIFAR-100 架构适配决策（待 Step 2 实现）

- **问题根源**：原版 `Stem` 含 4 层连续 `3×3 stride=2` 卷积（总下采样 $16\times$），专为 $224\times224$ 设计。
- **适配方案**：将课程规模 `EfficientViM` 的 `Stem` 调整为总 **$2\times$ 下采样**（仅 1 次 `stride=2`，其余 `stride=1`），使 $32\times32$ 输入经过 Stem 和两次 PatchMerging 后的空间分辨率依次为：
  - Stage 1: **$16\times16$（$L=256$）** vs 原论文 $14\times14$（$L=196$）
  - Stage 2: **$8\times8$（$L=64$）** vs 原论文 $7\times7$（$L=49$）
  - Stage 3: **$4\times4$（$L=16$）** vs 原论文 $4\times4$（$L=16$）
  各阶段 token 数量与原论文 ImageNet 设置高度对齐，完整保持 $N < L$（如 `[49, 25, 9]`）的 HSM-SSD 压缩特性！

---

## 4. 正式实验记录总表（按指导书 9.3 模板持续更新）

| 实验编号 | 研究问题 | 唯一改动 | 代码 Commit & 配置 | 环境与命令 | 关键结果（Val / Test / 资源） | 判断与结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `P1_Audit_M1_Forward` | 官方 M1 能否在 RTX 4050 复现结构与 FLOPs，直接喂 32×32 会怎样？ | 无（原版官方 M1） | 上游 `304340cb` | RTX 4050, PyTorch 2.5.1+cu121, `python audit\audit_official_forward.py` | 6.68M Params, 238.9M FLOPs; 32×32 在 Stage2 塌缩为 1×1 | **层级 A 通过**；证实必须修改 Stem 下采样倍率以适配 CIFAR-100 |
| `P1_Smoke_EfficientViM_Mini_seed42` | 统一训练器在 RTX 4050 真实 CIFAR-100 上能否无报错收敛并锁定划分？ | 2 epochs 冒烟配置 | `8852aac`, `configs/smoke_test.yaml` | RTX 4050, AMP fp16, BS=128, `python -m efficientvim_study.cli train --config configs/smoke_test.yaml --seed 42` | 划分锁定 `45000/5000`；ep1 val 18.20% → ep2 **26.60%**（top5 58.76%）；总耗时 94.3s（~47s/ep）；峰值显存 **720.4 MB** | **GPU 冒烟通过**；收敛健康、显存余量充足；发现 Windows 每轮重建 worker 耗时较高，开启 `persistent_workers` 优化 |
| `P1_Baseline_ResNet18_seed42/1024/2026` | 在锁定 CIFAR-100 划分上建立稳定、可复现的 ResNet-18 强基线 | 经典 CNN 基线（11.22M） | `6e03168` (+PR #7 断点修复), `configs/resnet18_cifar100.yaml` | RTX 4050, AMP fp16, 120 ep, BS=128, AdamW, 3 种子 `42/1024/2026` | Val Top-1: `75.20%` (ep113) / `75.74%` (ep115) / `75.88%` (ep116)，均值 **`75.61 ± 0.36%`**；完整 120 ep 耗时 `2347.1s / 2347.5s`（~39.1 min，seed42 续训后半程 `1077.7s`）；峰值显存 `528.5~570.5 MB` | **基线极其稳健**（3 种子标准差仅 0.36%，最佳轮次均在 113–116 轮）；训练配方与 120 轮调度设置合理，可作为公平对照与后续 KD 教师 |
| `P1_Baseline_MobileNetV3Small_seed42/1024/2026` | 建立轻量级 CNN 基线（1.62M 参数），验证低参数区间的准确率与显存基线 | 轻量 CNN 基线（1.62M） | `6e03168` (+PR #7 断点修复), `configs/mobilenetv3_small_cifar100.yaml` | RTX 4050, AMP fp16, 120 ep, BS=128, AdamW, 3 种子 `42/1024/2026` | Val Top-1: `66.62%` (ep111) / `66.06%` (ep114) / `65.96%` (ep99)，均值 **`66.21 ± 0.36%`**；完整 120 ep 耗时 `1593.2s / 1756.3s`（~27.9 min，seed1024 续训后 30 轮 `503.9s`）；峰值显存 `396.5~403.1 MB` | **轻量基线同样极其稳健**（标准差仅 0.36%），与 ResNet-18 构成清晰的参数–精度下界与上界锚点 |
| `P1_EfficientViM_M1_seed42/1024/2026` | 验证课程规模 EfficientViM-M1（5.94M）在同等基础增强下相对 CNN 基线的精度–成本折中（H1） | 课程规模 EfficientViM 主干（CifarStem 2x + HSM-SSD + MSF，5.94M） | `6e03168` (+PR #7 断点修复), `configs/efficientvim_cifar_m1.yaml` | RTX 4050, AMP fp16, 120 ep, BS=128, AdamW, 3 种子 `42/1024/2026` | Val Top-1: `68.64%` (ep109) / `69.48%` (ep105) / `69.62%` (ep120)，均值 **`69.25 ± 0.53%`**；耗时 `4824.5s / 4833.4s / 4839.8s`（~80.5 min）；峰值显存 `1413.0~1414.6 MB` | 显著高于 MobileNetV3-Small（**+3.04%**），但低于 ResNet-18（-6.36%），且训练末期 `train_top1` 达 `99.97%` 存在小数据过拟合；为后续 H2 消融与知识蒸馏拓展提供直接动机 |
| *(待填：P1_Ablation_ConvEquiv...)* | | | | | | |
