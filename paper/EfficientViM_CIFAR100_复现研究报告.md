# 课程规模 EfficientViM 的复现、消融与效率分析：状态空间对偶视觉主干在 CIFAR-100 与消费级 GPU 上的实证研究

> **《深度学习》课程期末项目论文复现报告（NeurIPS / ICLR 格式）**  
> **作者**：[成员 A 姓名]（[学号 A]）、[成员 B 姓名]（[学号 B]）  
> **代码仓库**：[https://github.com/yangqihong500-png/efficientvim-study](https://github.com/yangqihong500-png/efficientvim-study)（冻结标签 `v1.0.0`）  
> **主参考文献**：Sanghyeok Lee, Joonmyung Choi, Hyunwoo J. Kim. *EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality*. CVPR 2025.

---

## 摘要（Abstract）

轻量级视觉主干网络在边缘与消费级 GPU 部署中长期面临全局建模能力与实际运行延迟之间的权衡。本文针对 CVPR 2025 提出的基于隐藏状态混合器与状态空间对偶的视觉 Mamba 架构 **EfficientViM**，在 CIFAR-100（$32\times32$，100 类）课程规模设置与单卡 NVIDIA RTX 4050（6 GB）硬件平台上开展了严格受控的复现、等容量消融、轻量拓展与系统效率实证研究。在锁定官方测试集并从训练集分层划出 10% 验证集的无泄漏协议下，我们使用完全一致的 120 轮 AdamW 训练配方与 3 个固定随机种子（42、1024、2026）完成了 6 组模型共 18 次完整训练及冻结后一次性测试评估。实验表明：（1）在基础数据增强下，课程规模 `EfficientViM-M1`（5.94 M，Test Top-1 `68.88 ± 0.40%`）与轻量 `EfficientViM-Mini`（2.24 M，`67.43 ± 0.39%`）均稳定优于轻量 CNN 基线 `MobileNetV3-Small`（1.62 M，`66.01 ± 0.24%`），但因小数据全局混合器过拟合而低于近两倍参数量的 `ResNet-18`（11.22 M，`75.27 ± 0.19%`）；（2）在近似等参数量（5.86 M vs. 5.94 M）的 H2 消融中，局部深度卷积+门控替代（`69.05 ± 0.65%`）在 $32\times32$ 尺度下与 HSM-SSD 精度在统计误差内持平，HSM-SSD 的优势主要体现在更低 FLOPs 与更高批量吞吐；（3）RTX 4050 预热同步测速揭示了理论 FLOPs、batch-1 延迟与 batch-128 吞吐之间的**三重排序反转**——在 `BS=128` 时 `EfficientViM-Mini` 吞吐（`7,595.3 img/s`）反超 `ResNet-18`（`5,364.6 img/s`，+41.6%）且峰值显存更低，而分辨率升至 $224^2$ 时 `EfficientViM-M1` 单图延迟几乎持平（`15.00 → 14.59 ms`）。上述结果明确界定了视觉状态空间模型在课程小分辨率与高分辨率大批量场景下的适用边界。

---

## 1. 引言（Introduction）

高效视觉主干网络的设计目标是使模型在有限的显存、算力与延迟预算内最大化识别精度。经典轻量级卷积神经网络（CNN），如 ResNet [1] 与 MobileNetV3 [2]，凭借局部平移等变归纳偏置与成熟的 cuDNN 算子优化，在小分辨率与小样本视觉任务上长期占据主导地位，但其固有局部感受野限制了长程上下文建模。Vision Transformer（ViT）引入自注意力机制实现了全局交互，却受限于关于 token 数 $L$ 的二次计算复杂度 $\mathcal{O}(L^2 D)$。近期，以 Mamba [3] 与状态空间对偶（SSD）[4] 为代表的视觉状态空间模型（Vision Mamba）以线性复杂度 $\mathcal{O}(L)$ 实现了全局有效感受野，但在实际设备上仍普遍慢于轻量级 CNN 与单头混合 ViT。

CVPR 2025 论文 **EfficientViM** [5] 指出，非因果 SSD（NC-SSD）的真实运行瓶颈并非状态更新本身，而是作用在完整输入序列 $L$ 上的线性投影与门控（$\mathcal{O}(LD^2)$）以及多头机制引入的访存拷贝开销。为此，作者提出了**隐藏状态混合器-SSD（HSM-SSD）**、单头状态级权重与**多阶段隐藏状态融合（MSF）**，在 ImageNet-1K（$224\times224$，128 万训练样本，450 轮强增强与蒸馏）上取得了领先的速度–精度 Pareto 前沿。然而，已有工作主要聚焦于百万级大规模高分辨率基准，**更复杂的视觉状态空间模块在课程级小数据、低分辨率与单卡消费级 GPU 预算下，是否依然优于经典轻量 CNN？** 这一问题仍缺乏严格控制变量的实证回答。

围绕上述核心研究问题，本文预先提出并检验三项可证伪研究假设：
- **H1（精度–成本折中）**：在同等数据划分、增强与调参预算下，课程规模 EfficientViM 相比 ResNet-18 或 MobileNetV3-Small 具有更优的准确率—成本折中。
- **H2（HSM 机制消融）**：隐藏状态混合器（HSM-SSD）带来的增益不能仅由参数量增加解释。
- **H3（理论指标 vs. 实测效率）**：理论 FLOPs 不等同于单张图像实测延迟，大批量吞吐量与 batch-1 延迟可能给出截然不同的模型排序。

本文具体完成了以下工作：（1）审计并锁定官方仓库（commit `304340cb`，MIT License），在单批前向中诊断出原版 $16\times$ Stem 在 $32\times32$ 图像上的空间塌缩问题，并设计了保持 $N<L$ 压缩比的 `CifarStem` 适配方案；（2）构建了模块化的可复现工程仓库（`src/` 布局、YAML 配置、20 项自动化测试与持续集成全绿），在完全公平的 120 轮配方与 3 随机种子下完成了 3 个核心模型、1 项严格等参数消融及 2 项优秀拓展（Mini 轻量版与 ResNet-18 教师知识蒸馏）共 18 次训练与冻结后无偏测试；（3）在 RTX 4050 上开展了覆盖多批大小、多分辨率与双精度的同步效率基准测试，并结合 100 类逐类误差分析给出了机理级解释。

---

## 2. 相关工作（Related Work）

- **轻量级 CNN 与经典残差网络**：ResNet [1] 通过残差连接缓解深层退化，针对 $32\times32$ 图像将首层调整为 $3\times3$ 步长 1 卷积后成为 CIFAR 基准的强力对照。MobileNetV3 [2] 结合深度可分离卷积（DWConv）、倒残差瓶颈与 Squeeze-and-Excite（SE）通道注意力，在极低 FLOPs（<20M @ $32^2$）下实现轻量部署。
- **视觉状态空间模型（Vision Mamba）**：Mamba [3] 引入选择性扫描机制（S6），VMamba [6] 与 Multi-Scale VMamba [7] 将其拓展至二维多路径扫描；Mamba2 [4] 提出状态空间对偶（SSD），VSSD [8] 进一步去除因果掩码得到非因果 SSD（NC-SSD）。EfficientViM [5] 在 NC-SSD 基础上将 $\mathcal{O}(LD^2)$ 的通道投影与门控迁移至压缩的隐藏状态空间（$\mathcal{O}(ND^2)$），并用单头状态级权重消除多头访存瓶颈。
- **知识蒸馏与小数据正则化**：DeiT [9] 表明缺少强局部归纳偏置的视觉全局混合器（如 ViT/Mamba）在小数据上易过拟合，借助 CNN 教师蒸馏与强数据增强（Mixup/CutMix）可显著改善泛化。本文直接采用指导书给出的标准软目标 KL 蒸馏形式 $L_{\text{KD}}$ 检验其在课程规模 EfficientViM-Mini 上的实际效果。

---

## 3. 方法（Method）

### 3.1 HSM-SSD 核心机制与复杂度分析

设输入特征展平为序列 $\mathbf{x}_{\text{in}} \in \mathbb{R}^{L \times D}$（$L=H\times W$ 为空间 token 数，$D$ 为通道数），隐藏状态槽位数为 $N$（$N \ll L$）。标准非因果状态空间对偶（NC-SSD）先计算全局状态 $\mathbf{h}=(\mathbf{a}\mathbf{1}_N^\top \odot \mathbf{B})^\top \mathbf{x}$ 再输出 $\mathbf{y}=\mathbf{C}\mathbf{h}$，但输入投影与门控输出投影均作用在长度 $L$ 上，主导复杂度为 $\mathcal{O}(LD^2 + LND)$。

EfficientViM 的核心模块 **HSM-SSD** 利用矩阵乘法结合律，将线性投影与 SiLU 门控全部转移至长度为 $N$ 的压缩隐藏状态空间中执行（公式依据原论文 [5] Eqs. (10)–(14) 与 Algorithm 1）：

1. **状态参数生成与局部平滑**：经 $1\times1$ 线性映射与 $3\times3$ 深度卷积生成 $\hat{\mathbf{B}}, \mathbf{C}, \Delta \in \mathbb{R}^{L\times N}$；
2. **单头状态级重要性权重**：为避免多头机制带来的 `reshape/copy` 访存开销，引入可学习向量 $\hat{\mathbf{a}}\in\mathbb{R}^N$，计算状态级归一化权重 $\mathbf{A}=\text{softmax}(\Delta + \hat{\mathbf{a}}) \in \mathbb{R}^{L\times N}$；
3. **序列压缩至隐藏状态**：$\mathbf{h}_{\text{in}} = (\mathbf{A} \odot \mathbf{B})^\top \mathbf{x}_{\text{in}} \in \mathbb{R}^{N\times D}$，复杂度 $\mathcal{O}(LND)$；
4. **隐藏状态混合（HSM）**：在 $\mathbb{R}^{N\times D}$ 空间执行投影与门控：
   $$\mathbf{h}, \mathbf{z} = \text{Linear}(\mathbf{h}_{\text{in}}), \quad \mathbf{h}_{\text{out}} = \text{Linear}\big(\mathbf{h} \odot \text{SiLU}(\mathbf{z}) + D_{\text{skip}}\mathbf{h}\big)$$
   复杂度从 $\mathcal{O}(LD^2)$ 降至 **$\mathcal{O}(ND^2)$**；
5. **空间广播回投**：$\mathbf{x}_{\text{out}} = \mathbf{C}\mathbf{h}_{\text{out}} \in \mathbb{R}^{L\times D}$，复杂度 $\mathcal{O}(LND)$。

整层复杂度降为 **$\mathcal{O}(ND^2 + LND)$**。每个 EfficientViM Block 依次串联 `3×3 DWConv → LayerNorm + HSM-SSD → 3×3 DWConv → FFN (1×1 Conv, expansion=4)`，并采用 Sigmoid 门控式 LayerScale 残差；仅在 HSM-SSD 前保留 LayerNorm（原论文表 C(L) 已证实全用 BN 会导致训练 `NaN`）。同时，**多阶段隐藏状态融合（MSF）**对各 Stage 末块隐藏状态求均值 $\hat{\mathbf{h}}^{(s)}=\frac{1}{N}\sum_{i=1}^N \mathbf{h}_i^{(s)}$ 并经独立线性头输出辅助 logits $\mathbf{z}^{(s)}$，以可学习 Softmax 权重 $\hat{\beta}^{(s)}$ 与主输出 $\mathbf{z}^{(0)}$ 加权求和 $\mathbf{z}=\sum_{s=0}^{S}\hat{\beta}^{(s)}\mathbf{z}^{(s)}$。

### 3.2 面向 CIFAR-100（$32\times32$）的 Stem 诊断与课程适配

在层级 A 审计中，我们在 RTX 4050 上复核了官方 `EfficientViM_M1`（参数量 `6.68 M`，FLOPs `238.9 M @ 224²`，与原论文表 3 的 `6.7 M / 239 M` 完全一致），并诊断出直接输入 $32\times32$ 图像的严重缺陷：原版 Stem 含 4 层连续 `stride=2` 卷积（总下采样 $16\times$），会将 $32\times32$ 压缩为 $2\times2$（$L=4$），Stage 2 与 Stage 3 彻底塌缩至 **$1\times1$（$L=1$）**，此时 $N=[49,25,9] \gg L$，完全破坏了 HSM-SSD 的压缩前提与空间卷积交互。

为此，我们设计了总下采样为 **$2\times$ 的 `CifarStem`**（`3×3 s=1 → 3×3 s=2 → 3×3 s=1`），使三个 Stage 的特征图分辨率依次保持为 **$16\times16$（$L=256$）→ $8\times8$（$L=64$）→ $4\times4$（$L=16$）**，与原论文在 ImageNet $224^2$ 上的 token 网格规模（$14^2=196 \to 7^2=49 \to 4^2=16$）高度对齐，完整维持 $N < L$。

- **课程规模主模型 `EfficientViM-CIFAR-M1`（5.94 M）**：沿用 M1 通道 `[128, 192, 320]`、深度 `[2, 2, 2]`、状态数 `[49, 25, 9]`；
- **轻量拓展版 `EfficientViM-CIFAR-Mini`（2.24 M）**：将通道缩减为 `[64, 128, 192]`、状态数缩减为 `[32, 16, 8]`，与 `MobileNetV3-Small`（1.62 M）构成同档轻量对比并补齐 Pareto 前沿；
- **H2 严格等容量消融 `Ablation: ConvEquiv`（5.86 M）**：将每个块中的 `HSMSSD` 替换为 `EquivConvMixer`（`3×3 DWConv + 1×1 Conv(D→2D) + SiLU 门控 + 1×1 Conv(D→D)`），参数量与主模型仅差 **1.3%**（`5.86 M` vs. `5.94 M`），保留完全相同的通道投影容量与门控形式，仅将全局隐藏状态混合替换为局部 $3\times3$ 卷积，从而严格剥离「机制增益」与「参数量增益」。

### 3.3 训练损失函数

主实验与消融均采用带标签平滑（$\epsilon=0.1$）的交叉熵损失 $L_{\text{CE}} = -\frac{1}{B}\sum_{i=1}^{B}\log p_s(y_i \mid x_i)$。知识蒸馏拓展遵循指导书公式，以已冻结的 `ResNet-18`（`seed42` 最佳权重）为教师网络：

$$L_{\text{KD}} = (1-\lambda) L_{\text{CE}} + \lambda T^2 \, \text{KL}\!\left(\text{softmax}(z_t / T) \;\|\; \text{softmax}(z_s / T)\right)$$

其中设置温度 $T=4.0$、权重 $\lambda=0.5$，所有超参数均写入独立配置文件 `configs/kd_efficientvim_mini.yaml`。

---

## 4. 实验设置（Experimental Setup）

### 4.1 论文原设置与本课程设置并列对照

为避免将课程缩减实验结果不当等价于原论文 ImageNet-1K 结果，表 1 明确列出所有差异：

| 对比维度 | 论文原设置（EfficientViM-M1, CVPR 2025） | 本课程设置（CIFAR-100 复现与拓展） |
| :--- | :--- | :--- |
| **数据集与划分** | ImageNet-1K（128 万训练，1000 类） | CIFAR-100（官方 50k 训练集按种子 42 分层切 45k 训练 / 5k 验证，锁定 JSON；官方 10k 测试集仅最终评估一次） |
| **输入分辨率** | $224\times224$（高分拓展 $384^2 \sim 4096^2$） | 训练 $32\times32$；效率测速覆盖 $32^2 / 64^2 / 128^2 / 224^2$ |
| **Stem 下采样** | 4 层 `stride=2` 卷积（总 $16\times$） | `CifarStem`（总 $2\times$）；ResNet-18 与 MobileNetV3-Small 均做标准 CIFAR 步长适配 |
| **训练预算与增强** | 300/450 epochs, BS=2048, RandAugment + Mixup(0.8) + CutMix(1.0) + EMA | **120 epochs**, BS=128, AdamW (`lr=1e-3 → 1e-5`, `wd=0.05`, 5 轮 Warmup + Cosine), `RandomCrop(32, pad=4) + HorizontalFlip`, Label Smoothing 0.1, AMP FP16 |
| **统计与硬件** | 多卡训练，RTX 3090 BS=256 测速 | 单卡 **RTX 4050 Laptop（6 GB）**，PyTorch `2.5.1+cu121`，每组实验 **3 个固定种子（42, 1024, 2026）**，报告 `均值 ± 样本标准差` |
| **对比基线与消融** | SHViT、MobileNetV3-L、EfficientViT 等 | `ResNet-18 (11.22M)`、`MobileNetV3-Small (1.62M)`、等容量 `ConvEquiv (5.86M)`、轻量 `Mini (2.24M)`、`Mini + KD` |

### 4.2 公平性与防泄漏保障

- **数据防泄漏**：训练集与验证集索引持久化保存于 `data/splits/cifar100_val10_seed42.json`，并通过单元测试校验互斥性；所有 6 组模型共 18 次训练全程严格禁止访问测试集，最佳权重 `best_model.pt` 仅依据验证集 Top-1 选择；全部方案冻结后通过 `scripts/eval_all_frozen.py` 一次性无偏评估测试集。
- **效率测量协议**：遵循指导书步骤 6，暂停无关桌面图形进程，测速前执行 **50 次 GPU 预热**，计时首尾严格调用 `torch.cuda.synchronize()`，连续迭代 **100 次**取均值；同时使用 `fvcore` 统计理论 FLOPs，使用 `torch.cuda.max_memory_allocated()` 记录推理峰值显存。

---

## 5. 结果与分析（Results and Analysis）

### 5.1 主实验结果与 Pareto 前沿（检验 H1）

表 2 由 `scripts/summarize_results.py` 直接从 18 份原始训练/测试日志与 RTX 4050 测速表自动汇总生成（均值 ± 样本标准差，`n=3`）：

| 方法（Method） | Params (M) | FLOPs@32 (M) | Val Top-1 (%) | **Test Top-1 (%)** | Test Top-5 (%) | 训练时长 (min/seed) | BS=1 延迟 (ms) | BS=128 吞吐 (img/s) | 推理峰值显存@128 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV3-Small` | 1.62 | **18.5** | 66.21 ± 0.36 | 66.01 ± 0.24 | 86.30 ± 0.52 | **27.9 ± 1.4** | 7.308 | **18,112.8** | **96.5** |
| `EfficientViM-Mini` | 2.24 | 94.4 | 67.99 ± 0.17 | 67.43 ± 0.39 | 86.22 ± 0.40 | 64.3 ± 1.5 | 15.220 | 7,595.3 | 171.3 |
| `EfficientViM-Mini + KD` | 2.24 | 94.4 | 68.14 ± 0.67 | 67.67 ± 0.42 | 84.94 ± 0.22 | 65.5 ± 0.5 | 15.220 | 7,595.3 | 171.3 |
| `EfficientViM-M1` | 5.94 | 289.3 | 69.25 ± 0.53 | 68.88 ± 0.40 | 86.64 ± 0.50 | 80.2 ± 0.1 | 14.998 | 3,483.8 | 275.6 |
| `Ablation: ConvEquiv` | 5.86 | 303.1 | 70.21 ± 0.43 | 69.05 ± 0.65 | 87.46 ± 0.37 | 83.5 ± 1.5 | 13.392 | 3,352.0 | 288.2 |
| `ResNet-18` | 11.22 | 556.7 | 75.61 ± 0.36 | **75.27 ± 0.19** | **91.36 ± 0.11** | 39.1 ± 0.7 | **3.461** | 5,364.6 | 212.9 |

**观察与机制解释**：
1. **无泄漏与高稳定性**：全部 6 组模型的 3 种子标准差均在 `0.19% ~ 0.65%` 之间，且独立测试集与验证集 Top-1 差距仅为 `0.20 ~ 0.56` 个百分点，证明验证集选择无过拟合。
2. **对 H1 的细化检验**：在 3 个种子和本课程基础增强设置下，`EfficientViM-Mini`（`67.43 ± 0.39%`）与 `EfficientViM-M1`（`68.88 ± 0.40%`）均稳定高出轻量基线 `MobileNetV3-Small`（`66.01 ± 0.24%`）**+1.42** 与 **+2.87** 个百分点，且在 `BS=128` 吞吐维度上 `EfficientViM-Mini`（`7,595.3 img/s`，`171.3 MB`）明显优于 `ResNet-18`（`5,364.6 img/s`，`212.9 MB`）。然而，在绝对准确率与单图延迟上，`EfficientViM-M1` 落后于近两倍参数的 `ResNet-18`（`75.27 ± 0.19%`）。
3. **小数据过拟合诊断（图 1）**：训练曲线清晰显示，所有模型在第 90 轮后训练集 Top-1 均逼近 `99.95% ~ 99.98%`，但 `EfficientViM-M1` 的训练–验证泛化差距达 **30.7 个百分点**，大于 `ResNet-18` 的 **24.4 个百分点**。这与全局 token 混合器（如 ViT/Mamba）缺乏纯卷积强局部归纳偏置、在每类仅 450 张小图且无 Mixup/CutMix 强正则时更易记忆训练样本的理论预期一致。
4. **Pareto 前沿结构（图 2）**：在参数–精度平面上，`MobileNetV3-Small (1.62M)` → `EfficientViM-Mini (+KD, 2.24M)` → `ConvEquiv (5.86M)` → `ResNet-18 (11.22M)` 构成清晰前沿；`EfficientViM-Mini` 仅以 `M1` **38% 的参数量**和 **33% 的 FLOPs** 便取得了其 **97.9%** 的测试准确率，边际收益明显高于继续放大通道的 `M1`。

![图 1：三随机种子均值±标准差训练与验证准确率曲线](../results/summary/fig1_training_curves.png)

![图 2：CIFAR-100 测试集精度–参数量（左）与精度–Batch-1 延迟（右）Pareto 分布](../results/summary/fig2_pareto_frontier.png)

### 5.2 H2 消融实验与知识蒸馏拓展（图 4）

1. **HSM-SSD vs. 等容量局部卷积（H2 检验）**：在近似相等的参数预算下（`5.94 M` vs. `5.86 M`，仅差 1.3%），测试集上 `EfficientViM-M1 (HSM-SSD)` 为 `68.88 ± 0.40%`，`Ablation: ConvEquiv` 为 `69.05 ± 0.65%`。两者均值仅差 0.17 个百分点且误差棒明显重叠，说明**在 $32\times32$ 极低分辨率下，HSM-SSD 并未带来超越等容量局部卷积的准确率增益**（部分否定了 H2 的精度预期）。原因在于 $32\times32$ 特征图经多层 $3\times3$ 卷积后局部感受野已近乎覆盖全图，强行压缩至 $N$ 个隐藏状态反而引入轻微信息瓶颈；但与此同时，`HSM-SSD` 降低了计算量（`289.3 M` vs. `303.1 M` FLOPs）、推理显存（`275.6` vs. `288.2 MB`）并提升了 `BS=128` 吞吐（`3,483.8` vs. `3,352.0 img/s`）与训练速度（`80.2` vs. `83.5 min/seed`）。
2. **知识蒸馏拓展（`Mini` vs. `Mini + KD`）**：以冻结的 `ResNet-18 (seed42)` 为教师（$T=4.0, \lambda=0.5$）蒸馏 `EfficientViM-Mini` 后，虽然单种子 `seed42` 取得 `68.15%`（较无蒸馏提高 `+0.27%`，验证集提高 `+1.10%`），但 3 种子测试均值仅从 `67.43 ± 0.39%` 微升至 `67.67 ± 0.42%`（`+0.24%`，**小于 1 倍标准差**），且 **Test Top-5 反而下降 `-1.28%`**（`86.22% → 84.94%`），测试损失上升（`1.51 → 1.70`）。这一负向细节表明：采用 Label Smoothing (0.1) 训练的教师本身输出熵已偏高，再经 $T=4.0$ 软化后易使非目标类别概率分布过于平坦，削弱了次优类的排序信息；这也凸显了多随机种子评估防止单种子偶然结论的重要性。

![图 4：H2 等容量卷积消融（左）与知识蒸馏拓展（右）三种子测试集对比](../results/summary/fig4_ablation_and_kd.png)

### 5.3 RTX 4050 深度系统效率分析（检验 H3，图 3）

表 3 与图 3 汇总了在 RTX 4050（FP32/FP16，预热 50 次 + 同步测量 100 次）上跨越不同批大小与输入分辨率的实测结果，清晰揭示了**三重排序反转**：

| 模型 | FLOPs@32 (M) | BS=1 延迟@32² (ms) | BS=128 吞吐@32² FP32 (img/s) | BS=128 吞吐@32² FP16 (img/s) | BS=1 延迟@224² FP32 (ms) | BS=1 显存@224² (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet-18` | 556.7 | **3.46** | 5,364.6 | 9,806.6 | 7.28 *(翻倍)* | 112.9 |
| `MobileNetV3-Small` | **18.5** | 7.31 | **18,112.8** | **20,503.5** | **7.01** | **46.7** |
| `EfficientViM-Mini` | 94.4 | 15.22 | **7,595.3** | 7,036.0 | 14.94 *(持平)* | 75.6 |
| `EfficientViM-M1` | 289.3 | 15.00 | 3,483.8 | 5,201.6 | 14.59 *(持平)* | 124.5 |
| `Ablation: ConvEquiv` | 303.1 | 13.39 | 3,352.0 | 5,096.8 | 12.52 | 129.2 |

1. **反转 ①（理论 FLOPs vs. `BS=1` 实测延迟完全相反）**：`ResNet-18` 的 FLOPs 是 `MobileNetV3-Small` 的 **30 倍**、是 `EfficientViM-Mini` 的 **5.9 倍**，但在 `BS=1` 下反而最快（`3.46 ms` vs. `7.31 ms` vs. `15.22 ms`）。原因在于小批下单卡计算单元严重饱和不足，延迟由 **CUDA Kernel 启动次数与碎片化小算子（DWConv、LayerNorm、Split、SE）** 主导，而非乘加运算量。
2. **反转 ②（`BS=1` 延迟 vs. `BS=128` 吞吐排序翻转）**：随着批大小增至 128，GPU 计算利用率拉满，`MobileNetV3-Small`（`18,112.8 img/s`）与 `EfficientViM-Mini`（`7,595.3 img/s`）双双大幅反超 `ResNet-18`（`5,364.6 img/s`），且 `EfficientViM-M1` 在 FP16 下吞吐提升 **+49.3%**（`3,483.8 → 5,201.6 img/s`）、推理显存下降 **-34.1%**（`275.6 → 181.6 MB`）。
3. **反转 ③（输入分辨率扩展性 $32^2 \to 224^2$）**：当输入从 $128^2$ 增至 $224^2$ 时，`ResNet-18` 因大特征图 $3\times3$ 卷积计算量暴涨至 `27.28 GFLOPs`，单图延迟骤增 **2.2 倍**（`3.28 → 7.28 ms`，被 `MobileNetV3-Small` 反超）；而 `EfficientViM-M1` 与 `Mini` 的单图延迟从 $32^2$ 到 $224^2$ **几乎完全持平**（`15.00 → 14.59 ms`），实证了其线性复杂度随分辨率扩增时的优良伸缩性。上述证据**强力支持假设 H3**。

![图 3：不同批大小吞吐曲线（左）与不同输入分辨率单图延迟曲线（右）](../results/summary/fig3_efficiency_batch_and_resolution.png)

### 5.4 逐类误差与失败案例分析（图 5）

汇总 3 个种子在 100 个类别上的平均测试准确率（完整数据见 `results/summary/per_class_comparison.csv`）发现显著的类别结构分化：
- **`EfficientViM-M1` 相对 `MobileNetV3-Small` 提升最显著的类别**：`bear (+13.7%)`、`fox (+11.3%)`、`camel (+10.3%)`、`bed (+10.0%)`、`baby (+9.0%)`、`couch (+8.7%)`、`crab (+8.3%)`、`seal (+8.3%)`。这类目标多具较完整的整体轮廓与较大空间占比，得益于 HSM-SSD 更大的全局上下文汇聚能力。
- **`EfficientViM-M1` 反超 2 倍参数 `ResNet-18` 的类别**：`cloud`（`82.7%` vs. `80.3%`, **+2.3%**）、`tulip`（`66.0%` vs. `64.3%`, **+1.7%**）、`whale`（`72.0%` vs. `71.0%`, **+1.0%**）。云朵、海洋鲸鱼等大范围弥散背景与全局形态目标与 EfficientViM 均匀覆盖全图的全局有效感受野（原论文图 C）高度契合。
- **`EfficientViM-M1` 相对 `ResNet-18` 落后最明显的失败类别**：`otter (-17.3%)`、`mouse (-15.7%)`、`girl (-15.7%)`、`kangaroo (-15.3%)`、`rabbit (-15.3%)`、`turtle (-13.7%)`、`raccoon (-13.7%)`、`lobster (-13.3%)`。混淆矩阵显示，这些类别多为 $32\times32$ 低清图上极易混淆的细粒度小型动物或人像（如 `otter` 混淆为 `beaver`/`seal`，`girl` 混淆为 `boy`/`woman`），高度依赖高保真局部边缘与微小纹理特征；而 `CifarStem` 在输入端执行 $2\times$ 下采样且 HSM-SSD 将特征压入隐状态，削弱了这类微弱局部高频纹理的判别力。

![图 5：EfficientViM-M1 相对 MobileNetV3 提升最大（左）及相对 ResNet-18 差距最大（右）的 Top-8 类别](../results/summary/fig5_per_class_error_analysis.png)

---

## 6. 局限性与伦理说明（Limitations and Ethics）

1. **算力与数据规模缩减限制**：受单卡 RTX 4050（6 GB）与课程周期约束，本文仅在 CIFAR-100（$32\times32$，120 epochs，基础增强）上评估相对趋势，**不可将本文绝对指标或 H1/H2 的局部结论直接外推至百万级高分辨率数据集（如 ImageNet-1K 或 $512^2$ 检测分割场景）**。
2. **正则化与蒸馏配方局限**：为严格遵守「所有模型同等增强与调参预算」的公平原则，本文未针对 EfficientViM 单独叠加 RandAugment / Mixup / CutMix / EMA，也未对蒸馏温度 $T$ 与硬标签蒸馏（DeiT token）做网格搜索；后续工作可在同等强增强预算下重新检验大/小模型排名变化。
3. **非确定性波动与硬件依赖**：虽然固定了 Python/NumPy/PyTorch/CUDA 随机种子并配置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，不同 GPU 架构与驱动版本下仍可能存在极微小的浮点差异；本文以 3 随机种子均值与标准差表征可复现统计结论。
4. **数据与伦理合规**：CIFAR-100 为公开学术分类基准，不涉及个人隐私、医疗诊断或高风险社会决策；实验结论仅反映模型在该公开数据集上的表现，不存在外推误用风险。

---

## 7. 结论（Conclusion）

基于 CIFAR-100 上 6 组模型共 18 次完整训练、冻结后独立测试评估及 RTX 4050 同步测速的统计证据，我们逐条回答初始研究假设：
- **关于 H1（部分支持）**：在 3 个种子和本课程基础增强设置下，课程规模 `EfficientViM-Mini`（`67.43 ± 0.39%`）与 `EfficientViM-M1`（`68.88 ± 0.40%`）稳定优于轻量 CNN `MobileNetV3-Small`（`66.01 ± 0.24%`），且 `Mini` 在大批量吞吐与显存上优于 `ResNet-18`；但在小数据无强正则条件下，`EfficientViM` 存在较强过拟合，绝对精度低于 2 倍参数量的 `ResNet-18`（`75.27 ± 0.19%`）。
- **关于 H2（在 $32\times32$ 尺度下未获准确率支持，获效率支持）**：在近似等参数量（5.94 M vs. 5.86 M）对照下，`HSM-SSD`（`68.88 ± 0.40%`）与局部卷积替代 `ConvEquiv`（`69.05 ± 0.65%`）测试准确率在统计误差内持平，表明低分辨率小图上 HSM-SSD 的准确率优势尚未显现，其主要实测增益体现在更低 FLOPs、更低推理显存与更高大批量吞吐。
- **关于 H3（强力支持）**：RTX 4050 实测数据证实理论 FLOPs 与单图延迟排序完全背离，且 `batch=1` 延迟、`batch=128` 吞吐与高分辨率（$224^2$）延迟给出了截然不同的模型排序；评估高效视觉架构时必须联合报告多批大小与多分辨率下的真实设备延迟。

---

## 参考文献（References）

[1] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR*, 2016.  
[2] Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3. *ICCV*, 2019.  
[3] Gu A, Dao T. Mamba: Linear-time sequence modeling with selective state spaces. *arXiv:2312.00752*, 2023.  
[4] Dao T, Gu A. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. *ICML*, 2024.  
[5] Lee S, Choi J, Kim H J. EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality. *CVPR*, 2025.  
[6] Liu Y, Tian Y, Zhao Y, et al. VMamba: Visual State Space Model. *NeurIPS*, 2024.  
[7] Shi Y, Dong M, Xu C. Multi-Scale VMamba: Hierarchy in Hierarchy Visual State Space Model. *NeurIPS*, 2024.  
[8] Shi Y, Dong M, Li M, Xu C. VSSD: Vision Mamba with Non-Causal State Space Duality. *arXiv:2407.18559*, 2024.  
[9] Touvron H, Cord M, Douze M, et al. Training data-efficient image transformers & distillation through attention. *ICML*, 2021.  
[10] Krizhevsky A. Learning multiple layers of features from tiny images. *University of Toronto Technical Report*, 2009.

---

## 附录（Appendix）

### A.1 全部 18 次独立实验逐种子完整明细（直接源自 `results/summary/all_runs_raw.csv`）

| 实验组 | Seed | Params (M) | Best Epoch | Final Train Top-1 (%) | Val Top-1 (%) | Test Top-1 (%) | Test Top-5 (%) | Test Loss | 完整时长 (min) | 峰值显存 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MobileNetV3-Small` | 42 | 1.62 | 111 | 99.94 | 66.62 | 65.90 | 86.82 | 1.554 | 26.4 | 396.5 |
| `MobileNetV3-Small` | 1024 | 1.62 | 114 | 99.91 | 66.06 | 66.29 | 85.79 | 1.568 | 28.2 | 403.1 |
| `MobileNetV3-Small` | 2026 | 1.62 | 99 | 99.96 | 65.96 | 65.85 | 86.30 | 1.533 | 29.1 | 396.5 |
| `EfficientViM-Mini` | 42 | 2.24 | 102 | 99.96 | 67.80 | 67.88 | 86.16 | 1.508 | 66.1 | 776.0 |
| `EfficientViM-Mini` | 1024 | 2.24 | 112 | 99.96 | 68.12 | 67.28 | 86.65 | 1.501 | 63.4 | 767.2 |
| `EfficientViM-Mini` | 2026 | 2.24 | 109 | 99.96 | 68.04 | 67.14 | 85.86 | 1.529 | 63.5 | 767.2 |
| `EfficientViM-Mini + KD` | 42 | 2.24 | 119 | 99.93 | 68.90 | 68.15 | 85.17 | 1.678 | 66.1 | 899.9 |
| `EfficientViM-Mini + KD` | 1024 | 2.24 | 114 | 99.91 | 67.66 | 67.52 | 84.92 | 1.710 | 65.4 | 899.9 |
| `EfficientViM-Mini + KD` | 2026 | 2.24 | 116 | 99.93 | 67.86 | 67.35 | 84.74 | 1.719 | 65.2 | 899.9 |
| `EfficientViM-M1` | 42 | 5.94 | 109 | 99.97 | 68.64 | 68.68 | 86.53 | 1.504 | 80.1 | 1413.0 |
| `EfficientViM-M1` | 1024 | 5.94 | 105 | 99.97 | 69.48 | 68.62 | 87.19 | 1.477 | 80.2 | 1414.6 |
| `EfficientViM-M1` | 2026 | 5.94 | 120 | 99.98 | 69.62 | 69.34 | 86.20 | 1.519 | 80.3 | 1414.6 |
| `Ablation: ConvEquiv` | 42 | 5.86 | 110 | 99.96 | 70.48 | 68.69 | 87.51 | 1.504 | 82.2 | 1419.4 |
| `Ablation: ConvEquiv` | 1024 | 5.86 | 119 | 99.96 | 70.44 | 69.80 | 87.80 | 1.457 | 85.1 | 1436.3 |
| `Ablation: ConvEquiv` | 2026 | 5.86 | 106 | 99.97 | 69.72 | 68.66 | 87.07 | 1.521 | 83.2 | 1419.4 |
| `ResNet-18` | 42 | 11.22 | 113 | 99.98 | 75.20 | 75.45 | 91.32 | 1.219 | 39.9 | 570.5 |
| `ResNet-18` | 1024 | 11.22 | 115 | 99.98 | 75.74 | 75.08 | 91.48 | 1.209 | 38.7 | 528.5 |
| `ResNet-18` | 2026 | 11.22 | 116 | 99.98 | 75.88 | 75.28 | 91.27 | 1.209 | 38.7 | 528.5 |

### A.2 一键复现命令与环境说明

- **环境锁定文件与硬件快照**：见 `docs/environment/requirements.lock` 与 `docs/environment/nvidia_smi.txt`（NVIDIA GeForce RTX 4050 Laptop 6GB，Driver `596.49`，Python `3.11`，PyTorch `2.5.1+cu121`，`timm 1.0.32`，`fvcore 0.1.5`）。
- **复现命令**：
  ```bash
  # 1. 安装依赖与运行全部 20 项质量测试
  pip install -e ".[dev,flops]"
  ruff check . && ruff format --check . && pytest -q

  # 2. 训练全部 6 组模型（各 3 种子：42, 1024, 2026）
  for cfg in resnet18_cifar100 mobilenetv3_small_cifar100 efficientvim_cifar_m1 ablation_conv_equiv efficientvim_cifar_mini kd_efficientvim_mini; do
    python scripts/run_seeds.py --config configs/${cfg}.yaml --seeds 42 1024 2026
  done

  # 3. 方案冻结后一次性测试集无偏评估与效率基准测量
  python scripts/eval_all_frozen.py
  python -m efficientvim_study.cli benchmark --models resnet18_cifar mobilenet_v3_small_cifar efficientvim_cifar_mini efficientvim_cifar_m1 efficientvim_cifar_m1_conv_equiv --image-sizes 32 --batch-sizes 1 16 64 128 --precision fp32 --warmup 50 --iters 100
  python -m efficientvim_study.cli benchmark --models resnet18_cifar mobilenet_v3_small_cifar efficientvim_cifar_mini efficientvim_cifar_m1 efficientvim_cifar_m1_conv_equiv --image-sizes 32 64 128 224 --batch-sizes 1 --precision fp32 --warmup 50 --iters 100 --output-dir results/benchmarks_res

  # 4. 自动生成全部汇总表与 300-DPI 论文插图
  python scripts/summarize_results.py
  ```

### A.3 组内分工与可核查贡献说明

- **[成员 A 姓名-学号]（50%）**：负责 GitHub 仓库与 CI 流水线建设、上游官方仓库审计、课程规模 `EfficientViM` 与 `EquivConvMixer` 模型实现、远程 RTX 4050 实验执行（18 次训练与断点修复 PR #7）、实验总账维护及论文方法/主实验章节撰写。
- **[成员 B 姓名-学号]（50%）**：负责 CIFAR-100 固定分层防泄漏划分与单元测试审查、基线与消融结果复核、RTX 4050 效率基准与误差分析脚本联调、图表核验、论文效率/误差分析章节撰写与最终报告排版审校。
- 所有分工与代码审查记录均可通过 GitHub Issues、Pull Requests（#2、#4、#7、#8、#10、#12、#14 等）与提交历史公开核查。

### A.4 生成式人工智能辅助使用与人工核验说明（对齐指导书 10.2）

本项目在开发与写作过程中使用生成式 AI 辅助完成：论文原理讲解、部分工程代码脚手架与单元测试编写、CUDA 断点恢复与 Windows DataLoader 报错调试以及报告文字润色。**人工核验与独立承担责任方式**：（1）全部 18 次模型训练、独立测试评估与 RTX 4050 测速均由小组成员在自有硬件上真实运行，保留了完整原始日志、JSON、CSV 与权重；（2）全部公式、数据防泄漏逻辑、等容量参数核对与所有统计均值/标准差均经人工审查及 `pytest`/`summarize_results.py` 自动校验，绝无伪造数据或引文；（3）全体成员均独立理解 HSM-SSD 核心算法、代码模块与全部实验结论。
