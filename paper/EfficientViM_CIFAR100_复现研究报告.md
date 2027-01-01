# 课程规模 EfficientViM 的复现、消融与效率分析：状态空间对偶视觉主干在 CIFAR-100 与消费级 GPU 上的实证研究

> *Course-Scale Reproduction, Ablation, and Efficiency Analysis of EfficientViM: An Empirical Study of State Space Duality Vision Backbones on CIFAR-100*  
> 《深度学习》课程期末项目研究报告  
> 作者：杨奇鸿（202425330124）、杨猛（202425330227）  
> 代码仓库：[https://github.com/yangqihong500-png/efficientvim-study](https://github.com/yangqihong500-png/efficientvim-study)（标签 `v1.0.0`）  
> 主参考文献：Sanghyeok Lee, Joonmyung Choi, Hyunwoo J. Kim. *EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality*. CVPR 2025.

---

## 摘要（Abstract）

轻量级视觉主干在边缘和消费级 GPU 上的部署通常需要在全局建模能力与实际推理延迟之间取得平衡。本文针对 CVPR 2025 提出的视觉状态空间模型 EfficientViM 在小规模低分辨率数据集上是否优于经典轻量卷积网络这一问题，在 CIFAR-100（$32\times32$，100 类）和单卡 NVIDIA RTX 4050（6 GB）环境下进行了课程规模复现、等容量消融、轻量变体拓展与推理效率测试。实验采用固定分层划分（45k 训练 / 5k 验证 / 10k 测试），针对 $32\times32$ 输入设计了维持压缩比 $N < L$ 的 `CifarStem`（$2\times$ 下采样），并在相同的 120 轮 AdamW 训练配置与 3 个随机种子（42、1024、2026）下完成了 6 组模型共 18 次训练及冻结后一次性测试评估。结果显示：（1）在基础数据增强下，EfficientViM-M1（5.94 M，Test Top-1 68.88 ± 0.40%）与轻量 EfficientViM-Mini（2.24 M，67.43 ± 0.39%）均稳定高于 MobileNetV3-Small（1.62 M，66.01 ± 0.24%），但受小样本过拟合影响低于参数量更大的 ResNet-18（11.22 M，75.27 ± 0.19%）；（2）在近似等参数量（5.94 M vs. 5.86 M）对照中，HSM-SSD 与局部深度卷积+门控替代模块 ConvEquiv（69.05 ± 0.65%）在 $32\times32$ 尺度下准确率持平，前者的优势主要表现在更低 FLOPs、更低显存占用和更高大批量吞吐；（3）RTX 4050 同步测速表明理论 FLOPs、batch-1 延迟与 batch-128 吞吐存在排序反转，BS=128 时 EfficientViM-Mini 吞吐（7,595.3 img/s）高于 ResNet-18（5,364.6 img/s，+41.6%）且显存更低，输入分辨率增至 $224^2$ 时 EfficientViM-M1 单图延迟基本持平（15.00 → 14.59 ms）。这些结果说明，视觉状态空间模型在小分辨率课程规模下不易在精度上超越强残差 CNN，但在高分辨率与大批量部署场景下仍体现出与理论线性复杂度相符的效率优势。

**关键词**：EfficientViM；状态空间对偶（SSD）；隐藏状态混合器（HSM）；CIFAR-100；等容量消融；设备实测延迟

---

## 1. 引言（Introduction）

高效视觉主干网络的核心目标是在有限的显存、算力和延迟预算内尽量提高识别准确率。经典卷积神经网络（CNN），如 ResNet [1] 和 MobileNetV3 [2]，凭借局部平移等变归纳偏置和成熟的 cuDNN 算子优化，在小分辨率、小样本分类任务上长期保持竞争力，但局部感受野使其难以直接捕获长程依赖。Vision Transformer（ViT）通过自注意力实现了全局交互，但其计算复杂度随 token 数 $L$ 呈二次增长 $\mathcal{O}(L^2 D)$。近年来，以 Mamba [3] 和状态空间对偶（SSD）[4] 为代表的视觉状态空间模型以线性复杂度 $\mathcal{O}(L)$ 获得全局感受野，但在实际 GPU 推理中仍常慢于轻量 CNN 与单头混合架构。

CVPR 2025 的 EfficientViM [5] 指出，非因果 SSD（NC-SSD）的实际耗时瓶颈并非状态更新本身，而是作用在完整序列长度 $L$ 上的线性投影与门控（$\mathcal{O}(LD^2)$）以及多头机制带来的访存拷贝开销。为此，论文提出了隐藏状态混合器-SSD（HSM-SSD）、单头状态级权重和多阶段隐藏状态融合（MSF），在 ImageNet-1K（$224\times224$，128 万训练样本，300/450 轮强增强与蒸馏）上取得了较好的速度–精度折中。然而，现有评估多集中于百万级高分辨率数据集，视觉状态空间模块在数据规模较小、分辨率较低且算力受限于单卡消费级 GPU 时，相比经典轻量 CNN 的实际表现仍值得通过控制变量实验进一步检验。

### 1.1 研究问题与假设

本文聚焦的问题是：在 CIFAR-100（$32\times32$）与单卡 RTX 4050 条件下，课程规模 EfficientViM 的准确率、等容量消融表现与实测效率相对于经典 CNN 基线有何差异。实验中，自变量为网络架构与混合器类型（MobileNetV3-Small、EfficientViM-Mini、EfficientViM-Mini + KD、EfficientViM-M1、等容量卷积替代 ConvEquiv、ResNet-18）以及测速时的批大小（1、16、64、128）、输入分辨率（$32^2$、$64^2$、$128^2$、$224^2$）与精度格式（FP32/FP16）；因变量包括独立测试集 Top-1/Top-5 准确率与损失、参数量、FLOPs、训练时长与峰值显存、单图延迟、大批量吞吐及逐类准确率。为保证公平性，所有模型共享同一固定分层划分 JSON、预处理与基础数据增强、120 轮 AdamW 训练调度、AMP 混合精度和 3 个随机种子（42、1024、2026），结果均报告样本均值 ± 标准差，且每项数值均可追溯至对应配置文件、原始日志与汇总脚本。

围绕上述问题，本文预先设定三项可检验假设：
- **H1（精度–成本折中）**：在相近参数量/FLOPs 与同等训练预算下，课程规模 EfficientViM 相比 ResNet-18 或 MobileNetV3-Small 具有更优的准确率—成本折中。
- **H2（HSM 机制消融）**：隐藏状态混合器（HSM-SSD）带来的增益不能仅由参数量增加解释。
- **H3（理论指标与实测效率）**：理论 FLOPs 不等同于单张图像实测延迟；大批量吞吐量与 batch-1 延迟可能给出不同的模型排序。

### 1.2 主要工作

本文工作主要包括三个方面。第一，核对了官方代码仓库（commit `304340cb`，MIT License），在前向检查中定位了原版 $16\times$ Stem 直接用于 $32\times32$ 图像时的特征塌缩问题，设计了维持 $N < L$ 压缩比的 `CifarStem`（$2\times$）以及参数量仅差 1.3% 的等容量局部卷积替代模块 `EquivConvMixer`。第二，搭建了模块化、配置化的训练与评测工程（含 `src/` 包布局、20 项自动化测试、77% 核心覆盖率及 GitHub Actions 持续集成），完成了 6 组模型 × 3 种子共 18 次完整训练和冻结后一次性测试评估，包含轻量 Mini 变体与 ResNet-18 教师蒸馏拓展。第三，在 RTX 4050 上完成了多批大小、多分辨率与 FP32/FP16 同步测速，并结合 100 类逐类误差和混淆情况讨论了模型的适用范围。

---

## 2. 相关工作（Related Work）

### 2.1 轻量级 CNN 与经典残差网络

He 等人提出的 ResNet [1] 通过残差跳跃连接缓解深层网络退化问题，将首层调整为 $3\times3$ 步长 1 卷积后成为 CIFAR-100 常用的强基线。Howard 等人的 MobileNetV3 [2] 结合深度可分离卷积（DWConv）、倒残差瓶颈与 Squeeze-and-Excite（SE）注意力，在极低计算量（18.5 M FLOPs @ $32^2$）下实现轻量部署。本文以二者分别作为较大容量基线（11.22 M）与超轻量基线（1.62 M），用于评估课程规模 EfficientViM 的相对表现。

### 2.2 视觉状态空间模型与混合架构

Mamba [3] 引入输入依赖的选择性扫描机制（S6），实现了线性复杂度的序列建模。此后，VMamba [6] 和 Multi-Scale VMamba [7] 将一维扫描拓展至二维多方向交叉扫描与多尺度结构；MambaVision [9] 探索了结合 Mamba 与 Transformer 自注意力的混合视觉主干。在状态空间对偶方向，Mamba2 [4] 给出 SSD 的矩阵乘法形式，VSSD [8] 去除了视觉任务中不必要的因果掩码得到非因果 SSD（NC-SSD）。EfficientViM [5] 在 NC-SSD 基础上将作用在完整序列长度 $L$ 上的通道投影和门控迁至长度 $N \ll L$ 的隐藏状态空间，并用单头状态级权重减少多头访存开销。

### 2.3 知识蒸馏与小数据正则化

DeiT [10] 指出，缺乏强局部归纳偏置的全局视觉混合器在样本量受限时更容易过拟合，通常需要强数据增强（如 RandAugment、Mixup、CutMix）或来自 CNN 教师的知识蒸馏辅助泛化。本文在保持主实验基础增强一致的前提下，使用标准软目标 KL 蒸馏检验 ResNet-18 教师对课程规模 EfficientViM-Mini 的迁移效果。

---

## 3. 方法（Method）

### 3.1 总体架构与符号定义

图 1 给出了课程规模 EfficientViM-CIFAR-M1 的整体结构、核心 HSM-SSD 模块以及等容量卷积消融模块 `EquivConvMixer`。主干由 `CifarStem`（$2\times$ 下采样）、3 个逐步降采样的 Stage（各含 2 个基本块）、全局平均池化与主分类头组成，并利用 MSF 融合各 Stage 末块的隐藏状态输出最终 logits。表 1 列出了后文用到的主要符号。

![图 1：(a) 课程规模 EfficientViM-CIFAR-M1 整体网络结构与 MSF 融合流程；(b) 核心模块 HSM-SSD 计算数据流；(c) 等容量卷积消融模块 EquivConvMixer](../results/summary/fig0_architecture.png)

| 符号 | 维度 / 类型 | 含义说明 |
| :--- | :---: | :--- |
| $\mathbf{x}_{\text{in}}, \mathbf{x}_{\text{out}}$ | $\mathbb{R}^{L \times D}$ | 展平后的空间特征序列（$L = H \times W$ 为 token 数，$D$ 为通道数） |
| $N$ | 正整数（$N \ll L$） | 隐藏状态槽位数（M1 为 [49, 25, 9]；Mini 为 [32, 16, 8]） |
| $\hat{\mathbf{B}}, \mathbf{C}, \Delta$ | $\mathbb{R}^{L \times N}$ | 经 $1\times1$ 线性映射与 $3\times3$ 深度卷积生成的状态参数 |
| $\hat{\mathbf{a}}$ | $\mathbb{R}^{N}$ | 单头状态级可学习重要性偏置向量 |
| $\mathbf{A}$ | $\mathbb{R}^{L \times N}$ | 经 Softmax 归一化的状态级重要性权重矩阵 |
| $\mathbf{h}_{\text{in}}, \mathbf{h}_{\text{out}}$ | $\mathbb{R}^{N \times D}$ | 压缩后的隐藏状态表示（HSM 投影与门控的作用空间） |
| $D_{\text{skip}}$ | $\mathbb{R}$ | HSM 内部可学习残差跳跃标量系数 |
| $\hat{\beta}^{(s)}, \mathbf{z}^{(s)}$ | $\mathbb{R}, \mathbb{R}^{C}$ | MSF 第 $s$ 阶段融合权重与辅助分类 logits（$C=100$） |
| $T, \lambda, \epsilon$ | 超参数标量 | 蒸馏温度（4.0）、KL 权重（0.5）与标签平滑系数（0.1） |

### 3.2 HSM-SSD 核心机制与复杂度分析

标准非因果状态空间对偶（NC-SSD）消除了序列递归，但其输入与输出门控投影仍作用在完整长度 $L$ 的序列上，计算复杂度为 $\mathcal{O}(LD^2 + LND)$。HSM-SSD 利用矩阵乘法结合律，将线性投影和 SiLU 门控转移至长度为 $N$ 的隐藏状态空间中完成（对应原论文 [5] Eqs. (10)–(14) 与 Algorithm 1）：

$$\hat{\mathbf{B}}, \mathbf{C}, \Delta = \text{DWConv}_{3\times3}(\text{Linear}(\mathbf{x}_{\text{in}})) \in \mathbb{R}^{L\times N}$$

$$\mathbf{A} = \text{softmax}(\Delta + \hat{\mathbf{a}}) \in \mathbb{R}^{L\times N}, \quad \mathbf{h}_{\text{in}} = (\mathbf{A} \odot \hat{\mathbf{B}})^\top \mathbf{x}_{\text{in}} \in \mathbb{R}^{N\times D}$$

$$\mathbf{h}, \mathbf{z} = \text{Linear}(\mathbf{h}_{\text{in}}), \quad \mathbf{h}_{\text{out}} = \text{Linear}\big(\mathbf{h} \odot \text{SiLU}(\mathbf{z}) + D_{\text{skip}}\mathbf{h}\big)$$

$$\mathbf{x}_{\text{out}} = \mathbf{C}\mathbf{h}_{\text{out}} \in \mathbb{R}^{L\times D}$$

序列压缩和广播的复杂度均为 $\mathcal{O}(LND)$，通道投影与门控的复杂度由 $\mathcal{O}(LD^2)$ 降至 $\mathcal{O}(ND^2)$，因此整层总复杂度为 $\mathcal{O}(ND^2 + LND)$。每个 EfficientViM 基本块依次串联 3×3 DWConv、LayerNorm + HSM-SSD、3×3 DWConv 与扩展倍率为 4 的 FFN，采用 Sigmoid 门控式 LayerScale 残差；仅在 HSM-SSD 前保留 LayerNorm（原论文已说明全用 BN 容易在训练中出现 `NaN`）。此外，MSF 对各 Stage 末块隐藏状态求均值 $\hat{\mathbf{h}}^{(s)}=\frac{1}{N}\sum_{i=1}^N \mathbf{h}_i^{(s)}$ 并通过独立线性头输出辅助 logits $\mathbf{z}^{(s)}$，再与主分类头输出 $\mathbf{z}^{(0)}$ 加权融合：

$$\mathbf{z} = \sum_{s=0}^{S} \text{softmax}(\hat{\beta})^{(s)} \cdot \mathbf{z}^{(s)}$$

### 3.3 面向 CIFAR-100 的 Stem 适配与模型差异

在核对官方仓库的 `EfficientViM_M1` 时，RTX 4050 实测参数量为 6.68 M、$224^2$ 理论 FLOPs 为 238.9 M，与原论文表 3 报告的 6.7 M / 239 M 一致。但将 $32\times32$ 图像直接输入原版模型时，4 层连续 `stride=2` 卷积（总下采样 $16\times$）会把特征图压缩为 $2\times2$（$L=4$），导致 Stage 2 和 Stage 3 塌缩至 $1\times1$（$L=1$），此时 $N=[49,25,9] \gg L$，破坏了状态压缩前提。因此，我们设计了总下采样为 $2\times$ 的 `CifarStem`（3×3 `s=1` → 3×3 `s=2` → 3×3 `s=1`），使三个 Stage 维持 $16\times16$（$L=256$）→ $8\times8$（$L=64$）→ $4\times4$（$L=16$），与 ImageNet $224^2$ 上的网格规模（$14^2 \to 7^2 \to 4^2$）接近。表 2 汇总了各对比模型与消融变体的结构差异。

| 模型名称 | Stem 下采样 | 核心空间/通道混合器 | 通道与状态配置 | MSF | 参数量 (M) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| MobileNetV3-Small | CIFAR $1\times$ | DWConv + 倒残差 + SE | 标准轻量配置 | 否 | 1.62 |
| EfficientViM-Mini | `CifarStem` $2\times$ | HSM-SSD（单头全局） | [64,128,192], $N=[32,16,8]$ | 是 | 2.24 |
| EfficientViM-M1 | `CifarStem` $2\times$ | HSM-SSD（单头全局） | [128,192,320], $N=[49,25,9]$ | 是 | 5.94 |
| Ablation: ConvEquiv | `CifarStem` $2\times$ | `EquivConvMixer`（局部 $3\times3$） | [128,192,320], 无压缩 | 是 | 5.86 |
| ResNet-18 | CIFAR 3×3 `s=1` | 标准 $3\times3$ 残差卷积块 | [64,128,256,512] | 否 | 11.22 |

### 3.4 训练损失函数

主实验与消融均采用带标签平滑（$\epsilon=0.1$）的交叉熵损失 $L_{\text{CE}} = -\frac{1}{B}\sum_{i=1}^{B}\log p_s(y_i \mid x_i)$。知识蒸馏拓展以冻结的 ResNet-18（seed 42 最佳权重）作为教师网络，设 $T=4.0, \lambda=0.5$：

$$L_{\text{KD}} = (1-\lambda) L_{\text{CE}} + \lambda T^2 \, \text{KL}\!\left(\text{softmax}(z_t / T) \;\|\; \text{softmax}(z_s / T)\right)$$

---

## 4. 实验设置（Experimental Setup）

### 4.1 原论文设置与本文设置对照

为避免将小规模缩减实验的数值直接与原论文 ImageNet-1K 结果混淆，表 3 并列列出了两者的主要差异。

| 对比维度 | 原论文设置（CVPR 2025） | 本文设置（CIFAR-100） |
| :--- | :--- | :--- |
| 数据集与划分 | ImageNet-1K（128 万训练，1000 类） | CIFAR-100（50k 官方训练集按 seed 42 分层切 45k 训练 / 5k 验证；10k 测试集仅最终评估一次） |
| 输入分辨率 | $224\times224$（高分拓展 $384^2 \sim 4096^2$） | 训练 $32\times32$；测速覆盖 $32^2 / 64^2 / 128^2 / 224^2$ |
| Stem 下采样 | 4 层 `stride=2` 卷积（总 $16\times$） | `CifarStem`（总 $2\times$）；ResNet-18 与 MobileNetV3-Small 均做 CIFAR 步长适配 |
| 训练预算与增强 | 300/450 ep, BS=2048, RandAugment + Mixup(0.8) + CutMix(1.0) + EMA | 120 ep, BS=128, AdamW (lr=1e-3→1e-5, wd=0.05, 5 轮 Warmup+Cosine), RandomCrop(32,4)+HFlip, LS=0.1, AMP FP16 |
| 统计与硬件 | 多卡训练；RTX 3090 BS=256 测速 | 单卡 RTX 4050 Laptop（6 GB），PyTorch 2.5.1+cu121，每组 3 种子（42、1024、2026），均值 ± 样本标准差 |
| 对比基线与消融 | SHViT、MobileNetV3-L、EfficientViT 等 | ResNet-18、MobileNetV3-Small、等容量 ConvEquiv、轻量 Mini、Mini + KD |

### 4.2 数据划分与预处理

官方 CIFAR-100 训练集（50,000 张）使用 seed 42 按类别分层划分为 45,000 张训练集与 5,000 张验证集，索引固定保存在 `data/splits/cifar100_val10_seed42.json` 并经单元测试确认互斥。全部 18 次训练统一使用训练集通道均值/标准差归一化、RandomCrop(32, padding=4) 与随机水平翻转。训练期间不访问官方 10,000 张测试集，最佳权重 `best_model.pt` 仅根据验证集 Top-1 准确率选取，待所有模型和超参数确定后由 `scripts/eval_all_frozen.py` 统一执行一次性测试集评估。

### 4.3 评估指标与效率测量

准确率与训练时长均报告 3 个随机种子（42、1024、2026）的均值 ± 样本标准差（`ddof=1`）。GPU 推理测速前关闭无关桌面图形程序，预热 50 次，计时前后调用 `torch.cuda.synchronize()`，连续测量 100 次取均值；理论 FLOPs 使用 `fvcore` 统计，推理峰值显存通过 `torch.cuda.max_memory_allocated()` 记录。

---

## 5. 结果与分析（Results and Analysis）

### 5.1 主实验结果与 Pareto 前沿（H1）

表 4 由 `scripts/summarize_results.py` 从 18 份原始训练/测试日志与 RTX 4050 测速记录直接汇总得到（`n=3`）：

| 方法（Method） | Params (M) | FLOPs@32 (M) | Val Top-1 (%) | Test Top-1 (%) | Test Top-5 (%) | 训练时长 (min/seed) | BS=1 延迟 (ms) | BS=128 吞吐 (img/s) | 推理峰值显存@128 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV3-Small | 1.62 | **18.5** | 66.21 ± 0.36 | 66.01 ± 0.24 | 86.30 ± 0.52 | **27.9 ± 1.4** | 7.308 | **18,112.8** | **96.5** |
| EfficientViM-Mini | 2.24 | 94.4 | 67.99 ± 0.17 | 67.43 ± 0.39 | 86.22 ± 0.40 | 64.3 ± 1.5 | 15.220 | 7,595.3 | 171.3 |
| EfficientViM-Mini + KD | 2.24 | 94.4 | 68.14 ± 0.67 | 67.67 ± 0.42 | 84.94 ± 0.22 | 65.5 ± 0.5 | 15.220 | 7,595.3 | 171.3 |
| EfficientViM-M1 | 5.94 | 289.3 | 69.25 ± 0.53 | 68.88 ± 0.40 | 86.64 ± 0.50 | 80.2 ± 0.1 | 14.998 | 3,483.8 | 275.6 |
| Ablation: ConvEquiv | 5.86 | 303.1 | 70.21 ± 0.43 | 69.05 ± 0.65 | 87.46 ± 0.37 | 83.5 ± 1.5 | 13.392 | 3,352.0 | 288.2 |
| ResNet-18 | 11.22 | 556.7 | 75.61 ± 0.36 | **75.27 ± 0.19** | **91.36 ± 0.11** | 39.1 ± 0.7 | **3.461** | 5,364.6 | 212.9 |

从表 4 可以看到，全部 6 组模型的 3 种子测试标准差在 0.19% ~ 0.65% 之间，验证集与独立测试集 Top-1 均值差仅为 0.20 ~ 0.56 个百分点，说明按验证集选模没有明显过拟合。在相同的训练配方下，EfficientViM-Mini（67.43 ± 0.39%）与 EfficientViM-M1（68.88 ± 0.40%）分别高于轻量基线 MobileNetV3-Small（66.01 ± 0.24%）1.42 和 2.87 个百分点，且 BS=128 吞吐上 EfficientViM-Mini（7,595.3 img/s，171.3 MB）优于 ResNet-18（5,364.6 img/s，212.9 MB）；不过在绝对准确率与单图延迟上，EfficientViM-M1 仍低于参数量更大的 ResNet-18（75.27 ± 0.19%）。由图 2 可见，第 90 轮后各模型训练集 Top-1 均接近 99.95% ~ 99.98%，其中 EfficientViM-M1 的训–验差距为 30.7 个百分点，高于 ResNet-18 的 24.4 个百分点。在图 3 参数–精度平面上，MobileNetV3-Small（1.62 M）→ EfficientViM-Mini（+KD，2.24 M）→ ConvEquiv（5.86 M）→ ResNet-18（11.22 M）形成前沿，Mini 仅用 M1 38% 的参数量与 33% 的 FLOPs 就达到了其 97.9% 的测试精度。

结合上述现象分析，在每类仅 450 张 $32\times32$ 图像且未叠加 Mixup/CutMix 等强正则的条件下，全局 token 混合器相对纯卷积缺乏同样强的局部归纳偏置，因此更容易记忆训练样本并产生较大的泛化差距；这一解释与已有文献对视觉全局混合器小数据特性的观察相符，但不能据此直接推断其在百万级高分辨率数据集上的表现。

![图 2：6 组模型三随机种子均值±标准差验证与训练准确率曲线](../results/summary/fig1_training_curves.png)

![图 3：CIFAR-100 测试集精度–参数量（左）与精度–Batch-1 延迟（右）Pareto 分布](../results/summary/fig2_pareto_frontier.png)

### 5.2 HSM 消融实验与知识蒸馏拓展（H2）

在参数量几乎相等的消融对照（5.94 M vs. 5.86 M，相差 1.3%）中，测试集上 EfficientViM-M1（HSM-SSD）为 68.88 ± 0.40%，ConvEquiv 为 69.05 ± 0.65%（图 4 左）。两者均值仅差 0.17 个百分点且误差棒明显重叠。另一方面，HSM-SSD 相比 ConvEquiv 降低了 FLOPs（289.3 vs. 303.1 M）与 BS=128 推理显存（275.6 vs. 288.2 MB），并提高了 BS=128 吞吐（3,483.8 vs. 3,352.0 img/s）和训练速度（80.2 vs. 83.5 min/seed）。在知识蒸馏拓展（图 4 右）中，虽然单种子 seed 42 的验证集提高 1.10%、测试集提高 0.27%，但 3 种子测试均值仅从 67.43 ± 0.39% 升至 67.67 ± 0.42%（+0.24%，小于 1 倍标准差），同时 Test Top-5 从 86.22% 降至 84.94%（-1.28%），测试损失从 1.51 升至 1.70。

出现这一结果的原因可能在于，$32\times32$ 特征图经多层 $3\times3$ 深度卷积后局部感受野已基本覆盖全图，将特征再压入 $N$ 个隐藏状态槽位反而可能造成轻微信息损失，因此 H2 在该分辨率下未在精度上获得支持，主要体现出计算和显存效率优势。至于知识蒸馏增益微弱且 Top-5 略降，一种合理解释是使用 Label Smoothing（0.1）训练的教师本身输出熵已经偏高，再经 $T=4.0$ 温度软化后非目标类别概率过于平坦，弱化了次优类的排序信息；这也说明多随机种子统计有助于避免被单一最好种子误导。

![图 4：H2 等容量卷积消融（左）与 ResNet-18 教师知识蒸馏拓展（右）三种子测试集对比](../results/summary/fig4_ablation_and_kd.png)

### 5.3 RTX 4050 推理效率分析（H3）

表 5 与图 5 给出了在 RTX 4050 上跨越不同批大小、输入分辨率与精度格式（FP32/FP16，预热 50 次 + 同步测量 100 次）的实测结果。

| 模型 | FLOPs@32 (M) | BS=1 延迟@32² (ms) | BS=128 吞吐@32² FP32 (img/s) | BS=128 吞吐@32² FP16 (img/s) | BS=1 延迟@224² FP32 (ms) | BS=1 显存@224² (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 | 556.7 | **3.46** | 5,364.6 | 9,806.6 | 7.28 | 112.9 |
| MobileNetV3-Small | **18.5** | 7.31 | **18,112.8** | **20,503.5** | **7.01** | **46.7** |
| EfficientViM-Mini | 94.4 | 15.22 | 7,595.3 | 7,036.0 | 14.94 | 75.6 |
| EfficientViM-M1 | 289.3 | 15.00 | 3,483.8 | 5,201.6 | 14.59 | 124.5 |
| Ablation: ConvEquiv | 303.1 | 13.39 | 3,352.0 | 5,096.8 | 12.52 | 129.2 |

实测结果体现了三处明显的排序变化。首先，在理论 FLOPs 与单图延迟之间，ResNet-18 的 FLOPs 分别是 MobileNetV3-Small 和 EfficientViM-Mini 的 30 倍与 5.9 倍，但 BS=1 延迟却最低（3.46 ms vs. 7.31 ms vs. 15.22 ms）。其次，当批大小增至 128 时，MobileNetV3-Small（18,112.8 img/s）和 EfficientViM-Mini（7,595.3 img/s）均超过 ResNet-18（5,364.6 img/s）；开启 FP16 后，EfficientViM-M1 吞吐提升 49.3%（3,483.8 → 5,201.6 img/s），峰值显存下降 34.1%（275.6 → 181.6 MB）。第三，当输入分辨率从 $128^2$ 提高到 $224^2$ 时，ResNet-18 计算量增至 27.28 GFLOPs，单图延迟升至 2.2 倍（3.28 → 7.28 ms，慢于 MobileNetV3-Small 的 7.01 ms），而 EfficientViM-M1 与 Mini 的单图延迟从 $32^2$ 到 $224^2$ 基本保持稳定（15.00 → 14.59 ms 和 15.22 → 14.94 ms）。

在单图（BS=1）场景下，GPU 计算单元远未跑满，耗时主要由 CUDA Kernel 启动开销和大量碎片化小算子（DWConv、LayerNorm、Split、SE 等）决定，而非乘加次数；随着批大小增至 128 或分辨率升至 $224^2$，算力和显存带宽逐渐成为主导因素，低 FLOPs 与 HSM-SSD 线性复杂度的优势才体现出来。这与假设 H3 相符。

![图 5：不同批大小吞吐曲线（左）与不同输入分辨率单图延迟曲线（右）](../results/summary/fig3_efficiency_batch_and_resolution.png)

### 5.4 逐类误差与失败案例分析

汇总 3 个种子在 100 个类别上的平均测试准确率（完整数据见 `results/summary/per_class_comparison.csv`）及混淆矩阵，如图 6 所示。相比 MobileNetV3-Small，EfficientViM-M1 提升最明显的类别包括 bear（+13.7%）、fox（+11.3%）、camel（+10.3%）、bed（+10.0%）、baby（+9.0%）、couch（+8.7%）、crab（+8.3%）和 seal（+8.3%）。在 cloud（82.7% vs. 80.3%，+2.3%）、tulip（66.0% vs. 64.3%，+1.7%）与 whale（72.0% vs. 71.0%，+1.0%）三个类别上，EfficientViM-M1 甚至略高于参数量更大的 ResNet-18。而相对 ResNet-18 差距最大的类别为 otter（-17.3%）、mouse（-15.7%）、girl（-15.7%）、kangaroo（-15.3%）、rabbit（-15.3%）、turtle（-13.7%）、raccoon（-13.7%）和 lobster（-13.3%），混淆矩阵显示 otter 较多被错分为 beaver 或 seal，girl 较多被错分为 boy 或 woman。

对比上述类别特征可以看到，大轮廓物体和弥散背景类（如云朵、鲸鱼、熊）更依赖全局上下文聚合，这与 EfficientViM 较宽的有效感受野特点相符；而 $32\times32$ 低清图像上的细粒度小型动物和人像则更依赖高频局部边缘与细节纹理，输入端 `CifarStem` 的 $2\times$ 下采样及隐藏状态压缩可能削弱了这部分局部判别信息（ResNet-18 首层保留了 $32\times32$ 原始分辨率）。

![图 6：EfficientViM-M1 相对 MobileNetV3 提升最大（左）及相对 ResNet-18 差距最大（右）的 Top-8 类别](../results/summary/fig5_per_class_error_analysis.png)

---

## 6. 局限性与伦理说明（Limitations and Ethics）

受单卡 RTX 4050（6 GB）与课程周期限制，本文实验仅在 CIFAR-100（$32\times32$，120 轮基础增强）上完成，所得数值及 H1/H2 的局部趋势不能直接外推至百万级高分辨率数据集（如 ImageNet-1K 或 $512^2$ 密集预测任务）。为保持模型间对比公平，本文未单独为 EfficientViM 引入 RandAugment、Mixup、CutMix 或 EMA，也未对蒸馏温度 $T$、权重 $\lambda$ 和硬标签蒸馏 token 做网格搜索，后续工作可以在统一的强增强预算下重新考察排名变化。

在可复现性方面，尽管已固定 Python、NumPy、PyTorch 与 CUDA 随机种子并设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，不同 GPU 型号及驱动版本仍可能带来细微浮点差异，单图延迟与大批量吞吐也会随具体算子融合实现而变化。数据伦理上，CIFAR-100 属于公开学术分类数据集，不涉及个人隐私或高风险社会/医疗决策，本文结论仅描述模型在该基准上的算法表现。

---

## 7. 结论（Conclusion）

基于 6 组模型共 18 次完整训练、冻结后一次性测试评估与 RTX 4050 同步测速结果，本文对第 1.1 节的三项研究假设给出如下结论。就 H1 而言，结果仅给予部分支持：在 3 个随机种子和本课程基础增强设置下，EfficientViM-Mini（67.43 ± 0.39%）与 EfficientViM-M1（68.88 ± 0.40%）稳定优于轻量基线 MobileNetV3-Small（66.01 ± 0.24%），且 Mini 在 BS=128 吞吐和显存占用上优于 ResNet-18；但在小数据无强正则条件下，EfficientViM 过拟合更明显，绝对准确率低于参数量更大的 ResNet-18（75.27 ± 0.19%）。就 H2 而言，在参数量仅差 1.3% 的等容量对照中，HSM-SSD（68.88 ± 0.40%）与 ConvEquiv（69.05 ± 0.65%）的测试准确率在误差范围内持平，说明 $32\times32$ 尺度下 H2 在精度维度未获支持，但其降低了 FLOPs 和推理显存并提升了大批量吞吐与训练速度。就 H3 而言，RTX 4050 实测数据证实理论 FLOPs、BS=1 延迟、BS=128 吞吐以及 $224^2$ 分辨率延迟存在显著排序反转，因此评价高效视觉主干时应同时报告多批大小与多分辨率下的真实设备延迟。

---

## 参考文献（References）

[1] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR*, 2016.  
[2] Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3. *ICCV*, 2019.  
[3] Gu A, Dao T. Mamba: Linear-time sequence modeling with selective state spaces. *arXiv:2312.00752*, 2023.  
[4] Dao T, Gu A. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. *ICML*, 2024.  
[5] Lee S, Choi J, Kim H J. EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality. *CVPR*, 2025. (官方代码：https://github.com/mlvlab/EfficientViM)  
[6] Liu Y, Tian Y, Zhao Y, et al. VMamba: Visual State Space Model. *NeurIPS*, 2024.  
[7] Shi Y, Dong M, Xu C. Multi-Scale VMamba: Hierarchy in Hierarchy Visual State Space Model. *NeurIPS*, 2024.  
[8] Shi Y, Dong M, Li M, Xu C. VSSD: Vision Mamba with Non-Causal State Space Duality. *arXiv:2407.18559*, 2024.  
[9] Hatamizadeh A, Kautz J. MambaVision: A Hybrid Mamba-Transformer Vision Backbone. *CVPR*, 2025.  
[10] Touvron H, Cord M, Douze M, et al. Training data-efficient image transformers & distillation through attention. *ICML*, 2021.  
[11] Krizhevsky A. Learning multiple layers of features from tiny images. *University of Toronto Technical Report*, 2009.

---

## 附录（Appendix）

### A.1 完整超参数与配置文件映射表

| 实验名称 | 模型注册名 | 配置文件路径 | 关键差异参数 |
| :--- | :--- | :--- | :--- |
| P1_Baseline_MobileNetV3Small | `mobilenet_v3_small_cifar` | `configs/mobilenetv3_small_cifar100.yaml` | 基础 CE，LS=0.1 |
| P1_EfficientViM_Mini | `efficientvim_cifar_mini` | `configs/efficientvim_cifar_mini.yaml` | 通道 [64,128,192], $N=[32,16,8]$ |
| P1_KD_EfficientViM_Mini | `efficientvim_cifar_mini` | `configs/kd_efficientvim_mini.yaml` | 蒸馏 ResNet-18(s42), $T=4.0, \lambda=0.5$ |
| P1_EfficientViM_M1 | `efficientvim_cifar_m1` | `configs/efficientvim_cifar_m1.yaml` | 通道 [128,192,320], $N=[49,25,9]$ |
| P1_Ablation_ConvEquiv | `efficientvim_cifar_m1_conv_equiv` | `configs/ablation_conv_equiv.yaml` | `mixer_type='conv_equiv'` |
| P1_Baseline_ResNet18 | `resnet18_cifar` | `configs/resnet18_cifar100.yaml` | 基础 CE，LS=0.1（亦作 KD 教师） |

公共训练超参数（6 组完全一致）：`epochs=120`，`batch_size=128`，`grad_accum_steps=1`，`optimizer=adamw`，`lr=1e-3`，`min_lr=1e-5`，`warmup_epochs=5`（余弦退火），`weight_decay=0.05`，`label_smoothing=0.1`，`grad_clip=1.0`，`use_amp=true`，`early_stopping_patience=0`，`seeds=[42, 1024, 2026]`，划分文件 `data/splits/cifar100_val10_seed42.json`。

### A.2 全部 18 次独立实验逐种子明细（源自 `results/summary/all_runs_raw.csv`）

| 实验组 | Seed | Params (M) | Best Epoch | Final Train Top-1 (%) | Val Top-1 (%) | Test Top-1 (%) | Test Top-5 (%) | Test Loss | 完整时长 (min) | 峰值显存 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV3-Small | 42 | 1.62 | 111 | 99.94 | 66.62 | 65.90 | 86.82 | 1.554 | 26.4 | 396.5 |
| MobileNetV3-Small | 1024 | 1.62 | 114 | 99.91 | 66.06 | 66.29 | 85.79 | 1.568 | 28.2 | 403.1 |
| MobileNetV3-Small | 2026 | 1.62 | 99 | 99.96 | 65.96 | 65.85 | 86.30 | 1.533 | 29.1 | 396.5 |
| EfficientViM-Mini | 42 | 2.24 | 102 | 99.96 | 67.80 | 67.88 | 86.16 | 1.508 | 66.1 | 776.0 |
| EfficientViM-Mini | 1024 | 2.24 | 112 | 99.96 | 68.12 | 67.28 | 86.65 | 1.501 | 63.4 | 767.2 |
| EfficientViM-Mini | 2026 | 2.24 | 109 | 99.96 | 68.04 | 67.14 | 85.86 | 1.529 | 63.5 | 767.2 |
| EfficientViM-Mini + KD | 42 | 2.24 | 119 | 99.93 | 68.90 | 68.15 | 85.17 | 1.678 | 66.1 | 899.9 |
| EfficientViM-Mini + KD | 1024 | 2.24 | 114 | 99.91 | 67.66 | 67.52 | 84.92 | 1.710 | 65.4 | 899.9 |
| EfficientViM-Mini + KD | 2026 | 2.24 | 116 | 99.93 | 67.86 | 67.35 | 84.74 | 1.719 | 65.2 | 899.9 |
| EfficientViM-M1 | 42 | 5.94 | 109 | 99.97 | 68.64 | 68.68 | 86.53 | 1.504 | 80.1 | 1413.0 |
| EfficientViM-M1 | 1024 | 5.94 | 105 | 99.97 | 69.48 | 68.62 | 87.19 | 1.477 | 80.2 | 1414.6 |
| EfficientViM-M1 | 2026 | 5.94 | 120 | 99.98 | 69.62 | 69.34 | 86.20 | 1.519 | 80.3 | 1414.6 |
| Ablation: ConvEquiv | 42 | 5.86 | 110 | 99.96 | 70.48 | 68.69 | 87.51 | 1.504 | 82.2 | 1419.4 |
| Ablation: ConvEquiv | 1024 | 5.86 | 119 | 99.96 | 70.44 | 69.80 | 87.80 | 1.457 | 85.1 | 1436.3 |
| Ablation: ConvEquiv | 2026 | 5.86 | 106 | 99.97 | 69.72 | 68.66 | 87.07 | 1.521 | 83.2 | 1419.4 |
| ResNet-18 | 42 | 11.22 | 113 | 99.98 | 75.20 | 75.45 | 91.32 | 1.219 | 39.9 | 570.5 |
| ResNet-18 | 1024 | 11.22 | 115 | 99.98 | 75.74 | 75.08 | 91.48 | 1.209 | 38.7 | 528.5 |
| ResNet-18 | 2026 | 11.22 | 116 | 99.98 | 75.88 | 75.28 | 91.27 | 1.209 | 38.7 | 528.5 |

### A.3 复现命令与运行环境

环境锁定文件与硬件快照分别位于 `docs/environment/requirements.lock` 与 `docs/environment/nvidia_smi.txt`（NVIDIA GeForce RTX 4050 Laptop 6 GB，Driver 596.49，Python 3.11，PyTorch 2.5.1+cu121，timm 1.0.32，fvcore 0.1.5）。完整复现步骤如下：

```bash
# 1. 安装依赖并运行静态检查与单元测试
pip install -e ".[dev,flops]"
ruff check . && ruff format --check . && pytest -q

# 2. 训练全部 6 组模型（各 3 种子：42, 1024, 2026）
for cfg in resnet18_cifar100 mobilenetv3_small_cifar100 efficientvim_cifar_m1 ablation_conv_equiv efficientvim_cifar_mini kd_efficientvim_mini; do
  python scripts/run_seeds.py --config configs/${cfg}.yaml --seeds 42 1024 2026
done

# 3. 测试集评估与 RTX 4050 同步效率基准测量
python scripts/eval_all_frozen.py
python -m efficientvim_study.cli benchmark --models resnet18_cifar mobilenet_v3_small_cifar efficientvim_cifar_mini efficientvim_cifar_m1 efficientvim_cifar_m1_conv_equiv --image-sizes 32 --batch-sizes 1 16 64 128 --precision fp32 --warmup 50 --iters 100
python -m efficientvim_study.cli benchmark --models resnet18_cifar mobilenet_v3_small_cifar efficientvim_cifar_mini efficientvim_cifar_m1 efficientvim_cifar_m1_conv_equiv --image-sizes 32 64 128 224 --batch-sizes 1 --precision fp32 --warmup 50 --iters 100 --output-dir results/benchmarks_res

# 4. 生成汇总表、实验插图与结构图
python scripts/summarize_results.py
python scripts/generate_arch_figure.py
```

### A.4 负结果与工程排错记录

在前期测试中，将官方 `EfficientViM_M1` 的 $16\times$ Stem 直接用于 $32\times32$ 图像时，Stage 2/3 输出空间塌缩为 $1\times1$（$L=1 \ll N$），已通过改用 `CifarStem`（$2\times$）解决。知识蒸馏实验中，由于教师 ResNet-18 使用了 Label Smoothing（0.1）且温度设为 $T=4.0$，Mini + KD 的 Top-1 仅小幅上升 0.24%（小于 $1\sigma$），Top-5 则下降 1.28%。此外，长训练跨会话续训时曾遇到 `torch.load` 恢复 CUDA RNG 状态张量触发 `TypeError: RNG state must be a torch.ByteTensor`，通过强制 `.detach().cpu().to(torch.uint8)` 并补充回归测试（PR #7）修复。

### A.5 组内分工与个人贡献

- 杨奇鸿（202425330124）（50%）：负责 GitHub 仓库与 CI 配置、官方仓库核对、课程规模 EfficientViM 与 `EquivConvMixer` 实现、RTX 4050 实验运行（含 PR #7 断点续训修复）、实验记录维护及论文方法与主实验部分撰写。
- 杨猛（202425330227）（50%）：负责 CIFAR-100 固定分层划分与单元测试复核、基线与消融结果检查、效率基准与误差分析脚本联调、图表核对、效率与误差分析部分撰写及报告排版审校。

代码提交与审查记录均保留在仓库 Issues、Pull Requests（#2、#4、#7、#8、#10、#12、#14、#16、#17）及发布标签 `v1.0.0` 中。

### A.6 辅助工具使用说明

本项目在文献梳理、部分报错排查（如 Windows DataLoader 性能问题与 CUDA 断点恢复异常）以及论文初稿的语言润色过程中使用了生成式 AI 辅助。全部 18 次模型训练、冻结测试集评估与 RTX 4050 测速均在本地硬件上独立完成，所有公式推导、代码实现与图表数据均经人工逐项核验。
