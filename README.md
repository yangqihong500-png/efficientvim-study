# EfficientViM 课程规模复现与效率分析（CIFAR-100）

在 CIFAR-100 课程规模图像分类任务上复现 CVPR 2025 论文 *EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality* 的核心结构思想，并系统评估其与轻量 CNN（ResNet-18、MobileNetV3-Small）在准确率、参数量、FLOPs、峰值显存及真实 GPU 延迟/吞吐上的折中。

## 功能与方法

- **研究假设**：
  - **H1**：在相近参数量/FLOPs 下，课程规模 EfficientViM 相比 ResNet-18 或 MobileNetV3-Small 具有更优的准确率—成本折中。
  - **H2**：隐藏状态混合器（HSM-SSD）带来的增益不能仅由参数量增加解释（通过「去掉 HSM」与「近似等容量局部卷积替代 HSM」双消融验证）。
  - **H3**：理论 FLOPs 不等同于单图实测延迟；吞吐量与 batch-1 延迟可能给出不同模型排序。
- **核心架构与课程适配**：详见 [docs/architecture.md](docs/architecture.md)。

## 项目结构

```text
efficientvim-study/
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml
├── configs/                  # 实验 YAML 配置
├── data/README.md            # CIFAR-100 数据来源、划分与防泄漏说明
├── docs/                     # 架构对照与实验记录总账
├── scripts/                  # 辅助脚本（审计、结果汇总与自动绘图）
├── src/efficientvim_study/   # 核心业务代码包
│   ├── cli.py
│   ├── utils.py
│   └── models/
│       ├── baselines.py
│       └── efficientvim.py
├── tests/
│   ├── unit/                 # 单元测试
│   └── integration/          # 小样本端到端冒烟测试
├── .env.example
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
└── README.md
```

## 环境要求

- **Python**：`3.11`（`>=3.11,<3.13`）
- **主要硬件（训练与测速）**：NVIDIA GeForce RTX 4050 Laptop GPU（6 GB VRAM，CUDA 12.1 + PyTorch 2.5.1）
- **CI 环境**：Ubuntu Latest + Python 3.11 + PyTorch CPU（仅运行静态检查、单元测试与小样本冒烟测试）

## 安装

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
# 若在 NVIDIA GPU 上运行，请先按 CUDA 版本安装对应 PyTorch（如 cu121）
python -m pip install -e ".[dev]"
```

## 数据准备

默认使用 `torchvision.datasets.CIFAR100` 自动下载至 `data/raw/`（已加入 `.gitignore`，不提交原始数据）。固定官方 train/test 划分，并从官方 50,000 张训练集中按固定随机种子分层划分 **10%（5,000 张）**作为验证集，测试集仅在方案冻结后用于最终无偏评估。详情见 [data/README.md](data/README.md)。

## 快速开始（最小可运行示例）

检查全部基线、课程规模 EfficientViM 与消融变体的参数量、输出形状及各 Stage 张量尺寸：

```bash
python -m efficientvim_study.cli inspect-models --show-stages
```

## 训练、评估与效率测量

所有命令均支持 `--help`，且每个实验对应 `configs/` 下的唯一 YAML 配置：

```bash
# 1. GPU 快速冒烟训练（2 epochs，下载 CIFAR-100 并锁定 45k/5k 划分索引）
python -m efficientvim_study.cli train --config configs/smoke_test.yaml --seed 42

# 2. 正式训练（示例：ResNet-18 基线 / EfficientViM-CIFAR-M1 / HSM 消融，均跑 3 种子 42, 1024, 2026）
python -m efficientvim_study.cli train --config configs/resnet18_cifar100.yaml --seed 42
python -m efficientvim_study.cli train --config configs/efficientvim_cifar_m1.yaml --seed 42
python -m efficientvim_study.cli train --config configs/ablation_conv_equiv.yaml --seed 42

# 3. 方案冻结后在独立测试集上无偏评估（同时导出逐样本预测、逐类准确率与混淆矩阵）
python -m efficientvim_study.cli evaluate \
  --config configs/efficientvim_cifar_m1.yaml \
  --checkpoint results/raw/P1_EfficientViM_M1_seed42/best_model.pt \
  --split test --seed 42

# 4. RTX 4050 效率基准测量（预热 50 次 + CUDA 同步，覆盖多分辨率与多 batch 吞吐）
python -m efficientvim_study.cli benchmark \
  --image-sizes 32 64 224 \
  --batch-sizes 1 16 64 128 \
  --precision fp32 --warmup 50 --iters 100

# 5. 自动汇总原始结果并生成主表与 300-DPI 论文插图
python scripts/summarize_results.py
python scripts/generate_arch_figure.py
```

## 测试和代码检查命令

```bash
ruff format --check .
ruff check .
pytest --cov=efficientvim_study --cov-report=term-missing
```

## 主要结果与指标口径

以下主表由 `scripts/summarize_results.py` 直接从 18 份原始训练/测试日志与 RTX 4050（FP32，预热 50 次 + 同步测量 100 次）基准表自动生成（3 个随机种子 `42 / 1024 / 2026`，均值 ± 样本标准差）：

| Method | Params (M) | FLOPs@32 (M) | Val Top-1 (%) | **Test Top-1 (%)** | Test Top-5 (%) | Train Time (min/seed) | BS=1 Latency (ms) | BS=128 Throughput (img/s) | Infer Peak Mem@128 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNetV3-Small | 1.62 | **18.5** | 66.21 ± 0.36 | 66.01 ± 0.24 | 86.30 ± 0.52 | **27.9 ± 1.4** | 7.308 | **18112.8** | **96.5** |
| EfficientViM-Mini | 2.24 | 94.4 | 67.99 ± 0.17 | 67.43 ± 0.39 | 86.22 ± 0.40 | 64.3 ± 1.5 | 15.220 | 7595.3 | 171.3 |
| EfficientViM-Mini + KD | 2.24 | 94.4 | 68.14 ± 0.67 | 67.67 ± 0.42 | 84.94 ± 0.22 | 65.5 ± 0.5 | 15.220 | 7595.3 | 171.3 |
| EfficientViM-M1 | 5.94 | 289.3 | 69.25 ± 0.53 | 68.88 ± 0.40 | 86.64 ± 0.50 | 80.2 ± 0.1 | 14.998 | 3483.8 | 275.6 |
| Ablation: ConvEquiv | 5.86 | 303.1 | 70.21 ± 0.43 | 69.05 ± 0.65 | 87.46 ± 0.37 | 83.5 ± 1.5 | 13.392 | 3352.0 | 288.2 |
| ResNet-18 | 11.22 | 556.7 | 75.61 ± 0.36 | **75.27 ± 0.19** | **91.36 ± 0.11** | 39.1 ± 0.7 | **3.461** | 5364.6 | 212.9 |

完整实验总账见 [docs/experiments.md](docs/experiments.md)，环境锁定文件位于 `docs/environment/`，汇总表与 6 张 300-DPI 插图位于 `results/summary/`，完整复现研究报告（Word/PDF/Markdown）位于 `paper/`。

## 团队分工

本项目由 2 人小组协作完成，协作流程见 [CONTRIBUTING.md](CONTRIBUTING.md)，所有贡献均可通过 GitHub Issue、PR 与提交历史核查。

## 已知限制

- 课程实验在 CIFAR-100（$32\times32$）与单卡 RTX 4050 6GB 预算下完成，仅检验相对趋势与效率特性，不等同于原论文在 ImageNet-1K（$224\times224$，450 epochs，BS=2048）上的绝对指标。
- 固定随机种子无法保证跨不同 GPU/CUDA 驱动的逐位数值一致，可复现目标为相同流程与统计结论。

## 数据与第三方代码来源

- **主论文**：Sanghyeok Lee, Joonmyung Choi, Hyunwoo J. Kim. *EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality*. CVPR 2025.
- **官方代码改编**：`src/efficientvim_study/models/efficientvim.py` 改编自 [mlvlab/EfficientViM](https://github.com/mlvlab/EfficientViM)（commit `304340cb9c339b61669250d058525c9cdadd5e93`，MIT License），具体改动已在文件头完整注明。
- **数据集**：CIFAR-100（Krizhevsky, 2009）。

## 许可证

本项目代码采用 [MIT License](LICENSE)。
