# 架构说明：论文原设置 vs 课程缩减设置

## 1. 课程规模 EfficientViM 整体数据流

```mermaid
flowchart LR
    A["输入图像 (B, 3, 32, 32)"] --> B["CifarStem (2x下采样)<br/>(B, 128, 16, 16), L=256"]
    B --> C["Stage 1 (2x Block)<br/>HSM-SSD N=49"]
    C --> D["PatchMerging (2x)<br/>(B, 192, 8, 8), L=64"]
    D --> E["Stage 2 (2x Block)<br/>HSM-SSD N=25"]
    E --> F["PatchMerging (2x)<br/>(B, 320, 4, 4), L=16"]
    F --> G["Stage 3 (2x Block)<br/>HSM-SSD N=9"]
    G --> H["Global AvgPool + Linear<br/>主 Logits z(0)"]
    C -. "隐藏状态 h(1) 均值投影" .-> I["MSF 加权融合<br/>softmax(β) 加权求和"]
    E -. "隐藏状态 h(2) 均值投影" .-> I
    G -. "隐藏状态 h(3) 均值投影" .-> I
    H --> I
    I --> J["最终预测 Logits (B, 100)"]
```

## 2. 论文原设置与本课程设置并列对照（防不当等价）

| 维度 | 论文原设置（EfficientViM-M1, CVPR 2025） | 本课程设置（CIFAR-100 课程复现） | 缩减/适配依据 |
| :--- | :--- | :--- | :--- |
| **数据集与类别数** | ImageNet-1K（1,281,167 训练，1000 类） | CIFAR-100（45k 训练 / 5k 验证 / 10k 测试，100 类） | 课程算力与时间预算要求 |
| **输入分辨率** | $224\times224$ | $32\times32$（测速拓展含 $64^2 / 224^2$） | CIFAR-100 原生分辨率 |
| **Stem 下采样** | 4 层 $3\times3$ stride=2（总 $16\times$ 下采样） | `CifarStem`（总 $2\times$ 下采样） | 实测审计发现 $16\times$ Stem 会使 $32^2$ 在 Stage 2 塌缩为 $1\times1$；改为 $2\times$ 后三阶段 token 数为 $256\to64\to16$，与原论文 $196\to49\to16$ 对齐且保持 $N<L$ |
| **通道与深度** | `embed=[128,192,320]`, `depths=[2,2,2]` | 主模型保持 M1 `[128,192,320]`；拓展 Mini 版 `[64,128,192]` | 主模型复现 M1 骨干，Mini 版补齐 2M 参数档 Pareto 前沿 |
| **隐藏状态数 $N$** | `[49, 25, 9]` | 主模型 `[49, 25, 9]`；Mini 版 `[32, 16, 8]` | 保持递减状态数调度与 $N < L$ 压缩比 |
| **训练轮数与 Batch** | 300/450 epochs，BS=2048，多卡训练 | 100–150 epochs，BS=128（AMP fp16），单卡 RTX 4050 6GB | 适配单卡 6GB 显存并确保三模型×三种子公平可完成 |
| **对比基线** | SHViT、MobileNetV3-L、EfficientViT 等 | CIFAR 适配版 ResNet-18、MobileNetV3-Small | 严格对齐指导书项目 1 最低要求，且统一 CIFAR Stem 适配 |
| **关键消融** | 替换 NC-SSD/SA、多头、去 MSF 等 | ① 去掉 HSM（`none`）② **等容量卷积替代 HSM（`conv_equiv`）** ③ 去 MSF（可选） | 直接严格检验课程假设 H2（区分机制增益与参数量增益） |
| **效率测量** | RTX 3090，BS=256 吞吐与延迟 | RTX 4050 6GB，预热 50–100 次 + CUDA 同步，测 BS=1 延迟、多 BS 吞吐曲线、多分辨率延迟与峰值显存 | 直接检验课程假设 H3（理论 FLOPs vs 实测延迟排序） |
