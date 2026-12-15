---

layout: post
tags: [LLM, AI Infra, Attention, KV Cache]
title: 八种核心注意力机制全景解析：从 Self-Attention 到 MLA 与 Linear Attention
date: 2026-12-15
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

从 2017 年 Transformer 横空出世至今，大语言模型的骨架几乎没有离开过“Attention + FFN”，但真正决定今天 128K 甚至百万级上下文能不能跑得动、推得起、算得便宜的，正是注意力机制本身持续八年的工程与算法演进。

结合一组非常凝练的《8 Attention Mechanisms》图解，本文按 **“基础范式 → KV Cache 压缩演进 → 长序列复杂度破局”** 三条主线，系统梳理 Self-Attention、Cross-Attention、MHA、MQA、GQA、MLA、Sliding Window Attention 与 Linear Attention 的计算原理、适用场景与核心权衡，并顺带算清一笔 128K 长上下文下的 KV Cache 显存账，以及 2025–2026 年工业界向混合架构与原生稀疏演进的最新脉络。

<!-- more -->

![封面：8 大注意力机制全景索引](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-1.jpg)

---

## 一、 为什么需要八种注意力机制？

所有变体的共同起点，都是标准的**缩放点积注意力（Scaled Dot-Product Attention）**：

$$
\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
$$

其中 $$Q$$（Query）表示当前位置“要找什么信息”，$$K$$（Key）表示历史位置“提供了什么检索标签”，$$V$$（Value）表示实际携带的内容载荷；除以 $$\sqrt{d_k}$$ 用于稳定点积方差，避免维度升高后把 Softmax 推入梯度消失的饱和区。

但在真实的训练与大规模推理部署中，这套原始公式会迅速撞上两堵墙：

1. **计算墙（Compute Wall）**：序列长度为 $$n$$ 时，稠密注意力两两配对计算需要 $$O(n^2)$$ 的计算量与中间分数矩阵开销（哪怕在显存侧由 [FlashAttention](/Inside-FlashAttention/) 用分块重计算把显存压到 $$O(n)$$，FLOPs 本身依然是平方级增长）。
2. **显存与带宽墙（Memory & Bandwidth Wall）**：自回归解码（Decode）阶段必须把历史 Token 的 $$K, V$$ 留在显存中构成 **KV Cache**（详见 [Inside vLLM and KV Cache](/Inside-vLLM-and-KV-Cache/)）。每吐一个新 Token 都要把整份 KV Cache 从 HBM 搬进计算核心，Decode 阶段高度受限于显存带宽（Memory-bound），高并发下极易触及容量天花板。

下面这八种机制，恰好是围绕“表达能力、KV Cache 显存/带宽、序列长度复杂度”三个维度逐步破局的完整谱系：

```mermaid
flowchart LR
    A["01 Self-Attention\n(基础单序列建模)"] --> B["03 MHA\n(多头并行表征)"]
    A --> C["02 Cross-Attention\n(跨序列/跨模态对齐)"]
    B -->|"破局 KV Cache 容量与带宽墙"| D["04 MQA\n(全头共享 1 组 KV)"]
    D -->|"平衡显存与表达能力"| E["05 GQA\n(分组共享 KV)"]
    E -->|"低秩潜在空间压缩"| F["06 MLA\n(低秩缓存 + 矩阵吸收)"]
    B -->|"破局 O(n^2) 序列长度墙"| G["07 Sliding Window\n(局部固定窗口 O(nw))"]
    G -->|"彻底消除注意力矩阵"| H["08 Linear Attention\n(核函数递推状态 O(n))"]
```

---

## 二、 基础范式（01–03）

### 01. Self-Attention（自注意力）

![01 Self-Attention 自注意力机制](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-2.jpg)

**核心原理**：序列内的每个 Token 都可以直接关注同一序列中的其他位置，按相关性加权汇总 Value，生成**上下文感知的表征（Context-aware representations）**。如上图中的经典例句 `"The animal didn't cross the street because it was tired."`，当 Query 落在 `"it"` 上时，模型会给 `"animal"` 分配显著更高的注意力权重，从而自然完成指代消歧。

根据每个 Query 允许看见哪些位置，Self-Attention 分为两种基本掩码形态：

- **Bidirectional（双向自注意力）**：Query 可以看到序列全部位置，注意力矩阵全满。典型用于语言理解、分类与向量表征模型（如 BERT、各类 Embedding / Reranker 模型）。
- **Causal（因果/单向自注意力）**：Query 只能看到当前及更早位置，未来位置通过下三角 Mask 屏蔽为 $$-\infty$$，经 Softmax 后归零，防止自回归训练时“偷看答案”。这是现代 Decoder-only LLM 的基石。

**适用场景与权衡**：双向适合理解类任务，因果适合下一 Token 生成；共同代价是稠密计算量随序列长度呈平方级增长 $$O(n^2)$$。

---

### 02. Cross-Attention（交叉注意力）

![02 Cross-Attention 交叉注意力机制](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-3.jpg)

**核心原理**：将 $$Q$$ 与 $$K, V$$ 的来源拆开——**Query 来自目标序列（Decoder）**，**Key 和 Value 来自另一条独立序列或另一种模态（Encoder）**。上图的英译法例子中，英文源句 `"The cat is sleeping."` 经 Encoder 产出 $$K, V$$；法语前缀 `"Le"` 在 Decoder 中生成 $$Q$$；两者交叉计算注意力后精准对齐到 `"cat"`，进而预测下一个目标词 `"chat"`。

**适用场景与权衡**：

- 典型场景包括经典 Encoder-Decoder 机器翻译与语音转写（T5、BART、Whisper），以及多模态条件注入（例如 Diffusion / DiT 图像与视频生成中，用文本编码作为 $$K, V$$ 引导视觉潜变量 $$Q$$）。
- 计算复杂度为源序列与目标序列长度之积 $$O(n_{\text{src}} \cdot n_{\text{tgt}})$$。
- 值得一提的是，在近年主流的多模态理解大模型（Early-Fusion VLM）中，图像/音频 Patch 往往直接 Token 化后拼进统一序列走 Causal Self-Attention；而 Cross-Attention 仍在**生成式视觉模型的条件控制**与**编码-解码对齐任务**中占据核心地位。

---

### 03. Multi-Head Attention（MHA，多头注意力）

![03 Multi-Head Attention 多头注意力机制](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-4.jpg)

**核心原理**：单个注意力头往往只擅长捕捉一种主导关联。MHA 把隐藏维度切分为 $$h$$ 个并行的子空间头，每个头拥有**各自独立**的投影矩阵 $$W_i^Q, W_i^K, W_i^V$$，并行计算注意力后再拼接（Concatenate），通过输出投影层 $$W^O$$ 混合回主干维度：

$$
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O, \qquad \text{head}_i = \text{Attention}(X W_i^Q, X W_i^K, X W_i^V)
$$

这样不同头可以自发分工——有的专注短距语法修饰，有的盯住长距实体指代，有的负责位置偏置。

**适用场景与权衡**：上图展示了 `4 Query Heads / 4 Key Heads / 4 Value Heads` 的标准满配结构。它在表达能力上最“宽裕”，但自回归解码时必须为每个头单独存储完整的 $$K$$ 和 $$V$$，**KV Cache 显存占用与访存流量都是最大的**，成为长上下文推理最先撞上的瓶颈。

---

## 三、 KV Cache 压缩演进路线（04–06）

为了在不显著牺牲模型质量的前提下把 KV Cache 压下来，工业界走出了一条从 **“共享 KV 头”** 到 **“潜在空间低秩压缩”** 的清晰技术路径。

### 04. Multi-Query Attention（MQA，多查询注意力）

![04 Multi-Query Attention 多查询注意力机制](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-5.jpg)

**核心原理**：保留全部 $$n_q$$ 个独立的 Query 头（上图中的 $$Q_1 \sim Q_4$$），但**让所有 Query 头共享唯一一对 Key-Value 头（$$K_1, V_1$$）**。

**定量收益与权衡**：

- 在 4 头示例中（`4 Q / 1 K / 1 V`），KV Cache 直接缩减 **75%**；在现代 64 头大模型中，则直接缩小至原来的 $$1/64$$（节省 98.4%），Decode 阶段的显存读取带宽压力骤降。
- 代价在于所有头被迫共享同一套 $$K, V$$ 投影视角，**头间表征多样性受限**，在大规模预训练中更容易出现训练不稳定或复杂检索精度微降；此外在多卡张量并行（TP）切分时，由于只有 1 个 KV 头无法继续切分，不得不在每张 TP 卡上**重复复制同一份 KV Cache**，降低了多卡显存利用率。早期代表模型包括 PaLM、Falcon、StarCoder。

---

### 05. Grouped-Query Attention（GQA，分组查询注意力）

![05 Grouped-Query Attention 分组查询注意力机制](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-6.jpg)

**核心原理**：MHA 与 MQA 之间的连续插值与工程甜蜜点。将 $$n_q$$ 个 Query 头均匀分为 $$G$$ 组，每组内部共享一对专属的 Key-Value 头（即 $$n_{kv} = G$$）。当 $$G = n_q$$ 时等价于 MHA，当 $$G = 1$$ 时退化为 MQA。

**定量收益与权衡**：

- 上图展示的是 4 头分 2 组（`4 Q / 2 K / 2 V`），Group 1（$$Q_1, Q_2$$）共享 $$(K_1, V_1)$$，Group 2（$$Q_3, Q_4$$）共享 $$(K_2, V_2)$$，KV Cache 减半（**50% smaller**）。
- 实际大模型的典型配置为 8:1（例如 $$n_q = 64, n_{kv} = 8$$），可砍掉 **87.5%** 的 KV Cache，质量几乎追平 MHA，并且 $$n_{kv} = 8$$ 天然对齐单机 8 卡张量并行（`TP = 8` 时每卡恰好持有 1 个 KV 头，零冗余复制）。
- 因此 GQA 成为了 Llama 3、Qwen2.5/Qwen3、Mistral、Gemma 2/3 等绝大多数开源模型的默认配置；相比 MQA，它付出的代价是多维护几组 KV 投影带来的少量额外显存。

---

### 06. Multi-Head Latent Attention（MLA，多头潜在注意力）

![06 Multi-Head Latent Attention 多头潜在注意力机制](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-7.jpg)

**核心原理**：由 DeepSeek-V2 提出并在 DeepSeek-V3/R1 及后续超大规模模型中成为标杆的压缩范式。既然 GQA 通过减少头数来省显存会触及表达力下限，MLA 换了一个维度——**低秩潜在压缩（Low-Rank Joint Compression）**。

输入隐藏向量 $$h_t$$ 先经下投影矩阵 $$W^{DKV}$$ 压缩成一个极低维的共享潜在向量（Compressed KV Latent）：

$$
c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}
$$

KV Cache 中**只缓存这个极小的 $$c_t^{KV}$$**，以及一条所有头共享的**解耦位置编码键 $$k_t^R$$（Decoupled RoPE）**，而不再保存逐头展开后的 $$K_1 \dots K_h, V_1 \dots V_h$$。

**最核心的工程优化 —— 矩阵吸收（Weight Absorption / Fold-in）**：

正如原图底部标注的那句关键提示（*Optimized decoding can fold in the K/V up-projections*），如果在 Decode 阶段每次都先用上投影矩阵 $$W^{UK}, W^{UV}$$ 把 $$c_j^{KV}$$ 还原回全部多头 $$K, V$$，访存和计算开销反而会抵消压缩收益。利用矩阵乘法结合律，可以在 Decode 时把 $$W^{UK}$$ **直接吸收进 Query 侧**，把 $$W^{UV}$$ **吸收进输出投影 $$W^O$$ 侧**：

$$
q_t^T \left(W^{UK} c_j^{KV}\right) = \left(q_t^T W^{UK}\right) c_j^{KV}
$$

这也解释了图中为什么必须把 RoPE 拆成独立旁路（Decoupled RoPE）：如果把位置相关的旋转矩阵 $$R_t, R_j$$ 直接作用在 $$q_t$$ 和 $$W^{UK} c_j^{KV}$$ 上，旋转矩阵夹在中间会破坏结合律，导致 $$W^{UK}$$ 无法静态吸收。拆出一条极低维（如 64 维）的共享位置键 $$k_t^R$$ 后，内容通道就能无障碍完成矩阵吸收。

**适用场景与权衡**：MLA 能以**远低于 GQA 的 KV Cache 显存，实现持平甚至超越标准 MHA 的建模效果**，非常适合超长上下文、高并发的大型推理集群；代价是投影链路与算子实现显著更复杂，需要配合专门的融合算子（如 **FlashMLA**、Hopper TMA 异步搬运与 FP8 KV 量化）才能把理论带宽红利榨干。

---

## 四、 长序列复杂度破局路线（07–08）

MQA、GQA 和 MLA 解决的是“**单个 Token 存多大**”，但只要序列长度 $$n$$ 不断拉长到 128K、1M 甚至更长，稠密注意力 $$O(n^2)$$ 的计算量和随 $$n$$ 线性膨胀的 KV Cache 依然会撞墙。最后两种机制直接向序列长度 $$n$$ 开刀。

### 07. Sliding Window Attention（SWA，滑动窗口注意力）

![07 Sliding Window Attention 滑动窗口注意力机制](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-8.jpg)

**核心原理**：限制每个 Token 只关注自身附近**固定宽度 $$w$$ 的局部窗口**。在原图 $$w = 3$$ 的因果示例中，当前位置 $$T_6$$ 只对 $$[T_4, T_5, T_6]$$ 计算注意力，更早的 $$T_1 \sim T_3$$ 全部被屏蔽，注意力矩阵从稠密下三角退化为一条窄带状矩阵。

**复杂度与显存收益**：

- 计算复杂度从 $$O(n^2)$$ 降为 **$$O(n \cdot w)$$**（窗口 $$w$$ 固定时，对序列长度 $$n$$ 呈线性）。
- 推理时只需维护一个大小为 $$w$$ 的**环形缓存（Rolling Buffer KV Cache）**，显存开销封顶为常数 $$O(w)$$。
- 虽然单层视野受限，但堆叠 $$L$$ 层后，顶层 Token 的理论感受野会逐层传递并扩大到 $$L \times w$$。

**权衡与 2025–2026 前沿演进**：

- 单层无法直接访问远距 Token，信息经多层间接接力时容易衰减，在精准远距检索（Needle-in-a-Haystack）上天然吃亏。
- 因此在 2025–2026 年的工业界实践中，纯 SWA 已基本演进为两条更强的路线：
  1. **局部 + 全局交替混合（Hybrid Local/Global）**：例如 Gemma 2/3、Llama 4 等架构按固定比例（如 3:1 或 5:1）交替堆叠 SWA 局部层与 Global Full Attention 层，兼顾显存压缩与全局精准回忆。
  2. **原生动态稀疏注意力（Dynamic / Native Sparse Attention）**：例如 DeepSeek NSA / DSA、MoBA，以及与存储系统协同的段级/块级稀疏方案（如前面写过的 [SparseX](/SparseX-Segment-Level-KV-Cache-Sharing/) 与 MFlashKV 思路），不再死板地只留最近 $$w$$ 个词，而是让模型按语义动态挑选历史中最相关的 Top-$$k$$ 个 KV 块。

---

### 08. Linear Attention（线性注意力）

![08 Linear Attention 线性注意力机制](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261215-9.jpg)

**核心原理**：标准 Softmax 注意力之所以卡在 $$O(n^2)$$，是因为非线性函数 $$\text{Softmax}(QK^T)$$ 锁死了运算顺序——必须先显式算出 $$n \times n$$ 的成对得分矩阵，才能再乘 $$V$$。

Kernel-based Linear Attention 引入非负核特征映射 $$\phi(\cdot)$$ 来近似相似度，解开 Softmax 的束缚，从而再次利用**矩阵乘法结合律**先算 $$K^T V$$，彻底跳过 $$n \times n$$ 矩阵。在因果自回归场景下，它可以直接写成 **RNN 风格的递推状态更新（Causal Running Summaries）**：

$$
S_t = S_{t-1} + \phi(k_t) v_t^T \in \mathbb{R}^{d_f \times d_v}, \qquad z_t = z_{t-1} + \phi(k_t) \in \mathbb{R}^{d_f}
$$

当前步的输出只需拿映射后的查询 $$\phi(q_t)$$ 从固定大小的累加状态 $$S_t, z_t$$ 中读取并归一化：

$$
o_t = \frac{\phi(q_t)^T S_t}{\phi(q_t)^T z_t}
$$

**复杂度收益**：整段序列训练/Prefill 复杂度为 **$$O(n \cdot d^2)$$**，而自回归 Decode 每步的计算量和状态显存占用均为严格常数 **$$O(1)$$**——无论对话进行到十万还是百万 Token，显存纹丝不动。

**权衡与 2025–2026 前沿演进**：

- 原版核函数线性注意力把无限长的历史不断做纯加法叠进固定矩阵 $$S_t$$，没有选择性遗忘机制，序列一长就容易“记满变糊”，在精确键值检索（In-Context Recall）上明显弱于 Softmax Attention。
- 2025–2026 年的现代线性注意力与状态空间模型（SSM）已经通过两项关键改进补齐了短板：
  1. **数据依赖遗忘门与 Delta Rule 精准擦写**：从 **Mamba-2（SSD）**、**GLA**、**MiniMax-01（Lightning Attention）** 的门控衰减，演进到 **Gated DeltaNet**（先按当前 Key 擦除旧记忆再写入新增量），显著提升了固定状态的联想记忆容量。
  2. **Hybrid 混合骨干**：工业界的主流共识已不再追求“纯线性取代一切”，而是用 **75%~85% 的现代线性/门控循环层扛吞吐与显存 + 15%~25% 的标准 Full/GQA/MLA 层保精准检索与长程推理上限**（如 MiniMax-01、Jamba、Hunyuan-TurboS、Qwen3-Next 等混合架构）。

---

## 五、 算清一笔真账：128K 长上下文下的 KV Cache 显存账本

为了直观感受上述压缩路线带来的工程量级差异，我们代入一组典型的 70B 级模型参数来算清真实显存占用：

- 模型层数 $$L = 80$$，Query 头数 $$n_q = 64$$，单头维度 $$d_h = 128$$
- 精度为 `BF16`（$$2\text{ Bytes}$$）
- 单条长上下文请求长度 $$n = 128\text{K} = 131{,}072\text{ tokens}$$

标准 MHA / GQA / MQA 的单请求 KV Cache 显存公式为：

$$
\text{Memory}_{\text{KV}} = 2_{\text{(K 与 V)}} \times L \times n_{kv} \times d_h \times n \times \text{Bytes}
$$

而 MLA 的单 Token 单层缓存维度直接变为 $$d_c + d_R$$（取 DeepSeek 典型配置 $$d_c = 512, d_R = 64$$）；Linear Attention 则维护每层固定状态 $$n_q \times d_h \times d_h$$（与长度 $$n$$ 无关）。代入计算如下（按十进制 GB，$$1\text{ GB} = 10^9\text{ B}$$）：

| 注意力机制 | 典型参数口径 | 单 Token 单层缓存维度 | 单请求 128K 显存占用 | 相对 MHA 压缩比 | 单张 H100 剩余 40GB 可容纳并发 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **03. MHA** | $$n_{kv} = 64, d_h = 128$$ | $$2 \times 64 \times 128 = 16{,}384$$ | **343.60 GB** | 1×（基准） | **0（单请求即 OOM）** |
| **05. GQA** | $$n_{kv} = 8$$（8:1 分组） | $$2 \times 8 \times 128 = 2{,}048$$ | **42.95 GB** | **8×（省 87.5%）** | 仍塞不下 1 条完整 128K |
| **04. MQA** | $$n_{kv} = 1$$ | $$2 \times 1 \times 128 = 256$$ | **5.37 GB** | **64×（省 98.4%）** | ~7 并发 |
| **06. MLA** | $$d_c = 512, d_R = 64$$ | $$512 + 64 = 576$$ | **12.08 GB** | **28.4×（省 96.5%）** | ~3 并发（精度优于 MHA） |
| **07. SWA** | GQA-8 + 窗口 $$w = 4096$$ | 长度封顶 $$w$$ | **1.34 GB** | **256×** | ~29 并发（常数封顶） |
| **08. Linear** | 状态矩阵 $$n_q \times d_h^2$$（BF16） | 与序列长度 $$n$$ 无关 | **0.17 GB** | **~2,048×** | **~238 并发（长度无关）** |

> **从这笔账可以直接看懂近三年的架构选型逻辑**：
> - **MHA** 单条 128K 请求就要吃掉 343GB KV Cache，在长上下文时代根本无法部署，已经基本退出大模型主干。
> - **GQA** 是改动最小、收益最直接的第一代解药，砍掉 87.5% 显存后仍是中小规模与通用模型的主力；但在 128K+ 高并发下，单条 43GB 依然肉疼。
> - 只有进一步引入 **MLA 低秩压缩**（叠加 FP8 KV 量化可再砍半至 ~6GB）、或者在骨干中混入 **SWA / 动态稀疏 / 现代 Linear 层**，才能真正把百万上下文与多轮 Agent 的推理并发成本打进商业可行区间。

---

## 六、 八种注意力机制全景速查表

| 编号 | 机制名称 | 演进定位 | Prefill 计算复杂度 | Decode 单步访存 / 状态 | 典型适用场景 | 核心代价 | 代表模型 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **01** | **Self-Attention** | 基础范式 | $$O(n^2 d)$$ | $$O(n d)$$ | 双向理解 / 因果生成 | 平方级计算与显存 | BERT, GPT |
| **02** | **Cross-Attention** | 跨序列交互 | $$O(n_s n_t d)$$ | $$O(n_s d)$$ | 翻译、语音、DiT 图像条件控制 | 依赖源×目标长度乘积 | T5, Whisper, Stable Diffusion |
| **03** | **MHA** | 多头架构 | $$O(n^2 d)$$ | $$O(n \cdot n_q d_h)$$ | 追求满配表征的中小模型 | KV Cache 极大，吞吐受限 | GPT-3, Llama-1 |
| **04** | **MQA** | KV 极致压缩 | $$O(n^2 d)$$ | $$O(n \cdot d_h)$$ | 极端显存/带宽受限解码 | 表达灵活度下降、TP 切分易冗余 | PaLM, Falcon, StarCoder |
| **05** | **GQA** | KV 工程均衡 | $$O(n^2 d)$$ | $$O(n \cdot G d_h)$$ | 通用开源 LLM 性价比标配 | KV 占用高于 MQA/MLA | Llama-3, Qwen2.5/3, Mistral |
| **06** | **MLA** | 低秩潜在压缩 | $$O(n^2 d)$$ | $$O(n \cdot (d_c + d_R))$$ | 超大规模、长上下文高并发 | 算子实现复杂（矩阵吸收 + FlashMLA） | DeepSeek-V2 / V3 / R1 |
| **07** | **Sliding Window** | 局部稀疏 | $$O(n w d)$$ | $$O(w \cdot G d_h)$$ | 长文档局部建模 / Hybrid 局部层 | 单层丢失全局远距信息 | Mistral-7B, Gemma 2/3（交替） |
| **08** | **Linear Attention** | 线性递推 | $$O(n d^2)$$ | $$O(d^2)$$（恒定状态） | 超长上下文 / 高并发流式推理 | 固定状态有损压缩，精准检索较弱 | MiniMax-01, Mamba-2, Qwen3-Next（混合） |

---

## 七、 小结：走向组合拳时代

回顾这八张图串联起来的演进脉络，注意力机制的每一次迭代，本质上都是在 **表达精度（Recall）、计算复杂度（FLOPs）与显存带宽（KV Cache）** 构成的不可能三角中不断外推帕累托前沿：

- **基础层（01–03）**确立了单序列自注意力、跨序列交叉注意力与多头子空间并行表征；
- **压缩层（04–06）**围绕单个 Token 的 KV Cache 体积做文章，从头共享（MQA/GQA）演进到低秩潜空间压缩加矩阵吸收（MLA）；
- **稀疏与线性层（07–08）**则直接瓦解序列长度 $$n$$ 的平方复杂度墙，让显存从线性膨胀走向局部封顶甚至常数状态。

而在 2025–2026 年的真实生产系统里，最优解已经不再是“八选一”，而是**分层组合与软硬协同**：模型架构上用 **Hybrid 混合骨干**（大部分 SWA / Gated DeltaNet 等线性与局部层扛并发，少量 GQA / MLA 全局层保精准检索，或叠加原生动态稀疏），系统层再配合 **FlashAttention-3/4、FlashMLA、FP8 KV 量化以及跨节点/分层 KV 缓存复用**，共同托起长上下文与多轮 Agent 的推理吞吐上限。
