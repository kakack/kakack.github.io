---

layout: post
tags: [LLM, AI Infra, Inference, KV Cache, vLLM]
title: SparseX：把 KV Cache 复用从「前缀」推进到「任意交错片段」
date: 2026-11-23
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

线上跑长上下文推理时，Prefix Cache 往往没有想象中那么好用。多轮对话的历史总结、RAG 里反复召回的知识片段、Multi-Agent 里下游角色接手上游输出——这些场景里重复的文本明明占了 prompt 的大头，但因为前后夹着新的系统提示词、路由指令或用户提问，只要第 0 个 token 变了，原生 Prefix Cache 就整段失配，prefill 又得从头算一遍。

[SparseX](https://arxiv.org/abs/2606.01751)（代码开源在 [MemTensor/SparseX](https://github.com/MemTensor/SparseX)）是我们在 MemTensor 做的一项推理系统工作，目标是把 KV Cache 复用从「严格前缀」推进到「任意位置的交错片段」，同时保持**无训练、不引入辅助小模型、兼容原生 Prefix Cache 和 FlashAttention 后端**。在 8×RTX 4090、vLLM v1 0.11.0 上，这套机制把 Qwen3-32B 在 LOCOMO 上的 TTFT 从 9.23 s 压到 0.87 s，质量分数保持在 0.67（full recompute 为 0.68）；在更长的 LongMemEval 上，Qwen3-30B-A3B 的 TTFT 从 15.58 s 降到 2.13 s。

做完这批实验，有三个判断和我们一开始直觉不一样：第一，**直接做跨位置复用（只改 RoPE 不做跨段重算）在词频类任务上看起来几乎不掉分，但在多跳检索和变量追踪上会直接崩盘**——拿错基准会严重低估上下文耦合的代价；第二，**在第一层拿 KV Cache 偏差挑重算 token 并不稳**，同一个 needle 仅仅因为提问放在前面还是后面，稳定识别层就能从 Layer 3 漂到 Layer 14；第三，**不需要另起一套自定义稀疏注意力 kernel**，只要在边界层把保留下来的非连续 token 拆成若干「虚拟子请求」并原地重写 FlashAttention metadata，就能零改动跑在原生后端上。

> **范围与口径**：本文围绕 [SparseX（arXiv:2606.01751v2）](https://arxiv.org/abs/2606.01751) 的核心动机、实验洞察与 [SparseX-vLLM](https://github.com/MemTensor/SparseX)（基于 vLLM v1 0.11.0）的工程实现展开。KV Cache 显存账本、PagedAttention 和 FlashAttention 的底层推导不在这里重讲，需要背景可先看 [《KV Cache 如何影响了 LLM Inference》](/KV-Cache-如何影响了-LLM-Inference/)、[《Inside vLLM and KV Cache》](/Inside-vLLM-and-KV-Cache/) 与 [《FlashAttention：从 IO 感知到软硬件协同流水线》](/Inside-FlashAttention/)。文中所有实验数字均取自论文原文；凡涉及论文抽象与当前开源实现之间的工程差异，都会按源码明确标出。

---

## 一、交错复用：Prefix Cache 的盲区，以及现有方法的结构假设

原生 Prefix Cache（无论是 vLLM 的 Automatic Prefix Caching 还是 SGLang 的 RadixAttention）之所以无损，是因为复用前缀的上下文和位置与历史请求逐 token 一致。一旦进入多轮长对话后处理、RAG 多文档拼接或 Multi-Agent 协作，真实请求的结构就会变成交错序列：

$$
[\mathrm{Original}_1,\ \mathrm{Reuse}_1,\ \mathrm{Original}_2,\ \mathrm{Reuse}_2,\ \dots,\ \mathrm{Original}_k]
$$

每段 $$\mathrm{Original}_i$$ 可能是新的系统指令、角色切换说明、工具输出或用户追问，长度和语义分布都不固定。要把其中的 $$\mathrm{Reuse}_i$$ 复用起来，实际上是在解两道题：

1. **位置相位错位**：RoPE 在写入 KV Cache 时已经把绝对位置旋进了 Key 向量，片段搬到新位置后，不修正相位就会破坏相对距离。
2. **上下文耦合丢失**：自注意力让每个 token 的 KV 状态强依赖它前面的语境。把两个独立编码的片段硬拼在一起（naive reuse），片段内部能互相看见，但片段与新指令、片段与片段之间的跨段注意力缺失。

![四种 KV Cache 复用范式：从严格前缀到任意交错片段](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-1.png)

*图 1：从严格前缀到任意交错片段。传统 Prefix Cache 首部失配即失效；CacheBlend 与 EPIC 面向连续片段拼接；KVCOMM 对中间非复用文本有较强假设；SparseX 允许非复用段与复用段任意交错，且与前缀命中共存。*

过去围绕非前缀复用主要走了三条路，每一条都有清晰的适用边界：

| 路线 | 代表工作 | 核心思路 | 在交错线上负载里的主要瓶颈 |
|---|---|---|---|
| 直接对齐 / 局部修正 | EPIC、KVCOMM | 位置无关编码 + 局部链接，或用在线锚点池估计跨前缀 KV 偏移 | 依赖相对稳定的拼接结构或受限的非复用模板；难以恢复复杂跨段交互 |
| 辅助小模型挑 token | CacheClip | 用小模型末层注意力分布近似大模型，预测需要重算的关键 token | 引入第二套模型；高并发混部时大小模型切换容易产生流水线气泡、增加 batching 复杂度 |
| 早期层偏差重算 | CacheBlend | 对比第 1 层新旧 K/V 投影偏差，挑选高偏差 token 在后续层逐层重算 | 默认复用段连续拼接，且依赖第 1 层 KV 偏差信号；面对任意交错与后置提问时信号不稳定 |

SparseX 站在第三条「选择性稀疏重算」的路线上，但换掉了**决策信号**和**决策时机**：不引入额外小模型，也不用第 1 层 KV 偏差，而是直接利用交错复用里天然存在的 **Sparse-Q**，在早中期边界层做一次全局选块。

---

## 二、Delta-RoPE 对齐：复用之前先把位置相位摆正

在讨论重算哪些 token 之前，必须先把缓存的 Key 对齐到新位置。设某个连续复用片段 $$S = (x_s, \dots, x_t)$$ 在旧请求中占据绝对位置 $$\{p, p+1, \dots, p+\lvert S\rvert-1\}$$，在新请求中搬到 $$\{p', p'+1, \dots, p'+\lvert S\rvert-1\}$$。记未加 RoPE 前的基础向量为 $$k^\ell$$、$$q^\ell$$，位置 $$m$$ 的旋转矩阵为 $$R_m$$，写入 KV Cache 的 Key 为 $$\hat{k}_m^\ell = R_m k^\ell$$。

因为 RoPE 满足正交旋转群的复合性质 $$R_{n'} = R_{n' - n} R_n$$，把旧位置 $$n = p + j$$ 的 Key 迁移到新位置 $$n' = p' + j$$，不需要还原未旋转的 $$k^\ell$$，直接在缓存域乘一次增量旋转矩阵即可：

$$
\hat{k}_{p'+j}^\ell \leftarrow R_{p'-p}\,\hat{k}_{p+j}^\ell, \qquad \hat{v}_{p'+j}^\ell \leftarrow \hat{v}_{p+j}^\ell
$$

同一段内所有 token 的位移 $$\Delta = p' - p$$ 相同，Value 向量不携带 RoPE 相位可以直接拷贝。单层时间复杂度是 $$O(\lvert S\rvert \cdot d_k)$$，瓶颈纯在显存带宽而非算力——因此在系统侧必须把「物理块拷贝 + Key 增量旋转 + Value 拷贝」融进单个 CUDA kernel，否则拆成两次读写就会白白吃掉一部分 TTFT 收益（后面第五节会看这个 kernel 的具体写法）。

需要记住的是：**Delta-RoPE 只解决了位置对齐，没有解决跨段注意力缺失**。只做 Delta-RoPE 而不做稀疏重算，就是下面所有实验里的 `naive reuse` 基线。

---

## 三、一个反直觉的探针实验：为什么不能在第 0 层拿 KV 偏差做决定

选择性重算的核心问题是：复用片段动辄几万 token，到底该重算哪 10%？

CacheBlend 的思路是拿第 1 层（或极早期固定层）的 K/V 投影与缓存 K/V 做差，偏差大的 token 就重算。这个设计隐含了一个前提：**模型在最早的层里，就已经能稳定分辨哪些 token 对当前回答重要，且这种信号不受 prompt 布局影响**。

我们在 Qwen3-30B-A3B 上做了一组 NIAH（Needle-in-a-Haystack）逐层探针实验来检验这个前提（对应论文 Fig. 5 和 Fig. 6）。实验构造了两种最常见的 prompt 布局：

- **布局 1（Query Before Needle）**：`[提问：藏在草堆里的密码是什么] + [包含 Needle 的复用片段] + [Answer:]`
- **布局 2（Query After Needle）**：`[导语：阅读以下段落] + [包含 Needle 的复用片段] + [提问：藏在草堆里的密码是什么]`

然后我们在每一层分别记录 Top-10% 的两类信号：**KV Cache 偏差**（新旧 KV 变化幅度）与 **尾部 Query 注意力分数**（vertical pattern），看哪一层开始稳定把 Needle 圈进 Top-10%。

![NIAH 逐层探针：两种选词信号的层稳定性对比](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-2.png)

*图 2：Qwen3-30B-A3B 在 NIAH 两种布局下的逐层探针对比。KV 偏差的稳定识别层从 Layer 3 漂移到 Layer 14；垂直注意力分数在两种布局下都稳定收敛在 Layer 6–7。下方是据此设计的 Full+Sparse 三阶段分工。*

结果很干脆，直接推翻了「固定第 1 层看 KV 偏差」的假设：

1. **KV 偏差会随布局剧烈漂移**：当提问放在 Needle 之前，由于因果注意力让 Needle 所在位置在浅层就能看到前置提问，Needle 在 **Layer 3** 就进入 Top-10% 偏差集合；可一旦把提问挪到复用片段后面（这恰恰是多轮对话和 RAG 最常见的布局），复用段里的 Needle 在浅层根本看不到后面的问题，它的 KV 偏差只反映「前面多了一段无关导语」带来的扰动，稳定识别层直接漂移到了 **Layer 14**。KV 偏差把「token 本身对任务的重要性」和「prompt 拼接带来的因果传播路径」混在了一起。
2. **垂直注意力分数对布局鲁棒得多**：无论是提问在前还是提问在后，由尾部/非复用 Query 发起的注意力分布都在 **Layer 6–7** 附近就对 Needle 形成了清晰聚集——因为靠后的 Query 处于因果掩码的下游，不管提问是放在开头（经由中浅层传到尾端）还是直接放在末尾，它都能看到完整的复用段并把权重打向真正相关的 Key。
3. **即便是注意力分数，也不是第 0 层就收敛**：逐层观察热力图可以看到清晰的三阶段——**早期层**主要处理分段、标点和局部格式，语义焦点发散；**早中期层**开始勾勒出与问题相关的关键区域轮廓；**中后期层**才在轮廓内做精细语义提取。

这个现象直接决定了 SparseX 的两项核心设计：**用 Sparse-Q 的垂直注意力分数代替 KV 偏差**，以及**引入 Full+Sparse 混合注意力的层边界 $$\ell^\star$$**——前 $$\ell^\star$$ 层老老实实跑 full attention 拿到稳定轮廓，在边界层只做一次选块，之后所有层切入稀疏重算。

经验上，$$\ell^\star$$ 不是全局常数：小尺寸稠密模型（如 Qwen3-8B）通常落在总层数的前 15%–20%，更大模型或 MoE（如 Qwen3-30B-A3B、Qwen3-32B）大约在前 10%–15%。在简单任务上也可以直接设 `--sparse-x-layer-boundary -1`，从第 0 层就走最快稀疏路径换更低 TTFT。

---

## 四、Sparse-Q 选块与 Overflow：论文公式与源码里的四处工程修补

### 4.1 论文抽象：把天然存在的非复用段当成探针

把长度为 $$T$$ 的输入分成复用位置集合 $$\mathcal{I}_{\text{reuse}}$$ 和非复用位置集合 $$\mathcal{I}_{\text{nr}} = \{1, \dots, T\} \setminus \mathcal{I}_{\text{reuse}}$$。注意在交错复用场景下，$$\mathcal{I}_{\text{nr}}$$ 不只是最后那句提问，而是分布在 prompt 各处的系统指令、中间衔接语、新提问，以及 vLLM 里未填满一个 block 而不被缓存的尾块。

这批 token 本来就必须算 Query。MInference 用序列末尾固定数量的 last-Q 探测稀疏模式，SparseX 则直接拿 $$\mathcal{I}_{\text{nr}}$$ 对应的 Query 子集 $$Q_{\text{sq}} = Q[\mathcal{I}_{\text{nr}}]$$ 对全序列 Key 打分：

$$
A_{\text{sq}} = \mathrm{softmax}\!\left(\frac{Q_{\text{sq}} K^\top}{\sqrt{d}} + M_{\text{causal}}[\mathcal{I}_{\text{nr}}, :]\right)
$$

$$
s_j = \sum_{i=1}^{\lvert \mathcal{I}_{\text{nr}} \rvert} A_{\text{sq}}[i, j], \qquad \mathcal{S}_{\text{key}} = \mathrm{TopK}\!\left(\{s_j\}_{j=1}^{T}, k\right)
$$

当复用率较高时 $$\lvert \mathcal{I}_{\text{nr}} \rvert \ll T$$，打分复杂度从 $$O(T^2 d)$$ 降到 $$O(\lvert \mathcal{I}_{\text{nr}} \rvert \cdot T \cdot d)$$。

那局部依赖怎么办？MInference 里除了 vertical pattern 还有 slash pattern（对角线局部注意力），但构造 slash pattern 需要对全序列做 Key 投影统计相似度，这会抵消段级复用的意义。SparseX 用一个极轻的 **Overflow** 策略近似局部窗口：**对每个连续的非复用区间，向左右两端各外扩 1 个 block**（即前一个复用段的最后一块 + 后一个复用段的第一块），组成 $$\mathcal{S}_{\text{ov}}$$，专门补回片段拼接边界处最容易丢失的局部注意力。如果 prompt 末尾全都是复用段、没有非复用 Query，则把末尾 64 个 token 加入重算集合作为兜底 $$\mathcal{S}_{\text{tail}}$$。最终边界层之后的重算集合是：

$$
\mathcal{R} = \mathcal{I}_{\text{nr}} \cup \mathcal{S}_{\text{key}} \cup \mathcal{S}_{\text{ov}} \cup \mathcal{S}_{\text{tail}}
$$

### 4.2 落到源码时，为什么比论文公式多了四处修补

如果直接照着上面的 Eq. (1)–(3) 写进 vLLM，在线上会踩到四个实打实的坑。翻开开源仓库里的 `vllm/model_executor/models/sparse_q_vertical_selector.py`，能看到四处论文正文没展开、但直接决定效果和并行一致性的工程修补：

![边界层选块流水线：从论文公式到源码里的四个工程修补](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-3.png)

*图 3：`sparse_q_vertical_selector.py` 的边界层选块流水线。实线是主计算路径，相比论文的抽象公式，源码增加了 Judgement 过滤、TP 跨头聚合与因果曝光度归一化、Block 级 Top-K 以及边界 Overflow 并行合并。*

1. **因果曝光度归一化（Exposure Normalization）**：在因果掩码下，越靠前的 Key 能被越多的 Sparse-Q 看到。如果像公式里那样直接跨 query 求和 $$s_j = \sum_i A_{\text{sq}}[i, j]$$，靠前的无关历史 token 会天然拿到高分，把宝贵的 Top-K 预算浪费在文首。源码在 `estimate_vertical_key_scores` 里对每个位置统计可见的 judgement query 数量 `exposure`（通过反向 `cumsum` 计算），再做 `score_acc[candidate_mask] / exposure.clamp_min(1.0)`，把前后位置的起跑线拉平。
2. **Judgement 探针清洗**：并不是所有非复用 token 都适合当探针。`build_minference_judgement_mask` 先剥离掉原生前缀命中区（`mask == -1`），再把剩余非前缀段中前 25%（按 `block_size` 对齐）的 judgement 置零（早段指令往往只看得到自己附近，容易引入噪声），同时过滤掉长度小于 32 的碎片非复用段，并强制保留末尾 64 tokens 守住最终提问。
3. **TP 下的跨头聚合与分块计算**：如果按单头各自选 token，不仅很难跟 PagedAttention 的统一物理块对齐，在 Tensor Parallelism 下各张卡选出的 token 集合还会分叉。源码按 `q_chunk_size = 64` 分块算局部 `einsum("hcd,hld->cl", q_chunk, kh)`（GQA 先做 `repeat_interleave`），当 `tp_world_size > 1` 时立刻对 logits 做一次 `tensor_model_parallel_all_reduce`，再按 `(total_num_q_heads * head_dim) ** -0.5` 缩放并做 softmax。这样所有 TP rank 上得到的打分和最终选块完全一致。
4. **Block 级 Top-K 而非散点 Token 级 Top-K**：`select_top_blocks_from_scores` 把候选 token 分数按 `block_size` 求和聚合成块分数，排除掉已经包含 judgement 的块，再按 `vertical_select_ratio`（默认 0.1）整块选出 Top-K。整块选出的好处不仅在于减少选点抖动，更关键的是为后面「按连续段拆成虚拟子请求喂给 FlashAttention」铺平了道路——如果选出来全是单 token 碎片，元数据碎片化会把稀疏带来的收益吃掉。

顺带一提，客户端请求参数 `sparsex_kwargs` 里还保留了 `recompute_ratio`（0.0–0.2）和 `max_recompute_tokens` 两个字段。它和边界层的 Overflow/Sparse-Q 是两回事：它在 Entrypoint 阶段就把每个复用段开头按块对齐的一小截直接划回非复用区重算（对应 `example_lme.py` 里用的 `recompute_ratio=0.1, max_recompute_tokens=64`），属于入口级的静态前置重算旋钮。

---

## 五、实验洞察：收益从哪来、什么任务会掉分、异常数字怎么看

论文全部实验跑在一台 **8×NVIDIA GeForce RTX 4090** 服务器上，引擎是 **vLLM v1 0.11.0**。为了模拟真实复用，每条评测样本都走两阶段：Phase 1 发送建缓存请求把可复用片段写进块池，Phase 2 把片段与新指令、新提问交错重组后发送正式请求，测量输出质量与 TTFT。需要 LLM-as-a-judge 的任务（LOCOMO、LongMemEval 及部分 RULER 子任务）统一用 **GPT-5.1** 裁判。基准对照中的 `full recompute` 对应原生 Prefix Cache 在非前缀交错场景下无法命中的全量 prefill 行为。

![核心实验结果：质量-延迟权衡与 RULER 变量追踪表现](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-4.png)

*图 4：左图汇总多轮长对话（Table 1）的 Score 与 TTFT；右图展示最考验跨段全局依赖的 RULER 16K 变量追踪（VT，Table 2）在三个模型上的准确率对比。*

### 5.1 多轮长对话（LOCOMO & LongMemEval）：Hybrid 用小延迟换回关键几分

先看最贴近线上记忆系统的多轮长对话结果（论文 Table 1；Qwen3-32B 因 LongMemEval 样本超出上下文窗口未报该项）：

| 模型 | 方法 | LOCOMO Score | LOCOMO TTFT (s) | LongMemEval Score | LongMemEval TTFT (s) |
|---|---|---:|---:|---:|---:|
| Qwen3-32B | full recompute | 0.68 | 9.23 | – | – |
| Qwen3-32B | naive reuse | 0.54 | 0.48 | – | – |
| Qwen3-32B | CacheBlend | 0.60 | 1.32 | – | – |
| Qwen3-32B | EPIC | 0.55 | 0.59 | – | – |
| Qwen3-32B | SparseX (w/o hybrid) | 0.64 | 0.66 | – | – |
| Qwen3-32B | SparseX (w/ hybrid) | 0.67 | 0.87 | – | – |
| Qwen3-30B-A3B-Instruct-2507 | full recompute | 0.62 | 7.32 | 0.56 | 15.58 |
| Qwen3-30B-A3B-Instruct-2507 | naive reuse | 0.44 | 0.55 | 0.51 | 1.01 |
| Qwen3-30B-A3B-Instruct-2507 | CacheBlend | 0.59 | 0.73 | 0.50 | 2.48 |
| Qwen3-30B-A3B-Instruct-2507 | EPIC | 0.48 | 0.57 | 0.53 | 1.09 |
| Qwen3-30B-A3B-Instruct-2507 | SparseX (w/o hybrid) | 0.57 | 0.56 | 0.56 | 1.15 |
| Qwen3-30B-A3B-Instruct-2507 | SparseX (w/ hybrid) | 0.61 | 0.67 | 0.60 | 2.13 |

这组数字里有三层值得拆开看的信息：

- **只靠 Delta-RoPE 不够**：`naive reuse` 把 Qwen3-32B 的 LOCOMO TTFT 从 9.23 s 砸到 0.48 s，但分数掉了 14 个点（0.68 → 0.54）；Qwen3-30B-A3B 上更是掉了 18 个点（0.62 → 0.44）。EPIC 几乎和 naive 拉不开差距，说明历史对话里散落事实的跨段关联靠局部对齐补不回来。
- **不靠 Hybrid 时，Sparse-Q 已经跑在 Pareto 前沿上**：Qwen3-32B 上 `SparseX (w/o hybrid)` 只要 0.66 s 就拿到 0.64，比 CacheBlend 更快（1.32 s）且分更高（0.60）。这说明用天然的非复用段当探针，本身就比连续 chunk 偏差法更贴合长对话记忆检索。
- **打开 Hybrid 的账很划算**：在 Qwen3-32B LOCOMO 上，Hybrid 多花 0.21 s（0.66 s → 0.87 s）把最后 3 个点拉到 0.67（相对 full recompute 仍有 **10.6×** TTFT 压缩）；在 Qwen3-30B-A3B LongMemEval 上，TTFT 从 15.58 s 降到 2.13 s（**7.3×** 压缩）。至于 Qwen3-30B-A3B 在 LongMemEval 上 SparseX (w/ hybrid) 拿到 0.60、略高于 full recompute 的 0.56，我的看法是**保持克制**：长上下文问答本身存在大量噪声历史，稀疏重算客观上可能起到了弱去噪作用，但也同样存在 LLM-as-a-judge 波动；工程上应该把它当成「接近全量重算的近似加速」，而不是宣称稀疏重算能稳定超越全量注意力。

### 5.2 RULER 16K 拆解：哪些任务会「掩盖」复用错误，哪些任务一测就现形

RULER 的 4 个 16K 子任务（每段 4K）是整个实验里最有诊断价值的一张表（论文 Table 2）：

| 模型 | 方法 | MQ-NIAH | VT | CWE | FWE | Average |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B | full recompute | 1.00 | 1.00 | 0.95 | 0.87 | 0.96 |
| Qwen3-8B | naive reuse | 0.69 | 0.33 | 0.92 | 0.82 | 0.69 |
| Qwen3-8B | CacheBlend | 0.81 | 0.65 | 0.95 | 0.84 | 0.81 |
| Qwen3-8B | EPIC | 0.84 | 0.49 | 0.93 | 0.83 | 0.77 |
| Qwen3-8B | SparseX (w/o hybrid) | 0.90 | 0.80 | 0.95 | 0.86 | 0.88 |
| Qwen3-8B | SparseX (w/ hybrid) | 1.00 | 0.94 | 0.94 | 0.89 | 0.94 |
| Qwen3-30B-A3B-Instruct-2507 | full recompute | 1.00 | 0.98 | 0.93 | 0.86 | 0.94 |
| Qwen3-30B-A3B-Instruct-2507 | naive reuse | 0.73 | 0.37 | 0.90 | 0.79 | 0.70 |
| Qwen3-30B-A3B-Instruct-2507 | CacheBlend | 0.85 | 0.54 | 0.94 | 0.81 | 0.79 |
| Qwen3-30B-A3B-Instruct-2507 | EPIC | 0.84 | 0.45 | 0.96 | 0.79 | 0.76 |
| Qwen3-30B-A3B-Instruct-2507 | SparseX (w/o hybrid) | 0.86 | 0.79 | 0.96 | 0.83 | 0.86 |
| Qwen3-30B-A3B-Instruct-2507 | SparseX (w/ hybrid) | 1.00 | 0.97 | 0.95 | 0.83 | 0.94 |
| Qwen3-32B | full recompute | 1.00 | 1.00 | 0.97 | 0.92 | 0.97 |
| Qwen3-32B | naive reuse | 0.89 | 0.45 | 0.95 | 0.88 | 0.79 |
| Qwen3-32B | CacheBlend | 0.93 | 0.66 | 0.96 | 0.89 | 0.86 |
| Qwen3-32B | EPIC | 0.90 | 0.48 | 0.98 | 0.90 | 0.82 |
| Qwen3-32B | SparseX (w/o hybrid) | 0.92 | 0.84 | 0.98 | 0.90 | 0.91 |
| Qwen3-32B | SparseX (w/ hybrid) | 1.00 | 1.00 | 0.99 | 0.92 | 0.98 |

把这四个子任务并排看，能得到一条非常实用的评测教训：

1. **CWE / FWE 会给人「复用没怎么掉点」的错觉**：在常用词提取（CWE）和高频词提取（FWE）上，哪怕是完全不做重算的 `naive reuse`，在 Qwen3-32B 上都能拿到 0.95 和 0.88，离 full recompute（0.97 / 0.92）只差三四个点。因为词频聚合更偏向各段独立统计后汇总，对跨段链式依赖不敏感。
2. **VT（Variable Tracking）才是真正的试金石**：变量追踪要求模型沿着跨越多段 4K 文本的赋值链（`VAR_1 = xxx` → `VAR_2 = VAR_1` → `VAR_4 = VAR_3`）做多跳追踪，任何一跳断掉就全错。于是 `naive reuse` 在三个模型上直接腰斩到 **0.33 / 0.37 / 0.45**，EPIC 只有 **0.49 / 0.45 / 0.48**，依赖早期偏差的 CacheBlend 也只拉回 **0.65 / 0.54 / 0.66**。
3. **两步递进的消融非常干净**：在 VT 上，光是把选词机制换成 Sparse-Q（`w/o hybrid`），三个模型就先跳到 **0.80 / 0.79 / 0.84**，已经领先 CacheBlend 15–25 个百分点；再打开 `Full+Sparse Hybrid`，进一步补齐到 **0.94 / 0.97 / 1.00**，同时 MQ-NIAH 三个模型全部回到 **1.00**。这和第三节的 NIAH 逐层探针完全互相印证——跨段多跳任务里，过早选词一定会漏掉中段关键链条，而等过早中期层再由 Sparse-Q 拍板，就能把整条链路兜住。

### 5.3 Multi-Agent 工作流（MASLab：AutoGen & MAD）：泛化与异常点观察

第三个场景是 MASLab 平台上的 AutoGen（上下文通常不超过 6K tokens）和 Multi-Agent Debate（MAD，通常不超过 8K tokens），把上游多个 Agent 生成的解题过程或正反方论点作为复用段，交错插入裁判/汇总 Agent 的提示词中，覆盖数学、科学、通用知识与医疗共 8 个任务、3 个模型家族（Qwen2.5-7B-Instruct、Qwen2.5-72B-Instruct、Llama3-8B-Instruct，论文 Table 3）。

先看大模型 `Qwen2.5-72B-Instruct` 的稳态表现：

| 任务 | AutoGen Vanilla | AutoGen SparseX (w/o hybrid) | AutoGen SparseX (w/ hybrid) | MAD Vanilla | MAD SparseX (w/o hybrid) | MAD SparseX (w/ hybrid) |
|---|---:|---:|---:|---:|---:|---:|
| GSM-Hard | 65.00 | 65.80 | 64.40 | 62.40 | 63.60 | 62.40 |
| MATH | 82.00 | 79.80 | 79.20 | 83.00 | 83.80 | 82.40 |
| GPQA | 43.08 | 45.54 | 42.86 | 47.32 | 42.41 | 44.42 |
| AQUA-RAT | 77.56 | 80.31 | 78.35 | 79.53 | 79.53 | 79.92 |
| MMLU-Pro | 69.40 | 68.40 | 71.20 | 65.80 | 67.60 | 68.40 |
| SciBench | 25.05 | 26.05 | 26.05 | 27.25 | 26.85 | 27.45 |
| MedQA | 78.40 | 77.80 | 79.80 | 78.40 | 75.80 | 78.20 |
| MedMCQA | 70.20 | 68.00 | 68.40 | 66.40 | 67.60 | 64.20 |

在 72B 模型上，SparseX 与 Vanilla 基本紧贴在 ±2–3 个点以内：数学推理（MATH）有 0.6–2.8 个点的轻微回落，MMLU-Pro、AQUA-RAT、SciBench 略升或持平，说明即使在跨 Agent 角色切换的交错上下文里，SparseX 也没有破坏主干推理质量。

但这里必须指出两个在读 Table 3 时不能回避的细节：

1. **小模型上的大幅正向跳变需要审慎看待**：在 `Llama3-8B-Instruct`（AutoGen）上，MATH 从 Vanilla 的 16.80 跳到 SparseX (w/ hybrid) 的 35.80，GSM-Hard 从 14.60 跳到 25.60；`Qwen2.5-7B-Instruct`（MAD）的 MedQA 也从 33.20 跳到 53.20。这类幅度远超「近似保真」范围的跳变，不应该草率归功于「稀疏重算提升了模型推理上限」——更可能的原因是较弱模型在多 Agent 长讨论历史里本来就容易被冗余/矛盾发言带偏或触发格式错误，复用边界 padding 与选择性重算间接改变了输出分布或减少了多轮干扰。如果要拿这个现象做强结论，还需要固定种子重复采样和逐题错误归因。
2. **Table 3 没有报告 Multi-Agent 场景的端到端 TTFT / 吞吐数据**：由于 AutoGen/MAD 的上下文大多在 6K–8K 以内，且多 Agent 流水线里解码阶段（decode）占比显著高于 LOCOMO/LongMemEval 的超长 prefill，因此在短上下文 Multi-Agent 场景下，SparseX 的实际端到端加速比一定会小于长上下文对话的 7×–10×。论文在这一节验证的是「质量泛化」，不能把 Table 1 的 10× TTFT 收益直接外推到 6K Multi-Agent 上。

---

## 六、回到系统：SparseX 对 vLLM v1 做了哪些侵入式改造

很多 KV Cache 复用论文停留在 HuggingFace `generate()` 或魔改旧版引擎的原型里，线上很难直接用。SparseX-vLLM 基于 **vLLM v1 0.11.0** 做了全链路接入，改动集中在约 20 个文件里。最核心的设计原则只有一句话：**尽量不改 PagedAttention 和 FlashAttention kernel，把段级复用的复杂性消化在元数据、调度与一次轻量拷贝核里**。

![SparseX-vLLM v1 侵入式改造全景与两条执行路径](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-5.png)

*图 5：SparseX-vLLM v1 的五步侵入式改造。前半段负责标记解析、双哈希查表与融合 Delta-RoPE 拷贝；后半段通过「虚拟子请求」把非连续保留段翻译回原生 FlashAttention 能直接吃的元数据。*

顺着一条请求的生命周期，这五处改动分别干了什么：

### 6.1 Entrypoint：嵌套标记展开与 Block 边界 Padding

在 `vllm/entrypoints/openai/serving_sparsex*.py` 中，客户端通过 `use_sparsex=True` 和 `<|reuse_start|>` / `<|reuse_end|>` 包裹可复用的 JSON 消息列表（支持嵌套）。Entrypoint 先按当前模型的 chat template 展开内部消息、剥离可能被模板自动补上的默认 system prompt 并对齐 thinking 尾缀；然后在每个复用边界插入 `pad_token_id`（优先取 `eos_token_id`），把片段起止位置对齐到 `block_size` 的整数倍，并同步重映射所有复用边界索引。

这一步很「土」，但绕不过去：PagedAttention 的哈希与换入换出都是按 `block_size` 整块做的，不做边界对齐，非前缀片段就会错位半个块，整段全部 miss。

### 6.2 BlockPool 与 KV Cache Manager：双哈希表、虚拟块与冻结池

为了不破坏原生 Prefix Cache，SparseX 在 `block_pool.py` 里维持了两张哈希索引表：

- `cached_block_hash_to_block`：vLLM 原生的链式前缀哈希表，请求首部的非复用前缀继续走这里；
- `virtual_cached_block_hash_to_block`：SparseX 新增的虚拟块索引表。写入时在 `hash_block_tokens` 中把 `parent_block_hash` 设为 `None`，只对当前块内的 `token_ids` 与命名空间 `extra_keys` 做哈希：

$$
h_{\text{virt}} = H(B,\ e)
$$

**Virtual Block** 本身不占额外 GPU 显存，它只是在 `KVCacheBlock` 上多记了 `start_token_position`（旧位置）和 `virtual_block_hash`。不同业务线、不同用户或不同知识库用不同的 `extra_keys` 隔离，避免相同文本在不同语境下误命中。

对于 RAG 知识库这类需要长驻的块，SparseX 增加了 `frozen_blocks_list`（逻辑冻结池，与普通块共享同一份物理显存池）：当请求携带 `save_to_blockpool="frozen"` 结束时，Scheduler 把它的 prompt 块标记为 `is_frozen = True` 并挂入虚拟哈希表；之后即便 `ref_cnt` 降到 0，`free_blocks()` 也不会把它们放回 `free_block_queue`，从而避免在低频访问间隙被 LRU 淘汰。

### 6.3 Worker：单 Kernel 融合「块拷贝 + Delta-RoPE」

一旦在 `kv_cache_manager.py` 里命中虚拟块，Scheduler 会为当前请求分配等量的**新物理块**作为载体（注意不是原地修改旧块，否则会影响正在共享旧块的其他请求或后续前缀命中），并在 `EngineCore.step()` 调用 `execute_model` 之前，通过 `collective_rpc("sparsex_call_rope_realign", ...)` 把本步所有命中请求打包送进 `csrc/sparsex/rope_realign_kernels.cu`。

这个 `fuse_copy_delta_rope_kernel` 的设计非常克制：
- Grid 维度直接设为 `(num_layers, num_pairs, block_size)`，一次 kernel launch 扫完 batch 内所有请求、所有层、所有命中块；
- 每个 block 内部按 `cos_old/sin_old` 和 `cos_new/sin_new` 用三角恒等式现场算增量相位 `cD = cn*co + sn*so`、`sD = sn*co - cn*so`，读旧 Key、旋完直接写进新物理块（兼容 NeoX 和非 NeoX 布局，也兼容 `rot_dim < head_size` 的尾部直拷）；
- 同一个 block 顺手把 Value 向量直接拷过去。

拷贝完之后，这些新物理块就和原生 vLLM prefill 算出来的 KV 块毫无区别，可以直接放进 `block_table` 交给下游。

### 6.4 最巧妙的一笔：用「虚拟子请求」零自定义 Kernel 跑通 Sparse-Q

拿到 Delta-RoPE 对齐后的 KV 块，真正棘手的问题在 ModelRunner 和模型层：**怎么让原生 FlashAttention 只算非连续的保留 token，同时每个保留 token 还能看见自己位置之前全部（包含缓存块）的 Key/Value？**

SparseX 没有去重写 FlashAttention 的 CUDA kernel，而是用了一个非常巧妙的元数据把戏——把一条带有非连续保留区间的请求，按连续区间 `[s, e)` 拆成多条共享同一行 `block_table` 的**虚拟子请求**。每条子请求满足：

- `q_len = e - s`（只投影和计算这一小段连续的 Query）；
- `seq_len = e`（因果注意力能看见从 0 到 `e - 1` 的所有 KV，包括前面已经拷贝并 RoPE 对齐好的缓存块）；
- `slot_mapping` 只指向保留 token 自己的 KV 槽位，不覆盖跳过位置的缓存块。

在源码里，这套机制分成了**两条执行路径**，由启动参数 `--sparse-x-layer-boundary` 切换：

- **路径 A：纯稀疏模式（`boundary == -1`，对应实验里的 `w/o hybrid`）**：在 `gpu_model_runner.py` 的 `_sparse_q_build_virtual_view` 里直接生效。从 Layer 0 开始就只把 `mask == 1` 的非复用 token 喂进模型，连边界层打分都省掉，所以 TTFT 最低（LOCOMO 上 0.56–0.66 s）。
- **路径 B：Full+Sparse 混合模式（`boundary >= 0`，对应实验里的 `w/ hybrid`）**：`_prepare_inputs` 会先把 Sparse-Q 请求临时展开成全部非前缀 token（`prompt_len - prefix_cached_len`），让 `0 .. boundary-1` 层跑完整稠密 prefill；进入 `qwen3.py` 的 `Qwen3Attention.forward()` 到达 `self.layer_idx == boundary` 时，执行 `get_topk_token_indicies` 算出 `selected_indices`，再调用 `_apply_runtime_sparse_metadata` **原地重写后续所有层的 `query_start_loc`、`seq_lens`、`block_table`、`slot_mapping`**，同步对 `q, k, v` 和 `residual` 做 `index_select` 裁剪，并记录 `_runtime_sparse_q_logits_indices` 供末层正确取回每个真实请求的最后一个 token logits。

这一刀切下去，不仅后续所有层的 FlashAttention 零改动直接生效，连后面的 `o_proj`、LayerNorm 和 MLP 也只跑保留下来的稀疏 token，把 FFN 的算力一并省了下来。

---

## 七、当前开源实现的真实边界与工程代价

把代码从头翻到尾，也要把论文愿景和当前开源仓库（`SparseX/vllm-0.11.0`）的工程现实区分清楚。如果你打算拿这套代码往生产里搬，下面五件事得先记在账上：

1. **命中后的物理块拷贝不是零开销**：Virtual Block 本身不占显存，但一旦命中，当前请求必须分配等量的新物理块并把所有层的 KV 做一次 Delta-RoPE 拷贝写进去。高并发下如果大量请求同时命中同一份长文档，瞬时物理块占用会成倍放大，且 `sparsex_call_rope_realign` 末尾目前有一次 `torch.cuda.synchronize`，在极高吞吐混部下需要进一步异步化优化。
2. **显式标记与边界 Padding 的侵入性**：客户端必须把可复用对话/文档写成符合格式的 JSON 并用 `<|reuse_start|>` / `<|reuse_end|>` 显式包起来，且长度不足一个 `block_size` 的片段无法命中；边界插入的 pad token 会轻微拉长有效序列长度，并在极端情况下改变局部注意力上下文（尤其在很短的片段上）。
3. **运行时 Hybrid Hook 的模型与特性覆盖度**：算法本身是 model-agnostic 的，但在当前开源仓库里，边界层运行时剪枝（`get_topk_token_indicies` + `_apply_runtime_sparse_metadata`）只接进了 `qwen3.py`，同目录下的 `qwen3_moe.py` 尚未内置该运行时 hook；此外，代码明确限制了若干 vLLM 特性组合——不支持 guided decoding（`structured_output_request` 会直接抛错）、带 `prompt_logprobs` 的请求会跳过缓存命中、运行时稀疏会关闭 `use_cascade`（cascade attention）、且 `boundary >= 0` 展开稠密前缀时受限于 `total_num_scheduled_tokens <= max_num_batched_tokens`。
4. **Frozen Block Pool 的淘汰策略现状**：论文 §4.1 讨论了当 KV Cache 利用率超过 90% 时自动淘汰最少引用冻结块的动态扩缩容策略；在当前开源版 `scheduler.py` / `block_pool.py` 中，已经实现了冻结块的固定（`save_to_blockpool="frozen"`）以及通过特殊哨兵 key（`"DELETE ALL FROZEN BLOCKS"`）全量释放，但按水位和引用频次自动细粒度驱逐还没有合入这版代码，线上如果直接开 frozen pool 需要自己管好容量上限。
5. **超参仍然依赖任务档位**：`--sparse-x-layer-boundary`（全局服务启动参数）和 `--sparse-x-vertical-select-ratio` 目前还不是按请求难度自适应调节的。简单摘要/低跳数 RAG 可以设 `-1` 吃满 10× 以上加速，复杂多跳检索与变量追踪则需要把 boundary 留到 10%–20% 层，这要求业务侧对流量类型有基本分层。

---

## 八、留给工程落地的四条判断

如果要把 SparseX 的经验带回自己的推理服务，真正可操作的判断大概是这四条：

1. **先看 workload 的复用形态和上下文长度**：如果 prompt 只是固定 system prompt + 不同问题，老老实实把原生 Prefix Cache 调好就够了；只有当重复片段超过数千 token 且频繁出现在非前缀/交错位置（长对话记忆、多文档 RAG、长输出 Multi-Agent），段级复用的收益才盖得过块拷贝和边界对齐成本。
2. **评测复用质量不要只看 PPL 或 CWE/FWE 这类聚合任务**：一定要塞进多跳变量追踪（RULER VT）或跨多轮隐含事实检索（LOCOMO / LongMemEval），否则 naive reuse 的高分很容易把严重的跨段信息丢失藏过去。
3. **不要在 Layer 0 做一刀切选词，也不要盲目依赖 KV 偏差**：当提问经常出现在复用文本之后时，KV 偏差信号会大幅后移；把选块推迟到 10%–20% 层并用天然非复用段的垂直注意力分数打分（配合曝光度归一化与 Block 级 Top-K），是质量与 TTFT 之间最稳的折中点。
4. **进主干引擎优先复用原生 Attention 后端**：比起维护一套绑定特定 GPU 架构的自定义稀疏注意力 kernel，把非连续保留段拆成虚拟子请求重写 FlashAttention metadata，维护成本低一个数量级，也更容易跟着上游 vLLM 版本演进。

---

## 参考资料

- [SparseX: Efficient Segment-Level KV Cache Sharing for Interleaved LLM Serving (arXiv:2606.01751)](https://arxiv.org/abs/2606.01751) 与开源实现 [MemTensor/SparseX](https://github.com/MemTensor/SparseX)
- [Kwon et al., PagedAttention / vLLM (SOSP 2023)](https://arxiv.org/abs/2309.06180)
- [Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [Dao et al., FlashAttention (NeurIPS 2022)](https://arxiv.org/abs/2205.14135)
- [Jiang et al., MInference 1.0 (NeurIPS 2024)](https://arxiv.org/abs/2407.02490)
- [Yao et al., CacheBlend (EuroSys 2025)](https://arxiv.org/abs/2405.16444)
- [Hu et al., EPIC (ICML 2025)](https://arxiv.org/abs/2410.15332)
- [Ye et al., KVCOMM (arXiv:2510.12872)](https://arxiv.org/abs/2510.12872)
- [Yang et al., CacheClip (arXiv:2510.10129)](https://arxiv.org/abs/2510.10129)
- [Zheng et al., SGLang / RadixAttention (NeurIPS 2024)](https://arxiv.org/abs/2312.07104)
- [Maharana et al., LOCOMO (ACL 2024)](https://arxiv.org/abs/2402.17753) / [Wu et al., LongMemEval (ICLR 2025)](https://arxiv.org/abs/2410.10813) / [Hsieh et al., RULER (COLM 2024)](https://arxiv.org/abs/2404.06654) / [Ye et al., MASLab (arXiv:2505.16988)](https://arxiv.org/abs/2505.16988)
