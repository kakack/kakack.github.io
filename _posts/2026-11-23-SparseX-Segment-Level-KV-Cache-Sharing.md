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

[SparseX](https://arxiv.org/abs/2606.01751v2)（公开代码见 [MemTensor/SparseX](https://github.com/MemTensor/SparseX)）是我们在 MemTensor 做的一项推理系统工作，目标是把 KV Cache 复用从「严格前缀」推进到「任意位置的交错片段」，同时保持**无训练、不引入辅助小模型、兼容原生 Prefix Cache 和 FlashAttention 后端**。在 8×RTX 4090、vLLM v1 0.11.0 的论文评测中，SparseX 把 Qwen3-32B 在 LOCOMO 上的 TTFT 从 9.23 s 压到 0.87 s，质量分数保持在 0.67（full recompute 为 0.68）；在更长的 LongMemEval 上，Qwen3-30B-A3B 的 TTFT 从 15.58 s 降到 2.13 s。

复盘这批实验与代码，有三处观察值得先摆在前面：第一，**只做跨位置对齐而不做跨段重算（naive reuse）在词频类任务上掉分很少，但在多查询检索（MQ-NIAH）和变量追踪（VT）上会明显坍塌**——选错评测集很容易低估上下文耦合的代价；第二，**在测试的 NIAH 布局下，KV Cache 偏差信号对 prompt 结构高度敏感**，提问放在 needle 之前还是之后，图内标注的稳定识别层会从 Layer 3 漂移到 Layer 14，而基于注意力分数的 vertical pattern 信号对布局稳定得多；第三，**在工程落地上不必另写一套自定义稀疏注意力 kernel**，把保留下来的非连续区间拆成若干「虚拟子请求」并重写 FlashAttention metadata，就能直接复用原生后端。

> **范围与口径**：本文结合 [SparseX（arXiv:2606.01751v2，2026-06-07）](https://arxiv.org/abs/2606.01751v2) 的论文实验与公开版最小复现包（对应本地副本 `SparseX/vllm-0.11.0`，基于 vLLM v1 0.11.0）的工程实现展开。公开包是从内部实验分支精简出来的最小服务与复现子集，并未打包全部模型（如 MoE、Qwen2.5、Llama3）的运行时钩子与所有逐表评测脚本；因此**本文所有代码分析、行号与限制都严格以公开包实际落盘的代码为准，不拿内部实验分支的行为替公开包背书**。文中所有原始实验数字均取自论文 v2 原文，倍数与差值为本文据表内数字推算。KV Cache 显存账本、PagedAttention 和 FlashAttention 的底层推导不在这里重讲，需要背景可先看 [《KV Cache 如何影响了 LLM Inference》](/KV-Cache-如何影响了-LLM-Inference/)、[《Inside vLLM and KV Cache》](/Inside-vLLM-and-KV-Cache/) 与 [《FlashAttention：从 IO 感知到软硬件协同流水线》](/Inside-FlashAttention/)。

---

## 一、交错复用：Prefix Cache 的盲区，以及现有方法的结构假设

原生 Prefix Cache（无论是 vLLM 的 Automatic Prefix Caching 还是 SGLang 的 RadixAttention）之所以无损，是因为复用前缀的上下文和位置与历史请求逐 token 一致。一旦进入多轮长对话后处理、RAG 多文档拼接或 Multi-Agent 协作，真实请求的结构就会变成交错序列：

$$
[\mathrm{Original}_1,\ \mathrm{Reuse}_1,\ \mathrm{Original}_2,\ \mathrm{Reuse}_2,\ \dots,\ \mathrm{Original}_k]
$$

每段 $$\mathrm{Original}_i$$ 可能是新的系统指令、角色切换说明、工具输出或用户追问，长度和语义分布都不固定。要把其中的 $$\mathrm{Reuse}_i$$ 复用起来，实际上是在解两道题：

1. **位置相位错位**：RoPE 在写入 KV Cache 时已经把绝对位置旋进了 Key 向量，片段搬到新位置后，不修正相位就会破坏相对距离。
2. **上下文耦合丢失**：自注意力让每个 token 的 KV 状态强依赖它前面的语境。把独立编码的片段直接拼进新上下文（naive reuse），片段内部能互相看见，但片段与新指令、片段与片段之间的跨段注意力缺失。

![四种 KV Cache 复用范式：从严格前缀到任意交错片段](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-1.png)

*图 1：按 SparseX 论文讨论的复用形态划分的四类范式（其中 CacheBlend 与 EPIC 的复用形态依据论文 Fig. 2 注释，对应其 2026-02-10 的 GitHub 代码）。传统 Prefix Cache 依赖首部连续一致；CacheBlend 与 EPIC 主要面向较规则的连续片段拼接；KVCOMM 对中间非复用文本有较强假设；SparseX 面向非复用段与复用段任意交错的负载，且与前缀命中共存。*

以下按 SparseX 论文讨论的交错复用负载及其复现口径，归纳过去三条非前缀复用路线各自的定位与局限（这并不否定它们在各自目标场景下的价值；注：KVCOMM 与 CacheClip 在论文中仅做定性讨论，未纳入实验对比）：

| 路线 | 代表工作 | 核心思路 | 在 SparseX 关注的交错线上负载里的主要局限 |
|---|---|---|---|
| 直接对齐 / 局部修正 | EPIC、KVCOMM | 位置无关编码与局部链接，或用在线锚点池估计跨前缀 KV 偏移 | 更适合相对规则的拼接结构或受限的非复用模板；难以充分恢复复杂跨段交互 |
| 辅助小模型挑 token | CacheClip | 用小模型末层注意力分布近似大模型，预测需要重算的关键 token | 引入第二套模型；高并发混部时大小模型切换容易产生流水线气泡、增加 batching 复杂度 |
| 早期层偏差重算 | CacheBlend | 对比第 1 层新旧 K/V 投影偏差，挑选高偏差 token 在后续层逐层重算 | 主要面向多文档连续拼接的 RAG 场景，且依赖固定早期层的 KV 偏差信号；面对任意交错与后置提问时信号易漂移 |

SparseX 沿用「选择性稀疏重算」路线，但换掉了**决策信号**和**决策时机**：不引入额外小模型，也不依赖第 1 层 KV 偏差，而是利用交错复用里天然存在的 **Sparse-Q**，在早中期边界层做一次全局选 token（在源码实现中进一步按 block 粒度选块）。

---

## 二、Delta-RoPE 对齐：复用之前先把位置相位摆正

在讨论重算哪些 token 之前，必须先把缓存的 Key 对齐到新位置。设某个连续复用片段 $$S = (x_s, \dots, x_t)$$，单层 KV Cache 维度记为 $$K^\ell(S) \in \mathbb{R}^{\lvert S\rvert \times d_k}$$、$$V^\ell(S) \in \mathbb{R}^{\lvert S\rvert \times d_v}$$（其中 $$d_k, d_v$$ 分别为 Key 和 Value 的投影维度）。假设该片段在旧请求中占据绝对位置 $$\{p, p+1, \dots, p+\lvert S\rvert-1\}$$，在新请求中搬到 $$\{p', p'+1, \dots, p'+\lvert S\rvert-1\}$$。记未加 RoPE 前的基础向量为 $$k^\ell$$、$$q^\ell$$，位置 $$m$$ 的旋转矩阵为 $$R_m$$，写入 KV Cache 的 Key 为 $$\hat{k}_m^\ell = R_m k^\ell$$。

因为 RoPE 满足正交旋转的复合性质 $$R_{n'} = R_{n' - n} R_n$$，把旧位置 $$n = p + j$$ 的 Key 迁移到新位置 $$n' = p' + j$$，不需要还原未旋转的 $$k^\ell$$，直接在缓存域乘一次增量旋转矩阵即可：

$$
\hat{k}_{p'+j}^\ell \leftarrow R_{p'-p}\,\hat{k}_{p+j}^\ell, \qquad \hat{v}_{p'+j}^\ell \leftarrow \hat{v}_{p+j}^\ell
$$

同一段内所有 token 的位移 $$\Delta = p' - p$$ 相同，Value 向量不携带 RoPE 相位可以直接拷贝。单层时间复杂度是 $$O(\lvert S\rvert \cdot d_k)$$，计算量本身很轻，主要涉及 KV 缓存数据的搬运与拷贝过程中的增量旋转（实际瓶颈归因仍需针对具体硬件做 kernel profiling 确认）。在工程实现上，把「物理块拷贝 + Key 增量旋转 + Value 拷贝」融进单个 CUDA kernel 可以避免多轮显存读写（具体实现见第六节 6.3）。

需要明确的是：**Delta-RoPE 只解决了位置对齐，没有解决跨段注意力缺失**。论文未给出 `naive reuse` 的逐行实现定义（p.18 描述为「忽略复用段与当前查询之间的上下文耦合」），按其语义对应的正是仅做位置对齐与直接复用、不做跨段稀疏重算的基线。

---

## 三、一个反直觉的探针实验：为什么不能在最早的层拿 KV 偏差做决定

选择性重算的核心问题是：复用片段动辄上万 token，到底该重算哪一小部分？

CacheBlend 的思路是拿第 1 层（或极早期固定层）的 K/V 投影与缓存 K/V 做差，偏差大的 token 就重算。这个设计隐含了一个前提：**模型在最早的层里，就已经能稳定分辨哪些 token 对当前回答重要，且这种信号对 prompt 布局不敏感**。

论文在 Qwen3-30B-A3B 上做了一组 NIAH（Needle-in-a-Haystack）逐层探针实验来检验这个前提（对应论文 pp.12–13，Fig. 5 与 Fig. 6）。实验构造了两种常见的 prompt 布局：

- **布局 1（Query Before Needle）**：`[提问：藏在草堆里的密码是什么] + [包含 Needle 的复用片段] + [Answer:]`
- **布局 2（Query After Needle）**：`[导语：阅读以下段落] + [包含 Needle 的复用片段] + [提问：藏在草堆里的密码是什么]`

在每一层分别绘制 Top-10% 的两类信号分布：**KV Cache 偏差**（Fig. 5）与 **尾部 Query（last-Q）注意力分数**（Fig. 6），并按论文图内红框标注对比两类信号在哪个层级与 Needle 区域重合。

![NIAH 逐层探针：两种选词信号的层稳定性对比](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-2.png)

*图 2：Qwen3-30B-A3B 在 NIAH 两种布局下的逐层探针对比（层号据论文 Fig. 5 与 Fig. 6 图内红框标注）。KV 偏差重合 Needle 的层级随布局从 Layer 3 漂移到 Layer 14；last-Q 垂直注意力分数在两种布局下均收敛在 Layer 6–7。下方以开源实现中的 0 起下标 `boundary` 展示三阶段分工。*

这组探针在测试布局下暴露了三个现象：

1. **KV 偏差会随布局大幅漂移**：按论文 Fig. 5 图内标注，当提问放在 Needle 之前，偏差信号在 **Layer 3** 就与 Needle 区域重合；而当提问挪到复用片段之后，偏差信号直到 **Layer 14** 才较晚与 Needle 重合。注意在因果掩码下，Needle 位置在任何层都不能直接读取后置问题；这一漂移说明 KV 偏差同时混杂了「token 自身对任务的重要性」和「prompt 拼接引发的上下文传播路径」。在测试的 NIAH 布局下，这并不支持「固定在最早一层拿 KV 偏差选词」的假设。
2. **last-Q 垂直注意力分数对布局稳定得多**：按论文 Fig. 6 图内标注，无论是提问在前还是提问在后，由尾部 Query（last-Q）发起的注意力分布都在 **Layer 6–7** 附近稳定聚焦到 Needle 上——因为尾部 Query 位于因果序列下游，可以同时聚合前置指令、复用内容与后置提问的信息。SparseX 再将这一思路从固定 last-Q 推广到交错复用中分散在 prompt 各处的 Sparse-Q。
3. **即便是注意力分数，也不是最早一层就收敛**：逐层观察热力图可以看到三个阶段——**早期层**主要识别分段、标点和局部格式，尚未对语义目标形成稳定焦点；**早中期层**开始勾勒出与问题相关的关键区域大致轮廓；**中后期层**才在轮廓内细化语义。

基于这组观察，SparseX 提出 **Full+Sparse 混合注意力**与层边界：论文 Algorithm 1 用 1 起下标 $$\ell^\star$$ 表示前 $$\ell = 1..\ell^\star$$ 层全部执行 full attention、在第 $$\ell^\star$$ 层读取 Q/K 选出 token、从 $$\ell^\star + 1$$ 层起稀疏；而在公开源码 `qwen3.py` 中，参数 `boundary` 为 0 起下标——前 `0 .. boundary-1` 层全稠密，第 `boundary` 层做完稠密 QKV 投影和打分后立即裁剪，该层自身的 Attention/MLP 就已变稀疏（两者稠密层数一致，打分用的 Q/K 差一层、边界层自身 Attention 一个稠密一个稀疏）。

经验上，边界层不是全局常数：论文 p.13 指出，小尺寸稠密模型（如 Qwen3-8B）通常设在总层数的前 15%–20%，更大模型或 MoE 模型通常接近前 10%–15%。在较简单的任务上也可以把边界往前挪甚至从第 0 层就开始稀疏计算，以换取更低延迟。

---

## 四、Sparse-Q 选块与 Overflow：论文抽象与公开源码的差异

### 4.1 论文抽象：把天然存在的非复用段当成探针

把长度为 $$T$$ 的输入分成复用位置集合 $$\mathcal{I}_{\text{reuse}}$$ 和非复用位置集合 $$\mathcal{I}_{\text{nr}} = \{1, \dots, T\} \setminus \mathcal{I}_{\text{reuse}}$$。在交错复用场景下，$$\mathcal{I}_{\text{nr}}$$ 不只是最后那句提问，而是分布在 prompt 各处的系统指令、中间衔接语、新提问，以及 vLLM 里未填满一个 block 而不被缓存的尾块。

这批 token 本来就必须算 Query。记非复用位置的 Query 矩阵为 $$Q_{\text{sq}} \triangleq Q[\mathcal{I}_{\text{nr}}] \in \mathbb{R}^{\lvert \mathcal{I}_{\text{nr}} \rvert \times d}$$，全序列 Key 矩阵为 $$K \in \mathbb{R}^{T \times d}$$（其中 $$d$$ 为注意力维度；以下沿用论文 Eq. (1)–(3) 省略 head 维度的紧凑记法）。SparseX 直接用 $$Q_{\text{sq}}$$ 对全序列 Key 算因果注意力权重 $$A_{\text{sq}} \in \mathbb{R}^{\lvert \mathcal{I}_{\text{nr}} \rvert \times T}$$：

$$
A_{\text{sq}} = \mathrm{softmax}\!\left(\frac{Q_{\text{sq}} K^\top}{\sqrt{d}} + M_{\text{causal}}[\mathcal{I}_{\text{nr}}, :]\right)
$$

对每个位置 $$j \in \{1, \dots, T\}$$ 聚合总注意力强度 $$s_j$$，再取分数最高的 $$k$$ 个位置索引组成垂直关键集合 $$\mathcal{S}_{\text{key}}$$：

$$
s_j = \sum_{i=1}^{\lvert \mathcal{I}_{\text{nr}} \rvert} A_{\text{sq}}[i, j], \qquad \mathcal{S}_{\text{key}} = \mathrm{TopK}\!\left(\{s_j\}_{j=1}^{T},\ k\right)
$$

当复用率较高时 $$\lvert \mathcal{I}_{\text{nr}} \rvert \ll T$$，打分复杂度为 $$O(\lvert \mathcal{I}_{\text{nr}} \rvert \cdot T \cdot d)$$，Top-K 为 $$O(T \log k)$$，远低于全注意力的 $$O(T^2 d)$$。

局部依赖方面，MInference 原本用 slash pattern 捕捉对角线局部注意力，但构造 slash pattern 需要对全序列做 Key 投影统计相似度，会抵消段级复用的意义。SparseX 用 **Overflow** 近似局部窗口：**对每个连续的非复用区间，向左右两端各外扩 1 个 block**（前一个复用段的最后一块 + 后一个复用段的第一块），记为 $$\mathcal{S}_{\text{ov}}$$，专门补回片段拼接边界的局部注意力。此外，论文 Algorithm 1（p.26）还定义了一个条件兜底 $$\mathcal{S}_{\text{tail}}$$：当 prompt 末尾全为复用段、尾区没有可见 Sparse-Q 时，把最后一个复用段的末尾 64 个 token 并入最终重算集合：

$$
\mathcal{R} = \mathcal{I}_{\text{nr}} \cup \mathcal{S}_{\text{key}} \cup \mathcal{S}_{\text{ov}} \cup \mathcal{S}_{\text{tail}}
$$

### 4.2 落到公开源码时，比论文公式多了四处修补与两处差异

翻开公开源码包里的 `vllm/model_executor/models/sparse_q_vertical_selector.py` 和 `qwen3.py`，实际实现并不是把 Eq. (1)–(3) 和 Algorithm 1 逐字照搬，而是多了四处工程修补，并且**探针集合（`judgement_mask`）与最终重算集合（`definitive_mask`）的语义边界和论文略有不同**：

![边界层选块流水线：探针集合与最终重算集合](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-3.png)

*图 3：`sparse_q_vertical_selector.py` 与 `qwen3.py` 的实际选块流程。图中把探针集合（`judgement_mask`）与最终重算集合（`definitive_mask`）分开：尾部补入的缓存 token 先参与打分并受短 run 过滤约束，不自动进入最终重算集。*

1. **探针清洗的精确顺序与语义差异（`build_minference_judgement_mask`）**：
   - 先剥离原生前缀命中区（`mask == -1`），把剩余有效非前缀段中 `mask == 1` 的位置初始化为探针；
   - 丢弃**整个非前缀段长度**的前 25%（`front_drop_ratio=0.25`，按 `block_size` 对齐；源码与论文均未注释该参数，推测是为了减少早段指令带来的噪声）；
   - **无条件**把有效非前缀段末尾最多 64 个 token 在 `judgement_mask` 中置 1（不是仅在「末尾全为复用」时触发）；
   - 最后过滤掉长度小于 `min_judgement_run_len = 32` 的碎片探针段。
   - 关键差异在于：`qwen3.py` 构造最终重算集 `definitive_mask` 时，只合并了原始 `mask` 的 Overflow 结果（`apply_overflow_to_sparse_mask`）与 `selected_topk_full == 1`，**并没有把 `judgement_mask` 里补入的末尾 64 个缓存位置自动并入最终重算集**。这一步向探针集合补入尾部位置；最终是否保留仍受随后的短 run 过滤影响（例如去前缀后有效长度小于 32 时仍会被清零），也不等价于论文 Algorithm 1 第 16–17 步把 $$\mathcal{S}_{\text{tail}}$$ 直接并入最终重算集 $$\mathcal{R}$$。
2. **因果曝光度归一化（`estimate_vertical_key_scores`）**：在因果掩码下，靠前的 Key 能被更多靠后的探针 Query 看到。如果直接跨 query 求和，前部无关 token 会天然偏高。源码用反向 `cumsum` 算出每个位置可见的 judgement query 数量 `exposure`，再除以 `exposure.clamp_min(1.0)`，拉平前后位置的打分基线。
3. **TP 下的跨头聚合与分块计算**：源码按 `q_chunk_size = 64` 分块算 `einsum("hcd,hld->cl", q_chunk, kh)`（GQA 先做 `repeat_interleave`），当 `tp_world_size > 1` 时立刻对 logits 做 `tensor_model_parallel_all_reduce`，再按 `(total_num_q_heads * head_dim) ** -0.5` 缩放并做 softmax。这保证多卡张量并行下各 rank 选出的块完全一致。
4. **Block 级 Top-K 与参数默认值**：`select_top_blocks_from_scores` 按 `block_size` 对候选 token 分数求和，排除掉已含 judgement 的块，再按 `--sparse-x-vertical-select-ratio` 整块选出 Top-K。需要特别留意：`vllm/config/model.py` 里 `sparse_x_layer_boundary` 的代码默认值是 `-1`，`sparse_x_vertical_select_ratio` 的代码默认值是 **`0.0`**（不传参数启动不会选出任何垂直块）；README 里给出的 `0.1` 是显式传入的推荐起始值，不是代码默认值。

另外，客户端 `sparsex_kwargs` 里还有 `recompute_ratio`（0.0–0.2）和 `max_recompute_tokens` 两个入口参数。它在 Entrypoint 的 `_update_prefill_borders` 中按**最外层**标记区间计算块对齐的前置偏移（不逐个递归处理嵌套子段），把复用段开头一小截直接划回非复用区重算（例如 `example_lme.py` 里设为 `0.1` 和 `64`），与边界层动态选块是两套独立旋钮。

---

## 五、实验洞察：收益从哪来、什么任务会掉分、异常数字怎么看

论文全部实验跑在一台 **8×NVIDIA GeForce RTX 4090** 服务器上，引擎为 **vLLM v1 0.11.0**。每条样本走两阶段：Phase 1 发送建缓存请求把可复用片段写进块池，Phase 2 把片段与新指令、新提问交错重组后发送正式请求，测量输出质量与 TTFT。需要 LLM-as-a-judge 的任务（LOCOMO、LongMemEval 及部分 RULER 子任务）统一用 **GPT-5.1** 裁判。基准中的 `full recompute` 对应原生 Prefix Cache 在非前缀交错场景下无法命中时的全量 prefill 行为。

> **论文配置与公开包开关的对应边界**：下文表格严格保留论文的方法命名 `SparseX (w/o hybrid)` 与 `SparseX (w/ hybrid)`。公开包 `README.md` 把 `--sparse-x-layer-boundary -1` 描述为关闭 hybrid 选块、走最快复用路径；但从公开包源码看，`boundary == -1` 走的是仅计算原始 `mask == 1` 的静态稀疏路径，不执行动态垂直选块与 Overflow（当 `recompute_ratio=0` 时行为结构上接近 naive reuse）。公开包是精简后的最小复现子集，因此不应把公开包的 `boundary == -1` 直接等同于下表中带 Sparse-Q 选词与 Overflow 的 `w/o hybrid` 成绩。

### 5.1 多轮长对话（LOCOMO & LongMemEval）：Hybrid 的质量收益与延迟代价

先看多轮长对话结果（论文 p.19 Table 1；Qwen3-32B 因 LongMemEval 样本超出上下文窗口未评测）：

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

![多轮长对话（Table 1）质量与对数 TTFT 的 Pareto 权衡](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-4.png)

*图 4：多轮长对话（Table 1）三组实验的 Score–TTFT 散点图（横轴 TTFT 采用对数刻度，越靠左上角代表质量越高且首字延迟越低）。*

把三组结果完整摊开看，质量与延迟的权衡是双向的：

- **低重算路线速度最快，但质量回落明显**：`naive reuse` 和 `EPIC` 在全部三组测试中都比 `SparseX (w/ hybrid)` 更快，EPIC 在其中两组（Qwen3-32B LOCOMO `0.59 s vs. 0.66 s`、30B-A3B LongMemEval `1.09 s vs. 1.15 s`）也略快于 `w/o hybrid`。但代价清晰：`naive reuse` 在 Qwen3-32B LOCOMO 上掉 14 个百分点（0.68 → 0.54），在 30B-A3B LOCOMO 上掉 18 个百分点（0.62 → 0.44），EPIC 同样只拉回 1–4 个百分点。
- **`w/o hybrid` 与 CacheBlend 各有胜负**：在 Qwen3-32B LOCOMO（`0.64 / 0.66 s` vs. `0.60 / 1.32 s`）和 30B-A3B LongMemEval（`0.56 / 1.15 s` vs. `0.50 / 2.48 s`）上，`SparseX (w/o hybrid)` 分更高且更低延迟；但在 30B-A3B LOCOMO 上，CacheBlend 的分数（`0.59`）高于 `SparseX (w/o hybrid)`（`0.57`），只是 TTFT 稍慢（`0.73 s vs. 0.56 s`）。
- **打开 Hybrid 后质量稳定贴近全量重算，但延迟增量取决于上下文长度**：在 LOCOMO 上，Hybrid 增加的绝对延迟很小（32B `+0.21 s`、30B-A3B `+0.11 s`），相对 full recompute 仍有 **10.6×** 和 **10.9×** TTFT 压缩；但在更长的 LongMemEval 上，由于边界层之前要跑稠密计算，Hybrid 把 TTFT 从 `1.15 s` 拉到 `2.13 s`（1.85×，已经接近 CacheBlend 的 `2.48 s`），相对 full recompute 则是 **7.3×** 压缩。
- **对「高于 full recompute」保持克制**：LongMemEval 上 `SparseX (w/ hybrid)` 拿到 0.60、高于 full recompute 的 0.56；但注意这一列所有方法都挤在 0.50–0.60 之间，CacheBlend（0.50）甚至低于 naive reuse（0.51），区分度本身有限（后面 RULER 里也有个别格子略超 full，如 Qwen3-32B 均值 0.98 对 0.97、CWE 0.99 对 0.97、Qwen3-8B FWE 0.89 对 0.87）。长上下文里稀疏重算客观上可能存在弱去噪效应，但也混有 LLM-as-a-judge 方差；工程上只应把它当作「接近全量重算的近似加速」。

### 5.2 RULER 16K 拆解：哪些任务会「掩盖」复用错误，哪些任务一测就现形

RULER 的 4 个 16K 子任务（每段约 4K tokens，论文 p.20 Table 2）把不同任务对跨段注意力的敏感度拆得非常清楚：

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

![RULER 16K 变量追踪（VT，Table 2）三模型准确率对比](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-5.png)

*图 5：RULER 16K 变量追踪（VT）子任务三模型准确率对比（图下附四任务均值；其中 Qwen3-32B 均值 0.98 略高于 full recompute 的 0.97，主要来自 CWE 0.99 对 0.97 的微幅波动）。*

把四个子任务并排看，能得到一条直接可用的评测教训：

1. **CWE / FWE 容易掩盖跨段退化**：在常用词提取（CWE）和高频词提取（FWE）上，`naive reuse` 与 full recompute 的差距只有 2–7 个百分点（CWE 差 2–3 个百分点，FWE 在 32B/8B/30B-A3B 上分别差 4、5、7 个百分点；其中 30B-A3B 的 FWE 上 `SparseX w/ hybrid` 为 0.83，也未完全追平 full 的 0.86）。一个可能的解释是，词频统计更接近各段独立计数后再汇总，对跨段链式依赖相对不敏感。
2. **VT（Variable Tracking）才是真正的试金石**：变量追踪要求模型沿着跨越多段 4K 文本的赋值链（`VAR_1 = xxx` → `VAR_2 = VAR_1` → `VAR_4 = VAR_3`）做多跳追踪，任何一跳断掉都会出错。于是 `naive reuse` 在三个模型上跌到 **0.33 / 0.37 / 0.45**，EPIC 只有 **0.49 / 0.45 / 0.48**，CacheBlend 拉回到 **0.65 / 0.54 / 0.66**。
3. **方法间递进趋势与探针观察一致，但不能拆解为单变量因果消融**：在 VT 上，`SparseX (w/o hybrid)` 相对 CacheBlend 领先 15–25 个百分点（**0.80 / 0.79 / 0.84**）；加入 `hybrid` 后进一步提升 14–18 个百分点，达到 **0.94 / 0.97 / 1.00**（同时三个模型的 MQ-NIAH 全部达到 **1.00**）。这个趋势与第三节的逐层探针互相印证；不过由于论文没有对 exposure 归一化、Overflow、选块粒度与入口重算做逐项受控消融，这里的提升应理解为**整套配置的组合效果**，不宜把全部增益单归因到某一个子模块。

### 5.3 Multi-Agent 工作流（MASLab：AutoGen & MAD）：完整全表与基线落差观察

第三个场景是 MASLab 平台上的 AutoGen（上下文通常不超过 6K tokens）和 Multi-Agent Debate（MAD，通常不超过 8K tokens），把上游多个 Agent 生成的解题过程或正反方论点作为复用段，交错插入裁判/汇总 Agent 的提示词中，覆盖数学、科学、通用知识与医疗共 8 个任务、3 个模型（2 个模型家族：Qwen2.5 与 Llama3，论文 p.21 Table 3 完整结果如下）：

| 模型 | 任务 | AutoGen Vanilla | AutoGen SparseX (w/o hybrid) | AutoGen SparseX (w/ hybrid) | MAD Vanilla | MAD SparseX (w/o hybrid) | MAD SparseX (w/ hybrid) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | GSM-Hard | 54.20 | 50.60 | 53.00 | 58.60 | 56.00 | 54.20 |
| Qwen2.5-7B-Instruct | MATH | 75.60 | 74.60 | 73.00 | 76.16 | 75.80 | 75.40 |
| Qwen2.5-7B-Instruct | GPQA | 30.36 | 28.12 | 29.02 | 25.00 | 30.13 | 25.67 |
| Qwen2.5-7B-Instruct | AQUA-RAT | 73.62 | 70.08 | 74.41 | 79.13 | 80.31 | 75.59 |
| Qwen2.5-7B-Instruct | MMLU-Pro | 55.20 | 53.00 | 52.80 | 42.20 | 46.20 | 50.00 |
| Qwen2.5-7B-Instruct | SciBench | 20.24 | 21.04 | 18.44 | 21.04 | 20.84 | 20.24 |
| Qwen2.5-7B-Instruct | MedQA | 57.40 | 57.60 | 57.60 | 33.20 | 46.40 | 53.20 |
| Qwen2.5-7B-Instruct | MedMCQA | 55.00 | 51.60 | 53.60 | 45.60 | 52.00 | 52.40 |
| Qwen2.5-72B-Instruct | GSM-Hard | 65.00 | 65.80 | 64.40 | 62.40 | 63.60 | 62.40 |
| Qwen2.5-72B-Instruct | MATH | 82.00 | 79.80 | 79.20 | 83.00 | 83.80 | 82.40 |
| Qwen2.5-72B-Instruct | GPQA | 43.08 | 45.54 | 42.86 | 47.32 | 42.41 | 44.42 |
| Qwen2.5-72B-Instruct | AQUA-RAT | 77.56 | 80.31 | 78.35 | 79.53 | 79.53 | 79.92 |
| Qwen2.5-72B-Instruct | MMLU-Pro | 69.40 | 68.40 | 71.20 | 65.80 | 67.60 | 68.40 |
| Qwen2.5-72B-Instruct | SciBench | 25.05 | 26.05 | 26.05 | 27.25 | 26.85 | 27.45 |
| Qwen2.5-72B-Instruct | MedQA | 78.40 | 77.80 | 79.80 | 78.40 | 75.80 | 78.20 |
| Qwen2.5-72B-Instruct | MedMCQA | 70.20 | 68.00 | 68.40 | 66.40 | 67.60 | 64.20 |
| Llama3-8B-Instruct | GSM-Hard | 14.60 | 12.00 | 25.60 | 22.60 | 29.40 | 28.00 |
| Llama3-8B-Instruct | MATH | 16.80 | 15.60 | 35.80 | 33.80 | 38.40 | 37.20 |
| Llama3-8B-Instruct | GPQA | 13.62 | 10.49 | 23.66 | 24.11 | 23.44 | 24.78 |
| Llama3-8B-Instruct | AQUA-RAT | 48.82 | 51.18 | 50.00 | 46.85 | 58.66 | 59.45 |
| Llama3-8B-Instruct | MMLU-Pro | 28.60 | 33.40 | 30.20 | 27.80 | 31.40 | 31.80 |
| Llama3-8B-Instruct | SciBench | 6.01 | 4.21 | 8.62 | 11.02 | 11.22 | 11.22 |
| Llama3-8B-Instruct | MedQA | 43.60 | 52.40 | 56.40 | 23.20 | 40.40 | 41.80 |
| Llama3-8B-Instruct | MedMCQA | 41.60 | 47.20 | 45.80 | 25.80 | 36.40 | 34.80 |

把三个模型全部摆出来，画面比单看 72B 复杂得多：

1. **大模型最稳，小模型分化剧烈**：`Qwen2.5-72B` 的 32 个 SparseX 对比格里有 31 格与 Vanilla 相差不超过 3 个百分点（唯一例外是 MAD GPQA `w/o hybrid` 下降 4.91 个百分点，MATH 在 AutoGen 降 2.20 / 2.80、在 MAD 升 0.80 / 降 0.60）。相比之下，`Qwen2.5-7B` 有 **19/32 格低于 Vanilla**（其中 5 格下降超过 3 分，最大为 MAD GSM-Hard `w/ hybrid` 的 −4.40），但同时又有 6 格上升超过 5 分且全部集中在 MAD；`Llama3-8B` 则是 **27/32 格高于 Vanilla**（14 格上升超过 5 分），全表 96 个 SparseX 对比格里共有 **11 格上升超过 10 分**。
2. **基线落差与内部不对称是读懂这些跳变的关键线索**：`Llama3-8B` 在 MAD 下的 Vanilla 基线在 MedQA（`23.20`）和 MedMCQA（`25.80`）上几乎贴近四选一随机水平，而同一模型在 AutoGen 下的 Vanilla 是 `43.60` 和 `41.60`；`Qwen2.5-7B` 的 MedQA 同样存在 MAD Vanilla（`33.20`）远低于 AutoGen（`57.40`）的巨大落差。此外，`Llama3-8B` 在 AutoGen 的 GSM-Hard 和 MATH 上出现 `w/o hybrid` 下降（14.60 → 12.00、16.80 → 15.60）而 `w/ hybrid` 大幅跳升（25.60、35.80）的不对称。这些数字说明，表内的大幅「涨分」至少部分叠加了 Vanilla 基线在弱模型多轮辩论下异常偏低、以及复用/重算改变生成分布或评测方差的因素，不能当成「稀疏重算提升推理能力」的证据。
3. **缺少时延与公开包覆盖边界**：Table 3 没有报告 Multi-Agent 场景的 TTFT 或端到端吞吐，由于上下文通常不超过 6K–8K tokens，不能直接把 Table 1 长上下文对话的 7×–10× TTFT 压缩外推到这里。另外（见第七节第 3 项），Table 3 的这三个模型在当前公开源码包里都尚未接入运行时边界钩子。

---

## 六、回到系统：SparseX 对 vLLM v1 做了哪些侵入式改造

SparseX-vLLM 基于 **vLLM v1 0.11.0** 接入，改动分布在二十多个文件里。核心取舍是：**尽量不改 PagedAttention 和 FlashAttention kernel，把段级复用的复杂性消化在元数据、调度与一次融合拷贝核里**。

![SparseX-vLLM v1 端到端数据流改造](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-6.png)

*图 6：SparseX-vLLM v1 从请求入口到模型前向的五步改造数据流。块池、调度器、Worker 融合核与模型前向均挂载在 vLLM v1 原有主干路径上。*

### 6.1 Entrypoint：嵌套标记展开与 Block 边界 Padding

在 `vllm/entrypoints/openai/serving_sparsex*.py` 与 `serving_engine.py` 中，客户端通过 `use_sparsex=True` 和 `<|reuse_start|>` / `<|reuse_end|>` 包裹可复用的 JSON 消息列表（支持嵌套）。Entrypoint 先按当前模型的 chat template 展开内部消息、剥离可能被模板自动补上的默认 system prompt 并对齐 thinking 尾缀；随后在每个复用边界插入 `pad_token_id`（优先取 `eos_token_id`），把片段对齐到 `block_size` 的整数倍，并同步重映射所有复用边界索引。此外，一旦模块级全局变量 `_IM_END` 被初始化（当前源码只在某个 sparsex 请求携带 `chat_template_kwargs.enable_thinking=False` 时触发初始化），消息结束位置（`im_end_token_after_idx`）也会一并加入 padding 点。PagedAttention 的哈希与管理以 `block_size` 为单位，不做边界对齐，非前缀片段就会错位半个块而整段 miss。

### 6.2 BlockPool 与 KV Cache Manager：双哈希表、虚拟块与冻结池

为了保留原生 Prefix Cache，`block_pool.py` 同时维护两张哈希索引表：

- `cached_block_hash_to_block`：vLLM 原生的链式前缀哈希表，请求首部的非复用前缀继续走这里；
- `virtual_cached_block_hash_to_block`：SparseX 新增的虚拟块索引表。写入时在 `hash_block_tokens` 中把 `parent_block_hash` 设为 `None`，只对当前块内的 `token_ids` 与命名空间 `extra_keys` 做哈希：

$$
h_{\text{virt}} = H(B,\ e)
$$

**Virtual Block** 不占额外 GPU 显存，只是在 `KVCacheBlock` 上记录了 `start_token_position`（旧位置）和 `virtual_block_hash`。当同一虚拟哈希对应多个物理块时，`get_one_virtual_block` 返回最后插入的一个。`extra_keys` 用于隔离不同业务、用户或知识库的 **namespace**；而在同一个 namespace 内，由于虚拟哈希不包含前缀上下文链，不同前文导致的 KV 状态差异仍依赖后续稀疏重算做近似修正。

对于 RAG 知识库等需要长驻的块，`block_pool.py` 增加了逻辑冻结列表 `frozen_blocks_list`（与普通块共享同一物理显存池）：当请求携带 `save_to_blockpool="frozen"` 结束时，Scheduler 把它的 prompt 块标记为 `is_frozen = True` 并写入虚拟哈希表；之后即便 `ref_cnt` 降到 0，`free_blocks()` 也不会把它们放回 `free_block_queue`，避免在低频访问间隙被回收。

### 6.3 Worker：单 Kernel 融合「块拷贝 + Delta-RoPE」

在 `kv_cache_manager.py` 命中虚拟块后，Scheduler 为当前请求分配等量的**新物理块**作为载体（不原地修改旧块，避免破坏其他共享请求或后续前缀命中）。在 `EngineCore.step()` 内部完成调度之后、调用 `execute_model` 之前，通过 `collective_rpc("sparsex_call_rope_realign", ...)` 把本步所有命中请求打包送进 `csrc/sparsex/rope_realign_kernels.cu`。

`fuse_copy_delta_rope_kernel` 的网格组织为 `grid(num_layers, num_pairs, block_size)`，一次 launch 处理 batch 内所有请求、所有层、所有命中块：根据 `cos_old/sin_old` 和 `cos_new/sin_new` 用三角恒等式现场计算增量旋转 `cD = cn*co + sn*so`、`sD = sn*co - cn*so`，读旧 Key、旋完写入新物理块（支持 NeoX / 非 NeoX 布局，也支持 `rot_dim < head_size` 的尾部直拷），同时顺手把 Value 向量拷过去。拷贝完成后，这些新块沿用原生 KV 块的数据布局、寻址方式与生命周期，可直接填入 `block_table` 交由原生 attention 后端消费；其 KV 数值仍是位置对齐后的近似复用状态。

### 6.4 按连续区间构造虚拟子请求，复用原生 FlashAttention

拿到 Delta-RoPE 对齐后的 KV 块，关键问题在于：**如何在不重写 FlashAttention CUDA kernel 的前提下，只对非连续的保留 token 做前向计算，同时让每个保留 token 都能看见自己位置之前全部（包含缓存块）的 KV？**

SparseX 的做法是把一条带有非连续保留区间的请求，按连续区间 `[s, e)` 拆成多条共享同一行 `block_table` 的**虚拟子请求**：

- `q_len = e - s`（只算这一小段连续 Query）；
- `seq_len = e`（因果注意力读取从 0 到 `e - 1` 的全部 KV，涵盖前面已拷贝并对齐好的缓存块）；
- `slot_mapping` 只覆盖保留 token 自己的写入槽位，跳过缓存块。

在公开源码包里，这套机制分成了**两条执行路径**，由 `--sparse-x-layer-boundary` 切换：

![两条执行路径对照：静态直接稀疏复用 vs. 边界层动态剪枝](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-7.png)

*图 7：公开源码包 `SparseX/vllm-0.11.0` 中两条执行路径的对照。注意路径 B 在边界层（0 起下标 `boundary`）本身仍做稠密 QKV 投影与打分，裁剪生效于该层的 Attention/MLP 及后续所有层。*

- **路径 A：直接稀疏复用路径（`boundary == -1`）**：在 `gpu_model_runner.py` 的 `_sparse_q_build_virtual_view` 中直接生效。只把原始 `mask == 1` 的非复用 token 拆成虚拟子请求喂进模型，从 Layer 0 起即跳过全部复用段的计算，**不执行动态垂直选块和 Overflow**。
- **路径 B：边界层动态混合路径（`boundary >= 0`）**：`_prepare_inputs` 先把 Sparse-Q 请求展开为全部非前缀 token（`prompt_len - prefix_cached_len`）。前 `0 .. boundary-1` 层执行完整稠密计算；进入 `qwen3.py` 的边界层（`layer_idx == boundary`）时，先完成该层全部活跃位置的 `qkv_proj`、QK-Norm 和 RoPE，再执行 `get_topk_token_indicies` 选块，并调用 `_apply_runtime_sparse_metadata` **原地重写本层及后续所有层的 `query_start_loc`、`seq_lens`、`block_table`、`slot_mapping`**，同步对 `q, k, v` 和 `residual` 做 `index_select` 裁剪，记录 `_runtime_sparse_q_logits_indices` 供末层取回每个真实请求的最后一位 logits。这样一来，**从边界层自身的 Attention、`o_proj` 和 MLP 开始就已经只算稀疏 token**，到 `boundary + 1` 及之后所有层则连 `qkv_proj` 一并缩减。

---

## 七、公开源码包的真实边界与已知限制

对照上述公开源码包，论文的系统蓝图和精简版公开代码的实际覆盖之间有几条硬边界，打算拿这套代码做二次开发或线上验证前必须先看清：

1. **命中后的物理块拷贝开销与同步点**：Virtual Block 不占额外显存，但命中后需要为当前请求分配等量新物理块并做全层 Delta-RoPE 拷贝；高并发命中同一份长文档时，物理块瞬时占用会按并发数放大，且 `sparsex_call_rope_realign` 末尾当前包含一次 `torch.cuda.synchronize`。另外，每个复用段内部只取从段首开始的连续命中，遇到第一个未命中块即停止（`single_type_kv_cache_manager.py:295–303`）。
2. **显式标记与 Padding 侵入性**：客户端必须把可复用消息序列化为 JSON 并用 `<|reuse_start|>` / `<|reuse_end|>` 显式包裹，只有经模板渲染、padding 与边界调整后形成、且与缓存内容一致的完整块才能命中；复用边界（以及 `_IM_END` 初始化后的消息结束位置）插入的 pad token 会略微拉长有效序列长度。
3. **模型覆盖、Attention 后端、KV dtype 与执行模式限定**：
   - **模型覆盖**：边界层运行时剪枝钩子在公开包里**只接进了 `qwen3.py`**（覆盖 Qwen3-8B、Qwen3-32B），`qwen3_moe.py`、`qwen2.py` 与 `llama.py` 均未接入。对照论文评测的 6 个模型，有 4 个（Qwen3-30B-A3B、Qwen2.5-7B、Qwen2.5-72B、Llama3-8B）在当前公开包中无边界钩子——这意味着 Table 3 全部 `w/ hybrid` 列、Table 1/2 中 Qwen3-30B-A3B 的 `w/ hybrid` 行（含开篇引用的 LongMemEval `15.58 s → 2.13 s` 与 `example_lme.py` 所指模型）无法靠当前公开包直接复现。按代码路径推断，对无钩子模型强设 `boundary >= 0` 时，`gpu_model_runner.py` 会将非前缀 token 展开为稠密输入，而 `logits_indices` 仍按稀疏长度切片且缺少钩子回写 `_runtime_sparse_q_logits_indices`，可能引发采样位置错位（静态推断，未实测）；
   - **Attention 后端与特性**：论文在多处称同时兼容 FlashAttention 与 FlashInfer，但公开包的两条路径实际都只支持 FlashAttention——路径 A 只匹配 `FlashAttentionMetadataBuilder`（`gpu_model_runner.py:1658`），路径 B 要求的 `query_start_loc` / `block_table` / `max_query_len` 字段在 FlashInferMetadata 中不存在（按代码路径推断会抛 `RuntimeError`）且关闭 `use_cascade`；两条路径均明确断言**不兼容 DBO**（`gpu_model_runner.py:1635–1640`）；路径 B 把非前缀 token 全部展开为稠密计算时受限于 `total_num_scheduled_tokens <= max_num_batched_tokens`；
   - **KV dtype**：融合 Delta-RoPE kernel 只接受 `FP32 / FP16 / BF16`（`rope_realign_binding.cpp:12–16`），不支持 FP8 KV Cache；
   - **Batch-Queue 执行路径**：普通 `EngineCore.step()` 接入了 `sparsex_call_rope_realign` RPC，但 `step_with_batch_queue()` 路径（`engine/core.py:373–376`）没有对应调用，启用 batch queue 时不能视为完整接入。
4. **几处静态可见的接口与并发风险**（以下均基于静态源码核对，未上机实测）：
   - **多请求混批的 `delta` 生命周期风险**：`scheduler.py` 在 waiting 调度循环（L457）中更新局部变量 `delta`，随后构造全部 `scheduled_new_reqs` 输出时（L663–665）统一传入同一个 `delta`（影响 `output.py:73–74` 计算 `-1` 前缀掩码长度）。同一调度步内若混入多个虚拟命中长度不同的新请求，后处理请求的 `delta` 可能串到前面请求上；
   - **虚拟命中源块未 `touch`**：按代码路径推断，当前仅对前缀命中块调用 `block_pool.touch()`（`kv_cache_manager.py:417`），normal 池中 `ref_cnt=0` 的虚拟命中源块仍留在 free queue，显存紧张时在查找与拷贝之间存在被重新分配的静态风险；
   - **`prompt_logprobs` 与关闭缓存分支**：`kv_cache_manager.py:241–245` 在 `prompt_logprobs is not None` 或 `enable_caching=False` 时返回 2 元组，而 `scheduler.py:457` 固定解包 3 元组，在该路径会触发解包错误；
   - **未传 `chat_template_kwargs` 的首个请求**：`serving_engine.py:1094` 对默认值为 `None` 的 `chat_template_kwargs` 直接调用 `.get()`，不传该字段的首个 sparsex 请求存在 `AttributeError` 风险；
   - **Guided Decoding**：`scheduler.py:189–223` 的 `_maybe_enqueue_hidden_prefill` 保留了一处拒绝 guided decoding 的旧辅助逻辑，但当前调用链未发现调用点，不能据此确认兼容性或实际报错行为。
5. **Frozen Block Pool 的接口与淘汰现状**：论文 §4.1 提到支持实时增删条目的专用 API 以及 KV Cache 利用率超 90% 时自动淘汰**最少引用（least-referenced）**冻结块的策略；公开包中尚未实现独立 HTTP 端点、按条目删除和水位自动淘汰，仅支持通过 `save_to_blockpool="frozen"` 冻结保存以及通过哨兵 key `"DELETE ALL FROZEN BLOCKS"` 触发 `delete_all_frozen_blocks()`。且该函数只是**全量解除冻结、把零引用块放回 `free_block_queue` 恢复可回收资格**，不同步清除虚拟哈希索引，并非立即令所有缓存条目失效。
6. **参数仍需按负载手动档位化**：`--sparse-x-layer-boundary`（默认 `-1`）和 `--sparse-x-vertical-select-ratio`（默认 `0.0`，README 推荐起点 `0.1`）目前是服务级启动参数。对延迟更敏感或检索跳数较低的任务可以尝试更低 boundary，复杂多跳检索与变量追踪则需要把 boundary 留到 10%–20% 层，具体收益与质量折中需按线上负载实测。

---

## 八、落地前的三项检查清单

如果想把段级 KV Cache 复用引入自己的推理服务，建议先过这三道检查，而不是直接套用论文数字：

1. **适用负载检查**：先统计线上请求的复用形态与有效长度。固定 system prompt 的场景优先把原生 Prefix Cache 调满；只有当非前缀/交错复用占比高、且实测命中片段长度跨过「块拷贝 + Delta-RoPE」开销的盈亏平衡点时，再引入段级复用。
2. **必测指标检查**：上线评测不能只看 PPL 或 CWE/FWE 这类聚合型词频任务，必须纳入跨段多跳任务（如 RULER VT、LOCOMO / LongMemEval）来守住跨段注意力下限，并同时分阶段实测端到端 TTFT、解码吞吐与并发显存峰值。
3. **基于公开源码包的工程接入条件**：通过虚拟子请求重写 metadata 复用原生 FlashAttention 后端可以减少维护自定义 attention kernel 的工作量，但基于上述公开源码包做生产化前，需要先补齐目标模型（如 `qwen3_moe.py`、`qwen2.py`、`llama.py`）的运行时边界钩子、`delta` 每请求独立存储、虚拟命中源块引用保护、`get_computed_blocks` 返回值对齐、`step_with_batch_queue` 对接以及 Frozen Pool 的按条目管理与水位淘汰机制。

---

## 参考资料

- [SparseX: Efficient Segment-Level KV Cache Sharing for Interleaved LLM Serving (arXiv:2606.01751v2)](https://arxiv.org/abs/2606.01751v2) 与公开代码仓库 [MemTensor/SparseX](https://github.com/MemTensor/SparseX)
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
