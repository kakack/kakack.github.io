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

[SparseX](https://arxiv.org/abs/2606.01751v2)（开源代码见 [MemTensor/SparseX](https://github.com/MemTensor/SparseX)）是我们在 MemTensor 做的一项推理系统工作，目标是把 KV Cache 复用从「严格前缀」推进到「任意位置的交错片段」，同时保持**无训练、不引入辅助小模型、兼容原生 Prefix Cache 和 FlashAttention 后端**。在 8×RTX 4090、vLLM v1 0.11.0 的论文评测中，SparseX 把 Qwen3-32B 在 LOCOMO 上的 TTFT 从 9.23 s 压到 0.87 s，质量分数保持在 0.67（full recompute 为 0.68）；在更长的 LongMemEval 上，Qwen3-30B-A3B 的 TTFT 从 15.58 s 降到 2.13 s。

做完这批实验，有三处观察值得先摆在前面：第一，**只做跨位置对齐而不做跨段重算（naive reuse）在词频类任务上掉分很少，但在多跳检索和变量追踪上会明显坍塌**——选错评测集很容易低估上下文耦合的代价；第二，**在测试的 NIAH 布局下，KV Cache 偏差信号对 prompt 结构高度敏感**，提问放在 needle 之前还是之后，稳定识别层会从 Layer 3 漂移到 Layer 14，而基于注意力分数的 vertical pattern 信号对布局稳定得多；第三，**在工程落地上不必另写一套自定义稀疏注意力 kernel**，把保留下来的非连续区间拆成若干「虚拟子请求」并重写 FlashAttention metadata，就能直接复用原生后端。

> **范围与口径**：本文围绕 [SparseX（arXiv:2606.01751v2，2026-06-07）](https://arxiv.org/abs/2606.01751v2) 的实验洞察与开源代码工程实现展开。实现核对基于作者本地源码副本（目录 `SparseX/vllm-0.11.0`，基于 vLLM v1 0.11.0，核对日期 2026-12-08；未取得对应上游 commit，下文行号与实现限制仅适用于该副本）。KV Cache 显存账本、PagedAttention 和 FlashAttention 的底层推导不在这里重讲，需要背景可先看 [《KV Cache 如何影响了 LLM Inference》](/KV-Cache-如何影响了-LLM-Inference/)、[《Inside vLLM and KV Cache》](/Inside-vLLM-and-KV-Cache/) 与 [《FlashAttention：从 IO 感知到软硬件协同流水线》](/Inside-FlashAttention/)。文中所有实验数字均取自论文 v2 原文；论文方法抽象与该源码副本之间的差异及已知限制，均按源码逐项标出。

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

*图 1：按 SparseX 论文讨论的复用形态划分的四类范式。传统 Prefix Cache 依赖首部连续一致；CacheBlend 与 EPIC 主要面向较规则的连续片段拼接；KVCOMM 对中间非复用文本有较强假设；SparseX 面向非复用段与复用段任意交错的负载，且与前缀命中共存。*

以下按 SparseX 论文讨论的交错复用负载及其复现口径，归纳过去三条非前缀复用路线各自的定位与局限（这并不否定它们在各自目标场景下的价值）：

| 路线 | 代表工作 | 核心思路 | 在 SparseX 关注的交错线上负载里的主要局限 |
|---|---|---|---|
| 直接对齐 / 局部修正 | EPIC、KVCOMM | 位置无关编码与局部链接，或用在线锚点池估计跨前缀 KV 偏移 | 更适合相对规则的拼接结构或受限的非复用模板；难以充分恢复复杂跨段交互 |
| 辅助小模型挑 token | CacheClip | 用小模型末层注意力分布近似大模型，预测需要重算的关键 token | 引入第二套模型；高并发混部时大小模型切换容易产生流水线气泡、增加 batching 复杂度 |
| 早期层偏差重算 | CacheBlend | 对比第 1 层新旧 K/V 投影偏差，挑选高偏差 token 在后续层逐层重算 | 主要面向多文档连续拼接的 RAG 场景，且依赖固定早期层的 KV 偏差信号；面对任意交错与后置提问时信号易漂移 |

SparseX 沿用「选择性稀疏重算」路线，但换掉了**决策信号**和**决策时机**：不引入额外小模型，也不依赖第 1 层 KV 偏差，而是利用交错复用里天然存在的 **Sparse-Q**，在早中期边界层做一次全局选块。

---

## 二、Delta-RoPE 对齐：复用之前先把位置相位摆正

在讨论重算哪些 token 之前，必须先把缓存的 Key 对齐到新位置。设某个连续复用片段 $$S = (x_s, \dots, x_t)$$，单层 KV Cache 维度记为 $$K^\ell(S) \in \mathbb{R}^{\lvert S\rvert \times d_k}$$、$$V^\ell(S) \in \mathbb{R}^{\lvert S\rvert \times d_v}$$（其中 $$d_k, d_v$$ 分别为 Key 和 Value 的投影维度）。假设该片段在旧请求中占据绝对位置 $$\{p, p+1, \dots, p+\lvert S\rvert-1\}$$，在新请求中搬到 $$\{p', p'+1, \dots, p'+\lvert S\rvert-1\}$$。记未加 RoPE 前的基础向量为 $$k^\ell$$、$$q^\ell$$，位置 $$m$$ 的旋转矩阵为 $$R_m$$，写入 KV Cache 的 Key 为 $$\hat{k}_m^\ell = R_m k^\ell$$。

因为 RoPE 满足正交旋转的复合性质 $$R_{n'} = R_{n' - n} R_n$$，把旧位置 $$n = p + j$$ 的 Key 迁移到新位置 $$n' = p' + j$$，不需要还原未旋转的 $$k^\ell$$，直接在缓存域乘一次增量旋转矩阵即可：

$$
\hat{k}_{p'+j}^\ell \leftarrow R_{p'-p}\,\hat{k}_{p+j}^\ell, \qquad \hat{v}_{p'+j}^\ell \leftarrow \hat{v}_{p+j}^\ell
$$

同一段内所有 token 的位移 $$\Delta = p' - p$$ 相同，Value 向量不携带 RoPE 相位可以直接拷贝。单层时间复杂度是 $$O(\lvert S\rvert \cdot d_k)$$，计算量本身很轻，主要涉及 KV 缓存数据的搬运与拷贝过程中的增量旋转（实际瓶颈归因仍需针对具体硬件做 kernel profiling 确认）。在工程实现上，把「物理块拷贝 + Key 增量旋转 + Value 拷贝」融进单个 CUDA kernel 可以避免多轮显存读写（具体实现见第六节 6.3）。

需要明确的是：**Delta-RoPE 只解决了位置对齐，没有解决跨段注意力缺失**。只做 Delta-RoPE 而不做稀疏重算，就是下面所有实验里的 `naive reuse` 基线。

---

## 三、一个反直觉的探针实验：为什么不能在第 0 层拿 KV 偏差做决定

选择性重算的核心问题是：复用片段动辄上万 token，到底该重算哪一小部分？

CacheBlend 的思路是拿第 1 层（或极早期固定层）的 K/V 投影与缓存 K/V 做差，偏差大的 token 就重算。这个设计隐含了一个前提：**模型在最早的层里，就已经能稳定分辨哪些 token 对当前回答重要，且这种信号对 prompt 布局不敏感**。

论文在 Qwen3-30B-A3B 上做了一组 NIAH（Needle-in-a-Haystack）逐层探针实验来检验这个前提（对应论文 pp.12–13，Fig. 5 与 Fig. 6）。实验构造了两种常见的 prompt 布局：

- **布局 1（Query Before Needle）**：`[提问：藏在草堆里的密码是什么] + [包含 Needle 的复用片段] + [Answer:]`
- **布局 2（Query After Needle）**：`[导语：阅读以下段落] + [包含 Needle 的复用片段] + [提问：藏在草堆里的密码是什么]`

然后在每一层分别记录 Top-10% 的两类信号：**KV Cache 偏差**（Fig. 5）与 **尾部 Query（last-Q）注意力分数**（Fig. 6），观察哪一层开始把 Needle 稳定圈进 Top-10%。

![NIAH 逐层探针：两种选词信号的层稳定性对比](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-2.png)

*图 2：Qwen3-30B-A3B 在 NIAH 两种布局下的逐层探针对比（论文 Fig. 5 & Fig. 6）。KV 偏差命中 Needle 的稳定层随布局从 Layer 3 漂移到 Layer 14；last-Q 垂直注意力分数在两种布局下都收敛在 Layer 6–7。SparseX 据此将 last-Q 推广到分布式 Sparse-Q，并划分 Full+Sparse 边界层。*

这组探针在测试布局下暴露了三个现象：

1. **KV 偏差会随布局大幅漂移**：当提问放在 Needle 之前，Needle 在 **Layer 3** 就进入 Top-10% 偏差集合；而当提问挪到复用片段之后，KV 偏差直到 **Layer 14** 才较晚与 Needle 区域重合。注意在因果掩码下，Needle 位置在任何层都不能直接读取后置问题；这一漂移说明 KV 偏差同时混杂了「token 自身对任务的重要性」和「prompt 拼接引发的上下文传播路径」。在测试的 NIAH 布局下，这并不支持「固定在最早一层拿 KV 偏差选词」的假设。
2. **last-Q 垂直注意力分数对布局稳定得多**：无论是提问在前还是提问在后，由尾部 Query（last-Q）发起的注意力分布都在 **Layer 6–7** 附近稳定聚焦到 Needle 上——因为尾部 Query 位于因果序列下游，可以同时聚合前置指令、复用内容与后置提问的信息。SparseX 再将这一思路从固定 last-Q 推广到交错复用中天然分布的 Sparse-Q。
3. **即便是注意力分数，也不是第 0 层就收敛**：逐层观察热力图可以看到三个阶段——**早期层**主要识别分段、标点和局部格式，尚未对语义目标形成稳定焦点；**早中期层**开始勾勒出与问题相关的关键区域大致轮廓；**中后期层**才在轮廓内细化语义。

基于这组观察，SparseX 提出 **Full+Sparse 混合注意力**与层边界 $$\ell^\star$$：前 $$\ell^\star$$ 层跑 full attention 以获取稳定的上下文信号；在边界层做一次 Sparse-Q 选块并裁剪后续 token；边界层之后的注意力与 FFN 计算只针对保留集合执行。

经验上，$$\ell^\star$$ 随模型规模和任务变化：论文指出，小尺寸稠密模型（如 Qwen3-8B）通常设在总层数的前 15%–20%，更大模型或 MoE（如 Qwen3-30B-A3B、Qwen3-32B）通常在前 10%–15%。在较简单的任务上也可以把边界往前挪甚至从第 0 层就开始稀疏计算，以换取更低延迟。

---

## 四、Sparse-Q 选块与 Overflow：论文抽象与源码实装的差异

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

### 4.2 落到开源源码时，比论文公式多了四处修补与两处差异

翻开当前开源快照里的 `vllm/model_executor/models/sparse_q_vertical_selector.py` 和 `qwen3.py`，实际实现并不是把 Eq. (1)–(3) 和 Algorithm 1 逐字照搬，而是多了四处工程修补，并且**探针集合（`judgement_mask`）与最终重算集合（`definitive_mask`）的语义边界和论文略有不同**：

![边界层选块流水线：探针构造、曝光归一化与最终重算集合合并](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-3.png)

*图 3：`sparse_q_vertical_selector.py` 与 `qwen3.py` 的实际选块流程。左侧把探针集合（`judgement_mask`）与最终重算集合（`definitive_mask`）分开：尾部强制置 1 的 64 token 只作用于打分探针，不自动进入最终重算集。*

1. **探针清洗的精确顺序与语义差异（`build_minference_judgement_mask`）**：
   - 先剥离原生前缀命中区（`mask == -1`），把剩余有效非前缀段中 `mask == 1` 的位置初始化为探针；
   - 丢弃**整个非前缀段长度**的前 25%（按 `block_size` 对齐，注意基数是去前缀后的总区间长度，不是非复用 token 数），减少早段指令带来的噪声；
   - **无条件**把有效非前缀段末尾最多 64 个 token 在 `judgement_mask` 中置 1（不是仅在「末尾全为复用」时触发）；
   - 最后过滤掉长度小于 `min_judgement_run_len = 32` 的碎片探针段。
   - 关键差异在于：`qwen3.py` 构造最终重算集 `definitive_mask` 时，只合并了原始 `mask` 的 Overflow 结果（`apply_overflow_to_sparse_mask`）与 `selected_topk_full == 1`，**并没有把 `judgement_mask` 里强置的末尾 64 个缓存位置自动并入最终重算集**。这一步向探针集合补入尾部位置；最终是否保留仍受随后的短 run 过滤影响（例如去前缀后有效长度小于 32 时仍会被清零），也不等价于论文 Algorithm 1 第 16–17 步把 $$\mathcal{S}_{\text{tail}}$$ 直接并入最终重算集 $$\mathcal{R}$$。
2. **因果曝光度归一化（`estimate_vertical_key_scores`）**：在因果掩码下，靠前的 Key 能被更多靠后的探针 Query 看到。如果直接跨 query 求和，前部无关 token 会天然偏高。源码用反向 `cumsum` 算出每个位置可见的 judgement query 数量 `exposure`，再除以 `exposure.clamp_min(1.0)`，拉平前后位置的打分基线。
3. **TP 下的跨头聚合与分块计算**：源码按 `q_chunk_size = 64` 分块算 `einsum("hcd,hld->cl", q_chunk, kh)`（GQA 先做 `repeat_interleave`），当 `tp_world_size > 1` 时立刻对 logits 做 `tensor_model_parallel_all_reduce`，再按 `(total_num_q_heads * head_dim) ** -0.5` 缩放并做 softmax。这保证多卡张量并行下各 rank 选出的块完全一致。
4. **Block 级 Top-K 与参数默认值**：`select_top_blocks_from_scores` 按 `block_size` 对候选 token 分数求和，排除掉已含 judgement 的块，再按 `--sparse-x-vertical-select-ratio` 整块选出 Top-K。需要特别留意：`vllm/config/model.py` 里 `sparse_x_layer_boundary` 的代码默认值是 `-1`，`sparse_x_vertical_select_ratio` 的代码默认值是 **`0.0`**（不传参数启动不会选出任何垂直块）；README 里给出的 `0.1` 是显式传入的推荐起始值，不是代码默认值。

另外，客户端 `sparsex_kwargs` 里还有 `recompute_ratio`（0.0–0.2）和 `max_recompute_tokens` 两个入口参数。它在 Entrypoint 的 `_update_prefill_borders` 中按**最外层**标记区间计算块对齐的前置偏移（不逐个递归处理嵌套子段），把复用段开头一小截直接划回非复用区重算（例如 `example_lme.py` 里设为 `0.1` 和 `64`），与边界层动态选块是两套独立旋钮。

---

## 五、实验洞察：收益从哪来、什么任务会掉分、异常数字怎么看

论文全部实验跑在一台 **8×NVIDIA GeForce RTX 4090** 服务器上，引擎为 **vLLM v1 0.11.0**。每条样本走两阶段：Phase 1 发送建缓存请求把可复用片段写进块池，Phase 2 把片段与新指令、新提问交错重组后发送正式请求，测量输出质量与 TTFT。需要 LLM-as-a-judge 的任务（LOCOMO、LongMemEval 及部分 RULER 子任务）统一用 **GPT-5.1** 裁判。基准中的 `full recompute` 对应原生 Prefix Cache 在非前缀交错场景下无法命中时的全量 prefill 行为。

> **关于论文配置与开源开关的口径说明**：下文表格严格保留论文中的方法命名 `SparseX (w/o hybrid)` 与 `SparseX (w/ hybrid)`。需要提前说明的是，当前开源仓库中 `--sparse-x-layer-boundary -1` 走的是「直接跳过复用段、不执行动态 Top-K 与 Overflow」的静态稀疏路径（见第六节 6.4），与论文里带 Sparse-Q 选词和 Overflow 的 `w/o hybrid` 并非直接画等号，精确复现表内 `w/o hybrid` 成绩需要核对对应实验配置或代码版本。

### 5.1 多轮长对话（LOCOMO & LongMemEval）：Hybrid 用小延迟换回关键几分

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

![多轮长对话（Table 1）质量与 TTFT 对比](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-4.png)

*图 4：多轮长对话（Table 1）三组实验在统一秒数横轴（0–16 s）上的 TTFT 与质量对比。所有方法在图 4 和图 5 中保持完全一致的颜色映射，EPIC 与 naive reuse 独立成条。*

这组数字有三层值得关注的信息：

- **只靠 Delta-RoPE 不够**：`naive reuse` 把 Qwen3-32B 的 LOCOMO TTFT 从 9.23 s 降到 0.48 s，但分数掉了 14 个百分点（0.68 → 0.54）；Qwen3-30B-A3B 上掉了 18 个百分点（0.62 → 0.44）。EPIC 与 naive 的差距很小，说明历史对话里散落事实的跨段关联靠局部对齐难以补回。
- **不启用 Hybrid 时，该 SparseX 配置已经落在更好的质量-延迟折中上**：Qwen3-32B 上 `SparseX (w/o hybrid)` 用 0.66 s 拿到 0.64，延迟低于 CacheBlend（1.32 s）且分数更高（0.60）；LongMemEval 上 `SparseX (w/o hybrid)` 用 1.15 s 拿到 0.56，同样优于 CacheBlend（0.50 / 2.48 s）。
- **启用 Hybrid 后的边际收益很清晰**：在 Qwen3-32B LOCOMO 上，Hybrid 多花 0.21 s（0.66 s → 0.87 s）把分数拉到 0.67（相对 full recompute 仍有 **10.6×** TTFT 压缩）；在 Qwen3-30B-A3B LongMemEval 上，TTFT 从 15.58 s 降到 2.13 s（**7.3×** 压缩），LOCOMO 从 7.32 s 降到 0.67 s（**10.9×** 压缩）。至于 Qwen3-30B-A3B 在 LongMemEval 上 SparseX (w/ hybrid) 拿到 0.60、高于 full recompute 的 0.56，我的态度是**保持克制**：长上下文问答里混有大量无关历史，稀疏重算客观上可能引入弱去噪效应，但也同样存在 LLM-as-a-judge 的评分方差；工程上应把它视作「接近全量重算的近似加速」，而不是宣称稀疏重算能稳定超越全量注意力。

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

*图 5：RULER 16K 变量追踪（VT）子任务三模型准确率对比。在论文评测配置下，SparseX (w/o hybrid) 相对 CacheBlend 领先 15–25 个百分点，加入 hybrid 后进一步提升 14–18 个百分点并接近 full recompute。*

把四个子任务并排看，能得到一条直接可用的评测教训：

1. **CWE / FWE 会给人「复用没怎么掉点」的错觉**：在常用词提取（CWE）和高频词提取（FWE）上，哪怕是不做重算的 `naive reuse`，在 Qwen3-32B 上也能拿到 0.95 和 0.88，离 full recompute（0.97 / 0.92）分别只差 2 和 4 个百分点。因为词频聚合更偏向各段独立统计后汇总，对跨段链式依赖不敏感。
2. **VT（Variable Tracking）才是真正的试金石**：变量追踪要求模型沿着跨越多段 4K 文本的赋值链（`VAR_1 = xxx` → `VAR_2 = VAR_1` → `VAR_4 = VAR_3`）做多跳追踪，任何一跳断掉都会出错。于是 `naive reuse` 在三个模型上跌到 **0.33 / 0.37 / 0.45**，EPIC 只有 **0.49 / 0.45 / 0.48**，CacheBlend 拉回到 **0.65 / 0.54 / 0.66**。
3. **方法间递进趋势与探针观察一致，但不能拆解为单变量因果消融**：在 VT 上，`SparseX (w/o hybrid)` 相对 CacheBlend 领先 15–25 个百分点（**0.80 / 0.79 / 0.84**）；加入 `hybrid` 后进一步提升 14–18 个百分点，达到 **0.94 / 0.97 / 1.00**（同时三个模型的 MQ-NIAH 全部达到 **1.00**）。这个趋势与第三节的逐层探针互相印证；不过由于论文没有对 exposure 归一化、Overflow、选块粒度与入口重算做逐项受控消融，这里的提升应理解为**整套配置的组合效果**，不宜把全部增益单归因到某一个子模块。

### 5.3 Multi-Agent 工作流（MASLab：AutoGen & MAD）：泛化与异常点观察

第三个场景是 MASLab 平台上的 AutoGen（上下文通常不超过 6K tokens）和 Multi-Agent Debate（MAD，通常不超过 8K tokens），把上游多个 Agent 生成的解题过程或正反方论点作为复用段，交错插入裁判/汇总 Agent 的提示词中，覆盖数学、科学、通用知识与医疗共 8 个任务、3 个模型家族（Qwen2.5-7B-Instruct、Qwen2.5-72B-Instruct、Llama3-8B-Instruct，论文 p.21 Table 3）。

先看 `Qwen2.5-72B-Instruct` 的完整成绩：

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

在 72B 模型上，SparseX 与 Vanilla 的多数差异落在 3 个百分点以内；最大的例外是 MAD GPQA 的 `w/o hybrid` 下降了 **4.91 个百分点**（47.32 → 42.41，`w/ hybrid` 拉回到 44.42）。MATH 在 AutoGen 上分别下降 2.20 和 2.80 个百分点，在 MAD 上则是 `w/o hybrid` 上升 0.80、`w/ hybrid` 下降 0.60 个百分点。整体来看，在跨 Agent 角色切换的交错上下文里，72B 模型的主干质量没有出现系统性崩塌。

读 Table 3 时有两点边界必须说清：

1. **小模型上的大幅正向跳变目前无法归因**：在 `Llama3-8B-Instruct`（AutoGen）上，MATH 从 Vanilla 的 16.80 跳到 SparseX (w/ hybrid) 的 35.80，GSM-Hard 从 14.60 跳到 25.60；`Qwen2.5-7B-Instruct`（MAD）的 MedQA 也从 33.20 跳到 53.20。这类远超近似保真幅度的跳变，候选解释包括较弱模型在多 Agent 讨论中的干扰敏感度、复用边界 padding 与选择性重算对生成分布的影响、以及采样/格式评测方差，现有汇总表无法区分具体主因，必须通过固定种子重复采样和逐题错误分析才能下结论。
2. **Table 3 没有报告 Multi-Agent 场景的时延数据**：AutoGen 和 MAD 只评测了质量，没有给出 TTFT 或端到端吞吐；同时它们的上下文长度通常不超过 6K–8K tokens，因此不能把 Table 1 长上下文对话的 7×–10× TTFT 压缩直接外推到 Multi-Agent 工作流，实际端到端加速需要分阶段实测。

---

## 六、回到系统：SparseX 对 vLLM v1 做了哪些侵入式改造

SparseX-vLLM 基于 **vLLM v1 0.11.0** 接入，改动集中在约 20 个文件里。核心取舍是：**尽量不改 PagedAttention 和 FlashAttention kernel，把段级复用的复杂性消化在元数据、调度与一次融合拷贝核里**。

![SparseX-vLLM v1 端到端数据流改造](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-6.png)

*图 6：SparseX-vLLM v1 从请求入口到模型前向的五步改造数据流。块池、调度器、Worker 融合核与模型前向均挂载在 vLLM v1 原有主干路径上。*

### 6.1 Entrypoint：嵌套标记展开与 Block 边界 Padding

在 `vllm/entrypoints/openai/serving_sparsex*.py` 与 `serving_engine.py` 中，客户端通过 `use_sparsex=True` 和 `<|reuse_start|>` / `<|reuse_end|>` 包裹可复用的 JSON 消息列表（支持嵌套）。Entrypoint 先按当前模型的 chat template 展开内部消息、剥离可能被模板自动补上的默认 system prompt 并对齐 thinking 尾缀；随后在每个复用边界**以及消息结束位置**（`im_end_token_after_idx`）插入 `pad_token_id`（优先取 `eos_token_id`），把片段对齐到 `block_size` 的整数倍，并同步重映射所有复用边界索引。PagedAttention 的哈希与管理以 `block_size` 为单位，不做边界对齐，非前缀片段就会错位半个块而整段 miss。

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

在 `kv_cache_manager.py` 命中虚拟块后，Scheduler 为当前请求分配等量的**新物理块**作为载体（不原地修改旧块，避免破坏其他共享请求或后续前缀命中）。在 `EngineCore.step()` 调用 `execute_model` 之前，通过 `collective_rpc("sparsex_call_rope_realign", ...)` 把本步所有命中请求打包送进 `csrc/sparsex/rope_realign_kernels.cu`。

`fuse_copy_delta_rope_kernel` 的网格组织为 `grid(num_layers, num_pairs, block_size)`，一次 launch 处理 batch 内所有请求、所有层、所有命中块：根据 `cos_old/sin_old` 和 `cos_new/sin_new` 用三角恒等式现场计算增量旋转 `cD = cn*co + sn*so`、`sD = sn*co - cn*so`，读旧 Key、旋完写入新物理块（支持 NeoX / 非 NeoX 布局，也支持 `rot_dim < head_size` 的尾部直拷），同时顺手把 Value 向量拷过去。拷贝完成后，这些新块沿用原生 KV 块的数据布局、寻址方式与生命周期，可直接填入 `block_table` 交由原生 attention 后端消费；其 KV 数值仍是位置对齐后的近似复用状态。

### 6.4 按连续区间构造虚拟子请求，复用原生 FlashAttention

拿到 Delta-RoPE 对齐后的 KV 块，关键问题在于：**如何在不重写 FlashAttention CUDA kernel 的前提下，只对非连续的保留 token 做前向计算，同时让每个保留 token 都能看见自己位置之前全部（包含缓存块）的 KV？**

SparseX 的做法是把一条带有非连续保留区间的请求，按连续区间 `[s, e)` 拆成多条共享同一行 `block_table` 的**虚拟子请求**：

- `q_len = e - s`（只算这一小段连续 Query）；
- `seq_len = e`（因果注意力读取从 0 到 `e - 1` 的全部 KV，涵盖前面已拷贝并对齐好的缓存块）；
- `slot_mapping` 只覆盖保留 token 自己的写入槽位，跳过缓存块。

在当前开源快照里，这套机制分成了**两条执行路径**，由 `--sparse-x-layer-boundary` 切换：

![两条执行路径对照：静态直接稀疏复用 vs. 边界层动态剪枝](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-7.png)

*图 7：当前开源快照 `SparseX/vllm-0.11.0` 中两条执行路径的对照。注意路径 B 在边界层本身仍做稠密 QKV 投影与打分，裁剪生效于该层的 Attention/MLP 及后续所有层。*

- **路径 A：直接稀疏复用路径（`boundary == -1`）**：在 `gpu_model_runner.py` 的 `_sparse_q_build_virtual_view` 中直接生效。只把原始 `mask == 1` 的非复用 token 拆成虚拟子请求喂进模型，从 Layer 0 起即跳过全部复用段的计算，**不执行动态垂直选块和 Overflow**（这也是前文提醒不要把它和论文表中的 `w/o hybrid` 直接画等号的原因）。
- **路径 B：边界层动态混合路径（`boundary >= 0`）**：`_prepare_inputs` 先把 Sparse-Q 请求展开为全部非前缀 token（`prompt_len - prefix_cached_len`）。前 `0 .. boundary-1` 层执行完整稠密计算；进入 `qwen3.py` 的边界层（`layer_idx == boundary`）时，先完成该层全部活跃位置的 `qkv_proj`、QK-Norm 和 RoPE，再执行 `get_topk_token_indicies` 选块，并调用 `_apply_runtime_sparse_metadata` **原地重写本层及后续所有层的 `query_start_loc`、`seq_lens`、`block_table`、`slot_mapping`**，同步对 `q, k, v` 和 `residual` 做 `index_select` 裁剪，记录 `_runtime_sparse_q_logits_indices` 供末层取回每个真实请求的最后一位 logits。这样一来，**从边界层自身的 Attention、`o_proj` 和 MLP 开始就已经只算稀疏 token**，到 `boundary + 1` 及之后所有层则连 `qkv_proj` 一并缩减。

---

## 七、本地源码副本的真实边界与已知限制

对照作者本地源码副本（目录 `SparseX/vllm-0.11.0`，核对日期 2026-12-08；未取得对应上游 commit，以下行号与限制仅适用于该副本），论文的系统蓝图和实际代码的实装状态之间有几条硬边界，打算拿这套代码做二次开发或线上验证前必须先看清：

1. **命中后的物理块拷贝开销与同步点**：Virtual Block 不占额外显存，但命中后需要为当前请求分配等量新物理块并做全层 Delta-RoPE 拷贝；高并发命中同一份长文档时，物理块瞬时占用会按并发数放大，且 `sparsex_call_rope_realign` 末尾当前包含一次 `torch.cuda.synchronize`。
2. **显式标记与 Padding 侵入性**：客户端必须把可复用消息序列化为 JSON 并用 `<|reuse_start|>` / `<|reuse_end|>` 显式包裹，只有经模板渲染、padding 与边界调整后形成、且与缓存内容一致的完整块才能命中；复用边界与消息结束位置插入的 pad token 会略微拉长有效序列长度。
3. **模型、KV dtype 与执行模式限定**：
   - **模型覆盖**：边界层运行时剪枝 hook 当前只接进了 `qwen3.py`，同目录的 `qwen3_moe.py` 尚未接入；
   - **Attention 后端与特性**：路径 A 的虚拟 metadata 分支专门匹配 `FlashAttentionMetadataBuilder`（`gpu_model_runner.py:1658`），运行时路径要求 FlashAttention 风格 metadata 并关闭 `use_cascade`；两条 Sparse-Q 路径均明确断言**不兼容 DBO**（dual-batch overlap，`gpu_model_runner.py:1635–1640`）；路径 B 展开稠密前缀时受限于 `total_num_scheduled_tokens <= max_num_batched_tokens`；
   - **KV dtype**：融合 Delta-RoPE kernel 只接受 `FP32 / FP16 / BF16`（`rope_realign_binding.cpp:12–16`），不支持 FP8 KV Cache；
   - **Batch-Queue 执行路径**：普通 `EngineCore.step()` 接入了 `sparsex_call_rope_realign` RPC，但 `step_with_batch_queue()` 路径（`engine/core.py:373–376`）没有对应调用，启用 batch queue 时不能视为完整接入。
4. **几处静态可见的接口与并发风险**：
   - **多请求混批的 `delta` 生命周期风险**：`scheduler.py` 虽然按支持与普通请求混排来设计，但在 waiting 调度循环（`scheduler.py:457`）中局部变量 `delta` 随每次迭代覆盖，随后构造全部 `scheduled_new_reqs` 输出时（`scheduler.py:663–665`）统一传入同一个 `delta`（影响 `output.py:73–74` 计算 `-1` 前缀掩码长度）。同一调度步内若混入多个虚拟命中长度不同的新请求，后处理请求的 `delta` 可能串到前面请求上——当前快照不能据此作出无条件混批正确性承诺；
   - **`prompt_logprobs` 与关闭缓存分支**：`kv_cache_manager.py:241–245` 在 `prompt_logprobs is not None` 或 `enable_caching=False` 时意图提前返回以跳过缓存，但该分支只返回 2 个值，而 `scheduler.py:457` 固定解包 3 个值，当前快照会在所示调度路径触发解包错误，不能视作已验证的降级路径；
   - **Guided Decoding**：`scheduler.py:189–223` 的 `_maybe_enqueue_hidden_prefill` 保留了一处拒绝 guided decoding 的旧辅助逻辑，但当前调用链未发现调用点，不能据此确认兼容性或实际报错行为。
5. **Frozen Block Pool 的释放语义与自动淘汰现状**：论文 §4.1 讨论了当 KV Cache 利用率超过 90% 时自动淘汰**最少引用（least-referenced）**冻结块的策略；当前开源版尚未实现该自动淘汰逻辑，已实现的是冻结保存（`save_to_blockpool="frozen"`）以及通过哨兵 key `"DELETE ALL FROZEN BLOCKS"` 触发 `delete_all_frozen_blocks()`。并且该函数只是**全量解除冻结、把零引用块放回 `free_block_queue` 恢复可回收资格**，不会同步清除虚拟哈希索引，并非立即令所有缓存条目失效。
6. **参数仍需按负载手动档位化**：`--sparse-x-layer-boundary`（默认 `-1`）和 `--sparse-x-vertical-select-ratio`（默认 `0.0`，README 推荐起点 `0.1`）目前是服务级启动参数。对延迟更敏感或检索跳数较低的任务可以尝试更低 boundary，复杂多跳检索与变量追踪则需要把 boundary 留到 10%–20% 层，具体收益与质量折中需按线上负载实测。

---

## 八、落地前的三项检查清单

如果想把段级 KV Cache 复用引入自己的推理服务，建议先过这三道检查，而不是直接套用论文数字：

1. **适用负载检查**：先统计线上请求的复用形态与有效长度。固定 system prompt 的场景优先把原生 Prefix Cache 调满；只有当非前缀/交错复用占比高、且实测命中片段长度跨过「块拷贝 + Delta-RoPE」开销的盈亏平衡点时，再引入段级复用。
2. **必测指标检查**：上线评测不能只看 PPL 或 CWE/FWE 这类聚合型词频任务，必须纳入跨段多跳任务（如 RULER VT、LOCOMO / LongMemEval）来守住跨段注意力下限，并同时分阶段实测端到端 TTFT、解码吞吐与并发显存峰值。
3. **当前源码接入条件**：复用原生 FlashAttention 后端（通过虚拟子请求重写 metadata）可以减少维护自定义 attention kernel 的工作量，但基于上述本地源码副本（`SparseX/vllm-0.11.0`，2026-12-08 核对）做工程化前，需要先补齐 `delta` 每请求独立存储、`get_computed_blocks` 返回值对齐、`step_with_batch_queue` 对接、目标模型（如 MoE）的运行时边界 hook 以及 Frozen Pool 的水位淘汰机制。

---

## 参考资料

- [SparseX: Efficient Segment-Level KV Cache Sharing for Interleaved LLM Serving (arXiv:2606.01751v2)](https://arxiv.org/abs/2606.01751v2) 与开源代码仓库 [MemTensor/SparseX](https://github.com/MemTensor/SparseX)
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
