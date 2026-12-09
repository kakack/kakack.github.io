---

layout: post
tags: [LLM, AI Infra, Inference, KV Cache, vLLM]
title: SparseX：多花 0.39 秒重算哪些 token，以及怎样不改 FlashAttention 塞进 vLLM
date: 2026-11-23
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

在 LOCOMO 上，Qwen3-32B 全量重算要等 **9.23 秒**才出第一个 token，得分 **0.68**。直接复用缓存，首字延迟降到 **0.48 秒**，得分也掉到 **0.54**。[SparseX](https://arxiv.org/abs/2606.01751v2) 的混合配置用了 **0.87 秒**，拿到 **0.67**。

比直接复用多花的这 **0.39 秒**里，引擎重新算了哪些位置？为什么值得算它们？（先说清楚口径：0.39 秒是论文 Table 1 里两套配置的端到端 TTFT 差，不能拆账成 Sparse-Q 打分或某一层的独立耗时。）

打开开源仓库 [MemTensor/SparseX](https://github.com/MemTensor/SparseX) 里的示例脚本 `example_lme.py`（跑的是 LongMemEval，开头的三组数字来自 LOCOMO），能一眼看出真实业务为什么撞上 Prefix Cache 的天花板：它先逐段发送历史会话把 KV 写进块池，正式提问时再把历史消息包进 `<|reuse_start|>...<|reuse_end|>`，前面加新的系统提示词，后面追加当天日期和新问题。重复的历史占了输入大头，却不在位置 0（前面被新系统提示词占住），在更一般的多段交错场景下也未必连续紧挨——原生 Prefix Cache 派不上用场。

这篇文章沿两条线把 [SparseX（arXiv:2606.01751v2）](https://arxiv.org/abs/2606.01751v2) 拆清楚：前半篇看实验里为什么只改位置相位不够、该用什么信号挑出要重算的 token；后半篇拿一条具体的 2,048-token 请求，把「选完只剩 224 个 Query 时怎么不改 FlashAttention kernel 直接喂给 vLLM v1」以及公开源码包的真实边界走一遍。PagedAttention、KV Cache 显存账本和 FlashAttention 原理不在这里重讲，需要背景可先看 [《KV Cache 如何影响了 LLM Inference》](/KV-Cache-如何影响了-LLM-Inference/)、[《Inside vLLM and KV Cache》](/Inside-vLLM-and-KV-Cache/) 和 [《FlashAttention：从 IO 感知到软硬件协同流水线》](/Inside-FlashAttention/)。

> **代码与数据口径**：文中原始实验数字均取自论文 v2 原文（8×RTX 4090，vLLM v1 0.11.0，LLM-as-a-judge 使用 GPT-5.1），倍数与差值为据表内数字推算；涉及源码的行号、实现细节与限制，均核对自本地公开版源码副本（`SparseX/vllm-0.11.0`，核对日期 2026-12-08，未取得对应上游 commit），后文不再重复声明。

---

## 一、把 Key 搬到对的位置，为什么还是答错？

非前缀缓存复用绕不开第一关：位置错位。

设某段连续复用文本 $$S = (x_s, \dots, x_t)$$，单层缓存为 $$K^\ell(S) \in \mathbb{R}^{\lvert S\rvert \times d_k}$$、$$V^\ell(S) \in \mathbb{R}^{\lvert S\rvert \times d_v}$$。它在旧请求中位于 $$\{p, \dots, p+\lvert S\rvert-1\}$$，在新请求里挪到 $$\{p', \dots, p'+\lvert S\rvert-1\}$$。因为 RoPE 已经把绝对位置 $$n = p+j$$ 旋进了缓存的 Key（$$\hat{k}_n^\ell = R_n k^\ell$$），直接搬运会打乱相对位置。

好在 RoPE 满足旋转复合性质 $$R_{n'} = R_{n'-n} R_n$$。不用还原未旋转的 $$k^\ell$$，直接在缓存域乘一次相对位移 $$\Delta = p' - p$$ 的旋转矩阵就行，Value 不含位置相位可以直接拷贝：

$$
\hat{k}_{p'+j}^\ell \leftarrow R_{p'-p}\,\hat{k}_{p+j}^\ell, \qquad \hat{v}_{p'+j}^\ell \leftarrow \hat{v}_{p+j}^\ell
$$

在源码 `csrc/sparsex/rope_realign_kernels.cu`（L109–114）里，这一步不用原地改旧块（否则会破坏共享旧块的其他请求或后续前缀命中），而是先为当前请求分配等量新物理块，再用单次 launch 的融合核 `fuse_copy_delta_rope_kernel`（`grid(num_layers, num_pairs, block_size)`）从旧块读出，利用三角和差角公式直接拼出相对位移旋转系数并写入新块，顺手拷完 Value：

```cpp
const float co = cos_old[rot_offset];
const float so = sin_old[rot_offset];
const float cn = cos_new[rot_offset];
const float sn = sin_new[rot_offset];
const float cD = cn * co + sn * so;
const float sD = sn * co - cn * so;
```

单层计算量是 $$O(\lvert S\rvert \cdot d_k)$$，主要涉及 KV 数据的搬运与旋转。搬完之后，新块沿用原生 KV 块的数据布局、寻址方式与生命周期，可以直接放进 `block_table`；**但它的 KV 数值仍是位置对齐后的近似复用状态**。

如果只做直接复用而忽略跨段上下文耦合（论文 p.18 称为 `naive reuse` 基线），会撞上一个很有迷惑性的现象。看 RULER 16K（每段约 4K）上的两类子任务：

- **CWE / FWE（词频类）**：从 full recompute 到 naive reuse，三个模型上合计只回落 **2–7 个百分点**（CWE 仅差 2–3 个百分点，FWE 在 32B / 8B / 30B-A3B 上分别差 4、5、7 个百分点；以 Qwen3-32B 为例，CWE 只从 **0.97** 降到 **0.95**，FWE 从 0.92 降到 0.88）。
- **VT（变量追踪）**：同一套缓存搬运，三模型准确率直接暴跌 **55–67 个百分点**——Qwen3-32B 从 **1.00** 砸到 **0.45**，Qwen3-30B-A3B 从 0.98 跌到 0.37，Qwen3-8B 更是从 1.00 跌到 **0.33**。

如果拿 CWE 去验收，你几乎看不出问题——一个可能的解释是词频统计更接近各段独立计数后再汇总。可一旦换到跨段多跳的变量赋值链（`VAR_1 = xxx` → `VAR_2 = VAR_1` → `VAR_4 = VAR_3`），忽略跨段耦合就会大幅退化。原因很物理：**历史段当年是在孤立前文下算出隐藏状态的，搬进新 prompt 后，它和前面新插的指令、和其他复用段之间「彼此没见过面」**。

围绕「怎么把丢失的跨段交互补回来」，已有工作大致分成三条路：EPIC 和 KVCOMM 走局部链接或在线锚点偏移修正，开销低但对拼接结构和非复用模板有较强假设；CacheClip 用辅助小模型预测关键 token，线上高并发混部要处理大小模型切换与 batching；CacheBlend 走选择性稀疏重算，对比第 1 层新旧 K/V 投影偏差挑出高偏差 token 逐层重算（按论文 Fig. 2 注释，其对 CacheBlend 与 EPIC 复用形态的比较基于 2026-02-10 的 GitHub 代码；KVCOMM 和 CacheClip 在论文中仅做定性讨论）。

SparseX 站在选择性重算这条路上，但接下来这组探针实验让它换掉了「选谁」和「何时选」。

---

## 二、把问题挪到历史后面，该重算的位置怎么找？

CacheBlend 用第 1 层的 KV 偏差挑重算 token，背后有个直觉：如果一个 token 在新上下文里 KV 变化大，说明它受上下文耦合影响深，就该重算。

论文在 Qwen3-30B-A3B 上做了一组 NIAH（Needle-in-a-Haystack）逐层探针实验（pp.12–13，Fig. 5 与 Fig. 6），对比提问分别位于 Needle 前后的两种布局：

- **布局 1（提问在前）**：`[问题] + [含 Needle 的复用段] + [Answer:]`
- **布局 2（提问在后）**：`[导语] + [含 Needle 的复用段] + [问题]`

逐层观察 Top-10% 的两类信号，按论文图内红框标注，结果分叉非常明显：

![NIAH 逐层探针：两种选词信号的层稳定性对比](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-2.png)

*图 1：Qwen3-30B-A3B 在 NIAH 两种布局下的逐层探针对比（层号据论文 Fig. 5、Fig. 6 图内红框标注）。KV 偏差重合 Needle 的层从 Layer 3 漂到 Layer 14；last-Q 注意力分数在两种布局下都在 Layer 6–7 收敛。下方以开源实现中的 0 起下标 `boundary` 画出三阶段分工。*

在这组探针观察里，可以看到两件事（注意：这只针对该 NIAH 布局探针，不能当成对 CacheBlend 在所有任务上的普遍反证）：

1. **KV 偏差信号会跟着 prompt 布局漂移**：提问在前时，Fig. 5 的红框标在 **Layer 3**；提问挪到复用段之后，红框一路滞后到 **Layer 14**。在因果掩码下，Needle 位置在任何层都不能直接读取后置问题——KV 偏差把「token 自身对任务的重要性」和「prompt 拼接引发的传播路径」混在了一起。
2. **反过来问「Query 在看谁」，信号对布局稳得多**：Fig. 6 改看尾部 Query（last-Q）对全序列 Key 的垂直注意力分数，不管提问放前还是放后，红框都落在 **Layer 7** 和 **Layer 6**。原因很直接：下游 Query 处在因果序列尾端，既能聚拢前置指令，也能直接代表后置问题。

SparseX 把 MInference 里的固定 `last-Q` 往前推了一步：在交错复用请求里，非复用位置集合 $$\mathcal{I}_{\text{nr}} = \{1, \dots, T\} \setminus \mathcal{I}_{\text{reuse}}$$（新系统提示词、中间衔接语、用户提问，以及 vLLM 未满块未缓存的尾块）**本来就必须算 Query**。拿这些天然分散在 prompt 各处的非复用 Query $$Q_{\text{sq}} \triangleq Q[\mathcal{I}_{\text{nr}}] \in \mathbb{R}^{\lvert \mathcal{I}_{\text{nr}} \rvert \times d}$$ 去扫全序列 Key $$K \in \mathbb{R}^{T \times d}$$（论文 Eq. (1)–(3) 省略 head 维度），就能零额外模型拿到全局重要性分数：

$$
A_{\text{sq}} = \mathrm{softmax}\!\left(\frac{Q_{\text{sq}} K^\top}{\sqrt{d}} + M_{\text{causal}}[\mathcal{I}_{\text{nr}}, :]\right), \qquad s_j = \sum_{i=1}^{\lvert \mathcal{I}_{\text{nr}} \rvert} A_{\text{sq}}[i, j]
$$

当复用率高时 $$\lvert \mathcal{I}_{\text{nr}} \rvert \ll T$$，打分复杂度从 $$O(T^2 d)$$ 压到 $$O(\lvert \mathcal{I}_{\text{nr}} \rvert \cdot T \cdot d)$$。至于 MInference 里用来补局部窗口的 slash pattern，构造它需要对全序列做 K 投影，会抵消复用收益；SparseX 改成一个极轻的 **Overflow**：把每个连续非复用区间向左右各外扩 1 个 block，补回拼接边界处最容易断掉的局部依赖。

最后一个问题是**什么时候选**。从 Fig. 6 也能看出，即便是注意力分数，最早几层也还在识别分段和格式，直到早中期层（Layer 6–7）关键轮廓才浮出来。因此 SparseX 划了一道 **Full+Sparse 层边界**：论文 Algorithm 1 用 1 起下标 $$\ell^\star$$ 表示前 $$\ell = 1..\ell^\star$$ 层全注意力、第 $$\ell^\star$$ 层读 Q/K 选词、$$\ell^\star+1$$ 层起稀疏；经验上小稠密模型（如 Qwen3-8B）约在前 15%–20% 层，更大模型或 MoE 约在前 10%–15% 层。落到开源源码 `qwen3.py` 里，参数 `boundary` 改用 0 起下标——前 `0..boundary-1` 层全稠密，第 `boundary` 层做完稠密 QKV 投影和打分后立即裁剪，该层自身的 Attention 和 MLP 就已变稀疏（两者稠密层数相同，打分所用的 Q/K 差一层）。

---

## 三、选完只剩 224 个 Query，FlashAttention 怎么接？

公式写出来只有两行，真正塞进 vLLM v1 时有两道硬坎：**怎么在多卡 TP 和因果掩码下把块选准**，以及**选出来的保留位置是不连续的，怎么不写自定义稀疏 Attention kernel 直接喂给原生 FlashAttention**。

### 3.1 源码里的选块流水线：探针集与最终重算集要分开

![边界层选块流水线：探针集合与最终重算集合](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-3.png)

*图 2：`sparse_q_vertical_selector.py` 与 `qwen3.py` 的边界层选块流程。注意探针集（`judgement_mask`）与最终重算集（`definitive_mask`）是两张表：末尾补入的 ≤64 个缓存 token 先参与打分并受短 run 过滤，不会自动进入最终重算集。*

`sparse_q_vertical_selector.py`（L123–138）里最关键的一段代码是跨头打分与曝光度归一化：

```python
for q_idx_chunk in torch.split(judge_indices, q_chunk_size):
    q_chunk = qh.index_select(1, q_idx_chunk)
    local_logits = torch.einsum("hcd,hld->cl", q_chunk, kh)
    if tp_world_size > 1:
        local_logits = tensor_model_parallel_all_reduce(local_logits)
    local_logits.mul_(scale)

    causal = key_positions.view(1, seq_len) <= q_idx_chunk.view(-1, 1)
    local_logits.masked_fill_(~causal, float("-inf"))
    probs = torch.softmax(local_logits, dim=-1)
    score_acc += probs.sum(dim=0)

scores = torch.zeros((seq_len,), dtype=torch.float32, device=q_req.device)
denom = exposure.clamp_min(1.0)
scores[candidate_mask] = score_acc[candidate_mask] / denom[candidate_mask]
```

从这 15 行里可以直接读出三处论文正文没展开的工程决定：
1. **`einsum("hcd,hld->cl")` + `all_reduce` 在 softmax 之前**：本地头维在点积阶段就已求和，张量并行下的跨卡合并发生在 softmax 之前（缩放因子为 `(total_num_q_heads * head_dim) ** -0.5`），保证所有 TP rank 算出的分数和选块结果严格一致。
2. **因果曝光度归一化（`exposure`）**：靠前的 Key 天然能被更多靠后的探针 Query 看到，直接累加分数会把预算倾斜到文首；除以能看到该位置的探针数 `exposure`，才把前后起跑线拉平。
3. **按 `block_size` 选整块与探针清洗的三条硬编码规则**：后面 `select_top_blocks_from_scores` 把候选 token 分数按块求和、排除含探针的块，再按 `--sparse-x-vertical-select-ratio` 选整块（代码默认值 `0.0`，README 推荐显式传入 `0.1`）。图 2 左侧的探针清洗顺序是：剥离前缀 `-1` → 丢弃非前缀总长前 25% 并向上按 `block_size` 对齐 → 无条件把末尾 ≤64 token 设为探针 → 过滤长度 `< 32` 的短段。源码未附设计注释；从规则效果推测，丢弃前 25% 可避免仅见过极短前文的早期 Query 参与打分，末尾置 1 在尾部全为复用段时补充靠后视角，`< 32` 过滤会剔除零碎短段。注意源码只把 `overflow` 与 `topk` 合并进 `definitive_mask`，末尾补入的缓存 token 不会像论文 Algorithm 1 的 $$\mathcal{S}_{\text{tail}}$$ 那样自动进入最终重算集。

按源码规则对一条 2,048-token、`block_size=16`、无前缀缓存、原始非复用区间为 `[0, 64)`、`[512, 544)`、`[1984, 2048)` 的请求推算一轮动态边界层路径：前 25% 丢弃量是 512，开头的 `[0, 64)` 被整段移出探针集，剩 **96 个探针**（`[512, 544)` 与 `[1984, 2048)`）；Overflow 对三段各外扩 1 块，得到 `[0, 80)`、`[496, 560)`、`[1968, 2048)` 共 **224 token**；如果进一步把 `ratio` 设为 README 推荐的 `0.1`，还会从 1,952 个候选 token 中挑 `floor(195.2 / 16) = 12` 个整块（192 token），与 Overflow 取并集后最终重算集最多 **416 token**（约 20%），按连续区间拆成 3 到 15 条虚拟子请求。

### 3.2 同一条 2,048-token 请求的虚拟子请求走查

接着把上面这条请求跑到底：取动态边界层路径下代码的默认配置 `boundary >= 0`、`vertical_select_ratio = 0.0`（不叠加额外 Top-K 块），最终重算集合就恰好落在 Overflow 产出的三段，共 **224 个 Query**（若打开 `ratio = 0.1`，只是子请求条数从 3 条增至最多 15 条，metadata 构造规则完全相同）：

| 虚拟子请求 | 保留的原始位置 | `q_len` | `seq_len` | 打包后在 Q 张量中的行 | 映射回原请求（`v_to_real`） |
|---|---|---:|---:|---|---:|
| `vReq 0` | `[0, 80)` | 80 | 80 | `0 .. 79` | 0 |
| `vReq 1` | `[496, 560)` | 64 | 560 | `80 .. 143` | 0 |
| `vReq 2` | `[1968, 2048)` | 80 | 2048 | `144 .. 223` | 0 |

重写后的累计偏移是 `query_start_loc = [0, 80, 144, 224]`，`v_to_real = [0, 0, 0]`。

![2,048-token 请求拆成 3 条虚拟子请求喂给原生 FlashAttention](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-6.png)

*图 3：同一条 2,048-token 请求在 `boundary >= 0, ratio = 0.0` 下的虚拟子请求走查。Overflow 后的三段不连续保留区间被打包成 224 行紧凑 Query 张量，通过 `v_to_real = [0, 0, 0]` 把原请求的 `block_table` 行复制三次，全部指向同一批物理 KV 块。*

盯住中间那一段 **`vReq 1`（`[496, 560)`）**，这套映射就能看明白：
- 打包后的第 80–143 行装的是原始位置 496–559 的 64 个 Query；
- 它的 `seq_len` 设为 **560**，沿用原请求的物理 `block_table`；
- 原生 FlashAttention 在 `q_len = 64, seq_len = 560` 下执行右对齐因果掩码：原位置 496 的 Query 可见位置 `0..496`，原位置 559 的 Query 可见位置 `0..559`。前 496 个位置里，`0..79` 是本轮随 `vReq 0` 重算并写回 `B0..B4` 的新 KV，`80..495` 才是跳过重算、直接沿用 Delta-RoPE 对齐缓存的部分（位于 `B5..B30`）；同时 `slot_mapping` 按 224 个索引裁剪，中间段只写 `B31..B34`，本请求三段合计写入 `B0..B4`、`B31..B34`、`B123..B127`，不会误写跳过区域。

对应到 `qwen3.py`（L237–254），核心逻辑干净到只有十几行：

```python
kept_positions = req_selected_positions.get(req_idx, [])
real_req_selected_counts.append(len(kept_positions))
for s, e in _split_contiguous_runs(kept_positions):
    q_len = e - s
    if q_len <= 0:
        continue
    v_to_real.append(req_idx)
    v_q_lens.append(q_len)
    v_seq_lens.append(e)
    total_q += q_len
    new_qsl.append(total_q)

# ... 取 device / dtype（L249–251）
v2r = torch.tensor(v_to_real, dtype=torch.long, device=device)
new_block_table = torch.index_select(attn_metadata.block_table, 0, v2r)
new_slot_mapping = torch.index_select(attn_metadata.slot_mapping, 0, selected_indices)
```

`v_q_lens.append(q_len)` 和 `v_seq_lens.append(e)` 紧挨着，就是图 3 里的核心机制。随后在边界层里，`q, k, v`（L467–469）和 `residual`（L557）按 `selected_indices` 做 `index_select` 裁剪，并记下 `_runtime_sparse_q_logits_indices` 供末层取回真实请求的最后一位 logits。算力边界也很清楚：**边界层的 `qkv_proj`、QK-Norm 和 RoPE 此时已经跑完，本层的 Attention、`o_proj` 和 MLP 开始缩减到 224 个 token；从 `boundary + 1` 层起，连 `qkv_proj` 一起缩减**。

要把这套元数据机制接进 vLLM v1，上游只补了两件基础设施：入口处 `serving_sparsex*.py` 负责展开嵌套 `<|reuse_*|>` JSON 并在复用边界（以及 `_IM_END` 初始化后的消息尾）插入 pad 对齐 `block_size`，同时支持按最外层区间配置 `recompute_ratio` / `max_recompute_tokens` 静态前置重算；块池 `block_pool.py` 维护两张哈希表，前缀段继续走原生 Prefix Cache，复用段走 `parent_block_hash=None` + `extra_keys` 命名空间的虚拟块索引（不占额外显存，命中时再分配新物理块并由 Worker 做 Delta-RoPE 拷贝）。另外，公开包里 `--sparse-x-layer-boundary -1` 走的是 ModelRunner 静态虚拟视图路径：直接只算原始 `mask == 1` 的非复用段，**不跑动态 Top-K 和 Overflow**（`recompute_ratio=0` 时结构上接近 naive reuse）。

---

## 四、多花的预填充时间，在哪些任务上值？

回到开篇的那个数字：**0.48 秒 → 0.87 秒，多花这 0.39 秒值不值？换模型、换更长上下文、换 Multi-Agent 之后呢？**

![多轮长对话（Table 1）质量与对数 TTFT 的 Pareto 权衡](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-4.png)

*图 4：多轮长对话（Table 1）三组实验的 Score–TTFT 散点图（横轴 TTFT 采用对数刻度，越靠左上角代表质量越高且延迟越低）。*

### 4.1 多轮长对话（LOCOMO & LongMemEval）：同一模型在 LongMemEval 上付出的 Hybrid 延迟更高

看图 4 的三块面板，有四件事不能只挑好看的说：

1. **在 LOCOMO 上，Hybrid 的增量延迟很小，质量几乎追平 full**：Qwen3-32B 上 `SparseX (w/ hybrid)` 用 **0.87 s** 拿到 **0.67**（full 为 `0.68 / 9.23 s`，TTFT 压缩 10.6×；CacheBlend 为 `0.60 / 1.32 s`）；Qwen3-30B-A3B 上 `SparseX (w/ hybrid)` 用 **0.67 s**（相对 `w/o hybrid` 的 `0.56 s` 仅多 **+0.11 s**）拿到 **0.61**（full 为 `0.62 / 7.32 s`，10.9×）。
2. **切到 LongMemEval，同一模型的 Hybrid 延迟增量明显拉大**：Qwen3-30B-A3B 上（Qwen3-32B 因超出上下文窗口未测），从 `w/o hybrid` 切到 `w/ hybrid`，TTFT 从 **1.15 s** 涨到 **2.13 s**（多出 **+0.98 s**，1.85×，已经接近 CacheBlend 的 `2.48 s`），得分从 **0.56** 升到 **0.60**；作为参照，full recompute 是 **0.56 / 15.58 s**（7.3× 压缩）。
3. **不要只看 SparseX 占优的格子**：在 30B-A3B LOCOMO 上，CacheBlend 得分（`0.59`）高于 `SparseX (w/o hybrid)`（`0.57`），只是 TTFT 稍慢（`0.73 s vs. 0.56 s`）；而 `naive reuse` 和 `EPIC` 在三组测试中全部快于 `w/ hybrid`，EPIC 在其中两组（32B LOCOMO `0.59 s vs. 0.66 s`、30B LongMemEval `1.09 s vs. 1.15 s`）也快于 `w/o hybrid`，只是质量明显更低。
4. **对 LongMemEval 的 `0.60 > 0.56` 保持克制**：那一列所有方法挤在 `0.50–0.60` 之间，CacheBlend（`0.50`）甚至低于 naive reuse（`0.51`），区分度有限；这不能用来宣称稀疏重算稳定超越全量注意力，只当成「接近全量重算的近似加速」。

### 4.2 RULER 16K：真正拉开差距的是变量追踪

![RULER 16K 变量追踪（VT，Table 2）三模型准确率对比](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-5.png)

*图 5：RULER 16K 变量追踪（VT）三模型准确率对比及四任务均值（Qwen3-32B 均值 0.98 略高于 full 的 0.97，来自 CWE 0.99 对 0.97 的小幅波动）。*

接回第一节的对照：在 Qwen3-32B 的 VT 上，naive 掉到 `0.45`，CacheBlend 拉回 `0.66`，`SparseX (w/o hybrid)` 到 `0.84`，打开 Hybrid 直接拉回 **`1.00`**；Qwen3-8B 和 Qwen3-30B-A3B 上 Hybrid 也把 VT 分别拉到 **`0.94`**（full `1.00`）和 **`0.97`**（full `0.98`），三模型 MQ-NIAH 全部回到 `1.00`。不过也要看到反面细节：30B-A3B 的 FWE 上 Hybrid 只有 `0.83`，没完全追平 full 的 `0.86`；而且论文没做 exposure、Overflow 与选块粒度的单变量消融，这里看到的是整套配置的组合效果。

### 4.3 Multi-Agent（MASLab AutoGen & MAD）：只看质量，且工作流基线差异极大

第三个场景是 MASLab 上的 AutoGen（通常 ≤6K tokens）和 Multi-Agent Debate（MAD，通常 ≤8K tokens），覆盖 8 个任务、Qwen2.5-7B / Qwen2.5-72B / Llama3-8B 三个模型（论文 p.21 Table 3）。**这一节只报告了质量，没有报告 TTFT**，不能把 Table 1 的 7×–10× 加速直接外推过来。

比起看全表均值，几组具体的原始格子更能说明问题：
- **即便是整体最平稳的 Qwen2.5-72B，也有明显回落的例外**：MAD/GPQA 从 Vanilla 的 **47.32** 掉到 `w/o hybrid` 的 **42.41**（`w/ hybrid` 拉回 `44.42`），AutoGen/MATH 从 **82.00** 降到 `w/ hybrid` 的 **79.20**（而在 MAD/MATH 上 `w/o hybrid` 则是 `83.80` 对 Vanilla `83.00`）。
- **小模型分化剧烈且不同工作流基线落差极大**：`Qwen2.5-7B` 的 32 个 SparseX 对比格里有 **19 格低于 Vanilla**（最大为 MAD/GSM-Hard 的 `−4.40`），同时又有若干格在 MAD 上大幅跳升（MedQA 从 MAD Vanilla **33.20** 升到 `w/ hybrid` **53.20**，但 AutoGen Vanilla 本来就有 **57.40**）。`Llama3-8B` 同样如此：MAD/MedQA 从 Vanilla **23.20** 跳到 `w/ hybrid` **41.80**（MAD/MedMCQA 从 `25.80` 到 `34.80`），而 AutoGen/MedQA Vanilla 本身就是 **43.60**；在 AutoGen 的 GSM-Hard / MATH 上，`Llama3-8B` 还出现 `w/o hybrid` 下降（`14.60 → 12.00`、`16.80 → 15.60`）而 `w/ hybrid` 跳升（`25.60`、`35.80`）的不对称。

表内数字本身无法证明「低基线导致涨分」或「接近随机」，但它足够提醒我们：在多 Agent 辩论这类高方差短上下文流水线里，汇总分数的剧烈跳变不能直接归功于稀疏重算。

---

## 五、把它接进自己的服务，先验证哪三件事？

当前公开的 `SparseX/vllm-0.11.0` 代码实现离可直接上线的生产发行版还有明显距离。如果要拿这套代码往自己服务里接，按排错代价从大到小，先查三件事：

### 1. 目标模型走不走得到剪枝钩子？

搜索公开包的 `model_executor/models/`，运行时边界剪枝钩子**只接进了 `qwen3.py`**（覆盖 Qwen3-8B 和 Qwen3-32B）。`qwen3_moe.py`、`qwen2.py`、`llama.py` 全部没有钩子——这意味着论文评测的 6 个模型里有 4 个（Qwen3-30B-A3B、Qwen2.5-7B/72B、Llama3-8B）无法用此副本的动态剪枝路径直接复现 `w/ hybrid`，涵盖 Table 3 中全部 `w/ hybrid` 结果以及 `example_lme.py` 里默认写的 30B-A3B 模型。

更隐蔽的是，按代码路径静态推断（未实测）：对无钩子模型强设 `boundary >= 0`，`gpu_model_runner.py` 会把非前缀 token 展开成稠密计算（L1266–1269），但 `logits_indices` 仍按稀疏长度切片（L1467–1475），而覆盖它的 `_runtime_sparse_q_logits_indices` 只有钩子会写——结果不是「没加速」，而是采样位置可能直接错位。另外，公开包把 `boundary = -1` 映射到只算原始 `mask == 1` 的静态路径，并不跑动态 Top-K 和 Overflow，不能直接等同于论文表里的 `w/o hybrid`。

### 2. 调度路径能不能在前向前备好对齐的 KV？

`EngineCore.step()`（`engine/core.py:317–325`）在调度之后、模型前向之前调用了 `sparsex_call_rope_realign` RPC，但 `step_with_batch_queue()` 路径（L373–376）没有对应调用——按代码路径静态推断（未实测），启用 batch queue 时不会触发复用 KV 块的拷贝与位置对齐 RPC。

后端与 dtype 也有硬约束：论文多处提到兼容 FlashAttention 与 FlashInfer，但公开包的两条 Sparse-Q 路径（`boundary = -1` 静态路径与 `boundary >= 0` 动态边界层路径）实际都只支持 FlashAttention（静态路径显式匹配 `FlashAttentionMetadataBuilder`，动态路径依赖的 metadata 字段在 `FlashInferMetadata` 中不存在，且关闭 `use_cascade`）；两条路径都断言拒绝 DBO（`gpu_model_runner.py:1635–1640`）；融合 Delta-RoPE 核只接受 `FP32 / FP16 / BF16`（`rope_realign_binding.cpp:12–16`），不支持 FP8 KV；此外 Python Worker 在调用融合算子后会显式执行一次 `torch.cuda.synchronize`（`gpu_worker.py:511`）。

### 3. 混批与回收时，旧块和状态能否活到拷贝完成？

有两处直接影响并发正确性的静态风险（均按代码路径推断，未上机实测）：
- **混批 `delta` 串用**：`scheduler.py:457` 在 waiting 循环里覆盖局部变量 `delta`，随后 L663–665 为所有 `scheduled_new_reqs` 构造输出时重复传入同一个 `delta`（传给 `output.py:73–74` 算 `-1` 前缀掩码长度）。同一步混入多个虚拟命中长度不同的新请求时，后处理请求的 `delta` 可能串到前面请求上。
- **虚拟命中源块未 `touch`**：全仓只在 `kv_cache_manager.py:417` 对前缀命中块调用了 `block_pool.touch()`，normal 池里 `ref_cnt=0` 的虚拟命中源块仍留在 free queue，显存吃紧时可能在查找与拷贝之间被重新分配。

其余需要留意的边界，按证据等级收在一张表里：

| 触发条件 | 依据 | 可能后果 / 实际行为 | 源码位置 |
|---|---|---|---|
| `prompt_logprobs` 非空或 `enable_caching=False` | 静态路径推断（未实测） | 提前返回 2 元组，而调用方固定解包 3 元组，可能触发解包报错 | `kv_cache_manager.py:241–245` 对 `scheduler.py:457` |
| 首个 sparsex 请求未传 `chat_template_kwargs` | 静态路径推断（未实测） | 字段默认 `None`，直接 `.get()` 可能抛 `AttributeError`；且 `_IM_END` 仅在 `enable_thinking=False` 时初始化 | `serving_engine.py:1093–1099`、`serving_sparsex.py:10` |
| 不带参数启动服务 | 源码直接确认 | `sparse_x_layer_boundary` 默认 `-1`，`sparse_x_vertical_select_ratio` 默认 `0.0`（不会选任何垂直块；README 推荐起点 `0.1`） | `config/model.py:229–230` |
| 复用段中间出现未命中块 | 源码直接确认 | 段内只取从段首开始的连续命中，遇首个 miss 即停；且仅模板渲染、padding 与边界调整后一致的完整块能命中 | `single_type_kv_cache_manager.py:295–303`、`serving_engine.py:1220–1255` |
| 使用 Frozen Pool 长期驻留知识库 | 源码直接确认 | 无独立 HTTP 端点、无按条目删除、未实现论文 §4.1 的 90% 水位最少引用自动淘汰；哨兵 `"DELETE ALL FROZEN BLOCKS"` 仅全量解冻并放回零引用块，不清虚拟哈希表 | `block_pool.py:397–405`、`scheduler.py:1257–1261` |
| 启用 guided decoding | 源码直接确认 | `scheduler.py:189–223` 保留了拒绝它的旧辅助函数 `_maybe_enqueue_hidden_prefill`，但当前调用链无调用点，兼容性未确认 | `scheduler.py:189–223` |
| 动态边界层路径（`boundary >= 0`）展开稠密非前缀计算 | 源码直接确认 | 受限于 `total_num_scheduled_tokens <= max_num_batched_tokens`，超限直接断言失败 | `gpu_model_runner.py:1273–1277` |

---

## 什么问题已经回答，还缺哪组对照

这篇工作真正回答清楚了两件事：第一，在长上下文交错复用里，忽略跨段耦合的直接复用（`naive reuse`）会在跨段多跳任务上严重退化，而在早中期边界层拿非复用段 Query 做垂直注意力选块，可以把 Qwen3-32B 在 LOCOMO（0.67 vs 0.68）和 RULER VT（1.00 vs 1.00）上的质量拉回全量重算附近，同时把 LOCOMO TTFT 压到原来的十分之一左右；第二，拆成虚拟子请求重写 FlashAttention metadata，是一条不用维护自定义稀疏 Attention kernel 的工程通路。

但它还有几组数字没有给出：开篇那 0.39 秒增量里前几层稠密计算、边界层打分和选中 token 的后续重算各自占了多少，高并发下同时命中同一份长文档时的显存峰值怎么涨，以及短上下文 Multi-Agent 的端到端吞吐有没有净收益。

如果要决定自己的线上服务值不值得上段级复用，可以按这个顺序拍板：先挑出业务里**绝对不能退化的那类跨段依赖**（多跳检索、状态追踪还是长记忆），别拿词频或 PPL 当验收门；再在真实命中长度和并发下跑一组配对的「质量 + TTFT + 显存峰值」对照，确认拷贝和前几层稠密的代价确实比全量 prefill 划算，然后再去补上面第五节那几刀工程改造。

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
