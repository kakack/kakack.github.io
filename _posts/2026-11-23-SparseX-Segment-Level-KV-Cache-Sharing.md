---

layout: post
tags: [LLM, AI Infra, Inference, KV Cache, vLLM]
title: 把段级 KV 复用接进 vLLM：SparseX 的设计与实现
date: 2026-11-23
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

同一份两万 token 的文档，昨天给模型读过一遍，今天换个问题再发过去，vLLM 有时候还是得从头算。

比如昨天的输入是系统指令、文档 A、文档 B 和问题；今天检索结果换了顺序，B 排到了 A 前面，或者开头换了一句新的系统指令。两份文档一个字没动，[vLLM 的 Automatic Prefix Caching](/Inside-vLLM-and-KV-Cache/)（按块链式哈希）和 SGLang 的 RadixAttention（前缀树）却只能在第一处差异停下——差异位置之前已匹配的完整前缀还能复用，后面的历史哪怕完全相同，也无法通过这条前缀链继续命中。

在长输入、短输出的 RAG、长记忆问答和多 Agent 协作里，prefill 往往主导了首字延迟（TTFT）与算力成本。在同模型、同 KV 格式、上下文完全一致且缓存仍驻留的条件下，Prefix Cache 可以直接共享原有物理块、不额外拷贝显存也不引入精度损失；一旦历史内容出现在非前缀位置，就需要把复用粒度从“前缀”下沉到“任意位置的文本段”。下面结合我们做的 [SparseX（arXiv:2606.01751v2）](https://arxiv.org/abs/2606.01751v2) 及本文核对的 SparseX vLLM 0.11.0 代码实现，拆解这套段级 KV 复用方案的设计与工程细节。

<!-- more -->

## 一、非前缀 KV 复用的问题与已有方法

脱离前缀假设后，把块池里算过的历史 KV 拼进新请求，需要面对两个核心问题：

1. **位置相位错位**：主流模型使用 RoPE，缓存下来的 Key 已经乘过旧绝对位置的旋转矩阵。位置变化后，未重新对齐的缓存 Key 与新 Query 之间的相对位置关系会错乱。
2. **跨段上下文变化**：历史段在旧前文下算出 hidden state，换到新上下文后缺少与新指令、其他复用段之间的跨段交互，直接复用在多跳推理或状态追踪任务上容易掉点。

围绕如何以较低代价恢复跨段上下文交互，已有工作大致探索了下面几条路径：

| 方法 | 如何处理跨段上下文变化 |
| --- | --- |
| EPIC | `LegoLink` 重算除首块外各段开头少量 token，缓解独立编码造成的 attention sink |
| KVCOMM | 维护在线锚点池，预测共享文本在不同前缀下的 KV 偏移并在线修正 |
| CacheClip | 用辅助小模型末层注意力预测重要位置，结合共享前缀和局部分组做局部重算 |
| CacheBlend | 利用相邻层 KV 偏差的相关性，从浅层开始逐层缩小重算候选集（Gradual Filtering） |
| KVLink | 引入可训练的跨段连接 token，通过微调让模型适应独立编码后的文档拼接 |

不同路线的近似前提和工程代价各有侧重：EPIC 主要依赖少量局部位置的重算补偿独立编码误差；KVCOMM 的修正效果取决于锚点对当前上下文偏移的预测能力；CacheClip 需要服务侧额外维护一套辅助模型及其推理流程（其 v2 论文尝试把辅助推理放到空闲 CPU 上以减少对主模型 GPU 资源的占用，高并发下的调度开销仍需按实际部署评估）。

与 SparseX 技术选择关系最直接的，是 **CacheBlend** 和稀疏注意力工作 **MInference**。CacheBlend 不引入辅助模型，还能把选择性重算与缓存加载做成流水线；不过，如果某个位置的重要性到较深层才显现，浅层筛选有可能提前把它排除。MInference 则从 Query 侧入手，用尾部 Query 和全序列 Key 估计垂直（Vertical）与斜线（Slash，对应注意力矩阵中特定相对偏移的对角模式，既可能落在局部邻域也可能出现在更远位置）注意力模式来加速 prefill。

**SparseX** 借用了从 Query 侧估计重要 Key 的思路：在交错复用请求里，新指令、中间衔接语和用户问题本来就要算 Query。SparseX 从非复用位置中构造一组打分 Query（结合尾部补位和短区间过滤），在边界层估计历史位置的重要性，按块选择部分缓存重新计算；局部连续性则通过 **Overflow** 处理（每个非复用区间向两侧各扩一个块），省去额外构造 Slash 模式的过程。需要注意的是，本文核对的 hybrid 实现仍会在边界层完成整段非前缀输入的完整 QKV 投影。

做 SparseX 时，我负责立题和 vLLM 的系统集成架构，Sparse-Q 等算法细节由团队一起讨论，具体代码与实验主要由一作完成。从最终的 SparseX vLLM 0.11.0 实现看，整套接入保留了三个工程约束：不另建独立显存池，和原生 Prefix Cache 共用物理块；不挂额外打分小模型；不改 FlashAttention 内核。

代码附带的 LongMemEval 示意脚本 `example_lme.py` 展示了客户端的两阶段用法：第一阶段循环把用户过去的每场对话发给模型，只生成 1 个 token（`max_tokens=1`），返回值连变量都没接，目的只是让 prefill 算出的 KV 留在块池里；第二阶段正式提问时换掉 system prompt，在用户消息里以 `Here are the chat histories:` 开头拼上旧对话，末尾附上当天日期和问题。请求进入 vLLM 后，整条执行链路分成四步：

```text
1. 入口与块池   展开复用段、按块对齐，用不依赖前一块的虚拟哈希找回旧块
2. 前向前搬运   分配新请求私有块，融合 CUDA 核一次读写完成拷贝与 Delta-RoPE 旋转
3. 边界层选块   前几层稠密前向更新浅层状态，边界层借打分 Query 选块并叠加接缝外扩
4. 稀疏前向     把不连续的保留位置拆成多段连续区间，改写 metadata 喂给原生 FlashAttention
```

下面按本文核对的 SparseX vLLM 0.11.0 实现（稠密版 Qwen3、BF16 KV、FlashAttention、普通 `EngineCore.step()`，开启前缀缓存且单步完成 prefill），拿一条 2,048-token 请求走完这四步。它的“长度”会依次经过 **2,048 → 调度 160 → 边界前展开 2,048 → 第 8 层裁剪为 224**。

## 二、段对齐与虚拟块索引

假设新请求里拼进了两段先前算过的历史会话 A 和 B，前面换了新的系统指令，两段之间插了一小段新内容，最后是当天日期和问题。设 `block_size = 16`，经过聊天模板展开和块对齐后，各段区间如下（左闭右开，总长 2,048）：

| 内容 | 在新请求里的位置 | token 数 | 块数 |
| --- | --- | ---: | ---: |
| 新指令和引子 | `[0, 64)` | 64 | 4 |
| 历史对话 A | `[64, 512)` | 448 | 28 |
| 中间插入的新内容 | `[512, 544)` | 32 | 2 |
| 历史对话 B | `[544, 1984)` | 1,440 | 90 |
| 当天日期与问题 | `[1984, 2048)` | 64 | 4 |

请求侧把可复用的聊天消息序列化成 JSON，放进 `<|reuse_start|>` 和 `<|reuse_end|>` 之间。服务端（`serving_engine.py`、`serving_sparsex*.py`）先用聊天模板展开消息、去掉标记，再把字符边界映射回 token 下标。

同一段正文哪怕一字未改，只要前面模板多出一个换行，按 16 个一行切出的块边界就会整体错开，后面全部查不到缓存。因此服务端会在段首、段尾以及识别出的消息结束处插入补齐 token，把边界推到 `block_size` 的整数倍。比如 A 前面原本只有 61 个 token，就会在 A 前插 3 个凑齐 64。`serving_sparsex.py` 里选补齐 ID 的函数叫 `_get_pad_token_id`，优先取的是 `eos_token_id`，没有可用 EOS 才退回 `pad_token_id`。这些多出来的 token 会一起进模型参与计算，后面的 Query 也能看到它们（对 Qwen3 而言 EOS 就是 `<|im_end|>`，论文未对这种段间插 EOS 的质量影响做单独消融）。

原生 Prefix Cache 算块哈希时必须串入上一块的哈希；SparseX 保留这条链不动，在 `BlockPool` 里给完整块多建一张逻辑索引 `virtual_cached_block_hash_to_block`，把每一块都按“无父块”算哈希（`parent_block_hash=None` 在 `hash_block_tokens` 内部会替换为全局种子 `NONE_HASH`）：

```python
prefix_key  = H(parent_hash, token_ids, extra_keys)
segment_key = H(NONE_HASH,   token_ids, namespace)
```

写入带 `save_hash_extra_keys`，查找带 `search_hash_extra_keys`，查表时还要拼上 KV cache group ID。第二张表不占额外 KV 显存，只存指向原物理块的引用。同一命名空间下若有多个块拥有相同的 16 个 token ID，`get_one_virtual_block` 返回内部字典的最后一项，仅凭这个键已经分不出它上次接在哪段话后面。普通前缀哈希的 `extra_keys` 会自动混入 LoRA 名称、多模态标识和 cache salt，而虚拟哈希直接用了调用方传入的命名空间；多 LoRA 共用实例时，命名空间需要自行区分权重。

虚拟索引可以从请求中间起查，单个复用段内仍是顺序匹配：`FullAttentionManager.find_longest_cache_hit` 遇到第一个未命中块就停。A 占 28 块，第 3 块 miss 时只返回前 2 块，后面 25 块不再查，直到 B 的起点才重开一轮查找。这也是每场会话各自包一对标记，与 `example_lme.py` 把所有会话塞进同一对 `<|reuse_start|>...<|reuse_end|>` 的区别：后者只要中途漏一块，后面的会话就全断了。

设本例普通前缀命中为 0，段首额外重算关闭，A 和 B 全部命中，共 $$28 + 90 = 118$$ 块（**1,888 个 token**）。调度器扣掉这部分后，`num_scheduled_tokens` 只剩 `64 + 32 + 64 = 160`。但在 `allocate_slots` 分配槽位时，调度器又把差值 `delta = 1,888` 加了回来，为新请求配齐 128 个物理块。

## 三、Delta-RoPE、显存成本与上下文误差

命中旧块后不能直接把块号放进新请求的 `block_table`，也不能原地修改旧块，否则会破坏其他共享请求或后续前缀命中。

假定缓存 A 时它在旧请求里从位置 96 开始，本次落到位置 64，整段前移 32 格。A 的倒数第二块由 `[512, 528)` 搬到 `[480, 496)`，块内偏移 15 的 token 从位置 **527** 移到了 **495**。

普通池的 `cache_full_blocks` 在登记完整块时，会把块首逻辑位置 `512` 记入 `KVCacheBlock.start_token_position`；新块首由新请求的逻辑块号直接算出（`30 × 16 = 480`）。`EngineCore.step()` 在模型前向前通过 `sparsex_call_rope_realign` RPC 把块映射发给 Worker，第 `k` 对的参数如下：

```text
block_mapping[k]       [源物理块号, 目标物理块号]
old_base_positions[k]   512
new_base_positions[k]   480
```

利用标准 RoPE 的旋转复合性质 $$R_{n'} = R_{n'-n} R_n$$，对频率为 $$\omega$$ 的一对旋转维度，缓存 Key 已转过 $$a = 527\omega$$，目标角为 $$b = 495\omega$$，差角 $$\Delta = b - a = -32\omega$$。`gpu_worker.py` 在调用融合核前会把模型自带的 `cos_sin_cache` 转成 FP32（如果原表本身以 BF16 等低精度保存，转换成 FP32 也无法恢复此前已经损失的精度）。随后 `csrc/sparsex/rope_realign_kernels.cu` 中的 `fuse_copy_delta_rope_kernel` 沿 `(num_layers, num_pairs, block_size)` 启动，查出 `pos_old` 和 `pos_new` 两行直接拼出差角三角函数：

$$
\begin{aligned}
c_\Delta &= \cos b\cos a + \sin b\sin a,\\
s_\Delta &= \sin b\cos a - \cos b\sin a.
\end{aligned}
$$

读出旧块里的那对数值 $$(x, y)$$，旋转后写入目标块：

$$
(x', y') = (x c_\Delta - y s_\Delta,\; x s_\Delta + y c_\Delta).
$$

用 $$(1, 0)$$ 从位置 1 搬到 0（$$\Delta = -\omega$$）校验符号，输出为 $$(\cos\omega,\; -\sin\omega)$$。Key 不参与旋转的尾维和整个 Value 原样拷贝。Worker 在融合核返回后调用了一次 `torch.cuda.synchronize()`，搬运与同步开销都会计入首字延迟。

按 64 层、8 个 KV 头、头维 128、BF16 计算（全模型逻辑口径，不计并行切分与副本），单个 token 的 KV 容量为：

$$
2 \times 64 \times 8 \times 128 \times 2 = 262{,}144\ \text{bytes}\ (256\ \text{KiB}).
$$

命中的 1,888 个 token 占 **472 MiB**。从源块读出再写入目标块，对应 **944 MiB** 的逻辑读写量（实际 HBM 流量受缓存命中与访存事务影响，需要 profiler 测量）。整条新请求依然占用 **512 MiB** KV 显存；只要另一条并发请求把同一段历史拼在不同偏移上，按拷贝路径也必须另配目标块。

开启后面的混合模式（`boundary = 8`）后，层 0 到 7 会对 2,048 行做完整稠密前向并写回全部 KV，刚搬完的 472 MiB 中有 $$472 \times 8 / 64 = 59\ \text{MiB}$$（逻辑读写量 118 MiB）立刻被覆盖。如果让搬运核按层范围跳过浅层，需要同时满足几个条件：仅在动态边界模式生效，静态模式（`boundary = -1`）必须全拷；第 8 层自身仍需拷贝，因为本层只写回裁剪后的 224 行；在流水线并行（`PP > 1`）下要按全局层号过滤，不能对 Worker 本地拿到的 `attn_layers` 直接切片；存在跨层共享 KV 时还需核对写入方。

位置对上之后，误差并没有消失。把位置 495 在同一层、做 RoPE 之前的旧/新 Key 分别记为 $$k^{\rm old}$$ 和 $$k^{\rm new}$$，在相同标准 RoPE 频率下忽略舍入误差：

$$
\begin{aligned}
\hat k_{\rm copy} &= R_{-32} R_{527} k^{\rm old} = R_{495} k^{\rm old},\\
\hat k_{\rm full} &= R_{495} k^{\rm new},\\
\hat k_{\rm copy} - \hat k_{\rm full} &= R_{495}(k^{\rm old} - k^{\rm new}).
\end{aligned}
$$

正交旋转保持欧氏距离。Qwen3 第 0 层在进 Attention 前，相同 token 从同一个 embedding 出发；但从第 1 层起，上一层 Attention 已经把前文混进了 hidden state。新旧上下文不同时，不仅未旋转的 Key 会漂移，从未旋转的 Value 也会一起偏离。

[论文 Table 2](https://arxiv.org/pdf/2606.01751v2#page=20) 的 RULER 16K（Qwen3-32B，约 4K 一段）能看出这种误差在不同任务上的分化：

| 方法 | 常见词提取 CWE | 变量追踪 VT |
| --- | ---: | ---: |
| 全量重算 | 0.97 | 1.00 |
| 直接复用（naive reuse） | 0.95 | 0.45 |
| CacheBlend | 0.96 | 0.66 |
| SparseX（未开 hybrid） | 0.98 | 0.84 |
| SparseX（开启 hybrid） | 0.99 | 1.00 |

词频提取（CWE）上直接复用只掉 2 个点，变量追踪（VT）却从 1.00 跌到 0.45。[附录 B.3](https://arxiv.org/pdf/2606.01751v2#page=28)（p.28–29, Fig. 10）写明，VT 建缓存时已经把完整的 16K 赋值链连在一起读过，当时正文前面没有任务指令；第二阶段才在前面加上追踪变量的指令和目标初值，末尾再要求列出答案。直接复用把 16K 正文的 KV 冻结在了无任务指令的状态，末尾的问题仍然能读到完整赋值链，但正文里的中间表示已经固定，失去了结合新任务指令逐层更新的机会（论文未对任务前缀做单变量消融，55 个点里各项因素的占比尚不能拆分）。

## 四、Sparse-Q 与选择性重算

为了检验“KV 偏差”与“尾部 Query 注意力”两类选词信号在不同 prompt 布局下的稳定性，[论文 Fig. 5 和 Fig. 6](https://arxiv.org/pdf/2606.01751v2#page=12) 在 Qwen3-30B-A3B 上做了一组 NIAH 逐层探针：把提问从含答案的句子前面挪到后面，按 KV 偏差标出答案的红框层号从 **Layer 3 漂到 Layer 14**；改看尾部 Query 分配给各 Key 的垂直注意力分数，两种布局下标出的分别是 **Layer 7 和 Layer 6**。在因果掩码下，答案位置读不到排在后面的问题，而下游 Query 天生能看到全部历史（这组探针验证的是两类信号对布局的敏感性，不等同于对完整 CacheBlend 逐层筛选算法的反证）。

把 `--sparse-x-layer-boundary` 设为 8（0 起下标）。`GPUModelRunner` 看到动态边界已开启且存在段命中，会把调度器排进来的 160 个待算位置重新展开回 2,048 行，并在这一步按展开后的总行数检查 `max_num_batched_tokens`。层 0 到 7 跑完整 2,048 行稠密前向；第 8 层同样先对 2,048 行完成 `qkv_proj`、QK-Norm 和 RoPE，再进入 `sparse_q_vertical_selector.py`。

探针集由 `build_minference_judgement_mask` 从原始三态 mask（`-1` 前缀命中、`0` 段命中、`1` 需计算）构造：先剥离前缀 `-1`，从 `mask == 1` 出发清掉非前缀总长前 25%（按 `block_size` 向上对齐，本例清掉 `[0, 512)`，开头 64 行新指令出局）；再无条件将末尾至多 64 行置 1（覆盖日期与问题）；最后丢弃长度小于 32 的碎段（中间 32 行刚好保留）。结果 `judgement_mask` 留下 **96 个探针**（`[512, 544)` 与 `[1984, 2048)`）。

前一段 32 个探针只看得到 A，后一段 64 个能看到 A 和 B，因此位置 100 有 96 次曝光机会，位置 1,000 只有 64 次。记探针集合为 $$J$$，全局 Query 头数为 $$H$$，头维为 $$d$$（GQA 的 K 按对应 Q 头展开）：

$$
\begin{aligned}
z_{ij} &= \frac{\sum_{h=1}^{H} q_{ih}^{\mathsf T} k_{jh}}{\sqrt{Hd}}, \qquad
p_{ij} = \frac{\exp z_{ij}}{\sum_{t=0}^{i}\exp z_{it}}\quad (j\le i),\\
s_j &= \frac{\sum_{i\in J,\ i\ge j} p_{ij}}{\max(1,\;|\{i\in J:i\ge j\}|)}.
\end{aligned}
$$

打分时 Q、K 转成 FP32，Query 按 `q_chunk_size = 64` 切批（本例分 64 和 32 两批），`einsum("hcd,hld->cl", ...)` 先在本地沿头维求和，TP 大于 1 时跨卡 All-Reduce，之后再做缩放、因果遮罩和 softmax，保证各卡选块一致。

这里有三个实现细节值得留意：存在普通前缀命中时，打分只在非前缀切片上计算，softmax 分母从 `prefix_cached_len` 起算而非 0；除以 `exposure` 只校正可见次数，晚出现 Query 分母更长带来的概率稀释仍然存在，且高注意力分数只是相关性启发式，不保证等价于重算偏差最大；即使 `--sparse-x-vertical-select-ratio` 设为 0，`get_topk_token_indicies` 仍会完整执行 `estimate_vertical_key_scores`，直到 `select_top_blocks_from_scores` 算出预算为 0 块才返回空选集，拿 0 和 0.1 两组耗时相减测不出打分成本。

这份代码里常同时出现两个 `0.1`，作用时机完全不同：

- **模型内选块（`--sparse-x-vertical-select-ratio 0.1`）**：先看 `ratio = 0` 的基线，此时只保留 Overflow，三段新内容各向左右扩一块，得到 `[0, 80)`、`[496, 560)`、`[1968, 2048)` 共 **224 行**（14 块）。把比例改成 `0.1` 后，候选数按 `judgement_mask == 0` 计为 `2048 - 96 = 1,952`（含开头 64 行指令），块预算向下取整得 `floor(1952 × 0.1 / 16) = 12` 块。最终重算集是 Overflow 与 Top-K 的并集：

  ```python
  overflow_mask = apply_overflow_to_sparse_mask(mask, block_size=block_size)
  definitive_mask = overflow_mask.clone()
  definitive_mask[selected_topk_full == 1] = 1
  ```

  `select_top_blocks_from_scores` 排除了含探针的 6 块，Overflow 已有的 14 块中还有 8 块在候选池内。把这 8 块的分数排到最前，12 个名额只带来 4 个新块，共 **288 行**；把它们排到垫底，新增满 12 块，共 **416 行**。同一个 10%，两头可差出 128 行。

- **入口段首截断（`recompute_ratio = 0.1, max_recompute_tokens = 64`）**：它在查缓存之前通过 `_update_prefill_borders` 生效，对每个最外层复用段头部按比例向上对齐到块截出一截重算。A（448）段首截 48 token，查 `[112, 512)`；B（1,440）受上限 64 约束截 64 token，查 `[608, 1984)`。此时最多命中 `1,776` token，待算 `272` 个，在 `vertical_select_ratio = 0` 下 Overflow 后扩成 `[0, 128)`、`[496, 624)`、`[1968, 2048)` 共 **336 行**。两个 `0.1` 同时开启时，中间打分段长到 96 行，总探针升至 `160`，候选变为 `1,888`，模型内选块预算变为 **11 块**。而 `example_lme.py` 把全部历史包进一对标记，段首截断只会作用在整段历史开头一次，最多截 64 token。

如果不传启动参数，`ModelConfig` 默认 `sparse_x_layer_boundary = -1`、`sparse_x_vertical_select_ratio = 0.0`。这会走 `GPUModelRunner` 的静态分支，直接只算原始 `mask == 1` 的 160 行，不做前几层稠密计算，也不做 Overflow 和 Top-K，单凭 `-1` 还对应不上论文里标为 `w/o hybrid` 的实验结果。

## 五、虚拟子请求与 Attention 计算量

回到 `ratio = 0, recompute_ratio = 0` 的 224 行结果。第 8 层要算的位置分成三段不连续区间：`[0, 80)`、`[496, 560)`、`[1968, 2048)`，中间隔着 416 行和 1,408 行。

把三段 Q 拼成一个 `[224, H, d]` 的紧凑张量，第 79 行对应原位置 79，第 80 行立刻跳到原位置 496。如果把这 224 行 Q 当成一条序列，配上完整的 2,048 行 KV 送给 FlashAttention，张量形状完全合法，因果掩码却会算错。[FlashAttention](/Inside-FlashAttention/) 在 $$L_q \neq L_k$$ 时，把因果掩码对齐到矩阵右下角，第 $$i$$ 行 Query 能读到的最后一个 Key 下标为

$$
j_{\max}(i) = L_k - L_q + i.
$$

代入第 80 行得到 `2048 - 224 + 80 = 1904`：本该停在 A 末尾位置 496 的 Query，提前看到了 B 里大半篇内容。而代入最后一行第 223 行正好是 `2048 - 224 + 223 = 2047`，只检查末行可见范围会漏掉这个错误。

`qwen3.py` 的处理方式是把保留下来的有序位置按连续区间 `[s, e)` 切开，每一段当成一条独立的虚拟子请求，设 `q_len = e - s`、`seq_len = e`：

```python
for s, e in _split_contiguous_runs(kept_positions):
    q_len = e - s
    # ...
    v_q_lens.append(q_len)
    v_seq_lens.append(e)
```

再代回右下角对齐公式：

$$
j_{\max}(i) = e - (e - s) + i = s + i.
$$

局部第 $$i$$ 行的因果边界正好还原为原序列里的位置 $$s + i$$。中间段 `vReq 1`（`[496, 560)`）传给 FlashAttention 的长度对是 `q_len = 64, seq_len = 560`，局部第 0 行看到 `0..496`，第 63 行看到 `0..559`，不需要往这条子请求里塞前面 496 行 Query。

![三段 Query 打包后，三行块表指向同一份请求的 KV](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-6.png)

`_apply_runtime_sparse_metadata` 生成的元数据把读写分成两张表：`query_start_loc = [0, 80, 144, 224]`，`seq_lens = [80, 560, 2048]`。读历史用 `block_table`，通过 `v_to_real = [0, 0, 0]` 把 batch 第 0 条请求的块表 `B0..B127` 复制三行给 `vReq 0/1/2`，底层仍是一份物理 KV；写入用 `slot_mapping`，随 QKV 按 224 个下标做 `index_select`，紧凑张量第 80 行写回原位置 496 对应的槽（`B31` 首位）。

在这一层里，`FlashAttentionImpl.forward` 先调用 `reshape_and_cache_flash` 写入 224 行新 K/V，再调 `flash_attn_varlen_func`。因此原位置 496 看到的 497 对 KV 由三部分组成：`0..79` 是本轮刚写进 `B0..B4` 的 80 对，`80..495` 是 `B5..B30` 里从旧对话 A 搬来的 416 对，`496` 是自己刚写的 1 对。

Attention 和 `o_proj` 返回后，`Qwen3DecoderLayer` 在 `post_attention_layernorm` 之前用同一组 `selected_indices` 把 `residual` 也裁成 224 行，因此**第 8 层自身的 Attention、`o_proj` 和 MLP 已经按 224 行计算**（见 `qwen3.py:546-563`），第 9 层起连 `qkv_proj` 一起缩减，RoPE 继续沿用裁剪后的原序列 `positions`。各阶段的行数变化如下：

| 计算阶段 | 第 0–7 层 | 第 8 层 | 第 9–63 层 |
| --- | ---: | ---: | ---: |
| QKV 投影 | 2,048 | 2,048 | 224 |
| QK-Norm、RoPE | 2,048 | 2,048 | 224 |
| Attention Query | 2,048 | 224 | 224 |
| 输出投影（`o_proj`） | 2,048 | 224 | 224 |
| MLP | 2,048 | 224 | 224 |

最后采样时，`_apply_runtime_sparse_metadata` 按真实请求累计保留行数减一写入 `_runtime_sparse_q_logits_indices`，Runner 取第 **223** 行算 logits，对应原位置 2,047（若沿用调度器的 160，取到的第 159 行对应原位置 1,983，刚好停在问题前面）。

把 Query 缩到 224 行（10.94%），后续层的线性投影与 MLP 计算量按比例缩减，但 Attention 和选择器本身的开销不能直接套用这个比例。原位置 $$i$$ 可见 $$i + 1$$ 个 Key，单头下保留集合 $$\mathcal Q$$ 的逻辑 QK 位置对数为 $$C(\mathcal Q) = \sum_{i\in\mathcal Q}(i+1)$$：`[0, 80)` 为 `3,240`，`[496, 560)` 为 `33,824`，`[1968, 2048)` 为 `160,680`，合计 `197,744`（尾部 80 行占了 81.3%；若把 224 行全移到尾部 `[1824, 2048)`，对数会升至 `433,776`，占全量的 20.67%）。

再把 Sparse-Q 选择器放进来对比：按 `sparse_q_vertical_selector.py:123-135`，选择器分两批计算（`64 × 2,048` 与 `32 × 2,048`），每批都先和全部 2,048 个 Key 做点积，再施加因果遮罩，两批累计生成 196,608 个分数：

| 计算路径 | 逻辑位置对数量 | 占完整因果 Attention 比例 |
| --- | ---: | ---: |
| 完整因果 Attention | 2,098,176 | 100.00% |
| Sparse-Q 选择器打分（两批对全 Key 点积再遮罩） | 196,608 | 9.37% |
| 裁剪后的单层主 Attention | 197,744 | 9.42% |

选择器生成的分数数量已经达到裁剪后单层主注意力可见位置对数的 **99.4%**。两边的头归约方式、数据类型（FP32）、是否做 Value 聚合以及 kernel 实现都不同，不能直接据此换算耗时；但这个对比说明了边界层架构的核心摊销逻辑：选择器只在第 8 层运行一次，选出的结果从第 8 层一直用到第 63 层，共覆盖 56 层 Attention。另外，尾部子请求 `vReq 2` 仍需遍历全部 2,048 个位置的 KV，若开启 `ratio=0.1` 拆出十余条短子请求，靠后的各段都会重复读取前缀 KV，实际 HBM 流量与 L2 命中取决于 kernel 分块和调度，不能由 9.42% 直接反推。

## 六、论文实验效果与性能口径

看 [论文 Table 1](https://arxiv.org/pdf/2606.01751v2#page=19) 在 8×RTX 4090、vLLM v1 0.11.0、GPT-5.1 评分下的多轮长对话结果：

![多轮长对话（Table 1）质量与对数 TTFT 的 Pareto 权衡](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261123-4.png)

其中 Qwen3-32B 在 LOCOMO 上的完整对照如下：

| 方法 | 首 token 延迟（TTFT） | 得分 |
| --- | ---: | ---: |
| 全量重算 | 9.23 s | 0.68 |
| 直接复用（naive reuse） | 0.48 s | 0.54 |
| EPIC | 0.59 s | 0.55 |
| CacheBlend | 1.32 s | 0.60 |
| SparseX（未开 hybrid） | 0.66 s | 0.64 |
| SparseX（开启 hybrid） | 0.87 s | 0.67 |

开启 hybrid 的 SparseX 将 TTFT 降至全量重算的 **9.43%**（约 **10.6 倍**加速），得分从 0.68 到 0.67；相对直接复用多花 0.39 秒，把得分从 0.54 拉回 0.67。在 Qwen3-30B-A3B-Instruct-2507 上，LongMemEval 的上下文更长，开启 hybrid 相比未开多花了 0.98 秒（1.15 s → 2.13 s），得分从 0.56 到 0.60（全量重算 15.58 s、0.56）。[多智能体实验（Table 3）](https://arxiv.org/pdf/2606.01751v2#page=21)只报告质量、未报告 TTFT，且部分任务有回落（如 Qwen2.5-72B 在 MAD 的 GPQA 上，Vanilla 为 47.32，开启 hybrid 为 44.42）。

把全量重算的 9.23 秒平均分给 64 层，每层约 144 毫秒。按前文第 8 层切换（12.5%，落在论文 §3.4 给大模型 10%–15% 的经验范围）粗算，仅前八层就要约 **1.15 秒**，已超过整条请求的 0.87 秒；表里开启 hybrid 比未开也只多了 0.21 秒。这种均摊包含了非层开销且假设各层耗时相同，不能当作严格下限，但它说明一点：Table 1 并未给出对应的精确边界层号、选块比例、TP 度数和代码提交，本文用 SparseX vLLM 0.11.0 实现走查的 `boundary=8` 只能验证当前代码路径，无法反推 0.87 秒的运行配置。

另外，论文实验分两轮，第一轮建缓存的开销没有计入 Table 1 的 TTFT。落到实际服务里，收益取决于历史 KV 是否已在之前的在线对话中自然产生，或者能否被后续多次查询反复摊销；如果每次都是冷启动从数据库捞出历史、发一轮 `max_tokens=1` 预热、问完一句就结束，两轮合计的时间未必合算。

## 七、代码实现的工程边界与并发问题

对照本文核对的 SparseX vLLM 0.11.0 完整调用链，有几处上线前必须先处理的缺陷与限制。

### 采样下标错位与无钩子模型

末层能否采对第一个 token，取决于原末尾位置是否留在保留集里，以及 Runner 是否拿到了更新后的下标。

第一种情形发生在**末尾全为段缓存命中**时。假如一条 2,048-token 请求只有 `[0, 64)` 和 `[512, 544)` 为新内容、尾部 `[544, 2048)` 全命中段缓存，`build_minference_judgement_mask` 会把末尾 64 行置 1，但 `select_top_blocks_from_scores` 用 `~judge_blocks` 排除了所有含探针的块，因此 Top-K 选不到这 64 行，Overflow 又够不到末尾。

`qwen3.py:179-180` 有一条 `keep_local_idx.numel() == 0` 时退回全选的保护分支，但只要前面已有非复用区间让保留集非空（本例已有 144 行），就不会触发兜底，最终保留的最后一个位置停在中间（如 559，开了 `ratio=0.1` 最多也到 1,983），采样下标指向了错误位置。这与 [论文 Algorithm 1](https://arxiv.org/pdf/2606.01751v2#page=26) 在尾部全复用且缺少可见 Sparse-Q 时把尾部兜底集直接并入重算集不同。常规对话因模板追加了 generation prompt，尾部通常落入非复用块，但仅靠 `add_generation_prompt=False` 也不是充分触发条件，还需同时满足末块实际命中虚拟缓存、距上一个非复用段超过 1 块且前面保留集非空。

第二种情形发生在**所有非前缀行都被保留且连续**时。`qwen3.py:449-453` 只在 `selected_indices.numel() < positions_for_rope.shape[0] or has_disjoint_runs` 为真时才重写元数据。如果一条 128-token 请求中间 `[48, 80)` 命中（调度 96 行），两端 Overflow 恰好把空洞填满，模型不写 `_runtime_sparse_q_logits_indices`，Runner 会沿用调度阶段算出的 `96 - 1 = 95` 而非 `127`。同样的错位也影响无钩子模型：这份代码的运行时裁剪**仅接入稠密版 `qwen3.py`**，`qwen3_moe.py`（正是 `example_lme.py` 写的 30B-A3B）、`qwen2.py` 和 `llama.py` 都没有剪枝钩子，强开 `boundary >= 0` 会让 Runner 展开输入却沿用旧采样下标。

### 混批时的 `delta` 串用

`scheduler.py` 在遍历 waiting 队列时反复覆写局部变量 `delta`，循环结束后再遍历 `scheduled_new_reqs`，把同一个 `delta` 传给每条请求的 `NewRequestData.from_request` 计算普通前缀长度：

```python
N = request.num_computed_tokens - delta
request.prompt_token_ids_q_mask[:N] = [-1] * N
```

只要同一步混入两条虚拟命中长度不同的新请求（例如前面算过的 1,888 和 1,776；若将一条 SparseX 请求排在 `delta = 0` 的普通请求之前，前者也会误用到 `delta = 0`，而反过来普通请求在前时不进入 `is_sparse_q` 的 mask 构造分支），先入队的 SparseX 请求就会拿到后入队请求的 `delta`：

| 首条请求自身命中 | 误传入的 `delta` | `N` | 赋值后的 mask 行为 |
| ---: | ---: | ---: | --- |
| 1,888 | 1,888 | 0 | 正常，长度 2,048，无前缀 `-1` |
| 1,888 | 1,776 | +112 | 前 112 位误标 `-1`，Runner 从 112 起算，`[0, 64)` 既无段拷贝又缺少本轮前向写入 |
| 1,776 | 1,888 | −112 | `mask[:-112] = []` 删掉前 1,936 项，长度截为 112，进 Runner 在 `assert plen == len(mm)` 报错 |

在 `N = +112` 的路径下，已确认 `[0, 64)` 缺少本轮写入（未在 GPU 上检查这些物理槽里的具体内容）；而在 `N = -112` 的路径下，Python 负切片会直接把 mask 长度截短触发崩溃。此外查缓存在分配物理块之前执行，最后一次写 `delta` 的请求即使因显存不足没进本轮 batch，也会改写前面入选请求的 `delta`。把 `delta` 按 `request_id` 存下来即可修复。

### 源块生命周期与其他实现约束

普通前缀命中后，`allocate_slots` 会调用 `block_pool.touch()` 把 `ref_cnt == 0` 的块从空闲队列摘出；而 `normal` 池的虚拟命中源块在这份代码里没有对应的引用保护。显存紧张时，同一步内给当前或同批其他请求分配目标块，可能把仍在空闲队列中的源块弹出来当作另一对拷贝的目标块——分配只动 CPU 记录，真正可能发生竞争是在融合核并行执行时（如 `17 → 42` 与 `9 → 17` 同批启动）。`frozen` 块因 `is_frozen=True` 不回空闲队列，不受该路径影响。

这份代码另外几处硬约束：

- **调度与后端**：`EngineCore.step_with_batch_queue()` 未调用 `sparsex_call_rope_realign` RPC；两条 Sparse-Q 路径仅支持 FlashAttention 与 `FP32/FP16/BF16` KV，不支持 FlashInfer、DBO 和 FP8 KV；Chunked Prefill 下如果请求实际发生分块，导致首步已分配块数与完整命中 mask 长度不一致，会在 `output.py:59` 触发断言失败。
- **入口与缓存池**：`prompt_logprobs` 非空或 `enable_caching=False` 时 `get_computed_blocks` 返回 2 元组而调度器固定解包 3 元组；首个 SparseX 请求未传 `chat_template_kwargs` 会因 `None.get()` 抛 `AttributeError`，且 `_IM_END` 仅在 `enable_thinking=False` 时初始化；Frozen Pool 未实现论文 §4.1 所述的 90% 水位自动淘汰，目前仅支持以 `"DELETE ALL FROZEN BLOCKS"` 全量解冻；`example_lme.py` 缺少 `utils.prompts` 和 `NOTE` 定义，需补齐后才能运行。

## 八、从私有块拷贝到共享基块与 Copy-on-Write

从架构角度看，SparseX 当前的 vLLM 集成用**拷贝到私有块再旋转**换取了不改 FlashAttention 内核、沿用 PagedAttention 块管理和快速与 Prefix Cache 共存。代价在于：当多个并发请求把同一段历史拼在不同偏移上时，每个请求都要派生各自的物理副本，KV 显存占用与搬运读写量都会随并发度和复用长度线性增长（具体拐点取决于硬件显存容量、带宽与工作负载，论文未给出并发和长度扫描数据）。

如果往下一代零拷贝共享演进，一个方向是在块池里存储做 RoPE 之前的原始 Key。Attention kernel 读取共享块时，按当前请求里的逻辑位置现场完成旋转（$$K_{\mathrm{new}} = R_{\mathrm{new}} K_{\mathrm{raw}}$$，区别于在已旋转缓存上做差角旋转的 $$R_{\mathrm{new}-\mathrm{old}} K_{\mathrm{old}}$$），这样同一份物理 KV 就能通过引用计数映射到多个不同位置。

但只把旋转下沉到 kernel 还不够。只要后续层仍然做选择性重算，就必然遇到写入冲突：请求 A 选中重算第 31 块，请求 B 继续复用第 31 块时，A 不能原地改写公共块，系统还需要配一套类似 **Copy-on-Write（共享基块 + 请求私有覆盖块）** 的块管理机制。而且存未旋转 Key 只解决了位置变换，上下文改变引起的 hidden state 漂移依然存在，同时还会打破与原生 Prefix Cache 旋转后 Key 布局的直接兼容并引入自定义算子维护成本。是否值得为消除拷贝跨过这道门槛，取决于具体业务里长共享段的并发复用密度。
