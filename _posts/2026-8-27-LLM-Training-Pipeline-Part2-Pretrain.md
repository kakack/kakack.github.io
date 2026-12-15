---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（二）：预训练的目标、配方与 Loss Spike
date: 2026-8-27
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

[Llama 3](https://arxiv.org/abs/2407.21783) 405B 的训练报告里，8,192 张 H100 跑 8K 序列时，MFU 是 43%。可把 [Meta 模型卡](https://huggingface.co/meta-llama/Llama-3.1-405B#hardware-and-software)里的 3,084 万 GPU 小时和论文里的 15.6 万亿 token 放到一起，按 $$C \approx 6ND$$ 反推，只得到 34.5%。差的这八个多百分点，能全算在集群停机头上吗？

先得知道两个数字各自数了什么。单步的有效目标 token 数决定梯度怎么平均，累计训练 token 数和 GPU 小时决定怎样估算吞吐；遇到一次 loss 跳变，还得知道这一步到底喂了哪些文档、从哪份状态开始重放。预训练的目标本身很窄——读到 $$x_{\le t}$$，预测 $$x_{t+1}$$，最小化负对数似然。从[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)冻结 tokenizer、切好 packed sequence 并留出可反查文档的 manifest 起，本文沿一个 step 的分布式分母、Scaling Laws 与 $$\mu\mathrm{P}$$、Dense 与 MoE 的梯度落点、学习率日程与从 AdamW 到 Muon 的分歧、FP8 硬件累加与算力账，最后落到 Loss Spike 的 2×2 重放归因和四类数值旋钮。分布式张量切分已在[《并行策略到底在切什么》](/What-Each-Parallelism-Actually-Shards/)拆过，退火数据升配与长上下文续训留给[第三篇](/LLM-Training-Pipeline-Part3-Midtraining/)。

<!-- more -->

---

## 一、一个 step 里，前向、反向和分布式分母

![一个预训练 step 的前向主流程与梯度回传](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-1.png)

*图 1：一个 training step。实线是前向和权重更新，虚线是回传梯度。AdamW 用虚线边框，表示优化器状态常驻显存，但不在前向计算图上。*

### 1.1 前向与损失

前向路径是：

$$
h_0 = \mathrm{Emb}(x)
$$

$$
h_{\ell} = h_{\ell-1} + \mathrm{Block}_{\ell}(h_{\ell-1})
$$

$$
z = W_{\mathrm{head}} h_L
$$

$$
\mathcal{L} = -\frac{1}{\lvert\mathcal{T}\rvert}\sum_{t \in \mathcal{T}} \log \bigl[\mathrm{softmax}(z_t)\bigr]_{x_{t+1}}
$$

全系列采用显式 causal shift 记法：位置 $$t$$ 的隐藏状态已读到 $$x_{\le t}$$，输出的 logit $$z_t$$ 预测下一个 token $$x_{t+1}$$（[第四篇](/LLM-Training-Pipeline-Part4-SFT/)的 SFT 掩码也沿用同一套坐标）。$$\mathcal{T}$$ 是 shift 之后实际参与交叉熵的位置集合——对长度为 $$S$$ 的序列，在同一窗口内做 shift 时有效预测位最多只有 $$S-1$$ 个（若管线独立提供下一 token 标签序列，则可满 $$S$$ 个目标），预训练里通常是其中除 padding 与跨文档边界之外的全部位置。PaLM 明确关闭 label smoothing，主损失就是平均负对数似然，外加后面会讲的 z-loss。

### 1.2 分母，以及多卡 DDP 里的梯度缩放

交叉熵的分母直接决定了第六节诊断信号的基线。token-mean 按 shift 后有效目标 token 数平均；sequence-mean 先在每条序列内平均，再在 batch 上平均，短序列里每个 token 的梯度权重更大。梯度累积时如果对每个 micro-batch 先取 mean 再相加，有效目标少的那一份会被静默放大。正确的做法是把所有 micro-batch 的 token 损失之和累加起来，最后除以全局有效目标数。

把梯度累积的 $$K$$ 个 micro-batch 和数据并行的 $$R$$ 个 rank 都写出来。记第 $$k$$ 个 micro-batch 在第 $$r$$ 个 rank 上 shift 后的 token 损失之和为 $$S_{k,r}$$，有效目标数为 $$n_{k,r}$$，全局有效目标总数为 $$N = \sum_{k=1}^{K}\sum_{r=1}^{R} n_{k,r}$$。一次参数更新对应的全局损失是

$$
\mathcal{L} = \frac{1}{N}\sum_{k=1}^{K}\sum_{r=1}^{R} S_{k,r}
$$

落到分布式实现时，有一个极容易漏掉的因子：**PyTorch 默认的 `DistributedDataParallel`（DDP）在反向同步梯度时，会对 $$R$$ 个 rank 的梯度取平均（即除以 $$R$$）**（见 [PyTorch DDP 文档](https://docs.pytorch.org/docs/2.9/generated/torch.nn.parallel.DistributedDataParallel.html)）。

假设这一步已经跨 rank、跨累积步提前 `all_reduce` 出了全局有效目标数 $$N$$（只需统计 `labels[:, 1:] != -100`，前向之前即可算完；当某个 micro-batch 恰好全为 `-100`、本地 $$n_{k,r}=0$$ 时，只累加 $$0$$ 损失而不做本地除法，避免 `0/0` 产生 NaN，只要全局 $$N \gt 0$$ 即可安全回传）。在默认 DDP 且训练框架未做额外缩放时，每个 rank 在第 $$k$$ 个累积步反向传播的标量必须是

$$
\tilde{\mathcal{L}}_{k,r} = \frac{R \cdot S_{k,r}}{N}
$$

前 $$K-1$$ 个累积步可在 `model.no_sync()` 下本地累加，最后一步由 DDP 对 $$R$$ 个 rank 的梯度做平均，乘上去的 $$R$$ 与 DDP 的除以 $$R$$ 正好消掉，最终每个参数收到的梯度严格等于 $$\nabla_\theta\mathcal{L}$$。反过来，如果所用框架或自定义通信钩子已经替你处理了 $$R$$ 或累积步数 $$K$$，就不能再重复乘除。

最直接的验收方式是直接比梯度，而不是盯打印出来的 `loss`：固定随机种子，构造有效目标数分别为 `12` 和 `3` 的两个分片（并覆盖某个累积步全为 `-100` 的空分片边界），以单进程拼接后的全局 token-mean 梯度为基准，核对按 $$R\cdot S_{k,r}/N$$ 同步平均后在浮点误差内一致，而「各 rank 先 mean 再平均」明显偏离。完整验算见 [DDP 梯度验证脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_ddp_token_mean.py)（支持纯 Python 标准库等价测试，也支持 `torch >= 2.1` 下的 `--real-ddp` 两进程 CPU Gloo 实测）；在仓库根目录直接运行下面这段单坐标对比即可复现差异：

```python
from scripts.verify_ddp_token_mean import _make_dataset, _softmax_ce_grad_sum as grad_sum

W, X0, y0, X1, y1 = _make_dataset()                  # rank 0: 12 个有效目标；rank 1: 3 个
_, N, g = grad_sum(W, X0 + X1, y0 + y1)              # 单进程拼接基准，全局有效目标 N = 15
_, n0, g0 = grad_sum(W, X0, y0)
_, n1, g1 = grad_sum(W, X1, y1)
a, b = g0[0][0], g1[0][0]                            # 取权重 [0][0] 坐标直接对比
print(
    f"{g[0][0] / N:.8f}",                            # -0.01700151（单进程全局基准）
    f"{(2 * a / N + 2 * b / N) / 2:.8f}",            # -0.01700151（DDP 乘 R 除 N 后取平均）
    f"{(a / n0 + b / n1) / 2:.8f}",                  # -0.02652340（各卡先 mean 再平均，已拉偏）
)
```

如果两个 micro-batch 分别有 4,000 和 400 个有效目标，各自先平均再合并，后者每个 token 的权重就是前者的 10 倍。预训练里序列大多打满，这个偏差平时藏得深；但在最后一个不满的 batch、长度分桶后的短序列桶，以及[第四篇](/LLM-Training-Pipeline-Part4-SFT/)掩掉 prompt 之后的 SFT 里，它会立刻把梯度拉偏。

### 1.3 反向与常驻状态

单个未归约交叉熵对 logit 的导数是 $$\mathrm{softmax}(z) - y$$；套上全局平均分母 $$N$$ 后，每个有效预测位传回 $$(\mathrm{softmax}(z) - y)/N$$，被忽略的位置为 $$0$$。这份梯度先穿过 LM head，再穿过每一层的 attention 和 FFN（或 MoE 专家），最后到达 embedding。AdamW 用这份梯度更新优化器状态里的动量和方差，再写回权重。因此常驻显存里有三份不同的东西：计算用的低精度权重、FP32 master weight，以及优化器状态（默认 FP32，DeepSeek-V3 等配方会压到 BF16）。

Activation checkpointing 不改变梯度回传的方向，只把「前向保存下来的激活」换成「反向时重算」。它省的是层间激活显存，不省参数，也不省 `[B, S, V]` 的 logits 工作区——我们在[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)里测过，开启整层重算能把驻留激活压掉 95% 以上，但也会把总计算量从 $$3F$$ 推到 $$4F$$，把硬件 MFU 的理论上限直接锁在 75%。

### 1.4 必须和 loss 绑在一起记的七个字段

图 1 没有画 batch 指纹。它不参与梯度，但 spike 发生时，没有它就无法把一次跳变指回[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)的 manifest。日志里至少要把下面七项绑在同一个 step 下：

<div style="overflow-x:auto" markdown="1">

| 字段 | 记什么 | 第六节哪一步用它 |
|---|---|---|
| `step`、`loss` | 更新步数；按 1.2 节口径归一的损失 | 判断跳变是否自行恢复 |
| `n_valid_tokens` | 这一步的全局有效目标 token 数 | 排除「只是分母变了」 |
| `global_grad_norm` | 裁剪**之前**的全局梯度范数 | 领先信号；裁剪后的值会把尖峰压平 |
| `emb_grad_norm` | embedding 参数的梯度范数 | 定位 embedding 梯度爆发 |
| `max_attn_logit` | 各层注意力分数的最大值 | 定位 attention logit 失控 |
| `output_log_z` | 输出 logits 的 logsumexp 均值 | 定位 LM head 尺度漂移 |
| `batch_digest` | 本步消费的 shard、偏移与文档 ID 摘要 | 精确重放同一批数据，指回 manifest |

</div>

`global_grad_norm` 必须记在裁剪之前——裁剪后的范数被硬截在上界上，真正的尖峰会在监控面板里彻底消失。

---

## 二、Scaling Laws 决定的是搭配，不是魔法比例

![同一笔训练算力下的 compute-optimal 与 inference-optimal](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-2.png)

*图 2：左图橙点是固定 FLOPs 下验证 loss 的最低点；右图绿点故意离开最低点，用更多 token 换更小尺寸以压低线上推理成本。曲线为示意图。*

### 2.1 一笔预算，两种花法

训练一个稠密 Transformer 的计算量可近似为

$$
C \approx 6ND
$$

其中 $$N$$ 是参数量，$$D$$ 是训练 token 数：前向每个参数每个 token 约 2 次浮点运算，反向约 4 次。这个近似不含注意力中随序列长度平方增长的 $$S^2$$ 项，在 4K–8K 短序列下误差很小，推到 128K 以上就不能忽略。拿 Llama 3 405B 验一遍：$$6 \times 405\times 10^{9} \times 15.6\times 10^{12} \approx 3.79\times 10^{25}$$ FLOPs，和报告给出的 $$3.8\times 10^{25}$$ 吻合。

[Kaplan 等（2020）](https://arxiv.org/abs/2001.08361)的拟合让参数量比数据量涨得更快；[Chinchilla（2022）](https://arxiv.org/abs/2203.15556)在等算力下重新扫描，得到参数和 token 大致同比缩放，常用的记忆点是约 **20 token/参数**。但这只是他们的数据、tokenizer 和训练日程下的最低点，不是物理常数。到 2025–2026 年，公开前沿预训练的语料规模已经推到三十万亿 token 量级：[Qwen3](https://arxiv.org/abs/2505.09388) 预训练用了约 **36T** token，[DeepSeek-V4](https://arxiv.org/abs/2606.19348) 的 V4-Flash 和 V4-Pro 分别训了 **32T** 和 **33T** token（MoE 的总参数与激活参数不能直接套在稠密 Chinchilla 轴上，见 2.3 节）。数据洗得越干净、线上服务调用量越大，预算分配就越倾向于“更多 token”。

### 2.2 Llama 3 的 isoFLOP，以及推理账本的带宽前提

Llama 3 团队没有直接套 20 token/参数，而是在 $$6\times 10^{18}$$ 到 $$10^{22}$$ FLOPs 之间做 isoFLOP：每个预算训若干尺寸，用二次曲线找验证 loss 最低点，再拟合最优 token 数随预算的幂律。拟合出的指数约为 **0.53**（正好 0.5 才是严格同比缩放）。把这条线外推三个多数量级到 $$3.8\times 10^{25}$$ FLOPs，建议配置是约 402B 参数配 16.55T token，最终落地为 405B 与 15.6T（约 38.5 token/参数）。

那次实验里有两个常被讲丢的结论：

1. **预算越大，最低点附近越平。** 旗舰尺寸对小幅对调 $$N$$ 和 $$D$$ 不敏感，所以 405B 落在“在自身 scaling law 下近似 compute-optimal”的宽谷里。
2. **8B 和 70B 是故意训过最低点的。** 如果把整个生命周期内线上服务的总 token 量记为 $$D_{\mathrm{inf}}$$，仅按算力粗算，每生成或处理一个 token 约需 $$2N$$ FLOPs，全周期算力账是

$$
C_{\mathrm{total}} \approx 6ND + 2ND_{\mathrm{inf}}
$$

一旦 $$D_{\mathrm{inf}} \gt 3D$$，推理开销就会压过训练（[Sardana 等，2024](https://arxiv.org/abs/2401.00448)）。更现实的账其实比 $$2ND_{\mathrm{inf}}$$ 还要偏向小模型：**线上自回归 decode 往往受 HBM 显存带宽而非算力限制**——每吐一个 token，显卡都要把整份模型权重和不断拉长的 KV Cache 从显存搬一遍。随着长上下文和长思维链成为常态，缩小 $$N$$（以及用 GQA / MLA 压缩 KV Cache）省下来的不仅是 FLOPs，更是直接决定延迟与并发上限的显存容量和带宽。

### 2.3 坐标轴里的“参数量”与两步外推

上述拟合里的 $$N$$ 默认是每个 token 都参与计算的稠密参数。MoE 的总参数和激活参数必须拆开记账：DeepSeek-V3 总参数 671B、每 token 激活约 37B；[Kimi K3](https://arxiv.org/abs/2607.24653) 总参数 2.8T、每 token 激活约 104B。拿总参数直接套稠密 Chinchilla 轴没有意义，训练计算量跟的是激活参数，而显存容量和通信瓶颈跟的是总参数与专家切分。

另外，Scaling Law 直接拟合的是验证 loss，不是离散的 benchmark 准确率。拿一道两项概率归一的二选题来说，正确选项概率从 0.26 升到 0.49，准确率纹丝不动，越过 0.50 才突然跳一格；换成四选一，只要正确选项的分数排第一，哪怕概率不到 0.5，模型也能答对。Llama 3 因此拆成两步：先在 compute-optimal 模型群上，把下游任务正确答案的负对数似然与 $$\log(\mathrm{FLOPs})$$ 做线性外推；再把负对数似然经一条 sigmoid 映射到准确率，拟合 sigmoid 时还并入了算力更高的 Llama 2 以补齐曲线上升段。这套两步法能跨四个数量级帮团队选模型尺寸，但不能代替[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)里的受控数据消融。

### 2.4 跨尺度超参迁移（$$\mu\mathrm{P}$$）能帮什么，不能保证什么

尺寸定下来之后，下一个立刻卡住工程的问题是：你不可能在 405B 或 671B 上网格搜索学习率。**[$$\mu\mathrm{P}$$（Maximal Update Parametrization，Yang 等，2022）](https://arxiv.org/abs/2203.03466)** 提供了一条理论自洽的解法：随着隐藏宽度 $$d$$ 放大，按特定幂次缩放初始化方差与逐层学习率（例如在 Adam 类优化器下，隐藏层矩阵的学习率随 $$1/d$$ 缩小、输入层与输出层分别按不同规则缩放），使得各层激活更新量在宽度趋于无穷时保持 $$O(1)$$，从而把小代理模型上扫出的最优学习率直接迁移到大宽度模型上。

但工程上不要把 $$\mu\mathrm{P}$$ 当成唯一共识。[Everett 等（2024）](https://arxiv.org/abs/2407.05872) 在系统对照多种参数化与优化器后发现，标准参数化（Standard Parameterization）只要配上恰当的逐层学习率缩放，同样能实现跨宽度超参迁移，在多组实验里表现并不输给 $$\mu\mathrm{P}$$。从公开报告看，Llama 3、DeepSeek-V3/V4、Qwen3、Kimi K2/K3 都没有声明在旗舰预训练中采用完整的 $$\mu\mathrm{P}$$，多数团队仍在结合代理模型小规模扫描、经验缩放律，以及下一节会提到的优化器更新幅度重缩放来定学习率。

---

## 三、架构里，真正改训练的是“梯度落到谁身上”

现代大语言模型的主干高度趋同：Pre-Norm、RMSNorm、RoPE、SwiGLU、注意力分数除以 $$\sqrt{d}$$。但纯 Pre-Norm 在堆到几十上百层后有一个隐蔽代价——每层残差支路直接相加，深层激活方差会随层数不断膨胀，反过来压缩后续层相对主干的更新比例。工程上常见的应对有两类：一是初始化阶段把每个块的输出投影按 $$1/\sqrt{2L}$$ 缩小；二是直接改归一化位置，例如 [Gemma 2](https://arxiv.org/abs/2408.00118) 在注意力与 FFN 的输入前和输出后各放一层 RMSNorm（常称 Peri-LN），[OLMo 2](https://arxiv.org/abs/2501.00656) 则采用 Post-Norm 变体与 QK-Norm，把每层注入残差流的幅值硬锁在可控范围内。

这些改动都在管数值尺度，但它们没有改变「每个 token 更新整块 FFN」这件事。真正改变梯度流向的，是 Dense 到 MoE 的切换。

![Dense 与 MoE 的梯度落点](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-4.png)

*图 3：Dense 的 MLP 参数每个 token 都会看到梯度。MoE 只有被路由命中的专家收到该 token 的梯度；共享专家不走 Router，每个 token 都经过。*

### 3.1 DeepSeek-V3 的 MoE 配置

拿 [DeepSeek-V3](https://arxiv.org/abs/2412.19437) 当具体参照：61 层、隐藏维度 7168；**前三层仍是稠密 FFN**，其余 58 层为 MoE；每层 1 个共享专家 + 256 个路由专家，每个 token 激活 8 个路由专家。总参数 671B，每 token 激活约 37B。算力和激活显存跟 37B 走，显存容量与专家并行通信跟 256 路路由走。

早期 Switch / GShard 用 capacity factor 把超出容量的 token 直接丢掉；DeepSeek-V3 没有 capacity factor，也不做 token dropping，每个 token 都走完 top-8 路由专家和共享专家。为了在训练部署中把跨机 InfiniBand 通信压在最多 $$M=4$$ 个节点内，它引入了分组受限的 **node-limited routing**：把 256 个路由专家分成 8 组（每组 32 个；训练部署按节点映射分组，推理部署中的逻辑组则不必一一对应物理节点），每个 token 只在得分最高的最多 4 个组内挑 top-8。这是一道通信边界，不是丢弃 token。

### 3.2 路由、无辅助损失均衡与 2026 年的演进

写成一个 MoE 层：输入 $$u_t$$ 是第 $$t$$ 个 token 进入该层 FFN 之前的表示，$$e_i$$ 是第 $$i$$ 个路由专家的中心向量。路由与门控按[官方 `Gate.forward` 实现](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L540-L556)分三步走完：

1. 先算并保存原始亲和分 $$s_{i,t} = \mathrm{Sigmoid}\big(u_t^{\top} e_i\big)$$。
2. **选人看 $$s_{i,t} + b_i$$**：给每个路由专家加上不进计算图的偏置 $$b_i$$，每组按 $$s_{i,t} + b_i$$ 的组内前两名之和打分并选出前 4 组，把这 4 组的候选专家合并后再按 $$s_{i,t} + b_i$$ 选出 $$K_r = 8$$ 个专家。
3. **算权重回到原始 $$s_{i,t}$$**：仅对选出的这 8 个专家取原始 $$s_{i,t}$$，在彼此之间归一化后再乘 `routed_scaling_factor = 2.5`（见 [DeepSeek-V3 `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)）得到门控值 $$g_{i,t}$$，未选中的专家 $$g_{i,t} = 0$$。该层输出为：

$$
h_t = u_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(u_t)
$$

梯度落点需要把**专家 FFN 权重**和**路由器中心 $$e_i$$**分开看：对这一个 token，$$g_{i,t}=0$$ 的未选中专家 FFN 不会收到主损失梯度，而被选中的 8 个专家既更新 $$\mathrm{FFN}^{(r)}_i$$ 参数，也经由 $$g_{i,t}$$ 把梯度传回对应的 $$e_i$$。未选中的中心 $$e_i$$ 虽然在序列级均衡项（按全体 $$s_{i,t}$$ 归一化）、优化器动量、权重衰减和偏置调整下不会字面意义上“永久不动”，但 Top-k 离散选择本身不传梯度，一旦缺少有效均衡，冷门专家长期吃不到主损失 FFN 梯度，热门专家越训越强、冷门专家越落越远。

传统做法是在主损失上叠一条强负载均衡辅助损失，但它会和语言模型损失直接抢梯度。DeepSeek-V3 把 batch 级均衡移出梯度图：

- 偏置 $$b_i$$ 不参与反向传播，每步结束后按专家实际负载更新：过载减 $$\gamma$$，欠载加 $$\gamma$$（前 14.3T token $$\gamma=0.001$$，最后 500B 设为 0），只改“谁被选中”，不改乘进专家输出的门控权重。
- 只额外保留一条极弱的序列级均衡损失（$$\alpha = 10^{-4}$$，报告式 17–20），防止单条序列塌缩到少数专家，不负责拉满全 batch 均衡。

![DeepSeek-V3 的 MoE 路由：选人看 s+b，门控只用 s](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-7.png)

*图 4：DeepSeek-V3 的一个 MoE 层。实线是前向数据流与路由选择；bias 那条虚线不是梯度，它在优化器之外按每步负载更新，只进分组 Top-8 比较，门控权重仍取原始亲和分 $$s$$。*

DeepSeek-V3 在小模型上对比过三种方案：1B 规模验证 loss 上，序列级辅助损失是 2.258，无辅助损失 bias 是 2.253，batch 级辅助损失同样是 2.253；3B 规模结论一致。真正带来 loss 下降的，不是「去掉辅助损失」的字面技巧，而是把「每条序列内部都强行均匀」松绑成了「batch 级均匀，或用不传梯度的 bias 在优化器外调节」。

围绕路由稳定与均衡，还有两条值得区分的路线：

- **[ST-MoE](https://arxiv.org/abs/2202.08906) 的 Router z-loss（式 5）**：逐 token 对全体专家的路由 logits 求 logsumexp、平方后再跨 token 平均——令 `z` 为 FP32 路由 logits，先算 `v = torch.logsumexp(z, -1)`，再算 `v.square().mean()`，用来抑制路由 logits 整体漂移与数值溢出（注意不是对每个 logit 单独平方）。它和第六节 PaLM 的输出层 z-loss 数学形式相同、作用位置不同：一个压路由打分，一个压词表 LM head。
- **[Kimi K3 §2.3](https://arxiv.org/abs/2607.24653) 的 Quantile Balancing**：在 896 路选 16 路的极高稀疏度下，继续沿用固定步长 $$\gamma$$ 逐拍微调偏置对超参更敏感；K3 改为根据路由分数的分位数结合线性松弛直接推出各专家偏置，同样不向主干注入辅助梯度。

### 3.3 MTP：多一条顺序损失

另一个常被当成架构花活、实质是改训练目标的设计，是 DeepSeek-V3 的 Multi-Token Prediction（MTP）。它在主干之后串接 $$D$$ 级轻量模块（V3 取 $$D=1$$）：第 $$k$$ 级拿上一级位置 $$i$$ 的隐藏表示，和位置 $$i+k$$ 的真实 token embedding，各自过 RMSNorm 后拼接、投影回隐藏维度，再过该模块独有的一层 Transformer block，最后**复用主模型的输出头**预测位置 $$i+k+1$$ 的 token。总 MTP 损失为

$$
\mathcal{L}_{\mathrm{MTP}} = \frac{\lambda}{D}\sum_{k=1}^{D}\mathcal{L}^{k}_{\mathrm{MTP}}
$$

它和 [Gloeckle 等（2024）](https://arxiv.org/abs/2404.19737) 的并行多头不同：后者在共享主干上并行接出多个独立输出头各自预测未来第 1、2、3 个 token，头之间互不可见；V3 把前一个真实 token 的 embedding 喂进下一级，每一级都守住完整的因果链。

![DeepSeek-V3 的 Multi-Token Prediction 模块](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-8.png)

*图 5：MTP 模块串在主干之后，与主模型共享 embedding 和输出头。输入包含上一级表示与下一个真实 token 的 embedding；虚线框表示推理时可丢弃或留作推测解码。*

V3 设 $$\lambda$$ 在前 10T token 为 0.3、之后降为 0.1。推理时可以丢掉这层，也可以留着做推测解码（报告给出第二 token 接受率约 85%–90%，解码吞吐约 1.8 倍）。对预训练而言，它的核心含义是主交叉熵不再是唯一梯度来源，$$\lambda$$ 直接控制着“提前规划下一个 token 之后的表征”在更新里的比重。

---

## 四、学习率日程与优化器：从 AdamW 到 Muon 的分歧

![Llama 3 与 DeepSeek-V3 的学习率日程](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-3.png)

*图 6：两条公开日程示意，标注的 step、token 数与学习率均来自对应技术报告。*

### 4.1 余弦、WSD 平台，以及两者尚未终结的分歧

Llama 3 405B 走的是经典长余弦：AdamW，峰值学习率 $$8\times 10^{-5}$$，线性 warmup 8,000 step，随后用 1,200,000 step 余弦收到 $$8\times 10^{-7}$$。Batch 与序列长度分三段爬坡：起跑 4M token、序列 4096；252M token 后加倍到 8M token、序列 8192；2.87T token 后 batch 再加倍到 16M token。

DeepSeek-V3 走的是 [MiniCPM](https://arxiv.org/abs/2404.06395) 推广的 **WSD（Warmup–Stable–Decay）** 路线，但末段衰减分了两级：AdamW（$$\beta_1=0.9$$、$$\beta_2=0.95$$、weight decay 0.1、梯度裁剪 1.0），2,000 step warmup 到 $$2.2\times 10^{-4}$$，**在常数平台稳走到 10T token**，随后用 4.3T token 余弦降到 $$2.2\times 10^{-5}$$，最后 500B 先以该学习率走 333B、再以 $$7.3\times 10^{-6}$$ 走 167B。预训练序列长度固定 4K，batch 在前 469B token 内从 3,072 条序列爬到 15,360 条（约 $$1.3\times 10^{7}$$ 到 $$6.3\times 10^{7}$$ token/step）。

常数平台最大的工程价值是**推迟“承诺总 token 数”的时刻**：衰减开始之前，可以随时从平台分支出不同数据配方做退火实验，或者继续往后加训。一旦学习率开始往下掉，loss 的陡降里就混进了退火本身的红利——这也是[第三篇](/LLM-Training-Pipeline-Part3-Midtraining/)反复强调的归因前提：不固定 token 数、初始化与衰减曲线，就不能把退火期的涨点全算到高质量数据头上。

关于衰减曲线的形状，[Hägele 等（2024）](https://arxiv.org/abs/2405.18392) 指出 WSD 配合 `1 - sqrt` 冷却曲线在多组设定下优于线性衰减，并可追平甚至超过余弦。但不要把“WSD 全面取代余弦”当成定论：**[Kimi K3 §3.2–3.3](https://arxiv.org/abs/2607.24653)** 给出了直接反例——他们指出 WSD 与余弦在同预算下的最优峰值学习率和 batch size 差异很大；在固定最低学习率、各自独立调参后，**余弦在同等算力预算下的最终 loss 始终低于 WSD**，因此 K3 仍把 1% warmup + 余弦衰减（weight decay 0.1）选作默认预训练日程。工程灵活性与极限收敛效率之间，各家仍在做不同取舍。

### 4.2 batch 为什么先小后大

Llama 3 从 4M 爬到 16M token，DeepSeek-V3 从 3,072 条爬到 15,360 条序列。Llama 3 报告给出的直觉是“早期小 batch 更稳、后期大 batch 更高效”。文献里对应这一规律的概念是**临界 batch size（critical batch size）**：超过临界点后，batch 翻倍换不来等比例的步数缩减，数据效率开始递减。[Zhang 等（2024）](https://arxiv.org/abs/2410.21676) 按相对线性缩放多出 20% 数据开销来定义这一临界点，在预训练设置下证实它会随训练推进持续增大——早期小 batch 保数据效率，后期放大 batch 换集群吞吐。

需要留意的是，batch 爬坡会直接抬升或拉低第六节的监控基线：大 batch 的梯度噪声底更低，切换前后的 `global_grad_norm` 不在同一条水平线上；横轴画训练曲线时应当用**累计 token 数**而非 step 数，并把每次 batch 切换标成竖线。

### 4.3 AdamW 的两个关键旋钮：$$\beta_2$$ 与 Weight Decay

Llama 3 405B 主文没有在该段逐一列出 $$\beta$$、weight decay 和 clip 的具体值；DeepSeek-V3 则明确给出了 $$\beta_1=0.9$$、$$\beta_2=0.95$$、weight decay 0.1。为什么大模型预训练普遍把默认的 $$\beta_2=0.999$$ 压低到 `0.95`？从更新公式直接算，有两个量级悬殊的效果：

1. **二阶矩记忆半衰期**：指数滑动平均的半衰期是 $$\ln 0.5 / \ln \beta_2$$。$$\beta_2 = 0.999$$ 对应约 **693 步**，$$\beta_2 = 0.95$$ 只有约 **14 步**。
2. **历史一、二阶矩可忽略时的孤立尖峰更新倍数**：假设训练已过初期（偏差修正 $$1-\beta^t \approx 1$$），此前一、二阶矩可忽略，这一步突然撞上一个孤立大梯度 $$g_t$$（且 $$\epsilon \ll \sqrt{v_t}$$），单步有效更新倍数近似为

$$
\frac{\lvert m_t \rvert}{\sqrt{v_t}} \approx \frac{(1-\beta_1)\lvert g_t \rvert}{\sqrt{(1-\beta_2) g_t^2}} = \frac{1-\beta_1}{\sqrt{1-\beta_2}}
$$

代入 $$\beta_1=0.9$$：$$\beta_2=0.999$$ 时这一比值为 **3.16**，$$\beta_2=0.95$$ 时只有 **0.45**——两者相差 $$\sqrt{50} \approx 7.07$$ 倍。这个近似依赖梯度历史。若此前梯度一直是 `0.01`、这一步跳到 `1.0`，同样取 $$\beta_1=0.9$$，两种设置的更新倍数分别变成 **3.287**（$$\beta_2=0.999$$）和 **0.487**（$$\beta_2=0.95$$），都超过了各自的零历史近似值。减小 $$\beta_2$$ 能让二阶矩更快跟上这次突变，压低尖峰当步的更新幅度。

另一个常被误解的旋钮是 **Weight Decay**。对受 RMSNorm 保护、具备局部尺度不变性的线性层权重而言，Weight Decay 的主要作用早就不是传统意义上的防过拟合正则项。正如 [Kosson 等（2023）](https://arxiv.org/abs/2305.17212) 在**旋转平衡（rotational equilibrium）**分析中指出的：没有 Weight Decay 时，随机梯度更新会让权重范数持续变大，而尺度不变层对方向敏感、对绝对范数不敏感，权重范数越大，同样幅度的更新造成的角度偏转（即有效学习率）反而悄悄缩小；恰当的解耦 Weight Decay 把权重范数稳在平衡点附近，保证不同层在长周期内维持均衡的有效角步长。

### 4.4 Muon 家族：原理、独立基准与各家分歧

2025–2026 年，预训练优化器最重要的变化是 **Muon** 从小规模实验走进了万亿级 MoE 旗舰跑。

AdamW 对梯度矩阵做的是**逐元素标量**预处理，只管每个坐标的方差大小；Muon 则对二维隐藏层权重矩阵的动量做 **Newton-Schulz 迭代近似正交化**，把更新矩阵的非零奇异值拉向接近 1。直觉上，普通梯度更新往往被少数几个大奇异值方向主导，正交化把这些主方向压平、把被淹没的小奇异方向抬起来，因此每一步探索到的有效方向更丰富。

但 Muon 到底能省多少算力，目前有两套必须并排看的口径：

- **[Moonlight（Liu 等，2025）](https://arxiv.org/abs/2502.16982)** 给 Muon 补上 Weight Decay 和按矩阵形状重缩放的更新幅值。在 compute-optimal 拟合中，他们报告 Muon 约用 **52% FLOPs** 达到与 AdamW 相当的损失（约 2 倍计算效率）；随后将该配置扩到 3B/16B MoE、5.7T token 的实训中跑通。
- **[Wen 等（ICLR 2026，arXiv:2509.02046）](https://arxiv.org/abs/2509.02046)** 做了严格独立基准，指出此前许多“2 倍加速”部分源于 AdamW 学习率未充分调优或拿中间 checkpoint 对比；在同等调参的 8× Chinchilla 等效数据预算对比下（约 130M 到 1.2B 稠密模型，非万亿 MoE 的实测墙钟节省），Muon 相对 AdamW 的加速从 **0.1B 时的约 1.4 倍回落到 1.2B 时的约 1.1 倍**。

尽管不同规模下的真实收益幅度仍有争议，2026 年多家旗舰 MoE 已把 Muon 纳入主配方，以换取收敛速度与大 batch 场景下的优势。与此同时，Kimi K2 等团队观察到 Muon 更容易触发注意力 logit 失控。面对同一隐患，2025–2026 年各家走出了**优化器侧**与**结构侧**两条分歧路线：

<div style="overflow-x:auto" markdown="1">

| 模型（arXiv 首版月份） | 优化器分工与正交化配置 | 如何防 Muon 触发注意力 logit 失控 |
|---|---|---|
| **[Kimi K2](https://arxiv.org/abs/2507.20534)**（2025-07） | MuonClip（15.5T token 无 loss spike） | **优化器侧（QK-Clip）**：每步更新后检查各头最大 logit；越界时在 MLA 中对每头内容 $$q, k$$ 权重乘 $$\sqrt{\gamma}$$、旋转 $$q$$ 乘 $$\gamma$$，共享旋转 $$k$$ 不动 |
| **[GLM-4.5](https://arxiv.org/abs/2508.06471)**（2025-08） | Muon 加速收敛并支持更大 batch（355B/32B MoE） | **结构侧（QK-Norm）**：在前向点积前直接归一化 query 与 key |
| **[DeepSeek-V4](https://arxiv.org/abs/2606.19348)**（2026-04） | 隐藏矩阵用 Muon（8+2 步混合 Newton-Schulz，更新 RMS 0.18）；embedding、预测头、RMSNorm 与 mHC 门控因子及静态偏置留 AdamW | **结构侧（不用 QK-Clip）**：明确省去 QK-Clip，在注意力上对 query 与 KV 条目加 RMSNorm |
| **[Kimi K3](https://arxiv.org/abs/2607.24653)**（2026-07） | Muon（wd 0.1），Q/K/V 投影动量按注意力头切块做**逐头正交化** | **优化器侧**：沿用 K2 的权重裁剪机制，配合逐头正交化控制各头尺度 |

</div>

把两条经典的 2024 AdamW 配方先收成对照表（公开报告未单列的参数直接标明未披露），后面第七节再把 2026 年的新配方接上去：

<div style="overflow-x:auto" markdown="1">

| 维度 | Llama 3 405B | DeepSeek-V3 |
|---|---|---|
| 参数 | 405B（全激活） | 671B 总参数，每 token 约 37B 激活 |
| 预训练 Token | 15.6T | 14.8T |
| 优化器 | AdamW（该段未逐列 $$\beta$$、wd 与 clip） | AdamW，$$\beta=(0.9, 0.95)$$，wd 0.1，clip 1.0 |
| 峰值 LR | $$8\times 10^{-5}$$ | $$2.2\times 10^{-4}$$ |
| 日程 | warmup 8k step，余弦收到 $$8\times 10^{-7}$$ | 常数到 10T，4.3T 余弦，末段两级平台 |
| 预训练序列 | 4096 → 8192（后再扩至 128K） | 4096（后再扩至 32K / 128K） |
| 稳定性记录 | 极少 spike，未为发散做人工干预 | 无不可恢复 spike，无回滚 |

</div>

---

## 五、精度、硬件累加，以及从 FLOPs 到 GPU 小时的算力账

### 5.1 默认配方：BF16 与 FP32 常驻状态

稠密预训练的默认基线仍是 BF16 计算配 FP32 master weight 与优化器状态。BF16 的指数位和 FP32 一样都是 8 位，不容易像 FP16 那样在注意力分数或大梯度上直接上溢。GLM-130B 的不稳定发生在 FP16 栈上，切换到 BF16 能天然消除一大批溢出问题，但管不住向量范数或权重本身持续漂大。

### 5.2 DeepSeek-V3 的 FP8 边界：降的是三个线性 GEMM

DeepSeek-V3 的 FP8 训练不是「全网降到 8 位」。真正吃进 FP8 输入的，只有线性层的三个矩阵乘：**前向 Fprop（$$X W$$）、激活梯度 Dgrad（$$dY W^{\top}$$）、权重梯度 Wgrad（$$X^{\top} dY$$）**，且三者的输出均回到 BF16 或 FP32，不把中间梯度直接落回 8 位。以下算子全部留在 BF16 或 FP32：**embedding、输出头、MoE 门控（Router）、Norm、attention**。常驻存储也分了档：master weight 与梯度累积用 FP32，**AdamW 的一阶矩和二阶矩压成 BF16 存储**。

![DeepSeek-V3 混合精度边界：降的是线性层 GEMM，不是所有算子](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-6.png)

*图 7：DeepSeek-V3 的混合精度边界。左框仅三个线性层 GEMM（$$X W$$、$$dY W^{\top}$$、$$X^{\top} dY$$）使用全 E4M3 细粒度分块缩放输入，并每 128 个元素抬回 FP32 寄存器累加、输出 BF16/FP32；右框敏感算子与常驻高精度状态保持 BF16/FP32。*

### 5.3 细粒度缩放、全 E4M3 GEMM 输入与 Hopper 14-bit 累加限制

FP8 只有 8 位，传统整张量（per-tensor）共用的缩放因子只要撞上一个激活离群值，整块张量的其余数值就被挤到零附近，有效精度清零。V3 的解法由三块咬合在一起的硬件-算法设计构成：

1. **细粒度在线分块缩放**：激活按 `1×128`（单个 token 的 128 个通道）分块，权重按 `128×128` 分块，每一小块实时取当前块最大绝对值算缩放因子（不沿用历史延迟统计），让某一块的极值只影响这一块的量化精度。
2. **FP8 GEMM 输入统一 E4M3（对比前人 E4M3/E5M2 混用）**：早期 FP8 方案（如 Transformer Engine 经典配置）通常前向用尾数更宽的 E4M3、反向梯度换指数更宽的 E5M2 以防梯度溢出。DeepSeek-V3 明确抛弃了这种混用，**进入 FP8 GEMM 的前向激活、权重与反向梯度输入全部采用 E4M3**（报告 §3.3.3 仅在极少数低精度激活缓存处保留 E5M6 特例）——各块独立选择缩放因子，缓解了跨块量级差异对指数范围的压力，块内非零值之间的比值在舍入前仍然不变。
3. **绕开 H800 Tensor Core 的 14-bit 累加瓶颈**：矩阵乘需要把长内积维度 $$K$$ 上的乘积加起来。DeepSeek-V3 报告揭露了一个关键的硬件约束——在 **NVIDIA H800** FP8 Tensor Core 上实测，`WGMMA` 指令在内部累加对齐尾数后，**仅保留约 14 位有效尾数**，其余直接截断，长内积下的舍入误差会显著拉偏梯度。因此 V3 的自定义 kernel 每累加 $$N_C = 128$$ 个元素（即 **4 次 WGMMA 指令**），就把 Tensor Core 里的部分和提升到 CUDA Core 的 **FP32 寄存器**中，顺手把分块缩放因子乘回去再继续累加，并与下一批 WGMMA 计算流水重叠。

### 5.4 0.25% 口径与 2025–2026 的 4-bit 折中

DeepSeek-V3 报告里「相对 BF16 的 loss 误差低于 0.25%」，来自附录 B.1 的两档对照实验——**16B（约 1.33T token）**与 **230B（约 0.9T token）**，并不是把 671B 全程用 BF16 重训一遍测出来的。671B 全程无不可恢复 spike 证明了这套细粒度 E4M3 + FP32 提升累加在它的算子栈上站得住，但不代表随便打开任意一个粗粒度 FP8 内核都等价。排查精度与数据边界时有一条很实的判据：同一个 batch 换一组机器或换一个集合通信实现就不再出 NaN，先查缩放、累加和 all-to-all，不要先删文档。

再往下探到 4-bit，NVIDIA 的 [NVFP4 预训练研究（arXiv:2509.25149）](https://arxiv.org/abs/2509.25149) 展示了借助随机 Hadamard 变换（RHT）打散离群值、二维分块缩放、随机舍入以及敏感层保留高精度，在 4-bit 下逼近 FP8/BF16 基线的路线。而在 2026 年的超大 MoE 旗舰报告里，[DeepSeek-V4 §5.2.1](https://arxiv.org/pdf/2606.19348#page=33) 在后训练阶段对 MoE 专家权重和 CSA 索引器的 QK 路径做 FP4 量化感知训练（QAT）。[Kimi K3 §4.1.4](https://arxiv.org/pdf/2607.24653#page=14) 从 SFT 起就对路由专家做 QAT，权重用 MXFP4，激活用 MXFP8，RL 阶段的采样和训练沿用同一套量化方案。这类后训练 QAT 路线让推理侧用上 4-bit 权重，同时避开了把全网预训练一起压到 4-bit 的风险。

### 5.5 按公开训练 token 数折算的 GPU 小时与 MFU

$$C \approx 6ND$$ 本身与计算精度无关，受精度影响的是硬件的标称峰值吞吐。衡量硬件效率常用的两个指标是 **MFU（Model FLOPs Utilization）** 和 **HFU（Hardware FLOPs Utilization）**：MFU 的分子只算模型有效的前向加反向 FLOPs（不含激活重算），HFU 则把重算也算进分子。就像我们在[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)里拆过的，开启整层重算后，硬件实际跑出的 HFU 是 57.91%，折算回不计重算的 MFU 只有 $$57.91\% \times 3/4 = 43.43\%$$。

更关键的是，**不写明分子与分母口径的利用率数字根本没法横比**：第一，硬件峰值按 BF16 还是 FP8 算（H100 与 H800 SXM5 的 Tensor Core 标称稠密峰值相同，**BF16 为 989 TFLOPS，FP8 为 1,979 TFLOPS**，H800 主要缩减的是机内 NVLink 带宽）；第二，MoE 的模型 FLOPs 只按 $$6 N_{\mathrm{act}} D$$ 近似算，还是把路由、MLA 注意力和 MTP 模块都算进去；第三，分子和分母是否来自同一时间窗口——稳态单步 MFU 与拿汇总 GPU 小时反推的比值，口径并不重合。

把 Llama 3 405B 和 DeepSeek-V3 的公开数字放到同一张表里核对（所有估算算术均可由 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 复算）：

<div style="overflow-x:auto" markdown="1">

| 账目项 | Llama 3 405B（Dense BF16） | DeepSeek-V3（MoE FP8） | 口径与来源说明 |
|---|---|---|---|
| 总参数 / 激活参数 | 405B / 405B | 671B / 37B | MoE 理论算力按激活参数估算 |
| 公开预训练 Token 数 | 15.6T（论文第 1 页） | 14.8T（论文表 1） | 均非 shift+mask 后的有效标签计数 |
| $$6 N_{\mathrm{act}} D$$ 理论算力 | $$3.79\times 10^{25}$$ FLOPs | $$3.29\times 10^{24}$$ FLOPs | 不含 $$S^2$$ 注意力、路由与 MTP 额外项 |
| 公开 GPU 小时 | 30.84M H100 GPU-h（[模型卡](https://huggingface.co/meta-llama/Llama-3.1-405B#hardware-and-software)） | 2.664M H800 GPU-h（论文表 1） | Meta 为训练总时长（未拆阶段）；V3 明确分出预训练 2.664M、扩窗 119K、后训练 5K |
| **按公开 token 数折算的 GPU 小时（每 1B）** | **1,977 H100 GPU-h** | **180 H800 GPU-h** | Meta 为“模型卡训练总时长 ÷ 论文预训练 token 数”跨来源粗估；两者卡时比约 **11.0 倍** |
| 报告稳态步级 MFU | **43%**（8K 卡 8K）→ **41%**（16K 卡 8K）→ **38%**（16K 卡 128K） | 报告未单列稳态 MFU | 来自 Llama 3 论文表 4（BF16 峰值口径） |
| 汇总反推利用率估算（BF16 989 TFLOPS） | **34.5%**（粗估） | **34.6%**（粗估） | $$6 N_{\mathrm{act}} D \div (\text{公开卡时}\times 3600 \times 989\text{T})$$ |
| 汇总反推利用率估算（FP8 1,979 TFLOPS） | 不适用（BF16 训练） | **17.3%**（粗估） | 分母换 FP8 峰值后减半（分子未计 MTP/注意力） |

</div>

把表里最容易被误读的两处口径拆清楚：

- **43% 与 34.5% 为什么不能直接相减并归因给停机**：Llama 3 论文表 4 报出的 43% / 41% / 38% 是三种特定集群与序列配置下的稳态 BF16 MFU；而 34.5% 是拿模型卡里未按阶段拆分的训练总时长（30.84M GPU-h，论文 §3.4 将预训练、长上下文与退火列为三阶段）和近似公式 $$6ND$$ 跨来源反推出来的粗估比值。两者分子和统计窗口都可能不同，把八个多百分点的差值全归因给故障、写盘和评测并不成立。若要看真实的集群停顿损耗，应该直接查论文 §3.3.4 给出的**有效训练时间（effective training time）**记录：在 16,384 卡跑满 54 天的快照窗口里，尽管发生了四百多次意外中断，团队依然把有效训练时间保在了 **90% 以上**。
- **1,977 与 180 的比值说明什么，不说明什么**：两者比值约 **10.98**，反映的是各自公开口径下两款不同 GPU 消耗的卡时比。没有实际卡时单价，推不出精确的美元成本比；没有同软件栈的控制消融，也无法直接拆出 MoE 稀疏化、FP8 矩阵乘和通信重叠各自贡献了多少。至于按 FP8 1,979 TFLOPS 反推 V3 只有 17.3%，本身就提醒了两点：一是分子 $$6 N_{\mathrm{act}} D$$ 漏掉了 MTP、MLA 注意力和非矩阵乘算子，二是细粒度分块缩放、每 128 元素抬回 FP32 寄存器、跨机 all-to-all 与路由拖尾都会把实际吞吐拉离 Tensor Core 标称峰值。

在自己的集群上，可以把每 1B 有效目标 token 的实付卡时写成一个能从日志复算的数。设同一统计窗口内各卡累计占用 $$G$$ 个 GPU 秒，按 1.2 节口径累计的全局有效目标 token 数为 $$N$$，则每 1B 有效目标 token 消耗 $$G \times 10^9 / (3600 N)$$ 个 GPU 小时。想往下压它，抓手也就四件：压低 packing 空填充与截断浪费、在显存允许时把整层重算缩成选择性重算、用节点受限路由与计算-通信重叠压住跨机等待、用异步写盘把 checkpoint 停顿藏进后台。

---

## 六、Loss Spike：2×2 重放归因、四类爆炸与集群故障

Loss spike 指 loss 在极少步数内突然跳起。它可能在几十到几百步内自行回到原轨迹，也可能直接发散成 NaN。跳一次不等于配方全错；Llama 3 405B 和 DeepSeek-V3 正式运行都报告没有被迫回滚。但一旦撞上不可恢复的跳变，历史上写得最清楚的两份相反案例应该摆在任何「肯定是脏数据」的猜测之前：

- **[PaLM 540B](https://arxiv.org/abs/2204.02311)** 尽管开了梯度裁剪，仍出现约 20 次 spike。论文记录的处理方式是从 spike 前约 100 步的 checkpoint 回滚，跳过前后约 200–500 个 batch。他们把触发 spike 的同一批数据拿到**更早的 checkpoint** 上重训，**并没有再次跳变**——那次事故不是数据单独的错，而是特定批次撞上了当时的参数与优化器状态。
- **[GLM-130B](https://arxiv.org/abs/2210.02414)** 在 FP16 混合精度下，梯度范数先暴涨，几步之后 loss 才塌陷，异常集中在 embedding 层。他们采用 Embedding Gradient Shrink（前向不变，反传对 embedding 梯度乘 0.1）稳住了训练；晚阶段仍出现三次发散，继续缩小系数后再次稳住。这和 PaLM 的「回滚跳 batch」完全不是同一类故障。

![Loss spike 的诊断分支](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-5.png)

*图 8：上半部分先确认基准复现，再按 2×2 重放拆因；下半部分在领先信号指向具体层级或硬件时，对应到各自旋钮。梯度裁剪和降低学习率是兜底围栏，排在保全现场与归因之后。*

### 6.1 2×2 重放规程，以及集群非确定性的现实

基于 PaLM 与 GLM 的这两类历史教训，工程上处理不可恢复尖峰的标准做法是先做两道快筛，再跑受控重放。快筛只看两件事：跳变有没有在几十步内自行恢复，以及 1.4 节记录的五项领先信号（`n_valid_tokens`、`global_grad_norm`、`emb_grad_norm`、`max_attn_logit`、`output_log_z`）是否始终有界。若自行恢复且全部有界，记下 step 和 `batch_digest` 继续观察，不要为了一次抖动同时改五个超参。

若没有恢复或走向 NaN，先保全现场 checkpoint 与日志，再用一个有历史日志的原训练 `(state, batch)` 对复验重放管线能对上历史 loss；确认管线可信后，再按下面的 **2×2 状态 × 数据对照矩阵**做受控重放。**前提是完整恢复状态，绝不只是加载模型权重**：必须同步恢复权重、实际优化器状态（如 AdamW 一二阶矩或 Muon 动量）、学习率步数、数据游标与采样顺序、各卡 RNG 状态以及精度缩放统计，同时固定并行拓扑、精度与确定性设置。

<div style="overflow-x:auto" markdown="1">

| | 可疑 batch（由 manifest 按 step 反查） | 同形状对照 batch（相同有效目标数与序列长度） |
|---|---|---|
| **尖峰前状态**（紧邻 spike 前的完整 checkpoint） | **格 A（基准复现）**：先确认原状态下能否复现；若换机器或集合通信后消失，先查硬件 SDC、通信与 FP8 累加 | **格 B（换数据验状态）**：若对照 batch 也炸（且格 C、D 正常），优先怀疑后期模型/优化器状态已蓄积异常，必要时再换一批对照数据复核，再按首发异常层动 6.2 节旋钮 |
| **更早状态**（早于 spike 约 100 步或更早的 checkpoint） | **格 C（换状态验数据）**：仅在格 A 确认复现且格 B、D 正常的前提下，格 C 不炸指向「状态 × 数据」交互；若跨多个更早状态都复现，构成隔离并审计样本的理由 | **格 D（对照检查）**：预期平稳；因为该组合未必在原轨迹跑过，若格 D 异常先暂停归因，逐项核查对照数据、恢复状态、运行环境与随机性 |

</div>

![Loss Spike 的 2×2 重放矩阵：状态 × 数据](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-9.png)

*图 9：2×2 重放矩阵。顶部蓝框列出完整恢复前提，四格按「状态 × 数据」拆开根因，右下虚线框用于复核对照数据、恢复状态与运行环境是否可靠。*

读这张四格表要守住三条克制边界：

1. **先确认格 A 能复现，再结合 B、C、D 判断**：仅格 A 复现、格 B/C/D 均正常时，才指向「状态 × 数据」交互，可参照 PaLM 从更早 checkpoint 回滚并跳过覆盖 spike 前后的那段 batch。不能只凭更早状态下一次不复现就断定交互。
2. **格 A 与格 C 均复现（B、D 正常）**：构成**隔离该批样本并做内容审计的充分理由**，但仍不直接宣判文档有错——有时只是合法的超长数字串、罕见 Unicode 或特殊代码撞上了当前 tokenizer 与数值边界。按[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/) manifest 反查 `doc_id` 写入 sidecar 隔离区并抽检原文，不要只跳过 step 号（换个 epoch 或重新 shuffle，同一篇文档还会进来）。
3. **格 D 或单次格 B 异常先留余地**：格 D 的「更早状态 × 对照 batch」未必在原轨迹上跑过，因此格 D 失败不能直接证明“环境漂移”，而应暂停归因，同时检查对照数据、恢复状态、环境与随机性；同样，格 A 与格 B 同炸、格 C 与格 D 正常时，优先怀疑后期蓄积的状态（而非单凭一次重放就下唯一结论），按首发异常层进 6.2 节排查。格 A 单次不复现也不能证明数据干净。

这套 2×2 重放在真实万卡集群上落地时，还要面对三个非常具体的系统现实：

- **非确定性算子会让格 A 偶发消失**：标准 FlashAttention 反向的原子加、NCCL 归约顺序以及动态 batch 切分都会引入浮点末位漂移，导致同样状态重跑一次未必撞进同一个 NaN 悬崖。[DeepSeek-V4 §3.3](https://arxiv.org/abs/2606.19348) 专门构建了 **batch 不变、确定性的 kernel 套件**，核心目标是逐位对齐、调试复现与训练稳定性——它在相同权重下能压掉数值实现漂移（但就像[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)讲过的，这并不能消除异步 RL 里的策略版本滞后）。
- **静默数据损坏（Silent Data Corruption，SDC）**：[Ma 等（2025，arXiv:2502.12340）](https://arxiv.org/abs/2502.12340) 在大规模生产集群上对比健康节点与故障节点证明，硬件静默计算错误不会抛任何异常，却能让训练轨迹悄悄漂向不同最优解，并在其部分微调实验里直接记录到突发 loss spike。如果格 A 换一批机器就不再复现，排查硬件健康（逐机跑确定性自检）和通信链路比翻语料更紧迫。
- **异步 Checkpoint**：快照很稀疏时（例如每 1,000 步存一次），理论上仍可从更早的快照按原数据顺序确定性地重放前推到目标步，只是要付重算成本且依赖强确定性；如果希望像 PaLM 那样直接加载 spike 前约 100 步的现成状态，保存间隔就得短于回滚窗口。生产训练普遍靠**异步 checkpoint**（先在几秒内把状态拷到主机内存，再由后台进程异步落盘到分布式存储）把高频快照的停顿藏进计算里。

### 6.2 四类数值爆炸，对应四个不同的旋钮

#### 1. Embedding 梯度先于 loss 跳

[GLM-130B §3](https://arxiv.org/abs/2210.02414) 报告了一个经典经验结果：在 FP16 混合精度下，前向保持原值，反传给 embedding 梯度乘以 $$\alpha=0.1$$ 稳住了早期发散，晚阶段再遇发散时进一步调小 $$\alpha$$ 再次稳住；PyTorch 里一行即可实现：`emb = emb * alpha + emb.detach() * (1.0 - alpha)`。

但这里有一个极容易写反的优化器算术：**在 AdamW 下，给梯度乘一个固定正系数 $$\alpha$$，并不会把更新步长缩小到 $$\alpha$$ 倍。** 只要进入 AdamW 的梯度历史始终保持固定比例 $$\tilde{g}_t = \alpha g_t$$（$$\alpha \gt 0$$）、优化器零初始化且忽略 $$\epsilon$$，从第 1 步起一阶矩与二阶矩就会同比例缩放为 $$\tilde{m}_t = \alpha m_t$$、$$\tilde{v}_t = \alpha^2 v_t$$，更新方向里的 $$\alpha$$ 直接抵消（注意：若存在随时间变化的全局梯度裁剪系数，这一恒比例前提就会被打破）：

$$
\frac{\tilde{m}_t}{\sqrt{\tilde{v}_t} + \epsilon} \;\xrightarrow{\epsilon \to 0}\; \frac{\alpha m_t}{\sqrt{\alpha^2 v_t}} = \frac{m_t}{\sqrt{v_t}}
$$

GLM-130B 报告了反传缩放的效果，没有分别消融下面三种机制。[验算脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)能复算第 1 项的裁剪系数和第 3 项的恒定梯度过渡例。

1. **降低 embedding 在全局梯度裁剪中的贡献与占比**：全局 $$L_2$$ 范数是 $$\sqrt{\lVert \alpha g_{\mathrm{emb}}\rVert^2 + \lVert g_{\mathrm{rest}}\rVert^2}$$。假如某一步 embedding 梯度范数暴涨到其余层的 10 倍（例如 10 vs 1），在阈值 1.0 的全局裁剪下，不做 shrink 时 embedding 贡献了 $$100 / 101 \approx 99.01\%$$ 的范数平方，把整网其余层的梯度系数压到约 `0.0995`；乘 $$\alpha=0.1$$ 后，embedding 的平方贡献缩小 **100 倍**（从 100 降到 1），它在总范数平方里的占比从 **99.01% 降到 50%**（$$1/2$$），其余层梯度保留系数立刻回到约 `0.7071`，不再被 embedding 一层拖垮。
2. **FP16 下的溢出防线**：GLM-130B 跑在 FP16 混合精度上，反传乘 0.1 可以把该节点之后继续传递的中间梯度张量拉离 FP16 上界（65,504），配合 loss scaling 减少溢出（当然，如果梯度在到达该节点之前已经上溢成 `inf`，反传缩放本身救不回来）。
3. **中途调小 $$\alpha$$ 后的短暂过渡步，以及 $$\epsilon$$ 不可忽略区**：以稳态恒定单位梯度 $$g_t = 1.0$$ 为例，中途把 $$\alpha$$ 从 1.0 突然压到 0.1 时，因为二阶矩 $$v_t$$ 衰减慢于一阶矩 $$m_t$$（$$\beta_2 \gt \beta_1$$），分母短时间内仍带着缩放前的较大记忆，因此会产生一段**暂时性的步长回落**，待 $$v_t$$ 追上新尺度后又回到原值（不代表任意波动梯度历史下调小 $$\alpha$$ 都必然回落）；只有当 $$\alpha \sqrt{v_t}$$ 小到能与 $$\epsilon$$（常为 $$10^{-8}$$）比肩时，$$\epsilon$$ 才会持续压小步长。

因此，**Embedding Gradient Shrink** 与 **给 embedding 参数组单独设更小学习率 $$\eta_{\mathrm{emb}} = \alpha \eta$$** 是两种截然不同的机制：前者改变全局裁剪占比与下游低精度动态范围，满足恒比例前提时并不缩稳态步长；后者直接把稳态步长永久压成 $$\alpha$$ 倍，却不改全局裁剪范数里的占比。

#### 2. Attention logit 先炸

注意力分数是 $$\mathrm{score}(q, k) = q k^{\top} / \sqrt{d}$$，其中 $$1/\sqrt{d}$$ 假设 $$q, k$$ 各分量维持在 $$O(1)$$（此时向量范数约为 $$O(\sqrt{d})$$）。一旦分数尺度在训练中漂大，等价于 softmax 的有效温度降低、分布迅速趋近 one-hot——此时不仅容易在低精度点积或指数处触发数值失稳，softmax 对 logits 的雅可比也会趋零，让注意力更新陷入病态。[ViT-22B（附录 B）](https://arxiv.org/abs/2302.05442) 在 8B 实验里记录过注意力 logit 涨到超过 50,000，并提出在点积前对 $$q, k$$ 做归一化——也就是后来被 OLMo 2、Qwen3、GLM-4.5、DeepSeek-V4 广泛采用的 **QK-Norm**。

在 PyTorch 的 AMP（`autocast`）环境下写这段检查代码有一个极易踩的坑：**仅仅对 `q`、`k` 调用 `.float()` 是不够的**——`matmul`（`@`）位于 PyTorch autocast 的可降精度算子表内，外层开着 BF16/FP16 autocast 时，点积会被静默降回低精度并可能在大 $$\gamma$$ 下直接溢出。下面这段省略因果 mask、只检查分数尺度的最小示例显式关闭局部 `autocast`：

```python
import torch
import torch.nn.functional as F

def qk_norm_attention_weights(q, k, gamma_q=None, gamma_k=None, eps=1e-6):
    # 在点积前按 head 维做 FP32 RMSNorm；通常放在 RoPE 之前（本例省略 causal mask，仅检查分数尺度）。
    # RoPE 是逐对 2D 正交旋转：无逐通道缩放 (gamma=None) 时，精确算术下先旋转与先归一化可交换，
    # 但无参数 RMSNorm 会把 q·k/sqrt(d) 严格锁在 [-sqrt(d), sqrt(d)] 内；
    # 传入可学习逐通道参数 gamma 时，两者通常不可交换（除非一对旋转维共享相同 gamma），并允许模型恢复所需动态范围。
    def rms_norm(x, gamma):
        x_fp32 = x.float()
        y = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return y if gamma is None else y * gamma.float()

    # 显式关闭当前设备的 autocast，避免外层 AMP 把 FP32 矩阵乘静默降回 BF16/FP16 导致点积溢出。
    with torch.autocast(device_type=q.device.type, enabled=False):
        qn = rms_norm(q, gamma_q)
        kn = rms_norm(k, gamma_k)
        scores = (qn @ kn.transpose(-2, -1)) * (qn.size(-1) ** -0.5)
        return F.softmax(scores, dim=-1)
```

围绕注意力 logit，业界还有三种互补或替代的旋钮：

- **[Gemma 2](https://arxiv.org/abs/2408.00118) 的 tanh softcap**：不改点积前的向量范数，而是在算出分数后套一道光滑上界 $$\mathrm{cap}\cdot\tanh(x/\mathrm{cap})$$（注意力 cap 取 50，最终输出 logit cap 取 30）。
- **[DeepSeek-V3](https://arxiv.org/abs/2412.19437) 的 MLA 隐向量 RMSNorm**：在 MLA 压缩后的低秩隐向量上加 RMSNorm 并在宽度瓶颈处乘额外缩放因子，防止压缩瓶颈把尺度放大。
- **[Kimi K2/K3](https://arxiv.org/abs/2507.20534) 的 QK-Clip**：第四节已拆过，不改前向计算图，而在优化器更新后检查各头最大 logit；K2 在 MLA 里对越界头的内容 $$q, k$$ 权重乘 $$\sqrt{\gamma}$$、旋转 $$q$$ 乘 $$\gamma$$，共享旋转 $$k$$ 不动，K3 沿用了这套权重裁剪思路。

排查分数溢出时，我会先把点积和 softmax 一起切到 FP32，关掉这段计算的 autocast，和原实现对跑同一批输入。低精度点积一旦产生 `inf`，后置 FP32 softmax 也救不回来。若 FP32 对照里分数仍持续漂大，再查 QK-Norm、softcap 或 QK-Clip 能否控制分数尺度。

#### 3. 输出 $$\log Z$$ 漂移，而 attention 正常

交叉熵只看正确 token 的 logit 与 $$\log Z = \mathrm{logsumexp}(z)$$ 之差。把整条词表 logits 同时加上一个大常数，概率分布几乎不变，但 $$\log Z$$ 可以一路漂到数值溢出。PaLM 用的输出层 z-loss 是

$$
\mathcal{L}_z = 10^{-4}\,\mathbb{E}\!\left[\log^{2} Z\right]
$$

在 PyTorch 里即 `coef * torch.logsumexp(logits.float(), dim=-1).square().mean()`。它压的是 LM head 的尺度，不是 attention，也不是 ST-MoE 的 router；系数 $$10^{-4}$$ 是 PaLM 的选择，换模型和词表规模后需要重扫。

#### 4. 门控激活（SwiGLU）的离群放大

这是 2024 年底之后在 FP8 与超高稀疏度 MoE 万亿 token 预训练里暴露得最尖锐的第四类爆炸。SwiGLU 把两个线性投影的结果逐元素相乘（$$\mathrm{SiLU}(xW_g) \odot (xW_u)$$），一旦训练跑过数万亿 token、两路权重在少数通道逐渐对齐，乘积会把通道离群值按二次方放大，既直接打穿 FP8 分块动态范围，也能把路由分支拉进发散。

- **[Fishman 等（2024，arXiv:2409.12517）](https://arxiv.org/abs/2409.12517)** 在万亿 token FP8 训练中定位了这一机理，提出不改变函数语义的逐通道重缩放 **Smooth-SwiGLU** 来消除 FP8 离群尖峰。
- **[DeepSeek-V4 §4.2.3](https://arxiv.org/abs/2606.19348)** 在超大规模 MoE 预训练中全程启用 **SwiGLU Clamping**（将线性支截断在 $$[-10, 10]$$，门控支设上界 10）；若检测到 spike，则短暂回滚并**临时开启 Anticipatory Routing**——用更早参数 $$\theta(t-\Delta t)$$ 预计算并缓存路由索引、用当前参数 $$\theta(t)$$ 计算特征（启用期间墙钟开销增加约 20%，原文未披露固定 $$\Delta t$$）。报告第 44 页仍将底层失稳机理列为开放问题，因此工程上应把这套做法理解为**有效缓解手段**，而非已证实的因果定理。
- **[Kimi K3 §2.3](https://arxiv.org/abs/2607.24653)** 在 896 路选 16 路的 LatentMoE 路由分支上遇到内部激活爆炸，解法是在**汇聚路由专家之后、潜空间升维 $$W_{\uparrow}$$ 之前**加入 RMSNorm（式 11–12），并用 **SiTU-GLU** 替代无界 SwiGLU——保留 sigmoid，对 gate 线性因子与 up 分支分别做平滑软截断（$$\beta_1=4, \beta_2=25$$，式 19 逐元素绝对值上界 100）。

### 6.3 不要先做的两件事

遇到不可恢复的发散时，第一时间止损并保全现场 checkpoint 与日志是应该的；真正要避开的，是还没查清根因就把全局梯度裁剪从 1.0 硬收到 0.3、或者把学习率拦腰砍半后直接接着跑完整个阶段。把所有层的步子一起按住，常常能让 loss 曲线看上去立刻变平，却没有回答尖峰究竟来自坏文档、SDC 故障卡、embedding、attention logit、$$\log Z$$ 还是 SwiGLU 离群值。一次事故同时永久改动五个超参，下一次发散你依然盲人摸象。

更合理的排障节奏是：先确认五项领先信号与 `batch_digest` 齐全、保全可复现状态，再判断是否自行恢复；若需人工介入，用已校验的 2×2 重放拆清「对照/环境异常」「状态 × 数据」「数据本身」与「状态蓄积」，信号指向哪一层就动对应旋钮，把全局收紧裁剪或永久降 LR 留在最后，且每次只改一项。

---

## 七、从 2024 到 2026：不同配方靠什么撑住稳定与吞吐

把前面几节收拢到一张跨代对照表里，可以看到 2024 到 2026 预训练配方的演进主线——**算力效率靠稀疏化与低精度一路向下压，稳定性防线则同步从“稠密 BF16 + 谨慎调日程”演进为结构归一化、优化器约束、门控截断与确定性内核的协同防护**：

<div style="overflow-x:auto" markdown="1">

| 维度（arXiv 首版月份） | Llama 3 405B（2024-07） | DeepSeek-V3（2024-12） | DeepSeek-V4（2026-04） | Kimi K3（2026-07） |
|---|---|---|---|---|
| 架构与规模 | 405B 稠密 | 671B / 37B MoE（1 共享 + 256 选 8） | 混合注意力（CSA/HCA）+ MoE + mHC | 2.8T / 104B LatentMoE（896 选 16） |
| 预训练语料 | 15.6T token | 14.8T token | 32T（Flash）/ 33T（Pro） | 未披露总 token（重调 tok/param） |
| 优化器与日程 | AdamW + 长余弦 + batch 爬坡 | AdamW + WSD 平台（10T）+ 两级收尾 | 隐藏矩阵 Muon（8+2 NS）+ 敏感模块 AdamW | 逐头正交化 Muon + 1% warmup 余弦 |
| 精度策略 | 全程 BF16 | 线性 GEMM 全 E4M3 细粒度 FP8 输入 + FP32 提升累加 + BF16 优化器状态 | 预训练守高位，后训练对路由专家与 CSA 索引器做 QAT | 预训练守高位，自 SFT 起对路由专家做 MXFP4/MXFP8 QAT |
| 核心稳定防线 | 早期小 batch、长余弦、BF16 | 敏感算子留高精度、bias 路由均衡、MLA 隐向量 RMSNorm | query/KV RMSNorm（不用 QK-Clip）、全程 SwiGLU Clamping、spike 后临时 Anticipatory Routing、确定性 kernel | 权重裁剪、汇聚后/上投影前 RMSNorm、SiTU-GLU、Quantile Balancing |

</div>

开头那八个多百分点，能全算在集群停机头上吗？**不能。** 43% 来自特定配置下的单步测量，34.5% 用的是未拆阶段的模型卡总时长和省略 $$S^2$$ 项的 $$6ND$$ 近似。真要查吞吐掉在哪儿，我会先把同一窗口的 GPU 秒数、有效目标 token 数和每步耗时放在一起。若每步耗时没变，每 1B 有效目标 token 却更费卡，先看每步有多少位置被 padding 和 mask 吃掉了。若有效目标数稳定，耗时却周期性拉长，再把慢步对到 checkpoint 和通信日志上。

预训练收官时，拿到的是具备通用语言与世界知识表征的 base model——它擅长续写，还不会像助手一样按指令作答（那是[第四篇](/LLM-Training-Pipeline-Part4-SFT/)的事）。在进 SFT 之前，还有一个关键的过渡窗口：如果在预算末段同时降低学习率、调高数学与代码数据配比并拉长上下文，究竟该怎样拆出退火、数据升配与长上下文各自的真实收益，又为什么长窗口续训有时反而拖垮短文能力？下一篇进入 [Mid-training](/LLM-Training-Pipeline-Part3-Midtraining/)。

---

## 参考资料

- [Kaplan et al., Scaling Laws for Neural Language Models (2020)](https://arxiv.org/abs/2001.08361)
- [Hoffmann et al., Training Compute-Optimal Large Language Models / Chinchilla (2022)](https://arxiv.org/abs/2203.15556)
- [Yang et al., Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer / μP (2022)](https://arxiv.org/abs/2203.03466)
- [Zoph et al., ST-MoE: Designing Stable and Transferable Sparse Expert Models (2022)](https://arxiv.org/abs/2202.08906)（router z-loss）
- [Chowdhery et al., PaLM (2022)](https://arxiv.org/abs/2204.02311)（loss spike 重放与输出 z-loss）
- [Zeng et al., GLM-130B (2022)](https://arxiv.org/abs/2210.02414)（Embedding Gradient Shrink）
- [Dehghani et al., Scaling Vision Transformers to 22 Billion Parameters (2023)](https://arxiv.org/abs/2302.05442)（QK-Norm）
- [Kosson et al., Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks (2023)](https://arxiv.org/abs/2305.17212)
- [Sardana et al., Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws (2024)](https://arxiv.org/abs/2401.00448)
- [Hu et al., MiniCPM (2024)](https://arxiv.org/abs/2404.06395)（WSD 学习率日程）
- [Gloeckle et al., Better & Faster LLMs via Multi-token Prediction (2024)](https://arxiv.org/abs/2404.19737)
- [Hägele et al., Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (2024)](https://arxiv.org/abs/2405.18392)（WSD `1 - sqrt` 冷却）
- [Everett et al., Scaling Exponents Across Parameterizations and Optimizers (2024)](https://arxiv.org/abs/2407.05872)（$$\mu\mathrm{P}$$ 与标准参数化逐层学习率对比）
- [Llama 3 Herd of Models (2024)](https://arxiv.org/abs/2407.21783) 与 [Meta Llama 3.1 405B Model Card](https://huggingface.co/meta-llama/Llama-3.1-405B#hardware-and-software)
- [Gemma 2 (2024)](https://arxiv.org/abs/2408.00118)（Peri-LN 与 attention/logit soft-cap）
- [Fishman et al., Scaling FP8 training to trillion-token LLMs (2024)](https://arxiv.org/abs/2409.12517)（Smooth-SwiGLU）
- [Zhang et al., How Does Critical Batch Size Scale in Pre-training? (2024)](https://arxiv.org/abs/2410.21676)
- [DeepSeek-V3 Technical Report (2024)](https://arxiv.org/abs/2412.19437)
- [OLMo 2 (2025)](https://arxiv.org/abs/2501.00656)（Post-Norm 变体与 QK-Norm）
- [Ma et al., Understanding Silent Data Corruption in LLM Training (2025)](https://arxiv.org/abs/2502.12340)
- [Liu et al., Muon is Scalable for LLM Training / Moonlight (2025)](https://arxiv.org/abs/2502.16982)
- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388)
- [Kimi K2 (2025)](https://arxiv.org/abs/2507.20534)（MuonClip / QK-Clip）
- [GLM-4.5 (2025)](https://arxiv.org/abs/2508.06471)（Muon + QK-Norm）
- [Wen et al., Fantastic Pretraining Optimizers and Where to Find Them (ICLR 2026)](https://arxiv.org/abs/2509.02046)
- [NVIDIA, Pretraining Large Language Models with NVFP4 (2025)](https://arxiv.org/abs/2509.25149)
- [DeepSeek-V4 Technical Report (2026)](https://arxiv.org/abs/2606.19348)
- [Kimi K3 Technical Report (2026)](https://arxiv.org/abs/2607.24653)
