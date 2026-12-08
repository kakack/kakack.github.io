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

第一篇交过来的输入已经定死：冻结的 tokenizer、定好配比的 mixture 与训练/验证切片、写死序列边界的 packed sequence、可重放的 sample order，以及能指回具体批次和文档的 manifest。从这一步起，优化器才第一次看到 token。

预训练在做的事很窄。读到截至位置 $$t$$ 的上下文 $$x_{\le t}$$ 后，模型在位置 $$t$$ 输出词表上的分布，预测下一个 token $$x_{t+1}$$，训练最小化下一个 token 的负对数似然。它不负责「变成助手」，也不负责证明某个架构先进。本篇要回答的是：这个目标在一个 step 里怎么流动，Scaling Laws 到底替你决定了什么，Dense 和 MoE 改变的是哪一种梯度，学习率日程为什么会卡住后面的数据实验，以及 loss 突然跳起来时，该看哪个信号、动哪个旋钮。

分布式切分不在这里重讲。[《并行策略到底在切什么》](/What-Each-Parallelism-Actually-Shards/)已经按张量形状拆过显存。本篇只在精度和 spike 碰到那些张量时引用它。

> **范围**：文本 LLM 的自回归预训练，对照 [Llama 3](https://arxiv.org/abs/2407.21783) 405B 与 [DeepSeek-V3](https://arxiv.org/abs/2412.19437) 的公开配方，并回看 [PaLM](https://arxiv.org/abs/2204.02311)、[GLM-130B](https://arxiv.org/abs/2210.02414) 里真正写过的不稳定案例。长上下文续训留到第三篇。数字都标明出处；报告没写的超参不补。

---

## 一、一个 step 里，前向和梯度各走一遍

![一个预训练 step 的前向主流程与梯度回传](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-1.png)

*图 1：一个 training step。实线是前向和权重更新，虚线是梯度——沿用系列图例里「虚线表示反馈」的含义，训练里回流的信号就是梯度。AdamW 用虚线边框，表示它常驻但不在前向计算图上。*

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

这里统一采用显式 causal shift 记法：位置 $$t$$ 的隐藏状态已读到 $$x_{\le t}$$，输出的 logit $$z_t$$ 预测的是下一个 token $$x_{t+1}$$（若按目标位记，也可写成 $$z_{t-1}$$ 预测 $$x_t$$；两种记法等价，但图、公式与代码必须守住同一套口径，第四篇也会沿用这一约定）。$$\mathcal{T}$$ 是 shift 之后实际参与交叉熵的位置集合——对长度为 $$S$$ 的序列，有效预测位最多只有 $$S-1$$ 个，预训练里通常是其中除 padding 与跨文档首 token 之外的全部位置；packing 时文档边界是否断开，第一篇已经要求在样本格式里定死，这里不能再临时改。PaLM 明确不用 label smoothing，loss 就是平均对数概率，外加后面会讲的 z-loss。

### 1.2 分母，以及多卡 DDP 里的梯度缩放

这个平均的分母会直接改变第六节的诊断信号。token-mean 按 shift 后有效目标 token 数平均；sequence-mean 先在每条序列里平均，再在 batch 上平均，短序列里每个 token 的梯度更大。梯度累积时，不要对每个 micro-batch 先做 mean 再把 loss 相加，否则有效目标少的那一份会被放大。正确的写法是把各 micro-batch 的 token loss 之和累加起来，最后除以全局有效目标数。日志里的 grad norm 必须和这个归一口径记在一起，否则尖峰可能只是分母变了。

把梯度累积的 $$K$$ 个 micro-batch 和数据并行的 $$R$$ 个 rank 都写出来。记第 $$k$$ 个 micro-batch 在第 $$r$$ 个 rank 上 shift 后的 token 损失之和为 $$S_{k,r}$$，有效目标数为 $$n_{k,r}$$，全局有效目标总数记为 $$N = \sum_{k=1}^{K}\sum_{r=1}^{R} n_{k,r}$$。一次参数更新对应的全局损失是

$$
\mathcal{L} = \frac{1}{N}\sum_{k=1}^{K}\sum_{r=1}^{R} S_{k,r}
$$

分子分母都要跨 rank、跨 micro-batch 求和之后再相除。落到分布式实现时，有一个极容易漏掉的因子：**PyTorch 默认的 `DistributedDataParallel`（DDP）在反向同步梯度时，会对 $$R$$ 个 rank 上的梯度取平均（即除以 $$R$$）**（见 [PyTorch DDP 文档](https://docs.pytorch.org/docs/2.9/generated/torch.nn.parallel.DistributedDataParallel.html)）。

假设这一步已经跨 rank、跨累积步提前 `all_reduce` 出了全局有效目标数 $$N$$（只需看 `labels[:, 1:] != -100`，前向之前即可算完）。在默认 DDP 且训练框架未做额外缩放时，每个 rank 在第 $$k$$ 个累积步反向传播的标量必须是

$$
\tilde{\mathcal{L}}_{k,r} = \frac{R \cdot S_{k,r}}{N}
$$

前 $$K-1$$ 个累积步可在 `model.no_sync()` 下本地累加，最后一步由 DDP 对 $$R$$ 个 rank 的梯度做平均，乘上去的 $$R$$ 与 DDP 的除以 $$R$$ 正好消掉，最终每个参数收到的梯度严格等于 $$\nabla_\theta\mathcal{L}$$。反过来，**如果所用框架或自定义通信钩子已经替你处理了 $$R$$ 或累积步数 $$K$$，就不能再重复乘或除一次**。

最直接的验收方法不是盯打印出来的 `loss`，而是检验梯度本身：固定随机种子，构造有效目标数分别为 `12` 和 `3` 的两个分片，以单进程拼接后的全局 token-mean 梯度为基准，核对按 $$R\cdot S_{k,r}/N$$ 同步平均后与基准一致，而「各 rank 先 mean 再平均」明显偏离。下面保留核心逻辑片段；可从仓库根目录独立运行的完整脚本见 [scripts/verify_ddp_token_mean.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_ddp_token_mean.py)：

```python
# 核心归一口径（完整可运行脚本见 scripts/verify_ddp_token_mean.py，含固定种子数据初始化）
_, N_all, g_all = grad_sum(W, X0 + X1, y0 + y1)      # 单进程拼接基准，全局有效目标 N=15
_, n0, g0 = grad_sum(W, X0, y0)                      # rank 0: 12 个有效目标
_, n1, g1 = grad_sum(W, X1, y1)                      # rank 1:  3 个有效目标（其余 -100）
N, R = n0 + n1, 2
g_ddp_ok  = ((R * g0 / N) + (R * g1 / N)) / R        # 默认 DDP 1/R 平均：与 g_all / N 一致
g_ddp_bad = ((g0 / n0) + (g1 / n1)) / R              # 错法：各卡先 mean 再平均，短卡被放大
```

从仓库根目录执行（同时覆盖 `K=1` 单步与 `K=2` `no_sync()` 梯度累积，注意区分测试层级）：
- **归一化等价性测试（仅需 Python ≥ 3.10 标准库，手工模拟 DDP 的 `1/R` 平均）**：`python3 scripts/verify_ddp_token_mean.py`；
- **真实两进程 CPU Gloo DDP 实测（需 `torch >= 2.1`，无需 GPU）**：`python3 scripts/verify_ddp_token_mean.py --real-ddp`。

两者在浮点误差内一致，归一口径才算过关；第一篇与第四篇都引用这一份口径。

常见的错法是每个 rank、每个 micro-batch 各自先取平均，再对这些平均值取平均。算术：两个 micro-batch，一个有 4000 个有效目标，一个因为序列断尾只有 400 个，各自平均再合并，后者每个 token 的权重是前者的 10 倍。预训练里序列多数是满的，这个偏差通常很小；最后一个不满的 batch、长度分桶之后的短序列桶、以及第四篇 mask 之后的 SFT，是它变大的地方。

### 1.3 反向与常驻状态

反向路径比前向更容易被讲丢。交叉熵对 logit 的梯度是 $$\mathrm{softmax}(z) - y$$，它先穿过 LM head，再穿过每一层的 attention 和 FFN（或 MoE 专家），最后到达 embedding。AdamW 用这份梯度更新的是优化器状态里的动量和方差，再写回权重。因此常驻显存里有三份不同的东西：计算用的低精度权重、FP32 master weight、Adam 的两个矩。图 1 里 AdamW 用虚线框，是因为它不在前向计算图上，但每一步都在。

Activation checkpointing 不改变这个箭头的方向，只把「保存下来的激活」换成「反向时重算」。它省的是激活显存，不省参数，也不省 logits。logits 为什么会单独把卡打满，仍然是上一篇并行文章的问题。

### 1.4 指纹与日志

这张图还故意没画 batch 指纹。指纹不参与梯度，但 spike 发生时，没有它你就无法把一次跳变指回第一篇的 manifest。日志里至少要能对上：step、loss、全局 grad norm、embedding 的 grad norm、attention logit 的最大值、输出 $$\log Z$$、以及这个 batch 的数据 ID。

| 字段 | 记什么 | 第六节哪一步用它 |
|---|---|---|
| `step`、`loss` | 更新步数；按 1.2 节口径归一的损失 | 判断是否自行恢复 |
| `n_valid_tokens` | 这一步的全局有效 token 数 | 排除「只是分母变了」 |
| `global_grad_norm` | 裁剪之前的全局梯度范数 | 领先信号；裁剪之后的值看不出尖峰 |
| `emb_grad_norm` | embedding 参数的梯度范数 | 指向 embedding 的那一格 |
| `max_attn_logit` | 各层注意力分数的最大值 | 指向 attention 的那一格 |
| `output_log_z` | 输出 logits 的 logsumexp 均值 | 指向 LM head 的那一格 |
| `batch_digest` | 这一步消费的 shard、偏移和文档 ID 的摘要 | 重放同一批数据；指回 manifest |

`global_grad_norm` 记裁剪之前的值。裁剪之后的范数被上界压平，真正的尖峰在日志里消失了。`batch_digest` 存摘要即可，完整的文档 ID 列表由第一篇的 manifest 按 step 反查。

---

## 二、Scaling Laws 决定的是搭配，不是一个魔法比例

![同一笔训练算力下的 compute-optimal 与 inference-optimal](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-2.png)

*图 2：左图的橙点是固定 FLOPs 下 loss 曲线的最低点。右图的绿点故意离开最低点，换更小的模型和更多 token。曲线是示意图。*

### 2.1 一笔预算，两种花法

训练一个 dense Transformer 的算力可以近似成

$$
C \approx 6ND
$$

其中 $$N$$ 是参数量，$$D$$ 是训练 token 数：前向每个参数每个 token 大约 2 次浮点运算，反向大约是前向的两倍。这个近似不含注意力里随序列长度增长的那一项，序列不太长时可以忽略，第三篇的长上下文阶段不能。拿 Llama 3 405B 验一遍，算术：$$6\times 405\times 10^{9}\times 15.6\times 10^{12}$$ 约为 $$3.8\times 10^{25}$$，和报告给的训练预算对得上。

预算 $$C$$ 固定时，$$N$$ 和 $$D$$ 此消彼长。Scaling law 回答的是这条曲线上哪一点的 loss 最低。

[Kaplan 等（2020）](https://arxiv.org/abs/2001.08361)在当时的拟合里让参数量比数据量涨得更快。[Chinchilla](https://arxiv.org/abs/2203.15556)在同一笔计算预算上扫模型大小，得到的是参数和 token 大致同比缩放，常用的记忆点是约 20 token/参数。这是他们的数据、tokenizer 和拟合下的最低点，不是物理常数。数据变干净、重复策略变了，最低点会移动。

### 2.2 Llama 3 的 isoFLOP

Llama 3 没有直接套 20 这个数。他们在 $$6\times 10^{18}$$ 到 $$10^{22}$$ FLOPs 上做 isoFLOP：每个预算训练若干尺寸，用二次曲线找 loss 最低的那一档，再拟合「最优 token 数随预算怎么涨」。拟合出来的是一条幂律，最优 token 数大约按预算的 0.53 次方增长；指数若正好是 0.5，就是 Chinchilla 的「参数和 token 同比缩放」。把这条线外推到 $$3.8\times 10^{25}$$ FLOPs，得到的建议是约 402B 参数配约 16.55T token，最后落地的是 405B 和 15.6T。

这里的外推跨了三个多数量级：拟合用的最大预算是 $$10^{22}$$，旗舰的预算是它的三千多倍。两个对他们有用、也容易被讲丢的结论是：

1. 预算越大，最低点附近越平。旗舰尺寸对「参数和 token 对调一小截」不敏感，所以他们最终选了 405B，对应训练预算 $$3.8\times 10^{25}$$ FLOPs、15.6T token。报告把这个尺寸称为**在他们自己的 scaling law 下近似 compute-optimal**。
2. 8B 和 70B 被故意训过这个最低点。同样的推理预算下，更小的模型多吃 token，部署更便宜。这不是「没按 scaling law」，而是目标从「这笔训练 FLOPs 的最低 loss」换成了「上线之后每个 token 的成本」。

第二条换的那个目标可以写成一笔账。模型上线后，每生成或处理一个 token 的前向大约是 $$2N$$ 次浮点运算。设整个服务周期一共处理 $$D_{\mathrm{inf}}$$ 个 token，总算力是

$$
C_{\mathrm{total}} \approx 6ND + 2ND_{\mathrm{inf}}
$$

前一项付一次，后一项随用量涨。$$D_{\mathrm{inf}}$$ 超过 $$3D$$ 之后，推理就成了大头。这时把 $$N$$ 减半、把 $$D$$ 加倍，训练预算不变，推理的开销减半，代价是离开 isoFLOP 的最低点、loss 略高一点。最低点附近越平，这笔交换越划算。[Sardana 等](https://arxiv.org/abs/2401.00448) 把推理用量放进目标之后重新推了这条最优线，结论是用量越大，越应该选更小的模型、训更多的 token。8B 和 70B 的选择是这条线上的点。

### 2.3 这些拟合里的「参数量」

按 Chinchilla 的 20 token/参数，405B 配 15.6T（约 38 token/参数）会显得 token 偏多。和 Llama 3 自己的结论放在一起并不矛盾：最低点跟数据和拟合走，不跟 2022 年的一个比值走。这些拟合里的「参数量」默认是每个 token 都参与更新的 dense 参数。MoE 的总参数和激活参数是两笔账：DeepSeek-V3 的 671B 不能直接拿去和 Chinchilla 的 20 token/参数比，训练算力更接近每个 token 激活的约 37B。把哪一个数放进拟合，必须写在坐标轴上。

### 2.4 从 loss 到 benchmark，要两步

Scaling law 直接预测的是验证 loss，不是 benchmark。准确率是离散的：一道选择题，模型给正确选项的概率从 0.26 升到 0.49，只要还没超过别的选项，准确率一点不动；再升一点越过去，准确率跳一格。小模型大多落在接近随机的那一段，拿它们的准确率直接外推，拟合的是一段平地。

Llama 3 因此分两步。第一步用 compute-optimal 的那批模型，把下游任务上正确答案的负对数似然和训练 FLOPs 关联起来，报告里这是一个线性关系，横轴是对数的 FLOPs。第二步把负对数似然映射成准确率，用的是一条 sigmoid；拟合这条 sigmoid 时除了做 scaling law 的那批模型，还加上了训练算力更高的 Llama 2，因为小模型覆盖不到曲线上升的那一段。

这套外推跨了大约四个数量级，在 ARC-Challenge 上只是略低估了旗舰模型。它能用来选尺寸和数据配比，不能代替第一篇那种受控的数据消融。

---

## 三、架构里，真正改训练的是「梯度落到谁身上」

预训练的主干在 Llama 3 和 DeepSeek-V3 这一代很接近：Pre-Norm、RMSNorm、RoPE、SwiGLU、注意力分数除以 $$\sqrt{d}$$。注意力后来又分开了，第三篇只处理其中和序列长度有关的部分。这些选择影响稳定性，但它们不改变「每个 token 更新整块 FFN」这件事。Dense 和 MoE 改变的是这件事。

![Dense 与 MoE 的梯度落点](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-4.png)

*图 3：Dense 的 MLP 参数每个 token 都会看到梯度。MoE 只有被路由命中的专家收到该 token 的梯度；共享专家不走 Router，每个 token 都经过。谁收到梯度写在节点文字里，颜色仍按系列图例使用。*

### 3.1 DeepSeek-V3 的配置

DeepSeek-V3 的配置可以当作一张具体的对照，而不是「MoE 大概长这样」：61 层、隐藏维度 7168；**前三层仍是普通 FFN**，其余层是 MoE；每层 1 个共享专家 + 256 个路由专家，每个 token 激活 8 个路由专家，并且最多被送到 4 个节点。总参数 671B，每个 token 激活约 37B。算力和激活显存跟的是 37B，通信和专家并行跟的是 256 路路由。

Switch 和 GShard 用 capacity factor 把超出专家容量的 token 丢掉。DeepSeek-V3 的报告里没有这个因子，也没有 token dropping：每个 token 仍然走完 top-8，再加共享专家。最多 4 个节点是路由约束，用来限制跨节点通信，不是把算不完的 token 从 loss 里拿掉。

### 3.2 路由：谁被选中，谁收到梯度

把一个 MoE 层写出来。输入 $$u_t$$ 是第 $$t$$ 个 token 进入这一层 FFN 之前的表示，$$e_i$$ 是第 $$i$$ 个路由专家的中心向量。亲和分是

$$
s_{i,t} = \mathrm{Sigmoid}\big(u_t^{\top} e_i\big)
$$

选出亲和分最高的 $$K_r$$ 个专家，没被选中的门控值置零，选中的在它们之间归一化成 $$g_{i,t}$$。这一层的输出是输入、全部共享专家、和被选中的路由专家三部分之和：

$$
h_t = u_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(u_t)
$$

V3 取 $$N_s=1$$、$$N_r=256$$、$$K_r=8$$。亲和分用的是 sigmoid 而不是在全部专家上做 softmax，归一化只发生在被选中的专家之间。

梯度的落点从这两个式子直接读出来。$$g_{i,t}$$ 为零的专家，这个 token 对它没有梯度：图 3 里「未选中」的那一格。被选中的专家收到两路梯度，一路经过 $$\mathrm{FFN}^{(r)}_i$$ 的参数，一路经过门控值回到 $$e_i$$。Top-k 的选择本身是离散的，不传梯度：一个专家这一步没被选中，它的中心向量就不会因为这个 token 而移动。专家之间的负载一旦不均，没有外力时不会自己纠正，被选得多的专家学得多、更容易再被选中。

负载均衡是第二个目标，会和语言模型损失抢梯度。辅助损失太大，专家利用更匀，但语言建模变差。DeepSeek-V3 的做法是把均衡移出 loss 的主项：

- 每个专家有一个 bias $$b_{i}$$。**Top-k 看的是亲和分加 bias，乘进专家输出的门控值仍用原来的亲和分。** 也就是选人时比较的是 $$s_{i,t}+b_i$$，算 $$g_{i,t}$$ 时用的还是 $$s_{i,t}$$。bias 不进计算图，每个 step 结束时统计这一步每个专家的负载，过载的把 bias 减去 $$\gamma$$，欠载的加上 $$\gamma$$。前 14.3T token $$\gamma=0.001$$，最后 500B 设为 0。
- 仍保留一条很弱的序列级均衡损失，系数 $$\alpha=10^{-4}$$，用来避免单条序列走向极端，而不是用来把 batch 级均衡做满。

bias 这条路的要点是它不产生梯度。辅助损失是通过梯度去改专家的中心向量和上游的表示，语言模型损失也在改同一批参数，两者直接相争。bias 只在 Top-k 的比较里加一个偏移，改的是「这一步谁被选中」，不向任何参数回传。均衡和语言建模因此走的是两条互不相交的路。

![DeepSeek-V3 的 MoE 路由：选人看 s+b，门控只用 s](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-7.png)

*图 4：DeepSeek-V3 的一个 MoE 层。实线是前向；bias 那条虚线不是梯度，它在优化器之外按每步负载更新，只进 Top-k 的比较，不乘进输出。共享专家不走 Router。*

他们在小模型上比过三种做法。1B 规模的验证 loss 是：序列级辅助损失 2.258，无辅助损失的 bias 方法 2.253，batch 级辅助损失也是 2.253。3B 上同样是序列级更差，另外两种打平。所以「去掉辅助损失」本身不是魔法；**把均衡从「每条序列上都强行均匀」改成「batch 上均匀，或用 bias 在优化器之外调节」**，才是那次实验里 loss 下降的来源。

### 3.3 MTP：多一条损失

还有一个容易被当成架构花活、其实是训练目标的改动：Multi-Token Prediction。除了下一个 token，模型再用一层额外的 Transformer block 预测再下一个 token。

结构上它是串在主干后面的。第 $$k$$ 个 MTP 模块拿两样东西：上一级在位置 $$i$$ 的表示，和位置 $$i+k$$ 上那个真实 token 的 embedding。两者各过一次 RMSNorm，拼起来，经一个投影矩阵压回隐藏维度，再过这个模块自己的一层 Transformer block，最后用主模型的输出头预测位置 $$i+k+1$$ 的 token。Embedding 和输出头都和主模型共享，模块自己的参数只有那个投影和那一层 block。总的 MTP 损失是各级交叉熵的平均乘以权重：

$$
\mathcal{L}_{\mathrm{MTP}} = \frac{\lambda}{D}\sum_{k=1}^{D}\mathcal{L}^{k}_{\mathrm{MTP}}
$$

它和 [Gloeckle 等](https://arxiv.org/abs/2404.19737) 的多 token 预测不是一种结构。后者在共享主干上并行接几个独立的输出头，各自预测未来的第 1、2、3 个 token，头与头之间互不相见。V3 是顺序预测：预测再下一个 token 时，条件里有前一个真实 token 的 embedding，每一级都保持完整的因果链。

![DeepSeek-V3 的 Multi-Token Prediction 模块](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-8.png)

*图 5：MTP 模块串在主干之后，和主模型共享 embedding 与输出头。它的输入是上一级的表示和下一个真实 token 的 embedding。虚线框表示推理时可以丢掉这一层。*

深度 $$D=1$$，损失权重 $$\lambda$$ 在前 10T token 为 0.3，之后为 0.1。推理时可以丢掉这层，主模型独立工作；也可以留着做推测解码。报告给出的接受率大约 85%–90%，解码吞吐约 1.8 倍。训练侧该记住的是：主 loss 不再是唯一的梯度来源，调 $$\lambda$$ 就是在调「未来 token」占更新的比例。

注意力的 $$1/\sqrt{d}$$ 留到第六节。它是尺度问题，不是 MoE 问题。并行怎么把专家和序列切开，回到并行那篇文章。

---

## 四、学习率日程：衰减一开始，数据实验的含义就变了

![Llama 3 与 DeepSeek-V3 的学习率日程](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-3.png)

*图 6：两条曲线都是示意，标注的 step、token 和学习率来自各自的技术报告。*

### 4.1 两条日程

Llama 3 405B 用的是经典形状：AdamW，峰值学习率 $$8\times 10^{-5}$$，线性 warmup 8,000 step，然后余弦衰减，在 1,200,000 step 上收到 $$8\times 10^{-7}$$。Batch 先小后大，理由写的是前期稳定、后期效率：最初 4M token、序列长度 4096；在 252M token 之后把这些值加倍；在 2.87T token 之后 batch 再加倍到 16M。报告的措辞在中间档容易读成「8M 条序列」，那会意味着一步大约 650 亿 token，和后文 16M 的训练配置对不上。这里按「token 数和序列长度一起加倍」理解：中间档是 8M token、序列 8192。序列一加倍，activation 和 logits 的形状一起变，这不是把学习率画成余弦就能解释的。

DeepSeek-V3 更接近 [MiniCPM](https://arxiv.org/abs/2404.06395) 推广的 warmup–stable–decay，但衰减段不是一次收完。AdamW 的 $$\beta_{1}=0.9$$、$$\beta_{2}=0.95$$、weight decay 0.1，梯度裁剪 1.0。学习率 2,000 step 升到 $$2.2\times 10^{-4}$$，**保持到 10T token**，再用 4.3T token 的余弦降到 $$2.2\times 10^{-5}$$，最后 500B 里先用这个学习率走 333B，再用 $$7.3\times 10^{-6}$$ 走 167B。序列长度预训练阶段固定 4K。Batch 在前 469B token 里从 3072 条序列增到 15360 条，大约是 $$1.3\times 10^{7}$$ 到 $$6.3\times 10^{7}$$ token/step，之后保持 15360。

### 4.2 平台的含义

常数平台的工程含义是：还没承诺衰减之前，可以按同一学习率继续加 token，再决定何时进入 decay。衰减一旦开始，loss 的下降里就混进了学习率本身。第三篇会把高质量数据的升配放在这个窗口附近讨论；这里先记住实验约束——**不固定 token 数、日程和初始化，就不能把退火期的涨点归因于「低学习率更容易记住好数据」。**

### 4.3 batch 为什么先小后大

两家的 batch 都在训练早期爬坡：Llama 3 从 4M token 到 16M，V3 从 3072 条序列到 15360 条。Llama 3 给的理由是一句话：小 batch 在早期提高稳定性，大 batch 在后期提高效率。V3 没有写理由。

这句话背后有一个可以引用的概念，临界 batch size。batch 加倍，一步的梯度噪声减小，但超过某个大小之后，继续加倍换不来等比例的步数节省，多出来的 token 被浪费了。[Zhang 等](https://arxiv.org/abs/2410.21676) 在预训练设置里量过这个临界值，它随训练的推进而增大。照这个结论，早期用小 batch 是不浪费 token，后期放大 batch 是在数据效率不掉的前提下换吞吐。这是文献对这类日程的解释，两份报告自己没有这样论证。

batch 变了，第六节的日志也跟着变。全局梯度范数的噪声底随 batch 增大而降低，爬坡前后的 grad norm 不在同一个基线上；每步的 token 数变了，按 step 画的曲线和按 token 画的曲线会错开。记日志时横轴用累计 token 数，batch 切换的位置单独标出来。

### 4.4 优化器的两个细节

Llama 3 405B 那一段没有重复 $$\beta$$、weight decay 和 clip。不要从 Llama 2 或从 DeepSeek 把这些数抄过去当作 Llama 3 的事实。

DeepSeek 把 $$\beta_{2}$$ 写成 0.95 而不是 0.999，报告没有写动机。能从这个数直接算出来的是二阶矩的记忆长度，算术：指数滑动平均的半衰期是 $$\ln 0.5/\ln\beta_{2}$$，0.95 对应约 14 步，0.999 对应约 693 步。Adam 的步长是梯度除以二阶矩的平方根。一个参数长期只有很小的梯度，二阶矩也很小；梯度突然变大时，$$\beta_{2}=0.999$$ 的二阶矩要几百步才跟上，这期间的步长被一个过时的小分母放大。0.95 时十几步就跟上了。这是从更新公式读出来的预防作用，不是 spike 已经发生后的诊断。

AdamW 也不是此后唯一的优化器。2025 年的 [Kimi K2](https://arxiv.org/abs/2507.20534) 用 MuonClip（Muon + QK-Clip）压住注意力 logit，并报告预训练 15.5T token 期间没有 loss spike。QK-Clip 和第六节的 QK-Norm 名字相近，做的不是一件事。QK-Norm 改前向：每次算注意力之前把 query 和 key 归一化。QK-Clip 不改前向：每步更新之后检查各个注意力头的最大 logit，超过阈值就把这个头的 query 和 key 投影权重按比例缩小。前者是结构里常驻的一个算子，后者是优化器旁边的一道事后检查。AdamW 仍是下面这张表里两家的选择。

| | Llama 3 405B | DeepSeek-V3 |
|---|---|---|
| 参数 | 405B，全部激活 | 671B 总参数，每 token 约 37B 激活 |
| Token | 15.6T | 14.8T |
| 优化器 | AdamW；β、weight decay、clip 未在该段写明 | AdamW，β=(0.9, 0.95)，wd 0.1，clip 1.0 |
| 峰值 LR | 8×10⁻⁵ | 2.2×10⁻⁴ |
| 日程 | warmup 8k step，余弦收到 8×10⁻⁷ | 常数到 10T，再余弦，最后两级平台 |
| 序列 | 4096 → 8192 | 预训练 4096；之后另做 32K/128K 扩展 |
| 稳定性自述 | 很少 loss spike，没有为发散做干预 | 没有不可恢复的 spike，没有回滚 |

---

## 五、精度：降的是 GEMM，不是所有算子

### 5.1 默认配方

默认配方仍是 BF16 计算、FP32 master weight 和 Adam 状态。BF16 的指数位和 FP32 一样宽，attention 分数不容易像 FP16 那样直接溢出。GLM-130B 的 spike 发生在 FP16 栈上，报告没有做 BF16 对照。指数位同宽，所以换 BF16 有可能消掉其中一批溢出；这是从数值格式推出来的，不是那份报告的结论，也覆盖不了范数本身在漂的情况。

### 5.2 V3 的 FP8 覆盖了什么

DeepSeek-V3 的 FP8 不是「整个模型用 FP8 训练」。三个 GEMM——前向、激活梯度、权重梯度——用 FP8 输入，累加再抬回更高精度。激活按 1×128 分块缩放，权重按 128×128 分块缩放，用来避免一个离群值把整块的 scale 撑爆。以下部分保持原来的 BF16 或 FP32：**embedding、输出头、MoE 门控、Norm、attention**。master weight、权重梯度和优化器状态也保持更高精度。

### 5.3 细粒度缩放和累加精度

FP8 只有 8 位，能表示的动态范围很窄。量化之前要先除以一个缩放因子，把数值挪进可表示的范围。缩放因子取多大的一块数据来定，是这套方案的核心。

常见的做法是整个张量共用一个缩放因子，取张量里绝对值的最大值。一个离群值就能把这个因子撑大，其余所有数被挤到零附近的几个格子里，精度几乎丢光。激活里这种离群值很常见。V3 把块切小：激活按每个 token、每 128 个通道一块，权重按 128 乘 128 一块，各算各的缩放因子，离群值只影响它所在的那一小块。缩放因子是在线算的，每次用当前这一块的最大绝对值，不沿用历史统计。

之前的 FP8 训练方案常在不同的张量上混用两种 FP8 格式，一种多给指数位，一种多给尾数位。V3 写明它没有这样做，所有张量都用尾数位更多的那一种；报告把这归因于细粒度缩放：块内的数值范围已经被缩放因子收窄，不再需要靠格式里的指数位去覆盖。

第二处是累加。矩阵乘法要把很多个乘积加起来，报告指出硬件上 FP8 矩阵乘的累加器保留的精度有限，内积的维度一大，累加误差就显著。V3 的处理是每累加一段就把中间结果搬到高精度的寄存器里，乘上缩放因子再继续加。细粒度的缩放因子正好在这一步被乘回去，两件事是配套的。

存储侧也分了档：AdamW 的一阶矩和二阶矩用 BF16 存，master weight 和用于梯度累积的梯度仍是 FP32。图 7 把这几样归在「高于 FP8」的一侧，它们彼此的精度并不相同。

### 5.4 0.25% 这个数的口径

他们用来和 BF16 对比的相对 loss 误差低于 0.25%，这个数来自接近 DeepSeek-V2-Lite 和 V2 的规模、大约 1T token 的验证，不是 671B 全程对 BF16 重训一遍的差值。671B 本身没有不可恢复的 spike，说明这套「GEMM 用 FP8、敏感算子留高精度」在那次运行里站得住；它不说明任意一个 FP8 内核都可以打开。

精度故障和数据故障的分界很具体：同一 batch 换一组机器或换一个集合通信实现就不再出现 NaN，先查缩放、累加和 all-to-all，不要先去删文档。

![DeepSeek-V3 混合精度边界：降的是线性层 GEMM，不是所有算子](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-6.png)

*图 7：DeepSeek-V3 的混合精度边界。实线是前向计算与权重写回，虚线是回传给常驻高精度状态的梯度。左框三个线性层 GEMM 使用细粒度分块缩放的 FP8 输入并抬回高精度累加；右框敏感算子以及常驻的 FP32 master weight、权重梯度存储和 AdamW 状态保持高精度。*

### 5.5 每十亿有效训练 token 的账单

单看公式 $$C \approx 6ND$$ 或硬件标称的 FP8 峰值算力，常会出现「理论上 FLOPs 更低、实际墙钟却没有更快」的反差。把同一笔 **1B 有效训练 token**（即 10 亿个 shift 后真实产生交叉熵的目标 token）的成本摊开记账，差距马上显形。下面给出一张**记账模板（算式与待填字段，无公开实测日志时不编造数字）**：

| 账目项 | 怎么算 / 从哪读 | 配方 A（例：Dense BF16） | 配方 B（例：MoE FP8） |
|---|---|---|---|
| 总参数 / 每 token 激活参数 | 模型配置（MoE 必须分开报） | N_total = N_act | N_total 与 N_act 分列 |
| 理论训练 FLOPs（每 1B 有效 token） | 约 6 · N_act × 10⁹（不含长序列 S² 项） | 待填 | 待填 |
| 空填充与截断浪费占比 | 1 − (有效目标 token ÷ 前向总 token)（来自 packing 统计） | 待填 | 待填 |
| Activation 重算比例 | 开启 checkpointing 后额外前向占比 | 待填 | 待填 |
| 通信与负载失衡占比 | DP all-reduce、TP、以及 MoE all-to-all / 拖尾等待（参见[并行策略文章](/What-Each-Parallelism-Actually-Shards/)） | 待填 | 待填 |
| Checkpoint 写盘与验证停顿 | 写盘阻塞时间占总墙钟比例 | 待填 | 待填 |
| 实测有效吞吐（tokens / s / GPU） | 实测有效目标 token ÷（总卡数 × 墙钟秒数） | 待填 | 待填 |
| **每 1B 有效 token 实付卡时** | 10⁹ ÷（实测有效吞吐 × 3600） | 待填 | 待填 |

真正该拿去比预算的是最后一行「实付卡时」，而不是第二行的理论 FLOPs。MoE 按激活参数算理论计算量小得多，但一旦跨节点 all-to-all 通信或路由负载不均把 GPU 卡在同步等待上，或者激活重算与未打满的 padding 吃掉有效吞吐，理论上的算力优势就会在墙钟里消失；FP8 也同理，只有当 GEMM 占主导、细粒度缩放与通信开销不反噬时，端到端吞吐才会兑现。

---

## 六、Loss spike：先分类，再动旋钮

Loss spike 指的是 loss 在很少的 step 内明显跳起。它可能在几十到几百 step 里自己回到原轨迹，也可能走到 NaN。跳一次不等于配方错了。Llama 3 405B 和 DeepSeek-V3 的正式运行都报告没有被迫回滚。下面的路径是异常分支。

历史上写得最清楚的两次相反结论，应该放在任何「一定是坏数据」之前：

- **PaLM 540B** 大约出现 20 次 spike，尽管开了梯度裁剪。处理是：从 spike 开始前大约 100 step 的 checkpoint 重开，跳过前后大约 200–500 个 batch。他们把 spike 周围的 batch 拿到**更早的 checkpoint** 上重训，**没有再次跳变**。因此那次 spike 不是数据单独的属性，而是某一批数据和当时参数状态碰在一起。
- **GLM-130B** 在 FP16 混合精度下，梯度范数会先跳，loss 过几步才塌。异常梯度主要在 embedding。他们用 Embedding Gradient Shrink：前向值不变，反传时 embedding 梯度乘 0.1。最终运行里晚阶段仍有三次发散，继续把这个系数再缩小还能稳住。这和 PaLM 的「跳过 batch」不是同一类修复。

![Loss spike 的诊断分支](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-5.png)

*图 8：上面两条分叉回答「要不要动数据和 checkpoint」。下面四格回答「信号已经指向某一层时，旋钮是哪一个」。梯度裁剪和降低学习率是围栏，放在诊断之后。*

### 6.1 重放实验：同一次尖峰，怎样决定隔离数据还是回滚

先把「公开报告里已经发生过的事实」和「本篇设计的重放规程」明确分栏，避免把工程规程归给论文：

| 分栏 | 内容 |
|---|---|
| **公开报告事实** | PaLM 540B：约 20 次 spike，从 spike 前约 100 步 checkpoint 回滚并跳过约 200–500 batch；拿更早 checkpoint 重训同一批数据未复现（状态×数据交互）。GLM-130B：FP16 下 embedding 梯度范数先跳、loss 后塌，反向对 embedding 梯度乘 0.1 稳住。 |
| **本文重放规程（工程设计）** | 用下方 2×2「状态 × 数据」矩阵做受控重放，固定精度与随机性设置，再决定是回滚跳过、调数值旋钮，还是隔离样本回写第一篇 sidecar。 |

动手重放前，先看两道前置判断：这次跳变有没有在几十步内自行恢复，以及 1.4 节的五项领先信号（`global_grad_norm`、`emb_grad_norm`、`max_attn_logit`、`output_log_z`、`n_valid_tokens`）是否仍然有界。若自行恢复且全部有界，记下 step 与 `batch_digest` 即可，不要为了一次尖峰改五个超参。

若没有恢复，或者走向 NaN，就按下面的 **2×2 状态 × 数据矩阵**做受控重放。**关键前提是完整恢复而不只是加载权重**：必须同时恢复模型权重、AdamW 优化器一二阶矩、学习率日程步数、数据游标与采样顺序、各卡 RNG 随机状态，以及适用的精度状态（如 FP8 缩放统计）；并且保持并行拓扑、精度与确定性设置不变。每次重放统一记录 `batch_digest`/文档 ID、裁剪前梯度范数、`max_attn_logit`、输出 $$\log Z$$ 与首次出现异常的层号。

| | 可疑 batch（由 manifest 按 step 反查） | 同形状对照 batch（相同有效目标数与序列长度） |
|---|---|---|
| **尖峰前状态**（紧邻 spike 前的完整 checkpoint） | **格 A（基准复现）**：确认在原状态下能否复现；若换机器或换集合通信实现后不再 NaN，先查硬件、通信与 FP8 累加 | **格 B（换数据验状态）**：若对照 batch 也炸，说明问题已蓄积在权重/优化器状态里，按首发异常层去动 6.2 节对应旋钮 |
| **更早状态**（早于 spike 约 100 步或更早的完整 checkpoint） | **格 C（换状态验数据）**：若格 A 炸而格 C 不炸，指向「状态 × 数据」交互；若跨多个更早状态都复现，构成隔离并审计样本的理由 | **格 D（阴性对照）**：预期全程平稳；若格 D 也异常，说明重放环境、代码或配置本身已漂移，前三个格子的结论全部作废 |

![Loss Spike 的 2×2 重放矩阵：状态 × 数据](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-9.png)

*图 9：2×2 重放矩阵。顶部蓝框列出完整恢复前提，四格按「状态 × 数据」拆开根因，虚线框为守住实验有效性的阴性基线对照。*

读这张四格表要守住三条克制边界：

1. **只在格 A 复现（B、C、D 正常）**：优先按状态与样本的交互处理——参照 PaLM 从更早 checkpoint 回滚并跳过覆盖 spike 前后的那一段 batch。这要求 **checkpoint 保存间隔必须短于回滚窗口**；每 1000 步才存一次，就拿不出可用的回滚点。
2. **格 A 与格 C 均复现（B、D 正常）**：这是**隔离这批样本并做内容审计的充分理由**，但**不是宣判该文档必然有错**——有时只是合法的极端长数字串、罕见 Unicode 或特殊代码结构碰到了当前 tokenizer/精度边界。通过第一篇 manifest 反查出具体 `doc_id`，写入 sidecar 隔离区并抽检原文，而不要只跳过 step 号（只跳 step 号，下一轮 shuffle 同样的页面还会进来）。
3. **单次不复现不能证明数据干净**：如果格 A 在某次重放里没再触发，只说明在当前状态、通信归约顺序或随机状态下未触发，不能把这批数据直接打上「已证实无害」的标签；同样，格 A、B 同时复现时，不要去删无辜文档，立刻转向下一节的三个数值旋钮。

### 6.2 三个数值旋钮，对应三种不同的爆炸

**Embedding 梯度先于 loss 跳。** GLM 的实现等价于：前向仍输出原来的 embedding，反传梯度乘 $$\alpha$$（他们用 0.1）；在 PyTorch 里只需写成 `emb * alpha + emb.detach() * (1.0 - alpha)`。

注意「缩小 embedding 梯度」与「给 embedding 参数组单独设更小的学习率」是**两种不同的干预**，不要混成一件事。在 AdamW 下，直接把梯度乘 $$\alpha$$ 会同时缩放写入优化器的一阶矩 $$m_t$$ 和二阶矩 $$v_t$$（当 $$\epsilon$$ 不可忽略或处在历史二阶矩尚未衰减完的过渡步时，实际更新量并不保证按 $$\alpha$$ 同比例缩小，且会改变 embedding 相对全局梯度裁剪的占比）；而单独调低该参数组的学习率则是按固定比例直接缩步长，不改变梯度进入二阶矩的尺度。两者都不要与「整个模型降学习率」混成一步。

**Attention logit 先炸。** 分数是

$$
\mathrm{score}(q, k) = \frac{q k^{\top}}{\sqrt{d}}
$$

其中 $$1/\sqrt{d}$$ 假定 $$q$$、$$k$$ 的分量是 $$O(1)$$。向量范数变大时，有效温度按范数的乘积涨，除以 $$\sqrt{d}$$ 补不上。softmax 饱和之后，梯度集中在极少数位置，下一次更新更容易把范数再推高。[ViT-22B](https://arxiv.org/abs/2302.05442) 把这个问题记成 logit 可以长到数万，并在点积前对 query 和 key 做归一化。语言模型里的常见形式是 QK-Norm：仍保留 $$1/\sqrt{d}$$，但先把 $$q$$、$$k$$ 拉回单位量级。

```python
def qk_norm_scores(q, k, eps=1e-6):
    # 放在点积之前。这里写成 RoPE 之前：先把向量拉回单位量级，再旋转。
    # RoPE 是正交变换，不带逐通道缩放时，先旋转再归一化在精确算术下与此可交换；
    # 带逐通道缩放时两种顺序得到的 q、k 不同。无论哪种，平方和都要在 FP32 里算。
    def rms(x):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

    q, k = rms(q), rms(k)
    # 分数和 softmax 都留在 fp32。写回激活时再 cast 回 bf16。
    return (q @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
```

[Gemma 2](https://arxiv.org/abs/2408.00118) 用的是另一种钳制，不改向量范数，只把已经算出的 logit 压进一个光滑上界：$$\mathrm{cap}\cdot\tanh(x/\mathrm{cap})$$。attention 的 cap 是 50，最终输出 logit 的 cap 是 30。它和 QK-Norm 可以同时存在，但它们改的不是同一个量：一个管点积之前的向量，一个管点积之后的分数。

DeepSeek-V3 没有把 Gemma 的 softcap 写进报告。他们写的是：在 MLA 压缩后的隐向量上再加 RMSNorm，并在宽度瓶颈处乘额外的缩放因子。那是同一类「不要让宽度突然变窄的地方把尺度放大」的约束，不能把它复述成 QK-Norm。

softmax 用 FP32 计算，解决的是溢出，不是范数增长。GLM 在 FP16 上已经证明：分数一旦超出表示范围，后面的技巧都看不到真实梯度。BF16 或 FP32 softmax 是底线；QK-Norm 和 softcap 才是针对「尺度在漂」的修改。

**输出的 $$\log Z$$ 在漂，attention 并没有一起炸。** 交叉熵只看见正确 token 的 logit 与 $$\log Z$$ 的差。所有 logit 一起平移时，概率几乎不变，但 $$\log Z = \mathrm{logsumexp}(z)$$ 可以一直变大，直到溢出。PaLM 加的 z-loss 是

$$
\mathcal{L}_z = 10^{-4} \, \mathbb{E}\!\left[\log^{2} Z\right]
$$

它惩罚的是 LM head 的尺度，不是 attention；在 PyTorch 里即 `coef * torch.logsumexp(logits.float(), dim=-1).square().mean()`。系数 $$10^{-4}$$ 是 PaLM 的选择；换一个模型和词表，这个数要跟着 $$\log Z$$ 的尺度重扫。

### 6.3 不要先做的两件事

把全局梯度裁剪从 1.0 收到 0.3，或者把峰值学习率砍半，经常能让曲线看起来恢复。它们把更新的幅度按住了，没有告诉你幅度来自坏文档、embedding、attention 还是 FP8 的 scale。一次运行里同时改裁剪、学习率、数据和 Norm，下一次 spike 你仍然不知道是哪一项起了作用。

顺序应该是：日志五项齐全 → 判断是否自行恢复 → 重放，区分「状态×数据」和「数据本身」→ 若某个领先信号已经指向 embedding、attention 或 $$\log Z$$，只改对应的那一个旋钮 → 裁剪和学习率留到这些都对不上的时候，并且一次只动一个。

---

## 七、两套公开运行，稳定来自不同的地方

把第四、五、六节收成一次对照。

Llama 3 405B 是 Dense、BF16、长余弦、batch 和序列长度一起加。报告的稳定性结论是：spike 很少，**没有为了发散去做干预**。它没有公开一套 QK-Norm 或 z-loss 的开关列表。能从报告里拿走的工程事实是：早期更小的 batch、以及一个一直衰减到很低的余弦，对这次 405B 运行是够的。8B/70B 的「训得比 compute-optimal 更久」是推理成本决策，不是稳定性技巧。

DeepSeek-V3 是 MoE、FP8 GEMM、常数学习率平台、bias 式负载均衡，再加上 MTP 这条额外损失。敏感算子留在高精度，均衡项几乎不进主 loss。报告的稳定性结论是：**没有不可恢复的 spike，也没有回滚**。预训练 2.664M H800 GPU 小时这个数对应 14.8T token 的预训练本身；第一篇引用的 2.788M 还包含上下文扩展和后训练。不要把两个账本加成一次。

两次运行都稳定，只说明这两份 2024 年的配方在它们自己的运行里没有被迫回滚。更晚的运行也没有停在「BF16、早期小 batch、长余弦」这一组组合上：Kimi K2 换成了 MuonClip（Muon + QK-Clip），因为 Muon 更容易把注意力 logit 打爆。PaLM 和 GLM 写的是更大的模型第一次碰到表示范围和状态耦合时实际发生过的事。第六节的五项日志仍然要留：否则下一次不可恢复的跳变，你分不清该回滚、该隔离文档、该查 FP8，还是该查优化器把 logit 推高了。

---

## 八、预训练交出去的是一个 base model

预训练结束时，模型会续写，还不会按问题回答。问「法国的首都是哪里」，续写「德国的首都是哪里」对语言建模完全合理。SFT 才开始改这个条件，那是第四篇，不是第三篇。

留在工程台账上的只有几条硬边界：主监督仍是 shift 后全部有效目标位置（$$z_t \to x_{t+1}$$）上的负对数似然，MoE 的 bias 调节和 MTP 损失都要单独记账，分布式梯度累积须按全局有效目标数 $$N$$ 归一（默认 PyTorch DDP 跨 $$R$$ 卡平均梯度时回传 $$R\cdot S_{k,r}/N$$，若框架已补偿则不得重复乘除）；Scaling 选的是这笔训练 FLOPs 下的参数和 token 搭配，小尺寸训过 compute-optimal 是替线上推理省钱，MoE 不能把 671B 总参数直接丢上稠密的 Chinchilla 轴；学习率一旦进入衰减，数据改动和日程改动就缠在一起，常数平台的价值是把这个决定往后推；Loss spike 先做完整的 2×2「状态 × 数据」重放——只在原状态复现就回滚并跳过该段 batch，跨状态复现才回 manifest 隔离并审计样本（单次不复现不证数据干净），embedding 梯度缩放、独立 LR、attention logit 和 $$\log Z$$ 分别对应不同旋钮。

下一篇接收的是主干训练后段的阶段化 checkpoint（常数平台或衰减窗口），以及第一篇预留的来源、领域、质量、长度标签和可重配数据池。

---

## 参考资料

- [Kaplan et al., Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Hoffmann et al., Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556)
- [Chowdhery et al., PaLM](https://arxiv.org/abs/2204.02311)（loss spike 的重放实验与 z-loss）
- [Zeng et al., GLM-130B](https://arxiv.org/abs/2210.02414)（Embedding Gradient Shrink）
- [Dehghani et al., Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442)（QK-Norm）
- [Hu et al., MiniCPM](https://arxiv.org/abs/2404.06395)（WSD 日程）
- [Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
- [Gemma 2](https://arxiv.org/abs/2408.00118)（attention / logit soft-cap）
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [OLMo 2](https://arxiv.org/abs/2501.00656)（公开配方中的 QK-Norm 与 z-loss）
- [Kimi K2](https://arxiv.org/abs/2507.20534)（MuonClip / QK-Clip）
- [Sardana et al., Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448)（把推理用量放进 scaling law）
- [Gloeckle et al., Better & Faster LLMs via Multi-token Prediction](https://arxiv.org/abs/2404.19737)（并行多头的多 token 预测）
- [Zhang et al., How Does Critical Batch Size Scale in Pre-training?](https://arxiv.org/abs/2410.21676)
