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

大模型在预训练时学的是预测下一个 token。既然每次只预测下一个，读完一篇几千字的文章，难道要把模型从头到尾跑几千遍？

用模型写文章的时候，得等它写完上一个词，才能接着往下写。训练的时候，整篇原文都在手里。比如手册上有一句“1 bar 等于 100 kPa”，模型读到“1 bar 等于”要猜后面的数，读到“100”要猜接下来的单位。这两道题可以同时做。只要用因果掩码挡住每个位置后面的原文，一次前向就能算完这一整页的预测。

一页不够装满一张卡，可以再多放几页。模型大到要用几千张卡一起训练，连一些原来想都不用想的问题也值得重新算一遍。就拿求平均来说，每张卡先算一份平均 loss，再把各张卡的结果平均一次，跟把所有词放在一起算，答案可能差得很远。

<!-- more -->

---

## 一、一次参数更新是怎么算出来的

![一个预训练 step 的前向主流程与梯度回传](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-1.png)

*图 1：一个 training step。实线是前向和权重更新，虚线是回传梯度。AdamW 用虚线边框，表示优化器状态常驻显存，但不在前向计算图上。*

### 1.1 前向与损失

把[打包好的文本](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)记作 $$x$$。先查词表得到每个位置的向量，经过一层层 Transformer，最后把隐藏状态投影回词表，就有了每个位置对下一个 token 的预测。把每层加到残差上的部分简写成 $$\mathrm{Block}_\ell$$，可以写成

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

位置 $$t$$ 的隐藏状态读到了 $$x_{\le t}$$，所以用这里的 $$z_t$$ 去预测右边一格的 $$x_{t+1}$$。把输入和答案错开这一格，代码里一般叫 causal shift。[做指令微调时](/LLM-Training-Pipeline-Part4-SFT/)也一样。

分母里的 $$\mathcal{T}$$ 是真正需要算交叉熵的预测位置集合。一段长度为 $$S$$ 的文本，在窗口内把标签错开一位，最多剩 $$S-1$$ 个目标。如果数据管线单独提供下一个 token 的标签，就可以有 $$S$$ 个。padding、需要隔开的文档边界还会再减掉一些。PaLM 关闭了 label smoothing，主损失就是这里的平均负对数似然，另外还加了后面会讲的 z-loss。

### 1.2 多张卡各算一次平均，差别在哪里

假设第一张卡上有 100 个有效目标，第二张有 900 个。两边分别取平均，再把结果各乘一半，第一张卡上的每个词就有了第二张卡上单个词的 9 倍权重。把两份数据拼在一起算，原本每个词都只占千分之一。

这两种平均都有用处。想让每条序列一样重要，可以先对每条序列取平均，再对序列取平均。想让每个有效 token 一样重要，就得把各卡的损失加起来，除以总的有效目标数。梯度累积也有同样的问题，一次更新要把前面几个 micro-batch 一起算进去。

预训练一般要的是后一种。把梯度累积的 $$K$$ 个 micro-batch 和数据并行的 $$R$$ 个 rank 都写出来。第 $$k$$ 个 micro-batch 在第 $$r$$ 个 rank 上，token 损失加起来是 $$S_{k,r}$$，有效目标有 $$n_{k,r}$$ 个，全局一共 $$N = \sum_{k=1}^{K}\sum_{r=1}^{R} n_{k,r}$$ 个。一次参数更新想要的损失是

$$
\mathcal{L} = \frac{1}{N}\sum_{k=1}^{K}\sum_{r=1}^{R} S_{k,r}
$$

写成代码时还差一步。PyTorch 的 `DistributedDataParallel`（DDP）同步梯度时，默认会把 $$R$$ 个 rank 的梯度取平均，也就是替你除了一次 $$R$$（见 [PyTorch DDP 文档](https://docs.pytorch.org/docs/2.9/generated/torch.nn.parallel.DistributedDataParallel.html)）。所以每个 rank 自己拿去反向的那个数，要先把 $$R$$ 乘回来：

$$
\tilde{\mathcal{L}}_{k,r} = \frac{R \cdot S_{k,r}}{N}
$$

$$N$$ 不用等前向算完才知道。数一下 `labels[:, 1:] != -100` 的个数，跨 rank、跨累积步做一次 `all_reduce` 就有了。有时某个 micro-batch 在某张卡上恰好全是 `-100`，本地一个有效目标都没有。这时别在本地做除法，直接累加 0，不然 `0/0` 会算出 NaN。只要全局 $$N \gt 0$$，这一步就能正常回传。

前 $$K-1$$ 个累积步可以放在 `model.no_sync()` 里，各卡先攒着梯度。到最后一步，DDP 对 $$R$$ 个 rank 取平均，乘上去的 $$R$$ 正好和它除掉的 $$R$$ 消掉，每个参数拿到的就是 $$\nabla_\theta\mathcal{L}$$。有些训练框架或自定义的通信钩子已经替你处理了 $$R$$ 或 $$K$$，那就不要再乘一遍。

这件事我不看打印出来的 `loss`，直接比梯度。固定随机种子，造两个分片，一个有 12 个有效目标，一个有 3 个，再放一个全是 `-100` 的空分片。把数据拼在一起、单进程算出来的 token-mean 梯度当基准。按 $$R\cdot S_{k,r}/N$$ 同步平均的结果，应该在浮点误差内和它一致。各 rank 先取 mean 再平均的那一版会明显偏开。完整的验算在 [DDP 梯度验证脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_ddp_token_mean.py)里，纯标准库能跑，`torch >= 2.1` 下加 `--real-ddp` 还能起两个 CPU 进程实测。在仓库根目录跑下面这段，可以只看一个坐标上的差别：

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

预训练的序列大多是打满的，各卡的有效目标数差不多，这个偏差平时看不出来。最后一个不满的 batch、按长度分桶之后的短序列桶，情况就不一样了。两个 micro-batch 一个有 4,000 个有效目标，一个只有 400 个，各自平均再合并，后者每个 token 的权重是前者的 10 倍。[第四篇](/LLM-Training-Pipeline-Part4-SFT/)做 SFT 时要把 prompt 掩掉，每条样本剩下的目标数差得更多。

### 1.3 反向与常驻状态

交叉熵对 logit 的导数是 $$\mathrm{softmax}(z) - y$$。除以全局分母之后，每个有效位置传回去的是 $$(\mathrm{softmax}(z) - y)/N$$，被忽略的位置是 0。这份梯度先过 LM head，再一层层穿过 attention 和 FFN（MoE 模型里是专家），最后到 embedding。AdamW 拿它更新自己记着的动量和方差，再把新的值写回权重。

所以显存里一直放着三样东西：计算时用的低精度权重，FP32 的 master weight，还有优化器状态。优化器状态默认也是 FP32，DeepSeek-V3 把它压成了 BF16。

激活值是另一笔。Activation checkpointing 做整层重算时，每层先留一份输入；反向走到这一层，再用它重算层内的中间结果。参数和单独放在重算区外的 `[B, S, V]` 那一大块 logits 还占着显存。我在[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)里测过整层重算，驻留的激活少了 95% 以上。按前向 $$F$$、反向约 $$2F$$、全部前向再算一次，且 MFU 分子不计重算来估，一步的计算量从 $$3F$$ 变成 $$4F$$，MFU 最高也只能到 75%。

### 1.4 怎样从 loss 曲线找到当时那批数据

[分布式并行](/What-Each-Parallelism-Actually-Shards/)把一次更新拆给了很多张卡，日志里往往只画出最后那个平均数。真要查某一步的 loss 为什么突然跳高，得有办法从曲线上找回当时的输入。为此，除了记录几个中间量，我还会给每个 batch 留一份摘要，能沿着它查到训练清单里的原始文档。

<div style="overflow-x:auto" markdown="1">

| 字段 | 记什么 | 第六节哪一步用它 |
|---|---|---|
| `step`、`loss` | 更新步数；按 1.2 节的算法归一的损失 | 判断跳变是否自行恢复 |
| `n_valid_tokens` | 这一步的全局有效目标 token 数 | 排除「只是分母变了」 |
| `global_grad_norm` | 裁剪之前的全局梯度范数 | 它比 loss 先动；裁剪后的值会把尖峰压平 |
| `emb_grad_norm` | embedding 参数的梯度范数 | 定位 embedding 梯度爆发 |
| `max_attn_logit` | 各层注意力分数的最大值 | 定位 attention logit 失控 |
| `output_log_z` | 输出 logits 的 logsumexp 均值 | 定位 LM head 尺度漂移 |
| `batch_digest` | 本步消费的 shard、偏移与文档 ID 摘要 | 精确重放同一批数据，指回 manifest |

</div>

梯度范数要记裁剪之前的。比如训练时把梯度范数裁到 1，每一步都在裁剪后记日志。原本从 2 跳到 200 的尖峰，画出来两头都是 1。

---

## 二、同样的算力，训练更大的模型还是读更多数据

假设一批卡可以连续用三个月。模型放大一倍，每读一页手册就得多花些时间，三个月内能读完的页数也少了。Scaling Laws 想估计的，就是在这两头之间怎么分配算力。

![同一笔训练算力下的 compute-optimal 与 inference-optimal](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-2.png)

*图 2：左图橙点是固定 FLOPs 下验证 loss 的最低点；右图绿点故意离开最低点，用更多 token 换更小尺寸以压低线上推理成本。曲线为示意图。*

### 2.1 一笔预算，两种花法

先要有一把尺子。训练一个稠密 Transformer 的计算量可以近似成

$$
C \approx 6ND
$$

$$N$$ 是参数量，$$D$$ 是训练的 token 数。每个参数在每个 token 上，前向大约做 2 次浮点运算，反向大约 4 次。拿 Llama 3 405B 试一下：$$6 \times 405\times 10^{9} \times 15.6\times 10^{12} \approx 3.79\times 10^{25}$$ FLOPs，报告里写的是 $$3.8\times 10^{25}$$，对得上。

这把尺子没有量注意力里随序列长度平方增长的那一项。序列只有 4K、8K 时差得很少，推到 128K 以上就得另算。

预算定了，$$N$$ 和 $$D$$ 怎么分？[Kaplan 等（2020）](https://arxiv.org/abs/2001.08361)拟合出来的结论是参数量该涨得比数据快。两年后 [Chinchilla（2022）](https://arxiv.org/abs/2203.15556)在相同算力下重新扫了一遍，结论变成参数和 token 大致同比例增长。大家记住的是那个数：每个参数配大约 20 个 token。

20 是拿 Chinchilla 实际读过的 1.4T 个 token 除以 70B 个参数算出来的。论文对这笔预算给出的模型规模范围很宽，从 40B 到 70B；换一套数据、tokenizer 或学习率日程，这个比例也会变。这两年公开的旗舰模型，语料已经到了三十万亿 token 上下。[Qwen3](https://arxiv.org/abs/2505.09388) 预训练用了大约 36T token，[DeepSeek-V4](https://arxiv.org/abs/2606.19348) 的 Flash 和 Pro 分别是 32T 和 33T。数据洗得越干净，线上的调用量越大，预算就越往「多读数据」那边偏。

### 2.2 Llama 3 怎样比较相同训练算力下的模型

Llama 3 团队没有直接套 20 这个数。他们在 $$6\times 10^{18}$$ 到 $$10^{22}$$ FLOPs 之间选了几档预算，每档训几个不同尺寸的模型，用二次曲线找验证 loss 的最低点。这种做法叫 isoFLOP。再把各档的最优 token 数连起来，拟合一条幂律，指数大约是 0.53。正好 0.5 才算严格的同比例。

把这条线往外推三个多数量级，到 $$3.8\times 10^{25}$$ FLOPs，它建议用大约 402B 参数配 16.55T token。最后落地的是 405B 和 15.6T，折下来每个参数大约 38.5 个 token。

这次实验里还有两件事，转述时经常被略掉。

第一，预算越大，最低点附近越平。到了旗舰尺寸，$$N$$ 和 $$D$$ 小幅对调，loss 几乎不变。405B 落在一片宽谷里。

第二，8B 和 70B 是故意多训的，训过了各自的最低点。原因在推理那头。模型上线以后，整个生命周期要处理的 token 记作 $$D_{\mathrm{inf}}$$。只按算力粗算，每处理一个 token 大约要 $$2N$$ FLOPs，训练加推理的总账是

$$
C_{\mathrm{total}} \approx 6ND + 2ND_{\mathrm{inf}}
$$

这个成本模型来自 [Sardana 等（2024）](https://arxiv.org/abs/2401.00448)。按它算，$$D_{\mathrm{inf}}$$ 超过 $$3D$$，推理花的算力就比训练多了。小模型多读些数据，训练时多花的钱，上线以后能省回来。

实际的账比这个式子还要偏向小模型。线上一个字一个字往外吐的时候，卡住速度的常常是显存带宽。每生成一个 token，整份权重和越来越长的 KV Cache 都要从显存里读一遍。上下文和思维链越来越长，把 $$N$$ 做小、用 GQA 或 MLA 把 KV Cache 压小，省下的显存容量和带宽会直接变成延迟和并发数。

### 2.3 坐标轴里的“参数量”与两步外推

上面这些拟合里的 $$N$$，默认每个 token 都会用到全部参数。MoE 不是这样。DeepSeek-V3 一共 671B 参数，每个 token 只激活大约 37B。[Kimi K3](https://arxiv.org/abs/2607.24653) 一共 2.8T，每个 token 激活大约 104B。训练的计算量跟着激活参数走，显存和通信跟着总参数和专家怎么切走。拿总参数去套 Chinchilla 那条轴，算出来的数没有意义。

还有一点，Scaling Law 拟合的是验证 loss，榜单上的准确率是另一回事。拿一道二选一的题来说，正确选项的概率从 0.26 涨到 0.49，loss 一直在降，准确率一动不动。过了 0.50，才突然跳一格。换成四选一，正确选项只要排第一就算对，概率不到 0.5 也行。

Llama 3 因此分了两步。先在那批 compute-optimal 的模型上，把下游任务正确答案的负对数似然对 $$\log(\mathrm{FLOPs})$$ 做线性外推。再用一条 sigmoid 把负对数似然映射成准确率。拟合 sigmoid 时，他们把算力更高的 Llama 2 也放了进来，好补齐曲线上升的那一段。靠这两步，团队能跨四个数量级去选模型尺寸。数据该怎么配，还是得做[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)里的受控消融。

### 2.4 小模型上调好的学习率，能直接搬到大模型吗

尺寸定下来，马上有个麻烦。405B 或 671B 的模型，没人能在上面网格搜索学习率。能做的是在小模型上扫，再想办法搬过去。

[$$\mu\mathrm{P}$$（Maximal Update Parametrization，Yang 等，2022）](https://arxiv.org/abs/2203.03466)给过一套理论上自洽的搬法。隐藏宽度 $$d$$ 放大时，初始化方差和每一层的学习率按特定的幂次跟着缩放。比如用 Adam 类优化器时，隐藏层矩阵的学习率随 $$1/d$$ 缩小，输入层和输出层各有各的规则。这样一来，宽度再大，每层激活的更新量也保持在 $$O(1)$$，小模型上扫出来的最优学习率可以直接用到宽模型上。

它不是唯一的办法。[Everett 等（2024）](https://arxiv.org/abs/2407.05872)系统比较了几种参数化和优化器。他们发现，标准参数化配上合适的逐层学习率缩放，同样能跨宽度迁移超参，好几组实验里不比 $$\mu\mathrm{P}$$ 差。

再看公开的报告，Llama 3、DeepSeek-V3/V4、Qwen3、Kimi K2/K3 都没有说旗舰预训练用了完整的 $$\mu\mathrm{P}$$。多数团队还是先在代理模型上小规模扫一遍，再按经验规律缩放。后面讲优化器时，还会碰到按更新幅度重新缩放的做法。

---

## 三、从稠密模型到混合专家

上面估算计算量时，有个很方便的假设，每读一个 token 都要用到模型里几乎所有的参数。换成混合专家模型（MoE），光看模型有多大，已经猜不出读完一页书要花多少算力了。

先说没变的部分。现在的大模型，主干长得都差不多：Pre-Norm、RMSNorm、RoPE、SwiGLU，注意力分数除以 $$\sqrt{d}$$。Pre-Norm 堆到几十上百层有个代价。每层的输出直接加到残差上，越往深处激活的方差越大，后面的层再加上去的那一点更新，相对主干就越来越小。

常见的应对有两种。一种在初始化时把每个块的输出投影缩小 $$1/\sqrt{2L}$$。另一种改归一化的位置。[Gemma 2](https://arxiv.org/abs/2408.00118) 在注意力和 FFN 的输入前、输出后各放一层 RMSNorm，一般叫 Peri-LN。[OLMo 2](https://arxiv.org/abs/2501.00656) 用的是 Post-Norm 的变体，再加 QK-Norm。两家都是想管住每层往残差里加多大的值。

归一化的位置变了，稠密模型里的每个 token 依然会经过整个 FFN。MoE 把 FFN 分成多个专家，让路由器为每个 token 选出其中几个。于是同一页上的数字和单位，可能会更新不同的专家。

![Dense 与 MoE 的梯度落点](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-4.png)

*图 3：Dense 的 MLP 参数每个 token 都会看到梯度。MoE 只有被路由命中的专家收到该 token 的梯度；共享专家不走 Router，每个 token 都经过。*

### 3.1 DeepSeek-V3 的 MoE 配置

拿 [DeepSeek-V3](https://arxiv.org/abs/2412.19437) 当例子。它有 61 层，隐藏维度 7168。前三层还是稠密 FFN，后面 58 层是 MoE。每层有 1 个共享专家和 256 个路由专家，每个 token 从路由专家里选 8 个。总参数 671B，每个 token 激活大约 37B。算力和激活占的显存看 37B，权重占的显存和专家之间的通信看那 256 个专家怎么摆。

更早的 Switch 和 GShard 给每个专家设了容量上限，超出的 token 直接丢掉。V3 不设上限，也不丢 token，每个 token 都会走完 8 个路由专家和共享专家。

通信量靠另一条规则管。256 个路由专家分成 8 组，每组 32 个。每个 token 先挑出得分最高的 4 个组，再在这 4 个组里选 top-8。报告里叫 node-limited routing。训练时一组专家放在一个节点上，一个 token 最多只和 4 个节点通信，跨机的 InfiniBand 流量就有了上限。推理时的分组是逻辑上的，不用和物理节点一一对应。这条规则限制的是通信范围，没有 token 因此被丢掉。

### 3.2 怎么选专家，才能让各张卡都有活干

看一个 MoE 层。$$u_t$$ 是第 $$t$$ 个 token 进 FFN 之前的表示，$$e_i$$ 是第 $$i$$ 个路由专家的中心向量。按[官方 `Gate.forward` 的实现](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L566-L598)，路由分三步：

1. 算原始的亲和分 $$s_{i,t} = \mathrm{Sigmoid}\big(u_t^{\top} e_i\big)$$，存下来。
2. 选专家时看 $$s_{i,t} + b_i$$。$$b_i$$ 是加给每个路由专家的偏置，不进计算图。每组取 $$s_{i,t} + b_i$$ 最高的两个相加，当作组的分数，选出前 4 组。再把这 4 组的专家放在一起，按 $$s_{i,t} + b_i$$ 选出 $$K_r = 8$$ 个。
3. 算权重时用回原始的 $$s_{i,t}$$。选中的 8 个专家，把各自的 $$s_{i,t}$$ 在彼此之间归一化，再乘 `routed_scaling_factor = 2.5`（见 [DeepSeek-V3 `config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)），得到门控值 $$g_{i,t}$$。没选中的专家 $$g_{i,t} = 0$$。

这一层的输出是

$$
h_t = u_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(u_t)
$$

梯度往哪儿走，专家的 FFN 权重和路由器的中心向量 $$e_i$$ 要分开说。对一个 token，选中的 8 个专家会更新自己的 FFN 参数，梯度也会顺着 $$g_{i,t}$$ 传到它们的 $$e_i$$。没选中的专家 $$g_{i,t}=0$$，FFN 收不到主损失的梯度。

没选中的 $$e_i$$ 倒也不是完全不动。下面要讲的序列级均衡项是按全体 $$s_{i,t}$$ 归一化的，它会给一点梯度。动量、权重衰减和偏置的调整也在起作用。可 Top-k 这一下选择本身不传梯度。均衡要是没做好，冷门专家的 FFN 长期吃不到主损失的梯度，热门的越训越强，冷门的越落越远。

老办法是在主损失上再加一条很强的负载均衡损失。它会和语言模型的损失抢梯度。V3 把 batch 一级的均衡挪到了梯度之外：

- 偏置 $$b_i$$ 不参加反向传播。每步结束后看各个专家实际接了多少 token，过载的减 $$\gamma$$，欠载的加 $$\gamma$$。前 14.3T token 里 $$\gamma=0.001$$，最后 500B 设成 0。它只影响谁被选中，不影响乘到专家输出上的门控权重。
- 另外只留一条很弱的序列级均衡损失，$$\alpha = 10^{-4}$$（报告式 17–20）。它防的是单条序列里的 token 全挤到少数几个专家上，全 batch 的均衡不归它管。

![DeepSeek-V3 的 MoE 路由：选人看 s+b，门控只用 s](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-7.png)

*图 4：DeepSeek-V3 的一个 MoE 层。实线是前向数据流与路由选择；bias 那条虚线不是梯度，它在优化器之外按每步负载更新，只进分组 Top-8 比较，门控权重仍取原始亲和分 $$s$$。*

V3 在小模型上比过三种做法。1B 规模下，序列级辅助损失的验证 loss 是 2.258，不用辅助损失、只调偏置是 2.253，batch 级辅助损失也是 2.253。3B 规模结论一样。

后两种打了平手。我的读法是，loss 降下来，靠的不是「去掉辅助损失」这几个字。原来要求每条序列内部都均匀，现在只要求整个 batch 均匀。至于用一条 batch 级的损失去做，还是用不传梯度的偏置在优化器外面调，结果差不多。

路由这件事，还有两个名字容易和上面的混在一起。

[ST-MoE](https://arxiv.org/abs/2202.08906) 的 router z-loss（式 5）管的是路由 logits 的大小。对每个 token，把所有专家的路由 logits 求一次 logsumexp，平方，再对 token 取平均。写成代码，`z` 是 FP32 的路由 logits，先算 `v = torch.logsumexp(z, -1)`，再算 `v.square().mean()`。注意平方的对象是 logsumexp，不是每个 logit。它防的是路由 logits 整体漂大、数值溢出。第六节 PaLM 的输出层 z-loss 是同一个式子，放的位置不一样，那个压的是词表上的 LM head。

[Kimi K3 §2.3](https://arxiv.org/abs/2607.24653) 的 Quantile Balancing 管的是偏置怎么定。K3 要从 896 个专家里选 16 个，稀疏得多。这时候还用固定步长 $$\gamma$$ 一步步挪偏置，对超参更敏感。K3 改成根据路由分数的分位数，配合线性松弛，直接算出每个专家的偏置。和 V3 一样，它不往主干里加辅助梯度。

### 3.3 多预测一个 token 的 MTP

DeepSeek-V3 还有个设计叫 Multi-Token Prediction（MTP）。它看起来是多接了一个模块，实际改的是训练目标。

主干后面串了 $$D$$ 级轻量模块，V3 取 $$D=1$$。第 $$k$$ 级拿到两样东西：上一级在位置 $$i$$ 的隐藏表示，和位置 $$i+k$$ 的真实 token 的 embedding。两者各过一次 RMSNorm，拼起来，投影回隐藏维度，再过这个模块自己的一层 Transformer block。最后用主模型的输出头，预测位置 $$i+k+1$$ 的 token。MTP 的总损失是

$$
\mathcal{L}_{\mathrm{MTP}} = \frac{\lambda}{D}\sum_{k=1}^{D}\mathcal{L}^{k}_{\mathrm{MTP}}
$$

[Gloeckle 等（2024）](https://arxiv.org/abs/2404.19737)也做过多 token 预测，结构不一样。他们在共享主干上并排接几个独立的输出头，分别预测后面第 1、2、3 个 token，头和头之间互相看不见。V3 把前一个真实 token 的 embedding 喂给下一级，每一级的因果链都是完整的。

![DeepSeek-V3 的 Multi-Token Prediction 模块](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-8.png)

*图 5：MTP 模块串在主干之后，与主模型共享 embedding 和输出头。输入包含上一级表示与下一个真实 token 的 embedding；虚线框表示推理时可丢弃或留作推测解码。*

$$\lambda$$ 在前 10T token 是 0.3，之后降到 0.1。推理时这个模块可以丢掉，也可以留着做推测解码。报告给的数是第二个 token 的接受率大约 85%–90%，解码吞吐大约 1.8 倍。

对预训练来说，多了它，主交叉熵就不是唯一的梯度来源了。主干的表示除了要猜对下一个 token，还要给再下一个留些信息。这部分在每次更新里占多大比重，由 $$\lambda$$ 定。

---

## 四、学习率和优化器怎样影响每一次更新

一条 loss 曲线降得快，有时只是学习率提前开始衰减了。要比较两个模型各自学得怎么样，我一般会把学习率也画出来，再把横轴换成两边实际读过的 token 数。

![Llama 3 与 DeepSeek-V3 的学习率日程](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-3.png)

*图 6：两条公开日程示意，标注的 step、token 数与学习率均来自对应技术报告。*

### 4.1 为什么要在学习率曲线中间留一段平台

先看两家实际是怎么走的。

Llama 3 405B 用的是一条很长的余弦。优化器是 AdamW，峰值学习率 $$8\times 10^{-5}$$，线性 warmup 8,000 步，然后用 1,200,000 步余弦降到 $$8\times 10^{-7}$$。batch 和序列长度分三段往上加。开始时每个 batch 4M token，序列长 4096。读完 252M token 后，两个数都翻倍，到 8M 和 8192。读完 2.87T token，batch 再翻倍到 16M。

DeepSeek-V3 在中间留了一段平台。这种日程叫 WSD（Warmup–Stable–Decay），[MiniCPM](https://arxiv.org/abs/2404.06395) 之后用的人多了起来。V3 的 AdamW 取 $$\beta_1=0.9$$、$$\beta_2=0.95$$，weight decay 0.1，梯度裁剪 1.0。学习率用 2,000 步 warmup 到 $$2.2\times 10^{-4}$$，停在这个值上一直走到 10T token。接下来 4.3T token 按余弦降到 $$2.2\times 10^{-5}$$。最后 500B 分两段，先用 $$2.2\times 10^{-5}$$ 走 333B，再用 $$7.3\times 10^{-6}$$ 走 167B。序列长度一直是 4K。batch size 在前 469B token 里从 3,072 加到 15,360。论文没写单位，我按序列条数理解，折成 token 大约是每步 $$1.3\times 10^{7}$$ 到 $$6.3\times 10^{7}$$。

我喜欢 WSD 的一点，是可以晚些决定总共要训多久。还在平台上时，手头有了新数据，可以随时留一份权重，分出去做一次[短退火实验](/LLM-Training-Pipeline-Part3-Midtraining/)，也可以让主干接着跑。等学习率开始往下走，哪怕数据没变，loss 也可能很快降一截。这时想看新数据的效果，就得让对照组也从同一个起点出发，按同一条曲线衰减，读一样多的 token。

平台之后怎么降，也有人专门比过。[Hägele 等（2024）](https://arxiv.org/abs/2405.18392)发现，WSD 配一条 `1 - sqrt` 形状的冷却曲线，在多组设定下比线性衰减好，能追平甚至超过余弦。

不过 WSD 并没有就此取代余弦。[Kimi K3 §3.2–3.3](https://arxiv.org/abs/2607.24653) 的结果正好相反。他们发现，同样的预算下，两种日程各自最合适的峰值学习率和 batch size 差得很远。把最低学习率固定，两边分别调好再比，余弦的最终 loss 一直比 WSD 低。K3 的默认预训练日程因此还是 1% warmup 加余弦衰减，weight decay 0.1。WSD 换来的是安排上的灵活，余弦在 K3 的实验里收得更低，各家选的不一样。

### 4.2 batch 为什么先小后大

Llama 3 从 4M token 加到 16M，V3 从 3,072 条序列加到 15,360 条，两家都是先小后大。Llama 3 报告的解释很直接：早期小 batch 更稳，后期大 batch 更高效。

文献里有个对应的概念，叫临界 batch size（critical batch size）。batch 翻一倍，理想情况下达到同样的 loss 只要一半的步数。过了某个大小，步数省不了那么多，同样的数据就没有学得那么充分。[Zhang 等（2024）](https://arxiv.org/abs/2410.21676)把这个点定义成比线性缩放多花 20% 数据的地方。他们在预训练设置下确认，模型大小固定时，训练时间越长、数据越多，这个临界点越大。所以早期用小 batch，数据不浪费；后期把 batch 放大，集群的吞吐才吃得满。

batch 一变，第六节要盯的几条曲线也会跟着挪。batch 大了，梯度里的噪声小，切换前后的 `global_grad_norm` 不在一条水平线上。画训练曲线时，横轴用累计 token 数比用 step 好，每次切换 batch 的地方画一条竖线。

### 4.3 AdamW 怎样处理突然变大的梯度

V3 报告里写明了 $$\beta_1=0.9$$、$$\beta_2=0.95$$、weight decay 0.1。Llama 3 讲预训练配方的那一段，没有把 $$\beta$$、weight decay 和裁剪阈值一一列出来。

PyTorch 里 $$\beta_2$$ 的默认值是 0.999，大模型预训练普遍压到 0.95。从更新公式直接算，能看到两件事。

第一件是二阶矩记多久。指数滑动平均的半衰期是 $$\ln 0.5 / \ln \beta_2$$。$$\beta_2 = 0.999$$ 时大约 693 步，$$\beta_2 = 0.95$$ 时只有大约 14 步。

第二件是撞上一个孤立的大梯度时，这一步会走多远。假设训练已经过了初期，偏差修正可以当成 1。再假设之前的一、二阶矩小到可以忽略，$$\epsilon$$ 也远小于 $$\sqrt{v_t}$$。这一步突然来了个很大的 $$g_t$$，更新量相对学习率的倍数大约是

$$
\frac{\lvert m_t \rvert}{\sqrt{v_t}} \approx \frac{(1-\beta_1)\lvert g_t \rvert}{\sqrt{(1-\beta_2) g_t^2}} = \frac{1-\beta_1}{\sqrt{1-\beta_2}}
$$

代入 $$\beta_1=0.9$$。$$\beta_2=0.999$$ 时是 3.16，$$\beta_2=0.95$$ 时是 0.45，差了 $$\sqrt{50} \approx 7.07$$ 倍。

这是历史为零时的近似，实际的数还跟之前的梯度有关。比如梯度一直是 0.01，这一步跳到 1.0，$$\beta_1$$ 还是 0.9，两种设置算出来分别是 3.287 和 0.487，都比上面的近似值大一点。结论没变：$$\beta_2$$ 小，二阶矩跟得快，尖峰那一步走得就短。

Weight decay 也会改变一步走多远。以 RMSNorm 附近具有局部尺度不变性的线性层为例，权重整体放大，输出可能变化很小。但权重向量越长，同样大小的更新让它转过的角度就越小。

[Kosson 等（2023）](https://arxiv.org/abs/2305.17212) 用旋转平衡（rotational equilibrium）分析了这个现象。没有 weight decay，随机梯度更新可能让权重范数越长越大，等效的角步长也就越来越小。加上合适的解耦 weight decay，范数能在一个范围内稳定下来。

### 4.4 从 AdamW 到 Muon

如果把一整块权重矩阵当作一个整体来更新，还能用上梯度各个方向之间的关系。这是 Muon 和 AdamW 思路上差别最大的地方。

AdamW 用每个坐标自己的二阶矩估计来调整步长。Muon 则拿到二维隐藏层权重的动量矩阵，用 Newton–Schulz 迭代做近似正交化，把非零奇异值往 1 附近拉。原来如果有几个方向的奇异值特别大，一次更新就主要沿着它们走。正交化以后，其他方向也能分到更多的更新。

Muon 能节省多少训练算力？有两组实验很值得放在一起看。

[Moonlight（Liu 等，2025）](https://arxiv.org/abs/2502.16982)给 Muon 补上了 weight decay，又按矩阵形状重新缩放更新的幅度。在 compute-optimal 的拟合里，他们报告 Muon 用大约 52% 的 FLOPs 就能达到 AdamW 的 loss，差不多是两倍的计算效率。这套配置后来扩到了 3B/16B 的 MoE，训了 5.7T token。

[Wen 等（ICLR 2026）](https://arxiv.org/abs/2509.02046)做了一次独立的基准。他们指出，之前不少「两倍加速」，一部分来自 AdamW 的学习率没调到位，一部分来自拿训练中途的 checkpoint 比。两边都认真调参，数据预算取到 8 倍 Chinchilla，矩阵类优化器相对 AdamW 的加速在 0.1B 的模型上最高约 1.4 倍，到 1.2B 回落到大约 1.1 倍。单看 Muon，0.1B 时大约是 1.3 倍。要留意他们测的是大约 130M 到 1.2B 的稠密模型，超大 MoE 上实际能省多少墙钟时间，这组实验没有回答。

到底能省多少还没有定论，2026 年已经有好几家旗舰 MoE 把 Muon 写进了主配方，看中的是收敛快、大 batch 下表现好。它也带来一个新麻烦，Kimi K2 等团队发现，用 Muon 时注意力 logit 更容易失控。几家的应对分成两路，一路在优化器这边管，一路改模型结构：

<div style="overflow-x:auto" markdown="1">

| 模型（arXiv 首版月份） | 优化器怎么用 | 怎么防注意力 logit 失控 |
|---|---|---|
| [Kimi K2](https://arxiv.org/abs/2507.20534)（2025-07） | MuonClip（15.5T token 无 loss spike） | 优化器侧的 QK-Clip：每步更新后检查各头的最大 logit；越界时在 MLA 中对每头内容 $$q, k$$ 权重乘 $$\sqrt{\gamma}$$、旋转 $$q$$ 乘 $$\gamma$$，共享旋转 $$k$$ 不动 |
| [GLM-4.5](https://arxiv.org/abs/2508.06471)（2025-08） | Muon，加速收敛并支持更大 batch（355B/32B MoE） | 结构侧的 QK-Norm：前向点积之前直接归一化 query 与 key |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348)（2026-04） | 隐藏矩阵用 Muon（8+2 步混合 Newton-Schulz，更新 RMS 0.18）；embedding、预测头、RMSNorm 与 mHC 门控因子及静态偏置留给 AdamW | 结构侧：明确不用 QK-Clip，在注意力上对 query 与 KV 条目加 RMSNorm |
| [Kimi K3](https://arxiv.org/abs/2607.24653)（2026-07） | Muon（wd 0.1），Q/K/V 投影的动量按注意力头切块，逐头做正交化 | 优化器侧：沿用 K2 的权重裁剪，配合逐头正交化控制各头的尺度 |

</div>

把 Llama 3 和 DeepSeek-V3 的日程按 token 数排在一起看，就能看出两家分别留了多长时间让学习率慢慢降下来。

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

## 五、用低精度训练，能省多少 GPU 时间

### 5.1 默认配方：BF16 与 FP32 常驻状态

稠密模型预训练，默认还是用 BF16 做计算，master weight 和优化器状态留 FP32。BF16 的指数位和 FP32 一样是 8 位，注意力分数或梯度大一些，也不会像 FP16 那样直接上溢。GLM-130B 的不稳定就出在 FP16 上，换成 BF16，一大批溢出问题自己就没了。向量范数或者权重本身一直往大了漂，BF16 管不了。

### 5.2 DeepSeek-V3 在哪些地方用了 FP8

DeepSeek-V3 用 FP8 训练，并没有把整个网络都降到 8 位。吃 FP8 输入的只有线性层的三个矩阵乘：前向的 $$X W$$（Fprop），算激活梯度的 $$dY W^{\top}$$（Dgrad），算权重梯度的 $$X^{\top} dY$$（Wgrad）。三者的输出都回到 BF16 或 FP32。

embedding、输出头、MoE 的路由门控、Norm 和 attention 都留在 BF16 或 FP32。常驻的状态也分了档：master weight 和梯度累积用 FP32，AdamW 的一阶矩、二阶矩压成 BF16 存。

![DeepSeek-V3 混合精度边界：降的是线性层 GEMM，不是所有算子](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-6.png)

*图 7：DeepSeek-V3 的混合精度边界。左框仅三个线性层 GEMM（$$X W$$、$$dY W^{\top}$$、$$X^{\top} dY$$）使用全 E4M3 细粒度分块缩放输入，并每 128 个元素抬回 FP32 寄存器累加、输出 BF16/FP32；右框敏感算子与常驻高精度状态保持 BF16/FP32。*

### 5.3 8 位不够用的三个地方，V3 是怎么补的

FP8 只有 8 位。传统做法是一整个张量共用一个缩放因子。张量里只要有一个特别大的激活值，缩放因子就得迁就它，其余的数全被挤到零附近，精度就没了。V3 做了三件事，要连起来看。

第一件是把缩放的范围切小。激活按 `1×128` 分块，也就是一个 token 的 128 个通道。权重按 `128×128` 分块。每一小块取当下的最大绝对值算缩放因子，不用之前步数留下来的统计。某一块里出了极值，只影响这一块。

第二件是 FP8 矩阵乘的输入全用 E4M3。更早的 FP8 方案，比如 Transformer Engine 的经典配置，前向用尾数宽一些的 E4M3，反向怕梯度溢出，换成指数宽一些的 E5M2。V3 不混着用，前向的激活、权重和反向的梯度，进矩阵乘之前都是 E4M3。报告 §3.3.3 只在少数缓存低精度激活的地方用了 E5M6。这和第一件有关。各块自己选缩放因子，块和块之间的量级差就不用靠指数位去装。块内各个非零值之间的比例，在舍入之前也没有变。

第三件是绕开硬件累加的精度限制。矩阵乘要把一长串乘积加起来。V3 报告提到，NVIDIA H800 的 FP8 Tensor Core 上，`WGMMA` 指令在内部对齐尾数做累加时，只保留大约 14 位有效尾数，多出来的直接截掉。内积一长，舍入误差就会把梯度带偏。V3 自己写了 kernel，每累加 $$N_C = 128$$ 个元素，也就是 4 次 WGMMA 指令，就把 Tensor Core 里的部分和搬到 CUDA Core 的 FP32 寄存器里，顺手把分块的缩放因子乘回去，再接着加。搬运和下一批 WGMMA 的计算是重叠着做的。

### 5.4 那个 0.25% 是怎么测的，以及后来的 4-bit

V3 报告里说，FP8 相对 BF16 的 loss 误差低于 0.25%。这个数来自附录 B.1 的两组对照，一组是 16B 的模型训了大约 1.33T token，一组是 230B 训了大约 0.9T。这两条曲线回答不了 671B 全程用 BF16 训练时，loss 会差多少。

671B 全程没出过不可恢复的 spike，说明细粒度 E4M3 加 FP32 累加这一套，在 V3 自己的算子上是站得住的。随便打开一个粗粒度的 FP8 内核，不能指望有同样的效果。

顺带说一条排查时很实用的判断。同一个 batch，换一组机器，或者换一套集合通信的实现，就不出 NaN 了。这时先查缩放、累加和 all-to-all，不要急着删文档。

再往下是 4-bit。NVIDIA 的 [NVFP4 预训练研究（arXiv:2509.25149）](https://arxiv.org/abs/2509.25149)用随机 Hadamard 变换（RHT）打散离群值，加上二维分块缩放、随机舍入，敏感的层保留高精度，在 4-bit 下做到了接近 FP8 和 BF16 基线。

2026 年的两份旗舰报告选了另一条路，预训练不动，把 4-bit 放到后训练。[DeepSeek-V4 §5.2.1](https://arxiv.org/pdf/2606.19348#page=33) 在后训练阶段对 MoE 专家权重和 CSA 索引器的 QK 路径做 FP4 量化感知训练（QAT）。[Kimi K3 §4.1.4](https://arxiv.org/pdf/2607.24653#page=14) 从 SFT 起就对路由专家做 QAT，权重用 MXFP4，激活用 MXFP8，RL 阶段的采样和训练沿用同一套量化方案。这样推理时能用上 4-bit 的权重，又不用冒险把整个预训练压到 4-bit。

### 5.5 把公开的 token 数折成 GPU 小时和 MFU

$$C \approx 6ND$$ 和用什么精度算没有关系。精度改变的是硬件的标称峰值吞吐。

说硬件用得怎么样，常看两个数。MFU（Model FLOPs Utilization）的分子只算模型本身前向加反向的 FLOPs，重算激活花的不算。HFU（Hardware FLOPs Utilization）把重算也算进去。我在[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)里拆过一次：开了整层重算，硬件实际跑出来的 HFU 是 57.91%，折成不计重算的 MFU 是 $$57.91\% \times 3/4 = 43.43\%$$。

两份报告里的利用率能不能放在一起比，我会先问三件事。

一是硬件峰值按哪种精度算。H100 SXM5 的 Tensor Core 稠密峰值，BF16 是 989 TFLOPS，FP8 是 1,979 TFLOPS。NVIDIA 的 datasheet 印的是带稀疏的数字，1,979 和 3,958，稠密按惯例取一半。H800 我没找到官方 datasheet，这里按通行的说法，认为它的峰值和 H100 一样，砍的主要是机内 NVLink 的带宽。

二是 MoE 的模型 FLOPs 怎么数。只按 $$6 N_{\mathrm{act}} D$$ 近似，和把路由、MLA 注意力、MTP 模块都算进去，是两个数。

三是分子和分母是不是同一段时间里的。稳态下量一步得到的 MFU，和拿总 GPU 小时倒推出来的比值，对不上是正常的。

[Llama 3](https://arxiv.org/abs/2407.21783) 报告里，8,192 张 H100 跑 8K 序列时，405B 的 MFU 是 43%。拿总卡时自己算一次，却会得到 34.5%。我把两种算法列在下面，也用相同的近似算了一次 DeepSeek-V3，具体数字可以用[这段脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)复算。

<div style="overflow-x:auto" markdown="1">

| 账目项 | Llama 3 405B（Dense） | DeepSeek-V3（MoE FP8） | 怎么算的，数从哪来 |
|---|---|---|---|
| 总参数 / 激活参数 | 405B / 405B | 671B / 37B | MoE 理论算力按激活参数估算 |
| 公开预训练 Token 数 | 15.6T（论文第 1 页） | 14.8T（论文摘要与 §4.2） | 均非 shift+mask 后的有效标签计数 |
| $$6 N_{\mathrm{act}} D$$ 理论算力 | $$3.79\times 10^{25}$$ FLOPs | $$3.29\times 10^{24}$$ FLOPs | 不含 $$S^2$$ 注意力、路由与 MTP 额外项 |
| 公开 GPU 小时 | 30.84M H100 GPU-h（[模型卡](https://huggingface.co/meta-llama/Llama-3.1-405B#hardware-and-software)） | 2.664M H800 GPU-h（论文表 1） | Meta 为训练总时长（未拆阶段）；V3 明确分出预训练 2.664M、扩窗 119K、后训练 5K |
| 每 1B 公开 token 折合的 GPU 小时 | **1,977 H100 GPU-h** | **180 H800 GPU-h** | Meta 为“模型卡训练总时长 ÷ 论文预训练 token 数”跨来源粗估；两者卡时比约 11.0 倍 |
| 报告稳态步级 MFU | 43%（8K 卡 8K）→ 41%（16K 卡 8K）→ 38%（16K 卡 128K） | 报告未单列稳态 MFU | 来自 Llama 3 论文表 4（BF16 峰值） |
| 汇总反推利用率估算（BF16 989 TFLOPS） | **34.5%**（粗估） | **34.6%**（粗估） | $$6 N_{\mathrm{act}} D \div (\text{公开卡时}\times 3600 \times 989\text{T})$$ |
| 汇总反推利用率估算（FP8 1,979 TFLOPS） | 未按 FP8 峰值折算 | **17.3%**（粗估） | 分母换 FP8 峰值后减半（分子未计 MTP/注意力） |

</div>

先看 Llama 3 的 43% 和 34.5%。两个数差了八个多点，很容易顺手说成「停机、写盘和评测吃掉了八个点」。这个结论下不了。43%、41%、38% 是论文表 4 里三种集群和序列配置下的稳态 MFU。34.5% 是我拿模型卡上的训练总时长和 $$6ND$$ 倒推的。那 30.84M GPU 小时没有按阶段拆开，论文 §3.4 里预训练、长上下文和退火是三个阶段。两个数的分子和统计的时间段都可能不一样。

想知道集群实际停了多久，论文 §3.3.4 有直接的记录，叫有效训练时间（effective training time）。论文说 Llama 3 的有效训练时间在 90% 以上。其中有一段 54 天的快照窗口，记录到 466 次作业中断，419 次是意外中断。

再看 1,977 和 180。两者相除大约是 10.98，意思是按各自公开的数字，读同样多的 token，Llama 3 用掉的 H100 卡时大约是 V3 用掉的 H800 卡时的 11 倍。能说的就到这里。不知道卡时的单价，算不出美元成本差多少倍。没有在同一套软件上做过对照，也拆不开 MoE 的稀疏、FP8 的矩阵乘和通信重叠各省了多少。

V3 按 FP8 峰值倒推只有 17.3%，这个数低得有点扎眼。原因有两头。分子 $$6 N_{\mathrm{act}} D$$ 没算 MTP、MLA 注意力和不走矩阵乘的算子，偏小。实际吞吐那头，细粒度分块缩放、每 128 个元素往 FP32 寄存器搬一次、跨机的 all-to-all 和路由的长尾，都会让它离 Tensor Core 的标称峰值更远。

换到自己的集群，我会把同一段时间里占用的 GPU 秒数 $$G$$ 和全局有效目标数 $$N$$ 放在一起看。按第 1.2 节的方法数完，训练十亿个有效目标要花 $$G \times 10^9 / (3600 N)$$ 个 GPU 小时。

假如每步耗时没变，每十亿个有效目标却更贵了，先看看一批里 padding 和被截掉的内容多了多少。反过来，每步学的词一样多，花的时间却周期性变长，翻一下 checkpoint 写盘和通信日志可能更快。显存还有余量，可以试试少重算几层。慢在跨机通信，再看路由范围和通信能否与计算重叠。

---

## 六、为什么 loss 会突然跳起来

训练大部分时间里，换一批数据，loss 会有些上下浮动。让人担心的是某几步突然比平时高出一大截，有时几十到几百步以后自己又回来了，有时一路发散到 NaN。这样的尖峰一般叫 loss spike。

能从训练清单里找到当时读过的文档，第一反应多半是把那批数据挑出来再跑一遍。很有意思的是，真有人这么做过，同一批数据却跑不出当初的尖峰。

[PaLM 540B](https://arxiv.org/abs/2204.02311) 开着梯度裁剪，还是出了大约 20 次 spike。论文里的处理办法是退回 spike 之前大约 100 步的 checkpoint，跳过前后大约 200–500 个 batch，接着训。他们还试过把出事的那批数据放到更早的 checkpoint 上重训，loss 没有再跳。所以那次事故不能算成数据单独的错，是这批数据碰上了当时那份参数和优化器状态。

[GLM-130B](https://arxiv.org/abs/2210.02414) 遇到的是另一种情况。它用 FP16 混合精度训练，梯度范数先暴涨，几步之后 loss 才崩，异常集中在 embedding 层。他们的办法叫 Embedding Gradient Shrink，前向不变，反传时把 embedding 的梯度乘 0.1，训练就稳住了。到后期又发散了三次，把系数继续调小，再次稳住。这和 PaLM 那种退回去、跳过几百个 batch 就能过去的情况，不是一类故障。

![Loss spike 的诊断分支](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-5.png)

*图 8：上半部分先确认基准复现，再按 2×2 重放拆因；下半部分在领先信号指向具体层级或硬件时，对应到各自旋钮。梯度裁剪和降低学习率是兜底围栏，排在保全现场与归因之后。*

### 6.1 换一批数据，或者换一个 checkpoint

如果几十步以后 loss 又回来了，先看同一段日志里的 `n_valid_tokens`、`global_grad_norm`、`emb_grad_norm`、`max_attn_logit` 和 `output_log_z`。几项都没跑出正常范围，我会记下 step 和 `batch_digest`，再观察一段。

要是没回来，或者一路走向 NaN，第一件事是把现场的 checkpoint 和日志保住。然后找一个历史日志里有记录的 `(状态, batch)` 组合，原样重放一遍，看算出来的 loss 和当时记下的对不对得上。对得上，才说明重放这套流程本身可信。

重放要恢复的是完整的状态，只加载模型权重不够。权重之外，还有优化器状态（AdamW 的一、二阶矩，或者 Muon 的动量）、学习率走到了第几步、数据读到了哪里和采样顺序、每张卡的随机数状态、精度缩放用的统计量。并行的拓扑、精度和确定性的设置也要和当时一样。

流程可信了，再做下面这张表里的四次重放。两种状态，两批数据，一共四格。

<div style="overflow-x:auto" markdown="1">

| | 可疑 batch（由 manifest 按 step 反查） | 同形状对照 batch（相同有效目标数与序列长度） |
|---|---|---|
| **尖峰前状态**（紧邻 spike 前的完整 checkpoint） | **格 A（基准复现）**：先确认原状态下能否复现；若换机器或集合通信后消失，先查硬件 SDC、通信与 FP8 累加 | **格 B（换数据验状态）**：若对照 batch 也炸（且格 C、D 正常），优先怀疑后期模型/优化器状态已蓄积异常，必要时再换一批对照数据复核，再按首发异常层动 6.2 节旋钮 |
| **更早状态**（早于 spike 约 100 步或更早的 checkpoint） | **格 C（换状态验数据）**：仅在格 A 确认复现且格 B、D 正常的前提下，格 C 不炸指向「状态 × 数据」交互；若跨多个更早状态都复现，构成隔离并审计样本的理由 | **格 D（对照检查）**：预期平稳；因为该组合未必在原轨迹跑过，若格 D 异常先暂停归因，逐项核查对照数据、恢复状态、运行环境与随机性 |

</div>

![Loss Spike 的 2×2 重放矩阵：状态 × 数据](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261106-9.png)

*图 9：2×2 重放矩阵。顶部蓝框列出完整恢复前提，四格按「状态 × 数据」拆开根因，右下虚线框用于复核对照数据、恢复状态与运行环境是否可靠。*

四格跑完，常见的是下面三种结果。

只有格 A 炸，B、C、D 都正常。这是 PaLM 遇到的那种，问题出在这批数据和这份状态凑到了一起。可以照 PaLM 的办法，退回更早的 checkpoint，跳过 spike 前后那一段 batch。要留意的是，四格都得跑。只看到换一个更早的状态不炸，还不够下这个结论。

格 A 和格 C 都炸，B、D 正常。换了状态，这批数据照样出事，就有充分的理由把它隔离出来，看看里面到底是什么。这还不等于文档有错。有时只是一长串合法的数字、少见的 Unicode 或者特殊的代码，碰上了当前的 tokenizer 和数值边界。隔离时按[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)的 manifest 查出 `doc_id`，记到 sidecar 的隔离区，再抽原文来看。只跳过那个 step 号没有用，换个 epoch 或者重新 shuffle，同一篇文档还会进来。

格 A 和格 B 都炸，C、D 正常。换一批数据也炸，更可能是后期的状态里已经攒了问题。这时去 6.2 节，从最先出异常的那一层查起。一次重放不够下定论，最好再换一批对照数据确认。

还有两种情况不要急着解释。格 D 是「更早的状态配对照数据」，这个组合在原来的训练里未必跑过。它要是炸了，不能直接说成环境变了。先停下来，把对照数据、恢复的状态、运行环境和随机性挨个查一遍。另一种是格 A 重放一次没炸，这也不能说明数据是干净的。

在真实的大集群上做这四次重放，还会碰到三件很具体的事。

第一，有些算子本身不是确定性的。标准 FlashAttention 反向里的原子加、NCCL 做归约的顺序、动态的 batch 切分，都会让浮点数的最后几位漂一漂。同一份状态重跑一遍，不一定还会撞上同一个 NaN，格 A 就可能时有时无。[DeepSeek-V4 §3.3](https://arxiv.org/abs/2606.19348) 专门做了一套与 batch 无关、确定性的 kernel，为的是逐位对齐、调试时能复现，以及训练稳定。权重相同，它能去掉数值实现带来的漂移。[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)讲过，异步 RL 里策略版本落后的问题，它解决不了。

第二，硬件可能算错了却不报错，这叫静默数据损坏（Silent Data Corruption，SDC）。[Ma 等（2025，arXiv:2502.12340）](https://arxiv.org/abs/2502.12340)比较了健康的生产节点，和被集群管理系统自动筛出生产环境的 SDC 故障节点。硬件悄悄算错不会抛任何异常，训练轨迹却会慢慢漂到别的解上去，他们的部分微调实验里还直接记录到了突发的 loss spike。所以格 A 换一批机器就不复现的话，先逐台机器跑确定性的自检，查硬件和通信链路，这比翻语料要紧。

第三，checkpoint 存得够不够密。假如每 1,000 步才存一次，理论上可以从更早的快照出发，按原来的数据顺序一步步重放到目标位置。这要多花算力，还要求整条链路是强确定性的。想像 PaLM 那样，直接加载 spike 前大约 100 步的现成状态，保存的间隔就得比回滚的窗口短。生产训练一般用异步 checkpoint：先用几秒钟把状态拷到主机内存，再由后台进程慢慢写到分布式存储。存得频繁，训练也几乎不用停。

### 6.2 从哪一层开始出现异常

1.4 节那几个字段，就是为了回答这个问题留的。哪一个最先离开正常范围，就先查哪一层。下面是四种常见的情况。

#### 1. Embedding 梯度先于 loss 跳

[GLM-130B §3](https://arxiv.org/abs/2210.02414) 的做法前面提过。它在 FP16 混合精度下训练，前向保持原样，反传时给 embedding 的梯度乘 $$\alpha=0.1$$，早期的发散稳住了。后期再发散，把 $$\alpha$$ 调得更小，又稳住了。PyTorch 里一行就能写出来：`emb = emb * alpha + emb.detach() * (1.0 - alpha)`。

梯度乘了 0.1，很容易以为 embedding 每一步的更新也缩到了原来的十分之一。在 AdamW 下并不是这样。假设进优化器的梯度一直是原来的 $$\alpha$$ 倍，$$\tilde{g}_t = \alpha g_t$$，$$\alpha \gt 0$$，优化器从零初始化，先不管 $$\epsilon$$。那么从第 1 步起，一阶矩就是原来的 $$\alpha$$ 倍，二阶矩是 $$\alpha^2$$ 倍，$$\tilde{m}_t = \alpha m_t$$、$$\tilde{v}_t = \alpha^2 v_t$$。两者一除，$$\alpha$$ 消掉了：

$$
\frac{\tilde{m}_t}{\sqrt{\tilde{v}_t} + \epsilon} \;\xrightarrow{\epsilon \to 0}\; \frac{\alpha m_t}{\sqrt{\alpha^2 v_t}} = \frac{m_t}{\sqrt{v_t}}
$$

这个推导要求梯度始终按同一个比例缩。全局梯度裁剪的系数如果每一步都不一样，前提就不成立了。

那它是靠什么稳住训练的？GLM-130B 报告了效果，没有把机制拆开做消融。我能想到三条，其中第 1 条的裁剪系数和第 3 条的例子，可以用[验算脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)复算。

1. embedding 在全局梯度裁剪里占的份额小了。全局 $$L_2$$ 范数是 $$\sqrt{\lVert \alpha g_{\mathrm{emb}}\rVert^2 + \lVert g_{\mathrm{rest}}\rVert^2}$$。假设某一步 embedding 的梯度范数涨到其余各层的 10 倍，比如 10 对 1，裁剪阈值是 1.0。不做 shrink，embedding 占了范数平方的 $$100 / 101 \approx 99.01\%$$，其余各层的梯度跟着被乘上大约 `0.0995`。乘了 $$\alpha=0.1$$ 以后，embedding 的平方贡献从 100 降到 1，占比从 99.01% 降到 50%，其余各层的系数回到大约 `0.7071`。别的层不再被 embedding 一层拖着走。
2. FP16 下不容易溢出。反传乘 0.1，这个节点之后继续往下传的中间梯度离 FP16 的上界 65,504 远了一些，配合 loss scaling，溢出会少。梯度要是在到达这个节点之前就已经溢出成 `inf`，再缩也救不回来。
3. 中途调小 $$\alpha$$，步长会短暂地变小。拿一个恒定的单位梯度 $$g_t = 1.0$$ 来看，训练中途把 $$\alpha$$ 从 1.0 一下压到 0.1。因为 $$\beta_2 \gt \beta_1$$，二阶矩 $$v_t$$ 比一阶矩 $$m_t$$ 忘得慢，分母还记着缩放之前的大小，步长会小一阵。等 $$v_t$$ 跟上新的尺度，步长又回到原值。梯度本身在波动时，不一定是这个走向。另外，要到 $$\alpha \sqrt{v_t}$$ 小得和 $$\epsilon$$（常取 $$10^{-8}$$）差不多时，$$\epsilon$$ 才会一直把步长压小。

所以 Embedding Gradient Shrink 和「给 embedding 单独设一个小学习率 $$\eta_{\mathrm{emb}} = \alpha \eta$$」是两回事。前者改的是 embedding 在全局裁剪里的份额，和下游低精度计算的动态范围；梯度一直按同一比例缩的话，稳态的步长没变。后者直接把稳态步长压成 $$\alpha$$ 倍，它在全局裁剪范数里占多少却没变。

#### 2. Attention logit 先炸

注意力分数是 $$\mathrm{score}(q, k) = q k^{\top} / \sqrt{d}$$。除以 $$\sqrt{d}$$ 有个假设，$$q$$ 和 $$k$$ 的每个分量都在 $$O(1)$$ 上下，向量范数大约是 $$O(\sqrt{d})$$。训练中分数的尺度要是漂大了，效果相当于把 softmax 的温度调低，分布很快接近 one-hot。这时低精度的点积和指数容易出数值问题。softmax 对 logits 的雅可比也趋向零，注意力这部分的更新会变得很病态。

[ViT-22B（附录 B）](https://arxiv.org/abs/2302.05442)在 8B 的实验里记录过注意力 logit 涨到 50,000 以上。他们沿用 Gilmer 等（2023）的办法，在点积之前先对 $$q$$ 和 $$k$$ 做 LayerNorm，这就是 QK-Norm。后来 OLMo 2、Qwen3、GLM-4.5、DeepSeek-V4 都用了。

在 PyTorch 的 AMP（`autocast`）下写这段检查代码，有个地方容易踩。只对 `q`、`k` 调 `.float()` 是不够的。`matmul`（也就是 `@`）在 autocast 会降精度的算子表里，外层开着 BF16 或 FP16 的 autocast，点积会被悄悄降回低精度，$$\gamma$$ 大的时候可能直接溢出。下面把 LayerNorm 换成了 RMSNorm，省掉了因果 mask，只检查分数的尺度，局部的 `autocast` 是显式关掉的：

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

管注意力 logit 的办法不止 QK-Norm，另外常见的还有三种。

- [Gemma 2](https://arxiv.org/abs/2408.00118) 的 tanh softcap。点积之前的向量不动，分数算出来以后套一个平滑的上界 $$\mathrm{cap}\cdot\tanh(x/\mathrm{cap})$$。注意力的 cap 取 50，最终输出 logit 的 cap 取 30。
- [DeepSeek-V3](https://arxiv.org/abs/2412.19437) 在 MLA 的隐向量上加 RMSNorm。MLA 把向量压到低秩，V3 在压缩后的隐向量上做归一化，并在宽度瓶颈处再乘一个缩放因子。论文没有解释为什么这么做。
- [Kimi K2/K3](https://arxiv.org/abs/2507.20534) 的 QK-Clip。第四节的表里列过，它不改前向的计算图，优化器更新之后检查每个头的最大 logit。K2 在 MLA 里对越界的头，把内容 $$q, k$$ 的权重乘 $$\sqrt{\gamma}$$，旋转 $$q$$ 乘 $$\gamma$$，共享的旋转 $$k$$ 不动。K3 沿用了权重裁剪这个思路。

排查分数溢出时，我会先把点积和 softmax 一起切到 FP32，关掉这段计算的 autocast，和原实现对跑同一批输入。低精度点积一旦产生 `inf`，后置 FP32 softmax 也救不回来。若 FP32 对照里分数仍持续漂大，再查 QK-Norm、softcap 或 QK-Clip 能否控制分数尺度。

#### 3. 输出 $$\log Z$$ 漂移，而 attention 正常

交叉熵只关心正确 token 的 logit 和 $$\log Z = \mathrm{logsumexp}(z)$$ 差多少。把词表上所有的 logits 一起加上一个很大的常数，概率分布几乎不变，$$\log Z$$ 却能一路漂到数值溢出。PaLM 在输出层加的 z-loss 是

$$
\mathcal{L}_z = 10^{-4}\,\mathbb{E}\!\left[\log^{2} Z\right]
$$

PyTorch 里写成 `coef * torch.logsumexp(logits.float(), dim=-1).square().mean()`。它压的是 LM head 的尺度，attention 和 ST-MoE 的 router 都不归它管。$$10^{-4}$$ 是 PaLM 选的系数，换了模型和词表大小要重新扫。

#### 4. 门控激活（SwiGLU）的离群放大

第四种是 2024 年底以后才被说清楚的，出在 FP8 训练和特别稀疏的 MoE 上，训练量都在万亿 token 这一级。SwiGLU 把两个线性投影的结果逐元素相乘，$$\mathrm{SiLU}(xW_g) \odot (xW_u)$$。训练跑过几万亿 token 以后，两路权重可能在少数几个通道上慢慢对齐。一乘，这些通道上的离群值就按平方放大。FP8 分块的动态范围装不下它，路由分支也可能被它带着发散。

[Fishman 等（2024，arXiv:2409.12517）](https://arxiv.org/abs/2409.12517)在万亿 token 的 FP8 训练里找到了这个机理。他们提出 Smooth-SwiGLU，逐通道重新缩放，函数算出来的结果不变，FP8 下的离群尖峰没有了。

[DeepSeek-V4 §4.2.3](https://arxiv.org/abs/2606.19348) 在超大 MoE 的预训练里全程开着 SwiGLU Clamping，线性那一支截断在 $$[-10, 10]$$，门控那一支设上界 10。检测到 spike 时，短暂回滚，再临时打开 Anticipatory Routing：路由索引用更早的参数 $$\theta(t-\Delta t)$$ 提前算好、缓存下来，特征还是用当前参数 $$\theta(t)$$ 算。打开期间墙钟开销多大约 20%，报告没有给出固定的 $$\Delta t$$。这两项技术为什么管用，报告在 §4.2.3 和第 44 页都承认还缺理论解释。所以这套做法只能说是管用的缓解手段，因果还没有被证实。

[Kimi K3 §2.3](https://arxiv.org/abs/2607.24653) 的 LatentMoE 从 896 个专家里选 16 个，路由分支上出过内部激活爆炸。K3 做了两处改动。一处是在把路由专家的输出汇到一起之后、往上投影的 $$W_{\uparrow}$$ 之前加一层 RMSNorm（式 11）。另一处是用 SiTU-GLU（式 12）换掉没有上界的 SwiGLU。它保留 sigmoid，对 gate 的线性因子和 up 分支分别做平滑的软截断，$$\beta_1=4$$、$$\beta_2=25$$，式 19 给出逐元素的绝对值上界是 100。

### 6.3 把学习率减半以后

假设从尖峰前恢复训练，把学习率减半，loss 果然平稳了。现在还缺一条曲线。如果不改学习率，沿用同一个 checkpoint，重放同一批数据，原来的尖峰还会出现吗？

PaLM 的经历让这个问题尤其值得问。起点往前挪一段，连原来的数据都可能重新变得好训。遇到持续发散当然得先停下来保住现场。等能重放了，再分别试裁剪阈值和学习率，才知道哪一处改动值得带到后面的几万步里。

---

## 七、几份预训练配方放在一起看

我读这些训练报告时，最容易看漏的是某个措施到底用了多久。比如 DeepSeek-V4 既限制了 SwiGLU 的激活值，也改过专家路由。两件事都和稳定性有关，算训练成本时却要分开。

<div style="overflow-x:auto" markdown="1">

| 维度（arXiv 首版月份） | Llama 3 405B（2024-07） | DeepSeek-V3（2024-12） | DeepSeek-V4（2026-04） | Kimi K3（2026-07） |
|---|---|---|---|---|
| 架构与规模 | 405B 稠密 | 671B / 37B MoE（1 共享 + 256 选 8） | 混合注意力（CSA/HCA）+ MoE + mHC | 2.8T / 104B LatentMoE（896 选 16） |
| 预训练语料 | 15.6T token | 14.8T token | 32T（Flash）/ 33T（Pro） | 未披露总 token（重调 tok/param） |
| 优化器与日程 | AdamW + 长余弦 + batch 爬坡 | AdamW + WSD 平台（10T）+ 两级收尾 | 隐藏矩阵 Muon（8+2 NS）+ 敏感模块 AdamW | 逐头正交化 Muon + 1% warmup 余弦 |
| 精度策略 | 按 BF16 报 MFU，训练精度未单列 | 线性 GEMM 全 E4M3 细粒度 FP8 输入 + FP32 提升累加 + BF16 优化器状态 | 预训练精度未单列，后训练对路由专家与 CSA 索引器做 QAT（复用已有的 FP8 训练框架） | 预训练精度未单列，自 SFT 起对路由专家做 MXFP4/MXFP8 QAT |
| 核心稳定防线 | 早期小 batch、长余弦 | 敏感算子留高精度、bias 路由均衡、MLA 隐向量 RMSNorm | query/KV RMSNorm（不用 QK-Clip）、全程 SwiGLU Clamping、spike 后临时 Anticipatory Routing、确定性 kernel | 权重裁剪、汇聚后/上投影前 RMSNorm、SiTU-GLU、Quantile Balancing |

</div>

拿 V4 来说，SwiGLU 的截断从头用到尾。用稍早的权重预先决定 token 发给哪些专家，则是出过尖峰、短暂回滚之后才临时打开的。多花约 20% 墙钟时间，说的是这段时间。要是按整次预训练去乘，估出来的成本就差远了。

假如换了早一百步的权重，那一页手册又能顺利读过去，能说明手册没问题吗？我会先找出当时的优化器状态和那一步实际读到的整批数据，把那一步原样再跑一次，看看原来的尖峰还在不在。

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
