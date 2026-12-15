---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（三）：Mid-training 的数据升配、领域续训与长上下文
date: 2026-9-18
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

[Llama 3](https://arxiv.org/abs/2407.21783) 团队把 GSM8K 和 MATH 的训练集拿来做了一次退火实验（§3.1.3）。8B 在两套验证集上的提升分别是 **24.0%** 和 **6.4%**，到了 405B，增益已经小到可以忽略。如果你只有一份 8B 的实验结果，敢把这批数据换进 405B 最后一段训练吗？

我会先看对照组。假如最后一段训练既换了数据，又把学习率降到了零，哪怕验证 loss 确实下降了，也很难说换数据值不值。再把序列从 8K 拉到 128K，连模型读到的内容都可能变了。能填满长窗口的书和代码仓库多了，短网页、问答和多语种文本各少了多少？

<!-- more -->

---

## 一、主干训练快结束时，哪些东西会变

从[预训练主干](/LLM-Training-Pipeline-Part2-Pretrain/)到指令微调之间，模型通常还会用语言建模目标继续训练一段。各家把这段训练叫作退火、领域续训或 mid-training。要复现实验，先看训练数据和上下文发生了哪些变化。下面几项可以同时发生。

<div style="overflow-x:auto" markdown="1">

| 操作 | 改变的分布 | 通常沿用 | 公开参照 |
|---|---|---|---|
| 退火升配 | 数据质量与领域采样权重 | 语言建模目标、tokenizer、架构 | Llama 3、MiniCPM、OLMo 2 |
| 推理与合成中训 | 高密度 STEM、代码、合成教科书与推理轨迹占比 | 语言建模目标、架构 | Qwen3 S2、GLM-4.5/5、Olmo 3 Dolmino |
| 领域续训 | 整体语料分布 | 语言建模目标、架构 | DeepSeekMath |
| 长上下文扩展 | 序列长度与位置分布 | 语言建模目标 | Llama 3、DeepSeek-V3/V4、GLM-5、Kimi K3 |

</div>

有些数据看起来已经很像指令微调样本。[MiniCPM](https://arxiv.org/abs/2404.06395) 在学习率衰减时混入了 SFT 数据，[OLMo 2](https://arxiv.org/abs/2501.00656) 的 Dolmino 也收了 FLAN。拿到这样的样本，我会先看训练代码给 prompt 留了多少个有效标签。只看数据集名称，分不清模型学的是整段对话还是其中的回复。

同样是提高代码与推理数据的占比，阶段的划法也不一样。[Qwen3 §3.2](https://arxiv.org/abs/2505.09388) 把 36T 预训练拆成三段，其中 **Stage 2（Reasoning Stage）** 在 4,096 长度上用约 **5T** 高质量混合数据大幅提高 STEM、代码、推理与合成数据占比并加快学习率衰减，随后 Stage 3 再扩到 32,768 长度；[GLM-4.5（图 3）](https://arxiv.org/abs/2508.06471) 则把 7T 的代码与推理继续预训练归在预训练名下，只把后面 32K 仓库级代码（500B）、32K 合成推理（500B）和 128K 长文/Agent 数据（100B）叫作 mid-training。

要看这些数据有没有改善后续[第六篇 RLVR](/LLM-Training-Pipeline-Part6-RLVR/)的起点，可以固定题集、采样参数和总预算，比较中训前后有多少道难题能至少采到一条正确轨迹。

公开预算也不是一个统一百分比。[OLMo 2 §2.3](https://arxiv.org/abs/2501.00656) 把 mid-training 预算描述为约占总训练 FLOPs 的 **5%–10%**；Llama 3 405B 的长上下文扩展消耗约 800B token（相对 15.6T 约 5%）；DeepSeek-V3 的两阶段扩窗花费 11.9 万 H800 GPU 小时（相对预训练 266.4 万约 4.5%）。与之量级完全不同的是 [Llama 3 405B 预训练末尾的正式退火（§3.4.3）](https://arxiv.org/abs/2407.21783)：只占最后约 **40M token**（约 15.6T 的 **0.000256%**），保持 128K 上下文同时上采样极高质量来源，并对退火期 checkpoint 取平均收出最终底座，本身不承担几百 B 规模的分布迁移。

[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)要求数据系统保留来源、领域、质量与长度标签，正是为了这一刻：同一池原料，退火按质量重配，续训按领域重配，长上下文按长度取出当初没被切碎的整篇文档。

---

## 二、用一小段退火比较两份数据

![学习率衰减与数据升配发生在同一时刻](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-1.png)

*图 1：上轴是学习率，下轴是数据配比，两轴共用同一条时间线。升配的时刻和衰减的起点重合，单看 loss 曲线分不出谁在做功。*

### 2.1 学习率和数据同时变了，怎么量出数据的贡献

[MiniCPM 的 WSD 实验](https://arxiv.org/pdf/2404.06395#page=6)里，刚进入学习率衰减段，loss 就会快速下降。那在这一刻换数据，能多赚多少？[表 1](https://arxiv.org/pdf/2404.06395#page=11)里的两条 2.4B 分支随后都做了 4B token 的 SFT。衰减时继续用原预训练数据，GSM8K 得分是 27.7。换成混有高质量文本和 SFT 样本的配方，得分到了 42.3。这个差值衡量的是整套混合配方在这条日程下的收益，单靠它还分不清是哪一类样本起了作用。

[Llama 3 §3.1.3](https://arxiv.org/pdf/2407.21783#page=6) 给了一种便宜的筛选办法。取训练到一半的 8B checkpoint，用 40B token 把学习率线性降到 0，候选数据占 30%，其余 70% 沿用默认混合。

复现时，我会从同一个 checkpoint 再跑一支，40B token 全用默认混合，学习率曲线保持一致。两支在冻结评测集上的分差，就估出了用这份候选数据替换三成默认混合的收益。[Blakeney 等](https://arxiv.org/abs/2406.03476)也用训练末段的升采样实验比较过不同数据源。

![退火当探针：同日程、同 token，只换数据](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-2.png)

*图 2：退火探针协议。40B token、30% 候选权重、50% 进度来自 Llama 3 技术报告，100% 默认 mix 对照组为受控复现建议；日程、token 数与起点完全一致，唯一自变量是数据。*

按[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)的 $$C \approx 6ND$$ 粗估，8B 跑 40B token 是 405B 跑 15.6T 的 **1 / 19,743.75**（单臂约两万分之一，实验组加对照组约万分之一，见 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)）。便宜是探针存在的理由，也是它的边界：它量出的永远是「这份数据在这个尺寸、这个起点、这条日程下」的差值。下面是一份示例记录。三个随机种子各跑一对分支，预算要按六次运行算。

```json
{
  "probe_id": "anneal-0412", "start_checkpoint": "8b-step-600000", "start_progress": 0.5,
  "schedule": {"shape": "linear_to_zero", "tokens": 4.0e10, "start_lr": "从起点 checkpoint 继承"},
  "arm": {"candidate": "math-web-v3", "candidate_weight": 0.3, "default_mix": "mix-v12"},
  "control": {"default_mix": "mix-v12", "same_schedule": true, "same_tokens": true},
  "eval_set": "frozen-holdout-v5", "decontam_run": "2026-09-02", "seeds": [0, 1, 2]
}
```

开篇的 GSM8K 和 MATH 实验测的是另一个问题。把两套基准的训练集放进退火，目标尺度还能涨多少？405B 上收益很小，Llama 3 团队推测它已经有了很强的上下文学习和推理能力。报告没有把这组实验写成上面的 40B 探针，正式退火也排除了常用基准的训练集。

### 2.2 一批候选数据，要花多少算力筛选

[OLMo 2 §4.4.2](https://arxiv.org/pdf/2501.00656#page=24) 把候选数学数据和高质量网页混在一起做短退火，称为 microanneal。团队在 200 道题的 GSM* 开发子集上看数学收益，同时看 MMLU 有没有掉分。

19 次短退火一共用了 130B token，比 7B 模型正式中训的三次 50B 还少。常用起点是数学和网页各占一半。[表 12](https://arxiv.org/pdf/2501.00656#page=24) 里标为 Math 35/65 和 Math 10/90 的两组，GSM* 分别为 63.5 和 61.0。按 200 题折算只差 5 道题。再看旁边的 Tokens 列，前者跑了 576M，后者跑了 1.72B。要单独估计配比的作用，还得固定总 token 数再比一次。

[OLMo 2 §2.3](https://arxiv.org/pdf/2501.00656#page=7) 的正式中训会跑多条分支。7B 跑三次 50B，13B 与 32B 各跑三次 100B 和一次 300B。到了 [Olmo 3](https://arxiv.org/pdf/2512.13961v2#page=7)，32B 的 Dolmino 中训仍然跑两支，每支 100B，合起来消耗 200B。接下来的 [Longmino 扩窗](https://arxiv.org/pdf/2512.13961v2#page=31)只跑一支，7B 用 50B，32B 用 100B，34% 是长文，另外 66% 仍是 Dolmino 短文。

### 2.3 权重平均：来自一条轨迹，还是多条轨迹

Olmo 3 把两次合并都称为 souping，但只看这个词，很容易把算力预算算错。

- **单条轨迹末端的点平均（Polyak averaging）**：如 Llama 3 405B 末段 40M token 退火期间对相邻 checkpoint 取均值，以及 Olmo 3 32B 在长上下文阶段对**同一条轨迹末尾三个 checkpoint** 做合并（§3.6.3）。它只需要一次运行的算力，平滑的是优化轨迹末端的随机抖动；
- **同一起点、多条独立轨迹的终点平均（Model souping）**：如 OLMo 2 用不同数据顺序跑多支 Dolmino 再平均，以及 Olmo 3 32B 把**两个不同随机种子的 100B 中训分支终点**合并（§3.5，两段原文均称为 souping）。不同种子的训练有机会抵消一部分随机波动。想追查哪条分支表现异常，就得按[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)的方法记录种子和数据顺序。

![Polyak averaging 与 model souping 的区别](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-7.png)

*图 3：两种权重平均。左边来自同一条优化轨迹末端的相邻点；右边来自同一起点、不同数据顺序的多条独立轨迹终点。*

[Model soups](https://arxiv.org/abs/2203.05482) 的一个经验是，从同一组权重出发微调，几个终点常落在同一片低损失区域。合并前可以在两支终点间取几个线性插值点，逐个测验证 loss。如果中点明显高于两端，就先别把这两支等权平均。即便每对终点间的曲线都很平，多支平均后的模型也得单独跑一遍冻结评测。

---

## 三、学会了数学，写代码的能力还剩多少

![领域续训的三个决策：起点、配比与防遗忘审计](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-3.png)

*图 4：DeepSeekMath 的 500B 续训配比与工程防遗忘审计。起点选择消融见 1.3B 对照表，arXiv 消融针对单独 arXiv 语料，右侧通用切片与前向 KL 审计用于定量监控通用能力漂移。*

### 3.1 从代码底座出发学数学

[DeepSeekMath（§2.3）](https://arxiv.org/abs/2402.03300) 以 **`DeepSeek-Coder-Base-v1.5 7B`** 为起点，峰值学习率 $$4.2\times 10^{-4}$$、batch 10M token，续训 **500B token**（56% 数学网页、20% GitHub 代码、10% arXiv、10% 通用自然语言、4% AlgebraicStack），产出 DeepSeekMath-Base 7B（few-shot CoT 下 GSM8K **64.2%**、MATH **36.2%**）。这里有三个值得单独做实验的选择。

1. **从哪个底座出发？** [表 6](https://arxiv.org/pdf/2402.03300#page=16) 用 1.3B 做了对照。先训 400B 代码或通用文本，再训 150B 数学，代码起点在不用工具时的 GSM8K 得分为 21.9，通用起点为 19.1。
2. **数学续训还要不要留代码？** 最终 7B 配方保留了 20% GitHub 代码，HumanEval 和 MBPP 表现得以维持。要找最低保留比例，还得在同预算下单独改变代码占比。
3. **数学论文值得加多少？** [表 8–9](https://arxiv.org/pdf/2402.03300#page=17) 单独拿 arXiv 语料续训，数学表现没有一致改善。例如 7B 在不加训时的 MATH 是 12.5%，用 MathPile 或 ArXiv-RedPajama 续训后分别为 11.5% 和 11.1%。要回答最终混合中的 10% arXiv 能否删掉，需要在原配方中等量替换这部分数据再测。

到 2026 年，同类思路被直接扩到了软件工程中训。[GLM-5 §2.3](https://arxiv.org/abs/2602.15763) 保留了把仓库级代码文件、commit diff、GitHub issue、PR 与关联源文件拼成统一序列的做法，并放宽仓库门槛收集约 **1,000 万** issue–PR 对、收紧单条 issue 质检，过滤后仅 issue–PR 部分就有约 **160B 唯一 token**（另计整阶段 32K 1T / 128K 500B / 200K 50B 的训练消耗）。

### 3.2 防遗忘要两个数，以及非劣门槛的统计口径

对分数越高越好的通用任务，记续训前后的分差为 $$\Delta_{\mathrm{BWT}} = S_{\mathrm{post}} - S_{\mathrm{pre}}$$。另取同一批通用文本，在词表、分词和可见前缀一致时，把有效目标位置的集合记为 $$\mathcal{D}_{\mathrm{ref}}$$，平均每个位置的前向 KL。

$$
\overline{\mathrm{KL}} = \frac{1}{\lvert\mathcal{D}_{\mathrm{ref}}\rvert}\sum_{t\in\mathcal{D}_{\mathrm{ref}}}\mathrm{KL}\big(p_{\mathrm{base}}(\cdot\mid x_{\lt t})\,\Vert\,p_{\mathrm{cpt}}(\cdot\mid x_{\lt t})\big)
$$

这里刻意选**前向 KL**，与[第五篇](/LLM-Training-Pipeline-Part5-Preference/)、[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)里防止策略偏离参考分布的反向 KL $$\mathrm{KL}(\pi_\theta\,\Vert\,\pi_{\mathrm{ref}})$$ 方向相反：前向 KL 对「$$p_{\mathrm{base}}$$ 原来赋了大概率、续训后 $$p_{\mathrm{cpt}}$$ 却塌向零」的事件极其敏感，有助于发现覆盖率丢失。它衡量的是分布漂移，任务分数衡量的是能力遗忘，两者不能互推，但只看通用文本 PPL 远远不够。

为什么 PPL 可能看不出来？假设词表只有三个 token（见 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)）：真实 token 在首位，预测分布从 $$(0.6, 0.39, 0.01)$$ 变成 $$(0.6, 0.01, 0.39)$$，该位置 PPL 纹丝不动，前向 KL 却已跳到 $$0.38\ln 39 \approx 1.392$$。

假设团队可以接受通用分数最多回退 1 个百分点。沿用[第八篇](/LLM-Training-Pipeline-Part8-Distill-Eval/)的配对正态近似，用单侧 95% 下界 $$\Delta_{\mathrm{BWT}} - 1.644854\,\mathrm{SE}$$ 与 $$-1.0$$ 比较。下面是教学算例，分数差以百分点计，± 后是配对标准误。B 与 B′ 假设事前选用两种不同评测规模，模型和点估计相同。

<div style="overflow-x:auto" markdown="1">

| 方案（领域 / 通用 replay） | 目标领域收益 | 通用切片 $$\Delta_{\mathrm{BWT}}$$（配对 SE） | 单侧 95% 非劣下界 | 通用文本 $$\overline{\mathrm{KL}}$$ | 相对卡时 | 是否通过 $$-1.0$$ 非劣门槛 |
|---|---:|---:|---:|---:|---:|---|
| 档 A：95% / 5% | +9.2 ± 1.4 | −3.8 ± 0.90 | **−5.280** | 0.41 | 1.0× | **否**：明显回退，远超容忍底线 |
| 档 B（小样本评测）：70% / 30% | +7.6 ± 1.3 | −0.4 ± 0.80 | **−1.716** | 0.14 | 1.0× | **证据不足**：虽只掉 0.4 点，但下界越过 −1.0，须扩评测样本 |
| 档 B′（大样本评测）：70% / 30% | +7.6 ± 0.5 | −0.4 ± 0.30 | **−0.893** | 0.14 | 1.0× | **通过**：下界高于 −1.0，保住绝大部分领域收益 |
| 档 C（大样本评测）：50% / 50% | +5.1 ± 0.5 | +0.2 ± 0.30 | **−0.293** | 0.08 | 1.0× | **通过** −1.0 门槛，未过零回退门槛 |

</div>

B 与 B′ 都只掉了 0.4 个百分点。B 的下界为 −1.716，证据不足。B′ 的标准误缩小到 0.30，下界为 −0.893，可以按预设门槛放行。若要求通用能力丝毫不能下降，就要把门槛提高到 0，连点估计为正的 C 也过不了。实际扩样要先定好复验方案，避免反复看结果，刚过线就停。

### 3.3 续训的学习率起点、Re-warmup 与可塑性检查

主干跑完余弦衰减时学习率已经很低，从末端接着做领域续训有两个方向：沿用低学习率挪得慢，重新 warmup 到较高峰值挪得快但对主干冲击更大（DeepSeekMath 采用独立 warmup 与峰值，属于后者）。[Ibrahim 等（2024，图 1）](https://arxiv.org/abs/2403.08763) 在已有底座的前提下系统验证了 **LR re-warming + re-decaying + data replay**（如 SlimPajama 与德语续训分别给出 5% 与 25% replay 示例），在这些实验中，组合方案用更少的追加算力取得了接近从头混训的平均表现。

从 WSD 的常数平台分支，可以直接沿用平台学习率。代价见[第二篇的 Kimi K3 实验](/LLM-Training-Pipeline-Part2-Pretrain/)，分别调参后，同等预算下余弦衰减的最终 loss 更低。

如果担心退火太久会让模型难以适应下一个任务，可以保留一份平台 checkpoint。让它和退火末端的 checkpoint 跑同样预算的 SFT，分别记下起始分数、达到目标分数所需的 token 数和终局分数。起点差多少、学得有多快，这样才能分开看。

![续训的学习率起点：平台分支与末端重新 warmup](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-8.png)

*图 5：左图从 WSD 常数平台分支，无需从低谷重新 warmup；右图从余弦末端接续训，须在沿用低 LR 与重新 warmup 间权衡，并跟踪下排两个通用审计量随续训 token 的走势。*

---

## 四、长上下文：RoPE 频段、BF16 精度与百万窗口演进

### 4.1 从 4K 到 128K，注意力贵了多少

稠密自注意力里，单条长度为 $$S$$ 的序列要算约 $$S^2$$ 对位置。从 4K 拉到 128K，长度变成 32 倍，单条序列的位置对数变成 1,024 倍。若每步总 token 数 $$T$$ 固定，序列数降到原来的 1/32，这部分计算量按 $$T S$$ 增长，约为原来的 **32 倍**。这里算的是注意力的二次项，整步耗时还取决于投影、FFN、通信和内核利用率。长序列的显存与切分可对照[《并行策略到底在切什么》](/What-Each-Parallelism-Actually-Shards/)与[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)。

2025–2026 年，混合与稀疏注意力正在改写这笔账：2025 年 [MiniMax-01](https://arxiv.org/abs/2501.08313) 混入线性注意力、[Nemotron-H](https://arxiv.org/abs/2504.03624) 混入 Mamba；到 2026 年，[DeepSeek-V4（§4.2.2）](https://arxiv.org/abs/2606.19348) 先用稠密注意力预热（Flash 前 1T token，Pro 稠密期更长），到 64K 长度时预热 CSA 闪电索引器并切换稀疏注意力，再原生推进到 **1M**；[Kimi K3（§3.4）](https://arxiv.org/abs/2607.24653) 则采用 **KDA 与 NoPE-MLA 混合架构**——不加显式位置编码，靠 KDA 的循环门控与衰减隐式编码位置，无需修改位置编码就沿 `8K → 64K → 256K → 1M` 四阶段课程扩到百万窗口（仍用分阶段课程控制长序列算力占比）。

### 4.2 RoPE 波长、调大 Base、YaRN 与三套真实配置

对仍使用 RoPE 的主流架构，第 $$i$$ 对维度的旋转角频率与波长为

$$
\theta_i = \mathrm{base}^{-2i/d}, \qquad \lambda_i = \frac{2\pi}{\theta_i}
$$

先拆清一个常被写拧的直觉：**把 `base` 调大，会降低所有 $$i \gt 0$$ 维度的角频率、把波长拉长，使原训练长度 $$L$$ 内转不满一圈（$$\lambda_i \gt L$$）的维度变得更多，而不是更少**。例如 $$d=128, L=8192$$ 时，$$\mathrm{base}=10{,}000$$ 有 `14/64` 对维度波长超过 8192，调到 `500,000` 后反而变成 `29/64` 对（且单凭这个计数并不能给各维度排出严格的失效顺序）。

转不满一圈，意味着直接外推可能遇到训练时没见过的相位。长文续训给了模型适应新相位的机会。调大 base 还有另一个效果。相对距离为 $$r$$ 时，第 $$i$$ 对维度转过 $$r\theta_i$$ 弧度。频率越低，远距离下相位变化也越慢。

[Men 等的定理 1 与式 9–11](https://arxiv.org/pdf/2405.14591#page=6)给了一个具体判据。在分量独立同分布、相似键为查询加零均值噪声的假设下，相似键相对随机键的期望分差与 $$\sum_i \cos(r\theta_i)$$ 成正比。要求从零到目标距离的分差都非负，就得到这个模型下的长度界。低频分量可以让部分项在更远的距离仍然贡献正值。实际能用多长还要训练后测，[Xiong 等的 ABF 实验](https://arxiv.org/pdf/2309.16039#page=8) 就比较了不同的扩窗方案。

[Position Interpolation](https://arxiv.org/abs/2306.15595) 把位置从 p 映射到 p/s，等价于把所有角频率都除以扩展倍数 s。为了保留短程分辨率，YaRN 按波长把频率对分成**高频不动、中频平滑过渡、低频插值**三段。记扩展倍数为 $$s$$，原训练长度内转数 $$r(i) = L / \lambda_i$$，[YaRN](https://arxiv.org/abs/2309.00071) 定义斜坡函数 $$\gamma(r) = \mathrm{clip}\big((r-\alpha)/(\beta-\alpha), 0, 1\big)$$ 与混合频率 $$\theta_i' = (1-\gamma)\,\theta_i/s + \gamma\,\theta_i$$，并引入注意力温度缩放因子 $$m$$（注意 YaRN 原文式 14–15 与 DeepSeek-V3 报告对符号 $$t$$ 的定义互为倒数，这里统一记作注意力缩放乘子 $$m$$，等效把注意力点积乘上 $$m^2$$）。

下面按高频不动、中频过渡、低频插值的顺序列出频率对数。[验算脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)按公开公式复算分组和缩放倍数。

<div style="overflow-x:auto" markdown="1">

| 配置来源 | RoPE 作用维度与基频 | 分频规则与不动/过渡/插值对数 | 注意力缩放乘子 $$m$$ 与分数放大 |
|---|---|---|---|
| **YaRN 教学例**（$$\alpha=1, \beta=32$$） | 全头 $$d=128$$，$$L=8192$$，$$\theta=500{,}000$$ | 按转数 $$r(i)$$ 线性过渡：**19 / 16 / 29** | $$m = 1 + 0.1\ln s$$（$$s=32$$ 时 $$m^2 \approx 1.813$$） |
| **Meta Llama 3.1**（[源码 `apply_scaling`](https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py#L44-L62)） | 全头 $$d=128$$，$$L=8192$$，**沿用初训 $$\theta=500{,}000$$** | $$\lambda \lt 2048$$ 不动，$$\lambda \gt 8192$$ 时频率除以 8，中间按 $$(8192/\lambda - 1)/3$$ 混合：**29 / 6 / 29** | 无额外 $$m$$ 温度项（注：8,000,000 的 base 出自 [ProLong 表 9](https://arxiv.org/abs/2410.02660) 64K 阶段，非 Llama 3 论文） |
| **DeepSeek-V3**（[§4.3](https://arxiv.org/abs/2412.19437) 与 [官方 `model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L327-L374)） | **仅作用于 MLA 的 64 维旋转子空间**（32 对，另 128 维不旋转），$$L=4096$$，$$\theta=10{,}000$$ | 两阶段均取 $$s=40$$、$$\beta_{\mathrm{fast}}=32, \beta_{\mathrm{slow}}=1$$；源码将边界取整为下标 10 与 23 并**按频率对下标线性过渡**：**11 / 12 / 9** | **$$m = 1 + 0.1\ln 40 \approx 1.3689$$**（0.0707 属于 DeepSeek-V2，非 V3）；**整个点积**乘 $$m^2/\sqrt{192}$$，相对常规放大 **1.8739 倍** |

</div>

看一个具体的过渡点。V3 中下标为 16 的频率对（从 0 开始计数）在 4,096 个位置内转约 6.52 圈。按 YaRN 论文的转数斜坡，改后的频率约为原来的 **19.9%**。按 [V3 的下标斜坡](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L327-L374)，过渡进度是 $$(16-10)/(23-10)=6/13$$，频率保留 **55%**。分组数相同，过渡带里的每一对未必相同。

复现时还要看[缩放乘在哪里](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L434-L437)。Q 和 K 各有 64 维参与旋转，另有 128 维不旋转。V3 把 $$m^2$$ 乘在两部分相加后的分数上。如果只把两份旋转缓存各乘一次 $$m$$，就会漏掉那 128 维。

![长上下文位置编码：按 RoPE 波长分组与 YaRN 温度修正](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-5.png)

*图 6：左框按旋转波长与原训练长度的相对关系把频率对分成高频不动、中频平滑过渡、低频插值三段；右框给出 YaRN 注意力缩放乘子 $$m = 1 + 0.1\ln s$$ 与 DeepSeek-V3 全点积放大 $$m^2$$ 的实现差异。*

排查长上下文断崖还有一个比调参数更便宜的数值检查：**位置索引与频率相位绝对不能提前降到 BF16**。BF16 只有 7 位显式尾数，位置走到 `32,768` 这个指数分界点时，向下相邻可表示间隔是 **128**、向上是 **256**——只要把位置提前转成 BF16，`32,769` 会直接舍入碰撞成 `32,768`，让最高频维度（1 rad/token）彻底丧失相邻位置分辨力。正确的工程写法与 [Transformers `LlamaRotaryEmbedding.forward`](https://github.com/huggingface/transformers/blob/v4.53.2/src/transformers/models/llama/modeling_llama.py#L89-L102) 一致：**位置保持整数，频率主副本、相位乘法与三角函数全程在 FP32（且关闭 autocast）算完，最终的 `cos/sin` 再按激活精度存取**（因此不要看到最终缓存是 BF16 就误判为 bug）：

```python
import torch

def rope_bf16_check():
    pos = torch.tensor([32640, 32768, 32769, 33024], dtype=torch.long)
    # 错法：位置/相位提前落进 BF16，32769 被舍入到 32768，第一对频率（1 rad/token）直接碰撞
    pos_early_bf16 = pos.bfloat16().float()
    with torch.autocast("cpu", enabled=False):
        bad = torch.stack((pos_early_bf16.cos(), pos_early_bf16.sin()), dim=-1).bfloat16()
        # 正解：FP32 算完相位与 cos/sin，最后再转激活精度
        p_fp32 = pos.float()
        good = torch.stack((p_fp32.cos(), p_fp32.sin()), dim=-1).bfloat16()
    assert torch.equal(bad[1], bad[2])          # 32768 与 32769 相位完全撞车
    assert not torch.equal(good[1], good[2])    # FP32 算完再转 BF16 仍清晰可分

rope_bf16_check()
```

### 4.3 公开长上下文升级路径对照

另一个容易混淆的数字是推理窗口。[Qwen3 §3.2](https://arxiv.org/pdf/2505.09388#page=4) 把 RoPE base 从 10,000 提到 1,000,000，长文阶段的训练长度是 32,768，随后借助 YaRN 和 Dual Chunk Attention 在推理时再扩四倍。只看最终能接收多少 token，看不出模型实际在哪些长度上更新过权重。

<div style="overflow-x:auto" markdown="1">

| 维度 | Llama 3 405B（[§3.4.2](https://arxiv.org/abs/2407.21783)） | DeepSeek-V3（[§4.3](https://arxiv.org/abs/2412.19437)） | GLM-5（[§2.3](https://arxiv.org/abs/2602.15763)） | Kimi K3（[§3.4](https://arxiv.org/abs/2607.24653)） |
|---|---|---|---|---|
| 长度台阶 | 8K → 128K（6 个阶段） | 4K → 32K → 128K（2 个阶段） | 32K → 128K → 200K（3 个阶段） | 8K → 64K（预训）→ 256K → 1M（退火） |
| 扩窗方法 | 初训即 $$\theta=500\text{K}$$；3.1 发布版配 scaled RoPE | MLA 64 维子空间 YaRN（$$s=40, m=1+0.1\ln 40$$） | 分阶段扩窗 + 长文档与合成轨迹升采样 | KDA + NoPE-MLA（**未改位置编码**） |
| 预算与步数 | 约 800B token | 各 1,000 步；batch 1920 / 480（单步满长 **62,914,560** 位置，两阶段共约 **125.83B**） | 1T / 500B / 50B | 4 阶段渐进（长序列仅占小比例算力） |
| 训练细节与观察 | LR 未单列；**每级须短任务完全恢复且当级 NIAH 全对** | 两阶段沿用预训练末段 LR $$7.3\times 10^{-6}$$（图 8 NIAH 为 SFT 后结果） | 整阶段观察显示 200K 进一步抬升 128K 内表现 | 256K 和 1M 在 cooldown 阶段，配合合成长程任务 |

</div>

注意 DeepSeek-V3 的单步满长账：二进制口径下 $$1920 \times 32{,}768 = 480 \times 131{,}072 = 62{,}914{,}560$$ 个位置（约 **6,291 万**），两阶段学习率相同。序列变长 4 倍，每步序列数降为 1/4，即使满长位置数不变，稠密注意力的二次项每步也增至原来的 4 倍。

![Llama 3 与 DeepSeek-V3 的长上下文升级路径](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-4.png)

*图 7：台阶为示意；阶段数、步数、batch 与学习率来自对应技术报告。逐级短任务恢复与 NIAH 准入 gate 来自 Llama 3 报告，DeepSeek-V3 128K NIAH 曲线展示的是 SFT 后结果。*

### 4.4 长上下文原料、跨文档掩码与合成长程依赖

原料侧，[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)留下的未切碎整篇长文档是入场券。但「把长文档拼进窗口」之后，立刻会出现两个工程问题：

- **打包时的文档内因果掩码（intra-document masking）**：在长序列里把多篇无关文档拼到一起时，应该在注意力掩码里隔断不同文档之间的注意力。[Llama 3 §3.2（第 6 页）](https://arxiv.org/abs/2407.21783) 与 [Olmo 3 §3.6.3（第 35 页）](https://arxiv.org/abs/2512.13961) 均实施了该机制（Llama 3 指出常规短预训练影响有限、长序列续训重要）。定量的受控消融见 [ProLong 附录 B.2 表 20](https://arxiv.org/abs/2410.02660)（从 8B Base 跑 64K 续训）：隔开无关文档后，长任务均分从 **53.6 升到 54.6**、短任务均分从 **64.9 升到 65.5**，但 Recall 从 **97.4 略降到 96.0**。反过来，如果你是在合成需要跨段落关联的单一长任务，相互依赖的段落之间必须保留可见性，mask 只隔开无关样本。
- **长短配比与合成长程依赖**：[ProLong §3.2 与表 9](https://arxiv.org/abs/2410.02660) 在其 8B 消融中测得平均表现最好的长短比例为 **60/40**（不同任务在 SFT 前后偏好各异，最终 64K 配方为 30% 仓库代码、30% 书籍、3% 教材、37% ShortMix，不要把这套比例当成普适最优）。

[Kimi K3 §3.4](https://arxiv.org/abs/2607.24653) 明确写道「**长度本身不赋予长程能力**」，因此通过重排拼接多模态文档与子任务，构造必须横跨整条 1M 窗口检索才能解出的合成样本；[GLM-5 §2.3](https://arxiv.org/abs/2602.15763) 则把高相似文本交错打包以缓解中间丢失，并在 200K 阶段混入 MRCR 式多轮长程召回数据。

---

## 五、长上下文评估的三道门与隐形配比偏移

### 5.1 PPL、NIAH 与 RULER 多任务验收各守一段

验证 PPL 是所有有效位置上平均负对数似然的指数。如果一篇 64K 文档里只有少数位置需要很远的证据，模型即使在这些位置上出错，也可能靠局部预测的改善拉低整篇 PPL。碰到 PPL 下降、单针 NIAH 仍失败的情况，我会先检查远端检索。

反过来，找得到一根针，能不能把多处证据合起来用？[RULER](https://arxiv.org/pdf/2404.06654#page=7) 把任务拆成多针检索、跨段聚合与变量追踪后，不少模型在标称长度之前就明显退化。复测时可以给同一题做三组对照。把关键事实移到全文的 10%、50%、90% 处，看中间是否更容易丢。移除远端证据，看模型还能否猜对。最后，在靠近问题处放一句主体相同、数值不同的干扰句，看模型是否就近抄写。

例如，128K 的单针通过率有 99%，多证据聚合却从 64K 开始明显掉分。这时可以报告 128K 输入窗口和该测试下的检索分数，聚合能力要按长度另报。短任务也单独给出分差和下界，讲清楚通过的是哪一档回退容忍度。

### 5.2 短任务回退：推理探针与同起点四分支对照

扩窗之后 MMLU、代码或算术掉点，两个最常见嫌疑人是**位置分辨率代价**和**长文升采样带来的隐形配比偏移**。最便宜的初筛是不动权重，把推理时的 RoPE 配置换回扩展前版本重测短序列——若分数回来，说明当前权重对推理位置配置敏感；但这**不能单独证明训练期回退全由 RoPE 引起**，没恢复也不能只归咎于数据。要拆清主效应与交互项，需从同一个主干 checkpoint 分出四支受控对照（记在共同支持长度如 8K 上的得分为 $$S_1 \dots S_4$$）：

<div style="overflow-x:auto" markdown="1">

| 对照分支 | 位置编码配置 | 训练数据配比 | 共同支持长度（如 8K）下的受控约束 | 能回答的问题 |
|---|---|---|---|---|
| **支 1（$$S_1$$ 基线）** | 旧配置 | 原主干配比 | 固定长度分布、总 token 预算、LR 日程与评测协议；另报卡时 | 继续训练本身的基线变动 |
| **支 2（$$S_2$$ 纯换数据）** | 旧配置 | 新配比（长文截/切至共同长度） | 同上；旧配置不支持的超长序列不硬填 | 仅改来源/领域配比的短任务偏移 |
| **支 3（$$S_3$$ 纯换位置）** | 新配置（如扩 base / YaRN） | 原主干配比 | 同上 | 仅改位置编码在共同长度下的代价 |
| **支 4（$$S_4$$ 全套升级）** | 新配置 | 新配比（后续再进超长阶段） | 先在共同长度对齐比较；再进目标长度测有效长度与卡时 | 共同长度下交互项 $$S_4 - S_3 - S_2 + S_1$$ |

</div>

注意两点因果边界：共同长度上位置与数据的交互项是 $$S_4 - S_3 - S_2 + S_1$$，两条主效应同向也不保证简单相加；另外，如果只把支 4 继续训到目标超长序列，单凭支 4 本身无法把“更长序列”的效应独立拆出来，可以从支 4 在共同长度结束时的同一 checkpoint 再分两支，等预算、同数据和同位置配置，一支保持原长度，一支升到目标长度。

### 5.3 隐形配比偏移的三种工程处置

按长度筛选文档天然偏向书籍、论文和代码仓库，把短网页、问答与指令风格文本挤出池子——长上下文阶段因此经常暗中携带一次未写进配方的领域续训。排查并不需要新工具，直接拿[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)的 manifest 按**来源**与**领域**拉出“主干阶段 vs 长文阶段”的 token 占比差值即可；若发现短网页、对话、多语言或指令风格桶大幅缩水，工程上有三条明确对策：

1. **用 packing 拼短文档补回配比**：保住了领域占比，但这些拼出来的长序列缺乏真实长程依赖，要另留真正需要远端证据的样本，并在无关短文档之间隔开注意力；
2. **同 batch 混排长短序列**：各自保持原始长度，但每步有效目标 token 数随长短比例波动，须配合[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)的全局有效目标分母准确平均梯度；
3. **接受配比偏移并收紧 gate**：把受损领域的回归切片直接纳入每一级的升级 gate，超线即调整 replay 比例。

![长上下文排障：三道评估边界与短任务回退的两路归因](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-6.png)

*图 8：上半部分区分长文 PPL、升级 gate 与多任务长文验收三道边界；下半部分展示短任务掉点时如何把无需重训的旧 RoPE 重测线索与四分支对照、manifest 审计结合起来。*

---

## 六、哪一项掉了，先查什么

Mid-training 的事故很少像预训练 loss spike 那样剧烈炸开，更多表现为曲线平稳、评测切片悄悄变差。遇到异常时，按现象对应到最小成本检查：

<div style="overflow-x:auto" markdown="1">

| 异常现象 | 最先核查的信号 | 受控对照与工程动作 |
|---|---|---|
| **小模型探针大涨，大模型没效果或虚高** | 探针记录里的 `decontam_run`、候选是否贴近 benchmark 训练集、起点模型基线分 | 核查是否重复簇泄漏；以 8B 筛候选，到目标尺度用同起点、等预算、同日程默认 mix 复核，分看近域与远域切片 |
| **领域续训后通用切片掉点** | 冻结通用集 $$\Delta_{\mathrm{BWT}}$$ 的单侧 95% 非劣下界、固定文本前向 $$\overline{\mathrm{KL}}$$ | 区分“真退化”与“样本太小 SE 太大”；若确超底线，调低 re-warmup 峰值或抬高通用 replay 比例，并在 WSD 平台分支对照 |
| **Model souping 平均后反而掉分** | 两支终点之间线性插值点的验证 loss 曲线 | 中点 loss 明显升高时暂缓等权平均；检查确定性 shuffle、起点一致性与衰减幅度，最终仍以平均权重实测为准 |
| **怀疑过退火导致后续 SFT/RL 改不动** | 平台 checkpoint 与退火末端 checkpoint 的对比 | 不靠退火强度凭空猜测：拿两个 checkpoint 在等下游预算下跑适应曲线，若末端显著更慢则回退到平台分支 |
| **长上下文 NIAH 掉崖或中间丢失** | 位置/频率是否在 FP32 计算、跨文档 mask、长程合成数据占比 | 按 §4.2 的方法抓取实际内核输入与相邻位置输出，对比 FP32 参考值。再查无关文档隔离，按 §5.1 变换证据位置和干扰项 |
| **扩窗后短任务掉点** | 推理切回旧 RoPE 的敏感性线索、manifest 来源/领域占比差 | 切回旧 RoPE 恢复则重点查频段缩放与温度项 $$m$$；未恢复则结合四分支对照查来源配比、训练状态与位置适应 |

</div>

所以，只有 8B 上涨了 24.0% 这条结果，我会把数据留在候选池里。下一笔预算花在目标尺寸的一组对照上。从同一份权重出发，两条分支用同样的 token 数和衰减曲线，一条沿用默认混合，一条换进候选数据。先看目标任务多答对几道，再看远离这批语料的任务最多可能退多少。若同时要扩窗，就把位置和长度另拆出来测。

候选数据里也许有一段完整的问答。下一次打开这条样本，值得看的就是 labels 里那一排 `-100` 从哪里开始，到哪里结束。这也是[第四篇讨论 SFT](/LLM-Training-Pipeline-Part4-SFT/)的起点。

---

## 参考资料

- [Llama 3 Herd of Models (2024)](https://arxiv.org/abs/2407.21783)（§3.1.3 退火探针与训练集退火实验、§3.2 跨文档掩码、§3.4.2 长上下文六阶段、§3.4.3 40M 正式退火）与 [Meta llama-models 源码](https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py#L44-L62)
- [DeepSeek-V3 Technical Report (2024)](https://arxiv.org/abs/2412.19437)（§4.3 YaRN 两阶段扩窗与 MLA 64 维解耦旋转）与 [官方 `inference/model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L327-L374)
- [DeepSeek-V2 Technical Report (2024)](https://arxiv.org/abs/2405.04434)（§3.1.4，0.0707 系数出处对照）
- [OLMo 2 (2025)](https://arxiv.org/abs/2501.00656)（§2.3 与 §4.4.2 Dolmino、microanneal 与多支权重平均）
- [Olmo 3 (2025)](https://arxiv.org/abs/2512.13961)（§3.5–3.6 Dolma 3 Dolmino、Longmino 与跨文档掩码）
- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388)（§3.2 三阶段预训练、5T 推理阶段与 ABF + YaRN/DCA）
- [GLM-4.5 (2025)](https://arxiv.org/abs/2508.06471)（图 3 多阶段预训练与 mid-training）
- [GLM-5 (2026)](https://arxiv.org/abs/2602.15763)（§2.3 三阶段 32K/128K/200K 中训、160B 唯一 SWE 语料与长文交错打包）
- [DeepSeek-V4 Technical Report (2026)](https://arxiv.org/abs/2606.19348)（§4.2.2 稠密预热切 CSA 稀疏注意力扩至 1M）
- [Kimi K3 Technical Report (2026)](https://arxiv.org/abs/2607.24653)（§3.4 KDA + NoPE-MLA 无需改位置编码渐进扩至 1M）
- [Hu et al., MiniCPM (2024)](https://arxiv.org/abs/2404.06395)（WSD 日程与 decay 段升配）
- [Shao et al., DeepSeekMath (2024)](https://arxiv.org/abs/2402.03300)（§2.3、表 6/8/9 领域续训起点、配比与消融）
- [Ibrahim et al., Simple and Scalable Strategies to Continually Pre-train LLMs (2024)](https://arxiv.org/abs/2403.08763)
- [Blakeney et al., Does your data spark joy? (2024)](https://arxiv.org/abs/2406.03476)
- [Gao et al., How to Train Long-Context Language Models (Effectively) / ProLong (2024)](https://arxiv.org/abs/2410.02660)（§3.2、表 9 与附录 B.2 表 20 跨文档掩码消融）
- [Su et al., RoFormer / RoPE (2021)](https://arxiv.org/abs/2104.09864)
- [Chen et al., Extending Context Window of LLMs via Positional Interpolation (2023)](https://arxiv.org/abs/2306.15595)
- [Xiong et al., Effective Long-Context Scaling of Foundation Models / ABF (2023)](https://arxiv.org/abs/2309.16039)
- [Peng et al., YaRN (2023)](https://arxiv.org/abs/2309.00071)
- [Men et al., Base of RoPE Bounds Context Length (2024)](https://arxiv.org/abs/2405.14591)
- [Hsieh et al., RULER (2024)](https://arxiv.org/abs/2404.06654)
- [Wortsman et al., Model soups (2022)](https://arxiv.org/abs/2203.05482)
- [MiniMax-01 (2025)](https://arxiv.org/abs/2501.08313) / [Nemotron-H (2025)](https://arxiv.org/abs/2504.03624)
