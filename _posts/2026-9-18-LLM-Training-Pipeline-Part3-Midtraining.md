---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（三）：Mid-training、领域续训与长上下文
date: 2026-9-18
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

预训练跑到最后一个月，学习率开始往下降。前面攒了一批精选的数学题和代码，舍不得在训练初期就用完，这时候也开始往里加。一个月后，训练 loss 降了，数学题也多做对了不少。

要是下一次还想多涨一点，该花时间去收更多数学题，还是多留一些训练步数，让学习率慢慢降下来？

这个问题有意思的地方在于，训练快结束时，我们经常把好几件事一起做了。有时还顺便把上下文从 8K 拉到 128K，让模型第一次有机会从头到尾读完一本书。翻看各家的训练报告，经常能看到一个词，**Mid-training**。大致说来，它指的就是通用预训练和指令微调之间这段时间。

<!-- more -->

---

## 一、大家说的 Mid-training 是同一段训练吗

麻烦在于，很难从一条 loss 曲线上指出中训从哪一步开始。模型还在做[下一个 token 预测](/LLM-Training-Pipeline-Part2-Pretrain/)，有时连优化器都没换。变化最明显的是它每天读的东西。

<div style="overflow-x:auto" markdown="1">

| 操作 | 改变的分布 | 通常沿用 | 公开参照 |
|---|---|---|---|
| 退火升配 | 数据质量与领域采样权重 | 语言建模目标、tokenizer、架构 | Llama 3、MiniCPM、OLMo 2 |
| 推理与合成中训 | 高密度 STEM、代码、合成教科书与推理轨迹占比 | 语言建模目标、架构 | Qwen3 S2、GLM-4.5/5、Olmo 3 Dolmino |
| 领域续训 | 整体语料分布 | 语言建模目标、架构 | DeepSeekMath |
| 长上下文扩展 | 序列长度与位置分布 | 语言建模目标 | Llama 3、DeepSeek-V3/V4、GLM-5、Kimi K3 |

</div>

光看样本长什么样也会猜错。[MiniCPM](https://arxiv.org/abs/2404.06395) 在学习率衰减时混入了 SFT 数据，[OLMo 2](https://arxiv.org/abs/2501.00656) 的 Dolmino 也收了 FLAN。同一段问答，训练时可以让模型从头到尾都学，也可以[只让它学回复](/LLM-Training-Pipeline-Part4-SFT/)。这得看训练代码怎样给问题和答案打标签。

同样是提高代码和推理数据的占比，各家划阶段的办法也不一样。[Qwen3 §3.2](https://arxiv.org/abs/2505.09388) 把 36T 的预训练拆成三段。Stage 2 叫 Reasoning Stage，序列长度 4,096，用大约 5T 高质量的混合数据，把 STEM、代码、推理和合成数据的占比提上去，学习率也降得更快。Stage 3 再把长度扩到 32,768。

[GLM-4.5（图 3）](https://arxiv.org/abs/2508.06471) 的划法不同。7T 的代码与推理继续预训练，它仍然算在预训练名下。后面三段才叫 mid-training：32K 的仓库级代码 500B，32K 的合成推理 500B，128K 的长文和 Agent 数据 100B。

这段训练对后来的[推理强化学习](/LLM-Training-Pipeline-Part6-RLVR/)有什么用？可以拿一批难题，在中训前后各让模型独立做几次。采样参数和总预算相同，看看原来一次都做不对的题，有多少已经偶尔能写出正确解法了。

公开的预算也没有一个统一的百分比。[OLMo 2 §2.3](https://arxiv.org/abs/2501.00656) 说 mid-training 大约占总训练 FLOPs 的 5%–10%。Llama 3 405B 的长上下文扩展用了大约 800B token，相对 15.6T 是 5% 左右。DeepSeek-V3 的两阶段扩窗花了 11.9 万 H800 GPU 小时，相对预训练的 266.4 万是 4.5% 左右。

[Llama 3 405B 预训练末尾的正式退火（§3.4.3）](https://arxiv.org/abs/2407.21783)完全是另一个量级。它只占最后大约 40M token，是 15.6T 的 0.000256%。这一段保持 128K 上下文，上采样质量极高的来源，再把退火期间的 checkpoint 取平均，得到最终的底座。几百 B 规模的分布迁移，不归它管。

所以我更愿意从[训练清单](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)里看这段历史。比如数学网页在什么时间开始多起来，书是整本送进去的，还是早就切成了几千个 token 一段的短文。这些细节比某个阶段占了百分之几更容易复现。

---

## 二、用一小段退火比较两份数据

![学习率衰减与数据升配发生在同一时刻](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-1.png)

*图 1：上轴是学习率，下轴是数据配比，两轴共用同一条时间线。升配的时刻和衰减的起点重合，单看 loss 曲线分不出谁在做功。*

### 2.1 学习率和数据同时变了，怎么量出数据的贡献

[MiniCPM 的 WSD 实验](https://arxiv.org/pdf/2404.06395#page=6)里，学习率一开始衰减，loss 就会很快往下走。要把换数据带来的好处单独看出来，最直接的办法是让两份模型一起降学习率，只给其中一份换数据。

[论文表 1](https://arxiv.org/pdf/2404.06395#page=11) 里，两条 2.4B 分支在衰减结束后又都做了 4B token 的 SFT。衰减时沿用原来数据的那一支，GSM8K 得分是 27.7。换成混有高质量文本和 SFT 样本的配方，得分到了 42.3。换配方确实有用，至于哪一类样本贡献最大，这组实验还分不出来。

[Llama 3 §3.1.3](https://arxiv.org/pdf/2407.21783#page=6) 给了一种便宜的筛选办法。取训练到一半的 8B checkpoint，用 40B token 把学习率线性降到 0，候选数据占 30%，其余 70% 沿用默认混合。

复现时，我会从同一个 checkpoint 再跑一支，40B token 全用默认混合，学习率曲线保持一致。两支在冻结评测集上的分差，就估出了用这份候选数据替换三成默认混合的收益。[Blakeney 等](https://arxiv.org/abs/2406.03476)也用训练末段的升采样实验比较过不同数据源。

![退火当探针：同日程、同 token，只换数据](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-2.png)

*图 2：退火探针协议。40B token、30% 候选权重、50% 进度来自 Llama 3 技术报告，100% 默认 mix 对照组为受控复现建议；日程、token 数与起点完全一致，唯一自变量是数据。*

按[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)的 $$C \approx 6ND$$ 粗估，8B 跑 40B token 的算力，是 405B 跑 15.6T 的 1 / 19,743.75，见 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)。单跑一支大约是两万分之一，实验组加对照组大约是万分之一。

探针能用，是因为便宜。它的局限也在这里：量出来的差值，只对这份数据、这个模型尺寸、这个起点、这条日程成立。下面是一份示例记录。三个随机种子各跑一对分支，预算要按六次运行算。

```json
{
  "probe_id": "anneal-0412", "start_checkpoint": "8b-step-600000", "start_progress": 0.5,
  "schedule": {"shape": "linear_to_zero", "tokens": 4.0e10, "start_lr": "从起点 checkpoint 继承"},
  "arm": {"candidate": "math-web-v3", "candidate_weight": 0.3, "default_mix": "mix-v12"},
  "control": {"default_mix": "mix-v12", "same_schedule": true, "same_tokens": true},
  "eval_set": "frozen-holdout-v5", "decontam_run": "2026-09-02", "seeds": [0, 1, 2]
}
```

便宜的小实验能替大模型做决定吗？[Llama 3 §3.1.3](https://arxiv.org/abs/2407.21783) 里还有一组独立的退火实验。往退火数据里加入 GSM8K 和 MATH 的训练集，8B 在两套验证集上分别提升了 24.0% 和 6.4%。到了 405B，收益小到可以忽略。团队推测，大模型原有的上下文学习和推理能力已经很强了。报告没有说这组实验用的也是上面的 40B 探针。正式退火时，他们还排除了常用基准的训练集。

### 2.2 一批候选数据，要花多少算力筛选

[OLMo 2 §4.4.2](https://arxiv.org/pdf/2501.00656#page=24) 把候选的数学数据和高质量网页混在一起做短退火，叫 microanneal。团队在 200 道题的 GSM* 开发子集上看数学收益，同时看 MMLU 有没有掉分。

19 次短退火一共用了 130B token，比 7B 模型正式中训的三次 50B 还少。常用的起点是数学和网页各占一半。[表 12](https://arxiv.org/pdf/2501.00656#page=24) 里标为 Math 35/65 和 Math 10/90 的两组，GSM* 分别是 63.5 和 61.0。按 200 题折算，只差 5 道题。再看旁边的 Tokens 列，前者跑了 576M，后者跑了 1.72B。要单独估计配比的作用，还得把总 token 数固定住再比一次。

[OLMo 2 §2.3](https://arxiv.org/pdf/2501.00656#page=7) 的正式中训会跑多条分支。7B 跑三次 50B，13B 和 32B 各跑三次 100B 加一次 300B。到了 [Olmo 3](https://arxiv.org/pdf/2512.13961v2#page=7)，32B 的 Dolmino 中训仍然跑两支，每支 100B，合起来用掉 200B。接下来的 [Longmino 扩窗](https://arxiv.org/pdf/2512.13961v2#page=31)只跑一支，7B 用 50B，32B 用 100B。其中 34% 是长文，另外 66% 仍是 Dolmino 的短文。

### 2.3 权重平均：来自一条轨迹，还是多条轨迹

Olmo 3 把两次合并都叫 souping。只看这个词，很容易把算力预算算错，因为它们是两种做法。

一种是在一条轨迹的末端取点平均，也叫 Polyak averaging。Llama 3 405B 在最后 40M token 的退火期间，对退火期间的 checkpoint 取均值。Olmo 3 32B 在长上下文阶段，把同一条轨迹末尾的三个 checkpoint 合并（§3.6.3）。这种做法只花一次运行的算力，平滑的是优化轨迹末端的随机抖动。

另一种是从同一个起点跑出多条独立的轨迹，再把终点平均，通常说的 model souping 指的是这一种。OLMo 2 用不同的数据顺序跑了多支 Dolmino，然后平均。Olmo 3 32B 把两个随机种子不同的 100B 中训分支的终点合并（§3.5）。不同种子的训练有机会抵消一部分随机波动。想追查哪条分支表现异常，就得按[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)的方法把种子和数据顺序记下来。

![Polyak averaging 与 model souping 的区别](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-7.png)

*图 3：两种权重平均。左边来自同一条优化轨迹末端的相邻点；右边来自同一起点、不同数据顺序的多条独立轨迹终点。*

[Model soups](https://arxiv.org/abs/2203.05482) 的一个经验是，从同一组权重出发微调，几个终点常落在同一片低损失区域。合并之前，可以在两支终点之间取几个线性插值点，逐个测验证 loss。如果中点明显高于两端，就先别把这两支等权平均。即使每对终点之间的曲线都很平，多支平均后的模型也得单独跑一遍冻结评测。

---

## 三、学会了数学，写代码的能力还剩多少

挑出一批好数据，只解决了问题的一半。假如接下来几千亿个 token 都用来读数学，原来写代码很好的模型会变成什么样？DeepSeekMath 恰好选了一个代码模型做起点，而且在后续训练里仍然给代码留了相当大的份额。

![领域续训的三个决策：起点、配比与防遗忘审计](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-3.png)

*图 4：DeepSeekMath 的 500B 续训配比与工程防遗忘审计。起点选择消融见 1.3B 对照表，arXiv 消融针对单独 arXiv 语料，右侧通用切片与前向 KL 审计用于定量监控通用能力漂移。*

### 3.1 从代码底座出发学数学

[DeepSeekMath（§2.3）](https://arxiv.org/abs/2402.03300) 的起点是 `DeepSeek-Coder-Base-v1.5 7B`。表 4 的脚注说明，取的是它在学习率衰减之前的那个 checkpoint。峰值学习率 $$4.2\times 10^{-4}$$，batch 是 10M token，续训 500B token。配比是 56% 数学网页、20% GitHub 代码、10% arXiv、10% 通用自然语言、4% AlgebraicStack。训出来的 DeepSeekMath-Base 7B，在 few-shot CoT 下 GSM8K 是 64.2%，MATH 是 36.2%。这里面有三个选择，每个都值得单独做实验。

**从哪个底座出发？** [表 6](https://arxiv.org/pdf/2402.03300#page=16) 用 1.3B 的模型做了对照。先训 400B 代码或者通用文本，再训 150B 数学。不用工具时，代码起点的 GSM8K 得分是 21.9，通用起点是 19.1。

**数学续训还要不要留代码？** 最终的 7B 配方留了 20% 的 GitHub 代码。和起点那个 checkpoint 比，HumanEval 和 MBPP 基本持平，40.2% / 52.6% 对 40.9% / 52.6%。和走完衰减以后发布的 Coder-Base-v1.5（43.2% / 60.4%）比，还是低一些。要找最低该留多少，还得在同样的预算下单独改代码的占比。

**数学论文值得加多少？** [表 8–9](https://arxiv.org/pdf/2402.03300#page=17) 单独拿 arXiv 语料续训，数学表现没有一致的改善。比如 7B 不加训时 MATH 是 12.5%，用 MathPile 或 ArXiv-RedPajama 续训以后分别是 11.5% 和 11.1%。至于最终混合里那 10% 的 arXiv 能不能删，这组实验答不了，得在原配方里把这部分等量换掉再测。

到 2026 年，同样的思路直接用到了软件工程的中训上。[GLM-5 §2.3](https://arxiv.org/abs/2602.15763) 沿用了之前的做法，把仓库级的代码文件、commit diff、GitHub issue、PR 和关联的源文件拼成一条统一的序列。这次放宽了仓库的门槛，收了大约 1,000 万个 issue–PR 对，同时收紧了单条 issue 的质检。过滤之后，光 issue–PR 这部分就有大约 160B 唯一 token。整个阶段的训练消耗另算：32K 长度 1T，128K 长度 500B，200K 长度 50B。

### 3.2 怎样量出旧任务上的退步

对分数越高越好的通用任务，把续训前后的分差记作 $$\Delta_{\mathrm{BWT}} = S_{\mathrm{post}} - S_{\mathrm{pre}}$$。另外取一批通用文本，保证词表、分词和可见前缀都一致，把有效目标位置的集合记作 $$\mathcal{D}_{\mathrm{ref}}$$，算平均每个位置的前向 KL。

$$
\overline{\mathrm{KL}} = \frac{1}{\lvert\mathcal{D}_{\mathrm{ref}}\rvert}\sum_{t\in\mathcal{D}_{\mathrm{ref}}}\mathrm{KL}\big(p_{\mathrm{base}}(\cdot\mid x_{\lt t})\,\Vert\,p_{\mathrm{cpt}}(\cdot\mid x_{\lt t})\big)
$$

这里特意选了前向 KL。[第五篇](/LLM-Training-Pipeline-Part5-Preference/)、[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)里用来防止策略偏离参考分布的是反向 KL $$\mathrm{KL}(\pi_\theta\,\Vert\,\pi_{\mathrm{ref}})$$，方向正好相反。有一类事件，前向 KL 特别敏感：$$p_{\mathrm{base}}$$ 原来给了很大概率的 token，续训之后 $$p_{\mathrm{cpt}}$$ 塌到接近零。所以它适合用来发现覆盖率的丢失。

它量的是分布漂移，任务分数量的是能力遗忘，两者不能互相推出来。但只看通用文本的 PPL 是不够的。

PPL 为什么可能看不出来？假设词表只有三个 token，真实 token 排在第一位。预测分布从 $$(0.6, 0.39, 0.01)$$ 变成 $$(0.6, 0.01, 0.39)$$。这个位置的 PPL 一点没变，前向 KL 却已经到了 $$0.38\ln 39 \approx 1.392$$。这个算例在 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 里。

假设团队能接受通用分数最多回退 1 个百分点。沿用[第八篇](/LLM-Training-Pipeline-Part8-Distill-Eval/)的配对正态近似，拿单侧 95% 下界 $$\Delta_{\mathrm{BWT}} - 1.644854\,\mathrm{SE}$$ 和 $$-1.0$$ 比。下面是一个教学算例，分数差的单位是百分点，± 后面是配对标准误。B 和 B′ 是同一个模型、同一个点估计，只是假设事前选了两种不同的评测规模。

<div style="overflow-x:auto" markdown="1">

| 方案（领域 / 通用 replay） | 目标领域收益 | 通用切片 $$\Delta_{\mathrm{BWT}}$$（配对 SE） | 单侧 95% 非劣下界 | 通用文本 $$\overline{\mathrm{KL}}$$ | 相对卡时 | 是否通过 $$-1.0$$ 非劣门槛 |
|---|---:|---:|---:|---:|---:|---|
| 档 A：95% / 5% | +9.2 ± 1.4 | −3.8 ± 0.90 | −5.280 | 0.41 | 1.0× | 否：明显回退，远超容忍底线 |
| 档 B（小样本评测）：70% / 30% | +7.6 ± 1.3 | −0.4 ± 0.80 | −1.716 | 0.14 | 1.0× | 证据不足：虽只掉 0.4 点，但下界越过 −1.0，须扩评测样本 |
| 档 B′（大样本评测）：70% / 30% | +7.6 ± 0.5 | −0.4 ± 0.30 | −0.893 | 0.14 | 1.0× | 通过：下界高于 −1.0，保住绝大部分领域收益 |
| 档 C（大样本评测）：50% / 50% | +5.1 ± 0.5 | +0.2 ± 0.30 | −0.293 | 0.08 | 1.0× | 通过 −1.0 门槛，未过零回退门槛 |

</div>

B 和 B′ 都只掉了 0.4 个百分点。B 的下界是 −1.716，证据不足。B′ 的标准误缩到 0.30，下界是 −0.893，可以按预设的门槛放行。如果要求通用能力一点都不能降，门槛就得提到 0，这时连点估计为正的 C 也过不了。真要扩大评测样本，得先把复验方案定好，免得反复看结果，刚过线就停。

### 3.3 从已经降到底的学习率接着训

主干跑完余弦衰减，学习率已经很低了。从这个末端接着做领域续训，有两个方向。沿用低学习率，参数挪得慢。重新 warmup 到一个比较高的峰值，挪得快，对主干的冲击也大。DeepSeekMath 绕开了这个选择。它的起点本来就是衰减之前的 checkpoint，再配自己的 2,000 步 warmup 和 $$4.2\times 10^{-4}$$ 的峰值。

[Ibrahim 等（2024，图 1）](https://arxiv.org/abs/2403.08763) 在已有底座的前提下，系统地试了 LR re-warming、re-decaying 和 data replay 的组合。比如 SlimPajama 和德语续训的两组实验，replay 比例分别是 5% 和 25%。在这些实验里，组合方案用更少的追加算力，拿到了接近从头混训的平均表现。

从 WSD 的常数平台分支，可以直接沿用平台学习率。代价见[第二篇的 Kimi K3 实验](/LLM-Training-Pipeline-Part2-Pretrain/)，分别调参后，同等预算下余弦衰减的最终 loss 更低。

如果担心退火太久会让模型难以适应下一个任务，可以保留一份平台 checkpoint。让它和退火末端的 checkpoint 跑同样预算的 SFT，分别记下起始分数、达到目标分数所需的 token 数和终局分数。起点差多少、学得有多快，这样才能分开看。

![续训的学习率起点：平台分支与末端重新 warmup](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-8.png)

*图 5：左图从 WSD 常数平台分支，无需从低谷重新 warmup；右图从余弦末端接续训，须在沿用低 LR 与重新 warmup 间权衡，并跟踪下排两个通用审计量随续训 token 的走势。*

---

## 四、为什么要分几次把上下文拉长

想让模型看懂一次代码修改，往往得把报错、函数定义、调用它的地方和最后的补丁放在一起。以前把一个仓库切成几千个 token 一段，模型也能学会补全一个函数。可要根据另一份文件里的调用方式来改这个函数，两段代码得有机会互相看见。

### 4.1 从 4K 到 128K，注意力贵了多少

稠密自注意力里，一条长度为 $$S$$ 的序列大约要算 $$S^2$$ 对位置。从 4K 拉到 128K，长度是原来的 32 倍，单条序列的位置对数是原来的 1,024 倍。如果每步的总 token 数 $$T$$ 固定，序列数降到原来的 1/32，这部分计算量按 $$T S$$ 增长，大约是原来的 32 倍。

这里算的只是注意力的二次项。整步耗时还要看投影、FFN、通信和内核利用率。长序列的显存和切分，可以对照[《并行策略到底在切什么》](/What-Each-Parallelism-Actually-Shards/)和[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)。

2025–2026 年，混合注意力和稀疏注意力正在改写这笔账。2025 年，[MiniMax-01](https://arxiv.org/abs/2501.08313) 混入了线性注意力，[Nemotron-H](https://arxiv.org/abs/2504.03624) 混入了 Mamba。到 2026 年，[DeepSeek-V4（§4.2.2）](https://arxiv.org/abs/2606.19348) 先用稠密注意力预热，Flash 是前 1T token，Pro 的稠密期更长。到 64K 长度时预热 CSA 的闪电索引器，切到稀疏注意力，再原生推进到 1M。

[Kimi K3（§3.4）](https://arxiv.org/abs/2607.24653) 用的是 KDA 和 NoPE-MLA 的混合架构。它不加显式的位置编码，靠 KDA 的循环门控和衰减隐式地编码位置。所以扩窗时不用改位置编码，沿 `8K → 64K → 256K → 1M` 四个阶段的课程扩到了百万窗口。分阶段的课程还在，用来控制长序列占多少算力。

### 4.2 调大 RoPE 的 base，改变了哪些位置关系

对仍然用 RoPE 的主流架构，第 $$i$$ 对维度的旋转角频率和波长是

$$
\theta_i = \mathrm{base}^{-2i/d}, \qquad \lambda_i = \frac{2\pi}{\theta_i}
$$

先说清一个常被说反的直觉。把 `base` 调大，所有 $$i \gt 0$$ 的维度角频率都变低，波长变长。在原训练长度 $$L$$ 内转不满一圈（$$\lambda_i \gt L$$）的维度会变多，不是变少。比如 $$d=128, L=8192$$，$$\mathrm{base}=10{,}000$$ 时有 `14/64` 对维度的波长超过 8192，调到 `500,000` 以后变成 `29/64` 对。不过单凭这个计数，排不出各维度失效的严格顺序。

转不满一圈，意味着直接外推可能遇到训练时没见过的相位。长文续训给了模型适应新相位的机会。调大 base 还有另一个效果。相对距离为 $$r$$ 时，第 $$i$$ 对维度转过 $$r\theta_i$$ 弧度。频率越低，远距离下相位变化也越慢。

[Men 等的定理 1 与式 9–11](https://arxiv.org/pdf/2405.14591#page=6)给了一个具体的判据。假设各分量独立同分布，相似的键等于查询加上零均值的噪声。这时相似键相对随机键的期望分差，和 $$\sum_i \cos(r\theta_i)$$ 成正比。要求从零到目标距离的分差都非负，就得到这个模型下的长度界。低频分量可以让一部分项在更远的距离上仍然贡献正值。实际能用多长，还是要训练以后测，[Xiong 等的 ABF 实验](https://arxiv.org/pdf/2309.16039#page=8) 就比较了不同的扩窗方案。

[Position Interpolation](https://arxiv.org/abs/2306.15595) 把位置从 p 映射到 p/s，等于把所有角频率都除以扩展倍数 s。YaRN 为了保住短程的分辨率，按波长把频率对分成三段：高频不动，中频平滑过渡，低频插值。

记扩展倍数为 $$s$$，一对频率在原训练长度内转的圈数为 $$r(i) = L / \lambda_i$$。[YaRN](https://arxiv.org/abs/2309.00071) 定义了斜坡函数 $$\gamma(r) = \mathrm{clip}\big((r-\alpha)/(\beta-\alpha), 0, 1\big)$$，混合后的频率是 $$\theta_i' = (1-\gamma)\,\theta_i/s + \gamma\,\theta_i$$。它还引入了一个注意力温度的缩放因子。这里符号要小心：YaRN 原文式 14–15 和 DeepSeek-V3 报告里的 $$t$$，定义互为倒数。下文统一记作注意力缩放乘子 $$m$$，效果相当于把注意力点积乘上 $$m^2$$。

下面按高频不动、中频过渡、低频插值的顺序列出频率对数。[验算脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)按公开公式复算了分组和缩放倍数。

<div style="overflow-x:auto" markdown="1">

| 配置来源 | RoPE 作用维度与基频 | 分频规则与不动/过渡/插值对数 | 注意力缩放乘子 $$m$$ 与分数放大 |
|---|---|---|---|
| YaRN 教学例（$$\alpha=1, \beta=32$$） | 全头 $$d=128$$，$$L=8192$$，$$\theta=500{,}000$$ | 按转数 $$r(i)$$ 线性过渡：19 / 16 / 29 | $$m = 1 + 0.1\ln s$$（$$s=32$$ 时 $$m^2 \approx 1.813$$） |
| Meta Llama 3.1（[源码 `apply_scaling`](https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py#L45-L62)） | 全头 $$d=128$$，$$L=8192$$，沿用初训 $$\theta=500{,}000$$ | $$\lambda \lt 2048$$ 不动，$$\lambda \gt 8192$$ 时频率除以 8，中间按 $$(8192/\lambda - 1)/3$$ 混合：29 / 6 / 29 | 无额外 $$m$$ 温度项（注：8,000,000 的 base 出自 [ProLong 表 9](https://arxiv.org/abs/2410.02660) 64K 阶段，非 Llama 3 论文） |
| DeepSeek-V3（[§4.3](https://arxiv.org/abs/2412.19437) 与 [官方 `model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L297-L375)） | 仅作用于 MLA 的 64 维旋转子空间（32 对，另 128 维不旋转），$$L=4096$$，$$\theta=10{,}000$$ | 两阶段均取 $$s=40$$、$$\beta_{\mathrm{fast}}=32, \beta_{\mathrm{slow}}=1$$；源码将边界取整为下标 10 与 23 并按频率对下标线性过渡：11 / 12 / 9 | $$m = 1 + 0.1\ln 40 \approx 1.3689$$（0.0707 属于 DeepSeek-V2，非 V3）；整个点积乘 $$m^2/\sqrt{192}$$，相对常规放大 1.8739 倍 |

</div>

看一个具体的过渡点。V3 里下标为 16 的频率对（从 0 开始数）在 4,096 个位置内大约转 6.52 圈。按 YaRN 论文的转数斜坡，改后的频率大约是原来的 19.9%。按 [V3 的下标斜坡](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L297-L375)，过渡进度是 $$(16-10)/(23-10)=6/13$$，频率保留 55%。分组数一样，过渡带里每一对的取值却未必一样。

复现时还要看[缩放乘在哪里](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L434-L437)。Q 和 K 各有 64 维参与旋转，另有 128 维不旋转。V3 把 $$m^2$$ 乘在两部分相加之后的分数上。如果只把两份旋转缓存各乘一次 $$m$$，就会漏掉那 128 维。

![长上下文位置编码：按 RoPE 波长分组与 YaRN 温度修正](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-5.png)

*图 6：左框按旋转波长与原训练长度的相对关系把频率对分成高频不动、中频平滑过渡、低频插值三段；右框给出 YaRN 注意力缩放乘子 $$m = 1 + 0.1\ln s$$ 与 DeepSeek-V3 全点积放大 $$m^2$$ 的实现差异。*

排查长上下文断崖，还有一个比调参数便宜的数值检查：位置索引和频率相位，不能提前降成 BF16。

BF16 只有 7 位显式尾数。位置走到 `32,768` 这个指数分界点，往下相邻两个可表示数的间隔是 128，往上是 256。位置一旦提前转成 BF16，`32,769` 就被舍入成 `32,768`，两个位置撞在一起。最高频的那对维度每个 token 转 1 rad，到这里完全分不出相邻的位置。

正确的写法和 [Transformers `LlamaRotaryEmbedding.forward`](https://github.com/huggingface/transformers/blob/v4.53.2/src/transformers/models/llama/modeling_llama.py#L89-L102) 一致。位置保持整数。频率的主副本、相位乘法和三角函数，全程在 FP32 里算完，并且关掉 autocast。最后的 `cos/sin` 再按激活精度存取。所以看到最终的缓存是 BF16，不要以为是 bug。下面这段可以直接跑：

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

### 4.3 从几千个 token 到一百万

另一个容易混的数字是推理窗口。[Qwen3 §3.2](https://arxiv.org/pdf/2505.09388#page=4) 把 RoPE base 从 10,000 提到 1,000,000，长文阶段的训练长度是 32,768，之后借助 YaRN 和 Dual Chunk Attention，在推理时再扩四倍。只看最终能接收多少 token，看不出模型实际在哪些长度上更新过权重。

<div style="overflow-x:auto" markdown="1">

| 维度 | Llama 3 405B（[§3.4.2](https://arxiv.org/abs/2407.21783)） | DeepSeek-V3（[§4.3](https://arxiv.org/abs/2412.19437)） | GLM-5（[§2.3](https://arxiv.org/abs/2602.15763)） | Kimi K3（[§3.4](https://arxiv.org/abs/2607.24653)） |
|---|---|---|---|---|
| 长度台阶 | 8K → 128K（6 个阶段） | 4K → 32K → 128K（2 个阶段） | 32K → 128K → 200K（3 个阶段） | 8K → 64K（预训）→ 256K → 1M（退火） |
| 扩窗方法 | 初训即 $$\theta=500\text{K}$$；3.1 发布版配 scaled RoPE（见源码，论文未提） | MLA 64 维子空间 YaRN（$$s=40, m=1+0.1\ln 40$$） | 分阶段扩窗 + 长文档与合成轨迹升采样 | KDA + NoPE-MLA（未改位置编码） |
| 预算与步数 | 约 800B token | 各 1,000 步；batch 1920 / 480（报告未给 token 总量；按序列条数、全部满长估算，单步 62,914,560 位置，两阶段共约 125.83B） | 1T / 500B / 50B | 4 阶段渐进（长序列仅占小比例算力） |
| 训练细节与观察 | LR 未单列；每级须短任务完全恢复且当级 NIAH 全对 | 两阶段沿用预训练末段 LR $$7.3\times 10^{-6}$$（图 8 NIAH 为 SFT 后结果） | 整阶段观察显示 200K 进一步抬升 128K 内表现 | 256K 和 1M 在 cooldown 阶段，配合合成长程任务 |

</div>

DeepSeek-V3 每步的满长位置数可以算一下。按二进制的 K，$$1920 \times 32{,}768 = 480 \times 131{,}072 = 62{,}914{,}560$$ 个位置，大约 6,291 万。两个阶段的学习率相同。序列长了 4 倍，每步的序列数降到 1/4。满长位置数没变，稠密注意力的二次项每步却是原来的 4 倍。

![Llama 3 与 DeepSeek-V3 的长上下文升级路径](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-4.png)

*图 7：台阶为示意；阶段数、步数、batch 与学习率来自对应技术报告。逐级短任务恢复与 NIAH 准入 gate 来自 Llama 3 报告，DeepSeek-V3 128K NIAH 曲线展示的是 SFT 后结果。*

### 4.4 拼出来的长文缺了什么

原料这头，[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)留下来的、没切碎的整篇长文档是前提。把长文档拼进窗口以后，马上有两个工程问题。

第一个是打包时的文档内因果掩码（intra-document masking）。一条长序列里拼了好几篇无关的文档，注意力掩码应该把不同的文档隔开。[Llama 3 §3.2（第 6 页）](https://arxiv.org/abs/2407.21783) 和 [Olmo 3 §3.6.3（第 35 页）](https://arxiv.org/abs/2512.13961) 都这么做了。Llama 3 的说法是，常规的短序列预训练里它影响有限，长序列续训时很重要。

定量的受控消融在 [ProLong 附录 B.2 表 20](https://arxiv.org/abs/2410.02660)，从 8B Base 出发跑 64K 续训。隔开无关文档以后，长任务均分从 53.6 升到 54.6，短任务均分从 64.9 升到 65.5，Recall 从 97.4 略降到 96.0。反过来，如果合成的是一个需要跨段落关联的长任务，互相依赖的段落之间必须看得见，mask 只隔开无关的样本。

第二个是长短样本怎么配，以及怎么合成长程依赖。[ProLong §3.2 与表 9](https://arxiv.org/abs/2410.02660) 在 8B 的消融里测到，平均表现最好的长短比例是 60/40。不同任务在 SFT 前后偏好的比例不一样。最终的 64K 配方是 30% 仓库代码、30% 书籍、3% 教材、37% ShortMix。这套比例不要当成普适最优。

[Kimi K3 §3.4](https://arxiv.org/abs/2607.24653) 明确写了一句：长度本身不赋予长程能力。所以他们重排、拼接多模态文档和子任务，造出必须横跨整条 1M 窗口去检索才能解出来的合成样本。[GLM-5 §2.3](https://arxiv.org/abs/2602.15763) 把相似度高的文本交错打包，缓解中间丢失，200K 阶段还混入了 MRCR 式的多轮长程召回数据。

---

## 五、能读完一本书，能用上多少内容

### 5.1 从找一句话到合并几处证据

验证 PPL 是所有有效位置上平均负对数似然的指数。如果一篇 64K 的文档里只有少数位置需要很远的证据，模型即使在这些位置上出错，也可能靠局部预测的改善把整篇 PPL 拉低。碰到 PPL 下降、单针 NIAH 仍然失败的情况，我会先检查远端检索。

反过来，找得到一根针，能不能把多处证据合起来用？[RULER](https://arxiv.org/pdf/2404.06654#page=7) 把任务拆成多针检索、跨段聚合和变量追踪以后，不少模型在标称长度之前就明显退化了。

复测时可以给同一道题做三组对照。把关键事实移到全文的 10%、50%、90% 处，看中间是不是更容易丢。把远端证据拿掉，看模型还能不能猜对。最后，在靠近问题的地方放一句主体相同、数值不同的干扰句，看模型会不会就近抄。

比如，128K 的单针通过率有 99%，多证据聚合却从 64K 开始明显掉分。这时可以报告 128K 的输入窗口和这个测试下的检索分数，聚合能力要按长度另报。短任务也单独给出分差和下界，讲清楚通过的是哪一档回退容忍度。

### 5.2 上下文变长了，短任务反而退步了

扩窗以后 MMLU、代码或算术掉点，最常见的嫌疑有两个。一个是位置分辨率的代价。另一个是长文升采样悄悄改了数据配比。

最便宜的初筛是不动权重，把推理时的 RoPE 配置换回扩展之前的版本，重测短序列。分数回来了，说明当前权重对推理时的位置配置敏感。但这不能单独证明训练期的回退全是 RoPE 引起的。分数没回来，也不能只怪数据。

要把主效应和交互项拆清楚，得从同一个主干 checkpoint 分出四支受控对照。把它们在共同支持长度（比如 8K）上的得分记作 $$S_1 \dots S_4$$。

<div style="overflow-x:auto" markdown="1">

| 对照分支 | 位置编码配置 | 训练数据配比 | 共同支持长度（如 8K）下的受控约束 | 能回答的问题 |
|---|---|---|---|---|
| 支 1（$$S_1$$ 基线） | 旧配置 | 原主干配比 | 固定长度分布、总 token 预算、LR 日程与评测协议；另报卡时 | 继续训练本身的基线变动 |
| 支 2（$$S_2$$ 纯换数据） | 旧配置 | 新配比（长文截/切至共同长度） | 同上；旧配置不支持的超长序列不硬填 | 仅改来源/领域配比的短任务偏移 |
| 支 3（$$S_3$$ 纯换位置） | 新配置（如扩 base / YaRN） | 原主干配比 | 同上 | 仅改位置编码在共同长度下的代价 |
| 支 4（$$S_4$$ 全套升级） | 新配置 | 新配比（后续再进超长阶段） | 先在共同长度对齐比较；再进目标长度测有效长度与卡时 | 共同长度下交互项 $$S_4 - S_3 - S_2 + S_1$$ |

</div>

有两点要注意。共同长度上，位置和数据的交互项是 $$S_4 - S_3 - S_2 + S_1$$。两条主效应同向，也不保证能简单相加。

另外，如果只把支 4 接着训到目标的超长序列，光靠支 4 自己，拆不出“序列更长”这一项的效应。可以从支 4 在共同长度结束时的那个 checkpoint 再分两支，预算、数据和位置配置都相同，一支保持原长度，一支升到目标长度。

### 5.3 长文多了，哪些短文少了

按长度筛文档，天然偏向书籍、论文和代码仓库，短网页、问答和指令风格的文本被挤了出去。所以长上下文阶段经常暗中带着一次没写进配方的领域续训。

排查不需要新工具。拿[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)的 manifest，按来源和领域算出主干阶段和长文阶段的 token 占比，两者相减就行。如果短网页、对话、多语言或者指令风格的桶缩水得厉害，有三个办法。

1. 用 packing 把短文档拼起来，补回配比。领域占比保住了，但拼出来的长序列没有真实的长程依赖。真正需要远端证据的样本要另留，无关的短文档之间要隔开注意力。
2. 同一个 batch 里混排长短序列，各自保持原始长度。这样每步的有效目标 token 数会随长短比例波动，要配合[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)的全局有效目标分母，才能把梯度平均对。
3. 接受配比偏移，把 gate 收紧。受损领域的回归切片直接放进每一级的升级 gate，超线就调 replay 比例。

![长上下文排障：三道评估边界与短任务回退的两路归因](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261109-6.png)

*图 8：上半部分区分长文 PPL、升级 gate 与多任务长文验收三道边界；下半部分展示短任务掉点时如何把无需重训的旧 RoPE 重测线索与四分支对照、manifest 审计结合起来。*

---

## 六、从评测结果倒查训练过程

中训时有些问题在训练曲线上并不显眼。比如把书读得更顺，足以让平均 loss 降下来，同时某个语种的问答却退步了。下面按最先能观察到的现象，把前面的几组对照放在一起。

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

小模型上的短退火实验很适合挑数据，我却不太敢用它决定最后一个月的训练配比。Llama 3 那批数学题在 8B 上有很大的收益，换到 405B 上就几乎看不到了。

算力紧的时候，我宁可少试几种混合比例，也想在准备交付的那个尺寸上多跑一条曲线。两边从同一份权重出发，读同样多的 token，学习率一起降，一边多读数学题，另一边照旧。两条曲线在训练结束时还差多少，才是这批新数据在这套日程下带来的收益。

做最后那次评测时，我会在没给它看过的数学题之外，特意留几道模型一个月前就会写的代码题。

---

## 参考资料

- [Llama 3 Herd of Models (2024)](https://arxiv.org/abs/2407.21783)（§3.1.3 退火探针与训练集退火实验、§3.2 跨文档掩码、§3.4.2 长上下文六阶段、§3.4.3 40M 正式退火）与 [Meta llama-models 源码](https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py#L45-L62)
- [DeepSeek-V3 Technical Report (2024)](https://arxiv.org/abs/2412.19437)（§4.3 YaRN 两阶段扩窗与 MLA 64 维解耦旋转）与 [官方 `inference/model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L297-L375)
- [DeepSeek-V2 Technical Report (2024)](https://arxiv.org/abs/2405.04434)（§3.1.4，0.0707 系数出处对照）
- [OLMo 2 (2025)](https://arxiv.org/abs/2501.00656)（§2.3 与 §4.4.2 Dolmino、microanneal 与多支权重平均）
- [Olmo 3 (2025)](https://arxiv.org/abs/2512.13961)（§3.5–3.6 Dolma 3 Dolmino、Longmino 与跨文档掩码）
- [Qwen3 Technical Report (2025)](https://arxiv.org/abs/2505.09388)（§3.2 三阶段预训练、5T 推理阶段与 ABF + YaRN/DCA）
- [GLM-4.5 (2025)](https://arxiv.org/abs/2508.06471)（图 3 多阶段预训练与 mid-training）
- [GLM-5 (2026)](https://arxiv.org/abs/2602.15763)（§2.3 三阶段 32K/128K/200K 中训、issue–PR 部分约 160B 唯一 token 与长文交错打包）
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
