---
layout: post
tags: [LLM, NLP, Training, AI Infra]
title: Multi Teacher On-Policy-Distillation
date: 2026-12-17
author: Kyrie Chen
comments: true
toc: true
pinned: false
---

用强化学习（RL）把大模型在单个领域上练强，现在已经有比较成熟的做法：数学题核对最终答案，代码题跑测试，指令遵循按规则或 rubric 打分。难点在下一步。用户最终面对的是一个模型，它要同时会做数学、写代码、遵守格式要求。把这些分别练出来的能力合进同一组权重，就是后训练里的**能力整合**（capability integration）问题。

**Multi-Teacher On-Policy Distillation（MOPD，多教师在线蒸馏）** 是 2026 年多家团队采用的解法。它先为每个领域单独训练一个专家模型作为教师，再让一个学生模型自己生成回答，由对应领域的教师逐 token 给出反馈。小米在 [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780) 中提出了这套范式，随后 [DeepSeek-V4](https://arxiv.org/abs/2606.19348) 和 [Kimi K3](https://arxiv.org/abs/2607.24653) 也用同类方法合并各自的领域专家。

这篇文章从单教师的 On-Policy Distillation 讲起，依次介绍 MOPD 的训练流程和损失函数、多个教师同时监督时会发生什么、token 级的教师路由，以及落地时的工程开销和它与 RL 的配合方式。

<!-- more -->

---

## 一、为什么需要 MOPD

### 1.1 已有的能力整合方法

[Ma et al. (2026)](https://arxiv.org/abs/2606.30406) 把常见的整合方法归为四类：

| 方法 | 做法 | 主要问题 |
| --- | --- | --- |
| Mix-RL | 把各领域的 prompt 混在一起做联合 RL | 不同领域的信号互相干扰，常出现此消彼长的跷跷板效应 |
| Cascade RL | 按顺序逐个领域做 RL | 先学的能力可能在后续阶段退化，串行流程拉长周期 |
| Off-Policy Finetune | 用各领域专家生成的数据对学生做 SFT | 训练数据来自教师，学生推理时遇到自己犯的错缺少应对经验 |
| Param-Merge | 在权重空间平均专家参数或叠加 task vector | 结果对合并配方敏感，难以保住所有专家的水平 |

这几类方法在学习效率、能力上限和训练稳定性之间各有取舍。MOPD 的思路是把整合放到**策略空间**里完成：学生在自己生成的轨迹上，向每个领域的专家对齐输出分布。

### 1.2 MOPD 带来的变化

- **训练和推理的分布一致。** 监督信号落在学生自己会走到的前缀上，缓解了 off-policy 蒸馏的 exposure bias。
- **监督更稠密。** 常规 RL 通常只在整条回答结束时给一个奖励，MOPD 在每个 token 上都有来自教师的信号。
- **专家可以并行开发。** 各领域团队独立选择奖励、环境和超参数，某个领域需要重跑 RL 时不影响其他领域。

这里的“专家”指能独立回答问题的完整模型，和 MoE 层内部的 FFN expert 无关。另外，MOPD 里的学生通常和教师一样大，目的是整合能力，这和用蒸馏压缩模型的传统用法有所不同。

---

## 二、基础：On-Policy Distillation

### 2.1 学生生成，教师打分

传统的知识蒸馏在固定数据集或教师生成的回答上训练学生。学生推理时一旦在某一步出错，后面的上下文就偏离了训练分布，错误容易继续累积。

On-Policy Distillation（OPD）把训练用的序列换成学生自己采样的结果。[GKD](https://arxiv.org/abs/2306.13649) 和 [MiniLLM](https://arxiv.org/abs/2306.08543) 是这一方向的代表工作。一次 OPD 更新分三步：

1. 学生 $$\pi_\theta$$ 针对 prompt $$x$$ 采样一条回答 $$y=(y_1,\dots,y_T)$$。
2. 教师 $$\pi_T$$ 对 $$(x,y)$$ 做一次前向（prefill），得到每个位置上的 next-token 分布。
3. 更新学生，缩小学生分布与教师分布之间的差距。

“On-policy”指的是轨迹来自学生当前的策略。教师只负责打分，不需要自己逐 token 生成。

### 2.2 Reverse KL

OPD 最常用的目标是逐 token 的 reverse KL。在前缀 $$(x, y_{<t})$$ 下：

$$
D_{\mathrm{KL}}(\pi_\theta \Vert \pi_T) = \sum_{v} \pi_\theta(v \mid x, y_{<t}) \log \frac{\pi_\theta(v \mid x, y_{<t})}{\pi_T(v \mid x, y_{<t})}
$$

求和的权重是学生自己的概率。学生把概率放在教师不认可的 token 上会受到很重的惩罚，所以 reverse KL 倾向于让学生集中在教师认可的模式上（mode-seeking）。传统蒸馏常用的 forward KL $$D_{\mathrm{KL}}(\pi_T \Vert \pi_\theta)$$ 则要求学生覆盖教师分布的各个部分（mode-covering）。这个方向上的差别，在第四节合并多个教师时会变得很关键。

### 2.3 写成策略梯度

固定前缀时，reverse KL 的梯度可以写成策略梯度的形式：

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{KL}}(\pi_\theta \Vert \pi_T) &= -\mathbb{E}_{y_t \sim \pi_\theta}\left[ A_t \, \nabla_\theta \log \pi_\theta(y_t) \right] \\
A_t &= \mathrm{sg}\left[\log \pi_T(y_t) - \log \pi_\theta(y_t)\right]
\end{aligned}
$$

其中 $$\mathrm{sg}$$ 表示 stop-gradient，为简洁起见省略了条件 $$(x, y_{<t})$$。$$A_t$$ 就是逐 token 的 advantage：教师比学生更看好这个 token 时为正，反之为负。

```python
def opd_pg_loss(logp_student, logp_teacher, mask, a_max=5.0):
    # 三个张量形状都是 [B, T]，只包含学生实际采到的 token
    adv = (logp_teacher - logp_student).detach().clamp(-a_max, a_max)
    return -(adv * logp_student * mask).sum() / mask.sum()
```

这种写法每个位置只需要教师返回一个标量，可以直接接进现有的 PPO / GRPO 训练框架，只需替换 advantage 的计算。`detach()` 不能省：如果把 $$(\log \pi_\theta - \log \pi_T)$$ 当作普通损失直接反传，在固定样本下梯度只剩 $$\nabla_\theta \log \pi_\theta$$，其期望为零。

---

## 三、MOPD 的标准流程

### 3.1 三个阶段

以 Ma et al. 的 MOPD 论文为准，完整流程分为三个阶段。

![MOPD 三阶段流程：共享 SFT 模型，并行训练领域教师，再通过 on-policy distillation 合并到一个学生](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261217-3.png)

*图 1：MOPD 的三阶段流程。教师和学生从同一个 SFT 模型出发，每条 rollout 按所属领域交给一个冻结的教师。*

1. **通用 SFT。** 在覆盖各领域的数据上微调基座模型，得到一个共享的 SFT checkpoint。
2. **分领域 RL。** 每个领域 $$d$$ 从该 checkpoint 出发，用适合自己的 RL 配方训练专家 $$\pi_{T_d}$$。
3. **MOPD。** 学生同样从该 checkpoint 初始化，所有专家冻结。每一步从多领域数据中取一批 prompt，学生生成 rollout，再按 prompt 的领域标签路由给对应教师打分并更新学生。

标准 MOPD 采用的是 **prompt 级硬路由**：一条回答从头到尾只由一个教师监督。因此单条样本上的损失和单教师 OPD 完全一样，多教师体现在一个 batch 混合了多个领域。下面是示意代码：

```python
def mopd_step(student, teachers, batch):
    rollouts = student.generate([b.prompt for b in batch])
    logp_teacher = [None] * len(batch)
    for domain, teacher in teachers.items():
        idx = [i for i, b in enumerate(batch) if b.domain == domain]
        scores = teacher.score([rollouts[i] for i in idx])   # 每个采到的 token 一个 log-prob
        for i, s in zip(idx, scores):
            logp_teacher[i] = s
    logp_student, mask = student.log_prob(rollouts)
    logp_teacher = torch.nn.utils.rnn.pad_sequence(logp_teacher, batch_first=True)
    loss = opd_pg_loss(logp_student, logp_teacher, mask)
    student.update(loss)
```

### 3.2 两种损失实现

论文给出了两种实现。第一种是上一节的策略梯度形式，advantage 被裁剪到 $$[-A_{\max}, A_{\max}]$$，默认 $$A_{\max}=5$$。

第二种是 top-k 蒸馏，只在教师概率最高的 $$k$$ 个 token（默认 $$k=64$$）上计算：

$$
\ell_{\mathrm{top\text{-}k}} = \sum_{v \in \mathrm{TopK}(\pi_{T_d})} \left[ \pi_\theta(v) \log \frac{\pi_\theta(v)}{\pi_{T_d}(v)} - \pi_\theta(v) + \pi_{T_d}(v) \right]
$$

多出来的 $$-\pi_\theta(v)+\pi_{T_d}(v)$$ 用来修正截断带来的偏差。对单个 $$v$$ 求导可得 $$\partial \ell / \partial \pi_\theta(v) = \log(\pi_\theta(v)/\pi_{T_d}(v))$$，在两者相等时为零；去掉修正项后导数多一个常数 1，最优点就会偏移。

### 3.3 实验效果

论文在 Qwen3-30B-A3B 上比较了各种整合方法，覆盖数学、指令遵循和软件工程三个领域。综合指标是归一化分数：SFT 学生记为 0，对应领域的 RL 教师记为 1，再对三个领域取平均。

<div style="overflow-x:auto" markdown="1">

| 方法 | AIME25 | AIME26 | IFBench | IFEval | SWE-bench Verified | 归一化分数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT 学生 | 45.42 | 54.48 | 42.69 | 84.17 | 35.80 | 0.000 |
| RL 教师 | 54.79 | 63.65 | 78.40 | 95.50 | 51.20 | 1.000 |
| Mix-RL | 52.71 | 63.75 | 75.00 | 94.58 | 48.80 | 0.882 |
| Cascade RL | 48.54 | 61.88 | 77.11 | 95.80 | 47.80 | 0.775 |
| Off-Policy Finetune | 51.56 | 63.44 | 80.95 | 93.35 | 45.80 | 0.824 |
| Param-Merge（平均） | 47.81 | 59.58 | 53.74 | 88.79 | 39.60 | 0.328 |
| Param-Merge（Task Arith.） | 49.38 | 63.96 | 78.23 | 95.81 | 48.80 | 0.857 |
| **MOPD** | 51.46 | 65.31 | 77.89 | 93.84 | 50.40 | **0.937** |

</div>

MOPD 在单项上并不总是第一，优势在于均衡：三个领域各自恢复了 91%–95% 的提升空间。作为对比，Cascade RL 各领域在 57%–98% 之间，Off-Policy Finetune 在 65%–101% 之间。样本效率上，据论文的训练曲线，MOPD 在指令遵循和软件工程上分别用约 25K 和 30K 条样本达到教师水平的平台，Mix-RL 则要用完各领域 150K–180K 的样本预算才接近相当的水平。

两种损失的结果接近，策略梯度为 0.937，top-k 为 0.909。同一套流程用在 309B 的 MiMo-V2-Flash 上，学生在多数基准上追平或超过了对应教师。

### 3.4 教师要和学生同源

论文里最值得留意的消融是替换教师。作者把数学教师换成更强的外部模型 Qwen3-235B-A22B，其余设置不变：

| 数学教师 | 损失形式 | AIME25 | AIME26 | 归一化分数 |
| --- | --- | ---: | ---: | ---: |
| 同源 RL 教师 | 策略梯度 | 51.46 | 65.31 | 0.937 |
| 同源 RL 教师 | Top-k | 51.77 | 64.79 | 0.909 |
| Qwen3-235B-A22B | 策略梯度 | 45.63 | 51.56 | 0.600 |
| Qwen3-235B-A22B | Top-k | 0.94 | 0.42 | −1.190 |

换成外部教师后，初始的逐 token KL 从约 0.04 升到约 0.19。在策略梯度形式下，学生收到的多是惩罚性信号，策略熵从 0.30 收缩到 0.21；top-k 版本在第 18 步左右直接崩溃。所以在 MOPD 里，教师与学生的分布是否接近，可能比教师的绝对能力更重要。

同源设计也让流程可以迭代。作者用第一轮的学生重新训练数学和指令遵循教师，再做一轮 MOPD，归一化分数从 0.937 提高到 0.986。

---

## 四、多个教师同时监督时，学生学到什么

prompt 级硬路由回避了一个问题。如果训练数据没有领域标签，或者一条 prompt 横跨多个领域，很自然的想法是让几个教师同时给同一条回答打分，再把信号合起来。这时 KL 的方向决定了学生最终收敛到哪里。

### 4.1 算术平均与几何平均

设有 $$M$$ 个教师分布 $$p_1,\dots,p_M$$，权重 $$w_i$$ 之和为 1，学生分布为 $$q$$。[Di et al. (2026)](https://arxiv.org/abs/2609.38666) 给出了两种目标的闭式最优解：

$$
\arg\min_q \sum_i w_i D_{\mathrm{KL}}(p_i \Vert q) = \sum_i w_i p_i
$$

$$
\begin{aligned}
\arg\min_q \sum_i w_i D_{\mathrm{KL}}(q \Vert p_i) &= \frac{g}{Z} \\
g(v) = \prod_i p_i(v)^{w_i}, \qquad Z &= \sum_v g(v)
\end{aligned}
$$

Forward KL 得到加权算术平均，reverse KL 得到归一化的加权几何平均。后者的推导很短：

$$
\sum_i w_i D_{\mathrm{KL}}(q \Vert p_i) = \sum_v q(v) \log \frac{q(v)}{g(v)} = D_{\mathrm{KL}}\!\left(q \,\middle\Vert\, \frac{g}{Z}\right) - \log Z
$$

$$-\log Z$$ 与 $$q$$ 无关，所以最优解是 $$g/Z$$。代码里两者只差 softmax 和求平均的先后顺序：

```python
import torch

def merge_teachers(logits):            # logits: [M, V]
    z = logits.float()
    forward_target = z.softmax(-1).mean(0)    # 先 softmax 再平均
    reverse_target = z.mean(0).softmax(-1)    # 先平均再 softmax
    return forward_target, reverse_target

p = torch.tensor([[0.9599, 0.0001, 0.04],
                  [0.0001, 0.9599, 0.04]])
for q in merge_teachers(p.log()):
    print([round(x, 4) for x in q.tolist()])
# [0.48, 0.48, 0.04]
# [0.1644, 0.1644, 0.6712]
```

### 4.2 一个数值例子

上面代码里的数字是一个刻意构造的极端例子。教师 1 强烈偏好 A，教师 2 强烈偏好 B，两人都只给 C 4% 的概率。

![两个教师分别偏好 A 和 B。Forward KL 聚合后 C 为 4%，Reverse KL 聚合后 C 为 67.12%](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261217-1.png)

*图 2：两个教师权重相同时的两种聚合结果。Forward KL 保留双方各自的偏好，Reverse KL 偏向双方都不强烈反对的选项。*

A 的几何平均是 $$\sqrt{0.9599 \times 0.0001} \approx 0.0098$$，B 相同，C 仍是 0.04。三者之和约 0.0596，归一化后 C 占 67.12%。几何平均像一个“一票否决”机制：只要有一个教师给某个 token 极低的概率，它就会被压下去。

这个效应的强弱取决于尾部概率有多小。保持 C 为 4%，只调整被反对一方的概率：

| 另一位教师给的概率 | Reverse KL 聚合后 C 的概率 |
| ---: | ---: |
| 0.01% | 67.12% |
| 0.1% | 39.24% |
| 1% | 17.03% |

用采样形式训练也会到达同一个解。把各教师的 advantage 取平均作为 $$A_t$$，学生从均匀分布出发时，A、B、C 的 advantage 约为 −3.53、−3.53、−2.12。三个都是负数，但 C 高于平均值 −3.06，所以 C 的概率仍然上升。即使每次只随机抽一个教师来打分，只要用的是这种对数比信号且不做裁剪，期望梯度也不变。

### 4.3 几何平均的两面性

几何平均并不总是坏事。Di et al. 分析了两种情形：

- **其他教师没有信息。** 一个有把握的专家搭配若干近似均匀分布的教师时，在一定条件下 reverse KL 比 forward KL 更能保留专家的偏好。举个两选项的例子：专家给出 $$(0.98, 0.02)$$，另一位教师给出 $$(0.5, 0.5)$$，等权聚合后正确选项在算术平均下是 74%，在几何平均下是 87.5%。
- **某个教师给出误导信号。** Forward KL 下，正确回答的概率至少是 $$w_k p_k$$，即专家的加权贡献。Reverse KL 下，一个权重很小的教师只要把正确回答的概率压得足够低，就能把它几乎抹掉。

工程上还有一个容易踩的坑。如果每个教师只返回自己的 top-k，而缺失项被补成 0，那么任何不在交集里的 token 都会被清零。上例中若只保留各教师的前两名，C 的概率会变成 100%。需要合并多个教师时，应当在同一组候选 token 上取所有教师的真实概率。

### 4.4 Token 级与序列级目标

前面的讨论都固定在单个前缀上。如果目标换成整条序列上的 reverse KL 加权和，当前这一步的最优选择还取决于后续会不会出现分歧。

![两个教师第一步都给 A 和 B 各 50%，在 B 之后出现分歧。Token 级目标下选 A 的概率为 50%，序列级目标下为 83.4%](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261217-2.png)

*图 3：路径权重是两个教师对整条路径概率的几何平均。序列级目标会避开后续存在分歧的分支。*

两个教师在第一步都给 A、B 各 50%。A 之后两人一致，B 之后两人意见相反。只看当前 token 时，第一步仍是五五开；按整条路径做几何平均再归一化，选 A 的概率变成 $$0.5/(0.5+0.0995)\approx 83.4\%$$。

Di et al. 的定理 5.1 把这一点推广到任意长度：序列级最优策略在每个位置上，要把当前 token 的几何平均再乘上一个反映后续一致性的价值项。第三节介绍的实现都只使用当前 token 的信号，属于 token 级目标。本节的数值可以用[验证脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_mopd.py)复现。

---

## 五、Token 级教师路由

硬路由粒度太粗，直接平均又会引入冲突。[MOPD-Router](https://arxiv.org/abs/2609.30837)（Xu et al., 2026）走了中间路线：在每个 token 上为所有教师动态分配权重，不需要领域标签，也不额外训练路由模型。

$$
\begin{aligned}
A_t^{(i)} &= \mathrm{sg}\left[\log p_i(y_t) - \log q(y_t)\right] \\
A_t &= \sum_{i=1}^{M} w_{i,t} A_t^{(i)}
\end{aligned}
$$

在这个统一形式下，标准 MOPD 的 $$w_{i,t}$$ 是整条回答共用的 one-hot 向量，平均聚合是固定的 $$1/M$$，MOPD-Router 则让权重随位置变化。聚合后的 $$A_t$$ 送入带裁剪的 PPO 式目标。

### 5.1 三种路由指标

| 指标 | 依据 | 局限或特点 |
| --- | --- | --- |
| Entropy | 教师分布的熵越低，权重越高 | 自信不等于有用；实验中数学教师的熵系统性偏低，路由因此偏向它 |
| Novelty | 在师生共享的 top-k 候选上，差异越大且共享概率质量越高，权重越高 | 只看师生差异，无法判断差异是否来自教师的专长 |
| ExpertAlign | 教师要教的方向与它在 RL 中学到的方向是否一致 | 需要教师共享同一个 RL 前的基座模型 |

### 5.2 ExpertAlign

ExpertAlign 利用了 MOPD 教师同源这一特点。在学生概率最高的 $$k=16$$ 个候选 token（记为集合 $$S$$）上，为每个教师构造两个向量：

$$
\begin{aligned}
e_i &= \left[\log p_i(v) - \log p_{\mathrm{base}}(v)\right]_{v \in S} \\
d_i &= \left[\log p_i(v) - \log q(v)\right]_{v \in S}
\end{aligned}
$$

$$e_i$$ 是**专长方向**，表示教师经过领域 RL 后相对基座改变了什么；$$d_i$$ 是**教学方向**，表示教师想把当前学生往哪里推。两者方向一致，说明这次纠正用上了教师的专长。

```python
import torch.nn.functional as F

def expert_align_weights(logp_t, logp_s, logp_base, delta=1e-6):
    # logp_t: [M, k]，logp_s / logp_base: [k]，均取自学生的 top-k 候选
    e = logp_t - logp_base
    d = logp_t - logp_s
    keep = (e * d).sum(-1) > delta
    c = F.cosine_similarity(e, d, dim=-1).clamp(min=0) * keep
    return c / c.sum().clamp(min=1e-12)   # 全部被过滤时权重为 0，跳过该位置
```

只有内积大于 $$10^{-6}$$ 的教师会被保留，权重按余弦相似度归一化。top-16 候选只用于计算路由权重，真正的更新仍然作用在学生采到的那个 token 上。由于权重随学生变化，第四节固定权重下的结论不能直接套用到这里。

### 5.3 效果与开销

实验使用三个从 Qwen3-4B（non-thinking）经 RL 得到的教师，分别负责数学、代码和指令遵循。下表是学生同为 4B、训练数据带领域标签时，九项基准的平均分：

| 路由方式 | 是否使用领域标签 | 平均分 |
| --- | --- | ---: |
| 平均聚合 | 否 | 48.16 |
| 标准 MOPD（硬路由） | 是 | 50.63 |
| Entropy | 否 | 50.46 |
| Novelty | 否 | 52.47 |
| ExpertAlign，仅限本领域教师 | 是 | 51.83 |
| ExpertAlign，整条回答共用一组权重 | 否 | 52.61 |
| **ExpertAlign，逐 token 路由** | 否 | **54.58** |

平均聚合是表中最差的一项，印证了不加区分地合并教师信号有代价。引入跨领域教师带来 2.75 分，把路由细化到 token 级再带来 1.97 分。在论文的一个案例里，数学教师在数值推理段权重最高，代码教师在用 Python 验算时被激活，指令遵循教师则在组织 JSON 输出时权重上升。

代价是每条 rollout 要经过全部教师和基座模型的前向。在 8 张 H20、相同训练步数下，ExpertAlign 每个 token 的端到端耗时是标准 MOPD 的 1.18 倍。由于平均回答长度从 4,893 降到 4,278 个 token，总 GPU 时只从 692.9 增加到 716.9，约多 3.5%。如果任务的输出长度比较固定，总开销的增幅会更接近单 token 的增幅。

这组实验的规模是 4B 教师、三个领域。教师数量增加到十个以上时，逐个教师打分的成本会成为更现实的约束。

---

## 六、工程实现

### 6.1 教师要回传多少数据

MOPD 在 RL 框架之外新增的主要环节是教师前向。假设词表大小 256,000，一条回答有 4,096 个需要监督的位置，单个教师需要传出的数据量大致如下：

| 回传内容 | 估算方式 | 数据量 |
| --- | --- | ---: |
| 全词表 logits | 256,000 × 2 字节 | 约 1.95 GiB |
| 最后一层 hidden states | 8,192 维 × 2 字节 | 64 MiB |
| Top-64 | 64 ×（4 字节 id + 4 字节分数） | 2 MiB |
| 仅采样 token | 4 字节 | 16 KiB |

这些是便于比较量级的假设参数。选哪一种，取决于损失需要多少分布信息。

### 6.2 采样 token：把教师当作奖励服务

Ma et al. 把每个领域教师部署成训练器之外的独立 prefill 服务。任何一条 rollout 生成完毕就异步发给对应教师，教师计算与其他序列的生成重叠。作者报告在他们的部署中，教师几乎没有带来可测量的额外耗时。

Kimi K3 采用同样的采样 token 形式，把对数比裁剪到 $$[-R_{\max}, R_{\max}]$$ 后作为奖励接入 RL 框架，从而复用 partial rollout 等面向长程任务的基础设施。报告提到他们试过更细粒度的 top-k 目标，在收敛速度和最终效果上都没有看到明显优势。

### 6.3 全词表：缓存 hidden states

DeepSeek-V4 的判断相反。他们认为单 token 估计的梯度方差大，容易导致训练不稳定，因此坚持使用全词表 reverse KL，并用下面几项设计控制开销：

- 教师权重放在集中式分布式存储中，前向时按需加载，并做类似 ZeRO 的参数切分。
- 前向阶段只缓存教师最后一层的 hidden states，训练时再经过对应的输出头重建 logits。
- 样本按教师编号排序，每个 mini-batch 中每个教师输出头只加载一次，显存里同一时刻最多驻留一个。
- 用专门的 TileLang kernel 计算精确 KL。

两种选择各有实验或经验支撑。同源且分布接近时，采样估计往往够用；如果观察到训练不稳，可以在固定的一批学生前缀上比较采样梯度与全词表梯度的差异，再决定是否值得承担额外的系统复杂度。

### 6.4 几家公开方案对比

<div style="overflow-x:auto" markdown="1">

| 方案 | 教师构成 | 路由方式 | 蒸馏信号 |
| --- | --- | --- | --- |
| MiMo-V2-Flash | RL 教师、SFT 教师或学生自身 | 按 prompt 领域 | 采样 token 对数比，默认叠加结果奖励 advantage |
| MOPD（Ma et al.） | 同源领域 RL 教师 | 按 prompt 领域 | 裁剪后的采样 token 对数比，或 top-k |
| DeepSeek-V4 | 十个以上领域专家 | 按任务选择相关专家 | 全词表 reverse KL |
| Kimi K3 | 3 个领域 × 3 档推理强度，共 9 个专家 | 按领域和推理强度 | 裁剪后的采样 token 对数比 |
| MOPD-Router | 共享基座的领域 RL 教师 | 逐 token 动态加权 | 加权后的采样 token 对数比 |

</div>

Kimi K3 的做法说明“领域”可以有更宽的定义。它的学生以推理强度 $$e$$ 为条件，训练时由 $$(d, e)$$ 对应的专家指导，于是一个模型在推理时就能切换思考力度。DeepSeek-V4 把目标写成各专家 reverse KL 的加权和，正文说明学生会向与当前任务相关的专家学习，例如数学推理对齐数学专家。

---

## 七、MOPD 与 RL 如何配合

MOPD 并没有让 RL 退出后训练。蒸馏信号衡量的是“像不像教师”，结果奖励衡量的是“任务有没有完成”。前者稠密，后者能认可教师分布之外的正确解法。各家的区别在于把两者放在流程的什么位置。

- **先离线蒸馏，再 Mix-RL。** [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) 用各领域专家生成数据训练最终模型，再把推理、Agent 和人类对齐合并到一个 Mix-RL 阶段，补上蒸馏后与专家之间的小幅差距。
- **用 OPD 替换 Mix-RL。** DeepSeek-V4 把这一 Mix-RL 阶段整体换成多教师 OPD，RL（GRPO）保留在各领域专家的训练中。
- **在同一个 advantage 里相加。** MiMo-V2-Flash 默认把蒸馏信号和结果奖励的 advantage 结合起来：$$A_t = \mathrm{sg}\left[\log \pi_T(y_t) - \log \pi_\theta(y_t)\right] + \alpha A_{\mathrm{ORM}}$$。它还对训练引擎与推理引擎之间的偏差做重要性采样修正，并丢弃偏差过大的 token。
- **先 Mix-RL，再 MOPD。** [MiMo-V2.6](https://arxiv.org/abs/2610.11959) 在大规模 Mix-RL 之后进行 MOPD2（Multi-Prefix Multi-Teacher On-Policy Distillation），整合不同任务的教师，其中包括难以验证的任务。

MOPD2 针对的是长程任务中的一个实际问题。对于难以设计可靠奖励的开放任务，教师由高质量合成示范经 SFT 得到。学生在多轮交互中反复偏离后，可能走到这类教师很少见过的历史状态。MOPD2 因此把教师轨迹或 SFT 轨迹按 assistant 轮次切成 $$k$$ 个前缀，学生从每个前缀出发只生成一轮，再由预先指定的教师监督。示范数据在这里提供上下文，续写内容仍由学生自己产生。有合适 RL 教师的领域则继续使用完整 rollout 的标准 MOPD。

评估成本时也要把教师算进去。第三节的对比中，Mix-RL 每条 prompt 采样 8 次并使用动态采样，MOPD 每条只采样 1 次；前面引用的样本效率描述的是整合阶段，而 MOPD 还依赖事先训练好的专家。如果这些专家本来就会由各团队分别训练，MOPD 的增量成本很低；如果要专门为此训练一批专家，就需要比较端到端的总账。

---

## 八、总结

MOPD 把多领域后训练拆成“分别生产专家”和“统一整合能力”两段，整合阶段依靠学生自己的 rollout 和教师的逐 token 反馈完成。回顾全文，有几点在实践中比较关键：

1. **优先使用同源教师。** 从共享 checkpoint 出发训练专家，能让初始 KL 保持在较低水平，这是稳定训练的重要前提。
2. **有清晰领域标签时，prompt 级硬路由是稳妥的默认选项。** 它实现简单，也避开了多教师聚合的冲突。
3. **合并多个教师前先确认聚合的性质。** 对 reverse KL 或对数比 advantage 求平均等价于几何平均，对个别教师的极低概率非常敏感。
4. **跨领域或无标签数据可以考虑 token 级路由。** 路由依据最好能反映教师的专长，单纯看置信度并不可靠。
5. **蒸馏信号的粒度决定系统形态。** 采样 token 方案接入成本最低，全词表方案需要专门的缓存与调度设计。

---

## 参考资料

- Agarwal et al., [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)（GKD, 2023）
- Gu et al., [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)（2023）
- Xiaomi LLM-Core Team, [MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)（2026）
- Ma et al., [MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)（2026）
- DeepSeek-AI, [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)（2025）
- DeepSeek-AI, [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)（2026）
- Kimi Team, [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)（2026）
- Di et al., [Understanding Off- vs On-Policy Distillation: A Tale of Distinct Training Objectives](https://arxiv.org/abs/2609.38666)（2026）
- Xu et al., [MOPD-Router: Rethinking Teacher Routing in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2609.30837)（2026）
- Xiaomi LLM-Core Team, [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement](https://arxiv.org/abs/2610.11959)（2026）
