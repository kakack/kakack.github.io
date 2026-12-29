---
layout: post
tags: [LLM, NLP, Training]
title: A Primer on RL Post-Training for LLMs
date: 2026-12-28
author: Kyrie Chen
comments: true
toc: true
pinned: false
---

预训练让模型学会预测下一个 token，监督微调让它模仿写好的回答。再往后，还有一段训练专门处理另一件事：让模型根据自己刚写出来的内容，拿到反馈，再改下一步怎么写。这段训练通常叫强化学习后训练。

2022 年前后，反馈主要来自人对两份回答的偏好。到了 2026 年，一次生成可以拉成上千次工具调用，奖励则回答另一句话：这件事做成了没有。中间这几年，配方换了很多名字。把它们拆开看，反复出现的其实是三个问题。

1. **奖励**：这份回答由谁打分？
2. **优势**：它比什么更好，或更差？
3. **复用**：同一批采样结果，能拿来做几步梯度更新？

下文按时间顺序走一遍这条线：先把语言模型放进强化学习的记号里，再依次看 RLHF、DPO、可验证奖励与 GRPO、2025 年针对 GRPO 的几处修补、带工具调用的 Agentic RL，最后看 Kimi K3 怎样把其中不少零件装进同一套后训练流程。理论推导点到能看懂损失即可。公式和数字以所引论文为准。

<!-- more -->

> **关于来源与图**：本文的章节顺序、议题范围和讲解线索，依据 Gaurav 于 2026 年 12 月发布的 [*A Primer on RL Post-Training for LLMs*](https://x.com/gauravisnotme/article/2135783379501240609)。正文经重新组织与撰写，关键事实与公式另对照了 InstructGPT、DPO、DeepSeekMath、DeepSeek-R1、DAPO、Dr. GRPO、CISPO、GSPO、Kimi k1.5 / K2 / K2.5 / K3、MiMo-V2-Flash 与 SAO 等公开论文。插图来自上述原文，版权归原作者；图下说明为另写的读图提示。文中代码是按公开算法重写的示意实现，用来看清每一项在算什么。

![五年间 RL 后训练配方如何更换零件](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-1.jpg)

*图 1：从 RLHF 到 Kimi K3，各阶段留在显存与训练流程里的组件（图中圆角标签）并不相同；同一类组件在后文各图中保持相同配色。图源：Gaurav。*

---

## 一、把语言模型看成策略

语言模型读入一段文本，对词表里每一个候选 token 给出概率。后训练里，这个模型就叫**策略**（policy），记作 $$\pi_\theta$$，参数为 $$\theta$$。经典强化学习里的概念可以按下面这张表对上号。

| 经典 RL | 放到语言模型上 |
| --- | --- |
| 状态 $$s_t$$ | 提示词，加上到目前为止已经写出的全部 token |
| 动作 $$a_t$$ | 这一步采样出来的下一个 token |
| 策略 $$\pi_\theta$$ | 语言模型本身（参数为 $$\theta$$），给出词表上的下一 token 分布 |
| 回合 / 轨迹 | 单轮生成里是从提示词写到结束符的整段回答；第六节起扩展为完成一次任务的多轮交互轨迹 |
| 奖励 | 对整条轨迹给出的评分，通常在结束时结算为一个标量 |

![语言模型作为策略：一次采样、一条回答、一次更新](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-2.jpg)

*图 2：状态是提示词加已写出的前缀；策略对词表给出下一个 token 的概率分布并采样；写到 `<eos>` 后拿到整段回答的奖励，再相对基线算出优势，决定整段 token 的概率该抬高还是压低。图源：Gaurav。*

训练在两段之间来回切换。**采样**（rollout）阶段，当前策略（或稍早几步的采样权重）写出一批回答。**更新**阶段，策略梯度把优势为正的动作变得更常见，把优势为负的动作变得更少见。

对提示 $$x$$ 和回答 $$y$$，目标是让策略采到的回答获得尽可能高的期望奖励：

$$
J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big]
$$

REINFORCE（Williams, 1992）给出这个目标的一种梯度估计。把回答按 token 展开后，可以写成：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\left[\sum_{t=1}^{T} A_t \cdot \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]
$$

这里 $$\log \pi_\theta(a_t \mid s_t)$$ 是模型实际采到的那个 token 的对数概率，$$A_t$$ 是优势。若奖励只在结尾出现，一种常见写法是 $$A_t = R(x, y) - b(s_t)$$，其中基线 $$b(s_t)$$ 不依赖当前动作 $$a_t$$。优势为正，就提高这个 token 的概率；优势为负，就压低它。示意代码如下：

```python
logp = policy.token_log_prob(reply_ids)          # 每个已采样 token 一个数
loss = -(advantage.detach() * logp).sum()        # 最小化它：优势为正时抬高 logp
```

优势必须停梯度。它来自奖励和基线，更新时把它当成常数，梯度才会只从对数概率流回策略。

近几年配方怎么换，大体都围着开头那三个问题转：分数从哪来，优势相对谁来算，以及采样策略和训练策略一旦错开，这批数据还能不能继续用。奖励从哪里来，是 2022 年 RLHF 先要解决的问题。

策略梯度本身可以继续往下读 [OpenAI Spinning Up 的策略优化导论](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)。

---

## 二、RLHF（2022）

RLHF（Reinforcement Learning from Human Feedback）把人的偏好变成策略可以优化的奖励。常见流程分三步。先用人类写好的回答，对预训练模型做监督微调，得到 SFT 模型，并把它当作策略的起点。再让模型对同一提示写出多份回答，标注员排序，用这些排序训练奖励模型。最后用强化学习更新策略，由奖励模型给新写出的回答打分。

[InstructGPT](https://arxiv.org/abs/2203.02155)（OpenAI，2022 年 3 月）把这条完整流水线写得很具体。更早的两块积木分别是：[Christiano 等（2017）](https://arxiv.org/abs/1706.03741) 用成对比较在 Atari 和模拟机器人上学习奖励；[Stiennon 等（2020）](https://arxiv.org/abs/2009.01325) 把同一思路用到摘要任务上的语言模型。策略更新常用 [PPO](https://arxiv.org/abs/1707.06347)（Schulman 等，2017），优势估计常用 [GAE](https://arxiv.org/abs/1506.02438)（Schulman 等，2016）。

一套 PPO 式 RLHF 通常同时牵动四个网络：

| 网络 | 职责 | RL 阶段是否更新 |
| --- | --- | --- |
| 策略模型（Policy / Actor） | 生成回答，并朝期望奖励更高的方向优化 | 是 |
| 奖励模型（Reward Model） | 给完整回答输出一个标量分数 | 否（事先用偏好数据训好并冻结） |
| 价值模型（Critic / Value Model） | 预测从当前状态出发还能拿到的期望回报 | 是（与策略同步更新） |
| 参考模型（Reference Model） | 冻结的 SFT 模型副本，为 KL 正则提供对照的 token 概率 | 否 |

### 2.1 先有一个会写的 SFT 模型

SFT 阶段用普通的下一 token 损失，在「提示 + 人类回答」上微调预训练模型。后面的强化学习从这个会写、也大致会按指令写的模型出发。起点太弱时，后面无论奖励多准，采样都很难碰到值得加强的回答。

### 2.2 用排序训练奖励模型

InstructGPT 每次给标注员看 $$K=4$$ 到 $$K=9$$ 份回答，请他们排出顺序。一次排出 $$K$$ 份，就能拆出 $$\binom{K}{2}$$ 个胜负对。奖励模型本身仍是语言模型，只是把输出层换成一个标量头：读入提示和一份回答，吐出一个分数。InstructGPT 报告里，这个奖励模型用的是 6B 参数。

成对损失可以写成：

```python
def pairwise_reward_loss(score_win, score_lose):
    gap = score_win - score_lose
    return -torch.nn.functional.logsigmoid(gap).mean()
```

`gap` 是胜者分数减败者分数。差距已经很大且方向正确时，`logsigmoid` 接近 0，损失很小。方向反了，损失变大，梯度会把胜者往上推、败者往下压。

![从多份回答、人工排序到奖励模型打分](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-3.jpg)

*图 3：SFT 模型先对同一提示写出多份回答；人排出顺序后拆成胜负对；奖励模型给每份回答一个标量分，再用成对损失把胜者推到败者上面。训完后这个网络冻结，供下一阶段当奖励用。图源：Gaurav。*

### 2.3 用 PPO 更新策略

有了会写的策略和会打分的奖励模型，就可以进入强化学习。一种常见的 PPO 损失示意如下：

```python
def ppo_step_loss(logp, logp_rollout, adv, value, ret, mask, clip_eps=0.2):
    ratio = (logp - logp_rollout).exp()
    unclipped = ratio * adv.detach()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv.detach()
    policy_term = torch.minimum(unclipped, clipped)
    value_term = (value - ret).pow(2)
    token_loss = (-policy_term + 0.5 * value_term) * mask
    return token_loss.sum() / mask.sum()
```

按计算顺序看，这几项分别在做什么：

1. `logp_rollout` 是采样当时每个 token 的对数概率，`logp` 是当前训练权重下同一个 token 的对数概率。
2. `ratio` 衡量这个 token 的概率相对采样时变了多少。同一批数据的第一次更新里，它等于 1。采样引擎吐出的一大批回答，通常会再切成小批次反复训练，后面几步面对的就是已经过时的采样策略。
3. 奖励模型一般在整段回答结束时给一个标量分。每个 token 的即时奖励还会叠加一项 KL 惩罚 $$-\beta \log\big(\pi_\theta(a_t \mid s_t) / \pi_{\mathrm{SFT}}(a_t \mid s_t)\big)$$（即从奖励中减去 $$\beta \log(\pi_\theta / \pi_{\mathrm{SFT}})$$），限制策略离原来的 SFT 模型太远。这些逐 token 奖励在进入 PPO 更新之前就算好。
4. Critic 在每个 token 之后预测最终回报，也就是当前状态下的期望回报。GAE 把实际奖励和这些预测收成每个 token 一个优势，回答的是：走出这个 token 之后，局势比 Critic 原先估计的更好还是更差。回报目标 `ret` 通常取 `adv + value_old`，用来训练 Critic。
5. `clamp` 和 `minimum` 一起构成单向封顶裁剪，常见取 `clip_eps = 0.2`。某个 token 的概率一旦朝优势希望推动的方向移动超过 20%（`adv > 0` 时 `ratio > 1.2`，或 `adv < 0` 时 `ratio < 0.8`），策略项梯度就截断为 0；反方向偏离时仍保留梯度。这样在同一批数据上多走几步，更新幅度仍被按住。
6. 然后在这个损失上做若干步梯度更新，再回到采样阶段。

![一次 PPO 更新要同时用到的四个网络](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-4.jpg)

*图 4：策略写出回答并记下采样对数概率；奖励模型给整段回答打分；参考模型提供逐 token KL；Critic 给出价值预测，GAE 再把它收成优势。更新时，概率比一旦越出裁剪区间，对应方向的梯度就停住。图源：Gaurav。*

### 2.4 这套系统为什么难放大

RLHF 有效，零件也多。奖励模型依赖人类偏好数据；Critic 和参考模型额外占用显存和算力。更麻烦的是，奖励模型只是偏好的近似。策略一旦学会抬高预测分数、回答质量却没有一起变好，就出现 reward hacking。KL 正则能减轻这件事，但不能把它从系统里拿掉。

下一问因此变得很自然：排序数据已经在手里了，能不能跳过奖励模型和 Critic，直接用这些对子更新策略？

---

## 三、DPO（2023）

PPO 式 RLHF 要单独训练奖励模型，要维护 Critic，还要在线采样再优化。偏好对本身已经记录了「哪份更好」。[DPO](https://arxiv.org/abs/2305.18290)（Direct Preference Optimization，2023）走的就是这条捷径。

先记一个直观说法：给定同一提示下的一份胜者回答和一份败者回答，训练目标是让当前模型相对原来的 SFT 模型，更偏向胜者、更远离败者。

数学上，DPO 把带 KL 约束的奖励最大化，改写成一个监督式的偏好损失，从而不再需要奖励模型和 Critic。带约束的目标是：

$$
\max_{\pi_\theta}\ \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\big] - \beta\, D_{\mathrm{KL}}\big(\pi_\theta(\cdot \mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot \mid x)\big)
$$

这个带 KL 约束的优化问题对最优策略有解析解。代回偏好模型后，得到 DPO 损失：

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
$$

其中 $$\mathcal{D}$$ 是离线偏好数据集，$$y_w$$ 是胜者，$$y_l$$ 是败者。推导见原论文第 4 节。

把它和上一节的奖励模型损失放在一起看，形状很像：两者都在拉大胜者和败者的分数差。差别在分数怎么来。DPO 不再另训一个打分网络，而是用策略相对冻结参考模型的整段回答对数概率差，当作这份回答的隐含奖励。

```python
def preference_pair_loss(logp_win, logp_lose, ref_win, ref_lose, beta=1.0):
    implied_win = logp_win - ref_win
    implied_lose = logp_lose - ref_lose
    return -torch.nn.functional.logsigmoid(beta * (implied_win - implied_lose)).mean()
```

- `logp_win`、`logp_lose`：当前策略给胜者和败者整段回答的对数概率（回答中各 token 对数概率之和）。
- `ref_win`、`ref_lose`：冻结参考模型给出的同样两个序列对数概率。
- `logp_win - ref_win`：策略比参考模型更愿意写出胜者的程度，也就是胜者的隐含奖励（乘上 $$\beta$$ 后）。

偏好数据里两份回答都已经写好，所以只要对策略和参考模型各做前向，不必再采样新回答。

![RLHF 与 DPO 并排，以及一对回答的数值例子](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-5.jpg)

*图 5：左边 RLHF 要训练多个网络并在线生成；右边 DPO 只训练策略，用偏好对和冻结参考模型直接算分类损失。下半部分用一对具体对数概率，展示隐含奖励差怎样进入损失。图源：Gaurav。*

离线 DPO 有一个结构性限制：策略每更新一步都在变，偏好数据却停在采集当时。训练过程中，模型没法就自己新写出来的回答再要一次反馈。[Llama 3](https://arxiv.org/abs/2407.21783)（2024）用多轮办法缓解了一部分：每轮用当时最好的检查点采集新偏好，再做 SFT 和 DPO；同时还保留奖励模型，用拒绝采样给 SFT 挑高质量回答。论文写明，他们也试过 PPO 这类在线算法，但在大规模模型上，DPO 所需计算更少，指令跟随类基准上的表现也更好。

数学和代码把限制又往前推了一步。同一道题可以有许多写法，关键往往是最终对不对，而且对错常常能用程序检查。这时更直接的问题是：能不能把检查结果本身当作奖励，让策略自己去试、自己去改？

---

## 四、可验证奖励与 GRPO（2024–25）

2024 年前后，在线强化学习后训练被两件事明显简化。一件是 RLVR，奖励改由程序判定。一件是 GRPO，优势改由同一提示下的一组回答来估计。

### 4.1 可验证奖励：RLVR

数学题可以对最终答案，代码题可以跑测试。这类任务上，正确与否不必再等人来排序，有时也根本等不到足够的人工偏好。把检查结果直接当作强化学习的奖励，就可以拿掉为这些任务单独训练的奖励模型。

[Tülu 3](https://arxiv.org/abs/2411.15124)（Lambert 等，AI2，2024 年 11 月）把这类做法正式称作 RLVR（Reinforcement Learning with Verifiable Rewards）。他们当时用的策略优化算法仍是 PPO。奖励从哪来，和拿到奖励后怎么更新，是两件可以拆开的事。

### 4.2 组相对优势：GRPO

PPO 的一项主要开销，是再养一个和策略差不多大的 Critic，用来估计从任意状态出发的期望回报。换一个算法：同一道编程题采样 $$N=8$$ 份解答，只有两份通过全部测试。若奖励是 0/1，这组平均分就是 0.25。这个平均数已经是「当前策略在这道题上能拿多少分」的一次蒙特卡洛估计。[GRPO](https://arxiv.org/abs/2402.03300)（DeepSeek）把它当作基线来算优势，从而去掉单独的 Critic。

差不多同一时期，[Ahmadian 等（Cohere，2024）](https://arxiv.org/abs/2402.14740) 在 RLHF 里用了 REINFORCE leave-one-out（RLOO）。GRPO 的基线是全部 $$G$$ 份回答的平均奖励；RLOO 在给某一份算优势时，只用其余 $$G-1$$ 份的平均奖励。

还要分开两件常被绑在一起说的事。[DeepSeekMath](https://arxiv.org/abs/2402.03300) 提出 GRPO 时，打分用的仍是训练出来的奖励模型，组大小取 64。真正把 GRPO 和规则奖励大规模绑在一起、并展示推理能力可以被强化学习激出来的，是后来的 [DeepSeek-R1-Zero](https://arxiv.org/abs/2501.12948)。R1-Zero 的训练细节里，每道题采样 16 份输出。

GRPO 的计算可以按下面几步走。对每个提示 $$x$$，从采样策略取出一组 $$G$$ 份回答，分别打分，得到 $$\{r_1, r_2, \ldots, r_G\}$$。第 $$i$$ 份回答的优势，是它的奖励在组内做标准化：

$$
A_i = \frac{r_i - \operatorname{mean}(r_1, \ldots, r_G)}{\operatorname{std}(r_1, \ldots, r_G) + \varepsilon}
$$

结果监督的 GRPO 里，同一份回答中的每个生成 token 共用这一个优势。

看一个具体算术题。提示是 $$17 \times 24$$，策略写出四份回答，其中两份得到 408。判定器给出的奖励是 $$[1, 0, 1, 0]$$。组均值是 0.5。按样本标准差（`ddof=1`）计算，四个数的标准差约为 0.577，优势约为（图 6 四舍五入记作 0.58 与 $$\pm 0.87$$）：

$$
A \approx [+0.866,\ -0.866,\ +0.866,\ -0.866]
$$

![同一提示下四份回答如何变成组内优势](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-6.jpg)

*图 6：没有 Critic 时，同一提示下的其他回答充当基线。答对的两份得到正优势，答错的两份得到负优势；一份回答里的每个 token 都乘上这同一个优势。图源：Gaurav。*

示意损失可以写成：

```python
def group_relative_loss(logp, logp_rollout, rewards, mask, clip_eps=0.2):
    # logp, logp_rollout, mask: [B, G, T]; rewards: [B, G]
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    scale = rewards.std(dim=1, keepdim=True) + 1e-6
    adv = (centered / scale).detach().unsqueeze(-1)  # 广播到该回答的每个 token
    ratio = (logp - logp_rollout).exp()
    surrogate = torch.minimum(
        ratio * adv,
        ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv,
    ) * mask
    per_reply = surrogate.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
    return -per_reply.mean()
```

- `rewards` 的形状是 `[B, G]`，`B` 是提示条数，`G` 是每条提示采样的回答数。
- 优势先在组内标准化，再广播到该回答的每个 token。
- 概率比、裁剪和取最小，与 PPO 相同。
- 先在一份回答内部按有效 token 平均，再对回答取平均。

原版 GRPO 目标里还有一项相对参考策略的 KL。上面的示意代码为了看清组内优势，先把它拿掉了。

GRPO 省下的是 Critic 的显存和计算。账单转到了采样侧：同一提示必须写出多份回答。它也有明显的空转。一组回答如果全部答对，或全部答错，组内优势全是 0，这组采样对策略梯度没有贡献。模型越强，全对的题越多，有效批次就越容易被稀释。

---

## 五、2025 年的修补

推理模型的强化学习规模上去之后，GRPO 的几处限制变得具体起来。有的影响训练是否稳定，有的影响还能不能探索，有的影响已经采样出来的轨迹有没有被用上。2025 年相当一部分工作，是在补这些洞。

![GRPO 损失里四处常见问题和对应修补](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-7.jpg)

*图 7：原版 GRPO 损失里的四处问题——① 对称裁剪会让低概率探索 token 过早失去梯度；② 全对或全错的组优势为 0，教不会新东西；③ 除以单条回答长度会稀释长错误回答中每个 token 的惩罚；④ 除以组内标准差会放大一边倒组的更新权重。图源：Gaurav。*

### 5.1 动态采样

上一节已经看到：同一提示下所有回答拿到相同奖励时，优势全为 0（图 7 中的 ②）。训练越往后，越多提示对当前模型变得过于容易，有效批次随之变小。[DAPO](https://arxiv.org/abs/2503.14476)（Decoupled Clip and Dynamic sAmpling Policy Optimization）用动态采样处理这件事：先多采一些提示，丢掉正确率为 0% 或 100% 的组，再继续采样，直到凑满一批仍能分出对错的组。

生成开销并不会因此消失，因为要知道一组有没有信息，仍得把轨迹写完并打分。DAPO 在 Qwen2.5-32B 底座上的累加消融里，前面几项改完之后，AIME 2024 的 `avg@32` 是 42；再加上动态采样，到了 50。这个 50 也是论文摘要里报告的最终成绩。消融按固定顺序叠加，42 到 50 这一步对应的是动态采样接在已有改动之后的增量。

### 5.2 熵坍缩与探索

训练往前走，策略熵可能掉得太快。某个状态下，策略熵定义为：

$$
H\big(\pi_\theta(\cdot \mid s_t)\big) = -\sum_{a \in \mathcal{V}} \pi_\theta(a \mid s_t)\log \pi_\theta(a \mid s_t)
$$

$$\mathcal{V}$$ 是词表。熵下降，说明分布越来越尖。模型更容易反复采到相似的推理路径，另一些解法就更难被试到。

DAPO 指出，从 PPO 继承来的对称裁剪是原因之一（图 7 中的 ①）：

```python
ratio = (logp - logp_rollout).exp()
surrogate = torch.minimum(
    ratio * adv,
    ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv,
)
```

正优势时，采样概率只有 `0.01` 的稀有 token 只要涨到 `0.012`，比率就已经顶到 `1.2` 的上界，随后梯度被裁成 0。DAPO 把上下界拆开（Clip-Higher），提高上侧裁剪阈值（论文取 $$\varepsilon_{\mathrm{low}}=0.2$$、$$\varepsilon_{\mathrm{high}}=0.28$$），给这类探索 token 留出更多上升空间。作者观察到，这样做有助于维持训练中的策略熵和生成多样性。下界仍保持原来的宽度，避免负优势方向把概率一次压得太狠。

### 5.3 CISPO

即便把上界抬高，PPO / GRPO 的裁剪仍有一个硬性质：正优势 token 的重要性比一旦越过上界，它对策略梯度的贡献就变成 0。[CISPO](https://arxiv.org/abs/2506.13585)（Clipped IS-weight Policy Optimization，MiniMax-M1，2025 年 6 月）换了一种裁法。它限制单个 token 对梯度的权重，同时让这个 token 继续参与学习。

先回到未裁剪的 PPO 代理目标 $$\rho_t A_t$$，其中 $$\rho_t$$ 是重要性采样比。把优势和采样概率当成常数，对策略参数求导，得到：

$$
\nabla_\theta (\rho_t A_t) = \rho_t A_t \, \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

重要性比在这里相当于给第一节里 REINFORCE 梯度加的一个权重。因此，同一策略梯度可以用两种写法计算：

```python
# 未裁剪的比率乘优势
loss = -(ratio * adv.detach())

# 等价的加权对数概率
loss = -(ratio.detach() * adv.detach() * logp)
```

CISPO 采用第二种写法，并把裁剪直接做在重要性权重上：

```python
ratio = (logp - logp_rollout).exp()
weight = ratio.detach().clamp(max=1 + eps_high)

loss = -(weight * adv.detach() * logp * mask).sum() / mask.sum()
```

反向传播时，重要性权重保持常数。即便权重已经被裁到上限，梯度仍能从 `logp` 流回策略。MiniMax-M1 在 Qwen2.5-32B 的对照实验里报告，CISPO 用大约一半的训练步数就能达到 DAPO 的水平。论文实现里主要调节上界，下界放得很宽。

### 5.4 归一化偏差与序列级比率

图 7 下半部分还标出了原版 GRPO 里另外两处归一化细节：

- **长度归一化偏差（③）。** 先在每条回答内部除以各自长度 `mask.sum(-1)`，会让长回答里单个 token 分摊到的权重更小：答对时偏爱短回答，答错时却会减轻长废话里每个 token 的惩罚，诱发错误推理越写越长。[Dr. GRPO](https://arxiv.org/abs/2503.20783) 改用固定常数做分母，DAPO 则改为按整个批次的有效 token 总数统一平均（token-level PG loss）。
- **标准差归一化偏差（④）。** 除以组内标准差时，8 条里只对 1 条（或对 7 条）这种极度一边倒的组，标准差很小，算出来的优势反而远大于对半开的题目，相当于给过难或过易的边界样本加了额外权重。Dr. GRPO 直接去掉除以标准差这一步，只减组均值；后文第七节的 Kimi K3 也沿用了只减组均值的基线。

此外，长序列和 MoE 模型训练里，逐 token 的重要性比率容易累积较大方差。Qwen 团队提出的 [GSPO](https://arxiv.org/abs/2507.18071)（Group Sequence Policy Optimization）把重要性比率和裁剪从 token 级改到经长度归一化的整段序列似然比上，与序列级的结果奖励对齐，提升了大规模长思维链与 MoE 强化学习的稳定性。

---

## 六、Agentic RL（2025–26）

第四节用测试套件检查模型一次性写完的代码。现在把仓库也交给它：让它自己跑测试、读失败信息、改文件，再跑一遍。

这就是 Agentic RL 的直观含义。模型通过一连串动作（常见是工具调用）与环境交互，再根据环境返回的观察决定下一步。这一整段交互构成一条轨迹。

![一条修代码轨迹里，哪些 token 进入损失](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-8.jpg)

*图 8：策略写出工具调用，沙箱返回观察；只有策略自己采样的 token 参与损失计算（`m = 1`），工具输出只作为只读上下文（`m = 0`）。轨迹可以在中途暂停、保存沙箱状态，下一轮再续跑。最后由隐藏测试给整条轨迹一个奖励。图源：Gaurav。*

### 6.1 带观察的采样

先看一个更小的例子。模型有六次机会，猜一个 0 到 31 之间的整数。每次猜测后，环境回答 `HIGHER`、`LOWER` 或 `FOUND`。一轮交互可以写成：

```python
guess = dist.sample()
obs = env.step(guess)          # HIGHER / LOWER / FOUND
context.extend([guess, obs])
saved_logp.append(dist.log_prob(guess))
```

`guess` 和 `obs` 都会进入上下文，但只保存 `guess` 的对数概率。观察会影响策略下一步怎么选；真正进入策略梯度的，是策略自己采样出来的动作。

第一节里，状态 $$s_t$$ 是原始提示加上已经生成的 token。到了 Agentic RL，状态还要加上环境返回的观察。第 $$t$$ 次交互开始时，可以写成：

$$
s_t = (x, a_1, o_1, \ldots, a_{t-1}, o_{t-1})
$$

$$a_t$$ 是策略采取的动作，$$o_t$$ 是对应观察。策略梯度的形式没有变。模型现在要学的是：调用哪个工具，何时调用，以及怎样用返回结果把任务做完。

### 6.2 把轨迹采样做大

[Kimi K2](https://arxiv.org/abs/2507.20534)（2025 年 7 月）为软件工程强化学习准备了可同时运行一万个以上沙箱的基础设施。[Kimi K3](https://arxiv.org/abs/2607.24653) 的训练和评估期间，累计创建了 51,219,741 个沙箱，覆盖 1,505,678 个镜像。规模上去之后，轨迹时长的方差会变成系统问题：一条特别慢的轨迹，就能拖住整批更新。

常见的两种拆法是：

- **异步训练。** [AReaL](https://arxiv.org/abs/2505.24298) 一类系统把采样和训练拆开，一部分轨迹还在生成时，策略已经可以更新。
- **部分 rollout。** Kimi K3 沿着 [Kimi k1.5](https://arxiv.org/abs/2501.12599) 的 partial rollout 往前做：未完成轨迹连同沙箱状态一起做检查点，后续迭代再恢复。报告给出的数字是，基于 Firecracker microVM，检查点和恢复延迟可低至 133 ms 和 49 ms。

两种做法有同一个后果：一条轨迹还没写完，策略可能已经变了。于是即便这批数据还没做第一次梯度更新，重要性比也可能已经不等于 1。

CISPO 的办法是给重要性权重封顶。[Kimi K2.5](https://arxiv.org/abs/2602.02276) 和 [SAO](https://arxiv.org/abs/2607.07508) 用的是双侧掩码：比率落到指定区间之外的 token，无论优势正负，都不贡献策略梯度。

```python
def masked_ratio_loss(logp, logp_rollout, adv, mask, lo, hi):
    ratio = (logp - logp_rollout).detach().exp()
    keep = (ratio >= lo) & (ratio <= hi)
    weight = torch.where(keep, ratio, torch.zeros_like(ratio))
    return -(weight * adv.detach() * logp * mask).sum() / mask.sum()
```

Kimi K2.5 还在每个 token 上加了一项对数比的平方惩罚。K3 把陈旧轨迹上的训练稳定性，归到这类逐 token 正则上。完整目标放到第七节再写。

### 6.3 一次奖励，怎样分回各步

图 8 里，两次编辑之后才得到一个奖励。问题随之出现：每次编辑该分到多少功劳？

![同一条轨迹上三种信用分配办法](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-9.jpg)

*图 9：轨迹级基线把同一个优势发给每一步，包括中间那次无效编辑；Critic 可以只压低变差的那一步；GiGPO 则把不同轨迹里落到同一状态的动作再组成一组。图中数字为示意。图源：Gaurav。*

1. **轨迹级优势。** Kimi K3 沿用 K2.5 的策略优化，优势取 $$A_i = R_i - \bar R$$。四条轨迹里若有两条成功，成功轨迹上的每个策略 token 都得到 $$+0.5$$，两次编辑一视同仁。Kimi k1.5 认为，中间某步走错，只要后面能收回来，仍可能是有用的探索。若改用基于价值的优势估计，这类中间失误就可能被单独扣分。
2. **把 Critic 请回来。** 组均值要等组内最慢的那条轨迹。异步训练里，等待期间策略还在更新，已经完成的轨迹会越来越旧。[SAO](https://arxiv.org/abs/2607.07508)（Single-Rollout Asynchronous Optimization，2026 年 7 月）用于 GLM-5.2 的训练：每条提示只采一条轨迹，用 Critic 估计期望回报，从而不再为了凑齐一组而继续等待。公式细节这里从略。
3. **步级优势。** [GiGPO](https://arxiv.org/abs/2505.10978) 把不同轨迹里从同一环境状态出发的动作放在一起比较，得到步级优势，再和轨迹级优势加在一起：

$$
A_{i,t} = A_i^{\mathrm{episode}} + \omega A_{i,t}^{\mathrm{step}}
$$

Kimi K3 即便面对上千次工具调用、累计上下文到百万 token 的任务，仍然保留了轨迹级的组基线。下一节看它怎样把这套选择放进完整后训练。

---

## 七、Kimi K3 怎样做后训练（2026）

先回到第六节的长尾问题。同一道编程题采样的八条轨迹里，七条已经结束，第八条还在跑。Kimi K3 的做法是：这一组继续等，训练器可以先用已经收齐的其他组更新策略；没写完的那条轨迹和它的沙箱状态先存下来，下一轮再续。

K3 报告把后训练写成三个阶段：SFT 冷启动，按领域和推理强度训练专家策略，再用多教师在线蒸馏把专家收成一个模型。

![Kimi K3 后训练的三个阶段](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-10.jpg)

*图 10：先用校验过的轨迹做 SFT；再在三个领域、三档推理强度上训练九个专家；最后让学生自己采样，按 token 向对应教师对齐。图源：Gaurav。*

### 7.1 监督微调

Moonshot 用上一代 Kimi 系列里的领域专用模型生成轨迹，再经过多轮校验和人工标注，拿这些轨迹微调预训练好的 K3。报告还写到，SFT 阶段已经开始做量化感知训练。

冷启动的意义，第四节已经出现过。一组 rollout 如果全部失败、奖励全相同，优势就是 0。SFT 至少要让模型在一部分题目上偶尔做对，后面的强化学习才有梯度可用。

### 7.2 九个专家策略

专家按三个领域来训，每个领域再按推理强度分成 `low`、`high`、`max` 三档，一共九个模型。

- **通用任务**：体验、视觉、推理、忠实性、搜索和知识工作。
- **通用 Agent**：长程助手任务、深度研究和成段写作。
- **编程 Agent**：软件工程、编程体验、GPU kernel 优化和网页开发。

为了把不同推理强度分开，训练时给每道题设 token 预算。冷启动模型先估一个初始预算 $$b_0(x)$$；轨迹实际消耗 $$T(y)$$ 一旦超过 $$\tau \cdot b_0(x)$$，任务奖励改成 $$-1$$。通用任务里，$$T(y)$$ 计思考 token；Agent 任务里，它计累计输出，工具参数也算进去。训练先用较大的 $$\tau$$ 得到 `max` 档，再逐步降低 $$\tau$$，得到 `high` 和 `low`。

奖励按任务类型来：

- **可验证任务。** GPU kernel 优化是一个具体例子。数值误差超过阈值，奖励为 0；性能达到专家实现，奖励为 0.5；再向硬件 roofline 靠近，奖励向 1 靠近。报告还专门做了作弊检测，惩罚 CUDA graph replay、缓存输入等刷分办法。
- **开放任务。** 代理式生成奖励模型先读结果，再写评分表，按表给每份候选打分并记录。组内奖励仍通过两两比较得到。为了避免靠写长来讨好裁判，输出超过冷启动长度的一定倍数时，这份回答在比较中直接判负。

策略优化沿用 [Kimi K2.5](https://arxiv.org/abs/2602.02276)。示意损失如下：

```python
def kimi_style_loss(logp, logp_old, rewards, mask, lo, hi, reg):
    # 组均值作基线，不做标准差归一化
    adv = (rewards - rewards.mean(dim=1, keepdim=True)).detach().unsqueeze(-1)
    log_ratio = logp - logp_old.detach()
    ratio = log_ratio.exp()
    inside = (ratio >= lo) & (ratio <= hi)
    policy_term = torch.where(inside, ratio * adv, torch.zeros_like(ratio))
    penalty = reg * log_ratio.square()
    token_loss = (penalty - policy_term) * mask
    return token_loss.sum() / mask.sum()
```

三项分别对应：

- **优势。** 基线是组均值，不再除以标准差。
- **裁剪。** 和 PPO 不同，这里没有在裁剪目标与未裁剪目标之间取最小。比率一旦落到区间外，策略项梯度为 0，与优势正负无关。第六节的双侧掩码就是这件事。
- **正则。** 对数比平方惩罚在区间外仍然提供梯度。它惩罚的是相对旧策略的偏移；第二节 RLHF 里的 KL，对照的是冻结的 SFT 模型。

K3 报告把陈旧 rollout 上的稳定训练，归到这项逐 token 正则。

### 7.3 多教师在线蒸馏（MOPD）

九个专家的能力，最后要收进同一个模型。所用方法是 Multi-Teacher On-Policy Distillation（MOPD），由小米 [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780) 提出。

学生模型自己采样轨迹。按当前领域 $$d$$ 和推理强度档位 $$e$$，从九个专家里选出对应教师 $$\pi_{\mathrm{teacher}}^{(d,e)}$$，计算逐 token 奖励。教师给学生采到的这个 token 更高概率，奖励为正；教师给得更低，奖励为负。K3 的写法是教师与学生的对数概率差，再截断到 $$[-R_{\max}, R_{\max}]$$：

$$
r_{\mathrm{opd}}(y_t \mid e, x, y_{<t}) = \mathrm{clip}\left(\mathrm{sg}\left(\log\frac{\pi_{\mathrm{teacher}}^{(d,e)}(y_t \mid x, y_{<t})}{\pi_\theta(y_t \mid e, x, y_{<t})}\right), -R_{\max}, R_{\max}\right)
$$

其中 $$\mathrm{sg}$$ 表示停梯度；专家教师本身对应单一档位 $$(d, e)$$，因此只以 $$(x, y_{<t})$$ 为条件，而统一学生 $$\pi_\theta$$ 额外以目标推理强度 $$e$$ 为条件。

```python
def mopd_token_reward(logp_teacher, logp_student, r_max=2.0):
    gap = (logp_teacher - logp_student).detach()
    return gap.clamp(-r_max, r_max)
```

![三个 token 上的教师—学生对数概率差](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261228-11.jpg)

*图 11：学生写出三个 token 后，逐位比较教师和学生的概率。教师更喜欢的 token 得到正奖励，双方接近则接近 0，教师明显不喜欢的 token 得到负奖励，极端差值会被截断。图源：Gaurav。*

每个 token 都有自己的奖励，第六节那种「整条轨迹一个分数、中间步骤怎么分」的问题，在这里不再以同样的形式出现。学生还通过 MOPD 学会按推理强度条件化：同一道编程题，这一次可以向 `low` 档编程教师学，下一次可以向 `max` 档教师学。九个专家的能力因此可以收进一个模型，推理时仍能调节思考强度。

---

## 八、2022 到 2026，到底变了什么

把五年里换过的配方收成一张表，三个问题会重新露出来：分数从哪来，优势相对谁来算，同一批样本怎样更新策略。

| 阶段 | 奖励从哪来 | 优势相对谁 | 训练时手里有什么 | 更新时怎样按住偏移 |
| --- | --- | --- | --- | --- |
| PPO 式 RLHF（2022） | 人类偏好训出的奖励模型 | Critic + GAE | 单条回答 | PPO 裁剪，外加相对 SFT 的 KL |
| DPO（2023） | 偏好标签本身 | 无单独优势估计 | 胜负成对的现成回答 | 相对参考模型的隐含奖励差 |
| GRPO（2024–25） | 奖励模型或程序判定 | 组均值，并常除以组内标准差 | 同一提示的多份回答 | PPO 式裁剪，原版还带参考 KL |
| 2025 年的变体 | 仍按任务选择打分器 | 组相对优势，归一化方式开始分化 | 同一提示的多份回答 | 非对称裁剪、裁剪重要性权重，或改序列级比率 |
| Agentic RL（2025–26） | 环境反馈、判定器或裁判模型 | 组相对、Critic，或步级优势 | 带工具调用的多轮轨迹 | 视算法而定，常要处理离策略修正 |
| Kimi K3 RL（2026） | 判定器、代理裁判、token 预算 | 只减组均值 | 同一提示的多条轨迹 | 双侧掩码，外加对数比平方惩罚 |
| Kimi K3 MOPD（2026） | 教师与学生的逐 token 对数概率 | 稠密的逐 token 蒸馏信号 | 学生自己采出的轨迹 | 截断后的教师—学生对数比奖励 |

这条线还可以继续列下去。过程奖励、搜索、多智能体、奖励模型本身的强化学习，原文也明确说没有写全。对第一次建立坐标系的读者，先抓住三件事就够用了：谁在打分，分数拿去和什么比，以及采样和训练一旦错开，这批数据还能否安全地多用几步。

---

## 参考资料

- Gaurav, [A Primer on RL Post-Training for LLMs](https://x.com/gauravisnotme/article/2135783379501240609)（2026-12-23）
- Williams, [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://link.springer.com/article/10.1007/BF00992696)（REINFORCE, 1992）
- Christiano et al., [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741)（2017）
- Stiennon et al., [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325)（2020）
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)（GAE, 2016）
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)（PPO, 2017）
- Ouyang et al., [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)（InstructGPT, 2022）
- Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)（DPO, 2023）
- Llama 3, [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（2024）
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300)（GRPO, 2024）
- Ahmadian et al., [Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback](https://arxiv.org/abs/2402.14740)（RLOO, 2024）
- Lambert et al., [Tülu 3](https://arxiv.org/abs/2411.15124)（RLVR, 2024）
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948)（2025）
- Kimi Team, [Kimi k1.5](https://arxiv.org/abs/2501.12599)（2025）
- Yu et al., [DAPO](https://arxiv.org/abs/2503.14476)（2025）
- Liu et al., [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783)（Dr. GRPO, 2025）
- MiniMax, [MiniMax-M1](https://arxiv.org/abs/2506.13585)（CISPO, 2025）
- Zheng et al., [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)（GSPO, 2025）
- Fu et al., [AReaL](https://arxiv.org/abs/2505.24298)（2025）
- Feng et al., [GiGPO](https://arxiv.org/abs/2505.10978)（2025）
- Kimi Team, [Kimi K2](https://arxiv.org/abs/2507.20534)（2025）
- Xiaomi MiMo, [MiMo-V2-Flash](https://arxiv.org/abs/2601.02780)（MOPD, 2026）
- Kimi Team, [Kimi K2.5](https://arxiv.org/abs/2602.02276)（2026）
- Hou et al., [SAO](https://arxiv.org/abs/2607.07508)（2026）
- Kimi Team, [Kimi K3](https://arxiv.org/abs/2607.24653)（2026）
- OpenAI, [Spinning Up: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)
