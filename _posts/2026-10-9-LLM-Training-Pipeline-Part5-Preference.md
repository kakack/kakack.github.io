---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（五）：从 RLHF 到 DPO，模型怎样学习人的偏好
date: 2026-10-9
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

有时让人写一份好答案挺难，让他从两份现成的回答里挑一份，倒是很容易。

比如让模型替你写封邮件，通知团队数据库迁移出了问题该怎么回滚。要求很简单，150 字以内，直接写行动项。一份开头是“各位同事，感谢大家近期为数据库迁移付出的努力……”，另一份第一句就交代谁在什么情况下发起回滚。值班的时候，我会选后面这份。

如果只把选中的邮件拿去做[监督微调](/LLM-Training-Pipeline-Part4-SFT/)，模型就多了一篇可以模仿的范文。可那封被淘汰的邮件也很有用。两封邮件假如只差那段寒暄，这次选择就给了我们一个相当具体的提示，用户更希望直接看到该做什么。

有了这些选择，就可以像 InstructGPT 那样，先训练一个替人打分的奖励模型，再让写邮件的模型反复尝试，尽量写出能得高分的回答。后来有了 DPO，这两封邮件可以直接拿来更新写邮件的模型。中间为什么能省掉一个打分器，要从人给的那个标签说起。

<!-- more -->

---

## 一、从两份回答中选出一份

### 1.1 人给的是次序，奖励模型给的是分数

假设有三份候选邮件。下面只列内容摘要，字数限制按原文判断，token 数用来算训练权重。

- A，118 个 token。直接列出三项回滚动作，写清了负责的角色、触发时间和回滚后的读写校验步骤。
- B，264 个 token。回滚和校验步骤都在，但多写了两段背景和感谢语，超过了 150 字。
- C，92 个 token。长度合适，也没有客套话，唯独漏了回滚后的主从一致性校验和业务告警确认。

如果直接给值班同事用，我会选 A。只剩 B 和 C 呢？邮件长一点还能读，漏了校验就可能误事，我会选 B。可要是通知渠道到了 150 字就把后面截掉，B 的校验步骤也发不出去了。

我们拿到的标注往往就这么简单。给定一个问题 $$x$$，标注者在两份回答里选了 $$y_w$$，另一份记为 $$y_l$$。要让模型给一封新邮件打分，一个办法是先假设每份回答都有一个分数 $$r$$，两份分数相差越多，人选中高分那份的概率就越大。Bradley–Terry 模型把这个概率写成

$$
P(y_w \succ y_l \mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)
$$

这里的 $$r$$ 是一个标量。训练 reward model（RM）就是对这个胜率做最大似然：

$$
\mathcal{L}_{\mathrm{RM}}(\phi) = -\mathbb{E}_{(x,y_w,y_l)}\Big[\log\sigma\big(r_\phi(x,y_w) - r_\phi(x,y_l)\big)\Big]
$$

损失里只有差。给同一个 prompt 下的所有回答加上只依赖 $$x$$ 的常数，胜率不变。单靠成对标签，确定不了每个问题的分数原点。[InstructGPT](https://arxiv.org/abs/2203.02155) 在 RL 前给奖励加偏置，让示范回答的平均分归零。全局平移能选一个方便的数值范围，却消不掉每道题各自的偏置。

实际存一对回答时，还要知道它们各自出自哪个版本的模型。比如把上面的 A 和 B 存成一条偏好记录，可以这样写。

```json
{
  "prompt_id": "chat-031877", "template_version": "v3.2",
  "chosen":   {"text_uri": "pref/031877-a.txt", "policy_version": "round4-sft", "n_tokens": 118},
  "rejected": {"text_uri": "pref/031877-b.txt", "policy_version": "round3-dpo", "n_tokens": 264},
  "strength": "better", "edited": false, "annotation_batch": "2026w31",
  "ref_logps": {"reference_version": "round4-sft", "chosen": -142.6, "rejected": -318.9}
}
```

`policy_version` 记在每条回答上，因为一对回答经常来自两个不同的模型；`n_tokens` 记掩码后实际参与计分的 token 数，供后文检查长度偏差和做归约换算；`ref_logps` 强绑定 `reference_version`，换了参考模型就必须失效。

收集这类数据时，最好随机交换左右顺序，把平局和分歧也留下。还可以试着把正文盖住，光凭长度猜哪份赢。要是猜得很准，奖励模型多半也找得到这条捷径。

### 1.2 一个标量放不进的东西

假设同一封邮件的三份回答各自得 2、1、0 分。按 Bradley–Terry 模型，A 对 B、B 对 C 的胜率都约为 73.1%，A 对 C 也只有 88.1%。即使前两场都照着分数高低选，第三场仍可能选到 C。

这里能传递的是胜率超过一半的关系。A 对 B、B 对 C 的胜率都超过一半，意味着 $$r_A \gt r_B \gt r_C$$，所以 A 对 C 的胜率也超过一半。一次比较出现冷门很正常。要是换了多批标注者，三组比较的多数意见仍稳定地呈现 A 胜 B、B 胜 C、C 胜 A 的循环，给每份回答各打一个标量分就无法同时拟合这三组胜率。回头看那封邮件，可以先按“150 字是不是硬限制”拆开标注者，再看各组还会不会出现循环。

同一条 prompt 有 $$K$$ 份回答时，可以用 Plackett–Luce 模型对整个排名建模，也可以拆成成对比较。两种做法都能共享同一组标量分数，优化的似然并不相同。[InstructGPT](https://arxiv.org/abs/2203.02155) 让标注者一次对 $$K=4\text{–}9$$ 条回答排序，拆成 $$\binom{K}{2}$$ 个比较对；因为同题拆出的比较对高度相关，他们把同一 prompt 的全部比较对打包进同一个 batch 元素里求平均损失，避免打散后在单题上过拟合。

### 1.3 奖励过优化，以及上线前怎样核对一份 RM

[Gao 等](https://arxiv.org/abs/2210.10760) 做了个很巧的实验。用一个更强的模型代替人给偏好标签，再训练一个较弱的代理奖励模型，专门让策略去优化它。沿着训练过程看，代理分一直在涨，回到最初的大模型打分，却会看到分数掉头。这个实验能反复问同一个“裁判”，代价是只测到了两个模型之间的偏差，真人是否也会给出同样的曲线，还要另测。

曲线背后叠着两件事：代理 RM 在分布外回答上的泛化误差，以及策略主动搜索代理 RM 局部漏洞的优化压力。增加标注数据能缓解前者，但只要 RM 是有限近似，后者就一直存在，KL 约束管的正是它。

![奖励模型过优化（Gao et al.）与 RM 上线前的三项核对](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261009-2.png)

*图 1：左边是代理奖励和实验中用作参照的奖励模型，右边是给自己的奖励模型做的交叉检查。*

因此 RM 训练集准确率绝不是上线门槛。核对一份标量 RM，我至少会并排看三件事：按 prompt 族切分的留出偏好准确率（防改写题泄漏）、外部基准，以及 RM 分数和回答长度的相关性。

[RewardBench 2](https://arxiv.org/abs/2506.01937) 的大部分问题来自先前未用过的 WildChat 提问。事实性、精确指令遵循、数学、安全和 Focus 都要从四条候选里选出一条，随机基线从二选一的 50% 降到 25%。第六项 Ties 单独计分。它既看正确回答是否都排在错误回答前面，又看正误之间的间隔能否大过正确回答内部的分差。把两个同样正确的回答强行拉得很开，也可能丢分。

论文报告新旧基准的均分相差约 20 个点。题和选项都变了，不能把这二十个点当作打分器自身的退步。他们还建议在 RLHF 里试试与策略同源的打分器。真要选型，我会把这一路和外部榜单上表现好的模型分别接到当前策略的输出上，抽一批分歧样本请人盲评。

### 1.4 让裁判把评分依据也写出来

前面那封回滚邮件要求 150 字以内、直接列行动项。字数可以数，写没写清谁在什么时候回滚，却得读懂句子。把后一个要求交给模型，有两种做法。

[DeepSeek-GRM](https://arxiv.org/abs/2504.02495) 先写适用于当前问题的评分原则，再写评价、给分。27B 模型贪婪解码时，[表 2](https://arxiv.org/pdf/2504.02495#page=8) 的四项均分是 69.9。[表 4](https://arxiv.org/pdf/2504.02495#page=9) 去掉生成原则这一步，均分降到 67.5。[表 3](https://arxiv.org/pdf/2504.02495#page=9) 则比较推理时多采几次的收益。随机采一次是 67.9，32 路投票是 71.0，再加 Meta-RM 筛选到 72.8。把 32 路比较放进在线训练之前，最好先量一下裁判每轮要写多少 token，整批策略得等多久。

[Rubrics as Rewards](https://arxiv.org/pdf/2507.17746#page=7) 把要求写成逐题的评分表。显式方法逐条判定再加权，连“避免某个错误”都写成正向标准，做到了才加分。隐式方法把评分表交给裁判整体打分。在 HealthBench 上，直接用量表打分训练得到 23.9%，给量表裁判参考答案是 31.7%，用人工评分表做隐式评分是 34.8%，由参考答案辅助合成评分表则是 35.9%。这几组实验改变的是给裁判的信息，值得和更换策略算法分开比较。

[Qwen3 §4.4](https://arxiv.org/abs/2505.09388) 按任务分流，能写规则的用规则，有参考答案的可由 Qwen2.5-72B-Instruct 对照判分，开放偏好另有奖励模型。[Kimi K3 §4.1.2](https://arxiv.org/abs/2607.24653) 让生成式裁判在组内两两比较，生成评分表、逐项评分并记分。还有一条直接影响胜负的长度限制。给定冷启动模型估出的基准长度 $$\ell_0$$ 和倍率 $$\sigma$$，超过 $$\sigma\ell_0$$ 的候选在比较中判负。这样的规则要单独报触发率，否则很难知道策略到底是在改进内容，还是在学着写短。

---

## 二、怎样让写邮件的模型用上这些分数

奖励模型学会给邮件打分以后，最简单的用法是让助手一口气写十封，挑分数最高的那封交给用户。代价也很明显，用户每要一封邮件，模型都得多写九封。

能不能把挑答案的成本挪到训练时？让模型自己写，奖励模型打分，再根据分数更新写邮件的模型。等到真正使用时，希望它第一封就能写得好。这就是这里要讲的基于人类反馈的强化学习（RLHF）。

### 2.1 目标与四模型分工

如果一味追求高分，模型很可能又找到诸如“越短越好”的捷径。常用的做法是保留一份微调后的参考模型，给策略偏离它的程度加一个 KL 惩罚。用 $$\beta$$ 控制惩罚强度，训练目标可以写成

$$
\max_{\pi}\ \mathbb{E}_{x\sim\mathcal{D}}\!\left[\mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)] - \beta\,\mathrm{KL}\big(\pi(\cdot\mid x)\,\Vert\,\pi_{\mathrm{ref}}(\cdot\mid x)\big)\right]
$$

注意这里的散度方向是反向 KL（$$\mathrm{KL}(\pi\,\Vert\,\pi_{\mathrm{ref}})$$），专门惩罚策略往参考模型概率极低的分布外区域漂移，和[中训篇](/LLM-Training-Pipeline-Part3-Midtraining/)用来审计能力遗忘的前向 KL 方向正好相反。

[InstructGPT](https://arxiv.org/abs/2203.02155) 把这件事拆成经典三步：先做 SFT，再训 RM，最后用 PPO 在线更新。跑 PPO 时，显存和逻辑上同时挂着四个角色：

![PPO 的四个模型与 DPO 的两个模型](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261009-1.png)

*图 2：同一批 PPO 轨迹提供策略更新和价值回归两种信号。标准离线 DPO 直接复用已有的偏好对，参考对数概率可以预先计算。*

这里最容易混的是旧策略 $$\pi_{\theta_{\mathrm{old}}}$$ 和冻结参考模型 $$\pi_{\mathrm{ref}}$$。$$\pi_{\theta_{\mathrm{old}}}$$ 是这一批 rollout 生成时的当前策略快照，每个外层迭代都会刷新，管的是「这一步更新别迈太远」。$$\pi_{\mathrm{ref}}$$ 通常是 SFT 起点，全程冻住不动，管的是「整场训练别离底座太远」。

### 2.2 逐 token 奖励、GAE 与 PPO 裁剪

RM 只给整条回答一个标量分数，PPO 却要为每个位置 $$t$$ 算优势，中间经过三步。

第一步，把 KL 惩罚折进逐 token 奖励，RM 分数只在最后一个 token $$T$$ 上加上（符号与[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)对齐）：

$$
r_t = -\beta\,\log\frac{\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{\lt t})}{\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})} + \mathbf{1}[t=T]\;r_\phi(x,y)
$$

这一项是采样阶段算好的标量数值，不带梯度。

第二步，定义前缀状态 $$s_t = (x, y_{\lt t})$$、终止状态价值 $$V_\psi(s_{T+1}) = 0$$（LLM RLHF 里折扣因子通常取 $$\gamma = 1.0$$），用 Critic 估计的前缀价值 $$V_\psi(s_t)$$ 和 GAE 计算逐 token 优势：

$$
\delta_t = r_t + \gamma V_\psi(s_{t+1}) - V_\psi(s_t), \qquad \hat{A}_t = \sum_{l\ge 0}(\gamma\lambda)^{l}\,\delta_{t+l}
$$

拿一条 3 步轨迹直接算。逐位置奖励为 $$(0,0,1)$$，令 $$V_\psi\equiv 0$$、$$\gamma=\lambda=1$$，三步的残差就是 0、0、1。从任意一步往后加，得到的优势都是 1。没有价值网络，第一个 token 也能分到最后的奖励。

那还要 Critic 做什么？在同策略采样、轨迹完整且不裁剪的情况下，取 $$\gamma=\lambda=1$$，残差求和后只剩下回报减去当前前缀的价值估计。给定前缀，这个基线与接下来采哪个 token 无关，乘上对数概率梯度后期望为零。估得好可以降方差，估得差也可能把方差抬高。等到 [GAE](https://arxiv.org/pdf/1506.02438#page=6) 取 $$\lambda\lt 1$$，中途的价值估计不再完全抵消，自举误差就可能带来偏差。InstructGPT 用 RM 权重初始化了 Critic。

第三步，记当前策略相对本批采样旧策略的概率比 $$\rho_t(\theta) = \pi_\theta(y_t\mid x,y_{\lt t}) / \pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{\lt t})$$，代入 [PPO 裁剪目标](https://arxiv.org/abs/1707.06347)：

$$
\mathcal{J}_{\mathrm{PPO}}(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t\hat{A}_t,\ \mathrm{clip}(\rho_t,1-\varepsilon,1+\varepsilon)\hat{A}_t\big)\Big]
$$

Critic 另用以回报为目标的价值损失更新。InstructGPT 还发现，只跑 PPO 会让模型在通用 NLP 评测上退步，于是在梯度里混回了一部分预训练交叉熵，叫 PPO-ptx。后面 Llama 3 在 DPO 里加的那项 NLL，起的是同样的稳态锚点作用。

![PPO-RLHF 的计算链：逐 token 奖励、GAE 与裁剪目标](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261009-4.png)

*图 3：一条回答怎样变成一步更新。KL 折进奖励后是不带梯度的标量；终局 RM 分数不靠 Critic 也能传回早期位置，Critic 与 GAE 用于减基线降方差；PPO 裁剪比值以采样旧策略 $$\pi_{\theta_{\mathrm{old}}}$$ 为分母。*

### 2.3 奖励涨了，盲评没动

假如同一周里 RM 分数一直涨、回答越写越长、真人盲评却没动，我会先翻三条曲线。

第一条是原始分和处理后的分。先按题型看分位数，再看裁剪或白化后的奖励和 KL 项各自占了多少。要是正好换了一批低方差问题，除以一个很小的标准差，原本微小的差别也会被放大。

第二条是价值预测和实际回报。按长度分段看误差。如果初始价值头没校准，可以对比先冻住策略做一段价值回归，和两边一起更新的效果。

第三条是相对参考策略的 KL。[Ziegler 等](https://arxiv.org/abs/1909.08593) 按实测 KL 和目标的差距动态调惩罚。回答明显变长时，先确认控制器读进去的是整条序列的总和，还是每 token 平均。

工程上，四个角色可以共享部分底座、分时驻留或者卸载到 CPU，但省下来的显存得和权重搬运时间一起算。要是大部分卡都在干等最后几条长回答，先把一轮拆成生成、判分、同步和反向四段计时，再判断少放一个模型到底能省多少。

### 2.4 不训练 Critic，怎样估计一份回答的好坏

如果整条回答只拿到一个分数，还有必要在每个 token 上都估一次价值吗？

对只有终局奖励的任务，完全可以把 prompt 当作上下文，把整条回答当作一次动作。[Ahmadian 等（2024）§2.3](https://arxiv.org/pdf/2402.14740#page=6) 就把 RLOO（REINFORCE Leave-One-Out）搬进了这类 RLHF 场景。对同一条 prompt $$x$$ 在线独立采样 $$k$$ 条回答 $$\{y^{(1)},\dots,y^{(k)}\}$$，给其中一条算优势时，直接拿其余 $$k-1$$ 条回答的平均奖励当基线：

$$
\widehat g_{\mathrm{RLOO}} = \frac{1}{k}\sum_{i=1}^{k}\left(R(y^{(i)}, x) - \frac{1}{k-1}\sum_{j\ne i} R(y^{(j)}, x)\right)\nabla_\theta \log\pi_\theta(y^{(i)}\mid x)
$$

同题独立采 $$k\ge2$$ 条，先把分数当作固定回报。给定其他回答，第 $$i$$ 条的基线就成了常数。它乘上 $$\nabla\log\pi_\theta$$ 再对本条采样取期望，结果为零，所以减掉基线不改变这个同策略估计的期望。若分数来自组内两两对战，别人的分数也会依赖本条，不能直接搬用这个证明。

比如奖励为 $$(1,0,0)$$，留一优势是 $$(1,-0.5,-0.5)$$。换成减全组均值，得到 $$(2/3,-1/3,-1/3)$$。两者只差 $$k/(k-1)$$。再除以组内标准差，各组之间的相对权重才会进一步改变。[GRPO 的分母](/LLM-Training-Pipeline-Part6-RLVR/)就从这里开始影响训练。[ReMax](https://arxiv.org/abs/2310.10505) 用贪婪解码的得分作基线，[REINFORCE++](https://arxiv.org/abs/2501.03262) 则把优势归一化移到了更大的批次。

---

## 三、DPO 为什么能直接用一对回答更新策略

仔细看刚才的流程，会发现人手里那对现成的邮件只在训练奖励模型时用了一次。后面策略要学着写邮件，还得重新生成，等打分，再更新。大模型生成一批长回答很慢，训练时又要同时照顾好几份模型。

DPO 从另一个方向问了这个问题。假设我们已经知道一份策略在上面的目标下最优，能不能反过来，从它写出 A 和 B 的概率，推断出奖励模型会更喜欢哪一封？

### 3.1 从 KL 约束目标到 DPO 的三步推导

从第 2.1 节的目标出发，先看看最优策略和奖励之间的关系。[Rafailov 等人](https://arxiv.org/abs/2305.18290) 的推导里，有一步对后面特别有用，同一个问题下，奖励中有一项对所有回答都相同。

定义归一化常数 $$Z(x) = \sum_y \pi_{\mathrm{ref}}(y\mid x)\exp\!\big(r(x,y)/\beta\big)$$ 与诱导分布 $$\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\!\big(r(x,y)/\beta\big)$$，则原目标等价于：

$$
\begin{aligned}
\mathbb{E}_{y\sim\pi}\big[r(x,y)\big] - \beta\,\mathrm{KL}\big(\pi\,\Vert\,\pi_{\mathrm{ref}}\big)
&= -\beta\,\mathbb{E}_{y\sim\pi}\!\left[\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)}\right] \\
&= -\beta\,\mathrm{KL}\big(\pi(\cdot\mid x)\,\Vert\,\pi^*(\cdot\mid x)\big) + \beta\log Z(x)
\end{aligned}
$$

假设 $$\beta\gt0$$，归一化常数有限，并允许在参考策略的支撑集上自由选择分布。右边的 KL 在 $$\pi=\pi^*$$ 时取最小值零。反解奖励函数，得到

$$
r(x,y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta\log Z(x)
$$

$$Z(x)$$ 要对整个回答空间求和，无法直接计算，但它只依赖 $$x$$。把上式代入 Bradley-Terry 胜率模型，两条回答相减时 $$\beta\log Z(x)$$ 恰好消掉。将 $$\pi^*$$ 替换为参数化策略 $$\pi_\theta$$ 并做最大似然，即得 DPO 损失：

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x,y_w,y_l)}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
$$

成对偏好就这样变成了一个二分类损失：不用单独训 RM，不用挂 Critic，也不用在训练循环里同步 rollout，冻结 Reference 的对数概率甚至可以提前算好存盘。不过这套推导踩在两个前提上：人类偏好服从 Bradley-Terry，而且参数化策略族真能表达出 $$\pi^*$$。系数 $$\beta$$ 在 PPO 里管的是 KL 惩罚权重，到这里变成了逻辑分类的缩放系数，背后还是同一个量。

### 3.2 梯度自带权重，以及为什么 chosen 的概率会不升反降

记隐式奖励 $$\hat{r}_\theta(x,y) = \beta\log\big(\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)\big)$$，对 $$\theta$$ 求导：

$$
\nabla_\theta\mathcal{L}_{\mathrm{DPO}} = -\beta\,\mathbb{E}\Big[\sigma\big(\hat{r}_\theta(x,y_l)-\hat{r}_\theta(x,y_w)\big)\,\big(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\big)\Big]
$$

括号里做的是「抬高 chosen、压低 rejected」，前面的 sigmoid 充当自适应权重：排反得越离谱，权重越接近 1；拉开得越远，权重越接近 0。刚开训时 $$\pi_\theta = \pi_{\mathrm{ref}}$$，两项隐式奖励都是 0，每对权重正好是 0.5；等相对差 $$\beta\Delta$$ 拉到 1，权重降到 0.27；拉到 3 时，只剩 0.05。

标准 DPO 只约束差值。为什么连被选中的回答也可能降概率？把两条回答在当前参数上的对数概率梯度记作 $$g_w,g_l$$。用单对样本做一次足够小的普通梯度下降，令 $$c$$ 包含正的学习率、$$\beta$$ 和 sigmoid 权重。

$$
\Delta\log\pi_\theta(y_w\mid x)\ \approx\ c\left(\lVert g_w\rVert^2-g_w^\top g_l\right).
$$

取一维的 $$g_w=1,g_l=2$$，更新后两条对数概率分别约少 $$c$$ 和 $$2c$$，相对差反而多了 $$c$$。两条回答完全相同的开头在求和相减时直接抵消。分叉以后，即使又写出相同的词，条件前缀也不同。[DPOP](https://arxiv.org/abs/2402.13228) 关注的正是只改几个词的偏好对。两条序列都降概率时，概率质量会转给别的序列，究竟转给谁，要看生成样本。

[Llama 3 §4.1.4](https://arxiv.org/pdf/2407.21783#page=16) 在偏好损失外加上 chosen 序列的 NLL，系数为 0.2。[DPOP](https://arxiv.org/abs/2402.13228) 则在胜负 logit 里减去一项惩罚，只有 chosen 的似然低于参考模型时才启动。

如果所有人都选 A，训练到什么时候算够？[Azar 等的两候选例子（§5.3.1）](https://arxiv.org/pdf/2310.12036#page=7)里，参考策略均匀，A 对 B 的真实胜率恰好为 1。记 $$h$$ 为策略相对参考模型的对数胜算差。对任意固定的 $$\beta \gt 0$$，只要 $$h$$ 还是有限值，继续增大它就能降低这对样本的 DPO 损失。可要是 A 的真实胜率只有 99%，最优值就回到有限的 $$h=\log(99)/\beta$$。有限样本里没见过 B 赢，和 B 真的没有胜算，训练时很容易混在一起。

IPO（Identity Preference Optimization）干脆给这个差值设了一个有限目标。原论文式 (17) 取未按长度归一化的序列对数比之差 $$h_\pi(y_w, y_l) = \log\frac{\pi_\theta(y_w\mid x)\pi_{\mathrm{ref}}(y_l\mid x)}{\pi_\theta(y_l\mid x)\pi_{\mathrm{ref}}(y_w\mid x)}$$，用 $$\tau$$ 控制正则强度：

$$
\mathcal{L}_{\mathrm{IPO}}(\theta) = \mathbb{E}_{(x,y_w,y_l)}\!\left[\left(h_\pi(y_w, y_l) - \frac{1}{2\tau}\right)^{2}\right]
$$

单看这一对，差值达到 $$\frac{1}{2\tau}$$，损失立刻归零，继续往外推反而受罚。不过落地时有个坑一定要留心：原论文的 IPO 没有除以回答长度，主流框架 TRL 却主动加了长度平均。要是两封邮件长短不同，先求平均再相减和先相减再除，能差多少？4.1 节我们对着源码算一遍。

### 3.3 旧回答还管用吗

数据还会过期。策略很快学会区分“有无铺垫”，之后最常犯的错变成“漏写责任人”。如果训练集里压根没有两份都很简洁、只在责任人上有区别的邮件，继续压低训练损失也补不上这条反馈。

[Llama 3](https://arxiv.org/abs/2407.21783) 分轮采集新偏好。[OAIF](https://arxiv.org/abs/2402.04792) 走得更近，每次更新时让当前策略采一对回答，当场比较。[Online IPO 与 IPO-MD](https://arxiv.org/abs/2403.08635) 研究采样策略如何改变偏好博弈的解。[XPO](https://arxiv.org/abs/2405.21046) 则给探索额外的激励。选择时先量人工标注或模型裁判能多快给出新鲜比较。

### 3.4 DPO 的几种改法

把常见变体按「相对标准 DPO 改了哪一块」排在同一张表里：

<div style="overflow-x:auto" markdown="1">

| 方法 | 数据形态 | Reference | 改的是哪一项 | 主要代价与边界 |
|---|---|---|---|---|
| DPO | 成对 | 需要（可预计算） | 基准形式 | 只约束差值；序列对数概率为求和，天然耦合长度 |
| IPO（论文原式） | 成对 | 需要 | logistic 换成平方损失，对数比设有限目标 $$\frac{1}{2\tau}$$ | 正则 $$\tau$$ 需重定；注意框架实现是否额外做了长度平均 |
| KTO | 非配对好/坏标签 | 需要 | 放弃成对形式，按前景理论对得失不对称加权 | 需平衡好/坏样本比例与不对称权重 $$\lambda_D, \lambda_U$$ |
| ORPO | 成对 | 不需要 | SFT 交叉熵叠加 odds ratio 偏好项，单阶段完成 | 无 Reference 约束，防漂移主要靠 NLL 项 |
| SimPO | 成对 | 不需要 | 长度平均对数概率作隐式奖励，加目标间隔 $$\gamma$$ | 无 Reference 锚点；间隔 $$\gamma$$ 与 $$\beta$$ 敏感 |
| 长度归一化 DPO（Tülu 3） | 成对 | 需要 | Policy 与 Reference 的序列对数概率各除以回答长度 | 不等长时不能沿用原推导，需重调 $$\beta$$ |

</div>

[KTO](https://arxiv.org/abs/2402.01306) 借用前景理论的损失厌恶，直接消化线上点赞/点踩这类单条二元信号，不要求同题成对；[ORPO](https://arxiv.org/abs/2403.07691) 用 $$\mathrm{odds} = p/(1-p)$$ 把 SFT 与偏好对比揉成一步，省掉了参考模型。

[SimPO](https://arxiv.org/abs/2405.14734) 用每 token 平均对数概率构造隐式奖励，去掉 Reference，再引入目标间隔 $$\gamma$$。这是训练时选择的评分函数，逐词生成并不需要先算完一整条候选的平均似然。

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta) = -\mathbb{E}\!\left[\log\sigma\!\left(\frac{\beta}{\lvert y_w\rvert}\log\pi_\theta(y_w\mid x)-\frac{\beta}{\lvert y_l\rvert}\log\pi_\theta(y_l\mid x)-\gamma\right)\right]
$$

[Tülu 3 §5.4.1](https://arxiv.org/pdf/2411.15124#page=27) 保留了冻结 Reference，只吸纳了长度归一化这一处改动（表中称 `DPO-norm`）：

$$
\mathcal{L}_{\mathrm{LN\text{-}DPO}}(\theta) = -\mathbb{E}\!\left[\log\sigma\!\left(\frac{\beta}{\lvert y_w\rvert}\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\frac{\beta}{\lvert y_l\rvert}\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
$$

这里有一个细节。对数比里只依赖题目的常数，在两边各除以不同的长度后，剩下一个与 $$1/\lvert y_w\rvert-1/\lvert y_l\rvert$$ 成比例的项。原来从序列奖励差推出 DPO 的消去步骤就不再成立。一对回答都长 $$L$$ 时，这一对相当于把 $$\beta$$ 换成 $$\beta/L$$。各对的 $$L$$ 不同，就没法拿一个全局系数抵消。若连同一对的两条回答都不等长，差值甚至可能变号。

这也解释了我为什么会在 [Tülu 3 的表 18](https://arxiv.org/pdf/2411.15124#page=28) 上多停一会儿。相同的早期 SFT 模型，同一份 UltraFeedback，长度归一化 DPO 用 `5e-7` 的学习率、$$\beta=5$$、batch 32。训一个 epoch，均分从 **55.7 涨到 57.3**。训三个 epoch，反而掉到 **53.4**。

同表的标准 DPO 是 55.2，两组 SimPO 是 51.8 和 52.9，两组 PPO 是 54.5 和 55.5。看各自最好的结果，长度归一化 DPO 比 PPO 多了 1.8 分。可光是把训练轮数从一轮换成三轮，前者就相差 3.9 分。标准 DPO 那一行还用了三轮、$$\beta=0.1$$。要单看长度归一化的贡献，我会固定起点、batch 和学习率日程，给两种 DPO 分别调 $$\beta$$，再比较各自第一轮和第三轮的结果。

Tülu 3 最终配方（表 20）取 $$\beta=5$$，8B 和 70B 的学习率为 `5e-7` 和 `2e-7`，都训一轮。

---

## 四、代码里怎样计算一对回答的损失

公式里写个“回答长度”只占几个字符，到了代码里，前面的对话历史、角色标记和最后的结束符算不算在内，都会影响这个数。

### 4.1 TRL v0.19.1 里几种损失的实现

和[SFT 篇](/LLM-Training-Pipeline-Part4-SFT/)沿用同一个版本基线，我们直接看 TRL [`v0.19.1` `trl/trainer/dpo_trainer.py`](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py)。下面 7 行摘自 [`dpo_loss` L1012–L1038](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py#L1012-L1038)，对应默认 `reverse_kl`、非 `reference_free` 且 `loss_type == "sigmoid"` 的核心路径：

```python
logratios = chosen_logps - rejected_logps
ref_logratios = ref_chosen_logps - ref_rejected_logps
logits = logratios - ref_logratios                       # dpo_trainer.py L1012-L1020
losses = (
    -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
    - F.logsigmoid(-self.beta * logits) * self.label_smoothing
)                                                        # dpo_trainer.py L1034-L1038
```

这段源码里藏着两处很容易看漏的细节。

第一处是 `self.label_smoothing`，它实现的是保守 DPO（cDPO）。设为 0 就是标准 DPO；如果偏好标注有噪声（翻转概率记作 $$\epsilon \gt 0$$），把 `label_smoothing` 设成 $$\epsilon$$，损失就会按 $$(1-\epsilon)$$ 和 $$\epsilon$$ 混合正反两项，免得模型把噪声标签学得太满。还有一项容易漏掉：设了 `rpo_alpha` 以后，[`concatenated_forward` L1546–L1554](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py#L1546-L1554) 先单独算出被选中那份回答的交叉熵 `nll_loss`；到了 [`get_batch_loss_metrics` L1634–L1635](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py#L1634-L1635)，才把它乘上 `rpo_alpha` 加进偏好损失里，对应的正是 Pang 等人和 Llama 3 的 NLL 稳态项。

第二处是 TRL 的 IPO 实现，它相对 [Azar 等式 17](https://arxiv.org/abs/2310.12036) 改了两处。原论文定义的是未做长度归一化的序列对数比差 $$h_\pi$$，正则系数叫 $$\tau$$。但 TRL `v0.19.1` 先在 [`concatenated_forward` L1556–L1557](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py#L1556-L1557) 里把 `self.loss_type == "ipo"` 下的序列对数概率各自除以 completion 长度：`all_logps = all_logps / loss_mask.sum(-1)`（Policy 和 Reference 分别取均值）；再到 [`dpo_loss` L1059–L1061](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py#L1059-L1061) 里直接复用 `self.beta` 代替 $$\tau$$，写成 `losses = (logits - 1 / (2 * self.beta)) ** 2`。

这两处改动带来了两个直接后果。拿 TRL 跑 `loss_type="ipo"` 时，目标差值 $$\frac{1}{2\beta}$$ 约束的是每 token 平均对数比之差，照搬未归一化论文里的 $$\tau$$ 量级肯定对不上。更重要的是，**长度平均必须发生在求差平方之前**，顺序写反会直接算错，连平方前的相对差都可能翻号。拿一组不等长的数手算一遍（仓库脚本 [scripts/verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 里有对应验算）：假设 chosen 和 rejected 有效长度分别是 `2` 和 `4`，Policy 序列对数概率和是 `-3.0` 和 `-4.0`，Reference 是 `-2.0` 和 `-2.5`，取 $$\beta = 1$$。

- 按 TRL 的正确顺序（先按长度平均，再求差平方）：Policy 平均是 `-1.5` 和 `-1.0`，Reference 平均是 `-1.0` 和 `-0.625`，相对差 `(-1.5 - (-1.0)) - (-1.0 - (-0.625)) = -0.125`，IPO 损失是 `(-0.125 - 0.5)² = 0.390625`。
- 写反顺序（先拿序列和算平方，事后再除长度）：未归一化相对差是 `(-3.0 - (-2.0)) - (-4.0 - (-2.5)) = +0.5`，平方项 `(0.5 - 0.5)² = 0`，事后怎么除长度都还是 `0`，把真实误差整个藏没了。

用这组两条短序列的假设数值，再跑标准 DPO。取 $$\beta=1$$，标签平滑为零。策略刚好等于参考模型时，差值是零，损失 $$\ln 2\approx0.6931$$。现在 chosen 的对数概率比参考模型低 1.0，rejected 低 1.5。差值变成 $$+0.5$$，损失反而降到 0.4741，sigmoid 梯度权重约 0.378。只画总损失会漏掉 chosen 的下滑，所以我会把两条对数概率和它们的差一起画出来。

### 4.2 两条回答分别在哪些位置计分

给定模型的原始输出和未移位的标签，下面按回答分别求和或取均值。`format_mask` 在需要排除的格式 token 位置为真，三份输入前两维一致。

```python
def response_scores(logits, labels, format_mask):
    y = labels[:, 1:]
    keep = (y != -100) & ~format_mask[:, 1:].bool()
    n = keep.sum(-1)
    if (n == 0).any():
        raise ValueError("empty completion after masking")
    z = logits[:, :-1][keep].float()
    lp = z.log_softmax(-1).gather(1, y[keep][:, None]).squeeze(1)
    totals = lp.new_zeros(len(n)).index_add(0, keep.nonzero()[:, 0], lp)
    return totals, totals / n
```

有三处值得拿一对不等长的回答专门测一遍。

第一处是共同前缀。在同一个策略里，完全一样的 prompt 对数概率做求和再相减会刚好消掉。可一旦换成长度平均，把同一个常数分别除以两个不同的长度再相减，就会多出一项尾巴。最省心的做法是两边都只算回复部分。

第二处是截断。同一条长 prompt 拼上长短不一的两条回复，如果从左边截断，两条回答看到的可能就不是同一段历史了。进回答前先把两边的可见前缀解码出来核对一遍，确认完全相同再比似然。

第三处是预计算 `ref_logps` 的口径漂移。离线缓存 Reference 对数概率时用了一版 mask 或截断规则，真正开训换了另一版，或者把序列和当成了长度均值喂进去，两边算的早就不是同一批 token。[SFT 篇](/LLM-Training-Pipeline-Part4-SFT/)的 mask 单测搬到这里，必须多加一条断言：Policy 和 Reference 的 `loss_mask` 逐位一致。

### 4.3 格式 token 与那项 0.2 倍 NLL

`chosen` 与 `rejected` 必须经同一套 chat template 渲染。虽然两条回答末尾的终止符（如 `<|eot_id|>` 或 `<|im_end|>`）是同一个词表 ID，但它们分别挂在不同的条件前缀 $$(x, y_w)$$ 和 $$(x, y_l)$$ 之后，数学上并不是同一条件概率。

[Llama 3 §4.1.4](https://arxiv.org/pdf/2407.21783#page=16) 提到，把这些格式 token 放进对比项，可能引起重复或过早结束。他们在 DPO 对比损失里屏蔽了两边的 header 和终止符，又给 chosen 加了 0.2 倍的 NLL。报告没有逐位展开额外 NLL 的 mask。复现时应分开检查两项，尤其要确认谁在教模型停下来。

![DPO 变体分组与 Llama 3 损失里的两处算法修改](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261009-3.png)

*图 4：上半部分按「相对标准 DPO 改了哪一项」归类四组常见变体（注明 TRL IPO 按长度平均且以 $$\beta$$ 替代 $$\tau$$ 的口径差异）；下半部分拆解 Llama 3 的两处修改：屏蔽格式 token，并在 chosen 上加 0.2 倍 NLL。*

---

## 五、模型换了一版，旧的偏好数据还能用吗

### 5.1 为什么奖励模型用上了历轮数据，DPO 却只取最近几批

Llama 3 405B 的后训练做了六轮（[§4.1–§4.2](https://arxiv.org/abs/2407.21783)）。新标注到了，先拿它更新奖励模型，再挑示范做 SFT，接着做 DPO（学习率 $$10^{-5}$$，$$\beta = 0.1$$）。每个阶段试了不同数据或超参，还可以把同一阶段的几份权重平均起来：

<div style="overflow-x:auto" markdown="1">

| 环节 | Llama 3 报告记录的做法 | 解决的核心问题 |
|---|---|---|
| 采样 | 部署上一轮多个不同配方的模型，每题从两个不同模型各采一条回答 | 拉开候选之间的真实能力差异，避免同分布微弱对比 |
| 标注 | 偏好强度分四档（`significantly better` 等），允许标注者直接编辑 chosen，形成 `edited > chosen > rejected` | 区分强弱偏好并补足高质量上限 |
| RM | 在预训练 checkpoint 上训练，使用当时累积的全部偏好数据，只保留前两档强度的样本 | 打分器需要覆盖尽量宽的响应分布 |
| SFT | 用 RM 对候选做拒绝采样（$$K=10\text{–}30$$），结合合成与精修数据微调 | RM 在这里充当离线数据筛子 |
| DPO | 只用最近几批偏好数据，同样只保留前两档强度的样本 | 离线分类对分布偏移极其敏感，必须贴近当前策略 |
| 权重平均 | 对同一阶段不同数据版本或超参跑出的 checkpoint 做模型平均 | 压低单次运行方差（前提同[中训篇的 souping](/LLM-Training-Pipeline-Part3-Midtraining/)） |

</div>

这是 Llama 3 团队在各轮的取舍。旧批次能扩大奖励模型见过的回答范围，较新的候选则更接近当轮策略。保留生成模型和标注批次，才有机会验证这种取舍在自己的数据上有没有用。

![Llama 3 一轮后训练里偏好数据的两种用法](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261009-5.png)

*图 5：Llama 3 单轮后训练里偏好数据的分流。RM 消耗全部累积批次并服务拒绝采样，DPO 仅消耗最近批次；两处均只保留前两档偏好强度。*

### 5.2 什么时候值得在线采样

[Llama 3 §4.1.4](https://arxiv.org/pdf/2407.21783#page=16) 记录了他们选 DPO 的理由。大模型上更省计算，指令遵循等任务表现更好。要换到开头的回滚邮件，我会先跑一批当前策略的输出。要是失败类型还在已有偏好对里，先复用离线数据。要是生成内容已经变了，先补一轮当下的难例。

再往前走，在线采样能缩短从发现错例到拿到反馈的时间。RLOO 省去价值模型，[异步采样](/LLM-Training-Pipeline-Part7-Agentic/)可以减少等长回答的空转，代价是要处理策略版本滞后。生成式评分还能按题改标准，代价是多跑一次甚至几十次裁判。把新增正确回答数除以额外卡时，分开列出等待和判分开销，才能判断下一轮该投在哪。

### 5.3 合成偏好管线与长度控制评测

[Constitutional AI](https://arxiv.org/abs/2212.08073) 用书面原则引导批评、改写和比较。放到偏好数据流水线里，我会把生成候选和评估候选拆开管。

同一个问题，怎么挑出一正一负？[UltraFeedback](https://arxiv.org/abs/2310.01377) 让多个模型回答同一道题，再分维度打分。[Tülu 3 §5.2.1](https://arxiv.org/pdf/2411.15124#page=22) 的做法是从模型池里随机挑四个模型出答案，裁判按帮助性、指令遵循、诚实性和真实性打分。四项均分最高的那条作 `chosen`，再从均分更低的候选里随机抽一条作 `rejected`。比如四份回答拿了 5、4、3、1 分，5 分的对手完全可能是 4 分那份，而不一定总是最差的那份。另外还有一批题目，专门把自家 SFT 模型的回答和外部模型的回答配成一对。

评测时还要防住长度红利。自动裁判普遍偏爱长回答，只看原始胜率很容易把模型训成话痨。[Length-Controlled AlpacaEval（Dubois 等，2024）](https://arxiv.org/abs/2404.04475) 用回归模型先把输出长度的差异扣掉，再去估胜率，现在已经是查「是不是靠写长骗分」的常规标尺。另外还要留心另一层风险：裁判模型和被训策略同属一个家族时，模型容易学会迎合裁判的措辞品味。这种自我增强偏差怎么在评估侧处理，留到[蒸馏与评估篇](/LLM-Training-Pipeline-Part8-Distill-Eval/)细说。

---

## 六、奖励模型越来越准，为什么人还是不喜欢

在固定的偏好对上选对了 A，只说明打分器答对了这道题。等策略更新几轮，它写出来的邮件可能跟 A、B、C 都不太像了。这也是为什么[预训练](/LLM-Training-Pipeline-Part2-Pretrain/)时盯惯了的 loss 曲线，到这里很难单独用来判断效果。

<div style="overflow-x:auto" markdown="1">

| 现象 | 最先核查的信号 | 受控对照 | 优先调整项 |
|---|---|---|---|
| 分类损失在降，人工胜率不动 | 偏好对的 `policy_version` 离当前策略几轮 | 用当前策略现采一小批标注，重测准确率 | 换最新策略生成的偏好批次，不要继续加步数 |
| chosen 对数概率持续下滑 | 拆开画 `chosen_logps` 与 `rejected_logps` | 统计高重合度（小编辑距离）样本占比 | 在 chosen 上加 NLL 项（如 `0.2×`）或切 DPOP |
| 回答越来越长、废话变多 | RM 分数与长度相关性；数据里 `chosen` 更长的比例 | 在长度配平子集与 LC-AlpacaEval 上重测胜率 | 切长度归一化并重定 $$\beta$$，或加篇幅硬上限 |
| 尾部重复，或突然吐出终止符 | 格式/终止符是否在 `loss_mask` 内 | 核对策略与参考模型 `loss_mask` 逐位一致 | 按模板实测调整 `format_mask` |
| RM 分数涨，人工评测反掉 | 策略相对 $$\pi_{\mathrm{ref}}$$ 的 KL 散度 | 留出 prompt 族准确率、RewardBench 2 与同源性 | 提高 KL 系数 / 换早停 checkpoint / 同源和外部 RM 并排盲测，或换 Rubric RM |
| 换参考模型或配置后损失跳变 | `ref_logps` 缓存元数据与当前配置差异 | 抽样重算一小批 `ref_logps` 逐条比对 | 命中下方失效项时全量重算，不要靠调 LR 硬压 |

</div>

这里有两种很容易混在一起的情况。一种是模型重新生成的回答确实变了，另一种是训练代码还在读旧分数。

先看奖励模型在旧题上越来越准的情况。我会把同题改写划到同一边，在长度相近的留出样本上重新计分，再交换左右顺序请人盲评一遍。我还特别想数清楚：有多少对回答其实两份都错了？就算每次都能挑出错得轻一点的那份，用户拿到的依然是错答案。

再看之前存下来的参考分数还能不能接着用。如果缓存的 `ref_logps` 是没乘过 $$\beta$$ 的原始参考对数概率，只改学习率、batch size 或 $$\beta$$ 都可以直接复用。但只要换了算它所用的模型或输入，就得按下面这张表重算：

<div style="overflow-x:auto" markdown="1">

| 变动项 | 旧 `ref_logps` 处置 | 原因 |
|---|---|---|
| `reference` checkpoint 版本 | 作废，全量重算 | 参考分布锚点已变 |
| `tokenizer` 或 `chat template` | 作废，全量重算 | 渲染切分出的 token ID 序列已变 |
| 截断上限 `max_len` 或截断方向 | 作废，重算受影响样本 | 参与归约的尾部 token 集合已变 |
| `loss_mask` / `format_mask` 边界 | 作废，全量重算 | Policy 与 Reference 统计的位置不再逐位对齐 |
| 归约口径（序列求和 ↔ 长度平均） | 已存每条回答的有效计分长度 `n_tokens` 可换算，否则重算 | 各自用掩码后非零的计分长度换算，不能直接用整段输入长度 |

</div>

### 两封差不多长的邮件

假如训练一段时间以后，模型写的邮件都在 150 字以内了。“感谢大家近期的努力”总算删掉了，可有时连回滚后由谁核对数据也一起删了。再拿去跟那封超长的 B 比，短的这封可能照样会赢。

要是还能请值班同事再挑一次，我会给他两封差不多长的邮件，其他地方一字不差，只改最后一句。

> 请相关同事做好回滚后的各项确认工作。
>
> 回滚后请值班 DBA 核对主从数据是否一致。

有没有超出 150 字，[写个程序数一遍](/LLM-Training-Pipeline-Part6-RLVR/)就知道了。这两句话里，哪一句能让接到通知的人少打一个电话，才值得请他帮忙看一眼。

---

## 参考资料

- [Ouyang et al., Training language models to follow instructions with human feedback / InstructGPT (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155)
- [Ziegler et al., Fine-Tuning Language Models from Human Preferences (arXiv:1909.08593)](https://arxiv.org/abs/1909.08593)（自适应 KL 控制器）
- [Schulman et al., PPO (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347) / [GAE (arXiv:1506.02438)](https://arxiv.org/abs/1506.02438)
- [Gao et al., Scaling Laws for Reward Model Overoptimization (arXiv:2210.10760)](https://arxiv.org/abs/2210.10760)
- [Rafailov et al., Direct Preference Optimization / DPO (arXiv:2305.18290)](https://arxiv.org/abs/2305.18290)
- [Azar et al., A General Theoretical Paradigm to Understand Learning from Human Preferences / IPO (arXiv:2310.12036)](https://arxiv.org/abs/2310.12036)
- [Ahmadian et al., Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs / RLOO (arXiv:2402.14740)](https://arxiv.org/abs/2402.14740)
- [Li et al., ReMax (arXiv:2310.10505)](https://arxiv.org/abs/2310.10505) / [Hu et al., REINFORCE++ (arXiv:2501.03262)](https://arxiv.org/abs/2501.03262)
- [Guo et al., Direct Language Model Alignment from Online AI Feedback / Online DPO (arXiv:2402.04792)](https://arxiv.org/abs/2402.04792) / [Calandriello et al., Online IPO (arXiv:2403.08635)](https://arxiv.org/abs/2403.08635) / [Xie et al., XPO (arXiv:2405.21046)](https://arxiv.org/abs/2405.21046)
- [Ethayarajh et al., KTO (arXiv:2402.01306)](https://arxiv.org/abs/2402.01306) / [Hong et al., ORPO (arXiv:2403.07691)](https://arxiv.org/abs/2403.07691) / [Meng et al., SimPO (arXiv:2405.14734)](https://arxiv.org/abs/2405.14734)
- [Pal et al., Smaug / DPO-Positive (arXiv:2402.13228)](https://arxiv.org/abs/2402.13228) / [Pang et al., Iterative Reasoning Preference Optimization (arXiv:2404.19733)](https://arxiv.org/abs/2404.19733)
- [Llama 3 Herd of Models (arXiv:2407.21783)](https://arxiv.org/abs/2407.21783)（§4.1.4 DPO、格式 token mask 与 0.2 NLL；§4.2 六轮迭代与偏好数据分流）
- [Tülu 3: Pushing Frontiers in Open Language Model Post-Training (arXiv:2411.15124)](https://arxiv.org/abs/2411.15124)（§5.2–§5.4、表 18 与表 20 长度归一化 DPO）
- [Liu et al., Inference-Time Scaling for Generalist Reward Modeling / DeepSeek-GRM & SPCT (arXiv:2504.02495)](https://arxiv.org/abs/2504.02495)
- [Gunjal et al., Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains (arXiv:2507.17746)](https://arxiv.org/abs/2507.17746)
- [Qwen3 Technical Report (arXiv:2505.09388)](https://arxiv.org/abs/2505.09388)（§4.4 General RL 三层奖励）
- [Kimi K3: Open Frontier Intelligence (arXiv:2607.24653)](https://arxiv.org/abs/2607.24653)（§4.1.2 Agentic GRM、四步 Rubric 协议与篇幅硬上限）
- [Lambert et al., RewardBench (arXiv:2403.13787)](https://arxiv.org/abs/2403.13787) / [Malik et al., RewardBench 2 (arXiv:2506.01937)](https://arxiv.org/abs/2506.01937)
- [Cui et al., UltraFeedback (arXiv:2310.01377)](https://arxiv.org/abs/2310.01377) / [Dubois et al., Length-Controlled AlpacaEval (arXiv:2404.04475)](https://arxiv.org/abs/2404.04475) / [Bai et al., Constitutional AI (arXiv:2212.08073)](https://arxiv.org/abs/2212.08073)
- [TRL `v0.19.1` `trl/trainer/dpo_trainer.py`](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py)（`dpo_loss` L1012–L1061、`concatenated_forward` L1546–L1557）
