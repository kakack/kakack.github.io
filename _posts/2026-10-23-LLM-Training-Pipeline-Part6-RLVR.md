---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（六）：推理模型的强化学习（RLVR 与 GRPO）
date: 2026-10-23
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

有些数学习题集，最后几页只印了答案，没有解题过程。拿这样一本习题集，能教模型学会解题吗？

用[监督微调](/LLM-Training-Pipeline-Part4-SFT/)，可以让模型照着写出最后那个数。想让它连解题过程一起学，就得有人把步骤补出来。还有一种办法，让模型自己试着做几遍，等它交卷以后，翻到书后面核对答案。

譬如同一道题做了八遍，两遍算对，六遍算错。只要题目允许我们核对结果，手里就有了八份能分出对错的解答。用这些反馈做强化学习，有机会让模型更经常地写出正确的解答。

[Tülu 3](https://arxiv.org/abs/2411.15124) 把这类训练叫作 RLVR（Reinforcement Learning with Verifiable Rewards）。编程题也很适合这样做。同一道题可以有很多种写法，只要跑一遍测试，就知道眼前这份程序能过哪些用例。

<!-- more -->

---

## 一、只有最后的答案，能教会模型多少

### 1.1 把几千个 token 的解答评成 0 分或 1 分

如果请人[比较两份回答](/LLM-Training-Pipeline-Part5-Preference/)，可能一份解题思路清楚，另一份碰巧蒙对，前者会更受欢迎。换个判题程序，只检查最后那个数，两份回答就都得 1 分。反过来，推了几千个 token，最后一步漏写一个负号，也可能和从第一行就算错一样，都得 0 分。

这种奖励很便宜，代价是中间哪一步做得好，哪一步该改，判题器没告诉我们。实际训练中还可以给特定行为单独打分，比如 [DeepSeek-R1-Zero 式 (4)](https://arxiv.org/pdf/2501.12948v2#page=4) 就把答案正确性和思考标签的格式奖励加在一起。

即便只是核对最后那个数，今天和上周用的程序也可能判出不同的结果。为了能把旧答案拿回来重判，除了分数，还得记下当时提取到了什么、回答有没有被截断、哪个版本的模型答的题。

```json
{
  "problem_id": "math-000417", "group_id": 88213, "sample_idx": 5,
  "policy_version": 1840, "verifier": "math_equiv", "verifier_version": "2.3.1",
  "extract_ok": true, "extracted_answer": "\\frac{1}{2}", "reward": 1.0,
  "n_tokens": 2311, "truncated": false, "logp_old_uri": "rollouts/1840/88213-5.npy"
}
```

这些字段后面排障时各有用处。`extract_ok` 和 `reward` 要分开记。没按格式提取到答案，和提取到了但算错了，都是 0 分，修法却完全不同。`truncated` 和 `n_tokens` 也要分开记，这样才分得清，是模型自己写完了、确实写得很长，还是撞到长度上限被拦腰截断。`policy_version` 和 `logp_old_uri` 记的是采样时的行为策略。后面算重要性比、查训练和推理的差异，都要回这里对账。

### 1.2 判题器自己也会判错

假如一百条错答里，有一条恰好骗过了提取答案的正则表达式。做评测时，我们多算了一道对题。用它做强化学习，模型还会因为写出了那种答案得到一次奖励。等到下一批题，原先很罕见的写法可能越来越常见。

<div style="overflow-x:auto" markdown="1">

| 奖励类型 | 假阳性（错的被判对） | 假阴性（对的被判错） | 至少需要留痕的字段 |
|---|---|---|---|
| 数学最终答案 | 提取到题面数字；最终选错 B，提取器却取了分析中出现的正确选项 A | 等价写法未识别：小数与分数、科学计数法、根式化简 | 提取字符串、`extract_ok`、等价判定规则版本 |
| 代码单元测试 | 测试覆盖不足，对样例特判即通过 | 超时或内存阈值随机器负载抖动；依赖版本漂移 | 测试集版本、沙箱镜像哈希、超时配置、是否重试 |
| 格式奖励 | 标签齐全但正文空洞或胡言乱语 | 多一个换行或空格导致正则不匹配 | 模板版本（须与[第四篇](/LLM-Training-Pipeline-Part4-SFT/)的 chat template 一致） |

</div>

拿一道[单位换算题](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)试一下。问“2.5 bar 等于多少 kPa？”，参考答案是 `250 kPa`。只是改一改回答里数字出现的顺序，判分结果就可能完全颠倒。

<div style="overflow-x:auto" markdown="1">

| 候选输出 | 人工判定 | 脆弱正则的误判路径 | 错类与训练后果 |
|---|---|---|---|
| `250.0 kPa` / `2.5 × 10² kPa` / `0.25 MPa` | 正确（等价数值与压强单位） | 只做字面匹配 `250 kPa` → 判 0 | 假阴性：逼模型放弃科学计数法或合理单位换算 |
| `250 Pa` / `250 atm` | 错误（单位换算差 1000 倍或数值错） | 只提取数字 `250`、忽略单位 → 判 1 | 假阳性：策略很快发现单位不重要，开始随便写单位 |
| `第一步得 250 kPa……因此最终答案是 25 kPa` | 错误（前后矛盾、最终结论错） | 正则取全文第一个带单位的数 → 判 1 | 假阳性：策略学会在思考开头撒多个候选值钻空子 |

</div>

判题脚本升级之前，最好拿新旧两版把同一批冻结的历史输出重判一遍，对着人工标注，报出假阳性率和假阴性率各变了多少。不然奖励曲线上突然多出一个台阶，没法归因。

代码任务还有一条线不能碰。训练奖励用的测试用例，不能和留出评测集共用同一份。共用了，就和[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)讲的数据泄漏没有区别。

如果日志里训练奖励一路上涨，独立的人工评测或者留出评测却没动，先别调学习率。从高分的 rollout 里抽一些出来，读原文。捷径多半藏在判题器的假阳性里。

### 1.3 能不能给中间步骤也打分

结尾只有一个标量，太稀疏，最自然的想法是给中间步骤也打分。[Lightman 等（2023）](https://arxiv.org/abs/2305.20050)表明，给候选解重新排序时，逐步打分的过程奖励模型（PRM）比结果奖励好。可是 [DeepSeek-R1 v2（附录 G.2）](https://arxiv.org/pdf/2501.12948v2#page=63) 在“不成功的尝试”里解释了，为什么没把 PRM 和 MCTS 放进大规模的在线 RL。

一般的推理任务里，很难定义统一的细粒度步骤边界。自动判断中间某一步是不是绝对正确，并不可靠。人工标注又很难跟着训练规模一起扩。过程奖励一旦靠神经网络打分，就会重新撞上奖励模型被过度优化的问题，还要多训练、多维护一套 RM。MCTS 也受限，token 空间的分支因子太大，价值网络迭代起来不稳。

这不是说过程监督和搜索没有价值。只是在他们那一轮大规模推理 RL 里，和纯粹的结果验证器比，投入产出不划算。

把反馈提前还有一种做法。程序写完先跑测试，报错了就把日志交还给模型，让它自己改。[Search-R1](https://arxiv.org/pdf/2503.09516#page=2) 也让模型边想边搜，最后按回答结果打分。在这样的[多轮交互](/LLM-Training-Pipeline-Part7-Agentic/)里，模型可以一边做题一边看到新的信息，奖励依旧可以等到最后才给。

即使暂时只看最后的结果，我们也还有一个线索。同一道题做八遍，答对两遍和答对七遍，一次正确答案的稀罕程度很不一样。

---

## 二、GRPO 怎样利用同一道题的多份解答

RLVR 说的是分数从哪儿来，GRPO 说的是拿到分数以后怎么更新模型。这两个名字经常一起出现，其实可以分开用。

Tülu 3 用程序判题，更新时用的还是 PPO。[DeepSeekMath](https://arxiv.org/pdf/2402.03300#page=14) 提出 GRPO 时，用来打分的却是一个训练出来的奖励模型。到 [DeepSeek-V3 §5.2](https://arxiv.org/pdf/2412.19437v1#page=29) 和 R1-Zero，两者就用到了一起，在可验证的任务上用规则打分，用 GRPO 更新。

### 2.1 目标函数与组内基线

在常见的大模型 RLHF 实现里，标准 PPO 要额外训练一个 Critic 网络，大小和策略差不多，用它估计状态价值，把回报换算成优势。[DeepSeekMath](https://arxiv.org/pdf/2402.03300#page=14) 在 §4.1.1 提出的 GRPO 把 Critic 去掉了，组内优势的定义在 §4.1.2。对同一道题 $$q$$，用旧策略 $$\pi_{\theta_{\mathrm{old}}}$$ 采一组 $$G$$ 条回答 $$\{o_1,\dots,o_G\}$$，再用整组奖励的均值和标准差构造相对优势。整组包括当前这条回答 $$o_i$$ 自己。

$$
\hat{A}_i = \begin{cases}
\dfrac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}, & \mathrm{std}(r_1,\dots,r_G) \gt 0, \\[6pt]
0, & \mathrm{std}(r_1,\dots,r_G) = 0.
\end{cases}
$$

这不是 Leave-One-Out 基线。RLOO 那样的做法只用其余 $$G-1$$ 条估计基线，这里的均值和标准差都把当前这条 $$r_i$$ 算在里面。整组同分时标准差是零，代码里通常显式判断 `std == 0`，或者在分母上加一个小常数 $$\epsilon$$，防止除零。上面式子里标准差为零的那一支，是按这种实现习惯补的，论文的公式里没有。

记第 $$i$$ 条回答第 $$t$$ 个 token 的重要性比为

$$
\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q, o_{i,\lt t})},
$$

GRPO 要最大化的目标函数是：

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{\lvert o_i\rvert}\sum_{t=1}^{\lvert o_i\rvert}\Big(\min\big(\rho_{i,t}\hat{A}_i,\ \mathrm{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat{A}_i\big)-\beta\,\mathbb{D}_{\mathrm{KL}}^{(i,t)}\big[\pi_\theta\,\Vert\,\pi_{\mathrm{ref}}\big]\Big)\Bigg]
$$

![GRPO 用组内优势，不训练 Critic](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-1.png)

*图 1：沿用[第五篇](/LLM-Training-Pipeline-Part5-Preference/) PPO 的四槽布局。规则 Verifier 只输出标量奖励权重、不反传梯度；Critic 槽留空；冻结 Reference 提供损失里的 KL 约束；旧策略 $$\pi_{\theta_{\mathrm{old}}}$$ 提供重要性比的分母。*

组内均值可以看成题目 $$q$$ 起点处状态价值 $$V(q)$$ 的一次蒙特卡洛估计。Critic 的参数、显存和价值函数拟合时的漂移，都省掉了。代价有两个。每道题必须一次采出一组回答。一条回答里的所有 token 共用同一个标量优势 $$\hat{A}_i$$。

DeepSeekMath 原论文里每题采 64 条，奖励来自从同一个底座训出来的 RM。它省掉的是 Critic，RM 还在。

### 2.2 损失里的 KL，以及 $$k_3$$ 估计器的梯度方向

[第五篇](/LLM-Training-Pipeline-Part5-Preference/)的 PPO-RLHF 里，KL 惩罚通常折进逐 token 的奖励，写成 $$-\beta\log\big(\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{\lt t})/\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})\big)$$。它是一个不带梯度的标量，进入回报和 GAE，最后经过 Critic 和 score function 影响更新。

GRPO 换了写法，把相对 $$\pi_{\mathrm{ref}}$$ 的 KL 直接当作损失里的一项，用 [Schulman（2020）](http://joschu.net/blog/kl-approx.html) 的 $$k_3$$ 估计器逐 token 计算。记 $$u_{i,t} = \pi_{\mathrm{ref}}(o_{i,t}\mid q, o_{i,\lt t})/\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})$$：

$$
\mathbb{D}_{\mathrm{KL}}^{(i,t)} \approx k_3(u_{i,t}) = u_{i,t} - \log u_{i,t} - 1
$$

$$k_3$$ 对任意 $$u \gt 0$$ 都非负，$$\pi_\theta = \pi_{\mathrm{ref}}$$ 时取零。固定前缀，两个分布有共同的支撑集，按当前分布 $$p = \pi_\theta$$ 采样，$$k_3$$ 的期望值确实等于反向 KL $$\mathrm{KL}(p\,\Vert\,q)$$，这里 $$q = \pi_{\mathrm{ref}}$$。

可是推动参数更新的是梯度，不是估计值。固定当前的前缀和采出来的样本，只对 $$k_3$$ 求导，不对采样分布 $$p$$ 求 score-function 梯度，再按 $$p$$ 取期望：

$$
\mathbb{E}_{y\sim p}\big[\nabla_\theta k_3(q(y)/p(y))\big] = \sum_y p(y)\,\Big(1 - \frac{q(y)}{p(y)}\Big)\nabla_\theta\log p(y) = -\sum_y q(y)\nabla_\theta\log p(y) = \nabla_\theta \mathrm{KL}(q\,\Vert\,p)
$$

也就是说，即使严格 on-policy（$$b = p$$），按 $$p$$ 采样、固定样本后只对 $$k_3$$ 求导，期望上得到的是前向 KL $$\mathrm{KL}(\pi_{\mathrm{ref}}\,\Vert\,\pi_\theta)$$ 的梯度。目标里想约束的却是反向 KL $$\mathrm{KL}(\pi_\theta\,\Vert\,\pi_{\mathrm{ref}})$$。

前向 KL 这个说法是我自己推出来的，V3.2 的报告没有这样写。[DeepSeek-V3.2 §3.1（式 7）](https://arxiv.org/pdf/2512.02556#page=7) 讲的是 RL 规模放大以后看到的后果。当前策略给某个采样 token 的概率远低于参考模型（$$\pi_\theta \ll \pi_{\mathrm{ref}}$$）时，$$k_3$$ 的梯度会带上一个大得不成比例、而且无界的权重，更新被拉成高噪声的尖峰。

V3.2 的修法很简单。样本是旧策略采的，所以在 $$k_3$$ 前面乘上当前策略和旧策略的重要性比，叫 Unbiased KL Estimate：

$$
\mathbb{D}_{\mathrm{KL}}^{\mathrm{unbiased}}(o_{i,t}) = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q, o_{i,\lt t})}\left(\frac{\pi_{\mathrm{ref}}(o_{i,t}\mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})} - \log\frac{\pi_{\mathrm{ref}}(o_{i,t}\mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})} - 1\right)
$$

实现时有一个前提很容易写错。前面那个比值 $$\pi_\theta/\pi_{\theta_{\mathrm{old}}}$$ 必须保留梯度，不能加 stop-gradient。报告只给了公式，这个前提是我从“梯度无偏”倒推出来的。后面会讲到 CISPO 对重要性权重做 detach，那个习惯不能搬到这里。

比值参与求导，乘积规则才会把缺掉的 score-function 项补回来。这里还得有一个条件：当前策略可能选到的每个 token，采样时都得有机会选到；假如 top-p 已经把其中一个剪掉，再怎么加权也补不回那一项。满足这个前提后，固定前缀，对旧策略 $$b = \pi_{\theta_{\mathrm{old}}}$$ 取期望，$$\mathbb{E}_{y\sim b}[\nabla_\theta((p/b)\,k_3)]$$ 才严格等于反向 KL 的精确梯度 $$\nabla_\theta\mathrm{KL}(p\,\Vert\,q)$$。它保证的是固定前缀下这一步的逐 token 反向 KL 梯度无偏。整条轨迹的前缀分布怎么变，不在这个结论里。

可以用一个二分类的单步算例验一下。设当前策略 $$p = \mathrm{sigmoid}(z) = 0.8$$，参考模型 $$q = 0.5$$。反向 KL $$\mathrm{KL}(p\,\Vert\,q)$$ 对 logit $$z$$ 的精确导数是 $$0.221807$$，前向 KL $$\mathrm{KL}(q\,\Vert\,p)$$ 对 $$z$$ 的精确导数是 $$0.3$$。按 $$p=0.8$$ 固定采样权重，直接对 $$k_3$$ 求导，期望导数正好是 `0.3`，落在了前向 KL 上。改成按旧策略 $$b=0.6$$ 采样，对 $$(p/b)\,k_3$$ 保留梯度求导，期望导数回到 `0.221807`。

这组 KL 导数，后面的归约权重，还有 DAPO、CISPO 的算例，都可以用仓库里的 [scripts/verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 复算。

V3.2 还发现，不同任务需要的 KL 强度差别很大。数学推理只用很弱的 KL，甚至直接去掉，效果往往更好。更早的 [DAPO §2.3](https://arxiv.org/pdf/2503.14476v2#page=3) 也去掉了 KL 项。作者给出的理由是，训练长推理链时，策略本就需要明显偏离初始模型。读配置时，先分清动的是 PPO 奖励里的 KL，还是 GRPO 损失里的 KL。

### 2.3 两个分母：难度偏差与长度偏差

除了 KL 估计器，GRPO 的目标函数里还有两个分母会跟着样本变。一个是组内标准差 $$\mathrm{std}(r)$$，一个是每条回答自己的长度 $$\lvert o_i\rvert$$。[Liu 等（Dr. GRPO）](https://arxiv.org/abs/2503.20783) 把它们带来的问题分别叫作问题难度偏差和回答长度偏差。

先看组内标准差。奖励只有 0 和 1，设组内做对的比例是 $$p$$。用总体标准差 $$\sqrt{p(1-p)}$$ 归一化以后，做对的回答优势是 $$\sqrt{(1-p)/p}$$，做错的是 $$-\sqrt{p/(1-p)}$$。取 $$G=16$$：

- 只做对 1 条：这一条的优势被放大到 +3.87，其余 15 条各是 −0.26。
- 做对 8 条：正负各 ±1.00。
- 做对 15 条：唯一做错的那条被放大到 −3.87。

标准化以后，只要组里有对有错，组内优势的平方和就恒等于 $$G$$。不做标准化，平方和是 $$G\,p(1-p)$$，在 $$p=1/2$$ 处最大，往两头平滑地降下去。所以除以标准差这一步，把几乎全对和几乎全错的边缘题，在优势量级上拉到了和 $$p=1/2$$ 的题同一档。实际的参数更新还受裁剪、长度归约和各 token 对数概率梯度的影响，不能直接说各题的梯度权重绝对相同。

整组全对或者全错时，奖励优势 $$\hat{A}_i = 0$$，策略收益项不产生梯度。但只要损失里还留着相对 $$\pi_{\mathrm{ref}}$$ 的 KL 项，总梯度仍然可能不是零。只有采到的 token 恰好满足 $$\pi_\theta = \pi_{\mathrm{ref}}$$，单样本的 $$k_3$$ 导数才是零。

再看长度分母。原版 GRPO 里，每个没被裁剪的 token 乘的系数是 $$\hat{A}_i / \lvert o_i\rvert$$。假设两条回答在同一个混合组里，优势非零、同号同值，都没触发裁剪。一条 200 token 的回答，每个 token 的权重是 2,000 token 那条的 10 倍。做对的回答里，短的更占便宜。做错的回答里，长的受罚反而更轻。目标函数就这样给“做对写短、做错写长”留了一道斜坡。

这和[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)的分布式梯度归一化、[第四篇](/LLM-Training-Pipeline-Part4-SFT/)的 SFT 有效 token 分母是同一类问题。分母跟着样本长度走，训练曲线里的长度变化就未必是能力在变。

![GRPO 的两个分母：组内标准差和回答长度](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-4.png)

*图 2：上半部分用 0/1 奖励、总体标准差、$$G=16$$ 的算术展示两个分母带来的权重倾斜；下半部分并列原版 GRPO、DAPO（论文组内归约）与 Dr. GRPO 三种分母写法。*

工程实现里，“token 级归约”还有一层口径很容易混。按 prompt 组内的总 token 归约，和按整个 batch 的全局有效 token 归约，并不等价。

举一个两道题、各采两条的例子。题目 A 的两条回答长 `(100, 900)`，合计 1,000 token。题目 B 的两条长 `(2000, 2000)`，合计 4,000 token。下表不看优势、裁剪和梯度方向，只列乘到各条回答平均 token 损失上的权重占比。

<div style="overflow-x:auto" markdown="1">

| 归约口径 | $$A_1$$（100） | $$A_2$$（900） | $$B_1$$（2000） | $$B_2$$（2000） | 题 A / 题 B |
|---|---:|---:|---:|---:|---:|
| 逐条平均（GRPO 原式） | 25% | 25% | 25% | 25% | 50% / 50% |
| 组内 token 均分（[DAPO 式 12](https://arxiv.org/pdf/2503.14476v2#page=6)） | 5% | 45% | 25% | 25% | 50% / 50% |
| 全 batch 有效 token（[verl `token-mean`](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py)） | 2% | 18% | 40% | 40% | 20% / 80% |

</div>

看最后一列。DAPO 论文的式 (8)/(12) 把 $$\frac{1}{\sum_{i=1}^G \lvert o_i\rvert}$$ 写在题目期望 $$\mathbb{E}_{(q,a)}$$ 里面。所以它改的是同一道题内部长短回答的相对权重（$$A_1:A_2 = 1:9$$），题目 A 和题目 B 的总权重还是各占 50%。

换成按整个 mini-batch 的全局有效 token 数归约，比如 verl 的 `token-mean`，回答整体更长的题目 B 就拿走了 80% 的总权重。核对论文和开源实现时，我会先看分母到底求和到单条、单组，还是整个 batch。

### 2.4 一道题值得做几遍

一组答案全对或者全错，组内就没了可供比较的差别。多采一些，看起来总能提高一组里同时有对有错的机会。可要是这批算力只够生成 1,000 份答案，每道题多做几遍，能试的题目也就少了。

假设同一道题独立采样 $$G$$ 次，单次通过率为 $$p$$，奖励只有 0 和 1。减去全对和全错两种情况，剩下的概率是

$$
P(\text{mixed}) = 1 - p^{G} - (1-p)^{G}
$$

取一道比较难的题，$$p = 0.2$$。假设总预算固定为 80 条等长的 rollout，这里只看奖励优势、暂不计 KL 项，比较 $$G=4$$ 和 $$G=8$$：

<div style="overflow-x:auto" markdown="1">

| 组大小 $$G$$ | 单题出现混合组的概率 | 80 条预算覆盖题数 | 期望有效混合组数 | 混合组内的轨迹占比 |
|---:|---:|---:|---:|---:|
| 4 | 58.9% | 20 题 | 约 11.8 组 | 58.9%（约 47.1 条） |
| 8 | 83.2% | 10 题 | 约 8.3 组 | 83.2%（约 66.6 条） |

</div>

把 $$G$$ 从 4 翻到 8，单题出现混合组的比例从 58.9% 涨到 83.2%，能从组内奖惩差异学到东西的轨迹多了。可是能覆盖的题目少了一半，期望拿到有效信号的题目数反而从 11.8 道掉到 8.3 道。

后面要讲的 [ScaleRL](https://arxiv.org/pdf/2510.13786v1) 在总 batch 固定、规模中等时的结论是，每题采 8、16、24 还是 32 条，只是二阶的调节。它也说，batch 大得多的时候差别可能更明显。至于吞吐，我的判断是更要紧的往往是生成长度的长尾，这一点 ScaleRL 那一节没有讲。

放开等长的假设，真实的账要同时盯三件事。每一步采样引擎吐出多少生成 token。全同组被丢弃时，白花掉的推理 token 占多少。最慢的那条超长 CoT 卡住整步同步，GPU 空转了多久。

为了不被长尾拖住，[Kimi K3 §4.1.2](https://arxiv.org/pdf/2607.24653#page=13) 沿用了 Kimi k1.5 的 partial rollout。$$N$$ 道题各采 $$K$$ 条，完成 $$\lambda NK$$ 条（也就是完成比例到了 $$\lambda$$）就暂停其余没写完的生成，下一轮优先续跑，等同一道题的 $$K$$ 条全部收齐再送去训练。同一条回答的前半段和后半段，可能已经是两版模型写的了，离策略的陈旧度也就带了进来。这是第五节要处理的训练和推理偏移问题。

[DeepSeek-V4 §5.2.3（p.34–35）](https://arxiv.org/pdf/2606.19348#page=34) 走的是另一条路。它的 rollout 服务可以被抢占，现场用 token 级的预写日志（WAL）保存。报告明确说，被中断、没写完的请求如果直接丢掉、重新随机采样，在数学上是错的。短回答更容易在中断之前跑完，重新随机采样会系统性地压低长回答的比例。报告第 35 页另外注明，用同一个种子做确定性重放是例外。

大规模 RL 的钱到底花在哪？小米 LLM-Core 在 [MiMo-V2.6 技术报告（arXiv:2610.11959，图 3）](https://arxiv.org/pdf/2610.11959#page=8) 里给过一次少见的公开拆分。MiMo-V2.6-Pro 的 RL 阶段总成本是 260 万美元，rollout 占 43.8%，训练梯度占 43.5%，grader 占 12.7%。Flash 版本总成本 90 万美元，饼图上标的三项分别是 44.9%、40.9%、14.2%。在 MiMo 这套实现里，暂停的回答要在权重更新后续写，得先重建前缀的 KV cache。报告没有说这笔重算开销记在哪一项。

这只是一个团队、一套架构下的账单，不能当成行业常数。但它足以说明，“RL 只有前反向贵”的直觉已经不成立了。采样加判题，已经吃掉一半以上的算力。

---

## 三、从 R1-Zero 到今天的推理模型

### 3.1 R1-Zero 和 R1 走了两条路

如果只想知道“没有解题示范，模型能把数学学到什么程度”，DeepSeek-R1-Zero 是个很好的例子。它从 V3-Base 出发，跳过监督微调，直接用规则奖励做强化学习。

[DeepSeek-R1 修订版 §2.3](https://arxiv.org/pdf/2501.12948v2#page=4) 里，AIME 2024 的平均 `pass@1` 从 15.6% 涨到了 77.9%（早期 v1 报告为 71.0%）。多做几遍再投票，成绩到了 86.7%（v2 图 1 标作 `cons@16`，v1 把同一个数标作 `cons@64`；附录 D.1 另有 `cons@64` 实验）。训练中还能看到模型写到一半回头检查，换个思路接着做。

只看答题成绩，很容易觉得这就够了。可真去读 R1-Zero 写的解答，会遇到中英文混在一起、过程很难读的问题。数学判题器并不在乎这些，拿来给人用就不一样了。正式的 R1 因而走了另一条路。

![DeepSeek-R1 不是单段 GRPO：R1-Zero 支线与正式多阶段配方](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-2.png)

*图 3：上方是直接在 Base 上跑规则 RL 的 R1-Zero 支线；下方是正式的 R1 多阶段交替配方。注意第 4 格第二轮 SFT 的权重直接重启自 V3-Base，第 2 步的推理 RL 在这里充当的是高质量轨迹生成器，而不是直接把权重往下传。*

论文正式交付的 R1 拆成四个核心步骤（图 3 把拒绝采样和二轮 SFT 拆开，画成五格）：

<div style="overflow-x:auto" markdown="1">

| 阶段 | 输入与权重起点 | 做什么 | 修的是什么 |
|---|---|---|---|
| 1. 冷启动 SFT | 几千条人工后处理的可读长 CoT；起点 V3-Base | SFT 对齐“思考过程 + 总结”格式 | 解决 R1-Zero 可读性差，让 RL 不必从零摸索格式 |
| 2. 推理导向 RL | 数学、代码、逻辑等可验证题；起点冷启动模型 | 规则验证器 RL + 语言一致性奖励 | 拉升推理能力，压制中英混杂（消融显示加语言一致性会带来轻微掉点） |
| 3. 拒绝采样与二轮 SFT | 约 60 万条 RL 生成推理样本 + 约 20 万条非推理样本；权重回到 V3-Base | 过滤语言混杂、过长段落与乱入代码块，重新训 2–3 个 epoch（[v2 附录 B.4.2](https://arxiv.org/pdf/2501.12948v2#page=35)） | 修复只会做题、通用写作和问答退化的问题 |
| 4. 全场景 RL | 推理题与一般开放 prompt 混合；起点二轮 SFT 模型 | 推理题沿用规则奖励，一般场景重新引入 RM（有用性只评最终总结，安全性评整段含 CoT） | 兼顾推理与有用性、安全 |

</div>

有两处细节，只讲“纯 RL”的时候最容易漏掉。

第一，阶段 3 是拿着 RL 产出的轨迹，回到 V3-Base 上重新训 SFT。这正是[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)总图里最典型的模块回流。

第二，即使在 R1 自己的管线里，规则验证器也没有包揽一切。[v2 附录 B.3.3](https://arxiv.org/pdf/2501.12948v2#page=26) 披露，一部分拒绝采样的样本是让 DeepSeek-V3 模型自己当裁判打分的。阶段 4 的通用场景更是把神经网络 RM 请了回来。

### 3.2 数学、代码和工具调用要放在一起训吗

数学题做对了，未必能把解法解释清楚。写代码、查资料又各自要用不同的环境判分。如果分开训练，最后由谁来把这些本事学到一起？

<div style="overflow-x:auto" markdown="1">

| 模型（arXiv 首版月份） | 专家阶段 | 合并方式 | 统一 Mixed RL |
|---|---|---|---|
| [GLM-4.5](https://arxiv.org/abs/2508.06471)（2025-08） | 3 个领域专家 | 离线 self-distillation SFT | 未披露 |
| [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)（2025-12） | 多领域专家 | 离线专家蒸馏 | 有（后训练总预算 >10% 预训练） |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348)（2026-04） | 十余专家（SFT+GRPO） | 全词表 OPD | 取消（被 OPD 替代） |
| [Kimi K3](https://arxiv.org/abs/2607.24653)（2026-07） | 9 专家（3 领域×3 档） | 标量对数比 MOPD | 报告无该阶段 |
| [MiMo-V2.6](https://arxiv.org/abs/2610.11959)（2026-10） | 有领域专家 | MOPD2 | 有（放在 MOPD2 之前） |

</div>

DeepSeek-V3.2 把推理、Agent 与人类偏好放在一次混合 RL 里训练，减少分阶段学习带来的遗忘，后训练的算力预算超过预训练成本的 10%。到 V4，团队改成先分领域训练专家，再让一个模型跟着这些专家做[在线蒸馏](/LLM-Training-Pipeline-Part8-Distill-Eval/)，省去了混合 RL 阶段。K3 也用蒸馏合并了不同领域、不同思考时长的专家。两种做法还能并用，MiMo-V2.6 就先做混合 RL，再做 MOPD2。

即使只做数学，不同题目值得花的时间也不一样。训练时能不能让模型自己学会控制解题的长度？

- **给思考长度设预算**。[Kimi K3 §4.1.2](https://arxiv.org/pdf/2607.24653#page=13) 先用冷启动模型给每道题测出一个初始基线预算 $$b_0(x)$$。RL 时，轨迹消耗的 token 数 $$T(y)$$ 一旦超过 $$\tau\cdot b_0(x)$$，任务奖励直接改成 `-1`。通用题算思考 token，Agent 题算累计输出，工具参数也算在内。训练时先用大的 $$\tau$$ 训出 `max` 专家，再逐步退火、调低 $$\tau$$，训出 `high` 和 `low` 两档。
- **长度要不要逐步放开？** [MiniMax-M1 §5](https://arxiv.org/pdf/2506.13585#page=12) 是分阶段往上加的：从 40K 开始跑 RL，等困惑度收敛、P99 长度逼近上限，再按 40K → 48K → 56K → 64K → 72K → 80K 逐步扩窗。为了防止不停重复，[§3.2](https://arxiv.org/pdf/2506.13585#page=8) 还设了一条提前终止规则：连续 3,000 个 token 的概率都高于 0.99 就停止生成。[GLM-4.5 §3.2（图 6）](https://arxiv.org/pdf/2508.06471#page=8) 在小的实验模型上对照了 DeepScaleR 式的渐进课程（16K→32K→48K→64K），在这组对照里，直接上 64K 得分更高。SFT 已经覆盖 64K 的前提下，单阶段 64K RL 的 AIME 2024 `AVG@32` 是 83.4%，多阶段渐进是 80.6%。原文的解释是，短窗口 RL 会让模型忘掉写长输出的习惯。M1 报告（§2.2）没有披露它的 SFT 输出长度分布。所以“起点覆盖的长度不同，导致两家做法不同”只是一种还没验证的解释。能确定的是，渐进扩长度不是哪里都适用的默认配方。

---

## 四、回答越来越长以后，GRPO 要改哪些地方

一份解答写了 100 个 token，另一份写了 2,000 个。让两份解答在训练里占一样的分量，长解里每个 token 分到的权重就小得多。让每个 token 权重相同，又会让长解占去大半次更新。围绕这个取舍，以及策略一次可以改动多大，后来有了几种不同的做法。

### 4.1 Dr. GRPO 和 DAPO 怎样给长短回答分配权重

[Dr. GRPO](https://arxiv.org/abs/2503.20783) 把 2.3 节算过的两个分母都拿掉了。优势只减组内均值，$$\tilde{A}_i = r_i - \mathrm{mean}(r)$$，不除以标准差。长度这一头，论文的公式直接去掉了 $$1/\lvert o_i\rvert$$，代码清单里除的是一个常数（比如生成上限），这里记作 $$G\cdot L_{\max}$$，它不跟着回答长度变。难度偏差和长度偏差的来源就都没有了。

[DAPO](https://arxiv.org/pdf/2503.14476v2#page=4) 去掉了损失里的 KL 项，再加四项改动：

$$
\mathcal{J}_{\mathrm{DAPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{\sum_{i=1}^{G}\lvert o_i\rvert}\sum_{i=1}^{G}\sum_{t=1}^{\lvert o_i\rvert}\min\big(\rho_{i,t}\hat{A}_i,\ \mathrm{clip}(\rho_{i,t},1-\varepsilon_{\mathrm{low}},1+\varepsilon_{\mathrm{high}})\hat{A}_i\big)\Bigg],\quad \text{s.t. } 0 \lt \big\lvert\{o_i\text{ 正确}\}\big\rvert \lt G
$$

1. **Clip-Higher**（$$\varepsilon_{\mathrm{low}}=0.2, \varepsilon_{\mathrm{high}}=0.28$$）。裁剪改的是代理目标从哪一段开始进入梯度为零的平台区，它没有给策略加硬上限。参数是共享的，其他样本的梯度和优化器的动量，仍然可能把某些位置的概率比 $$\rho_{i,t}$$ 推过 $$1+\varepsilon$$。先看对称裁剪 `0.2`、正优势的情况。一个高概率 token，比如旧概率 `0.9`，比值最大也只有 $$1/0.9 \approx 1.11$$，碰不到 `1.2` 的上侧平台，可以一路被推向 1。一个低概率的探索 token，比如旧概率 `0.01`，新概率超过 `0.012` 就进了零梯度的平台区。DAPO 观测到，被上界截断的 token，平均概率 `< 0.2`。把上界放宽到 `0.28`，是把低概率正向探索的平台往外推。下界保持 `0.2` 不变，免得负优势的低概率 token 在碰到下侧平台之前就被一次压死。
2. **动态采样**（Dynamic Sampling）。整组全对或者全错的题先滤掉，再多采一些补上，直到整个 batch 装满优势非零的题。这样到了中后期，大量全对的题不会稀释有效批大小、推高梯度方差。它和后面 ScaleRL 的 Zero-variance filtering 不一样。后者只把这些题从 loss 里剔掉，不补采，实际的 batch 会变小。
3. **组内 token 级归约**。2.3 节讲过，原论文式 (8)/(12) 把分母设成组内总 token 数 $$\sum_{i=1}^G \lvert o_i\rvert$$。这样长回答里的每个 token 不会被过度稀释，又长又空的回答也罚得动。
4. **超长截断的处理**。把被截断的样本直接判错，会把思路对、只是没写完的回答误伤成负样本。DAPO 给了两种办法。Overlong Filtering 直接把截断样本的 loss mask 掉。Soft Overlong Punishment 在最大生成上限 $$L_{\max}$$ 之前划出一段宽 $$L_{\mathrm{cache}}$$ 的缓冲带，长度超过 $$L_{\max}-L_{\mathrm{cache}}$$ 以后按线性斜坡扣分，一直扣到 `-1`。[DAPO §4.1](https://arxiv.org/pdf/2503.14476v2#page=8) 和 [verl 配方](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh#L16-L20) 取的不扣分上限是 `16,384`，缓冲 `L_cache = 4,096`，生成上限 `L_max = 20,480`。长度在 16,384 / 18,432 / 20,480 时，长度项分别是 `0 / -0.5 / -1`：

$$
R_{\mathrm{length}}(y) = \frac{(L_{\max}-L_{\mathrm{cache}})-\lvert y\rvert}{L_{\mathrm{cache}}},\qquad L_{\max}-L_{\mathrm{cache}} \lt \lvert y\rvert \le L_{\max}
$$

[DAPO Table 1](https://arxiv.org/pdf/2503.14476v2#page=9) 在 Qwen2.5-32B 底座上报告了 AIME 2024 `avg@32` 的消融，`avg@32` 是重复评测 32 次取均值。消融按固定顺序累加。从 Naive GRPO 的 30 出发，依次加上 Overlong Filtering（36）、Clip-Higher（38）、Soft Overlong（41）、Token-level Loss（42）和 Dynamic Sampling（50）。对照的是 DeepSeek 公布的 R1-Zero-Qwen-32B 成绩 47，训练步数大约是后者的一半。

这个 47 是 DeepSeek 公布的数，R1 论文里标的是 `pass@1`。DAPO 没有说明它有没有用 `avg@32` 重新测。另外，因为是按固定顺序累加，每一步的增量都依赖前面的改动，不能拆成各个组件的独立贡献。

### 4.2 GSPO 把整条回答放在一起比较

[GSPO（arXiv:2507.18071）](https://arxiv.org/pdf/2507.18071#page=3) 认为问题出在重要性比的粒度上。结果奖励是给整条回答的。token 级的重要性比 $$\rho_{i,t}$$ 却在每个位置各算各的比值、各做各的裁剪，序列一长，噪声就越积越多。

MoE 模型里这个问题更明显。GSPO §5.3 在 48 层的 Qwen3-30B-A3B-Base 上测到，每做一次梯度更新，同一条 rollout 上大约有 10% 的激活专家会换掉。同一个 token 在新旧策略下走了不同的专家，token 级的比值就剧烈抖动。在这个模型和配置下，GRPO 基线要配上 Routing Replay 才能正常收敛，也就是把旧策略的路由缓存下来，训练前向时强制重放。

GSPO 改用整条回答的概率比，再按长度开方，也就是取几何平均（式 7）：

$$
s_i(\theta) = \left(\frac{\pi_\theta(o_i\mid q)}{\pi_{\theta_{\mathrm{old}}}(o_i\mid q)}\right)^{1/\lvert o_i\rvert} = \exp\left(\frac{1}{\lvert o_i\rvert}\sum_{t=1}^{\lvert o_i\rvert}\log\frac{\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q,o_{i,\lt t})}\right)
$$

裁剪和目标（式 5）直接作用在 $$s_i(\theta)$$ 上。一条回答要么整条进入梯度，要么整条被截断，回答里所有 token 共用同一个序列级权重。多轮 RL 这类场景需要逐 token 的优势，论文为此另给了 GSPO-token（式 13–14）：

$$
s_{i,t}(\theta) = \mathrm{sg}\big[s_i(\theta)\big]\cdot\frac{\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})}{\mathrm{sg}\big[\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})\big]}
$$

数值上它恒等于 $$s_i(\theta)$$，但反向梯度按每个 token 自己的 $$\hat{A}_{i,t}$$ 加权。

GSPO 的裁剪区间，要把机理和实验设置分开看。按长度对对数比取平均，能抹平单个 token 的随机尖峰。但如果整条序列朝同一个方向偏，均值会把这个偏移原样留下。方差收缩得快不快，取决于各个位置之间的相关性，不能从长度归一化直接推出方差一定按 $$1/\lvert o_i\rvert$$ 衰减。

GSPO 原论文（§5.1）在 Qwen3-30B-A3B-Base 的实验里，把左右裁剪设成 `3e-4` 和 `4e-4`。这比 GRPO 的 `0.2 / 0.27` 窄了将近三个量级。被裁的 token 比例约 15%，远高于 GRPO 的 0.13%（§5.2 图 2）。在这个设置下，不用 Routing Replay 也收敛得更高效。

独立复现的结果不太一样。[ScaleRL 附录 A.17.3（图 20）](https://arxiv.org/pdf/2510.13786v1#page=27) 报告，GSPO 论文默认的 `1e-4` 量级在它的 8B 模型上效果不好，`1e-3` 量级更合适。图 20 的图例里，下界是 `3e-3`，上界试了 `4e-3` 和 `5e-3`，后者拟合略好。附录 A.17.4 还记录了 GSPO 在它的 MoE（Scout）上多次中途发散。所以落地 GSPO 时，裁剪区间要按自己的模型和 off-policy 步数实测着扫。

### 4.3 CISPO 怎样保留被裁掉的梯度

[MiniMax-M1（arXiv:2506.13585，§3.1）](https://arxiv.org/pdf/2506.13585#page=5) 从另一头发现了 PPO/GRPO 裁剪的副作用。他们每采一批数据，要做 16 轮 off-policy 更新。However、Recheck、Wait 和 Aha 这类 token 会触发自我纠错，可它们的初始概率极低。论文说，更新时它们的比值容易偏高，往往第一轮 on-policy 更新之后就被裁掉，后面的 off-policy 更新里不再贡献梯度。

正优势时比值太高，或负优势时比值太低，PPO 的这一项就不再给梯度。CISPO（式 4–5）只把重要性权重截住，让它作为常数（detach）去乘当前 token 的对数概率：

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{\sum_{i=1}^G \lvert o_i\rvert}\sum_{i=1}^{G}\sum_{t=1}^{\lvert o_i\rvert}\mathrm{sg}\Big(\mathrm{clip}\big(\rho_{i,t},\,1-\varepsilon_{\mathrm{low}}^{\mathrm{IS}},\,1+\varepsilon_{\mathrm{high}}^{\mathrm{IS}}\big)\Big)\,\hat{A}_{i,t}\,\log\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})\Bigg]
$$

只要位置有效、优势非零，每个 token 在整个更新周期里都留着梯度。论文承认这会带来轻微的梯度偏差。实现上放开下界，只调上界 $$\varepsilon_{\mathrm{high}}^{\mathrm{IS}}$$。M1 论文没有披露具体数值。后面 ScaleRL 的式 4 直接传绝对上限 `ratio_cap`，附录 A.17 测得取 `4 / 5 / 8` 都不敏感。

在 Qwen2.5-32B-Base 的 AIME 2024 对照上，M1 报告 CISPO 用大约一半的步数追平了 DAPO。

### 4.4 在同一套实验里比较五种目标

把五种目标放在同一份单组张量（`[G, T]`）下写成代码，各家改了哪一行就很清楚。先说几个前置约束。

每条回答至少要有一个有效的响应 token（`mask.sum(1) > 0`）。如果允许空行，要在算组统计之前先滤掉，不然 GRPO 和 GSPO 的除法会出 NaN。`logp_old` 和 `logp_ref` 固定，不带梯度。

所有取指数的操作之前，先用 `masked_fill(mask == 0, 0.0)` 把无效位清零。CISPO 还要在乘权重之前屏蔽原始 `logp` 的无效位，防止 padding 处出现 `0 * inf`，变成 NaN。真实有效 token 上的极端比值，仍然要单独监控。

多道题成批时，DAPO 和 CISPO 的分母在论文公式里是按 prompt 组内汇总的。它和 verl 全局 `token-mean` 的区别见 2.3 节。代码如下：

```python
# logp, logp_old, logp_ref: [G, T]；mask: [G, T]（仅响应 token 为 1，每行至少一个 1）；reward: [G]
log_ratio = (logp - logp_old).masked_fill(mask == 0, 0.0)
ratio = log_ratio.exp()
def ppo_surr(adv, eps_lo, eps_hi):
    return torch.min(ratio * adv[:, None], ratio.clamp(1 - eps_lo, 1 + eps_hi) * adv[:, None])

# 1) GRPO：含本条的总体 std（std==0 时优势归零），带 k3 KL，逐条按自身长度平均
std = reward.std(unbiased=False)
adv_std = torch.zeros_like(reward) if std == 0 else (reward - reward.mean()) / std
log_u = (logp_ref - logp).masked_fill(mask == 0, 0.0)
kl_k3 = log_u.exp() - log_u - 1
loss_grpo = -(((ppo_surr(adv_std, 0.2, 0.2) - beta * kl_k3) * mask).sum(1) / mask.sum(1)).mean()

# 2) Dr. GRPO：仅减组内均值，除以常数 G * max_len
adv_centered = reward - reward.mean()
loss_dr = -(ppo_surr(adv_centered, 0.2, 0.2) * mask).sum() / (G * max_len)

# 3) DAPO：无 KL，非对称裁剪，按组内有效响应 token 总数平均
loss_dapo = -(ppo_surr(adv_std, 0.2, 0.28) * mask).sum() / mask.sum()

# 4) GSPO：序列级几何平均重要性比 s_i，裁剪作用在序列级（论文示例 3e-4 / 4e-4）
seq_ratio = (log_ratio.sum(1) / mask.sum(1)).exp()
loss_gspo = -torch.min(seq_ratio * adv_std, seq_ratio.clamp(1 - 3e-4, 1 + 4e-4) * adv_std).mean()

# 5) CISPO：按 M1 式 (5) 把相对 1 的增量 eps_hi_is 转为绝对上限 ratio_cap（若直接用 ScaleRL 绝对上限 4/5/8，则不再加 1）
ratio_cap = 1.0 + eps_hi_is
w_cispo = ratio.detach().clamp(max=ratio_cap)
valid_logp = logp.masked_fill(mask == 0, 0.0)  # 无效位即使填 -inf，也不会与零权重相乘
loss_cispo = -(w_cispo * adv_std[:, None] * valid_logp).sum() / mask.sum()
```

<div style="overflow-x:auto" markdown="1">

| 方法 | 优势 | 重要性比与裁剪 | 长度归约 | 损失里的 KL | 典型附加机制 |
|---|---|---|---|---|---|
| GRPO | 组均值/标准差 | token 级对称 | 逐条 $$\lvert o_i\rvert$$ | 有（V3.2 修正无偏且去 std） | 无 |
| Dr. GRPO | 仅减组均值 | token 级对称 | 常数 $$G\cdot L_{\max}$$ | 按需设 0 | 无 |
| DAPO | 组均值/标准差 | 非对称 `0.2/0.28` | 组内总 token | 去掉 | 动态采样；超长 mask/软惩罚 |
| GSPO | 组均值/标准差 | 序列级（例 `3e-4/4e-4`） | 序列级内建 | 展示式省略 | 缓解 MoE 抖动；`GSPO-token` |
| CISPO | 组均值/标准差 | detach 裁剪权重 | 组内总 token | 去掉 | 保留低概率反思 token 梯度 |

</div>

五个方法在各自的底座上都有漂亮的曲线。放到一起比，哪些改动最值钱？[ScaleRL（arXiv:2510.13786v1，ICLR 2026）](https://arxiv.org/pdf/2510.13786v1#page=9) 用超过 40 万 GB200 GPU 小时做了一次受控实证。核心消融和留一法跑在 8B 稠密模型上，评测用 Polaris 留出的 1,000 道数学题。它把训练曲线拟合成一个 S 型的缩放公式：

$$
R_C - R_0 = \frac{A - R_0}{1 + (C_{\mathrm{mid}} / C)^B}
$$

其中 $$A$$ 是这个评测集上拟合出来的渐近通过率。独立重复运行的误差大约 $$\pm 0.02$$，它也不能外推成模型能力的绝对上限。$$B$$ 是算力效率指数，$$C_{\mathrm{mid}}$$ 是拿到一半拟合增益需要的 GPU 小时。ScaleRL 的结论要分两层读。

第一层是正向消融，从一个不稳定的基线往上，每次只加一项。基线在 3,500 GPU 小时以后截断率超过 10%，开始失稳。这时好几项改动都会明显抬高 $$A$$。把 LM head 升到 FP32，$$A$$ 从 `0.52` 升到 `0.61`。换成 CISPO/GSPO、用 prompt 级聚合、做零方差过滤、做 No-Positive-Resampling（历史通过率 $$\ge 0.9$$ 的题不再重采），也都抬高了 $$A$$。把 PPO-off-policy-8 换成 PipelineRL-8，主要拉高的是效率 $$B$$。

第二层是完整配方的留一法（[图 7](https://arxiv.org/pdf/2510.13786v1#page=9)），每次跑 16,000 GPU 小时，从完整的 ScaleRL 里逐项撤回。9 组配置自由拟合出来的 $$A$$ 全部落在 `0.590–0.610`，都在 $$\pm 0.02$$ 的误差以内，差别主要在效率上。

固定 $$A = 0.605$$ 同口径比较，完整 ScaleRL 的 `B = 2.01`。撤掉 No-Positive-Resampling 掉到 `1.62`，撤掉零方差过滤掉到 `1.69`，用长度惩罚换掉强制中断掉到 `1.75`，把 CISPO 换回 DAPO 掉到 `1.83`。论文正文另有一处把这组对比写成 `2.01` 对 `1.77`，其实是把固定 $$A$$ 一栏的 `2.01` 和自由拟合一栏的 `1.77` 放在了一起，这里按图 7 同口径比较。再看右侧单独自由拟合的那一列，完整配方和换回 DAPO 的 $$A$$ 都是 `0.610`，达到一半拟合增益却分别要 2,542 和 3,093 GPU 小时，后者多花大约 21.7% 的算力。

两层合起来看，和工程上的直觉是一致的。基线还很脆弱的时候，精度修补、loss 形式和采样过滤决定曲线稳不稳得住。几道防线凑齐、互相兜底以后，撤掉其中一项未必马上拉低渐近点，但走到同一个分数要多花 GPU 小时。

---

## 五、奖励一直涨，模型学到了什么

### 5.1 同一份权重，为什么两边的概率不一样

生成答案的推理引擎已经为每个 token 算过一次概率，训练引擎拿到原文还要再算一次。两次结果对不上，先看中间有没有更新过权重。

1. 权重相同，两个引擎算出来不一样。生成跑在 vLLM / SGLang 上，常开 FP8/FP4 量化、PagedAttention 和异步 batching。反向跑在 Megatron / FSDP 上。即使权重完全相同，算子的归约顺序、精度和 MoE 路由的差别，也会让长推理链上的 $$\pi_{\mathrm{infer}}$$ 和 $$\pi_{\mathrm{train}}$$ 分叉。
2. 权重更新以后，策略本身变了。做多轮 off-policy 更新，或者跨版本做 partial rollout，当前策略 $$\pi_\theta$$ 相对采样策略 $$\pi_{\theta_{\mathrm{old}}}$$ 已经走远了。只用一个引擎，这件事也会发生。

排查的第一步很便宜。固定同一份权重、同一段前缀、同样的温度和 top-p/top-k 截断规则，把采样时落盘的 logprob 和训练端重算的 logprob 直接比一遍，先把引擎差和更新差分开。

还要分清原始的策略分布，和经过 top-p/top-k 截断以后实际采样的分布。[MiMo-V2.6 §6](https://arxiv.org/pdf/2610.11959) 测到，`top-p = 0.97` 时候选集平均不到 5 个 token。被采样器剪掉的支撑集，事后重加权也补不回来。

2025–2026 年的公开工作大致沿四条路线处理这类偏移：

<div style="overflow-x:auto" markdown="1">

| 路线 | 代表做法 | 代价与适用边界 |
|---|---|---|
| 从源头消除 | FP32 LM head（M1 / ScaleRL）；共用 MoE 量化（K3）；QDQ 同步（MiMo-V2.6）；逐位对齐算子（V4） | M1 报告 FP32 LM head 将训推相关性从 `0.9873` 提到 `0.9971`；改动在底层核与精度栈 |
| 重放离散决策 | Keep Routing & Keep Sampling Mask（V3.2）；R3 路由重放 + top-p 候选集重放（MiMo-V2.6）；Routing Replay（GSPO 对照基线） | 存路由与截断掩码、训练前向原样套用，直接对齐离散动作子空间 |
| 重要性修正 | TIS；[CIS（2609.32444）](https://arxiv.org/abs/2609.32444) | 改动集中在 loss 层、接入快，但补不回已被 top-p 剪掉的支撑 |
| 掩码 / 丢弃 | IcePop（Ring-1T）；Off-Policy Sequence Masking（V3.2 式 8–9） | 实现最轻，丢弃过多会浪费采样算力 |

</div>

有几处实现细节容易读混。

- **从源头消除**。[Kimi K3 §4.1.4](https://arxiv.org/pdf/2607.24653#page=14) 的共用量化是 MXFP4 权重加 MXFP8 激活，针对的是 MoE 专家路径，其余非专家组件仍然保留较高的精度。报告明说这样做消除了训推失配。[DeepSeek-V4 §3.3](https://arxiv.org/pdf/2606.19348#page=18) 把预训练、后训练和推理的算子做到了确定性、batch 不变的逐位对齐。原文写的目标是三条管线逐位对齐、训练可复现，还提到这对调试、稳定性分析和后训练行为的一致有帮助。它没有用 RL mismatch 这个说法，效果上同样消除了底层的数值分叉。
- **重放离散决策**。[DeepSeek-V3.2 §3.1](https://arxiv.org/pdf/2512.02556#page=8) 从 V3-0324 起启用 Keep Routing，又加上 Keep Sampling Mask，对齐 top-p/top-k 截断后的子空间。[GSPO §5.3](https://arxiv.org/pdf/2507.18071#page=6) 里，Routing Replay 是 GRPO 对照基线用的，GSPO 在那组实验里可以不用它。MiMo-V2.6 两件事都做了。它用 R3 重放 rollout 时的专家索引，也重放 top-p 的候选集（§6.4）。RL 期间它还冻结了 MoE router，为的是稳住专家负载（§5.4）。冻结 router 的权重本身不等于重放旧路由。输入的隐藏状态变了，路由结果照样可能变。
- **掩码 / 丢弃**。[Ring-1T IcePop](https://arxiv.org/pdf/2510.18855) 把 $$k=\pi_{\mathrm{train}}/\pi_{\mathrm{infer}}\notin[0.5,5]$$ 的 token 梯度置零。[DeepSeek-V3.2 式 (8)–(9)](https://arxiv.org/pdf/2512.02556#page=8) 的 Off-Policy Sequence Masking 条件更窄。只有 $$\hat{A}_i \lt 0$$，并且序列平均散度 $$\frac{1}{\lvert o_i\rvert}\sum_t\log(\pi_{\mathrm{old}}/\pi_\theta) \gt \delta$$ 时，才令 $$M_i = 0$$，离策略的正样本会保留。掩码 $$M_i$$ 只乘在策略代理项上，KL 项留在掩码外面，所以它并没有把整条序列的所有损失清零。

### 5.2 如果把奖励换成随机数

按常理，这样做应该学不到什么。偏偏在一些数学实验里，模型还真能涨分。

[Shao 等（Spurious Rewards，v2）](https://arxiv.org/abs/2506.10947v2) 发现，在一部分 Qwen 的数学设定里，给随机的奖励，甚至给错的奖励，RL 曲线照样能涨。他们追到的原因之一，是这些底座本来就带着一种先验：会写代码式的推理，但并不真的执行代码。GRPO 的裁剪偏差又把这种模式的触发率推高了。奖励本身对不对，反而不关键。换到别的模型家族，同样的假奖励往往就不灵了。

[Wu 等（*Mirage or Method? How Model-Task Alignment Induces Divergent RL Conclusions*）](https://arxiv.org/abs/2508.21188) 把边界说得更清楚。底座在目标任务上的大 $$k$$ `pass@k` 本来就很高时，弱奖励或者格式噪声很容易做出好看的涨分。底座本来够不到，假奖励就完全带不动。

所以验收一次 RLVR 之前，我会先把 `verifier` 版本锁死，再把同家族底座在同一批题上的大 $$k$$ `pass@k` 测出来，当作基线。

![RLVR 归因与排障：前置 Base 对照门禁与三类失控](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-3.png)

*图 4：动任何超参之前先锁 Verifier 版本并测同家族 Base 的 `pass@k`；下方按 KL 飙升、熵下降/多样性排查、长度膨胀三类典型异常拆出信号与对照。*

有了这条基线，才好判断训练中途发生了什么。和[查预训练的 loss spike](/LLM-Training-Pipeline-Part2-Pretrain/)一样，几条曲线放到一起，最有用的信息往往是它们变化的先后顺序。

<div style="overflow-x:auto" markdown="1">

| 现象 | 先盯住的信号 | 快速对照手段 | 优先动这一个开关 |
|---|---|---|---|
| 训推漂移 / 莫名崩塌 | 同权重同前缀下 $$\log\pi_{\mathrm{infer}}$$ 与 $$\log\pi_{\mathrm{train}}$$ 差值；MoE 专家负载 | 冻结权重跑一次前向对账；查 LM head 精度与 top-p mask | 升 LM head 到 FP32、对齐量化，或开 Keep Routing / Sequence Masking |
| KL 飙升 | 逐 token KL 均值；重要性比被裁剪的比例 | 确认 KL 在损失里还是奖励里；确认 $$k_3$$ 是否加了无偏权重；回上一 checkpoint 重放 | 有 KL 项的查系数与 reference；无 KL 路线查裁剪上界与 off-policy 轮数 |
| 熵下降 / 疑似坍缩 | token 熵；同题组内不同最终答案个数；全对/全错组占比 | 按题对照 `pass@1`、大 $$k$$ `pass@k` 与同家族 Base | 裁剪上界、采样温度、动态采样（或换 CISPO），一次改一项 |
| 长度膨胀 | 做对与做错样本的平均长度分别画曲线；截断率 | 同一批 rollout 分别按逐条/组内/全局分母复算损失 | 归约分母；超长 mask / 软惩罚 / 预算覆盖奖励 |
| 奖励曲线跳台阶 | `extract_ok` 跳变；同批历史回答重判不一致率 | 新旧判题器重判同一批落盘输出 | 锁版本，把曲线在改版处断开 |

</div>

这里有一条判断常被说得太简单：策略熵下降，不一定让大 $$k$$ `pass@k` 掉点。单题独立采样时 $$\mathrm{pass}@k = 1 - (1-p)^k$$。假如一道二选一的题，正确率从 `0.6` 升到 `0.9`，策略熵在降，`pass@4` 却从 `0.9744` 升到了 `0.9999`。

真正危险的熵坍缩是另一种情况。模型把多条正确解法压成了唯一的模板，同时把原来偶尔能做对的难题锁死在错误的模式上。所以熵下降只是一条排查线索，要和每道题的 `pass@k`、组内解法的多样性放在一起看，比只盯一条熵曲线可靠得多。

衡量边界的 `pass@k` 通常用 [Chen 等（2021）](https://arxiv.org/abs/2107.03374) 的无偏估计。每道题采 $$n \ge k$$ 条，其中 $$c$$ 条通过。先算从 $$n$$ 条里任取 $$k$$ 条全错的概率，再用 1 减掉（下面片段假定已 `import numpy as np`）：

```python
def pass_at_k(n, c, k):
    # n >= k，n 条采样里 c 条通过；等价于 1 - C(n - c, k) / C(n, k)
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
```

RLVR 只是把底座已有的正确路径提纯了，还是真能把底座的推理边界往外推？2025 年以来有几组实证，值得放在一起读。

- [Yue 等（2025）](https://arxiv.org/abs/2504.13837) 测了多组常见长度的 RLVR 运行。$$k$$ 小的时候 RL 模型大幅领先。$$k$$ 放大到几十、上百，Base 模型的 `pass@k` 追了上来，甚至反超。
- [Qwen3 技术报告 Table 21](https://arxiv.org/pdf/2505.09388#page=21) 在 Qwen3-8B 上，从同一个离线蒸馏的检查点分出两条支线。一条跑 17,920 GPU 小时的 RL，AIME 2024 的主分数从 55.0 升到 67.6，`pass@64` 却停在 90.0 没动。另一条用大模型做 1,800 GPU 小时的 On-Policy 蒸馏，主分数到了 74.4，`pass@64` 也抬到了 93.3。表里只标了括号内是 `pass@64`，主分数的口径没有写，我按单次采样的成绩理解。
- [ProRL（2025）](https://arxiv.org/abs/2505.24864) 给的是另一边的证据。把 RL 的训练步数大幅拉长，保留 KL，周期性地重置 reference，再混进更丰富的多任务，部分任务上的大 $$k$$ `pass@k` 确实超过了原来的 Base。

这几组实验的训练步数、任务多样性和 KL 控制都不一样，谈不上谁证伪了谁。落到自己团队的迭代上，最实用的做法是不再只看 `pass@1`。每次阶段验收，都把 RL 模型和同家族 Base 的大 $$k$$ `pass@k` 画在同一张图上。

---

## 六、多给模型一点时间

到这里，权重可以先不动了。假如还有一倍的推理预算，可以把同一道题再做一次，也可以留给模型检查刚才那份解答。两种做法都可能多答对几道题，用户等的时间却很不一样。

### 6.1 多做几遍，怎样挑出那份对的

多数投票（[self-consistency](https://arxiv.org/abs/2203.11171)）的做法是，对同一道题独立同分布地采 $$N$$ 条，提取最终答案，取众数。只要正确答案是所有候选里唯一的众数，采样足够多，投票就会收敛到它。

举个极端的例子。正确答案的单次概率只有 10%，其余 18 种错答各占 5%，足够分散，投票最后还是会选中正确答案。反过来，如果有一种固定的错误答案比正确答案更常见，采得越多，错得越稳。DeepSeek-R1-Zero 在 AIME 2024 上，单次采样平均 `77.9%`，投票后是 `86.7%`。要知道投票救回的是哪些题，我还想看看每道题得票最多的几个答案。

Best-of-$$N$$ 靠的是一个选择器，可以是可执行的单元测试、规则验证器或者打分模型，由它从 $$N$$ 条候选里挑一条交付。评审时最容易混的一件事，是把 `oracle pass@N` 当成用户实际能拿到的 Best-of-$$N$$ 准确率。两者差多少，要看候选里有真解的时候，选择器选错的概率有多大。假阳性放过错解，假阴性误杀正解，排序规则不合适，都会把差距拉开。

设想一道代码题采了 2 条解。候选 1 是错的，边界条件有 bug，却侥幸通过了不完备的公开单测。候选 2 是真正的正确解，也通过了公开单测。公开单测把两条都判绿，选择器按排序返回了候选 1。在这道题上 `oracle pass@2 = 1`，用户拿到手的交付准确率却是 0。

多数投票，和任意真实选择器下的 Best-of-$$N$$，共用同一个理论上界 `oracle pass@N`。它们两个之间没有固定的高低。这也接上了第五节关于 `pass@k` 的争论。如果 RL 训练出现严重的熵坍缩，把大 $$k$$ 的 `oracle pass@k` 压低了，并行采样的理论上界也跟着缩水。

<div style="overflow-x:auto" markdown="1">

| 策略（以每题 16 条候选为例） | 能否直接交付 | 含义与边界 | 需单独核算的成本 |
|---|---|---|---|
| `pass@1`（单次采样） | 可以 | 直接返回单条回答 | 1× 生成 token，选择成本 0 |
| `oracle pass@16` | 不可以 | 上帝视角：16 条里只要有 1 条真正确就算对 | 依赖事后隐藏真值，线上不存在 |
| 多数投票（Maj@16） | 可以 | 16 条提取离散答案取众数 | 16 条实际总生成 token + 极低提取计数开销 |
| 公开测试 / 规则 / RM 挑一（Best-of-16） | 可以 | 选择器挑 1 条交付；假阳性、误杀与排序都可能让成绩低于 `oracle pass@16` | 16 条实际总生成 token + 16 次沙箱运行或 RM 前向 |

</div>

做线上选型对比时，同样采 16 条候选，不等于总生成 token 预算或者总推理成本相等。不同模型的回答长度分布不同，单 token 的解码成本也不同。实际的总生成 token 数和选择器、沙箱的成本，要并排写进账单。

### 6.2 让模型沿着一条思路多想一会儿

另一条路是控制单条回答的思考深度。前面提到，Kimi K3 在训练期用预算奖励教模型按档位控制长度。纯推理侧也能干预。[s1（2025）](https://arxiv.org/abs/2501.19393) 的预算强制（Budget Forcing）就是一例。想提前收尾，就强制插入思考结束符。想让模型接着想，就压住结束符，再追加一句提示词，比如 `"Wait"`。它只改解码控制，不动模型权重。

![推理时计算的两条路线：并行采样与串行思考](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-5.png)

*图 5：投票和打分挑选都受 `oracle pass@N` 限制，采样数增大时，投票还取决于哪种答案最常见；串行思考逐 token 生成，延迟随长度与解码步耗增长。*

两条路线的延迟结构完全不同。串行思考只能一个 token 接一个 token 地解码，写得越长，等得越久。并行采 $$N$$ 条可以放进同一个 batch 一起跑，但墙钟时间也不是无条件地“等于一条”。它取决于集群的并发余量，取决于 $$N$$ 条里最长那条回答有多长，也取决于 batch 变大以后每步解码的带宽耗时。

[Snell 等（2024）](https://arxiv.org/abs/2408.03314) 的系统实验给了一条实用的选型规律。在中等偏易的题目上，多花推理计算确实能顶替一部分参数规模。碰到模型能力边界以外的最难题，并行也好，串行也好，收益都衰减得很快。

### 6.3 R1-Zero 的第 8,200 步

[DeepSeek-R1-Zero 的训练曲线](https://arxiv.org/pdf/2501.12948v2#page=3)里有个很有意思的地方。第 8,200 步附近，平均回答长度突然涨了一截，AIME 2024 的成绩也跟着涨了。恰好在这一步，团队把单条回答的生成上限从 32,768 放宽到了 65,536 个 token。

假如有前后的两份权重，我想固定题目、采样方式和判题器，让两份模型各跑一遍 32K 和 64K。先看旧模型多出来的 32K 救回了多少道原来被截断的题。然后把两边的生成上限都定在 32K，新模型还能多做对几道？

要是新模型在 32K 以内已经能把原来算错的题做对，我很愿意用它。要是多答对的题全得写到 32K 以后，就得再看一眼实际生成长度。放到只能等一小会儿的产品里，那几道题很可能还是交不了卷。

---

## 参考资料

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (arXiv:2501.12948v2)](https://arxiv.org/abs/2501.12948v2)
- [Tülu 3: Pushing Frontiers in Open Language Model Post-Training (arXiv:2411.15124)](https://arxiv.org/abs/2411.15124)
- [Let's Verify Step by Step (arXiv:2305.20050)](https://arxiv.org/abs/2305.20050)
- [Understanding R1-Zero-Like Training: A Critical Perspective / Dr. GRPO (arXiv:2503.20783)](https://arxiv.org/abs/2503.20783)
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale (arXiv:2503.14476v2)](https://arxiv.org/abs/2503.14476v2)
- [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning (arXiv:2503.09516)](https://arxiv.org/abs/2503.09516)
- [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention / CISPO (arXiv:2506.13585)](https://arxiv.org/abs/2506.13585)
- [Group Sequence Policy Optimization / GSPO (arXiv:2507.18071)](https://arxiv.org/abs/2507.18071)
- [Qwen3 Technical Report (arXiv:2505.09388)](https://arxiv.org/abs/2505.09388)
- [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models (arXiv:2508.06471)](https://arxiv.org/abs/2508.06471)
- [The Art of Scaling Reinforcement Learning Compute for LLMs / ScaleRL (arXiv:2510.13786v1)](https://arxiv.org/abs/2510.13786v1)
- [Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model / Ring-1T, IcePop (arXiv:2510.18855)](https://arxiv.org/abs/2510.18855)
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (arXiv:2512.02556)](https://arxiv.org/abs/2512.02556)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (arXiv:2606.19348)](https://arxiv.org/abs/2606.19348)
- [Kimi K3: Open Frontier Intelligence (arXiv:2607.24653)](https://arxiv.org/abs/2607.24653)
- [Rethinking Training–Inference Mismatch in LLM Reinforcement Learning: Where It Arises and How to Correct It / CIS (arXiv:2609.32444)](https://arxiv.org/abs/2609.32444)
- [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement (arXiv:2610.11959)](https://arxiv.org/abs/2610.11959)
- [verl `core_algos.py` — `agg_loss`](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py)
- [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? (arXiv:2504.13837)](https://arxiv.org/abs/2504.13837)
- [ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models (arXiv:2505.24864)](https://arxiv.org/abs/2505.24864)
- [Spurious Rewards: Rethinking Training Signals in RLVR (arXiv:2506.10947v2)](https://arxiv.org/abs/2506.10947v2)
- [Mirage or Method? How Model-Task Alignment Induces Divergent RL Conclusions (arXiv:2508.21188)](https://arxiv.org/abs/2508.21188)
- [Evaluating Large Language Models Trained on Code (arXiv:2107.03374)](https://arxiv.org/abs/2107.03374)
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models (arXiv:2203.11171)](https://arxiv.org/abs/2203.11171)
- [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters (arXiv:2408.03314)](https://arxiv.org/abs/2408.03314)
- [s1: Simple test-time scaling (arXiv:2501.19393)](https://arxiv.org/abs/2501.19393)
