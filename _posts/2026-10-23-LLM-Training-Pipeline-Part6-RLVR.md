---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（六）：可验证奖励、GRPO，以及三种失控
date: 2026-10-23
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

训练跑到第 8,200 步时，[DeepSeek-R1-Zero](https://arxiv.org/pdf/2501.12948v2#page=3) 的平均回答长度陡然抬升，AIME 2024 曲线也跟着往上跳了一截。同一步里，团队把单条回答的生成上限从 32,768 token 放宽到了 65,536。单看这两条并排上涨的曲线，你能把多少提升归给策略更新，又有多少只是把截断天花板挪高了？

在[偏好对齐](/LLM-Training-Pipeline-Part5-Preference/)里，奖励来自训练出来的神经网络 Reward Model，很容易被策略刷分。到了数学、编程和形式化逻辑任务上，答案对不对、单元测试通不通过可以直接交给程序判别。[Tülu 3](https://arxiv.org/abs/2411.15124) 把这套用可验证规则替代 RM 的设定叫做 **RLVR**（Reinforcement Learning with Verifiable Rewards）。

社区常把 RLVR 和 **GRPO** 当成一件事，但它们解决的不是同一层问题：Tülu 3 的 RLVR 用的是标准 PPO，Critic 还在；[DeepSeekMath](https://arxiv.org/pdf/2402.03300#page=14) 提出 GRPO 省掉了 Critic，奖励却仍来自一个训练出来的 RM；[DeepSeek-V3 §5.2](https://arxiv.org/pdf/2412.19437v1#page=29) 在可验证任务上已经同时用到规则奖励与 GRPO；而 R1-Zero 则是用规则给答案和格式打分，再用 GRPO 更新策略。下面沿着验证器、GRPO 目标函数、工业配方演进、训推失配与排障、以及推理时计算，把这套训练里的关键账目和失效点拆开看清。

<!-- more -->

---

## 一、验证器换掉了 RM，但换不掉信用分配和刷分

### 1.1 稀疏奖励与必须落盘的字段

在二元数学判题或代码测试里，一条几千上万 token 的思维链（CoT）写到最后，只换回一个 0/1 结果奖励；实际训练通常会叠加轻量格式约束，例如 [DeepSeek-R1-Zero 式 (4)](https://arxiv.org/pdf/2501.12948v2#page=4) 将正确性奖励与思考标签格式奖励合并。它绕开了 Bradley-Terry 建模与 RM 打分漂移，代价是整段长推理的中间步骤没有独立梯度，哪一步推对了、哪一步绕了弯路，全被压进结尾的标量里。

既然判题器是一段会持续改版的程序，训练侧就不该只存一个标量 `reward`。每条采样记录落盘时，至少要把判题版本、提取状态、截断标记和采样策略版本一起绑死：

```json
{
  "problem_id": "math-000417", "group_id": 88213, "sample_idx": 5,
  "policy_version": 1840, "verifier": "math_equiv", "verifier_version": "2.3.1",
  "extract_ok": true, "extracted_answer": "\\frac{1}{2}", "reward": 1.0,
  "n_tokens": 2311, "truncated": false, "logp_old_uri": "rollouts/1840/88213-5.npy"
}
```

这些字段在后续排障里各自对应不同的问题：`extract_ok` 和 `reward` 分开记，因为“没按格式提取到答案”和“提取到了但算错了”都得 0 分，修法却完全不同；`truncated` 和 `n_tokens` 分开记，才能区分“模型自己写完了、确实很长”和“撞到长度上限被拦腰截断”；`policy_version` 与 `logp_old_uri` 锁住采样时的行为策略，后面算重要性比和查训推差异都要回这里对账。

### 1.2 判题器自己也会判错

把神经网络换成规则程序，并不保证策略不会钻空子。只要答案提取正则、符号等价判定或单元测试覆盖存在漏洞，强化学习就会在训练中系统性地放大这些假阳性通道；另一头的假阴性则会把正确但写法不同的解法错杀，久而久之把模型训成刻板的格式偏好。

<div style="overflow-x:auto" markdown="1">

| 奖励类型 | 假阳性（错的被判对） | 假阴性（对的被判错） | 至少需要留痕的字段 |
|---|---|---|---|
| 数学最终答案 | 提取到题面数字；最终选错 B，提取器却取了分析中出现的正确选项 A | 等价写法未识别：小数与分数、科学计数法、根式化简 | 提取字符串、`extract_ok`、等价判定规则版本 |
| 代码单元测试 | 测试覆盖不足，对样例特判即通过 | 超时或内存阈值随机器负载抖动；依赖版本漂移 | 测试集版本、沙箱镜像哈希、超时配置、是否重试 |
| 格式奖励 | 标签齐全但正文空洞或胡言乱语 | 多一个换行或空格导致正则不匹配 | 模板版本（须与[第四篇](/LLM-Training-Pipeline-Part4-SFT/)的 chat template 一致） |

</div>

拿贯穿前几篇的单位换算题看一次具体的判题器边界测试。题目是“2.5 bar 等于多少 kPa？”，标准答案为 `250 kPa`。拿下面三类边界输出去跑脆弱的正则判题器，假阳性和假阴性立刻显形：

<div style="overflow-x:auto" markdown="1">

| 候选输出 | 人工判定 | 脆弱正则的误判路径 | 错类与训练后果 |
|---|---|---|---|
| `250.0 kPa` / `2.5 × 10² kPa` / `0.25 MPa` | **正确**（等价数值与压强单位） | 只做字面匹配 `250 kPa` → 判 0 | **假阴性**：逼模型放弃科学计数法或合理单位换算 |
| `250 Pa` / `250 atm` | **错误**（单位换算差 1000 倍或数值错） | 只提取数字 `250`、忽略单位 → 判 1 | **假阳性**：策略很快发现单位不重要，开始随便写单位 |
| `第一步得 250 kPa……因此最终答案是 25 kPa` | **错误**（前后矛盾、最终结论错） | 正则取全文第一个带单位的数 → 判 1 | **假阳性**：策略学会在思考开头撒多个候选值钻空子 |

</div>

判题脚本升级前后，最好先拿新旧两版重判同一批冻结的历史输出，对着人工标注把假阳性率和假阴性率的变化报出来；否则奖励曲线上突然多出来的一个台阶无法归因。代码任务还要守住另一条红线：训练奖励用的测试用例不能和留出评测集共用同一份测试，否则和[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)的数据泄漏没有区别。一旦日志里出现“训练奖励一路飙升，但独立人工或留出评测没动”，第一件事不是调学习率，而是直接从高分 rollout 里抽样读原文——捷径多半藏在判题器的假阳性桶里。

### 1.3 为什么大规模 RL 先放下了过程奖励和树搜索

既然结尾的标量太稀疏，最自然的想法是给中间步骤也打分。[Lightman 等（2023）](https://arxiv.org/abs/2305.20050)证明逐步过程奖励模型（PRM）在重排候选解上优于结果奖励。但 [DeepSeek-R1 v2（附录 G.2）](https://arxiv.org/pdf/2501.12948v2#page=63) 在“不成功的尝试”里解释了为什么没把 PRM 和 MCTS 放进大规模在线 RL：一般推理任务里很难定义统一的细粒度步骤边界，自动判断中间一步是否绝对正确并不可靠，人工标注又很难随训练规模扩展；一旦过程奖励依赖神经网络打分，就会重新撞上奖励模型过优化，外加一套额外 RM 的训练与维护成本。MCTS 同样受限于 token 空间的巨大分支因子和价值网络迭代不稳。这并不代表过程监督或搜索没有价值，只是在他们那轮大规模推理 RL 里，相对纯结果验证器的投入产出比不划算。

所以验证器换掉的是学出来的 RM，“这段推理里究竟哪一步立了功”依然没有直接答案，只是整条回答按同一个结果信号分摊。接下来的 GRPO，就是在这个前提下重新估算优势。

---

## 二、去掉 Critic 之后，GRPO 目标函数里的三处偏差

### 2.1 目标函数与组内基线

标准 PPO 需要额外训练一个和策略差不多大的 Critic 网络来估计状态价值，把回报转换成优势。[DeepSeekMath §4.1.2](https://arxiv.org/pdf/2402.03300#page=14) 提出的 GRPO 去掉了 Critic：对同一道题 $$q$$，用旧策略 $$\pi_{\theta_{\mathrm{old}}}$$ 采样一组 $$G$$ 条回答 $$\{o_1,\dots,o_G\}$$，用**整组（包含当前回答 $$o_i$$ 本身）**奖励的均值和标准差构造相对优势：

$$
\hat{A}_i = \begin{cases}
\dfrac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}, & \mathrm{std}(r_1,\dots,r_G) \gt 0, \\[6pt]
0, & \mathrm{std}(r_1,\dots,r_G) = 0.
\end{cases}
$$

这里不是 Leave-One-Out 基线（像 RLOO 那样只用其余 $$G-1$$ 条估计基线），均值和标准差都把当前条 $$r_i$$ 算在里面；代码实现通常显式判断 `std == 0` 或在分母加一个小常数 $$\epsilon$$ 防止整组同分时除零。记第 $$i$$ 条回答第 $$t$$ 个 token 的重要性比为

$$
\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q, o_{i,\lt t})},
$$

GRPO 要最大化的目标函数是：

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{\lvert o_i\rvert}\sum_{t=1}^{\lvert o_i\rvert}\Big(\min\big(\rho_{i,t}\hat{A}_i,\ \mathrm{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat{A}_i\big)-\beta\,\mathbb{D}_{\mathrm{KL}}^{(i,t)}\big[\pi_\theta\,\Vert\,\pi_{\mathrm{ref}}\big]\Big)\Bigg]
$$

![GRPO 用组内优势，不训练 Critic](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-1.png)

*图 1：沿用[第五篇](/LLM-Training-Pipeline-Part5-Preference/) PPO 的四槽布局。规则 Verifier 只输出标量奖励权重、不反传梯度；Critic 槽留空；冻结 Reference 提供损失里的 KL 约束；旧策略 $$\pi_{\theta_{\mathrm{old}}}$$ 提供重要性比的分母。*

组内均值本质上是题目 $$q$$ 起点处状态价值 $$V(q)$$ 的一次蒙特卡洛估计：省掉了 Critic 的参数、显存和价值函数拟合漂移，换来的代价是每道题必须一次采出一组回答，而且整条回答的所有 token 共用同一个标量优势 $$\hat{A}_i$$。DeepSeekMath 原论文里每题采 64 条，奖励来自同底座训练出来的 RM——它省掉的是 Critic，不是 RM。

### 2.2 损失里的 KL，以及 $$k_3$$ 估计器的梯度方向

在[第五篇](/LLM-Training-Pipeline-Part5-Preference/)的 PPO-RLHF 里，KL 惩罚通常折进逐 token 奖励里，写成 $$-\beta\log\big(\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{\lt t})/\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})\big)$$，以不带梯度的标量形式进入回报与 GAE，最终经由 Critic 和 score function 影响更新。GRPO 换了写法，把相对 $$\pi_{\mathrm{ref}}$$ 的 KL 直接作为损失项，用 [Schulman（2020）](http://joschu.net/blog/kl-approx.html) 的 $$k_3$$ 估计器逐 token 计算。记 $$u_{i,t} = \pi_{\mathrm{ref}}(o_{i,t}\mid q, o_{i,\lt t})/\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})$$：

$$
\mathbb{D}_{\mathrm{KL}}^{(i,t)} \approx k_3(u_{i,t}) = u_{i,t} - \log u_{i,t} - 1
$$

$$k_3$$ 对任意 $$u \gt 0$$ 恒非负，在 $$\pi_\theta = \pi_{\mathrm{ref}}$$ 时取零；在固定前缀、共同支撑集下，按当前分布 $$p = \pi_\theta$$ 采样时，$$k_3$$ 本身的**期望值**确实等于反向 KL $$\mathrm{KL}(p\,\Vert\,q)$$（记 $$q = \pi_{\mathrm{ref}}$$）。

但训练时真正推动参数更新的是**梯度**，不是估计值本身。固定当前前缀与采出的样本，只对 $$k_3$$ 求导而不对采样分布 $$p$$ 求 score-function 梯度，再按 $$p$$ 取期望：

$$
\mathbb{E}_{y\sim p}\big[\nabla_\theta k_3(q(y)/p(y))\big] = \sum_y p(y)\,\Big(1 - \frac{q(y)}{p(y)}\Big)\nabla_\theta\log p(y) = -\sum_y q(y)\nabla_\theta\log p(y) = \nabla_\theta \mathrm{KL}(q\,\Vert\,p)
$$

也就是说，即便在严格 on-policy（$$b = p$$）条件下，按 $$p$$ 采样、固定样本后只对 $$k_3$$ 求导，期望落到的是**前向 KL $$\mathrm{KL}(\pi_{\mathrm{ref}}\,\Vert\,\pi_\theta)$$** 的梯度，而不是目标里想约束的反向 KL $$\mathrm{KL}(\pi_\theta\,\Vert\,\pi_{\mathrm{ref}})$$。[DeepSeek-V3.2 §3.1（式 7）](https://arxiv.org/pdf/2512.02556#page=7) 明确指出了这一问题在放大 RL 后的后果：当当前策略给某个采样 token 的概率远低于参考模型（$$\pi_\theta \ll \pi_{\mathrm{ref}}$$）时，$$k_3$$ 的梯度会产生不成比例的、无界的大权重，把更新拉成高噪声尖峰。

V3.2 的修法非常干净——在 $$k_3$$ 前面乘上当前策略与旧策略的重要性比，得到 **Unbiased KL Estimate**：

$$
\mathbb{D}_{\mathrm{KL}}^{\mathrm{unbiased}}(o_{i,t}) = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q, o_{i,\lt t})}\left(\frac{\pi_{\mathrm{ref}}(o_{i,t}\mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})} - \log\frac{\pi_{\mathrm{ref}}(o_{i,t}\mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})} - 1\right)
$$

这里有一个极容易写错的实现前提：**前面的比值 $$\pi_\theta/\pi_{\theta_{\mathrm{old}}}$$ 必须保留梯度，不能加 stop-gradient**（不要把后面 CISPO 对重要性权重做 detach 的习惯搬到这里）。只有让比值参与求导，乘积规则才把缺失的 score-function 项补回来：在固定前缀下对旧策略 $$b = \pi_{\theta_{\mathrm{old}}}$$ 取期望，$$\mathbb{E}_{y\sim b}[\nabla_\theta((p/b)\,k_3)]$$ 才严格回到反向 KL 的精确梯度 $$\nabla_\theta\mathrm{KL}(p\,\Vert\,q)$$（它保证的是固定前缀下这一步的逐 token 反向 KL 梯度无偏，并不外推到整条轨迹前缀分布的变化）。

可以用一个二分类单步算例直接验算（这组 KL 导数、后面的归约权重以及 DAPO/CISPO 算例均可由仓库脚本 [scripts/verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 一键复算）：设当前策略 $$p = \mathrm{sigmoid}(z) = 0.8$$，参考模型 $$q = 0.5$$。反向 KL $$\mathrm{KL}(p\,\Vert\,q)$$ 对 logit $$z$$ 的精确导数是 $$0.221807$$，前向 KL $$\mathrm{KL}(q\,\Vert\,p)$$ 对 $$z$$ 的精确导数是 $$0.3$$。按 $$p=0.8$$ 固定采样权重直接对 $$k_3$$ 求导，期望导数恰好是 **`0.3`**（落到了前向 KL 上）；改按旧策略 $$b=0.6$$ 采样并对 $$(p/b)\,k_3$$ 保留梯度求导，期望导数严格回到 **`0.221807`**。

V3.2 还发现，不同任务需要的 KL 强度差别很大。数学推理只用很弱的 KL，甚至直接去掉，效果往往更好。更早的 [DAPO §2.3](https://arxiv.org/pdf/2503.14476v2#page=3) 也去掉了 KL 项。作者给出的理由是，训练长推理链时，策略本就需要明显偏离初始模型。读配置时，先分清动的是 PPO 奖励里的 KL，还是 GRPO 损失里的 KL。

### 2.3 两个分母：难度偏差与长度偏差

除了 KL 估计器，GRPO 目标函数里还藏着两个随样本波动的分母：组内标准差 $$\mathrm{std}(r)$$，和每条回答自己的长度 $$\lvert o_i\rvert$$。[Liu 等（Dr. GRPO）](https://arxiv.org/abs/2503.20783) 把它们拆成**问题难度偏差**和**回答长度偏差**。

先看组内标准差。设 0/1 奖励下组内做对比例为 $$p$$，用总体标准差 $$\sqrt{p(1-p)}$$ 归一化后，做对回答的优势为 $$\sqrt{(1-p)/p}$$，做错回答为 $$-\sqrt{p/(1-p)}$$。取 $$G=16$$：

- **只做对 1 条**：这一条的优势被放大到 **+3.87**，其余 15 条各为 **−0.26**；
- **做对 8 条**：正负各 **±1.00**；
- **做对 15 条**：唯一做错的那条被放大到 **−3.87**。

标准化之后，只要组内既有对又有错，组内优势的平方和就恒等于 $$G$$；不做标准化时是 $$G\,p(1-p)$$，天然在 $$p=1/2$$ 处取峰值、往两端平滑衰减。因此除以标准差把“几乎全对”和“几乎全错”的边缘题，在优势量级上拉平到了和 $$p=1/2$$ 题目同一档（实际参数更新还会受裁剪、长度归约和各 token 对数概率梯度影响，不能直接说各题梯度权重绝对相同）。当整组全对或全错时，奖励优势 $$\hat{A}_i = 0$$，策略收益项不产生梯度——但只要损失里仍保留相对 $$\pi_{\mathrm{ref}}$$ 的 KL 项，**总梯度仍可能非零**（仅当恰好采到的 token 满足 $$\pi_\theta = \pi_{\mathrm{ref}}$$ 时单样本 $$k_3$$ 导数才为零）。

再看回答长度分母。原版 GRPO 里每个未裁剪 token 乘的系数是 $$\hat{A}_i / \lvert o_i\rvert$$。在**同一个混合组内、优势非零且同号同值、且未触发裁剪**的前提下，一条 200 token 的回答每个 token 权重是 2,000 token 回答的 10 倍：做对的里面短回答更吃香，做错的里面长回答受罚反而更轻。于是目标函数天然给“做对写短、做错写长”留了斜坡——这和[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)的分布式梯度归一化、[第四篇](/LLM-Training-Pipeline-Part4-SFT/)的 SFT 有效 token 分母是同一类问题：分母跟着样本长度走时，训练曲线里的长度变化未必是能力演化。

![GRPO 的两个分母：组内标准差和回答长度](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-4.png)

*图 2：上半部分用 0/1 奖励、总体标准差、$$G=16$$ 的算术展示两个分母带来的权重倾斜；下半部分并列原版 GRPO、DAPO（论文组内归约）与 Dr. GRPO 三种分母写法。*

工程实现里对“token 级归约”还有一层极容易混淆的口径差：**按 prompt 组内总 token 归约**，和**跨整个 batch 的全局有效 token 归约**，并不等价。构造一个两题各采两条的算例就能一眼看清三者的差别——设题目 A 两条回答长度为 `(100, 900)`（合计 1,000 token），题目 B 两条长度为 `(2000, 2000)`（合计 4,000 token）。下表列出不计优势、裁剪与梯度方向时，乘到各条回答平均 token 损失上的权重占比：

<div style="overflow-x:auto" markdown="1">

| 归约口径 | $$A_1$$（100） | $$A_2$$（900） | $$B_1$$（2000） | $$B_2$$（2000） | 题 A / 题 B |
|---|---:|---:|---:|---:|---:|
| 逐条平均（GRPO 原式） | 25% | 25% | 25% | 25% | **50% / 50%** |
| 组内 token 均分（[DAPO 式 12](https://arxiv.org/pdf/2503.14476v2#page=6)） | 5% | 45% | 25% | 25% | **50% / 50%** |
| 全 batch 有效 token（[verl `token-mean`](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py)） | 2% | 18% | 40% | 40% | **20% / 80%** |

</div>

只看最后两列就会发现：DAPO 论文式 (8)/(12) 把 $$\frac{1}{\sum_{i=1}^G \lvert o_i\rvert}$$ 写在题目期望 $$\mathbb{E}_{(q,a)}$$ 里面，所以它改变的是**同一道题内部**长短回答的相对权重（$$A_1:A_2 = 1:9$$），而题目 A 和题目 B 的总权重依然各占 50%；换成按整个 mini-batch 全局有效 token 数归约（如 verl 的 `token-mean`）时，整体回答更长的题目 B 直接拿走了 80% 的总权重。核对论文和开源实现时，先看分母到底求和到“单条”、“单组”还是“全局 batch”。

### 2.4 组大小 $$G$$ 的采样账、长尾等待与成本花在哪

既然整组全对或全错时奖励优势为零，拍板组大小 $$G$$ 时直觉往往倾向把 $$G$$ 调大，觉得多采几条更容易撞出混合组。把总采样预算锁死算一遍，结论并不单调。假设同题 $$G$$ 次独立采样、单次通过率为 $$p$$、0/1 奖励，出现“既有对又有错”混合组的概率为

$$
P(\text{mixed}) = 1 - p^{G} - (1-p)^{G}
$$

取一道较难的题 $$p = 0.2$$，在总预算固定为 **80 条等长 rollout** 的假设下对比 $$G=4$$ 与 $$G=8$$：

<div style="overflow-x:auto" markdown="1">

| 组大小 $$G$$ | 单题出现混合组的概率 | 80 条预算覆盖题数 | 期望有效混合组数 | 进入更新的轨迹占比 |
|---:|---:|---:|---:|---:|
| 4 | 58.9% | 20 题 | **约 11.8 组** | 58.9%（约 47.1 条） |
| 8 | 83.2% | 10 题 | **约 8.3 组** | 83.2%（约 66.6 条） |

</div>

把 $$G$$ 从 4 翻倍到 8，单题命中混合组的比例从 58.9% 涨到 83.2%，进入梯度的轨迹变多，但题面覆盖砍了一半，期望拿到有效信号的独立题目数反倒从 11.8 题掉到 8.3 题。这和后面 [ScaleRL](https://arxiv.org/pdf/2510.13786v1) 在总 batch 固定时的观测一致：每题采 8/16/24/32 条只是二阶调节，真正拖垮吞吐的往往是生成长度的长尾分布。

放开“等长”假设后，真实账本必须同时盯住三件事：每步采样引擎吐出的总生成 token 数、被全同组丢弃的推理 token 占比，以及因为最慢那条超长 CoT 卡住整步同步而空转的 GPU 时间。为了拆开长尾等待，[Kimi K3 §4.1.2](https://arxiv.org/pdf/2607.24653#page=13) 沿用了 Kimi k1.5 的 **partial rollout**：$$N$$ 道题各采 $$K$$ 条，完成 $$\lambda NK$$ 条（即比例达到 $$\lambda$$）时暂停其余未完成生成，下一轮优先续跑，等同一道题的 $$K$$ 条全部收齐再送进训练。因为暂停后的轨迹可能跨策略版本续跑，它也直接把离策略陈旧度带进了第五节要处理的训练-推理偏移问题。另一边，[DeepSeek-V4 §5.2.3（p.34–35）](https://arxiv.org/pdf/2606.19348#page=34) 在可抢占的 rollout 服务里用 token 级预写日志（WAL）保存现场，明确指出：**被中断的未完成请求如果直接丢弃并重新随机采样，在数学上是错的**——短回答更容易在中断前跑完，重新随机采样会系统性地压低长回答的比例（报告第 35 页另单独注明，确定性同种子重放属于例外）。

大规模 RL 里钱到底花在哪？小米 LLM-Core 在 [MiMo-V2.6 技术报告（arXiv:2610.11959，图 3）](https://arxiv.org/pdf/2610.11959#page=8) 里给过一次罕见的公开拆分：MiMo-V2.6-Pro 的 RL 阶段总成本 260 万美元，其中 **rollout 占 43.8%、训练梯度占 43.5%、grader 占 12.7%**；Flash 版本总成本 90 万美元，三项分别为 **44.9%、40.9%、14.2%**（partial rollout 跨更新重建 KV cache 的重算开销记在 rollout 里）。这只是单一团队单套架构下的账单，不能外推成行业常数，但它足以打破“RL 只有前反向贵”的旧直觉：采样与判题合计已经吃掉一半以上的算力开销。

---

## 三、从 DeepSeek-R1 到 V4 与 K3：工业界推理 RL 配方怎样演进

### 3.1 DeepSeek-R1：多阶段交替，而不是“纯 RL 一步到位”

提到推理 RL，最容易被传歪的案例就是 DeepSeek-R1。按照 2026 年修订的 [DeepSeek-R1 v2（§2.3）](https://arxiv.org/pdf/2501.12948v2#page=4)，不经过 SFT 冷启动、直接在 V3-Base 上做规则 RL 的 **R1-Zero**，把 AIME 2024 平均 `pass@1` 从 15.6% 推到了 **77.9%**（早期 v1 报告为 71.0%），加上自一致性多数投票达到 **86.7%**（图 1 标为 `cons@16`，附录 D.1 另报告了 `cons@64` 的实验），训练中自然出现了反思与回溯。但 R1-Zero 存在明显的可读性差与中英混杂问题，它是一条验证可行性的探路支线，并没有作为最终模型交付。

![DeepSeek-R1 不是单段 GRPO：R1-Zero 支线与正式多阶段配方](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-2.png)

*图 3：上方是直接在 Base 上跑规则 RL 的 R1-Zero 支线；下方是正式的 R1 多阶段交替配方。注意第 4 格第二轮 SFT 的权重直接重启自 V3-Base，第 2 步的推理 RL 在这里充当的是高质量轨迹生成器，而不是直接把权重往下传。*

论文正式交付的 R1 拆成四个核心步骤（图 3 把拒绝采样和二轮 SFT 拆开，画成五格）：

<div style="overflow-x:auto" markdown="1">

| 阶段 | 输入与权重起点 | 做什么 | 修的是什么 |
|---|---|---|---|
| 1. 冷启动 SFT | 几千条人工后处理的可读长 CoT；起点 V3-Base | SFT 对齐“思考过程 + 总结”格式 | 解决 R1-Zero 可读性差，让 RL 不必从零摸索格式 |
| 2. 推理导向 RL | 数学、代码、逻辑等可验证题；起点冷启动模型 | 规则验证器 RL + 语言一致性奖励 | 拉升推理能力，压制中英混杂（消融显示加语言一致性会带来轻微掉点） |
| 3. 拒绝采样与二轮 SFT | 约 60 万条 RL 生成推理样本 + 约 20 万条非推理样本；**权重回到 V3-Base** | 过滤语言混杂、过长段落与乱入代码块，重新训 **2–3 个 epoch**（[v2 附录 B.4.2](https://arxiv.org/pdf/2501.12948v2#page=35)） | 修复只会做题、通用写作和问答退化的问题 |
| 4. 全场景 RL | 推理题与一般开放 prompt 混合；起点二轮 SFT 模型 | 推理题沿用规则奖励，一般场景重新引入 RM（有用性只评最终总结，安全性评整段含 CoT） | 兼顾推理与有用性、安全 |

</div>

有两处细节最容易被“纯 RL 叙事”忽略：第一，阶段 3 是**拿着 RL 产出的轨迹回到 V3-Base 上重训 SFT**，这正是[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)总图里最典型的模块回流；第二，即使在 R1 自己的管线里，规则验证器也没有包打天下——[v2 附录 B.3.3](https://arxiv.org/pdf/2501.12948v2#page=26) 披露部分拒绝采样样本借助 DeepSeek-V3 模型本身做裁判打分，阶段 4 的通用场景更是请回了神经网络 RM。

### 3.2 2025–2026 的路线分化：统一混合 RL，还是“专家 RL + On-Policy 蒸馏”

沿着 2025–2026 年开放权重模型的技术报告往后看，后训练架构出现了一条清晰的新分岔——**多领域能力究竟要不要在一个统一的混合 RL 阶段里一起训出来？**

<div style="overflow-x:auto" markdown="1">

| 模型（arXiv 首版月份） | 专家阶段 | 合并方式 | 统一 Mixed RL |
|---|---|---|---|
| [GLM-4.5](https://arxiv.org/abs/2508.06471)（2025-08） | 3 个领域专家 | 离线 self-distillation SFT | 无 |
| [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)（2025-12） | 多领域专家 | 离线专家蒸馏 | **有**（预算 >10% 预训练） |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348)（2026-04） | 十余专家（SFT+GRPO） | 全词表 OPD | **取消**（被 OPD 替代） |
| [Kimi K3](https://arxiv.org/abs/2607.24653)（2026-07） | 9 专家（3 领域×3 档） | 标量对数比 MOPD | 报告无该阶段 |
| [MiMo-V2.6](https://arxiv.org/abs/2610.11959)（2026-10） | 有领域专家 | MOPD2 | **有**（放在 MOPD2 之前） |

</div>

V3.2 曾把推理、Agent 与人类对齐合并进一个统一 RL 阶段以避免多阶段遗忘，整个后训练/RL 算力预算超过预训练成本的 10%；到了 V4 和 K3，两家转向“先分头把垂直领域和思考档位的 RL 专家训透，再用 On-Policy 蒸馏把多个专家合并回统一模型”（V4 §5.1 明确称混合 RL 被 OPD 完整取代，但报告讨论的是训练目标，并不保证每个子任务绝对无损）。这并非行业一刀切——MiMo-V2.6 依然先跑 mixed RL，再接 MOPD2 进一步合并提纯。具体怎么用 On-Policy 蒸馏把专家或多档能力收进同一个模型，会在[第八篇](/LLM-Training-Pipeline-Part8-Distill-Eval/)专门展开。

同期的另一条工程演化，是**思考长度控制与长度课程的选择**：

- **推理强度预算奖励**：[Kimi K3 §4.1.2](https://arxiv.org/pdf/2607.24653#page=13) 为每道题从冷启动模型测出初始基线预算 $$b_0(x)$$，在 RL 中只要轨迹消耗的 token 数 $$T(y)$$ 超过 $$\tau\cdot b_0(x)$$（通用题计思考 token，Agent 题计累计输出含工具参数），直接把任务奖励覆盖为 `-1`；训练时先跑大 $$\tau$$ 得到 `max` 专家，再逐步退火降低 $$\tau$$ 训出 `high` 和 `low` 两档。
- **渐进长度课程的分歧**：[MiniMax-M1 §5](https://arxiv.org/pdf/2506.13585#page=12) 从 40K 起跑 RL，等困惑度收敛且 P99 长度逼近上限时，按 40K → 48K → 56K → 64K → 72K → 80K 分阶段扩窗。为防止不断重复，[§3.2](https://arxiv.org/pdf/2506.13585#page=8) 还设了一条提前终止规则，连续 3,000 个 token 的概率都高于 0.99 时停止生成。[GLM-4.5 §3.2（图 6）](https://arxiv.org/pdf/2508.06471#page=8) 在小实验模型上对照 DeepScaleR 式的渐进课程（16K→32K→48K→64K）测出相反结果——在 SFT 已覆盖 64K 的前提下，直接单阶段 64K RL 在 AIME 2024 `AVG@32` 上拿到 **83.4%**，高于多阶段渐进的 **80.6%**，原文认为短窗口 RL 会让模型忘掉长输出习惯。M1 报告（§2.2）并未披露其 SFT 输出长度分布，所以“起点覆盖长度不同导致两家做法相反”目前只能算一种待验证的解释；可以确定的是，渐进扩长度并不是放之四海而皆准的默认配方。

---

## 四、GRPO 之后：Dr. GRPO、DAPO、GSPO、CISPO 各自修的是哪一项

2025 年以来，针对 GRPO 的 KL、分母、裁剪和重要性比层级，出现了几套代表性变体。拆开目标函数看，它们各自修改的位置很清晰。

### 4.1 Dr. GRPO 与 DAPO：修分母、拆裁剪、滤零梯度

**[Dr. GRPO](https://arxiv.org/abs/2503.20783)** 直接拿掉了 2.3 节算出的两个分母：优势只减组内均值 $$\tilde{A}_i = r_i - \mathrm{mean}(r)$$（不除以标准差），归约分母换成常数 $$G\cdot L_{\max}$$（不随回答长度变动），从根上切断难度偏差与长度偏差。

**[DAPO](https://arxiv.org/pdf/2503.14476v2#page=4)** 去掉了损失里的 KL 项，再叠加四项改动：

$$
\mathcal{J}_{\mathrm{DAPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{\sum_{i=1}^{G}\lvert o_i\rvert}\sum_{i=1}^{G}\sum_{t=1}^{\lvert o_i\rvert}\min\big(\rho_{i,t}\hat{A}_i,\ \mathrm{clip}(\rho_{i,t},1-\varepsilon_{\mathrm{low}},1+\varepsilon_{\mathrm{high}})\hat{A}_i\big)\Bigg],\quad \text{s.t. } 0 \lt \big\lvert\{o_i\text{ 正确}\}\big\rvert \lt G
$$

1. **Clip-Higher（$$\varepsilon_{\mathrm{low}}=0.2, \varepsilon_{\mathrm{high}}=0.28$$）**：裁剪改变的是代理目标在哪一段进入**梯度为零的平台区**，而不是给策略加上硬上限（共享参数、其他样本梯度和优化器动量仍可能把某些位置的**概率比 $$\rho_{i,t}$$** 推过 $$1+\varepsilon$$）。在对称裁剪 `0.2` 下，正优势时一个高概率 token（如旧概率 `0.9`，最大可能比值仅 $$1/0.9 \approx 1.11$$）根本碰不到 `1.2` 的上侧平台，可以一路被推向 1；而一个低概率探索 token（如旧概率 `0.01`）超过 `0.012` 就进入零梯度平台区（DAPO 观测到被上界截断的 token 概率大多 `< 0.2`）。把上界放宽到 `0.28` 是把低概率正向探索的平台往外推，同时保持下界 `0.2` 不变，避免负优势触发下侧平台之前把低概率 token 一次压死。
2. **动态采样（Dynamic Sampling）**：把整组全对或全错的题过滤掉、多采补齐，直到整个 batch 装满有非零优势的题，防止中后期大量全对题稀释有效批大小、推高梯度方差。（它与后面 ScaleRL 的 Zero-variance filtering 有区别：后者只从 loss 剔除而不补采，实际 batch 会变小。）
3. **组内 Token 级归约**：如 2.3 节所示，原论文式 (8)/(12) 将分母设为组内总 token 数 $$\sum_{i=1}^G \lvert o_i\rvert$$，避免长回答内部每个 token 被过度稀释、长废话罚不动。
4. **超长截断处理**：把被截断的样本直接判错会把“思路对、没写完”误伤成负样本。DAPO 给了两种处理：Overlong Filtering 直接 mask 掉截断样本的 loss；Soft Overlong Punishment 在最大生成上限 $$L_{\max}$$ 之前划出宽度为 $$L_{\mathrm{cache}}$$ 的缓冲带，超过 $$L_{\max}-L_{\mathrm{cache}}$$ 后按线性斜坡扣分直到 `-1`（[DAPO §4.1](https://arxiv.org/pdf/2503.14476v2#page=8) 与 [verl 配方](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh#L16-L20) 取不扣分目标上限 `16,384`、缓冲 `L_cache = 4,096`、生成上限 **`L_max = 20,480`**，对应在 16,384 / 18,432 / 20,480 处长度项分别为 `0 / -0.5 / -1`）：

$$
R_{\mathrm{length}}(y) = \frac{(L_{\max}-L_{\mathrm{cache}})-\lvert y\rvert}{L_{\mathrm{cache}}},\qquad L_{\max}-L_{\mathrm{cache}} \lt \lvert y\rvert \le L_{\max}
$$

在 Qwen2.5-32B 底座上，[DAPO Table 1](https://arxiv.org/pdf/2503.14476v2#page=9) 报告了 AIME 2024 `avg@32`（重复评测 32 次取均值）的固定顺序累加消融：从 Naive GRPO 的 **30** 出发，依次叠加 Overlong Filtering（**36**）、Clip-Higher（**38**）、Soft Overlong（**41**）、Token-level Loss（**42**）和 Dynamic Sampling（**50**）；对照 DeepSeek 公布的 R1-Zero-Qwen-32B 成绩 **47**（该 47 为 DeepSeek 公布值，并非 DAPO 用 `avg@32` 重新复测），训练步数约为后者的一半。因为是固定顺序累加消融，每一步增量依赖前置改动，不能机械拆成各组件的独立贡献。

### 4.2 GSPO：把重要性比抬到序列级

[GSPO（arXiv:2507.18071）](https://arxiv.org/pdf/2507.18071#page=3) 认为问题出在重要性比的粒度上：结果奖励给在整条回答上，token 级重要性比 $$\rho_{i,t}$$ 却在每个位置各自算比值、各自裁剪，长序列下噪声不断累积。在 MoE 模型里这件事尤其明显——GSPO §5.3 在 48 层的 Qwen3-30B-A3B-Base 上测到，每次梯度更新后同一条 rollout 上大约 **10% 的激活专家会换人**，同一个 token 在新旧策略下走过不同专家导致 token 级比值剧烈抖动；在该模型与配置下，GRPO 基线需要配 **Routing Replay**（缓存旧策略路由并在训练前向强行重放）才能正常收敛。

GSPO 改用整条回答的概率比按长度开方（几何平均，式 7）：

$$
s_i(\theta) = \left(\frac{\pi_\theta(o_i\mid q)}{\pi_{\theta_{\mathrm{old}}}(o_i\mid q)}\right)^{1/\lvert o_i\rvert} = \exp\left(\frac{1}{\lvert o_i\rvert}\sum_{t=1}^{\lvert o_i\rvert}\log\frac{\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q,o_{i,\lt t})}\right)
$$

裁剪与目标（式 5）直接作用在 $$s_i(\theta)$$ 上，一条回答要么整条进入梯度、要么整条被截断，整条回答内所有 token 共享同一个序列级权重。若要兼容多轮 RL 等逐 token 优势场景，论文另给出 **GSPO-token**（式 13–14）：

$$
s_{i,t}(\theta) = \mathrm{sg}\big[s_i(\theta)\big]\cdot\frac{\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})}{\mathrm{sg}\big[\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})\big]}
$$

数值上它恒等于 $$s_i(\theta)$$，但反向梯度按每个 token 自己的 $$\hat{A}_{i,t}$$ 加权。

关于 GSPO 的裁剪区间，要分清机理与实验设置。按长度对对数比取平均能平滑单个 token 的随机尖峰，但**如果整条序列共享同一方向的偏移，均值会原样保留它，方差是否快速收缩取决于各位置间的相关性**，不能从长度归一化直接推出方差必按 $$1/\lvert o_i\rvert$$ 衰减。在 GSPO 原论文（§5.1）的 Qwen3-30B-A3B-Base 实验里，团队将左右裁剪设为 **`3e-4` 和 `4e-4`**（比 GRPO 的 `0.2 / 0.27` 窄近三个量级，被裁 token 比例约 15%，远高于 GRPO 的 0.13%），在该设置下省掉 Routing Replay 依然收敛更高效。但独立复现给出了另一面：[ScaleRL 附录 A.17.3（图 20）](https://arxiv.org/pdf/2510.13786v1#page=27) 报告 `1e-4` 量级在其设置下不好用，改用下界 `3e-3` 配上界 `4e-3` 或 `5e-3` 才跑起来，且附录 A.17.4 记录 GSPO 在其 MoE（Scout）上多次中途发散。落地 GSPO 时，裁剪区间须按自己的模型和 off-policy 步数实测扫描。

### 4.3 CISPO：不杀反思 token 的梯度

[MiniMax-M1（arXiv:2506.13585，§3.1）](https://arxiv.org/pdf/2506.13585#page=5) 从另一侧发现了 PPO/GRPO 裁剪的副作用：他们每采一批数据要做 16 轮 off-policy 更新，像 However、Recheck、Wait 和 Aha 这类触发自我纠错的低概率反思 token，初始概率极低，在正优势方向上往往第一轮更新后比值就越过上界，之后十多轮直接落入零梯度平台区。

CISPO（式 4–5）不再用 PPO 的 `min` 把对应方向越界的 token 梯度清零，而是**只对 detach 掉的重要性权重本身做裁剪**：

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta) = \mathbb{E}\Bigg[\frac{1}{\sum_{i=1}^G \lvert o_i\rvert}\sum_{i=1}^{G}\sum_{t=1}^{\lvert o_i\rvert}\mathrm{sg}\Big(\mathrm{clip}\big(\rho_{i,t},\,1-\varepsilon_{\mathrm{low}}^{\mathrm{IS}},\,1+\varepsilon_{\mathrm{high}}^{\mathrm{IS}}\big)\Big)\,\hat{A}_{i,t}\,\log\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})\Bigg]
$$

只要位置有效且优势非零，每个 token 在整个更新周期里都保留梯度（论文坦承这会引入轻微的梯度偏差），实现上放开下界、只调上界 $$\varepsilon_{\mathrm{high}}^{\mathrm{IS}}$$（M1 论文未披露具体数值；后面 ScaleRL 式 4 直接传绝对上限 `ratio_cap`，在附录 A.17 测得取 `4 / 5 / 8` 均不敏感）。在 Qwen2.5-32B-Base 的 AIME 2024 对照上，M1 报告 CISPO 用约一半步数追平 DAPO。

### 4.4 五种目标并排对照，以及 ScaleRL 的实证裁判

把五种目标放在同一份单组张量（`[G, T]`）下写成代码，各家到底改了哪一行一目了然。前置约束：每条回答至少含一个有效响应 token（`mask.sum(1) > 0`；若允许空行，须在算组统计前先过滤，否则 GRPO/GSPO 除法会产生 NaN），`logp_old` 与 `logp_ref` 固定且无梯度；所有取指数操作之前都先用 `masked_fill(mask == 0, 0.0)` 清零无效位，CISPO 还要在乘权重前屏蔽原始 `logp` 的无效位，防止 padding 处出现 `0 * inf` 产生 NaN（真实有效 token 上的极端比值仍需单独监控）。多题成批时，DAPO/CISPO 的分母在论文式里是按 prompt 组内汇总，与 verl 全局 `token-mean` 的区别见 2.3 节：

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
| **GRPO** | 组均值/标准差 | token 级对称 | 逐条 $$\lvert o_i\rvert$$ | 有（V3.2 修正无偏且去 std） | 无 |
| **Dr. GRPO** | 仅减组均值 | token 级对称 | 常数 $$G\cdot L_{\max}$$ | 按需设 0 | 无 |
| **DAPO** | 组均值/标准差 | 非对称 `0.2/0.28` | 组内总 token | 去掉 | 动态采样；超长 mask/软惩罚 |
| **GSPO** | 组均值/标准差 | 序列级（例 `3e-4/4e-4`） | 序列级内建 | 展示式省略 | 缓解 MoE 抖动；`GSPO-token` |
| **CISPO** | 组均值/标准差 | detach 裁剪权重 | 组内总 token | 去掉 | 保留低概率反思 token 梯度 |

</div>

五个方法各自在自家底座上都有漂亮曲线，横向比较到底哪些改动最值钱？**[ScaleRL（arXiv:2510.13786v1，ICLR 2026）](https://arxiv.org/pdf/2510.13786v1#page=9)** 用超过 **40 万 GB200 GPU 小时**做了一次受控实证（核心消融与留一法跑在 **8B 稠密模型、Polaris 留出的 1,000 道数学题**上），把训练曲线拟合为 S 型缩放公式：

$$
R_C - R_0 = \frac{A - R_0}{1 + (C_{\mathrm{mid}} / C)^B}
$$

其中 $$A$$ 是该评测集上的拟合渐近通过率（独立重复运行误差约 $$\pm 0.02$$，不能外推成模型的绝对能力天花板），$$B$$ 是算力效率指数，$$C_{\mathrm{mid}}$$ 是达到一半拟合增益所需的 GPU 小时。读 ScaleRL 的结论必须分成**两层**：

- **正向消融（从不稳定基线往上单加一项）**：基线在 3,500 GPU 小时后截断率超 10%、开始失稳，此时多个关键改动都会明显抬高 $$A$$——把 LM head 升到 FP32 让 $$A$$ 从 `0.52` 跃升到 `0.61`，换成 CISPO/GSPO、采用 prompt 级聚合、零方差过滤和 No-Positive-Resampling（历史通过率 $$\ge 0.9$$ 的题不再重采）也都抬高了 $$A$$；把 PPO-off-policy-8 换成 PipelineRL-8 则主要拉高效率 $$B$$。
- **完整配方留一法（[图 7](https://arxiv.org/pdf/2510.13786v1#page=9)，每次 16,000 GPU 小时，从完整 ScaleRL 逐项撤回）**：9 组配置的自由拟合 $$A$$ 全部落在 `0.590–0.610`（全在 $$\pm 0.02$$ 误差内），差异主要体现在效率上。固定 $$A = 0.605$$ 同口径比较时，完整 ScaleRL 的 **`B = 2.01`**，撤掉 No-Positive-Resampling 掉到 `1.62`，撤掉零方差过滤掉到 `1.69`，用长度惩罚换掉强制中断掉到 `1.75`，把 CISPO 换回 DAPO 掉到 **`1.83`**。看右侧单独自由拟合列，完整配方与换回 DAPO 的 $$A$$ 都是 `0.610`，但达到一半拟合增益分别需要 **2,542** 和 **3,093** GPU 小时（后者约多花 **21.7%** 算力）。

这两层合在一起非常贴合工程直觉：在一套脆弱基线上，精度修补、loss 形式和采样过滤决定了能不能稳住曲线；而当多项防线凑齐、彼此兜底之后，撤掉单项未必立刻拉低渐近点，但会实打实增加走到同一分数所需的 GPU 小时。

---

## 五、放量后最常翻车的两件事：训推偏差与三种失控

### 5.1 同一份权重，为什么两边的概率不一样

训练-推理偏移其实包含两类性质不同的来源，排查时要先拆开：

1. **同权重的两引擎偏差**：生成跑在 vLLM / SGLang（常开 FP8/FP4 量化、PagedAttention 和异步 batching），反向跑在 Megatron / FSDP，即便**权重完全相同**，算子归约顺序、精度和 MoE 路由差异也会让长推理链上的 $$\pi_{\mathrm{infer}}$$ 与 $$\pi_{\mathrm{train}}$$ 分叉；
2. **更新后的策略偏移**：做多轮 off-policy 更新或跨版本 partial rollout 时，当前策略 $$\pi_\theta$$ 相对采样策略 $$\pi_{\theta_{\mathrm{old}}}$$ 本身已经走远，这件事即便在单一引擎里也会发生。

排查的第一步很便宜：**固定同一份权重、同一段前缀、同样的温度与 top-p/top-k 截断规则，直接比对采样时落盘的 logprob 和训练端重算的 logprob**，先把“引擎差”和“更新差”拆开。同时还要分清“原始策略分布”和“经过 top-p/top-k 截断后的实际采样分布”——[MiMo-V2.6 §6](https://arxiv.org/pdf/2610.11959) 测到在 `top-p = 0.97` 下候选集平均不到 5 个 token，被采样器剪掉的支撑集无法靠事后重加权恢复。

2025–2026 年的公开工作沿着四条不同路线处理这类偏移：

<div style="overflow-x:auto" markdown="1">

| 路线 | 代表做法 | 代价与适用边界 |
|---|---|---|
| **从源头消除** | FP32 LM head（M1 / ScaleRL）；共用 MoE 量化（K3）；QDQ 同步（MiMo-V2.6）；逐位对齐算子（V4） | M1 报告 FP32 LM head 将训推相关性从 `0.9873` 提到 `0.9971`；改动在底层核与精度栈 |
| **重放离散决策** | Keep Routing & Keep Sampling Mask（V3.2）；Routing Replay（GSPO 对照基线） | 存路由与截断掩码、训练前向原样套用，直接对齐离散动作子空间 |
| **重要性修正** | TIS；[CIS（2609.32444）](https://arxiv.org/abs/2609.32444) | 改动集中在 loss 层、接入快，但补不回已被 top-p 剪掉的支撑 |
| **掩码 / 丢弃** | IcePop（Ring-1T）；Off-Policy Sequence Masking（V3.2 式 8–9） | 实现最轻，丢弃过多会浪费采样算力 |

</div>

几处一手实现细节不要混读：
- **从源头消除**：[Kimi K3 §4.1.4](https://arxiv.org/pdf/2607.24653#page=14) 的 MXFP4 权重 / MXFP8 激活共用量化针对的是 **MoE 专家路径**（其余非专家组件仍保留较高精度），报告明言此举消除训推失配；[DeepSeek-V4 §3.3](https://arxiv.org/pdf/2606.19348#page=18) 将预训练、后训练和推理算子做到确定性与 batch 不变的逐位对齐，原文强调的目标是复现与稳定调试，未单独与 RL mismatch 挂钩，但在工程效果上同样消除了底层数值分叉。
- **重放离散决策**：[DeepSeek-V3.2 §3.1](https://arxiv.org/pdf/2512.02556#page=8) 从 V3-0324 起启用 Keep Routing，并叠加 Keep Sampling Mask 对齐 top-p/top-k 截断子空间；[GSPO §5.3](https://arxiv.org/pdf/2507.18071#page=6) 里 Routing Replay 是 GRPO 的对照基线，GSPO 在该组实验里可以省掉它。另注意 MiMo-V2.6 在 RL 期间采用的是**冻结 MoE router** 防专家负载塌缩——冻结 router 权重并不等于重放旧路由，因为输入隐藏状态变了，路由结果依然可能改变。
- **掩码 / 丢弃**：[Ring-1T IcePop](https://arxiv.org/pdf/2510.18855) 将 $$k=\pi_{\mathrm{train}}/\pi_{\mathrm{infer}}\notin[0.5,5]$$ 的 token 梯度置零；而 [DeepSeek-V3.2 式 (8)–(9)](https://arxiv.org/pdf/2512.02556#page=8) 的 **Off-Policy Sequence Masking** 当且仅当 $$\hat{A}_i \lt 0$$ 且序列平均散度 $$\frac{1}{\lvert o_i\rvert}\sum_t\log(\pi_{\mathrm{old}}/\pi_\theta) \gt \delta$$ 时令 $$M_i = 0$$（保留离策略正样本），且**掩码 $$M_i$$ 只乘在策略代理项上，KL 项留在掩码外面**，并非把整条序列的所有损失清零。

### 5.2 涨分来自奖励吗：基线对照、三种失控与 `pass@k`

排除了引擎失配，还有一个比发散更隐蔽的问题：**涨分到底是不是奖励带来的？**

[Shao 等（Spurious Rewards，v2）](https://arxiv.org/abs/2506.10947v2) 发现，在部分 Qwen 数学设定里，哪怕给随机甚至错误的奖励，RL 曲线依然能涨——他们追到的原因之一是这些底座原本就带有写出代码式推理（不实际执行代码）的先验，叠加 GRPO 裁剪偏差把该模式的触发率推高了，奖励本身对不对并不关键；换到其他模型家族，同样的假奖励往往失效。[Wu 等（*Mirage or Method? How Model-Task Alignment Induces Divergent RL Conclusions*）](https://arxiv.org/abs/2508.21188) 把边界收清：当底座在目标任务上的大 $$k$$ `pass@k` 本身已经很高时，弱奖励或格式噪声很容易做出看似漂亮的涨分；底座原本够不到时，假奖励完全带不动。因此验收一次 RLVR 之前，先锁死 `verifier` 版本，并把同家族底座在同一批题上的大 $$k$$ `pass@k` 测出来当基线。

![RLVR 归因与排障：前置 Base 对照门禁与三类失控](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-3.png)

*图 4：动任何超参之前先锁 Verifier 版本并测同家族 Base 的 `pass@k`；下方按 KL 飙升、熵下降/多样性排查、长度膨胀三类典型异常拆出信号与对照。*

真正进入训练监控时，和[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)的 Loss Spike 排障一样，先看哪个信号最先动，再决定动哪一个开关：

<div style="overflow-x:auto" markdown="1">

| 现象 | 先盯住的信号 | 快速对照手段 | 优先动这一个开关 |
|---|---|---|---|
| **训推漂移 / 莫名崩塌** | 同权重同前缀下 $$\log\pi_{\mathrm{infer}}$$ 与 $$\log\pi_{\mathrm{train}}$$ 差值；MoE 专家负载 | 冻结权重跑一次前向对账；查 LM head 精度与 top-p mask | 升 LM head 到 FP32、对齐量化，或开 Keep Routing / Sequence Masking |
| **KL 飙升** | 逐 token KL 均值；重要性比被裁剪的比例 | 确认 KL 在损失里还是奖励里；确认 $$k_3$$ 是否加了无偏权重；回上一 checkpoint 重放 | 有 KL 项的查系数与 reference；无 KL 路线查裁剪上界与 off-policy 轮数 |
| **熵下降 / 疑似坍缩** | token 熵；同题组内不同最终答案个数；全对/全错组占比 | 按题对照 `pass@1`、大 $$k$$ `pass@k` 与同家族 Base | 裁剪上界、采样温度、动态采样（或换 CISPO），一次改一项 |
| **长度膨胀** | 做对与做错样本的平均长度分别画曲线；截断率 | 同一批 rollout 分别按逐条/组内/全局分母复算损失 | 归约分母；超长 mask / 软惩罚 / 预算覆盖奖励 |
| **奖励曲线跳台阶** | `extract_ok` 跳变；同批历史回答重判不一致率 | 新旧判题器重判同一批落盘输出 | 锁版本，把曲线在改版处断开 |

</div>

这里要特别提醒一条容易被简化的判断：**策略熵下降并不必然导致大 $$k$$ `pass@k` 掉点**。在单题独立采样下 $$\mathrm{pass}@k = 1 - (1-p)^k$$；假如一道二选一题的正确率从 `0.6` 升到 `0.9`，策略熵在下降，但 `pass@4` 反倒从 `0.9744` 升到了 `0.9999`。真正危险的熵坍缩，是模型把多条正确解法压成唯一模板、同时把原本偶发能做对的难题彻底锁死在错误模式上。所以把熵下降当成排查线索，配合每题的 `pass@k` 和组内解法多样性一起看，比单盯着一条熵曲线靠谱得多。

衡量边界的 `pass@k` 通常用 [Chen 等（2021）](https://arxiv.org/abs/2107.03374) 的无偏估计：每道题采 $$n \ge k$$ 条，其中 $$c$$ 条通过，计算从 $$n$$ 条里任取 $$k$$ 条全错的概率再用 1 减掉：

```python
def pass_at_k(n, c, k):
    # n >= k，n 条采样里 c 条通过；等价于 1 - C(n - c, k) / C(n, k)
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
```

围绕 RLVR 到底只是在“提纯底座已有的正确路径”，还是真能“推开底座的推理边界”，2025 年以来有几组很值得并排读的实证：

- [Yue 等（2025）](https://arxiv.org/abs/2504.13837) 测了多组常见长度的 RLVR 运行：小 $$k$$ 下 RL 模型大幅领先，但 $$k$$ 放大到几十、上百时，Base 模型的 `pass@k` 追上甚至反超了 RL 模型；
- [Qwen3 技术报告 Table 21](https://arxiv.org/pdf/2505.09388#page=21) 在 Qwen3-8B 上从**同一个离线蒸馏检查点**分出两条支线：跑 17,920 GPU 小时的 RL 后，AIME 2024 `pass@1` 从 55.0 升到 67.6，但 `pass@64` 原地停在 **90.0**；而用大模型做 1,800 GPU 小时的 On-Policy 蒸馏，`pass@1` 到了 74.4，`pass@64` 也抬到了 **93.3**；
- [ProRL（2025）](https://arxiv.org/abs/2505.24864) 则给出了另一侧的证据：把 RL 训练步数大幅拉长、保留 KL 并周期性重置 reference、混入更丰富的多任务之后，在部分任务上大 $$k$$ `pass@k` 确实推过了原 Base。

这几组实验的训练步数、任务多样性和 KL 控制都不一样，彼此并不构成“谁证伪了谁”。真正落到自己团队的迭代上，最实用的做法就是不再只看 `pass@1`，每次阶段验收都把 RL 模型和同家族 Base 的大 $$k$$ `pass@k` 画在同一张图上。

---

## 六、推理时计算：收益、代价，以及回到第 8,200 步

如果 RLVR 把可搜索、可自纠的策略写进了模型，线上还可以用额外的推理计算换更高正确率，大致分成并行和串行两条路。

### 6.1 并行采样：投票、Best-of-$$N$$ 与 `oracle pass@k` 的鸿沟

多数投票（[self-consistency](https://arxiv.org/abs/2203.11171)）在独立同分布采样下对同一道题采 $$N$$ 条、提取最终答案取众数。只要正确答案是所有候选里的**唯一众数**——哪怕它的单次概率只有 10%，只要其余 18 种错答各占 5%、分布足够分散——采样足够多次后投票仍会收敛到正确答案（DeepSeek-R1-Zero 在 AIME 2024 上从 `77.9%` 到 `86.7%` 正是如此）；反过来，如果某一种固定错误答案比正确答案更常见，采得越多只会错得越稳。

Best-of-$$N$$ 则是靠一个选择器（可执行单元测试、规则验证器或打分模型）从 $$N$$ 条候选中挑一条交付。工程评审时最容易混淆的一件事，就是把 **`oracle pass@N`** 当成用户实际能拿到的 Best-of-$$N$$ 准确率。两者之间的差距取决于“候选中存在真解时，选择器选错的概率”——假阳性放过错解、假阴性误杀正解以及排序规则都会拉开这段差距。

设想一道代码题采了 2 条解，**候选 1 是错误解**（边界条件有 bug，却侥幸通过了不完备的公开单测），**候选 2 是真正确解**（同样通过公开单测）。公开单测把两条都判绿，选择器按排序返回了候选 1——在这道题上，`oracle pass@2 = 1`，但用户最终拿到手的交付准确率是 **0**。

多数投票与任意真实选择器下的 Best-of-$$N$$ 共享同一个理论上界 `oracle pass@N`（两者之间本身没有固定高低排序）。这也直接接上了第五节的 `pass@k` 争论：如果 RL 训练发生严重熵坍缩、把大 $$k$$ 的 `oracle pass@k` 压低了，并行采样的理论上界也会跟着缩水。

<div style="overflow-x:auto" markdown="1">

| 策略（以每题 16 条候选为例） | 能否直接交付 | 含义与边界 | 需单独核算的成本 |
|---|---|---|---|
| `pass@1`（单次采样） | **可以** | 直接返回单条回答 | 1× 生成 token，选择成本 0 |
| `oracle pass@16` | **不可以** | 上帝视角：16 条里只要有 1 条真正确就算对 | 依赖事后隐藏真值，线上不存在 |
| 多数投票（Maj@16） | **可以** | 16 条提取离散答案取众数 | 16 条实际总生成 token + 极低提取计数开销 |
| 公开测试 / 规则 / RM 挑一（Best-of-16） | **可以** | 选择器挑 1 条交付；假阳性、误杀与排序都可能让成绩低于 `oracle pass@16` | 16 条实际总生成 token + **16 次沙箱运行或 RM 前向** |

</div>

做线上选型对比时，**同样采 16 条候选不等于总生成 token 预算或总推理成本相等**——不同模型的回答长度分布和单 token 解码成本不同，必须把实际总生成 token 数和选择器/沙箱成本并排写进账单。

### 6.2 串行思考与延迟账

另一条路是控制单条回答的思考深度。除了前面提到在训练期用 Kimi K3 的预算奖励教模型按档位控制长度，纯推理侧也能做干预：比如 [s1（2025）](https://arxiv.org/abs/2501.19393) 的预算强制（Budget Forcing），想提前收尾就强制插入思考结束符，想让模型继续想就压住结束符并追加一句提示词（如 `"Wait"`）。它只改解码控制，不改模型权重。

![推理时计算的两条路线：并行采样与串行思考](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261023-5.png)

*图 5：投票和打分挑选都受 `oracle pass@N` 限制，采样数增大时，投票还取决于哪种答案最常见；串行思考逐 token 生成，延迟随长度与解码步耗增长。*

两者的延迟结构完全不同：串行思考只能一个 token 接一个 token 解码，长度越长延迟越久；并行采 $$N$$ 条可以把多条放进同一个 batch 同时跑，但墙钟时间也并非无条件“等于一条”，它取决于集群的并发余量、$$N$$ 条里最长那条响应的长度，以及 batch 扩大后每步解码的带宽耗时。[Snell 等（2024）](https://arxiv.org/abs/2408.03314) 的系统实验给出了一个务实的选型规律：中等偏易的题目上，多花推理计算确实能顶替一部分参数规模；碰到模型能力边界之外的最难题，无论并行还是串行，收益都衰减得很快。

---

第 8,200 步那次跳升，单看训练曲线还拆不出两项贡献。如果手里有前后的 checkpoint，我会把两份权重各跑一遍 32K 和 64K，题目、解码方式和判题器都固定。横着看同一份权重多给 32K 能救回多少截断题，竖着看同一预算下后一个 checkpoint 多做对了哪些题。要是新权重只在 64K 下占优，就把这份收益连同多生成的 token 一起报出来。

代码题和搜索题还可以再往前走一步。前面一直等模型交卷才跑验证；其实可验证奖励本身并不限于单轮（例如 [Search-R1](https://arxiv.org/pdf/2503.09516#page=2) 已经把交错搜索和最终结果奖励放进同一条训练循环）。如果代码第一次测试失败时就把报错返给模型，让它接着改，最后仍然能用测试结果打分。训练时真正多出来的问题是：前面读文件、改代码、重跑测试的几轮动作，分别该分到多少奖励？以及把多个领域 RL 专家重新合并成一个统一模型或小模型时该怎么保住能力——这两件事，分别留给[第七篇](/LLM-Training-Pipeline-Part7-Agentic/)和[第八篇](/LLM-Training-Pipeline-Part8-Distill-Eval/)。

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
- [Ring-1T / IcePop (arXiv:2510.18855)](https://arxiv.org/abs/2510.18855)
- [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (arXiv:2512.02556)](https://arxiv.org/abs/2512.02556)
- [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (arXiv:2606.19348)](https://arxiv.org/abs/2606.19348)
- [Kimi K3: Open Frontier Intelligence (arXiv:2607.24653)](https://arxiv.org/abs/2607.24653)
- [Rethinking Training-Inference Mismatch in LLM RL / CIS (arXiv:2609.32444)](https://arxiv.org/abs/2609.32444)
- [MiMo-V2.6 Technical Report (arXiv:2610.11959)](https://arxiv.org/abs/2610.11959)
- [verl `core_algos.py` — `agg_loss`](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py)
- [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? (arXiv:2504.13837)](https://arxiv.org/abs/2504.13837)
- [ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models (arXiv:2505.24864)](https://arxiv.org/abs/2505.24864)
- [Spurious Rewards: Rethinking Training Signals in RLVR (arXiv:2506.10947v2)](https://arxiv.org/abs/2506.10947v2)
- [Mirage or Method? How Model-Task Alignment Induces Divergent RL Conclusions (arXiv:2508.21188)](https://arxiv.org/abs/2508.21188)
- [Evaluating Large Language Models Trained on Code (arXiv:2107.03374)](https://arxiv.org/abs/2107.03374)
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models (arXiv:2203.11171)](https://arxiv.org/abs/2203.11171)
- [Scaling LLM Test-Time Compute Optimally (arXiv:2408.03314)](https://arxiv.org/abs/2408.03314)
- [s1: Simple test-time scaling (arXiv:2501.19393)](https://arxiv.org/abs/2501.19393)
