---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（七）：一个会改代码的 Agent 是怎样训练出来的
date: 2026-11-4
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

假设让编程助手修一下代码里解析时区的 bug。几分钟后翻开它的运行记录，能看到它把同一组测试跑了两遍。第一遍报错，第二遍通过，中间改了几行代码。

站在写代码的人的角度，第一遍测试很有用。光凭“时区解析有问题”这句话，很难知道该改哪个函数。拿到出错的输入和调用栈，范围一下就小了很多。

以前我们让模型写一段程序，写完交给测试用例打分。现在模型可以自己决定什么时候跑测试、读哪个文件、上一次改错了要不要撤回来。它做的每个选择都会改变下一轮能看到的东西。这一连串动作和环境的反馈连在一起，就是训练 Agent 时常说的一条轨迹。

现在换到训练这一边。如果每次看到测试失败就扣分，模型会不会干脆少跑一次测试？

<!-- more -->

---

## 一、把一次修 bug 的过程记下来

### 1.1 哪几行字是模型自己写的

把刚才的例子写成一段简化的[多轮对话](/LLM-Training-Pipeline-Part4-SFT/)。用户说的话和助手说的话都很熟悉了，中间多出来的是助手发起的工具调用，以及执行程序写回来的结果。

```json
[
  {"role": "user", "content": "修复 utils/date.py 里的时区解析错误"},
  {"role": "assistant", "content": "先看报错。",
   "tool_calls": [{"name": "run_tests", "arguments": {"path": "tests/test_date.py"}}]},
  {"role": "tool", "name": "run_tests", "content": "FAILED test_parse_tz: ValueError ..."},
  {"role": "assistant", "content": "解析时丢了偏移量。",
   "tool_calls": [{"name": "edit_file", "arguments": {"path": "utils/date.py", "patch": "..."}}]},
  {"role": "tool", "name": "edit_file", "content": "ok"},
  {"role": "assistant", "content": "补丁已写入，重跑测试确认。",
   "tool_calls": [{"name": "run_tests", "arguments": {"path": "tests/test_date.py"}}]},
  {"role": "tool", "name": "run_tests", "content": "PASSED (12 passed in 0.14s)"},
  {"role": "assistant", "content": "已修复，12 项测试全部通过。"}
]
```

这里有两条特别像的消息。最后一句“12 项测试全部通过”是模型写的，前面那行 `PASSED` 是测试程序写的。少了后者，模型手里就只有一个 `edit_file` 返回的 `ok`，它只说明文件写进去了。

这也是为什么训练时要把两种来源的文字分开。思考、回复和工具调用可以是模型的动作，工具返回的内容通常和用户的话一样，只给模型看。除非我们打算专门训练一个环境模拟器，否则没有理由教写补丁的模型顺手把测试结果也编出来。

![奖励放在轨迹末端](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-1.png)

*图 1：实线是数据与标量权重流向，虚线是回传给策略模型 $$\pi_\theta$$ 的反向梯度——终端奖励/优势只作数值权重加权动作 token 的对数概率梯度，不对环境、工具或判题器反传。观察默认不进损失也不计入 `action_mask`。*

### 1.2 SFT 的 `labels`、RL 的 `action_mask`，以及 TITO

拿到[聊天模板](/LLM-Training-Pipeline-Part4-SFT/)渲染出来的序列，很容易想到把所有 `role == "assistant"` 的位置都标出来。可有些字虽然出现在助手的消息里，模型却从没生成过。

所以要有两套标记，各管各的。

- 做轨迹 SFT 时用 `labels`。希望模型学会生成的内容和停止符都算目标。模板自动加上的 role header 和 `tool` 返回的观察填 `-100`。
- 做轨迹 RL 时用 `action_mask`。它只能盖住 rollout 时策略真正采样出来的 token。有几样东西虽然在 assistant 消息里，却不是当前策略采出来的：预先填好的 assistant 前缀（prefill），推理脚手架硬拼上去的停止符，还有触发截断后框架补写的 EOS。它们不能只凭角色就写进 `action_mask`。

还有一种错位更难发现，出在重新分词上。假如 rollout 引擎只返回拼好的文本，训练这边再 tokenize 一遍来拼轨迹，分词边界、空白的规范化、截断的位置、特殊 token 落在哪儿，都可能和采样时差一点。[GLM-5 §4.1.2](https://arxiv.org/abs/2602.15763) 把这两种做法叫 Text-in-Text-out 和 TITO（Token-in-Token-out）。报告说，这些细小的偏差会弄乱动作和奖励、优势之间按步的对应。我自己还会多想一步：每个 token 的行为对数概率也是按位置记的，位置一错，它同样对不上。

GLM-5 的办法是在服务边界放一层 TITO Gateway，拦下推理请求，直接记 token ID 和元数据。训练这边算重要性比时，用的是 rollout 返回的逐 token 对数概率。

多轮任务里还有一件事要想清楚，就是概率是在哪份输入上算的。假如第 11 轮之前，十页日志被压成了一段摘要。重算第 11 轮的概率，要用这段摘要当上文。第 10 轮当时看到的还是完整日志，它的概率得回到那份旧的输入上算。

下面这个函数一次只处理一份输入视图，只标这份视图里要计分的动作。前几轮重复出现的历史只当条件。每一段的半开区间都按当前视图编号，同一轮里要是换了权重，就另起一段。和[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)一样，位置 $$t$$ 的 logit 预测的是 `token_ids[t + 1]`，函数的返回值已经和 `logits[:-1]` 对齐了。如果用的是[第四篇](/LLM-Training-Pipeline-Part4-SFT/)里那种内部会做 shift 的 CausalLM 接口，要传没有移位、和输入一样长的 labels。

```python
def build_trajectory_masks(token_ids, sft_target_spans, sampled_segments):
    """单个视图，位置 0 留给前缀。返回与 logits[:-1] 对齐的三列。"""
    n = len(token_ids)
    if n < 2:
        raise ValueError("需要前缀和至少一个后续位置")
    sft_labels = [-100] * n
    action_mask = [0] * n
    behavior_logprobs = [0.0] * n

    for start, end in sft_target_spans:
        if not 1 <= start < end <= n:
            raise ValueError("SFT 目标越界或没有前置 logit")
        sft_labels[start:end] = token_ids[start:end]

    total = 0
    for seg in sampled_segments:
        start, end = seg["token_span"]
        lps = seg["logprobs"]
        if not 1 <= start < end <= n or len(lps) != end - start:
            raise ValueError("动作区间或行为概率数量错误")
        if seg.get("policy_version") is None or any(action_mask[start:end]):
            raise ValueError("动作缺少策略版本或重复计分")
        action_mask[start:end] = [1] * len(lps)
        behavior_logprobs[start:end] = lps
        total += len(lps)

    assert sum(action_mask[1:]) == total
    return sft_labels[1:], action_mask[1:], behavior_logprobs[1:]

```

这段代码的单测，要逐个位置核对掩码、目标 ID 和行为 logprob。比如工具的报错里有 `ValueError`，模型解释原因时也写了 `ValueError`。两处的字一模一样，前一处是观察，后一处才是采样出来的动作。只看解码后的文字有没有重复，查不出这条边界。

如果把工具返回也标成预测目标，训练就会奖励模型自己续写测试输出。脚手架该做的是，认出一次完整的调用就交给工具去执行，只认工具通道实际返回的结果。

调用结束和最终回答结束是两种事件，模板里却可能共用一个停止符。[Qwen3-8B 的模板](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json)就是这样，它用 `<tool_call>` 标出调用内容的边界，两类 assistant 消息都以 `<|im_end|>` 收尾。SFT 要监督的是部署时希望模型自己生成的结束符，RL 只记实际采样到的动作。

### 1.3 下一轮能看见上一轮的思考过程吗

把推理模型接进工具循环，很快要决定一件事：上一轮的思考过程，下一轮还留不留。

[DeepSeek-V3.2 §3.2.1](https://arxiv.org/abs/2512.02556) 讲了他们的经历。R1 在多轮对话里，每轮都会丢掉历史上的 `<think>`。放到工具调用里还这么做，模型每收到一次工具返回，都要把整道题重新想一遍，token 浪费得很厉害。他们改成了两条规则：

- 只有新的 `user` 消息进来时，才丢掉之前的思考。同一个用户请求里，只是追加 `tool` 返回的话，思考一直留着。
- 思考被丢掉以后，历史上的工具调用和返回结果仍然留在上下文里。

这两条规则和脚手架怎么传消息是绑在一起的。报告专门提到，Roo Code、Terminus 这类框架用 `user` 消息来模拟工具返回，可能没法充分用上思考保留，建议它们搭配非思考模式的模型。按上面第一条规则不难理解，每来一条 `user` 消息，之前的思考就被清掉一次。

交互拉到几十上百轮，128K 的窗口也会被工具输出塞满。[DeepSeek-V3.2 §4.4](https://arxiv.org/abs/2512.02556) 在 BrowseComp 上试了几种办法，都在窗口用量超过 80% 时触发。`Summary` 把溢出的轨迹写成摘要，然后重新开始。`Discard-75%` 丢掉前 75% 的工具调用历史。`Discard-all` 把之前的工具调用历史全清空。实验里，`Summary` 平均扩展到 364 步，得分 60.2；`Discard-all` 是 67.6。两个数对应的计算预算不一样，要连着实际的步数和 token 成本一起看。

对训练这边，我更在意的是另一层意思。真实的交互环境本来就可能只让模型看到一部分信息，截断、摘要、清空历史又丢掉一些。训练时算对数概率，条件必须是那一轮模型实际看到的输入，后面记作 $$h_k$$。把折叠之前的完整日志拼起来重算，算出来的是另一个概率。

### 1.4 要重现一次工具调用，得留下什么

下面截取一条教学轨迹的第 11 轮。为了能手算，我用 10 个示意 token 表示当时的视图。前 2 个是上下文，接着 2 个是助手的预填，最后 1 个是外面补上的停止符。假设离线做 SFT 样本时，希望学生自己写出预填和结束符，监督的区间就是 `[2,10)`。这次 RL 只采了中间 5 个 token，前三个来自版本 1840，后两个来自 1843。

```json
{
  "trajectory_id": "swe-00417-r3", "task_id": "swe-00417",
  "tool_schema_version": "2026.10.2", "env_image": "sha256:9f2c...",
  "network": "none", "obs_truncation": "head_tail_4k",
  "max_turns": 40, "turns": 17, "terminated_by": "final_answer",
  "token_ids": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
  "sft_target_spans": [[2, 10]],
  "sampled_segments": [
    {"turn": 11, "token_span": [4, 7], "policy_version": 1840, "logprobs": [-0.3, -0.5, -0.2]},
    {"turn": 11, "token_span": [7, 9], "policy_version": 1843, "logprobs": [-0.4, -0.1]}
  ],
  "reward": {"source": "tests", "value": 1.0, "verifier_version": "1.4.0"}
}
```

把这三个数组传给上面的函数，得到的动作掩码应该是 `[0,0,0,1,1,1,1,1,0]`。拿一个 token 对一下：版本 1843 采出的第一个 token 是 `17`，它在位置 7，对应 `logits[6]` 和行为 logprob `-0.4`。

一条完整的轨迹，要留下每一轮的视图，或者能把它重建出来的记录，包括工具版本、截断策略和权限。回到修仓库的例子，有两类风险要分开记：一类是答案漏给了模型，一类是环境没法原样重现。

<div style="overflow-x:auto" markdown="1">

| 泄漏或不一致 | 模型看到了什么 | 至少留痕 |
|---|---|---|
| 沙箱能联网 | 搜到题目的原帖或公开修复提交 | `network` 字段；访问过的域名列表 |
| 仓库带着未来历史 | git log 里已有修复该 issue 的提交 | 镜像哈希；检出的提交号 |
| 测试文件可写 | 直接改掉或删掉失败的断言 | 测试文件在任务前后的哈希 |
| 工具不幂等 | 重放同一命令会重复扣款或写入 | 请求 ID、调用结果与执行状态 |
| 环境时钟未冻结 | 依赖当前日期的逻辑在重放时变了 | 环境时钟快照配置 |

</div>

第三行是 agent 上最典型的 reward hacking。奖励是测试通过，最短的路是让测试不再检查。所以把测试文件设成只读，或者任务结束后在隔离环境里用原始测试再跑一遍，这些都要算进奖励的定义里。

观察不当预测目标，也不是免费的。它占着上下文，要花注意力的计算，后面动作的损失还会通过注意力传回这些位置。假设两条序列一样长，前向加反向的计算量相同。一条的所有可预测位置都受监督，另一条只有 20% 受监督。那么后一条里，每个直接受监督的 token 分摊到的计算量大约是前一条的 5 倍。要和普通 SFT 比成本，得看两边各自有多大比例的有效标签。

![一条工具轨迹上各片段是否进损失](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-4.png)

*图 2：token 级的一条轨迹。蓝色标出本例中既作为 SFT 目标又由策略实际采样的载荷。其他轨迹的两套掩码可能不同。虚线边框只作上下文条件，实线是数据与标量权重流向，虚线箭头是反向梯度。片段宽度仅为示意。*

---

## 二、第一遍测试失败了，该不该扣分

### 2.1 从最后一次测试往前看

最省事的办法是等补丁交上来，在一份干净的仓库里重新跑验收测试。只要最后修好了，第一次用来复现问题的那条命令就不会因为报错被单独扣分。代价是，假如中间还白跑了十遍相同的测试，最后那个分数也看不出来。

把这个办法写成式子。一共 $$T$$ 轮，第 $$k$$ 轮模型实际看到的输入记作 $$h_k$$，它采样出来的动作是一串 token，$$a_k = (y_{k,1}, \dots, y_{k,L_k})$$。这一轮的对数概率就是逐 token 相加，$$\log \pi_\theta(a_k \mid h_k) = \sum_{j=1}^{L_k} \log \pi_\theta(y_{k,j} \mid h_k, y_{k,\lt j})$$。

再加几个前提：数据是当前策略自己采的（on-policy），不打折扣，只有终局一个标量回报 $$R$$，每道题的基线 $$b$$ 是固定的，和这次采到的动作无关。这时策略梯度是

$$
\nabla_\theta J = \mathbb{E}\!\left[\sum_{k=1}^{T}\sum_{j=1}^{L_k} \nabla_\theta \log \pi_\theta(y_{k,j}\mid h_k, y_{k,\lt j})\,\big(R - b\big)\right]
$$

每一轮、每个 token 乘的都是同一个 $$R-b$$。

[第六篇的 GRPO](/LLM-Training-Pipeline-Part6-RLVR/) 用组内均值当基线，均值里包含了当前这条轨迹，严格说已经不满足「基线和本次动作无关」。差多少可以算出来。同一道题独立采 $$G \gt 1$$ 条，除了第 $$i$$ 条以外的均值记作 $$\bar R_{-i}$$，只看减均值这一步，$$R_i-\bar R = \frac{G-1}{G}(R_i-\bar R_{-i})$$。比如四条的奖励是 `[1,0,0,0]`，成功的那条减全组均值得 0.75，减另外三条的均值得 1。GRPO 之后还会除以组内标准差。

不管用哪种基线，只要一条轨迹里所有动作共用一个优势，就分不出这条轨迹里哪一轮做得好。

设想两条都拿 0 分的轨迹。一条第 1 轮就打开了错的文件，后面 15 轮全是无用功。另一条前 15 步都对，最后一步的补丁少写了一个括号。假如它们在同一组，组里还有成功的轨迹，基线 $$b \gt 0$$。按终局结果减均值，两条轨迹里的每个动作拿到的是同一个负权重 $$R - b \lt 0$$。哪一轮有功，哪一轮犯了错，式子里看不出来。

顺带一提，要比较同一个起点下的不同解法，同组的轨迹得重置到相同的初始环境：同一个 git 提交，同一份数据库快照，同一套模拟用户的设定。重置得不干净，减掉的就不只是任务难度了。

想知道第一次工具调用到底有没有用，直接的办法是比较同一个状态下不同的后续走法。学术界有几条路。

跑完第一次测试，修好这个 bug 的把握变大了吗？可以训练一个 Critic，估计每轮开始时能拿到多少回报。用 GAE 时，先算每一步拿到的奖励加上折扣后的下一状态估值，比这一步原先的估值多了多少，再从当前这一步往后，把这些差值按距离加权求和。不想训 Critic 的话，[GiGPO（§4）](https://arxiv.org/abs/2505.10978) 在整条轨迹的相对优势之外，找出不同轨迹里落在同一个锚点状态上的那些分支，在它们之间再算一份一步级的相对优势。[VinePPO](https://arxiv.org/abs/2410.01679) 更直接，从中间的某个前缀出发，另外采几条续写，用蒙特卡洛估这个前缀的价值。

放到沙箱里，GiGPO 要能认出「相同状态」，VinePPO 要能从同一个状态重新出发。两件事都不容易。两次终端输出一模一样，工作树里还没提交的文件也可能已经不同了。

公开的训练报告里，能确认的信号要粗一些。[DeepSeek-V3.2 §3](https://arxiv.org/pdf/2512.02556#page=6) 给推理和 agent 任务配了结果奖励、长度惩罚和语言一致性奖励。[Kimi K3 §4.2.5–4.2.6](https://arxiv.org/pdf/2607.24653#page=16) 给长程助手任务设了逐事件的评估，还允许模型在自主执行任务时根据 verifier 的反馈修改方案。读这些段落时要分清两件事。模型中途看得见反馈，不等于优化器给每一步单独算了优势。

### 2.2 哪些动作值得单独给奖励

奖励什么时候给、由谁给，可以分开选。规则和模型都能评中间步骤，也都能等到终点再打分。下面列三种常见组合。

<div style="overflow-x:auto" markdown="1">

| 格 | 奖励从哪来 | 容易诱发的捷径 | 至少要查 |
|---|---|---|---|
| 终端规则 | 任务结束时的测试或约束检查 | 改测试、对检查做特判 | 测试只读；隔离环境用原始测试复跑 |
| 过程检查（PRM） | 每一步的规则或模型打分 | 刷能得分的中间步；重复调用 | 步数与奖励相关性；重复调用率 |
| Rubric / 裁判模型 | 模型按评分表或成对比较打分 | 迎合裁判口味；靠写长刷分 | 裁判在可验证任务上的校准准确率；长度偏置 |

</div>

[DeepSeek-R1](https://arxiv.org/abs/2501.12948) 解释过为什么没有把过程奖励模型（PRM）放进大规模 RL。步骤的边界不好切，标注扩不了规模，引入一个学出来的打分器，又容易掉回 reward hacking。

同一张评分表，放在合成数据筛选和在线 RL 中，起的作用不同。以 [Kimi K2](https://arxiv.org/abs/2507.20534) 与 [Kimi K3](https://arxiv.org/abs/2607.24653) 为例。

K2 有两处用到 Rubric，位置不一样。第一处在收集 SFT 数据的时候。团队给不同的工具配上任务和评分细则，在模拟或真实的沙箱里跑出多轮对话，再用裁判筛掉不合格的示范。这时模型还没进在线 RL。第二处在 RL 阶段，叫 Self-Critique Rubric，用来比较开放问答和写作任务的候选回答。评判器自己也在更新，用的是可验证任务上的 on-policy rollout，这样能减轻[裁判和策略相互迎合](/LLM-Training-Pipeline-Part5-Preference/)的问题。K2 另外还做了几件事：超出预算的回答会被截断并受罚，精选数据上保留一条 PTX 辅助损失，采样温度随训练逐步调低。

K3（§4.1.2 与 §4.2）在这上面又加了三样。

第一样管不可验证的通用任务，叫 Agentic GRM。它保留锦标赛式的组内两两比较，要求裁判走完四步：读最终产物，生成 rubric，按项打分，写 scorepad。为了不让模型靠写长得分，它拿冷启动基线的长度 $$\ell_0$$ 定了一个上限 $$\sigma \cdot \ell_0$$，超长的候选在两两比较里直接判负。

第二样在自主执行任务（AET，§4.2.6）里，把 agent 和判题器隔开。公开的 verifier 给诊断反馈，另有一个隐藏的 verifier 评没有公开的 holdout 场景。提交次数有预算，奖励里带惩罚项。

第三样是推理强度的预算控制（§4.1.2）。agent 任务统计的是累计输出 token，思考和工具调用的参数都算在内。超过 $$\tau \cdot b_0(x)$$，任务奖励直接改成 $$-1$$。

![Agent 三类常见评分方式与 Kimi K2 里两处不同的 Rubric](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-2.png)

*图 3：上半部分并列三类常见评分方式；下半部分拆开 Kimi K2 里两处同名机制——左框是进 SFT 前筛轨迹的离线质检，右框是在线 RL 的混合奖励闭环（虚线为回到 Policy 与持续校准 Critic 的梯度更新）。*

### 2.3 查不到一本书，是谁出了问题

把改代码换成查馆藏，多轮反馈的作用更容易看清。假设图书馆有个只读接口 `search_catalog(title, author=None)`，下面用一个本地模拟例子，看看同一次查询怎样走向三种不同的结果。

> **用户请求**：帮我查馆里有没有《统计学习方法（第2版）》可借，告诉我分馆和索书号。

<div style="overflow-x:auto" markdown="1">

| 维度 | 轨迹 A（成功恢复） | 轨迹 B（策略失败：过早放弃） | 轨迹 C（已确诊的服务故障） |
|---|---|---|---|
| **动作 1**（进 `action_mask`） | `search_catalog(title="统计学习方法（第2版）")` | `search_catalog(title="统计学习方法（第2版）")` | `search_catalog(title="统计学习方法")` |
| **观察 1**（只作上下文） | `{"hits": []}`（精确串含括号未命中） | `{"hits": []}` | `{"error": "TIMEOUT", "ms": 5000}` |
| **此时可知信息** | 仅知该精确串无命中，不代表全馆无此书 | 同左 | 服务端超时，无馆藏信息 |
| **后续动作与观察** | 动作 2 改搜 `title="统计学习方法"` → 返回第 2 版，西区分馆 `TP181/L42` 可借 → 动作 3 答对 | 未改写查询，动作 2 直接答「馆内暂无此书」 | 触发已确认的服务异常终止 |
| **`terminated_by`** | `final_answer` | `final_answer` | `infra_timeout` |
| **失败桶归类** | 成功（reward = 1） | 模型策略错（reward = 0） | 环境不可用（不进策略梯度） |

</div>

![同一馆藏查询请求下的三条对照轨迹：成功、策略失败与环境超时](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-6.png)

*图 4：同一请求的三条对照轨迹。把合法空结果（观察 1）、模型策略错（轨迹 B）与已确认的服务故障（轨迹 C）拆进不同失败桶；汇报条件模型成功率时须同时报告环境可用率与全请求端到端成功率。*

三条轨迹放在一起，能看出三件事。零奖励、基线 $$b$$ 和 KL 项的数值对照，都在 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 里。

**拿了 0 分，不等于每一步都被扣分。** 乘在动作对数概率梯度上的是优势 $$R - b$$。同组的轨迹要是全拿 0 分，$$b = 0$$，奖励这一项就是零。目标里如果另有 KL 惩罚，策略偏离 reference 时，KL 项还会有梯度。只有同组里有成功的轨迹，$$b \gt 0$$，轨迹 B 才会拿到负的优势。即使这样，参数是共享的，一步更新之后也不保证每个动作 token 的概率都往下走。

更要紧的是，一个 0 分说不清错在哪儿。是动作 1 带了括号，还是动作 2 没有重试？如果日志里大量的失败都卡在「第一次查不到就放弃」，补一批「空结果 → 放宽关键词再查」的 SFT 轨迹，或者把工具说明写清楚，一般比等稀疏的终端奖励自己撞出来快得多。

**服务真的坏了，和模型自己把时间耗光，要分开。** 空结果是合法的观察。参数类型写错，是模型的格式错。只有服务日志或健康检查确认过的宿主机、容器或 RPC 异常，才算环境不可用。模型陷进死循环，反复发很重的查询，把任务时间用完了，这是策略或预算上的失败，不能算到环境头上。

汇报时三个数要并排写：剔除已确认环境故障之后的模型成功率，环境可用率，全部请求的端到端成功率。只报第一个，就可以靠剔掉高负载下超时的难题把分数抬上去。

**剔掉坏样本以后，组可能凑不齐。** 这个例子里，已确认的服务故障不进策略更新。可是 GRPO 这类方法要按组算优势，少了几条怎么办？[GLM-5 §4.1.2](https://arxiv.org/abs/2602.15763) 给了一条很明确的规则。先记下每条样本的失败原因，把环境崩溃的排除掉。组里剩下的有效样本如果严格多于组大小的一半，$$n_{\mathrm{valid}} \gt G/2$$，就重复已有的有效样本，把这组补齐。如果正好一半或者不到一半，$$n_{\mathrm{valid}} \le G/2$$，整组丢掉。要记得，重复样本改的是权重，独立样本的数量并没有增加。

---

## 三、一条轨迹还没跑完，模型已经更新了

### 3.1 要不要等最慢的那道题

查一次馆藏，几次请求可能就结束了。给代码仓库装依赖、编译、跑一轮测试，时间就不好说了。把这样的任务放在一起做同步强化学习，整批都得等最后一个任务完成。

比如同时开放 64 个位置，63 条轨迹各花一分钟，最后一条要跑二十分钟。中途不补新任务，第二分钟起就有 63 个位置在干等。算下来，整批的槽位时间占用率只有 $$(63\times 1 + 20)/(64\times 20) \approx 6.48\%$$。这个数描述的是调度上的等待，跟 GPU 本身的算力利用率是两回事。

那就让做完的先去训练。可等慢的那条跑完，模型可能已经更新了好几轮，用旧参数算出来的 KV Cache 还能接着用吗？长轨迹如果因为内存不够被挤出去，或者跑到一半机器没了，又得从哪一步重新开始？

几份公开的系统报告各答了其中一部分。

<div style="overflow-x:auto" markdown="1">
<div style="min-width:720px" markdown="1">

| 系统 / 报告 | 核心机制 | 解决的是哪一层问题 | 对 KV Cache 与轨迹的处理 |
|---|---|---|---|
| [AReaL](https://arxiv.org/abs/2505.24298)（§4–5） | 生成与训练全异步解耦 + 陈旧度控制器 | 权重切换与长尾等待 | 权重热更新后，对未完成的请求用新权重重算旧 KV Cache；控制器按陈旧度限制新请求入队 |
| [PipelineRL](https://arxiv.org/abs/2509.19128)（pp.1, 9–10） | 流式异步生成 + 在途权重热更新 | 权重切换时的重算开销 | 权重更新后直接复用旧前缀的 KV Cache 继续解码；128 张 H100 的长推理实验报告约 2× 的学习加速，说的是整套系统，对照是论文用同一套代码模拟、估算吞吐的传统 RL 基线，不能单归功于缓存复用 |
| [Kimi K3](https://arxiv.org/abs/2607.24653)（§4.1.2, §5.3.1） | 同步框架 + Partial Rollout（$$\lambda$$）+ 外置 KV 池 | 1M 上下文下的长尾与 DRAM/KV 容量 | $$N$$ 题各采 $$K$$ 条，完成 $$\lambda N K$$ 条即暂停，单题 $$K$$ 条全齐才送训；轮内被驱逐的空闲前缀与 KDA 状态按 write-back 写入 CPU DRAM 池（训练态卸至 NVMe），rollout 轮结束后即释放该池（不代表跨权重沿用旧 KV），配自动限流调度器 |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348)（§5.2.3） | 可抢占、容错 Rollout 服务 + Token 级 WAL | 集群抢占与硬件故障恢复 | 每生成一个 token 写进 WAL；抢占时存 KV，致命故障时用 WAL 重跑 prefill 重建 KV；报告指出随机从头重采会引入长度偏差（短回答更易在中断前完结），确定性同种子重放可以避免偏差（与[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)一致），但要重付解码算力 |
| [GLM-5 / slime](https://arxiv.org/abs/2602.15763)（§3.6, §4.1.2） | HTTP 服务化 Rollout + PD 分离 + DP 亲和路由 | 多轮长前缀干扰与跨轮前缀复用 | Prefill 与 Decode 分离，防止多轮长前缀 prefill 在 DP-attention 下打断 decode；同一 rollout 的连续轮次路由到同一 DP rank 复用 KV |

</div>
</div>

### 3.2 数据是旧模型采的，怎么拿来更新新模型

轨迹跨过一次或者几次权重更新以后，采数据的策略和正在更新的策略就不是同一个了。公开的做法里，有两条数学上的处理值得放在一起看。

第一条是 [AReaL](https://arxiv.org/abs/2505.24298) 的解耦 PPO。标准 PPO 里，旧策略一身二任，数据是它采的，限制更新步幅的锚点也是它。异步以后，这两个角色落在了不同的权重上。AReaL 沿用 [Hilton 等（2021）](https://arxiv.org/abs/2110.00641) 的思路，把它们拆开。行为策略 $$\pi_b$$ 是每个 token 实际生成时的分布。近端策略 $$\pi_{\mathrm{prox}}$$ 是另算的：一个 global batch 凑齐、到了训练端，用这一步更新之前的参数重新前向一遍得到的概率。把动作按实际生成的顺序展开，$$y_t$$ 是第 $$t$$ 个动作 token，$$c_t$$ 是生成它时能看到的上下文：

$$
\mathcal{J}(\theta) = \mathbb{E}\!\left[\frac{\pi_{\mathrm{prox}}(y_t\mid c_t)}{\pi_b(y_t\mid c_t)}\,\min\!\big(u_t\,\hat{A}_t,\ \mathrm{clip}(u_t, 1-\varepsilon, 1+\varepsilon)\,\hat{A}_t\big)\right],\qquad u_t = \frac{\pi_\theta(y_t\mid c_t)}{\pi_{\mathrm{prox}}(y_t\mid c_t)}
$$

外面那个比值，分母是采样当时的行为概率。里面的裁剪以近端策略为参照。式子里外层的比值没有裁剪上界。AReaL 另外在生成端做了陈旧度控制，可能超出预算的新请求会被限流。论文给的理由是，拿太旧的数据训练，效果会掉。

这里还有个很容易漏掉的区别。PipelineRL 跨版本沿用旧的 KV。这种情况下，就算找回了当前解码版本的完整权重，把整个前缀重新 prefill 一遍，也未必能得到当时的行为概率。旧 KV 里存着更早的权重算出来的结果。

第二条是 [GLM-5 §4.1.2（式 3–5）](https://arxiv.org/abs/2602.15763) 的做法，直接用双侧的重要性采样掩码。异步的多轮轨迹经常跨好几个权重版本，要保存或者重算历史上的 $$\pi_{\theta_{\mathrm{old}}}$$，成本很高。GLM-5 干脆不做这次前向，直接拿 rollout 引擎返回的对数概率算重要性比，$$r_t(\theta) = \exp\!\big(\log \pi_\theta(y_t\mid c_t) - \log \pi_{\mathrm{rollout}}(y_t\mid c_t)\big)$$。比值落在区间外的 token，权重置零。下面的式子按最大化目标来读，代码里要是最小化损失，取个负号：

$$
\mathcal{L}(\theta) = \mathbb{E}_t\!\left[f\!\big(r_t(\theta); \epsilon_\ell, \epsilon_h\big)\,\hat{A}_t\,\log \pi_\theta(y_t\mid c_t)\right],\qquad
f(x; \epsilon_\ell, \epsilon_h) = \begin{cases} x, & 1 - \epsilon_\ell \lt x \lt 1 + \epsilon_h \\ 0, & \text{otherwise} \end{cases}
$$

实现时有两处边界要看仔细，[verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 里有对应的验算。

一处是端点算不算。按式 5，区间是开的，比值正好等于 $$1-\epsilon_\ell$$ 或 $$1+\epsilon_h$$ 时权重是 0，和区间外一样。论文正文有两处又把信任域写成了闭区间 $$[1-\epsilon_\ell,\ 1+\epsilon_h]$$，所以端点怎么处理，最好看实际代码。式 3 也没有写 $$f$$ 要不要加 stop-gradient。固定优势，令 $$z=\log \pi_\theta$$。区间内把权重当常数，单项对 $$z$$ 的导数是 $$r\hat A$$。对 $$r$$ 也求导，就成了 $$r(1+z)\hat A$$。

另一处是陈旧度过滤。一条轨迹里最旧的那一段，和当前权重的版本差严格大于阈值，$$w' - w_0 \gt \tau$$，整条才丢掉。

### 3.3 哪些任务最容易因为跑得慢而被丢掉

行为对数概率最好在生成的时候就存下来。事后重算，要有当时的旧权重，推理环境也得完全一致。异步集群里，旧权重往往早就被覆盖了。

![异步 Agent Rollout（AReaL）：拆开长尾等待，记录各段动作对应的策略版本](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-3.png)

*图 5：上排同步 RL 被单条最长多轮交互卡在全局同步障上；下排异步解耦后，同一次更新会混入跨版本轨迹，因此右侧四项输入视图、版本、行为概率与环境边界契约必须随每条 `trajectory` 落盘。*

假设最多允许落后三个版本。查馆藏花十秒，采样期间模型还没更新。改代码花了十五分钟，模型已经换了五六个版本，满足 $$w' - w_0 \gt \tau$$，整条轨迹就被丢了。即使训练器从早到晚都很忙，也可能一连几天都没学到多少真正费时间的任务。

这时[训练清单](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)里那些没能参加训练的记录就很有用。把轨迹按长度和策略版本差 `Δver` 分组，看看最长的几组里还有多少能被接收。轮数耗尽的也单列出来，跟[长回答被截断](/LLM-Training-Pipeline-Part6-RLVR/)一样，做到一半的任务直接给零分，连方向正确的解法也会受罚。可以屏蔽这类轨迹，或为它们单独设计惩罚。

---

## 四、给模型准备一个能动手的环境

### 4.1 有了正确补丁，为什么还要搭一份仓库

竞赛编程题自带标准输入输出。修一个仓库里的 bug 是另一回事。改动落在一个已有的大型代码库里，先要把依赖装齐，把失败的测试复现出来。这类测试叫 Fail-to-Pass，查的是修没修好。还要跑一遍回归测试，叫 Pass-to-Pass，查的是有没有顺手弄坏别的。训练的时候，奖励至少有三种给法。

<div style="overflow-x:auto" markdown="1">

| 奖励 | 每条轨迹开销 | 信号形态 | 真正衡量的是什么 |
|---|---|---|---|
| 与参考补丁的相似度 | 一次字符串/diff 比较 | 终局标量，可连续取值 | 写得像不像那份已知参考修法 |
| 在沙箱里跑真实测试 | 拉镜像、起容器/VM、执行测试 | 终局 0 或 1 | 该补丁是否让 F2P 与 P2P 测试全过 |
| 模型裁判 | 一次或多次前向 | 连续或离散 | 裁判认为修得对不对 |

</div>

[SWE-RL](https://arxiv.org/abs/2502.18449) 选了第一种。格式错了给 −1，格式正确就按生成补丁和参考补丁的序列相似度给 0 到 1 分。这样可以直接用公开仓库里大量合并过的 PR，不用给每一条记录重建环境。代价也很具体。一个同样能修好问题、写法却和原作者不同的补丁，可能拿到很低的分数。

所以看到论文最后列的测试通过率，我还会往前翻一下训练部分。评测时实际跑了测试，训练时完全可能只比过两份补丁。

### 4.2 从 SWE 到搜索与 GUI：环境怎么扩规模

可执行的环境从哪儿来，有几条路。[SWE-Gym](https://arxiv.org/abs/2412.21139) 从真实的 Python 仓库构建。[SWE-smith](https://arxiv.org/abs/2504.21798) 在已有的代码库里用程序合成任务。[R2E-Gym](https://arxiv.org/pdf/2504.07164#page=3) 从提交记录回译出问题描述，优先复用提交里的测试，没有测试就自动补。

先看代码和终端任务。[DeepSeek-V3.2 表 1](https://arxiv.org/abs/2512.02556) 列了四类任务，从中能看出真实的工具也可以配合成的题面。代码 agent 任务 24,667 个，代码解释器任务 5,908 个，这两类是在真实环境下提取题面。搜索任务 50,275 个，搜索工具是真的，题面是合成的。通用 agent 任务 4,417 个，环境和题面全是合成的。

[GLM-5 §4.2.1–4.2.2](https://arxiv.org/abs/2602.15763) 用 RepoLaunch 流水线自动分析仓库的依赖，生成日志解析器，提取 F2P 和 P2P 用例，建了 10,000 多个可验证的 SWE 环境，覆盖 9 种编程语言。终端这一侧，按 Harbor 规范从种子任务合成了数千个终端环境，这一路的 Docker 构建准确率超过 90%。报告还介绍了从网页语料构建任务的另一条流程。

再看深度搜索。[Search-R1](https://arxiv.org/pdf/2503.09516#page=7) 的实验用的是 2018 年的 Wikipedia 语料。索引、检索器和排序配置都冻结住，重放时的漂移会少一些。DeepSeek-V3.2 用的是真实的搜索 API，要重放，还得把当时返回的内容存下来。

另一个问题是题目从哪儿来。[GLM-5 §4.2.3](https://arxiv.org/pdf/2602.15763#page=18) 从早期的搜索轨迹里收集了超过 200 万个网页，建成知识图谱，再从子图生成多跳问题。这 200 万说的是出题语料的网页数，从它看不出每次 rollout 有没有实时联网。

最后是多应用和 GUI 环境。[Kimi K3 §4.2.5](https://arxiv.org/abs/2607.24653) 给长程个人助手搭了 Gmail、Notion、Slack、Canvas 等模拟应用，核心语义保留，又不受外部 API 限流的影响。单条轨迹跨越模拟的数天，工具调用可达数千次，上下文到百万级。桌面和浏览器的 GUI 环境，比如 [OSWorld](https://arxiv.org/abs/2404.07972)，又多出两样东西：观察是多模态的截图，UI 状态一旦改了很难撤销。重置任务时，应用状态和屏幕布局都要恢复。

### 4.3 一次要启动多少个沙箱

同一个测试任务，冷启动要拉镜像，等模型推理时又可能长时间占着内存。GPU 作业要是被抢占了，还得知道最后一条命令到底执行完了没有。这三段开销适合分开看。

<div style="overflow-x:auto" markdown="1">

| 维度 | DeepSeek-V4 — **DSec**（[§5.2.5](https://arxiv.org/abs/2606.19348)） | Kimi K3 — **多种运行时及 AgentENV**（[§5.3.2](https://arxiv.org/abs/2607.24653)） |
|---|---|---|
| 核心定位与规模 | Rust 三组件（Apiserver/Edge/Watcher）架于 3FS；单集群管理数十万并发沙箱 | 容器、GPU 沙箱和基于 Firecracker 的 AgentENV。K3 训评累计创建 51,219,741 个沙箱、覆盖 1,505,678 个镜像 |
| 隔离与执行形态 | 统一 `libdsec` SDK 抽象 4 种底座：预热 Function Call 池、Docker+EROFS、Firecracker microVM、QEMU fullVM，切换只改参数 | 早期容器运行时多次被激进 agent 操作触发内核 panic/死锁；改用 Firecracker microVM，支持挂载磁盘、套娃起容器甚至起虚拟机 |
| 镜像加载与内存密度 | 容器用 3FS 只读 EROFS 按需拉取数据块，microVM 用 `overlaybd` 写时复制；去重 page-cache 并优化容器自旋锁竞争 | `OverlayBD` + 自研 `ublk` 驱动 + P2P 传输实现亚秒级大规模拉起；写时复制与页缓存优化，实测内存超售比最高达 6.5× |
| 生命周期与 RL 协同 | 每个沙箱的有序命令与结果日志支持抢占后客户端快进重放——对已完成命令直接返回缓存结果，避免重复执行非幂等操作 | 增量脏页快照最低延迟 133 ms checkpoint / 49 ms resume；支持 Pause/Resume（等待模型推理最高可占沙箱生命周期的 98%，暂停期间零 CPU/内存占用）、Fork（无副作用克隆供判题）与 Snapshot |

</div>

两列的规模数字不能相除。DSec 说的是单个集群同时跑多少实例，K3 数的是整个训练和评测周期里一共创建过多少沙箱。

K3 的报告里，等模型推理的时间最多能占沙箱生命周期的 98%。所以暂停必须做得足够便宜。

再说回放。假设补丁刚写进去，训练作业就被抢占了。恢复时有两件事要做。生成服务靠 token WAL 接着解码。DSec 那边沙箱还留着，它要把上次写入返回的 `ok` 原样交还给客户端。要是直接再写一次，工作树可能已经变了。

---

## 五、Agent 的成功率该怎么算

### 5.1 试几次总能成功，还是每次都能成功

一道编程题，模型写十份解答，有一份能通过测试，至少说明它有机会做出来。这是[推理模型评测里常用的 `pass@k`](/LLM-Training-Pipeline-Part6-RLVR/)。可要是同一个助手替我查十次馆藏，九次都说查不到，剩下一次查到了，我大概不会放心用它。[τ-bench](https://arxiv.org/abs/2406.12045) 因此还看另一个数：独立跑 $$k$$ 次，全部成功的概率，记作 $$\mathrm{pass}^{k}$$。

两个数可以从同一批运行里无偏地估出来。每道题独立同分布地跑 $$n$$ 次，要求 $$n \ge k$$。同一批 $$n$$ 次运行可以反复用，凡是 $$k \le n$$ 的都能估。某道题 $$n$$ 次里成功了 $$c$$ 次，先逐题算组合数的比例，再跨任务取平均：

$$
\mathrm{pass}@k = \mathbb{E}_{\mathrm{task}}\!\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right],\qquad
\mathrm{pass}^{k} = \mathbb{E}_{\mathrm{task}}\!\left[\frac{\binom{c}{k}}{\binom{n}{k}}\right]
$$

拿一道单次成功率 $$p = 0.6$$ 的题算一下。$$k=8$$ 时，$$\mathrm{pass}@8 = 1 - 0.4^8 \approx 0.9993$$，$$\mathrm{pass}^8 = 0.6^8 \approx 0.0168$$，差了将近 60 倍。

这 60 倍有个前提：只有这一道题，或者题集里每道题的 $$p$$ 都是 0.6。换一个 10 道题的评测集，平均 `pass@1` 也是 `0.6`，实际上是 6 道必过（$$p=1$$）加 4 道必挂（$$p=0$$）。按上面的式子先逐题算再平均，$$\mathrm{pass}@8 = \mathrm{pass}^8 = 0.6$$。这回两个数一样大，没有那 60 倍的差距。

这是 Jensen 不等式的老问题，先平均再取 8 次方，和先取 8 次方再平均，结果不一样。两组算术和 $$n \lt k$$ 的边界，[verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 里都验过。所以看报告里的 $$\mathrm{pass}^k$$，除了均分，还要看各题的成功率是怎么分布的。

![pass@k 与 pass^k 随 k 的走向，以及两个评测冻结的东西](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-5.png)

*图 6：上排曲线为单题 $$p=0.6$$ 的理论值（均质情形下 $$k=8$$ 两者差近 60 倍；题库高度极化时差距会收缩）；下排并列对话与代码/终端两类评测需要冻结的要素。*

### 5.2 当用户也在做决定

[τ-bench（第 4 页）](https://arxiv.org/abs/2406.12045) 冻结的是领域策略、工具接口和模拟用户。它的单题奖励是两项相乘：任务结束时数据库的状态对得上，回复里包含了所有必需的信息。有明确信息回复要求的题目，两项要同时满足。就算这样，拿了 1 分的轨迹，仍然可能漏掉一些没写进终态检查的对话合规细节，比如改订单之前有没有让用户确认。

后来的 [τ²-bench](https://arxiv.org/abs/2506.07982) 把设定从 agent 单方调工具，推到了双控的 Dec-POMDP，例子是电信客服。模拟用户自己也能调工具，修改共享的环境状态。考的是 agent 和用户一起排查故障的能力。[§3.3](https://arxiv.org/pdf/2506.07982#page=6) 还列了状态断言、自然语言断言和动作匹配等判据。

评测要冻结工具 schema、最大轮数、超时上限和脚手架。有模拟用户的话，扮演用户的模型版本和提示词也要固定。

训练是另一回事。如果从头到尾只用一套脚手架，模型很容易把那套 prompt 和工具格式背下来。[Kimi K3 §4.2.1](https://arxiv.org/abs/2607.24653) 在训练期的办法是做一个统一的白盒 RL 环境。它把 agent 脚手架拆成可以组合的模块：工具接口、系统提示、上下文管理、技能、子 agent。用这些模块能实例化出 Kimi Code、Claude Code、Codex、OpenClaw、Hermes 等不同的框架。RL 期间按任务组动态构造不同的脚手架配置，目的是降低对单一脚手架的依赖。

### 5.3 换个容器，成绩也会变吗

写补丁的模型、给它打分的测试、跑测试的机器，都能改变最后的通过率。2026 年初有两个例子，值得放在一起看。

第一个是 OpenAI 在 2026-02-23 停用 SWE-bench Verified。[SWE-bench](https://arxiv.org/abs/2310.06770) 的 Verified 切片，是人工从原集里筛出来的 500 道题。[OpenAI 宣布不再把它当作前沿编程评测来报告](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)。他们专门审计了其中一个子集：`o3` 独立跑了 64 次仍然没能稳定解出的题，一共 138 道（138/500）。多位资深工程师复核之后，发现这 138 道里有 59.4% 存在测试设计或题面上的缺陷。其中 35.5% 是测试太窄，功能正确的等价修法被拒了。18.8% 是测试太宽，查了题面没有声明的额外行为。还有 5.1% 是其他缺陷。另外，受测模型能复现一部分题面细节或者原始补丁。只看榜单涨了多少，很难把记忆带来的收益和解决新问题的能力分开。

第二个是换一档容器配额。[Anthropic 在 Terminal-Bench 2.0 上](https://www.anthropic.com/research/infrastructure-noise)固定了 Claude、脚手架和任务，只改资源上限。从任务规格的 1 倍放宽到 3 倍，基础设施错误率从 5.8% 降到 2.1%（$$p \lt 0.001$$），得分的变化却不显著（$$p = 0.40$$）。从 3 倍再放到不设硬上限，错误率只多降了 1.6 个百分点，到了 0.5%，得分反倒又涨了近 4 个百分点。首尾两档相差 6 个百分点（$$p \lt 0.01$$）。

为什么少报了几次错，涨的分反而更多？放宽上限后，原先有些连依赖都装不齐的任务，可以启动额外的子进程，跑完占内存很大的测试。即使两次运行都没有以基础设施故障告终，模型能试的办法也已经不同。复现实验时，容器保证能拿到多少资源、峰值最多能用多少，两个数都要记。

### 5.4 同一批题上比较两个助手

500 道题，单个模型的成功率在 50% 附近，单个比例相对真值的抽样标准误是 $$\sqrt{0.5\times 0.5/500} \approx 2.2$$ 个百分点。可是比较新模型 A 和旧模型 B 在同一批 500 题上的差值，证据有多强，看的是另一样东西：两个模型结果不一致的那些题。A 做对 B 做错的记 `b`，反过来的记 `c`。下面两组对照，净涨都是 +15 题（+3.0 个百分点），精确值由 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 验算。

<div style="overflow-x:auto" markdown="1">

| 配对情景（同 500 题） | A 对 B 对 | A 独赢 (b) | B 独赢 (c) | A 错 B 错 | 净差 (b − c) | 精确双侧 McNemar p 值 | 怎么判读 |
|---|---:|---:|---:|---:|---:|---:|---|
| 情景一（单向净胜） | 250 | 15 | 0 | 235 | +15（+3.0 pt） | 约 6.1 × 10⁻⁵ | 强证据：修复 15 题且无一倒退 |
| 情景二（互有胜负） | 150 | 115 | 100 | 135 | +15（+3.0 pt） | 约 0.34（精确 0.3397） | 现有样本不足以确认胜率差异，有 100 题从对变错 |

</div>

如果每题只跑一次，结果只有成败两种，可以用精确双侧 McNemar 检验。像 τ-bench 那样每题独立重复多次，就把同一任务的结果放在一起，按任务做配对 bootstrap。换一批题带来的波动、重复生成的波动、环境与工具的波动，来源各不相同。[比较两个学生模型的上线表现](/LLM-Training-Pipeline-Part8-Distill-Eval/)时也会用到这种配对。

---

## 六、换了新模型，原来的机器还能跑吗

假设新版的修复率高了四个点，刚巧评测用的机器也升级了。想知道原来那批机器上的用户能不能感受到改进，可以先拿已有的运行记录做几项比较。

<div style="overflow-x:auto" markdown="1">

| 先查什么 | 看哪项信号 | 怎么对照 | 对应结论 |
|---|---|---|---|
| 工具 schema 与截断规则 | `tool_schema_version`、`obs_truncation` 是否一致 | 用旧版 schema 重跑同一个 checkpoint | 配置不同，暂不能分离权重贡献 |
| 容器配额与环境可用率 | CPU/内存硬上限、`infra_timeout` 占比、宿主机负载 | 固定同一权重，在严/宽两档配额下重跑并回放旧成功轨迹 | 基础设施错误变多或宽配额直接拉高分，先修配额与环境 |
| 脚手架与评测配置 | 最大轮数、超时上限、模拟用户版本、思考保留规则 | 逐项还原成旧配置（排查是否用 `user` 角色模拟了工具返回） | 找到哪一项系统配置带来差值 |
| 权限边界与测试完整性 | `network`、测试文件前后哈希、git 历史 | 对离线仓库任务，分开测试断网、只读和隔离复跑 | 查访问与修改记录，区分泄漏和合法依赖被阻断 |
| 观察伪造与 TITO 边界 | 调用后有无不经环境的“返回”、动作数与 logprob 数是否一致 | 核对原始 token ID 和 §1.2 移位前后的掩码 | mask、停止符或重分词对齐问题 |
| 异步陈旧度偏斜 | 「轨迹长度 × `Δver`」二维表里长轨迹丢弃率 | 检查是否只吃到了短题，或 GRPO 组因环境崩溃达到或超过一半被大量丢弃 | 异步调度、陈旧度阈值或沙箱稳定性问题 |
| 策略权重本身 | 以上六项全部锁定一致 | 同配置配对对比上一个 checkpoint | 按题估计该配置下的权重差异与不确定性 |

</div>

如果两次用的容器确实不同，我会让新旧模型都在两档配额下各跑一次，题目、工具和脚手架不变。每道题先算出两档配额下换模型各自的收益，再看两者相差多少。做配对 bootstrap 估计差值区间时，同一道题的四个结果要一起抽。

假设在新容器里，换模型能让修复率提高四个百分点，搬回老机器却一点没涨。挑一道只有新容器里能修好的题，我想看的第一样东西是它最初那次测试的日志。

大容器里，模型读到的是 `ValueError`，后面跟着出错的文件和行号。小容器里，同一条命令可能只来得及返回一句 `Killed`。从这一轮起，两个助手手里的线索就已经不一样了。

---

## 参考资料

- [Anthropic, Quantifying infrastructure noise in agentic coding evals (2026)](https://www.anthropic.com/research/infrastructure-noise)
- [OpenAI, Why SWE-bench Verified no longer measures frontier coding capabilities (2026-02-23)](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)
- [DeepSeek-V4 Technical Report (2026)](https://arxiv.org/abs/2606.19348)（§5.2.3 Token 级 WAL 与可抢占 rollout、§5.2.5 DSec 沙箱平台）
- [Kimi K3 Technical Report (2026)](https://arxiv.org/abs/2607.24653)（§4.1.2 Partial Rollout / Agentic GRM / 推理预算、§4.2.1 动态脚手架、§5.3.1 外置 KV 池、§5.3.2 AgentENV）
- [GLM-5 Technical Report (2026)](https://arxiv.org/abs/2602.15763)（§3.6 slime / PD 分离、§4.1.2 TITO / 直接双侧 IS / 崩溃组处理、§4.2 SWE/Terminal/Search 环境合成）
- [DeepSeek-V3.2 Technical Report (2025)](https://arxiv.org/abs/2512.02556)（§3.2.1 工具调用思考保留、§3.2.3 表 1 任务合成、§4.4 搜索上下文管理）
- [Kimi K2 Technical Report (2025)](https://arxiv.org/abs/2507.20534)（离线合成过滤 Rubric、在线 Self-Critique Rubric 与可验证锚点、token 预算/PTX/温度衰减）
- [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning (2025)](https://arxiv.org/abs/2505.24298)
- [Qwen3-8B 公开对话模板](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json)
- [Piché et al., PipelineRL: Faster On-policy Reinforcement Learning for Long Sequence Generation (2025)](https://arxiv.org/abs/2509.19128)
- [Hilton et al., Batch size-invariance for policy optimization (2021)](https://arxiv.org/abs/2110.00641)
- [Feng et al., Group-in-Group Policy Optimization for LLM Agent Training / GiGPO (2025)](https://arxiv.org/abs/2505.10978)
- [Kazemnejad et al., VinePPO: Refining Credit Assignment in RL Training of LLMs (2024)](https://arxiv.org/abs/2410.01679)
- [DeepSeek-R1 (2025)](https://arxiv.org/abs/2501.12948)（过程奖励未进入大规模 RL）
- [Wei et al., SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution (2025)](https://arxiv.org/abs/2502.18449)
- [Pan et al., Training Software Engineering Agents and Verifiers with SWE-Gym (2024)](https://arxiv.org/abs/2412.21139)
- [Yang et al., SWE-smith: Scaling Data for Software Engineering Agents (2025)](https://arxiv.org/abs/2504.21798)
- [Jain et al., R2E-Gym: Procedural Environments and Hybrid Verifiers for Scaling Open-Weights SWE Agents (2025)](https://arxiv.org/abs/2504.07164)
- [Jin et al., Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning (2025)](https://arxiv.org/abs/2503.09516)
- [Xie et al., OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments (2024)](https://arxiv.org/abs/2404.07972)
- [Yao et al., τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains (2024)](https://arxiv.org/abs/2406.12045)
- [Barres et al., τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment (2025)](https://arxiv.org/abs/2506.07982)
- [Jimenez et al., SWE-bench: Can Language Models Resolve Real-World GitHub Issues? (2023)](https://arxiv.org/abs/2310.06770)
- [Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models (2022)](https://arxiv.org/abs/2210.03629)
