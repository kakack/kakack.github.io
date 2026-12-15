---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（七）：轨迹末端的奖励，以及怎样验证一个 agent
date: 2026-11-4
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

同一个 Claude，同一套脚手架，同一批 Terminal-Bench 2.0 任务。在 [Anthropic 的基础设施噪声实验](https://www.anthropic.com/research/infrastructure-noise)里，把容器资源上限从任务规格的 1 倍放宽到 3 倍，基础设施错误率从 5.8% 降到 2.1%（$$p \lt 0.001$$），得分变化却不显著（$$p = 0.40$$）。再从 3 倍放到不设硬上限，错误率只多降了 1.6 个百分点（到 0.5%），得分反倒涨了近 4 个百分点——全跨度拉开 **6 个百分点**（$$p \lt 0.01$$）。多出来的资源究竟帮 agent 做成了什么？

假设 agent 在第 11 轮调用测试，容器突然退出。是补丁把内存用光了，还是同一条命令在没打补丁的仓库里也会被杀掉？如果训练系统把两种结果都记成 0，再跟同组轨迹一起算优势，模型可能连一次正确的测试调用也会少做。先看一条测试失败后又恢复的轨迹。

<!-- more -->

---

## 一、轨迹表示：谁生成了这个 token，环境看到了什么

### 1.1 一条轨迹是一段交替增长的 messages

写成[第四篇](/LLM-Training-Pipeline-Part4-SFT/)的 `messages`，一条 agent 轨迹只是多了两类片段：assistant 消息里的工具调用，以及 `tool` 角色返回的环境观察。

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

注意第二轮：`edit_file` 返回 `ok` 只说明文件写入成功，**不足以让助手声称「测试通过」**；只有再次调用 `run_tests` 读到 `PASSED` 之后，最终结论才有环境观察作依据。模型生成的思考、正文与工具调用是动作；环境返回的 `tool` 观察默认和 `user` 内容一样不进损失、也不进 RL 动作掩码。训练环境模拟器时，才会专门拿工具返回作预测目标。

![奖励放在轨迹末端](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-1.png)

*图 1：实线是数据与标量权重流向，虚线是回传给策略模型 $$\pi_\theta$$ 的反向梯度——终端奖励/优势只作数值权重加权动作 token 的对数概率梯度，不对环境、工具或判题器反传。观察默认不进损失也不计入 `action_mask`。*

### 1.2 SFT 的 `labels`、RL 的 `action_mask`，以及 TITO

[第四篇](/LLM-Training-Pipeline-Part4-SFT/)已经讲过聊天模板 header 的坑，但在多轮 agent 里，**仅仅按 `role == "assistant"` 重建两个 mask 是不够的**。SFT 的监督目标与 RL 的实际采样动作来源并不相同：

- **轨迹 SFT 的 `labels`**：监督所有要求模型学会生成的载荷与停止符，模板注入的 role header 与 `tool` 观察填 `-100`；
- **轨迹 RL 的 `action_mask`**：只能覆盖策略在 rollout 中**真正采样出来**的 token。预填的 assistant 前缀（prefill）、推理脚手架硬拼上去的停止符，或者触发截断后由框架补写的 EOS，虽然都在 assistant 消息里，却不是当前策略采出来的，不能仅凭角色写进 `action_mask`。

工程上更隐蔽的错位来自**重分词**。[GLM-5 §4.1.2](https://arxiv.org/abs/2602.15763) 把它总结为 **TITO（Token-in-Token-out）** 与 **Text-in-Text-out** 的差别：如果 rollout 引擎只返回拼接好的纯文本、训练端再重新 tokenize 拼轨迹，分词边界、空白规范化、截断位置或特殊 token 落点会出现细微偏移，直接破坏采样动作与行为对数概率的逐 token 对应。GLM-5 因此在服务边界放了一层 **TITO Gateway**，拦截推理请求并直接记录 token ID 和元数据。训练端另用 rollout 返回的逐 token 对数概率构造重要性比。

假如第 11 轮之前把十页日志压成了一段摘要，重算第 11 轮的概率就要用这段摘要。第 10 轮还看得见完整日志，它的概率得回到旧视图算。**下面的函数一次处理一份输入视图，只标这份视图中要计分的动作**，前几轮重复出现的历史只作条件。每一段的半开区间都相对当前视图编号，同一轮内切换权重就另起一段。与[第二篇](/LLM-Training-Pipeline-Part2-Pretrain/)一样，位置 $$t$$ 的 logit 预测 `token_ids[t + 1]`，函数返回值已经和 `logits[:-1]` 对齐。若用[第四篇](/LLM-Training-Pipeline-Part4-SFT/)里内部会做 shift 的 CausalLM 接口，应传未移位、与输入等长的 labels。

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

单测要逐位置核对掩码、目标 ID 和行为 logprob。比如工具报错里有 `ValueError`，模型解释原因时也写了 `ValueError`，两份文本相同，前者属于观察，后者才是采样动作。仅凭解码后的文字是否重复，查不出这个边界。

如果把工具返回也标成预测目标，训练会奖励模型自己续写测试输出。脚手架应该在识别出完整调用时交给工具执行，只接受工具通道实际返回的结果。调用结束和最终回答结束是两种事件，模板可以共用一个停止符。例如 [Qwen3-8B 的模板](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json)用 `<tool_call>` 标内容边界，两类 assistant 消息都以 `<|im_end|>` 收尾。SFT 监督部署时要模型生成的结束符，RL 只记录实际采样到的动作。

### 1.3 交错思考、上下文管理与真实输入视图

把推理模型接进工具循环时，很快会撞上**思考痕迹怎么管**的问题。[DeepSeek-V3.2 §3.2.1](https://arxiv.org/abs/2512.02556) 报告，如果沿用 R1 在多轮对话里每轮丢弃历史 `<think>` 的做法，模型每次收到工具返回后都要重新推演整道题，token 浪费极重。他们因此改用面向工具调用的保留规则：

- 只有当**新的 `user` 消息**进入对话时，才丢弃历史思考内容；同一用户请求内仅追加 `tool` 返回时，全程保留思考痕迹；
- 即使思考痕迹被移除，历史的工具调用与返回结果依然保留在上下文里。

这个细节直接绑死在脚手架协议上：DeepSeek-V3.2 特别指出，像 Roo Code 或 Terminus 这类用 `user` 消息来模拟工具返回的框架，会不断触发丢弃规则，可能丢掉本来能复用的思考。

当交互拉长到几十上百轮，即便 128K 窗口也会被工具输出塞满。[DeepSeek-V3.2 §4.4](https://arxiv.org/abs/2512.02556) 在 BrowseComp 上测试了窗口用量超过 80% 时的测试时算力扩展策略：`Summary` 把溢出轨迹摘要后重启，`Discard-75%` 丢弃前 75% 工具调用历史，`Discard-all` 直接清空此前全部工具调用历史。实验里 `Summary` 扩展到平均 364 步达到 60.2，`Discard-all` 达到 67.6（注意两者对应不同的计算预算，不能脱离实际步数与 token 成本直接横比）。对训练系统而言，更关键的工程推论在于：**真实交互环境本来就可能是部分可观测的，而截断、摘要或清空历史会进一步丢弃信息**——训练端计算对数概率时，必须以该轮模型实际看到的输入视图 $$h_k$$ 为条件，而不能把折叠前的原始全量日志直接拼起来重算。

### 1.4 轨迹元数据、环境泄漏与长观察开销

下面截取一条教学轨迹的第 11 轮。为方便手算，用 10 个示意 token 表示当时的视图。前 2 个是上下文，接着 2 个是助手预填，最后 1 个是外补停止符。假设离线制作 SFT 样本时希望学生自己写出预填和结束符，监督区间就是 `[2,10)`。本次 RL 只采了中间 5 个，前三个来自版本 1840，后两个来自 1843。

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

将这三个数组传给上面的函数，得到的动作掩码应为 `[0,0,0,1,1,1,1,1,0]`。例如，版本 1843 采出的第一个 token 是 `17`，它在位置 7，对应 `logits[6]` 和行为 logprob `-0.4`。完整轨迹需保留每轮视图或可重建它的记录，包括工具版本、截断策略和权限。回到修补仓库的例子，还要分清答案泄漏与环境无法复现这两类风险。

<div style="overflow-x:auto" markdown="1">

| 泄漏或不一致 | 模型看到了什么 | 至少留痕 |
|---|---|---|
| 沙箱能联网 | 搜到题目的原帖或公开修复提交 | `network` 字段；访问过的域名列表 |
| 仓库带着未来历史 | git log 里已有修复该 issue 的提交 | 镜像哈希；检出的提交号 |
| 测试文件可写 | 直接改掉或删掉失败的断言 | 测试文件在任务前后的哈希 |
| 工具不幂等 | 重放同一命令会重复扣款或写入 | 请求 ID、调用结果与执行状态 |
| 环境时钟未冻结 | 依赖当前日期的逻辑在重放时变了 | 环境时钟快照配置 |

</div>

第三行就是最典型的 agent 版 reward hacking：奖励是测试通过，最短路径是让测试不再检查。把测试文件设为只读，或在任务结束后在隔离环境中用原始测试复跑，本身就是奖励定义的一部分。

观察即使不作预测目标，仍占上下文、消耗注意力计算，后续动作的损失也可以通过注意力传回这些位置。假设两条等长序列前向和反向的总计算量相同，一条所有可预测位置都受监督，另一条只有 20% 受监督，那么后者**每个直接受监督的 token 分摊的计算量约为前者的 5 倍**。跟普通 SFT 比还得看两边各自的有效标签比例。

![一条工具轨迹上各片段是否进损失](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-4.png)

*图 2：token 级的一条轨迹。蓝色标出本例中既作为 SFT 目标又由策略实际采样的载荷。其他轨迹的两套掩码可能不同。虚线边框只作上下文条件，实线是数据与标量权重流向，虚线箭头是反向梯度。片段宽度仅为示意。*

---

## 二、多轮信用分配、奖励设计与失败分桶

### 2.1 从单比特终局奖励到多轮信用分配

第 $$k$$ 轮（$$k=1,\dots,T$$）模型看到的实际输入视图记为 $$h_k$$，采样输出的动作 token 序列记为 $$a_k = (y_{k,1}, \dots, y_{k,L_k})$$，整轮对数概率自然分解为 $$\log \pi_\theta(a_k \mid h_k) = \sum_{j=1}^{L_k} \log \pi_\theta(y_{k,j} \mid h_k, y_{k,\lt j})$$。在**同策略（on-policy）、无折扣、仅有终局标量回报 $$R$$**，且每题基线 $$b$$ 固定、与本次采样动作无关的前提下，策略梯度为

$$
\nabla_\theta J = \mathbb{E}\!\left[\sum_{k=1}^{T}\sum_{j=1}^{L_k} \nabla_\theta \log \pi_\theta(y_{k,j}\mid h_k, y_{k,\lt j})\,\big(R - b\big)\right]
$$

这里给每轮乘的都是同一个 $$R-b$$。换到[第六篇的 GRPO](/LLM-Training-Pipeline-Part6-RLVR/)，组内均值把当前轨迹也算在内，已经不满足上式的独立性条件。设同题独立采样 $$G \gt 1$$ 条，记其余轨迹均值为 $$\bar R_{-i}$$。仅看减均值这一步，$$R_i-\bar R = \frac{G-1}{G}(R_i-\bar R_{-i})$$。四条奖励为 `[1,0,0,0]` 时，成功轨迹减全组均值得 0.75，减其余三条的均值得 1。GRPO 还会按组内标准差归一化。无论选哪种基线，只要每条轨迹共享一个优势，就分不出同一轨迹里哪一轮值得奖励。

设想两条都拿 0 分的轨迹：一条第 1 轮就打开了错文件，后面 15 轮全在做无用功；另一条前 15 步全对，最后一步补丁少写了一个括号。如果二者在同一组，且另有成功轨迹使组内基线 $$b \gt 0$$，仅按终局结果减均值，两条轨迹里的每一个动作都会分到相同的负权重 $$R - b \lt 0$$，式子完全分不清哪一轮有功、哪一轮犯错。若要比较同一初态下的解法，应把同组轨迹重置到**相同的初始环境状态**（同一 git 提交、同一数据库快照、同一模拟用户设定）；重置不干净，减掉的就不只是任务难度。

如果想判断第一次工具调用到底有没有用，一个直接的办法是比较同一状态下的后续分支。

- **学术界的细粒度信用分配路线**：经典路线是把轮次建模成带折扣 $$\gamma \lt 1$$ 的 Turn-level MDP，并训练状态价值网络（Critic + GAE）；在无 Critic 的组相对路线里，**[GiGPO（§3）](https://arxiv.org/abs/2505.10978)** 在整条轨迹的 episode 级相对优势之外，复用不同轨迹里落在**相同锚点状态**上的已有分支，补算一步级的局部相对优势；**[VinePPO](https://arxiv.org/abs/2410.01679)** 则直接从中间前缀另采多条续写做蒙特卡洛估值。在沙箱里，前一种方法要认出相同状态，后一种要能从同一状态重新出发。即使两次终端输出一样，工作树里还没提交的文件也可能已经不同。
- **公开训练报告里能确认的信号**：[DeepSeek-V3.2 §3](https://arxiv.org/pdf/2512.02556#page=6) 给推理和 agent 任务配了结果奖励、长度惩罚和语言一致性奖励。[Kimi K3 §4.2.5–4.2.6](https://arxiv.org/pdf/2607.24653#page=16) 给长程助手任务设置逐事件评估，还允许模型在自主执行任务中根据 verifier 反馈修改方案。模型看得见中途反馈，和优化器给每一步算了独立优势，是两件不同的事。

### 2.2 三类奖励与 2025–2026 演进

奖励什么时候给、由谁给，可以分开选。规则和模型都能评中间步骤，也都能等到终点再打分。下面列三种常见组合。

<div style="overflow-x:auto" markdown="1">

| 格 | 奖励从哪来 | 容易诱发的捷径 | 至少要查 |
|---|---|---|---|
| 终端规则 | 任务结束时的测试或约束检查 | 改测试、对检查做特判 | 测试只读；隔离环境用原始测试复跑 |
| 过程检查（PRM） | 每一步的规则或模型打分 | 刷能得分的中间步；重复调用 | 步数与奖励相关性；重复调用率 |
| Rubric / 裁判模型 | 模型按评分表或成对比较打分 | 迎合裁判口味；靠写长刷分 | 裁判在可验证任务上的校准准确率；长度偏置 |

</div>

[DeepSeek-R1](https://arxiv.org/abs/2501.12948) 已经交代过为什么没有把过程奖励模型（PRM）放进大规模 RL：步骤边界难切、标注扩不了规模，且引入学习型打分容易重新掉回 reward hacking。

同一张评分表，放在合成数据筛选和在线 RL 中，起的作用不同。以 [Kimi K2](https://arxiv.org/abs/2507.20534) 与 [Kimi K3](https://arxiv.org/abs/2607.24653) 为例。

- **Kimi K2 的两处同名 Rubric 必须拆账**：一处是进 SFT 之前的**离线合成数据过滤**（先造真实与合成工具规范，再配不同 system prompt 与任务 rubric，在模拟或真实沙箱里跑出多轮轨迹后，由 judge 只留下达标轨迹进 SFT，这步没有在线 RL 梯度）；另一处是 RL 阶段的**在线 Self-Critique Rubric**，用于开放问答和写作的成对比较，同时用可验证任务上的 on-policy rollout 持续更新这个评判器，给它一个不来自自身的客观锚点，防止[第五篇](/LLM-Training-Pipeline-Part5-Preference/)提到的同源偏差自循环。此外，K2 还调整了奖励、训练目标和采样策略：token 预算截断并处罚、精选数据上的 PTX 辅助损失，以及从探索到收敛的温度衰减。
- **Kimi K3（§4.1.2 与 §4.2）的三项 2026 升级**：第一，不可验证的通用任务使用 **Agentic GRM**，保留锦标赛式组内两两比较，并强制裁判走完四步协议（读最终产物 → 生成 rubric → 按项打分 → 写 scorepad），同时引入基于冷启动基线长度 $$\ell_0$$ 的长度上限 $$\sigma \cdot \ell_0$$，超长候选在两两比较中直接判负，抑制冗长偏好；第二，在自主执行任务（AET，§4.2.6）中把 agent 与判题器隔离，配**公开诊断 verifier + 隐藏 holdout verifier + 有限提交次数惩罚**；第三，推理强度预算控制（§4.1.2）对 agent 任务统计包含思考与工具调用参数在内的累计输出 token，超过 $$\tau \cdot b_0(x)$$ 直接把任务奖励覆盖为 $$-1$$。

![Agent 三类常见评分方式与 Kimi K2 里两处不同的 Rubric](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-2.png)

*图 3：上半部分并列三类常见评分方式；下半部分拆开 Kimi K2 里两处同名机制——左框是进 SFT 前筛轨迹的离线质检，右框是在线 RL 的混合奖励闭环（虚线为回到 Policy 与持续校准 Critic 的梯度更新）。*

### 2.3 一条具体交互的三条对照轨迹与失败分桶

什么时候该补 SFT、什么时候该调奖励、什么时候该修环境，落在一条具体的只读工具交互上最清楚。下面用本地模拟工具 `search_catalog(title, author=None)` 走一遍同一请求的三条对照轨迹：

> **用户请求**：帮我查馆里有没有《统计学习方法（第2版）》可借，告诉我分馆和索书号。

<div style="overflow-x:auto" markdown="1">

| 维度 | 轨迹 A（成功恢复） | 轨迹 B（策略失败：过早放弃） | 轨迹 C（已确诊的服务故障） |
|---|---|---|---|
| **动作 1**（进 `action_mask`） | `search_catalog(title="统计学习方法（第2版）")` | `search_catalog(title="统计学习方法（第2版）")` | `search_catalog(title="统计学习方法")` |
| **观察 1**（只作上下文） | `{"hits": []}`（精确串含括号未命中） | `{"hits": []}` | `{"error": "TIMEOUT", "ms": 5000}` |
| **此时可知信息** | 仅知该精确串无命中，**不代表全馆无此书** | 同左 | 服务端超时，无馆藏信息 |
| **后续动作与观察** | 动作 2 改搜 `title="统计学习方法"` → 返回第 2 版，西区分馆 `TP181/L42` 可借 → 动作 3 答对 | 未改写查询，动作 2 直接答「馆内暂无此书」 | 触发已确认的服务异常终止 |
| **`terminated_by`** | `final_answer` | `final_answer` | `infra_timeout` |
| **失败桶归类** | 成功（reward = 1） | **模型策略错**（reward = 0） | **环境不可用桶**（不进策略梯度） |

</div>

![同一馆藏查询请求下的三条对照轨迹：成功、策略失败与环境超时](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-6.png)

*图 4：同一请求的三条对照轨迹。把合法空结果（观察 1）、模型策略错（轨迹 B）与已确认的服务故障（轨迹 C）拆进不同失败桶；汇报条件模型成功率时须同时报告环境可用率与全请求端到端成功率。*

这三条并排轨迹直接对应三条实操判断（零奖励、基线 $$b$$ 与 KL 项的数值对照见 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py)）：

1. **终局零分不自动给每步加负权重，更不能定位唯一罪魁**。策略梯度乘在动作对数概率梯度上的是优势 $$R - b$$：若同组轨迹全拿 0 分且 $$b = 0$$，奖励优势项为零（若目标另带 KL 惩罚，当策略偏离 reference 时，KL 项仍可能贡献梯度）；只有当同组存在成功轨迹使 $$b \gt 0$$ 时，轨迹 B 才收到负优势权重——且在共享参数下，一步更新也不保证每个动作 token 的概率都单调下降。更重要的是，单凭一个 0 分分不清错在“动作 1 带括号”还是“动作 2 没重试”；如果日志里大量失败卡在“首查为空就放弃”，补一批包含「空命中 → 放宽关键词重试」的 SFT 轨迹或改清工具说明，通常比指望稀疏终端奖励自己撞出来快得多。
2. **明确区分“已确认的服务故障”与“策略自己耗尽超时预算”**。空结果是合法观察，参数类型错是模型格式错，只有经过服务日志或健康检查确认的宿主机/容器/RPC 异常才归入环境不可用桶；如果模型陷入死循环反复调用重查询把任务时间耗光，那属于策略/预算失败，不能甩锅给环境。汇报时，**条件模型成功率（剔除已确认环境不可用）必须与环境可用率、全请求端到端成功率并排写出**，防止通过剔除高负载难例的超时来虚抬模型分。
3. **训练侧如何处理环境崩溃导致的残缺分组**。本例把已确认的服务故障从策略更新中排除。剔除服务故障后，原本成组的轨迹就可能凑不齐。[GLM-5 §4.1.2](https://arxiv.org/abs/2602.15763) 给出了一个清晰的生产规则：记录每条样本的失败原因并排除环境崩溃样本；如果组内剩余有效样本数**严格大于组大小的一半**（$$n_{\mathrm{valid}} \gt G/2$$），就重复已有有效样本把该组补齐（重复会改变样本权重，**不会增加独立样本数**）；如果正好一半或不足一半（$$n_{\mathrm{valid}} \le G/2$$），则整组丢弃。

---

## 三、异步 Rollout、在途 KV Cache 与策略陈旧度

### 3.1 同步长尾气泡，以及把权重切换、缓存容量与故障恢复拆开看

同步 RL 等一批里最慢的那条轨迹跑完，再统一更新权重。在 agent 任务里，轨迹长度和工具耗时有极长的尾巴。算一笔最直观的账：固定 64 个 rollout 槽位、不支持中途回填，其中 63 条轨迹各用 1 分钟、1 条用 20 分钟，这批墙钟时间就是 20 分钟，槽位时间占用率只有 $$(63\times 1 + 20)/(64\times 20) \approx 6.48\%$$（这是固定槽位的时间占用率，不等同于底层 GPU 算力利用率，却直白暴露了同步障的等待代价）。

**权重更新、显存紧张或机器被抢占时，正在半路上的长轨迹和它们的 KV Cache 怎么办？** 先看触发中断的原因，再看每个系统到底保存了什么。

<div style="overflow-x:auto" markdown="1">
<div style="min-width:720px" markdown="1">

| 系统 / 报告 | 核心机制 | 解决的是哪一层问题 | 对 KV Cache 与轨迹的处理 |
|---|---|---|---|
| **[AReaL](https://arxiv.org/abs/2505.24298)**（§4–5） | 生成与训练全异步解耦 + 陈旧度控制器 | **权重切换与长尾等待** | 权重热更新后，对未完成请求**用新权重重算旧 KV Cache**；控制器按陈旧度限制新请求入队 |
| **[PipelineRL](https://arxiv.org/abs/2509.19128)**（pp.1, 9–10） | 流式异步生成 + 在途权重热更新 | **权重切换时的重算开销** | 权重更新后**直接复用旧前缀 KV Cache** 继续解码；其 128 H100 长推理实验测得约 2× 为整套系统相对传统基线的学习加速，不能单归功于缓存复用 |
| **[Kimi K3](https://arxiv.org/abs/2607.24653)**（§4.1.2, §5.3.1） | 同步框架 + Partial Rollout（$$\lambda$$）+ 外置 KV 池 | **1M 上下文下的长尾与 DRAM/KV 容量** | $$N$$ 题各采 $$K$$ 条，完成 $$\lambda N K$$ 条即暂停，单题 $$K$$ 条全齐才送训；轮内被驱逐的空闲前缀与 KDA 状态按 **write-back** 写入 CPU DRAM 池（训练态卸至 NVMe），**rollout 轮结束后即释放该池**（不代表跨权重沿用旧 KV），配自动限流调度器 |
| **[DeepSeek-V4](https://arxiv.org/abs/2606.19348)**（§5.2.3） | 可抢占、容错 Rollout 服务 + Token 级 WAL | **集群抢占与硬件故障恢复** | 每生成一个 token 写进 WAL；抢占时存 KV，致命故障时用 WAL 重跑 prefill 重建 KV；报告指出**随机从头重采会引入长度偏差**（短回答更易在中断前完结），若采用确定性同种子重放虽可避免偏差（与[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)一致），但要重付解码算力 |
| **[GLM-5 / slime](https://arxiv.org/abs/2602.15763)**（§3.6, §4.1.2） | HTTP 服务化 Rollout + PD 分离 + DP 亲和路由 | **多轮长前缀干扰与跨轮前缀复用** | Prefill 与 Decode 分离，防止多轮长前缀 prefill 在 DP-attention 下打断 decode；同一 rollout 的连续轮次路由到同一 DP rank 复用 KV |

</div>
</div>

### 3.2 陈旧度控制：AReaL 解耦 PPO vs GLM-5 直接双侧 IS

一旦轨迹跨过一次甚至多次权重更新，采样数据的行为策略就不再等于当前待更新策略。两条公开的数学处理路径很值得并排对照：

**第一条是 [AReaL](https://arxiv.org/abs/2505.24298) 的解耦 PPO**。标准 PPO 里，旧策略同时扮演“生成数据的行为策略”和“限制步幅的近端锚点”。异步后两者不再是同一个权重，AReaL 沿用 [Hilton 等（2021）](https://arxiv.org/abs/2110.00641) 的思路把它们拆开：行为策略 $$\pi_b$$ 对应每个 token **实际生成时**的分布，近端策略 $$\pi_{\mathrm{prox}}$$ 则是在 global batch 凑齐到达训练端时，按本步更新前参数重新前向算出的概率。将动作按实际生成顺序展开，用 $$y_t$$ 表示第 $$t$$ 个动作 token，$$c_t$$ 表示生成它时可见的上下文：

$$
\mathcal{J}(\theta) = \mathbb{E}\!\left[\frac{\pi_{\mathrm{prox}}(y_t\mid c_t)}{\pi_b(y_t\mid c_t)}\,\min\!\big(u_t\,\hat{A}_t,\ \mathrm{clip}(u_t, 1-\varepsilon, 1+\varepsilon)\,\hat{A}_t\big)\right],\qquad u_t = \frac{\pi_\theta(y_t\mid c_t)}{\pi_{\mathrm{prox}}(y_t\mid c_t)}
$$

外层比值用采样当时的行为概率做分母，内层裁剪以近端策略为参照。外层没有同样的裁剪上界，因此 AReaL 在生成端就会限制可能超出陈旧度预算的新请求。这里有个很容易漏掉的区别。若像 PipelineRL 那样跨版本沿用 KV，哪怕找回当前解码版本的完整权重，把整个前缀重新 prefill 一遍也未必得到当时的行为概率。旧 KV 里还有早期权重的计算结果。

**第二条是 [GLM-5 §4.1.2（式 3–5）](https://arxiv.org/abs/2602.15763) 的直接双侧重要性采样掩码**。在异步多轮轨迹频繁跨越多个权重版本时，维护或重算历史旧策略 $$\pi_{\theta_{\mathrm{old}}}$$ 的成本很高。GLM-5 干脆省去单独的 $$\pi_{\theta_{\mathrm{old}}}$$ 前向，直接拿 rollout 引擎吐出的对数概率算重要性比 $$r_t(\theta) = \exp\!\big(\log \pi_\theta(y_t\mid c_t) - \log \pi_{\mathrm{rollout}}(y_t\mid c_t)\big)$$，然后用开区间双侧校准函数把越界 token 自身的权重置零。下式按最大化目标来读，若代码用最小化损失则取负号：

$$
\mathcal{L}(\theta) = \mathbb{E}_t\!\left[f\!\big(r_t(\theta); \epsilon_\ell, \epsilon_h\big)\,\hat{A}_t\,\log \pi_\theta(y_t\mid c_t)\right],\qquad
f(x; \epsilon_\ell, \epsilon_h) = \begin{cases} x, & 1 - \epsilon_\ell \lt x \lt 1 + \epsilon_h \\ 0, & \text{otherwise} \end{cases}
$$

两个严格边界细节（已入 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 验算）：第一，双侧校准是**严格开区间**，端点 $$1-\epsilon_\ell$$、$$1+\epsilon_h$$ 与外侧权重均为 `0`（论文式 3 没有写明是否对 $$f$$ 加 stop-gradient，固定优势、令 $$z=\log \pi_\theta$$，区间内若把权重视为常数，单项对 $$z$$ 的导数是 $$r\hat A$$，若也对 $$r$$ 求导则变成 $$r(1+z)\hat A$$）；第二，GLM-5 同时设置陈旧度过滤，仅当一条轨迹最旧分段与当前权重的版本差**严格大于**阈值（$$w' - w_0 \gt \tau$$）时整条丢弃。

### 3.3 轨迹落盘契约与「长度 × 陈旧度」二维监控

最稳妥的记录方式是在生成时保存每个动作的行为对数概率——事后重算需要当时的旧权重与完全一致的推理环境，异步集群里旧权重往往早已被覆盖。

![异步 Agent Rollout（AReaL）：拆开长尾等待，锁死轨迹版本](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-3.png)

*图 5：上排同步 RL 被单条最长多轮交互卡在全局同步障上；下排异步解耦后，同一次更新会混入跨版本轨迹，因此右侧四项输入视图、版本、行为概率与环境边界契约必须随每条 `trajectory` 落盘。*

异步系统里最隐蔽的退化不是吞吐没涨，而是**陈旧度上限专杀慢而难的题**。例如阈值取 3，短题 10 秒内跑完、期间没有换权重，而长题要跑 15 分钟，跨过五六个权重版本后就会触发 $$w' - w_0 \gt \tau$$ 被丢弃。监控面板上训练器满负荷运转，实际吃到的全是简单短轨迹。因此除了总吞吐，必须把所有失败和丢弃轨迹也写进[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)的 manifest，并按**「轨迹长度桶 × 策略版本差 `Δver`」**建一张二维监控表，核对长轨迹的接受率有没有被静默压成零。到达轮数上限的轨迹也要单独标记：它和[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)的超长截断一样，直接记成 0 分会把“方向正确但未做完”的轨迹当错题打压，应显式配置掩码或独立惩罚，而不是默默混进错误桶。

---

## 四、可执行环境、任务合成与沙箱基础设施

### 4.1 一次仓库补丁从失败测试到冻结验收：三种奖励与成本账

竞赛编程题自带标准输入输出，仓库级工程修复完全不同：改动落在一个已有大型代码库里，先要装齐依赖、复现失败测试（Fail-to-Pass，检查修没修好），还要跑过回归测试（Pass-to-Pass，检查有没有顺手弄坏别的）。训练阶段至少有三类奖励可选：

<div style="overflow-x:auto" markdown="1">

| 奖励 | 每条轨迹开销 | 信号形态 | 真正衡量的是什么 |
|---|---|---|---|
| 与参考补丁的相似度 | 一次字符串/diff 比较 | 终局标量，可连续取值 | 写得像不像那份已知参考修法 |
| 在沙箱里跑真实测试 | 拉镜像、起容器/VM、执行测试 | 终局 0 或 1 | 该补丁是否让 F2P 与 P2P 测试全过 |
| 模型裁判 | 一次或多次前向 | 连续或离散 | 裁判认为修得对不对 |

</div>

[SWE-RL](https://arxiv.org/abs/2502.18449) 给出的规则奖励例子正是第一行——格式错误得 −1，格式正确再按生成补丁与参考补丁的序列相似度给 0 到 1 分。它直接吃公开仓库 PR 历史，免去了给每条 PR 构建可执行环境的巨额成本，才把规模拉了起来；代价也明摆在定义里：一个等价但写法不同的正确修复得分反而低。需要始终守住一条事实边界：**评测协议用测试打分，不等于训练阶段用的就是同一套测试奖励**；看到某个模型在 SWE 榜单上的分数，不能倒推出它的训练奖励来源。

### 4.2 从 SWE 到搜索与 GUI：环境怎么扩规模

[SWE-Gym](https://arxiv.org/abs/2412.21139) 从真实 Python 仓库构建可执行环境，[SWE-smith](https://arxiv.org/abs/2504.21798) 在已有代码库中程序化合成任务。[R2E-Gym](https://arxiv.org/pdf/2504.07164#page=3) 则从提交记录回译问题描述，优先复用提交中的测试，缺测试时自动补充。

- **代码与终端任务**：[DeepSeek-V3.2 表 1](https://arxiv.org/abs/2512.02556) 清晰展示了「真实工具也可搭配合成题面」的四类配比——真实环境下提取题面的 **24,667 个代码 agent 任务**与 **5,908 个代码解释器任务**，真实搜索工具配合成题面的 **50,275 个搜索任务**，以及环境与题面全合成的 **4,417 个通用 agent 任务**。[GLM-5 §4.2.1–4.2.2](https://arxiv.org/abs/2602.15763) 基于 RepoLaunch 流水线自动分析仓库依赖、生成日志解析器提取 F2P/P2P 用例，建出了覆盖 9 种编程语言的 **10,000+ 个可验证 SWE 环境**；终端侧则通过 Harbor 规范从种子任务合成数千个终端环境，这一路的 Docker 构建准确率**超过 90%**。报告还介绍了从网页语料构建任务的另一条流程。
- **深度搜索**：[Search-R1](https://arxiv.org/pdf/2503.09516#page=7) 的实验用 2018 年 Wikipedia 语料。冻结索引、检索器及排序配置，能减少重放时的漂移。DeepSeek-V3.2 用真实搜索 API，重放时还要留存当时返回的内容。另一个问题是题目从哪儿来。[GLM-5 §4.2.3](https://arxiv.org/pdf/2602.15763#page=18) 从早期搜索轨迹收集超过 200 万个网页，构建知识图谱，再从子图生成多跳问题。这 200 万指的是出题语料的网页数，无法据此判断每次 rollout 有没有实时联网。
- **多应用与 GUI 环境的差异**：[Kimi K3 §4.2.5](https://arxiv.org/abs/2607.24653) 为长程个人助手构建了 Gmail、Notion、Slack、Canvas 等模拟应用，保留核心语义却免受外部 API 限流，单条轨迹跨越模拟数天、可达数千次工具调用与百万级上下文；而桌面/浏览器 GUI 环境（如 [OSWorld](https://arxiv.org/abs/2404.07972)）进一步引入多模态截图观察与难以撤销的 UI 状态变更，重置任务时还要恢复应用状态和屏幕布局。

### 4.3 生产级沙箱底座：DeepSeek DSec 与 Kimi AgentENV

同一个测试任务，冷启动要拉镜像，等待推理时又可能长时间占着内存。若 GPU 作业被抢占，还得知道最后一条命令到底执行完了没有。这三段开销适合分开看。

<div style="overflow-x:auto" markdown="1">

| 维度 | DeepSeek-V4 — **DSec**（[§5.2.5](https://arxiv.org/abs/2606.19348)） | Kimi K3 — **多种运行时及 AgentENV**（[§5.3.2](https://arxiv.org/abs/2607.24653)） |
|---|---|---|
| 核心定位与规模 | Rust 三组件（Apiserver/Edge/Watcher）架于 3FS；**单集群管理数十万并发沙箱** | 容器、GPU 沙箱和基于 Firecracker 的 AgentENV。**K3 训评累计创建 51,219,741 个沙箱、覆盖 1,505,678 个镜像** |
| 隔离与执行形态 | 统一 `libdsec` SDK 抽象 **4 种底座**：预热 Function Call 池、Docker+EROFS、Firecracker microVM、QEMU fullVM，切换只改参数 | 早期容器运行时多次被激进 agent 操作触发内核 panic/死锁；改用 Firecracker microVM，支持挂载磁盘、套娃起容器甚至起虚拟机 |
| 镜像加载与内存密度 | 容器用 3FS 只读 EROFS 按需拉取数据块，microVM 用 `overlaybd` 写时复制；去重 page-cache 并优化容器自旋锁竞争 | `OverlayBD` + 自研 `ublk` 驱动 + P2P 传输实现亚秒级大规模拉起；写时复制与页缓存优化，实测内存超售比**最高达 6.5×** |
| 生命周期与 RL 协同 | **每个沙箱的有序命令与结果日志**支持抢占后**客户端快进重放**——对已完成命令直接返回缓存结果，避免重复执行非幂等操作 | 增量脏页快照最低延迟 **133 ms checkpoint / 49 ms resume**；支持 **Pause/Resume**（等待模型推理最高可占沙箱生命周期的 **98%**，暂停期间零 CPU/内存占用）、**Fork**（无副作用克隆供判题）与 **Snapshot** |

</div>

两列的规模数字不能相除。DSec 看单集群同时运行多少实例，K3 数整个训评周期一共创建多少沙箱。K3 报告里，等待推理最长可占沙箱生命周期的 98%，这解释了为什么要把暂停做得足够便宜。至于回放，假设写入补丁后训练作业被抢占，恢复时有两件事要做。生成服务靠 token WAL 接着解码，保留了沙箱的 DSec 则要把上次写入返回的 `ok` 交还给客户端。若直接再写一次，工作树可能已经变了。

---

## 五、冻结切片、基础设施噪声与 2026 评测转折

### 5.1 `pass@k` vs `pass^k`，以及任务异质性陷阱

[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)用 `pass@k` 看 RL 有没有扩大模型“够得着”的能力边界；对要交给用户跑十次不能挂四次的 agent，[τ-bench](https://arxiv.org/abs/2406.12045) 提出了相反方向的稳定性指标 **$$\mathrm{pass}^{k}$$**——独立运行 $$k$$ 次**全部成功**的概率。

两者都可以从**同一批每题独立同分布的 $$n$$ 次运行**里无偏估计（前提是 **$$n \ge k$$**，复用同一批 $$n$$ 次运行即可同时估计多个 $$k \le n$$）：记某题 $$n$$ 次运行中成功了 $$c$$ 次，先逐题算组合数比例，再跨任务取平均：

$$
\mathrm{pass}@k = \mathbb{E}_{\mathrm{task}}\!\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right],\qquad
\mathrm{pass}^{k} = \mathbb{E}_{\mathrm{task}}\!\left[\frac{\binom{c}{k}}{\binom{n}{k}}\right]
$$

拿一道单次成功率 $$p = 0.6$$ 的题算一次：$$k=8$$ 时 $$\mathrm{pass}@8 = 1 - 0.4^8 \approx 0.9993$$，$$\mathrm{pass}^8 = 0.6^8 \approx 0.0168$$，相差近 **60 倍**。但这里有一个极容易忽略的 **Jensen 异质性陷阱**：这 60 倍只对**单题 $$p = 0.6$$（或全题集均质）**成立。假设一个 10 题评测集的平均 `pass@1` 同样是 `0.6`，实际却由 6 道必过题（$$p=1$$）和 4 道必挂题（$$p=0$$）组成，按上式先逐题算再平均，结果是 $$\mathrm{pass}@8 = \mathrm{pass}^8 = 0.6$$——差距是 **1 倍**，不是 60 倍（两组算术与 $$n \lt k$$ 边界均已在 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 中验证）。看报告里的 $$\mathrm{pass}^k$$，不仅要看均分，更要看题目成功率的分布形态。

![pass@k 与 pass^k 随 k 的走向，以及两个评测冻结的东西](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261104-5.png)

*图 6：上排曲线为单题 $$p=0.6$$ 的理论值（均质情形下 $$k=8$$ 两者差近 60 倍；题库高度极化时差距会收缩）；下排并列对话与代码/终端两类评测需要冻结的要素。*

### 5.2 从 τ-bench 到 τ²-bench，以及防过拟合单一脚手架

[τ-bench（第 4 页）](https://arxiv.org/abs/2406.12045) 冻结的是领域策略、工具接口与模拟用户。它的单题奖励不是只看数据库终态，而是**「任务结束时数据库状态匹配」与「回复中包含所有必需信息」两项的乘积**——对有明确信息回复要求的题目，两项必须同时满足；即便如此，拿了 1 分的轨迹也仍可能漏掉某些未写进终态检查的对话合规细节（例如修改订单前的用户确认）。后续的 **[τ²-bench](https://arxiv.org/abs/2506.07982)** 进一步把设定从单方调工具推进到**双控 Dec-POMDP**（例如电信客服场景）：模拟用户自己也能调工具修改共享环境状态，考的是 agent 与用户协同排障的能力。[§3.3](https://arxiv.org/pdf/2506.07982#page=6) 还列出了状态断言、自然语言断言和动作匹配等判据。

评测要冻结工具 schema、最大轮数、超时上限和脚手架。涉及模拟用户时，还要固定扮演用户的模型版本与提示词。训练时如果始终只用同一套固定脚手架，模型很容易背下那套特定 prompt 与工具格式。**[Kimi K3 §4.2.1](https://arxiv.org/abs/2607.24653)** 对此给出了一套直接的训练期解法——**统一白盒 RL 环境**：把 agent 脚手架拆成工具接口、系统提示、上下文管理、技能与子 agent 等可组合模块，能实例化 Kimi Code、Claude Code、Codex、OpenClaw、Hermes 等不同框架；RL 期间按任务组**动态构造不同脚手架配置**，目的是降低对单一脚手架的依赖。

### 5.3 2026 年的两次评测震荡：测试缺陷、污染与容器噪声

即便冻结了仓库和镜像，公开 agent 榜单在 2026 年初也连续暴露了两道硬伤：

1. **OpenAI 停用 SWE-bench Verified（2026-02-23）**：[SWE-bench](https://arxiv.org/abs/2310.06770) 的 Verified 切片曾由人工从原集里筛出 500 道题。但到了 2026 年初，[OpenAI 宣布不再将其作为前沿编程评测报告](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)：他们专门审计了一个筛选子集——`o3` 在 64 次独立运行中仍未能稳定解出的 **138/500** 道题，由多位资深工程师复核后发现，**在这个 138 题子集里，59.4% 存在测试设计或题面缺陷**（其中 **35.5%** 测试过窄、拒绝了功能正确的等价修法，**18.8%** 测试过宽、检查了题面未声明的额外行为，另有 **5.1%** 属于其他缺陷），另外，受测模型能复现部分题面细节或原始补丁。只看榜单涨幅，很难把记忆带来的收益与解决新问题的能力分开。
2. **容器配额会改变解法**。回到开头的 [Terminal-Bench 2.0 实验](https://www.anthropic.com/research/infrastructure-noise)。放宽到 `3×` 后，原来被杀掉的进程有更多机会跑完，但不少任务仍然做错了。再放宽，agent 就能安装大型依赖、启动额外子进程、跑完高内存测试。复现实验时，资源保证量和硬上限要分开记，它们决定了应用能不能承受短时的内存尖峰。

### 5.4 配对统计：不要拿单模型标准误充当系统差值

500 道题、单模型成功率在 50% 附近时，单个比例相对真值的抽样标准误是 $$\sqrt{0.5\times 0.5/500} \approx 2.2$$ 个百分点。但对比新模型 A 与旧模型 B 在**同一批 500 题**上的差值，证据强度不取决于单模型标准误，而取决于两模型结果**不一致的那些题**（A 独赢 `b` 与 B 独赢 `c`）。看两组同样净涨 **+15 题（+3.0 个百分点）** 的对照（精确值由 [verify_series_math.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_series_math.py) 验算）：

<div style="overflow-x:auto" markdown="1">

| 配对情景（同 500 题） | A 对 B 对 | A 独赢 (b) | B 独赢 (c) | A 错 B 错 | 净差 (b − c) | 精确双侧 McNemar p 值 | 怎么判读 |
|---|---:|---:|---:|---:|---:|---:|---|
| 情景一（单向净胜） | 250 | **15** | **0** | 235 | +15（+3.0 pt） | **约 6.1 × 10⁻⁵** | 强证据：修复 15 题且无一倒退 |
| 情景二（互有胜负） | 150 | **115** | **100** | 135 | +15（+3.0 pt） | **约 0.34**（精确 0.3397） | 现有样本不足以确认胜率差异，有 100 题从对变错 |

</div>

如果每题只跑一次二元结果，用**精确双侧 McNemar 检验**；如果像 τ-bench 那样每题独立重复多次，不能把同题多次运行当独立样本，应**按任务成簇做配对 bootstrap** 给差值置信区间，并把题目抽样波动、同题随机生成波动与环境/工具波动分开记账。更完整的全站发布评审口径留给[第八篇](/LLM-Training-Pipeline-Part8-Distill-Eval/)。

---

## 六、排查：成功率变了，先问是谁变了

拿到一条突然抬高的成功率曲线，我会先看两次评测到底改了哪些配置，再把失败与丢弃记录对回训练日志。下面几项都可以先查现有 checkpoint。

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

开头那近 4 个百分点里，有些来自原本跑不完的高内存测试终于跑完了。下次更新权重，怎样看出它有没有学会在原配额下解决问题？

我会固定题集、工具和脚手架，把新旧权重各放到严、宽两档容器里跑。对每道题，先算严格配额下新旧权重的得分差，再算宽松配额下的差。两者相减，得到两档配额下权重收益的差异，再用配对区间判断这个差异是否可靠。比如严格配额下没涨，宽松配额下涨了 4 个点，发布时就该同时交代部署需要的资源。做配对 bootstrap 时，同一道题的四个结果要一起抽。

同样的限制也跟着轨迹进入[蒸馏与评估](/LLM-Training-Pipeline-Part8-Distill-Eval/)。如果教师每次成功都靠跑一套学生环境装不下的测试，学生即使把调用学得一字不差，也复现不了最后那个 `PASSED`。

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
