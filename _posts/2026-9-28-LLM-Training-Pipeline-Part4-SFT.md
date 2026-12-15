---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（四）：SFT 的边界是 loss 铺在哪些 token 上
date: 2026-9-28
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

假设一个 batch 里有两条回答，第一条只有 20 个 token，第二条有 2,000 个。把它们拼在一张卡上，所有回答 token 一起算交叉熵均值。显存不够，改成每次喂一条，把两次的平均损失各乘一半，再累积梯度更新。还是这两条回答，模型也没换，结果却是短回答里每个 token 的权重变成了长回答中每个 token 的 **100 倍**。

[Tülu 3 团队](https://arxiv.org/pdf/2411.15124#page=19) 对比 Open-Instruct 和 TPU 上的训练结果时，就追到过这一层。两边都在做监督微调，差别出在变长样本分到不同设备、不同 micro-batch 后，交叉熵到底除以几。

上面的例子只改了分母。要是真把一条训练样本解码出来，还会发现分子也不一定对。推理入口多补一个换行，历史里少一段思考，结束符又恰好被当成 padding，训练 loss 照样能降。

<!-- more -->

---

## 一、SFT 的监督边界：Mask 与 Chat Template

### 1.1 四种 mask 策略

SFT 仍然是条件语言建模。沿用[预训练篇](/LLM-Training-Pipeline-Part2-Pretrain/)的 causal shift 记法：给定序列 $$x$$。位置 $$t$$ 已读到 $$x_{\le t}$$，输出 logits $$z_t$$ 预测下一个 token $$x_{t+1}$$，损失是

$$
\mathcal{L} = -\frac{1}{\lvert\mathcal{T}\rvert}\sum_{t \in \mathcal{T}} \log p(x_{t+1} \mid x_{\le t})
$$

这里和预训练相比，先看集合 $$\mathcal{T}$$：预训练里它几乎覆盖全部有效位置，SFT 里它由 mask 划定。落到 Hugging Face 生态的代码约定里，`labels` 与 `input_ids` 等长、在模型内部让前一位的 logits 对齐后一位的标签，因此实际参与交叉熵的是 `labels[:, 1:]` 中非 `-100` 的位置（`-100` 只是 PyTorch `ignore_index` 的默认哨兵，不是数学定义）。

这里先拆清一个常被混为一谈的概念：**「某个位置不直接算交叉熵」不等于「这段上下文不参与反向梯度」**。把 system 或 user token 的 label 置为 `-100`，只是不要求模型预测输入本身；后面落入 $$\mathcal{T}$$ 的 assistant token 仍通过因果注意力读取前缀隐藏态，梯度仍可沿这条路径传回产生前缀表示的可训练参数。

四种合法的 mask 策略并存，选哪一种看样本形态与训练意图：

<div style="overflow-x:auto" markdown="1">

| 策略 | 进入 loss 的 span | 适用场景 |
|---|---|---|
| **全序列** | system、user、assistant、工具文本 | 模板标记本身尚未学会；或 user 文本也是目标输出（如用户模拟器） |
| **只训 completion** | prompt + completion 格式里的 completion | 历史轮次已拼进 prompt，只对当前回复算交叉熵 |
| **每一轮 assistant** | 多轮对话里每一轮 assistant 回复 | 样本存为完整多轮对话，各轮回复都需要学习 |
| **只训最后一轮** | 仅最后一轮 assistant 回复 | 数据已按前缀展开，或历史回答来自其他模型/故意构造的错答 |

</div>

![一条多轮样本上的四种 loss mask](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-1.png)

*图 1：同一条多轮样本在四种 mask 下的监督区间。蓝色实心位置直接产生交叉熵损失，虚线边框位置 label 置 `-100` 仅作条件前缀。「只训 completion」与「只训最后一轮」的区别在于旧回答原本就在 prompt 里，还是编码成 target 后再被屏蔽。*

### 1.2 多轮梯度等价性，以及 `<think>` 历史剥除带来的关键例外

对一条普通 $$N$$ 轮对话，有两种喂法：整条送进模型、对每轮 assistant 算 loss；或者拆成 $$N$$ 条前缀样本，第 $$k$$ 条把前 $$k-1$$ 轮当 prompt、只训第 $$k$$ 轮回答。

两种写法要给某个目标 token 相同的梯度，得固定模型参数、可见的前缀 token、位置和注意力边界，并关闭 dropout 等随机性，排除跨样本的容量竞争。标准因果注意力下，前面的 token 看不见后续轮次，所以追加后文不会改变前面的下一词分布。把各位置用同一个分母加起来，才得到相同的总梯度。10 轮等长对话，整条前向处理 10 轮文本，拆开要处理 $$1+2+\dots+10=55$$ 轮。这是 token 数，实际算力还取决于注意力长度。

**历史里的思考过程会不会被删掉？**

看 [Qwen3-8B 的模板](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json)。它先从后往前寻找最后一次真实的用户提问，跳过用工具返回标签包起来的消息。前几轮助手回复里，模板把推理和最终答案分开，只保留答案。最后一次提问之后的回复则可以带上思考过程。这里的分界是用户提问，同一轮里还可能有多次工具调用。

现在让学生在第一轮写出推理，第二轮追问。如果训练样本保留第一轮推理，第二轮就能读到它。部署模板已经把它删掉，两边前缀不同。反过来，拿部署模板一次渲染整段对话，第一轮的推理又可能在打标签之前就消失了。要同时学会生成每一轮推理、又让下一轮只看到前面的答案，可以把每轮单独展开，并按当时的历史重新渲染。

顺带一提，[Qwen3 §4.3](https://arxiv.org/abs/2505.09388) 为了把思考模式和非思考模式融进同一套权重，在用户侧引入 `/think` 与 `/no_think` 开关，并在非思考样本的 assistant 开头保留一对空标签 `<think>\n\n</think>\n\n`（`enable_thinking=False` 时由 `add_generation_prompt` 直接注入）。这保证了两种模式共用同一套格式骨架，也再次印证：模板的每一个字符都是训练分布的一部分。

### 1.3 同一个开场白学了几遍

先数清同一段历史在数据集中出现了几遍。一条十轮对话若已拆成十条前缀，再给每条前缀的所有助手回复打标签，第一轮会被训十遍，最后一轮只训一遍。要让各轮只出现一次，给展开后的每条记录只标末轮。

全序列监督也有用途。例如想让模型学会扮演用户，用户发言就是输出。若只部署助手，额外监督用户文本会改变目标权重。遇到模型答完继续替用户提问，我会一起查用户标签、轮次结束符和服务端停止条件。

### 1.4 模板渲染、特殊 token 初始化与 BPE 跨边界合并

`messages` 经 chat template 渲染成带特殊 token 的字符串，mask 边界就落在这次渲染的 token 边界上。以 Llama 3 模板为例，单条 assistant 消息依次是 header 开始、`assistant`、header 结束、两个换行、正文与轮次结束符 `<|eot_id|>`。header 与换行在推理时由部署入口补齐，label 置 `-100`；正文与终止符进入 $$\mathcal{T}$$。如果把终止符也屏蔽掉，这次微调就少了在这里停下来的直接监督。

工具调用还要分清谁在写。助手生成的调用名和参数要学，工具返回的原文通常只作条件，标签置为 `-100`。有的模板用 `tool` 角色装返回值，有的把它包在 `<tool_response>` 里，具体可见[工具轨迹中的监督边界](/LLM-Training-Pipeline-Part7-Agentic/)。

有三类模板错误最隐蔽，共同特点是**训练 loss 照常平滑下降**：

<div style="overflow-x:auto" markdown="1">

| 错在哪 | 上线后的典型表现 | 为什么 loss 曲线看不出来 |
|---|---|---|
| **终止符 label 被设成 `-100`** | 回答写完不停，一直写到 `max_tokens` 或陷入复读 | 被屏蔽位置不进损失，正文其余 token 拟合良好 |
| **user header 或正文进了 loss** | 答完后自问自答，替用户续写下一轮提问 | 若新增位置更容易预测，平均 loss 反而可能更低 |
| **训练与推理不是同一份模板** | 整体质量下滑、偶发格式漂移（如双 BOS、多一个换行） | 训练集与验证集用了同一套错模板，两边自洽 |

</div>

![一条 assistant 消息渲染后的 token 与 label](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-4.png)

*图 2：以 Llama 3 模板为例。蓝色位置参与交叉熵损失，虚线位置置 `-100`；下排列出三类 loss 曲线捕获不到的静默模板故障。*

除了上述三类，还有两处分词细节值得在升级词表时重测：

1. **词表扩展。** [原有词表](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)留了可用的控制符，就能沿用原来的矩阵形状。扩词表时，[Hewitt 的例子](https://nlp.stanford.edu/~johnhew/vocab-expansion.html)说明随机新增的输出行可能抢走大半概率。考虑用旧行的均值初始化，再看新增行有没有梯度。做 LoRA 时还要检查新行是否随适配器一起保存，尤其是输入嵌入和输出头不共享的模型。
2. **分词边界。** BPE 可能把末尾的空白和回复开头合成一枚 token。分别编码再拼接，就和整串编码不一样。先对完整文本做一次编码，借助偏移量或模板的 {% raw %}`{% generation %}`{% endraw %} 标记找监督区间。再单独编码推理前缀。要是有一枚 token 跨过了生成边界，光改 mask 没用，得调整分隔符或两端编码方式，直到前缀逐位相同。

---

## 二、掩码代码、分母归约、打包与部署单测

### 2.1 核对两套主流框架：TRL `v0.19.1` 与 LLaMA-Factory `v0.9.3`

[TRL v0.19.1 的配置](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/sft_config.py#L216-L228)里有两个开关。`completion_only_loss` 用于 prompt 和 completion 分开的记录。对话样本可以用 `assistant_only_loss`，由[模板渲染](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/sft_trainer.py#L756-L773)生成助手区间，再由 [collator](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/sft_trainer.py#L242-L253) 把非目标位置设成 `-100`。模板得支持输出这份掩码。

有个容易漏看的分支。同一版本开了 `packing=True`，[打包前](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/sft_trainer.py#L794)只选出 `input_ids` 一列，两种掩码都会丢。可以自己把标签和输入一起打包，或者先关掉打包，拿一条样本在 collator 后面验证。

[LLaMA-Factory v0.9.3](https://github.com/hiyouga/LLaMA-Factory/blob/v0.9.3/src/llamafactory/data/processor/supervised.py#L49-L81) 把这件事做在编码阶段。`mask_history=True` 先倒序遍历，长度不够时优先保住末轮。每读到更早的一轮，就把它插到前面，进模型时仍是时间正序。下面只摘出掩码与拼接逻辑，省略截断和特定模板的 EOS 分支。

```python
# TRL 的普通右填充路径，mask 与 input_ids 已补到相同长度
labels = input_ids.clone()
labels[attention_mask == 0] = -100
for key in ("completion_mask", "assistant_masks"):
    if key in batch:  # 假设相应的监督策略已经开启
        labels[batch[key] == 0] = -100

# LLaMA-Factory v0.9.3 (supervised.py L49-L81) 最小逻辑示意：倒序截断 + prepend 恢复正序
if self.data_args.mask_history:
    encoded_pairs = encoded_pairs[::-1]                    # 截断优先保留末轮，且 turn_idx == 0 为末轮
for turn_idx, (source_ids, target_ids) in enumerate(encoded_pairs):
    source_label = source_ids if self.data_args.train_on_prompt else [-100] * len(source_ids)
    target_label = [-100] * len(target_ids) if (self.data_args.mask_history and turn_idx != 0) else target_ids
    if self.data_args.mask_history:                        # 关键：前插（prepend）恢复时间正序
        input_ids = source_ids + target_ids + input_ids
        labels = source_label + target_label + labels
    else:
        input_ids += source_ids + target_ids
        labels += source_label + target_label
```

最终检查的是实际训练 batch。把移位后所有有效位置指回原文，逐段解码，看回复、换行、工具调用和终止符各落在哪边。

### 2.2 Tülu 3 为什么把损失相加

回到开头两条回答。若各自先求均值再各乘一半，单个目标的权重分别为 $$1/40$$ 和 $$1/4000$$。合在一起求 token 均值，每个位置都是 $$1/2020$$。两种算法都能得到一条平滑的 loss 曲线。

[Tülu 3 §4.3.2](https://arxiv.org/pdf/2411.15124#page=20) 的图 5、6 用 Llama 3.0 和 Tülu 2 的数据比较归约、学习率和 epoch。团队选了 `sum`，把各小批的分母去掉，两个 epoch。Tülu 3 的正式 SFT 配方里，8B 和 70B 分别用 `5e-6` 和 `2e-6`。

求和与全局 token 均值在同一个更新窗口内都给每个有效目标同样的系数。两者差一个有效目标数 $$N$$，这个数会随步骤变化。要复现合在一起求均值的结果，在默认对 $$R$$ 份梯度取平均的 DDP 下，若累积器没有额外缩放，各卡每个 micro-batch 对损失和 $$S_{k,r}$$ 回传 $$R S_{k,r}/N$$。分母涵盖整个累积窗口，[这里有两进程对照](/LLM-Training-Pipeline-Part2-Pretrain/)。

再看任务混合。100 条短回答各 20 个目标，10 条长回答各 400 个。长回答只占样本的 9.1%，却占了 6,000 个目标里的 4,000 个。即使用全局 token 均值，也要看各任务实际分到多少监督。若要两类任务各占一半总权重，可以在这一批里把长回答的逐词权重减半，再按权重和归一化。权重相同也不保证梯度范数相同。

### 2.3 打包算法、Varlen 内核与三条独立边界

[DeepSeek-V3 §5.1](https://arxiv.org/abs/2412.19437) 把多条短样本打进同一条序列并用 sample masking 隔离。工程落地时先区分两层打包实现：

- **先装桶。** 按长度降序，依次放进第一个还装得下的桶，是 First-Fit Decreasing。优化目标是少留空位。单条比整个窗口还长时，单独分桶、重采或记录截断，先确认回答的终止符还在。
- **再隔离。** 变长注意力内核可以用累计长度 `cu_seqlens` 表示边界，免去显式构造整包的稠密方阵。篇内全注意力的计算量仍随各段长度的平方和增长。

打包之后，有三条边界互不替代、必须各自写断言：

1. **注意力边界**：后一条样本不能看见前一条样本（sample masking / `cu_seqlens`）。
2. **Label 边界**：即使注意力已经完全隔离，只要样本 B 首位 token 的 label 不是 `-100`，shift 后的交叉熵就会拿**样本 A 最后一个位置的 logit 去预测样本 B 的开头**。因此两条边界各守各的：**attention mask 守「后文看不见前文」，label mask 守「前文末位不预测后文首位」**（凡 `doc_ids[t] != doc_ids[t - 1]` 必有 `labels[t] == -100`）。
3. **位置。** 想匹配逐条独立训练，最直接的做法是让每条样本从位置零开始。固定频率的 RoPE 只看相对相位，整段平移、可见关系不变时，理想分数不变。相对距离定义的滑窗也满足这一点。绝对位置嵌入、按全局位置划块、随序列长度改频率或低精度舍入，都可能破坏等价性。用同一条样本单跑一次，再把它放到包尾，逐位比较 logits。

![SFT 打包后的注意力边界、loss mask 与位置](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-5.png)

*图 3：样本隔离、首位标签和位置编号分别检查。位置这一栏以匹配逐条训练为目标。*

### 2.4 从部署入口反查训练样本：可运行单测

拿贯穿[第一篇](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)与[第六篇](/LLM-Training-Pipeline-Part6-RLVR/)的单位换算题构造一条两轮样本，先直观核对两种 mask 策略的 shift 后有效分母（表中为便于口算的词片示意 `9 / 5`；下方仓库脚本采用字节级分词，实跑打印 `shifted_valid_targets` 为 **`17 / 9`**）：

<div style="overflow-x:auto" markdown="1">

| 片段 | 文本示意 | 「每轮 assistant」label | 「只训最后一轮」label | 示意 token 数 |
|---|---|---|---|---:|
| system + user 1 | `只回答数值与单位，不要多余解释。` / `2.5 bar 等于多少 kPa？` | 全部 `-100` | 全部 `-100` | 22 |
| assistant 1 header | 模板注入的 role 头与换行 | 全部 `-100` | 全部 `-100` | 4 |
| assistant 1 载荷 | `250 kPa` + 轮次结束符 | 等于自身（进损失） | 全部 `-100` | 4 |
| user 2 + assistant 2 header | `换成标准大气压 atm 呢？` + 模板注入 role 头 | 全部 `-100` | 全部 `-100` | 16 |
| assistant 2 载荷 | `2.47 atm` + 轮次结束符 | 等于自身（进损失） | 等于自身（进损失） | 5 |
| **shift 后有效分母 `len(T)`** | **`(labels[1:] != -100).sum()`** | **9** | **5** | — |

</div>

轮次结束符和 tokenizer 的 EOS 有时相同，有时不同。这个例子用 `<|eot_id|>` 结束一轮，另有 `<|end_of_text|>`。换模型时按模板、生成配置和服务的停止规则一起核对。下面的 `STOP` 指这次实际要训练的轮次结束符。

```python
# 核心断言（完整脚本见 scripts/verify_sft_template_and_masks.py）
ex = train_encode(MSGS, policy="all_assistant")
ids, labels = ex["input_ids"], ex["labels"]
assert len(ids) == len(labels)
assert all(l in (-100, i) for i, l in zip(ids, labels))             # label 未提前手工错位
assert trainable_spans(ids, labels, decode_fn) == [f"250 kPa{STOP}", f"2.47 atm{STOP}"]
deploy_prefix = deploy_render_prefix(MSGS[:-1])                    # 独立部署路径：add_generation_prompt=True
last_ans_start = max(k for k in range(1, len(labels)) if labels[k] != -100 and labels[k - 1] == -100)
assert ids[:last_ans_start] == deploy_prefix                       # 逐位对齐（含 BOS、header、换行）
```

部署只收到最后一条用户消息为止的历史，再由生成分支加上助手开头。拿完整问答重渲染两次，恰好绕过了这个最容易出错的分支。[验算脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_sft_template_and_masks.py)用一份[本地模板](https://github.com/kakack/kakack.github.io/blob/master/scripts/llama3_chat_template_snapshot.jinja)。`--mode real` 走 Transformers 的模板接口和本地构造的字节级 BPE，覆盖以下五例。`--mode mock` 只检查前四例的逻辑。用 Transformers 5.4.0 和脚本内的字节词表实跑，监督两轮得到 17 个有效目标，只监督末轮得到 9 个，部署前缀的 171 个 id 逐位一致。上表用的是示意切分，所以计数不同。

1. **部署入口多一个换行**：闭合对话测试漏放，前缀逐位断言立刻报警；
2. **截断删光所有受监督 token**：`labels[1:]` 全为 `-100` 时单样本均值会除零出 `NaN`，验证预处理过滤是否显式丢弃并记数；
3. **Packing 跨样本目标泄漏**：凡 `doc_ids[t] != doc_ids[t-1]` 且 `labels[t] != -100` 立刻失败；
4. **历史思考块**。用同一条两轮消息分别渲染保留和去掉历史推理的版本，检查第二轮前缀能否区分。
5. **BPE 跨边界合并**。给测试词表加一条让换行和数字 2 合并的规则，检查分段编码与整体编码的差异。这条规则是专为构造反例加的。

![从部署入口反查训练样本：逐位前缀对齐与三个必失败变体](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-6.png)

*图 4：上排为两轮样本训练侧的 token 与 label 布局，下排为部署入口 `add_generation_prompt=True` 渲染的前缀，绿色横条为必须逐位相等的校验区间；底栏为三类基础必失败变体（脚本同时补测 `<think>` 历史剥除与 BPE 跨边界合并）。*

模板或 `transformers` 升级后，我会重跑这套单测。正如[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)里记过的现场：loss 曲线一路往下走时，模型依然可能是坏的；mask 与模板错位正是短序列上最常见的一类静默事故。

---

## 三、SFT 数据的构造、知识边界与冷启动

### 3.1 三套公开配方对照

[LIMA 的 1,000 条训练样本](https://arxiv.org/pdf/2305.11206#page=2)里，750 条来自 Stack Exchange、wikiHow 等社区，200 条由作者编写，另有 50 条取自 Super-Natural Instructions。只看总数，很容易低估筛选和统一回答风格的工作量。到了几十万甚至上百万条，团队还要决定哪些回答由模型生成，哪些值得人工看。

<div style="overflow-x:auto" markdown="1">

| 维度 | [Llama 3（§4.1–§4.2）](https://arxiv.org/abs/2407.21783) | [Tülu 3（§4 & 表 11）](https://arxiv.org/abs/2411.15124) | [DeepSeek-V3（§5.1）](https://arxiv.org/abs/2412.19437) |
|---|---|---|---|
| **样本规模** | 未披露总条数（多轮后训练共 6 轮） | 约 93.9 万条（混合全公开） | 150 万条 |
| **回答来源** | 人工 prompt + RM 拒绝采样（$$K=10\text{–}30$$）+ 特定能力合成 + 少量精修 | 公开指令集 + Persona 合成技能数据 + GPT-4o 重生成 | 推理类由内部 R1 经专家 RL + 拒绝采样提纯；非推理类由 V2.5 生成、人工核验 |
| **训练量** | 405B 约 8.5K–9K steps | 2 epochs，effective batch 128 | 2 epochs |
| **学习率** | **405B 为 `1e-5`**（预训练余弦段终值 `8e-7` 的 **12.5×**） | 8B `5e-6`，70B `2e-6`（线性衰减） | `5e-6` 余弦降到 `1e-6`（与预训练末段 `7.3e-6` 同量级） |
| **Loss 归约** | 未公开 | **明确采用 `sum` loss（§4.3.2 消融确定）** | 未公开 |
| **序列长度与打包** | 未公开 | 4,096 | 打包 + sample masking |
| **拒绝采样** | 6 轮每轮均采用 | 实测收益相对算力偏小，未入终版 | 推理分支采用 |

</div>

把 Llama 3 的学习率放回时间轴就很有意思。405B 预训练余弦段降到 `8e-7`，SFT 用 `1e-5`，比余弦段终值大 12.5 倍。拿这个倍数去套 DeepSeek-V3 就对不上。换模型、改分母、改有效 batch 之后，最好重新扫一小段学习率。

### 3.2 知识注入边界、安全拒答与质量控制

指令数据的清洗除了沿用[第一篇的数据管线](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)（去污染每新加一份指令集都要重跑），还有四条 SFT 阶段独有的工程边界：

- [Gekhman 等](https://arxiv.org/abs/2405.05904)用采样结果给模型对事实的熟悉程度分组。模型对原本答不出的事实学得更慢，拟合这类样本还与其他题上的错误增加相关。要给模型补一整个领域，我会把[领域续训](/LLM-Training-Pipeline-Part3-Midtraining/)和检索也放进对照。
- [RHO-1](https://arxiv.org/abs/2404.07965) 在语言模型训练里按相对参考模型的超额损失挑 token。把它借到 SFT，可以先做一次小实验，固定监督预算，比较它选出来的是有用的推理步骤，还是格式错误和罕见拼写。
- [Tülu 3 表 10](https://arxiv.org/pdf/2411.15124#page=17) 里，8B 去掉安全数据，Safety 从 93.1 降到 74.7，总平均从 60.1 降到 58.0。还得另测正常请求有没有被误拒，光看安全分看不出来。
- 同一张表里，去掉 Persona 数据，IFEval 从 72.8 降到 53.6。合成时可以变换提问者和约束，再按来源抽查，看看不同身份最后是不是又被生成器写成了同一套回答。

![SFT 指令数据的三条公开路线与样本准入契约](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-2.png)

*图 5：左侧并列三条公开指令数据路线，右侧按角色、模板、监督位置和生成来源检查样本。虚线表示多轮后训练里的策略回流采样。*

### 3.3 推理模型在哪一步用 SFT

SFT 可以放在[推理 RL](/LLM-Training-Pipeline-Part6-RLVR/)之前，也可以在 RL 之后再做一轮。

[DeepSeek-R1 修订版表 3](https://arxiv.org/pdf/2501.12948v2#page=9) 里，R1-Zero 和有冷启动数据的 Dev1 比，IF-Eval 从 46.6 到 71.7，AIME 2024 pass@1 却从 77.9 到 59.0。这是两条训练路径的比较。数千条长推理示范改善了可读性，不能从这组数单独推断到底该训几个 epoch。真要给后续 RL 选起点，我会拿同一组题采多条回答，同时看格式通过率、组内答案多样性和正确率。

[Qwen3 §4.3](https://arxiv.org/abs/2505.09388) 在推理 RL 之后又做了一次 SFT。把上一阶段模型生成并通过筛选的思考样本，与非思考样本放在一起训练，让同一套权重按指令切换模式。想比较这个阶段的收益，就要把两种模式的准确率和生成长度分开报。

---

## 四、全参和 LoRA 能差多少

### 4.1 冻结权重后省了什么

Full FT 更新全部权重；[LoRA（Hu 等，2021）](https://arxiv.org/abs/2106.09685) 冻结底座权重 $$W_0$$，在选定线性层旁并联低秩增量：

$$
h = W_0 x + \frac{\alpha}{r}\,B A x
$$

若 $$W_0$$ 的形状是 $$m\times n$$，则 $$A$$ 是 $$r\times n$$，$$B$$ 是 $$m\times r$$，增量的秩至多为 $$r$$。常见初始化里 $$B=0$$，第一步前向与原模型一致，此时 $$A$$ 从这条分支拿到的损失梯度也为零。一个 $$4096\times4096$$ 的矩阵有约 1,678 万个参数，取 $$r=16$$，增量有 131,072 个，占 0.78%。部署前可以把增量合回底座。

先把算力节省算清楚。对一个需要向下传梯度的大线性层，全参要算前向、输入梯度、权重梯度三次大矩阵乘。冻结权重省去最后一次，剩约三分之二，另加低秩分支。注意力、词表、通信和小矩阵 kernel 的效率都会影响端到端吞吐。

[QLoRA](https://arxiv.org/abs/2305.14314) 进一步压缩底座权重的存储。[rsLoRA](https://arxiv.org/abs/2312.03732) 把缩放换成 $$\alpha/\sqrt r$$，针对高秩时信号衰减的问题。[LoRA+](https://arxiv.org/abs/2402.12354) 则给两个因子配不同的学习率。比较 rank 时，缩放、初始化和学习率都得记下来。

### 4.2 先把适配器挂在哪里

[Biderman 等](https://arxiv.org/abs/2405.09673) 在代码和数学任务上观察到 LoRA 在目标域学得少一些，原有能力也忘得少一些。[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) 的一个对照很适合拿来排查这种差距。给注意力挂 rank 256 的适配器，参数约 0.25B。只给 MLP 挂 rank 128，约 0.24B，效果反而更好。把注意力再加回去，额外收益很小。

他们在 Llama-3.1-8B 和 Qwen3-30B-A3B-Base 上都看到了只改注意力的劣势。后者给每个专家各挂一份，单专家 rank 按总 rank 除以八个激活专家来设。这是一种配平参数比例的办法。实际做 MoE 时还要看自己的框架能不能覆盖融合后的专家矩阵，不能只检查模块名匹配了几层。

另一个容易低估的变量是学习率。他们在 Tülu 3 数据上用固定学习率、$$\alpha=32$$，高秩 LoRA 的较优学习率约为全参的十倍。我会把十倍放进搜索范围，给两套方法各自调参。数据规模增大到低秩容量吃紧，或 batch 拉得太大时，仍能看到差距。

数学 RL 的结果又不同。GSM 和 MATH 用 Llama-3.1-8B，DeepMath 用 Qwen3-8B-Base，后者训练和评测都限制在 8,192 个 token。各自选学习率后，低秩适配器也能接近全参，前一组实验甚至试到了 rank 1。一次二元判题最多给一比特结果信息，这是理解这组实验的一个直觉。它没有给出长轨迹、多种过程奖励或大规模知识学习所需的最小秩。

### 4.3 可回退性、显存账与防遗忘审计

LoRA 的另一项工程优势是可热插拔回退：同一份底座权重上可以挂多份增量适配器，随时卸载退回底座；Full FT 回退则依赖 checkpoint。显存侧，LoRA 省去了底座参数的梯度与 FP32 优化器状态，但**前向激活与词表 logits 照样要算**——拉到长上下文时，激活和 logits 往往先于参数把显存打爆（见[《并行策略到底在切什么》](/What-Each-Parallelism-Actually-Shards/)与[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)）。

无论选 Full FT 还是 LoRA，只要 SFT 数据分布过窄，通用能力都可能回退。沿用[中训篇的防遗忘双指标](/LLM-Training-Pipeline-Part3-Midtraining/)——冻结通用评测切片的 backward transfer $$\Delta_{\mathrm{BWT}}$$，以及同一批通用文本上相对 SFT 起点的前向 KL——量化掉幅后再决定通用对话回放比例，不能把 LoRA 当成免检保险。

![Full FT 与 LoRA：梯度同样来自 T，差别在写回哪片参数](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-3.png)

*图 6：同一批监督目标，Full FT 更新整套权重，LoRA 把更新限制在所选层的低秩分支。两边都要复测通用能力。*

---

## 五、排障：loss 正常，模型不对

我会先拿失败样本查配置和标签。几个最常见的症状，跑一次前向或解码一条记录就能分出方向。

<div style="overflow-x:auto" markdown="1">

| 上线现象 | 最先核查的信号 | 受控对照 | 优先调整项 |
|---|---|---|---|
| **回答停不下来或陷入复读** | 轮次结束符位置的 label 是否被标成 `-100` | 跑 2.4 节 `trainable_spans` 断言；查推理停止符配置 | 修正 mask 或模板 {% raw %}`{% generation %}`{% endraw %} 边界 |
| **答完后接着替用户提问** | `user` 的 header 或正文是否进了损失 | 解码全部 `labels != -100` 连续片段 | 修正 mask 策略（关闭全序列监督） |
| **训练/验证指标好，部署后掉点** | 渲染出的 token ID 与部署入口是否逐位相等 | 跑 2.4 节前缀对齐断言 + BPE 跨边界 merge 单测 | 统一模板入口并固定 `transformers` 版本 |
| **多轮推理模型第 2 轮起质量骤降** | 训练侧是否保留历史 `<think>` 而部署侧剥除 | 跑 2.4 节 `<think>` 剥除前缀比对 | 按轮展开前缀样本并在历史中同步剥除 `<think>` |
| **开场白千篇一律、背模板** | 训练集回复开头高频 n-gram；验证 loss 在第 2 epoch 是否台阶式回升 | 对比第 1 与第 2 epoch 留出集 loss 曲线 | 去同质 / 清理合成口头禅 / 减少 epoch |
| **单轮正常，多轮崩坏** | 多轮样本是否已是前缀展开形态 | 核对 1.3 节「形态 × mask」组合 | 对齐 `mask_history`（确认 prepend 逻辑） |
| **换 mask 或框架后分数偏移** | 每步有效目标数分布与归约口径（`mean` vs `sum`） | 同一 batch 用两种分母各算一次有效梯度尺度 | 固定全局有效 token 分母或 `sum` loss，再重扫 LR |
| **新加特殊 token 输出乱码** | 新增 embedding 行范数与 `requires_grad` 状态 | 改用已有词表均值初始化重跑一小段 | 均值初始化；LoRA 下显式解冻 `embed_tokens` / `lm_head` |
| **LoRA 明显落后全参** | 哪些层实际有可训练参数 | 加入 MLP，对两种方法各扫学习率 | 再检查 rank、缩放与 batch |
| **通用能力退步或过度拒答** | 通用切片 $$\Delta_{\mathrm{BWT}}$$、前向 KL 与边界安全误拒率 | 对比 SFT 起点 checkpoint | 补回通用对话与反过度拒答样本（如 CoCoNot 类） |

</div>

如果第二个 epoch 一开始训练 loss 就掉了一截，先查样本顺序、重复率和学习率。再看独立留出集上的回答质量。单凭一道台阶，还区分不了记住了格式、背出了答案，还是这批样本本来就更容易。

开头那两条回答，我会拿来做最后一次对照。关掉随机性，用同一组参数先合在一起算梯度，再拆成两个 micro-batch，按 2,020 个有效目标统一归约。若两边仍然对不上，就从第一处不同的 token、位置或标签往回查。

等到两种喂法都能学会“250 kPa”，下一道问题才有意思。同样正确的两个回答，一个只给数值，另一个写出换算过程，用户会选哪个？这得看[偏好数据里怎么问](/LLM-Training-Pipeline-Part5-Preference/)。

---

## 参考资料

- [Llama 3 Herd of Models (arXiv:2407.21783)](https://arxiv.org/abs/2407.21783)（§4.1.3 SFT 目标与 405B 超参；§4.2.2 拒绝采样与数据修剪）
- [Tülu 3: Pushing Frontiers in Open Language Model Post-Training (arXiv:2411.15124)](https://arxiv.org/abs/2411.15124)（§4.3.2 `sum` loss 消融、表 10 安全/Persona 消融、表 11 SFT 超参）
- [DeepSeek-V3 Technical Report (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437)（§5.1 150 万条指令数据、2 epochs、packing 与 sample masking）
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (arXiv:2501.12948v2)](https://arxiv.org/abs/2501.12948v2)（§3 数千条长 CoT 冷启动 SFT）
- [Qwen3 Technical Report (arXiv:2505.09388)](https://arxiv.org/abs/2505.09388)（§4.3 Thinking Mode Fusion、`/think` 与 `/no_think`）与 [Qwen3-8B `tokenizer_config.json`](https://huggingface.co/Qwen/Qwen3-8B/raw/main/tokenizer_config.json)（历史 `<think>` 剥除模板）
- [Zhou et al., LIMA (arXiv:2305.11206)](https://arxiv.org/abs/2305.11206) / [Ge et al., Persona Hub (arXiv:2406.20094)](https://arxiv.org/abs/2406.20094)
- [Gekhman et al., Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations? (arXiv:2405.05904)](https://arxiv.org/abs/2405.05904)
- [Lin et al., Rho-1: Not All Tokens Are What You Need (arXiv:2404.07965)](https://arxiv.org/abs/2404.07965)
- [Brahman et al., The Art of Saying No: Contextual Noncompliance in Language Models / CoCoNot (arXiv:2407.12043)](https://arxiv.org/abs/2407.12043)
- [Hewitt, Initializing New Word Embeddings for Pretrained Language Models](https://nlp.stanford.edu/~johnhew/vocab-expansion.html)
- [Hu et al., LoRA (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685) / [Dettmers et al., QLoRA (arXiv:2305.14314)](https://arxiv.org/abs/2305.14314) / [Kalajdzievski, rsLoRA (arXiv:2312.03732)](https://arxiv.org/abs/2312.03732) / [Hayou et al., LoRA+ (arXiv:2402.12354)](https://arxiv.org/abs/2402.12354)
- [Biderman et al., LoRA Learns Less and Forgets Less (arXiv:2405.09673)](https://arxiv.org/abs/2405.09673)
- [Thinking Machines Lab, LoRA Without Regret (2025-09)](https://thinkingmachines.ai/blog/lora/)
- [TRL `v0.19.1` `sft_config.py` / `sft_trainer.py`](https://github.com/huggingface/trl/tree/v0.19.1) 与 [LLaMA-Factory `v0.9.3` `supervised.py`](https://github.com/hiyouga/LLaMA-Factory/blob/v0.9.3/src/llamafactory/data/processor/supervised.py#L49-L81)
- [Transformers Chat templates (`v5.4.0`)](https://huggingface.co/docs/transformers/v5.4.0/en/chat_templating)
