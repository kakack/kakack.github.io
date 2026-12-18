---

layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（四）：从续写到对话的监督微调（SFT）
date: 2026-9-28
author: Kyrie Chen
comments: true
toc: true
pinned: false

---

假设我们给基础模型读了这样一段文字。

> 问：2.5 bar 等于多少 kPa？
>
> 答：250 kPa

接下来写什么合适？如果这是一本习题集，接着出下一道题再自然不过了。可在聊天窗口里，我只问了一个问题。助手回完“250 kPa”，怎么又替我问起“换成标准大气压呢？”

基础模型很擅长把这段文字接着写下去。用它做聊天助手，还得让它知道对话的两个人里，自己只负责其中一个。

训练对话模型时，一种常见的做法是把人和助手的对话整理成许多份示范。每次轮到助手说话，让模型学着写出示范里的回答，连同结束这一轮的那个特殊符号一起学。我们把用这些示范继续训练基础模型的过程叫作监督微调（Supervised Fine-Tuning，SFT）。

<!-- more -->

---

## 一、同一段对话，模型要学哪一部分

### 1.1 把用户的话留在输入里

做一道填空题，题干和答案都要给模型看，算分时只给填空的地方打分。训练助手也可以这样做。把对话按模板排好以后，用一个掩码标出哪些位置需要模型自己接着写。

具体到[预训练用过的交叉熵](/LLM-Training-Pipeline-Part2-Pretrain/)，位置 $$t$$ 已经看过 $$x_{\le t}$$，用它的输出 $$z_t$$ 预测下一个 token $$x_{t+1}$$。把需要计分的预测位置记作 $$\mathcal{T}$$，平均损失就是

$$
\mathcal{L} = -\frac{1}{\lvert\mathcal{T}\rvert}\sum_{t \in \mathcal{T}} \log p(x_{t+1} \mid x_{\le t})
$$

实现时容易差一位。按 Hugging Face 里常见的做法，先让 `labels` 和 `input_ids` 等长，在不需要预测的 token 上把标签改成 `-100`，也就是 PyTorch 交叉熵默认的 `ignore_index`。模型内部再把前一位的 logits 和后一位的标签对齐，最后数的是 `labels[:, 1:]` 里有多少个有效标签。

把用户的“2.5 bar”标成 `-100`，模型还能学会换算吗？能。它在预测“250”时，注意力仍然能读到前面的数值和单位。回答上的损失会沿这条路径传回去，更新产生前缀表示的可训练参数。省掉的只是让模型逐字猜出用户要问什么的那部分损失。

如果一条对话里还带着前几轮的回答，哪些也要跟着学，就有了几种选择。

<div style="overflow-x:auto" markdown="1">

| 策略 | 进入 loss 的 span | 适用场景 |
|---|---|---|
| 全序列 | system、user、assistant、工具文本 | 模板标记本身尚未学会；或 user 文本也是目标输出（如用户模拟器） |
| 只训 completion | prompt + completion 格式里的 completion | 历史轮次已拼进 prompt，只对当前回复算交叉熵 |
| 每一轮 assistant | 多轮对话里每一轮 assistant 回复 | 样本存为完整多轮对话，各轮回复都需要学习 |
| 只训最后一轮 | 仅最后一轮 assistant 回复 | 数据已按前缀展开，或历史回答来自其他模型/故意构造的错答 |

</div>

![一条多轮样本上的四种 loss mask](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-1.png)

*图 1：同一条多轮样本在四种 mask 下的监督区间。蓝色实心位置直接产生交叉熵损失，虚线边框位置 label 置 `-100` 仅作条件前缀。「只训 completion」与「只训最后一轮」的区别在于旧回答原本就在 prompt 里，还是编码成 target 后再被屏蔽。*

### 1.2 一段多轮对话，整段训练还是拆开训练

一条普通的 $$N$$ 轮对话，有两种喂给模型的方法。一种是整条送进去，对每一轮助手回复都算损失。另一种是拆成 $$N$$ 条前缀样本，第 $$k$$ 条把前 $$k-1$$ 轮当成 prompt，只训练第 $$k$$ 轮的回答。

两种写法要想给同一个目标 token 算出一样的梯度，前提得对齐：模型参数相同，可见的前缀 token、位置和注意力边界相同，还要关掉 dropout 这类随机项，并且没有跨样本的容量竞争。在标准因果注意力下，前面的 token 看不见后面的轮次，后面多拼几轮不会改变前面的下一词分布。最后再用同一个分母把各个位置加起来，总梯度才会一样。至于开销，一条 10 轮等长对话，整条前向只读 10 轮文本；拆开喂要读 $$1+2+\dots+10=55$$ 轮。这只是 token 数量，实际算力还得看注意力长度。

多轮推理模型还会碰到另一个问题：前几轮的思考过程，下一轮到底留不留？

看一眼 [Qwen3-8B 的模板](https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer_config.json)就很清楚。它先从后往前找最后一次真实的用户提问，跳过包在工具返回标签里的消息。在这之前的所有助手回复，模板都会把思考过程和最终答案分开，只留答案。最后一次提问之后的回复，才允许带着思考过程。分界线是用户提问，同一轮里依然可以穿插多次工具调用。

现在想象一个两轮对话，第一轮写过思考过程，第二轮用户接着追问。如果训练样本把第一轮的思考过程留着，模型算第二轮时就能读到它。可上线以后，部署模板早就把第一轮的思考删掉了，两边看到的上下文不一样。反过来，如果你拿部署模板把整段对话一次性渲染完，第一轮的思考过程又可能在打标签之前就被剥掉了。想让模型既学会每一轮怎么思考，又在下一轮只依赖前面的答案，就得把每一轮单独展开，按那一轮发生时的历史重新渲染。

顺带提一句，[Qwen3 §4.3](https://arxiv.org/abs/2505.09388) 想把思考模式和非思考模式塞进同一套权重，做法是在用户侧放 `/think` 和 `/no_think` 两个开关。非思考样本的 assistant 开头还会保留一对空的 `<think>\n\n</think>\n\n`（当 `enable_thinking=False` 时，由 `add_generation_prompt` 直接拼上去）。这样两种模式共用同一套格式骨架。说到底，模板里的每一个字符都在定义训练分布。

### 1.3 同一个开场白学了几遍

动手标 mask 之前，先数清楚同一段历史在数据集里出现了几遍。一条十轮对话如果已经拆成了十条前缀，你又给每条前缀里的每一轮助手回复都打上标签，那第一轮就被训了十遍，最后一轮只训了一遍。想让每一轮恰好只学一次，展开后的每条样本就只标最后一轮。

全序列监督也不是完全没用。比如你要训一个用户模拟器，用户说的话本身就是目标输出，那自然得算进损失里。但如果上线的是聊天助手，把用户的话也算进损失，模型也会花一部分力气学怎么提问。真遇到模型答完还顺手替用户提下一个问题，我会把用户标签、轮次结束符和推理服务的停止条件拉在一起查。

### 1.4 从聊天模板到 token 序列

原始的 `messages` 列表要先经过 chat template，渲染成带特殊 token 的一长串文本，mask 的边界就切在这串 token 上。拿 Llama 3 的模板来说，一条 assistant 消息依次是 header 开始标记、`assistant`、header 结束标记、两个换行符、回复正文，最后是轮次结束符 `<|eot_id|>`。前面那段 header 和换行在推理时由部署代码自动拼好，训练时 label 应该置为 `-100`，只让正文和结束符进入 $$\mathcal{T}$$。要是手滑把结束符也屏蔽掉了，模型在这次微调里就少了「写到这里该停」的直接监督。

碰到工具调用，同样要分清哪些字是模型自己写的。助手生成的工具名和参数需要学，工具返回的结果通常是外部环境喂回来的条件，label 置为 `-100`。不同模板写法各异，有的单独给一个 `tool` 角色，有的包在 `<tool_response>` 标签里，具体怎么划界可以对照[工具轨迹中的监督边界](/LLM-Training-Pipeline-Part7-Agentic/)。

有三类模板事故最难察觉，它们的共同点是**训练 loss 照样平滑往下掉**：

<div style="overflow-x:auto" markdown="1">

| 错在哪 | 上线后的典型表现 | 为什么 loss 曲线看不出来 |
|---|---|---|
| 终止符 label 被设成 `-100` | 回答写完不停，一直写到 `max_tokens` 或陷入复读 | 被屏蔽位置不进损失，正文其余 token 拟合良好 |
| user header 或正文进了 loss | 答完后自问自答，替用户续写下一轮提问 | 若新增位置更容易预测，平均 loss 反而可能更低 |
| 训练与推理不是同一份模板 | 整体质量下滑、偶发格式漂移（如双 BOS、多一个换行） | 训练集与验证集用了同一套错模板，两边自洽 |

</div>

![一条 assistant 消息渲染后的 token 与 label](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-4.png)

*图 2：以 Llama 3 模板为例。蓝色位置参与交叉熵损失，虚线位置置 `-100`；下排列出三类 loss 曲线捕获不到的静默模板故障。*

升级词表或者换模板的时候，还有两处分词细节值得重测一遍。

第一处是词表扩展。如果[原有词表](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)里已经预留了可用的控制符，尽量直接用，矩阵形状都不用改。真要扩词表，[Hewitt 的例子](https://www.cs.columbia.edu/~johnhew/vocab-expansion.html)提醒过一件事：随机初始化的新增输出行，刚开训就可能抢走一大半概率。更稳妥的做法是用旧行的均值初始化，再确认新增行确实有梯度流进来。如果用的是 LoRA，别忘了检查新增行有没有跟着适配器一起保存，尤其在输入嵌入和输出头不共享权重的模型上。

第二处是分词边界。BPE 很可能会把模板末尾的空白和回复开头的字符合成同一枚 token。把前缀和回复分开编码再拼起来，结果就和整段一起编码不一样。我的习惯是先对完整对话编码一次，借助字符偏移或者模板里的 {% raw %}`{% generation %}`{% endraw %} 标记定位监督区间，再单独用部署方式编码推理前缀。一旦发现有哪枚 token 跨过了生成边界，光改 mask 没用，得去调分隔符或者两端的编码方式，直到推理前缀逐位对上。

---

## 二、训练代码和聊天窗口里的对话一样吗

聊天窗口里只有两行字。到了训练代码里，每条消息前有角色标记，后面跟着换行符和结束符。谁加上这些字符，谁又负责预测它们，换一个框架就可能有不同的默认值。

### 2.1 TRL 和 LLaMA-Factory 怎样给回复打标签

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

标完一条对话，还有个问题要等到拼 batch 时才看得出来。假设一条短回复有 20 个有效目标，另一条长回复有 2,000 个。放在一起求平均，每个位置的系数都是 $$1/2020$$。

显存装不下，改成每次只放一条，两次 loss 各取平均再各乘一半。短回答里单个目标的系数就变成了 $$1/40$$，长回答里是 $$1/4000$$。只是想省点显存，结果短回答里的每个词分到的权重成了长回答的 **100 倍**。

[Tülu 3 团队](https://arxiv.org/pdf/2411.15124#page=19) 对比 Open-Instruct 和 TPU 上的训练结果时，就查到了这里。变长样本分到不同设备、不同 micro-batch 以后，两套代码算出来的平均值不一样。

[Tülu 3 §4.3.2](https://arxiv.org/pdf/2411.15124#page=20) 的图 5、6 用 Llama 3.0 和 Tülu 2 的数据比较归约、学习率和 epoch。团队选了 `sum`，把各小批的分母去掉，两个 epoch。Tülu 3 的正式 SFT 配方里，8B 和 70B 分别用 `5e-6` 和 `2e-6`。

求和与全局 token 均值在同一次更新里都给每个有效目标同样的系数，两种梯度差一个有效目标数 $$N$$，它会随训练步变化。要复现合在一起求均值的结果，在默认对 $$R$$ 份梯度取平均的 DDP 下，若累积器没有额外缩放，各卡每个 micro-batch 对损失和 $$S_{k,r}$$ 回传 $$R S_{k,r}/N$$。分母涵盖整个累积窗口，[这里有两进程对照](/LLM-Training-Pipeline-Part2-Pretrain/)。

上面的两条回复就能拿来测。关掉随机性，固定模型参数、位置和可见前缀，先合起来算一次梯度，再分两次算，分母都用 2,020。在没有跨样本相互影响的情况下，两边应该只差浮点误差。

再看任务混合。100 条短回答各 20 个目标，10 条长回答各 400 个。长回答只占样本的 9.1%，却占了 6,000 个目标里的 4,000 个。即使用全局 token 均值，也要看各任务实际分到多少监督。若要两类任务各占一半总权重，可以在这一批里把长回答的逐词权重减半，再按权重和归一化。权重相同也不保证梯度范数相同。

### 2.3 把短样本打包后，要分别守住三条边界

[DeepSeek-V3 §5.1](https://arxiv.org/abs/2412.19437) 把多条短样本拼进同一条序列，再用 sample masking 把彼此隔开。真写代码时，打包其实分两件事。

第一件事是装桶。常见的做法是 First-Fit Decreasing：把样本按长度从大到小排好，依次塞进第一个还装得下的桶，尽量少留空位。如果单条样本比整个上下文窗口还长，就得单独分桶、重采样或者截断——只要做了截断，一定要确认回答末尾的结束符还在不在。

第二件事是隔离。用变长注意力内核（varlen kernel）时，直接传入每段样本的累计长度 `cu_seqlens` 就能标出边界，不用显式造一张巨大的稠密注意力矩阵。不过篇内全注意力的计算量还是跟着每段长度的平方和走。

样本拼到同一条序列里以后，有三条边界谁也替不了谁，我都单独写断言。

第一条是注意力边界。后一条样本绝对不能看见前一条样本，靠 sample masking 或 `cu_seqlens` 守住。

第二条是 label 边界。很多人以为注意力隔开就万事大吉了，其实不然。只要样本 B 第一个 token 的 label 不是 `-100`，移位之后的交叉熵就会拿样本 A 最后一个位置的 logit 去预测样本 B 的开头。**attention mask 守的是「后文看不见前文」，label mask 守的是「前文末位不预测后文首位」**。写成检查条件很直接：只要 `doc_ids[t] != doc_ids[t - 1]`，就必须满足 `labels[t] == -100`。

第三条是位置编号。要想打包训练尽量贴近逐条独立训练，最省心的做法是让每条样本的位置都从 0 重新开始。在固定频率的 RoPE 里，注意力分数只看相对相位，整段平移且可见关系不变时，理想结果不变；按相对距离定义的滑窗也一样。但只要换了绝对位置嵌入、按全局位置切块、随序列长度改频率，或者遇上低精度舍入，这个等价关系就可能失效。验证也不麻烦：拿同一条样本单跑一次，再把它塞到包尾跑一次，逐位比对 logits。

![SFT 打包后的注意力边界、loss mask 与位置](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-5.png)

*图 3：样本隔离、首位标签和位置编号分别检查。位置这一栏以匹配逐条训练为目标。*

### 2.4 把训练样本解码出来，再用推理模板拼一遍

现在让用户真的追问一句“换成标准大气压 atm 呢？”沿用[手册里的换算关系](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)，两轮答案都很短，用来核对标签正合适。表里为了方便手算，把词片简化了，两种掩码下分别有 9 和 5 个有效目标。后面的脚本用字节级分词，实际打印的 `shifted_valid_targets` 是 17 和 9。

<div style="overflow-x:auto" markdown="1">

| 片段 | 文本示意 | 「每轮 assistant」label | 「只训最后一轮」label | 示意 token 数 |
|---|---|---|---|---:|
| system + user 1 | `只回答数值与单位，不要多余解释。` / `2.5 bar 等于多少 kPa？` | 全部 `-100` | 全部 `-100` | 22 |
| assistant 1 header | 模板注入的 role 头与换行 | 全部 `-100` | 全部 `-100` | 4 |
| assistant 1 载荷 | `250 kPa` + 轮次结束符 | 等于自身（进损失） | 全部 `-100` | 4 |
| user 2 + assistant 2 header | `换成标准大气压 atm 呢？` + 模板注入 role 头 | 全部 `-100` | 全部 `-100` | 16 |
| assistant 2 载荷 | `2.47 atm` + 轮次结束符 | 等于自身（进损失） | 等于自身（进损失） | 5 |
| shift 后有效分母 `len(T)` | `(labels[1:] != -100).sum()` | 9 | 5 | — |

</div>

轮次结束符和 tokenizer 的 EOS 有时是同一个，有时不是。这个例子用 `<|eot_id|>` 结束一轮，另外还有 `<|end_of_text|>`。换模型时，要把模板、生成配置和推理服务的停止规则放到一起核对。下面代码里的 `STOP` 指的就是这次真正要训练的轮次结束符。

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

部署服务只拿到最后一条用户消息为止的历史，再走生成分支补上助手开头。要是测试时只拿完整问答重渲染两次，刚好把这条最爱出事的分支绕过去了。[验算脚本](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_sft_template_and_masks.py)带了一份[本地模板](https://github.com/kakack/kakack.github.io/blob/master/scripts/llama3_chat_template_snapshot.jinja)。`--mode real` 会走 Transformers 的模板接口和本地构造的字节级 BPE，测下面五种必败反例；`--mode mock` 只跑前四例的逻辑。在 Transformers 5.4.0 和脚本内的字节词表上实跑，监督两轮得到 17 个有效目标，只监督末轮得到 9 个，部署前缀的 171 个 id 逐位一致。上表用的是示意切分，所以数字不一样。

1. 部署入口多了一个换行：闭合对话测试会漏放，前缀逐位断言会立刻报警。
2. 截断把受监督的 token 全切没了：`labels[1:]` 全是 `-100` 时单样本均值会除零出 `NaN`，看预处理有没有显式过滤并计数。
3. Packing 跨样本目标泄漏：只要 `doc_ids[t] != doc_ids[t-1]` 且 `labels[t] != -100` 就直接报错。
4. 历史思考块：拿同一条两轮消息分别渲染保留和删掉历史推理的版本，看第二轮前缀能不能区分开。
5. BPE 跨边界合并：特意往测试词表里加一条让换行和数字 2 合并的规则，检查分段编码和整体编码的差异。这条规则就是为了构造反例加的。

![从部署入口反查训练样本：逐位前缀对齐与三个必失败变体](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-6.png)

*图 4：上排为两轮样本训练侧的 token 与 label 布局，下排为部署入口 `add_generation_prompt=True` 渲染的前缀，绿色横条为必须逐位相等的校验区间；底栏为三类基础必失败变体（脚本同时补测 `<think>` 历史剥除与 BPE 跨边界合并）。*

模板或 `transformers` 升级后，我会重跑这套单测。正如[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)里记过的现场：loss 曲线一路往下走时，模型依然可能是坏的；mask 与模板错位正是短序列上最常见的一类静默事故。

---

## 三、用什么样的回答做示范

到这里，给定一份现成的对话，我们已经能让模型只学其中的回复了。可要凑齐几十万份值得模仿的回答，靠谁来写？哪些问题可以让另一个模型出题，甚至直接[用程序检查答案](/LLM-Training-Pipeline-Part6-RLVR/)？

### 3.1 三套公开配方对照

[LIMA 的 1,000 条训练样本](https://arxiv.org/pdf/2305.11206#page=2)里，750 条来自 Stack Exchange、wikiHow 等社区，200 条由作者编写，另有 50 条取自 Super-Natural Instructions。只看总数，很容易低估筛选和统一回答风格的工作量。到了几十万甚至上百万条，团队还要决定哪些回答由模型生成，哪些值得人工看。

<div style="overflow-x:auto" markdown="1">

| 维度 | [Llama 3（§4.1–§4.2）](https://arxiv.org/abs/2407.21783) | [Tülu 3（§4 & 表 11）](https://arxiv.org/abs/2411.15124) | [DeepSeek-V3（§5.1）](https://arxiv.org/abs/2412.19437) |
|---|---|---|---|
| 样本规模 | 未披露总条数（多轮后训练共 6 轮） | 约 93.9 万条（混合全公开） | 150 万条 |
| 回答来源 | 人工 prompt + RM 拒绝采样（$$K=10\text{–}30$$）+ 特定能力合成 + 少量精修 | 公开指令集 + Persona 合成技能数据 + GPT-4o 重生成 | 推理类由内部 R1 经专家 RL + 拒绝采样提纯；非推理类由 V2.5 生成、人工核验 |
| 训练量 | 405B 约 8.5K–9K steps | 2 epochs，effective batch 128 | 2 epochs |
| 学习率 | 405B 为 `1e-5`（预训练余弦段终值 `8e-7` 的 12.5×） | 8B `5e-6`，70B `2e-6`（线性衰减） | `5e-6` 余弦降到 `1e-6`（与预训练末段 `7.3e-6` 同量级） |
| Loss 归约 | 未公开 | 明确采用 `sum` loss（§4.3.2 消融确定） | 未公开 |
| 序列长度与打包 | 未公开 | 4,096 | 打包 + sample masking |
| 拒绝采样 | 6 轮每轮均采用 | 实测收益相对算力偏小，未入终版 | 推理分支采用 |

</div>

把 Llama 3 的学习率放回时间轴看就挺有意思。405B 的 SFT 学习率是 `1e-5`，相当于预训练余弦段终值 `8e-7` 的 12.5 倍；再往后还有一段线性退火，学习率会一路降到零。可拿这个倍数去套 DeepSeek-V3 又完全对不上。所以每次换模型、改 loss 分母或者改有效 batch，我还是会老老实实重扫一小段学习率。

### 3.2 怎样挑选指令数据

做指令数据清洗，[第一篇讲过的数据管线](/LLM-Training-Pipeline-Part1-Overview-and-Data-Engineering/)照样得跑一遍，而且每加进一份新指令集，去污染都要重跑。除此之外，SFT 阶段还有四件事特别容易踩坑。

第一件是硬塞新事实。[Gekhman 等](https://arxiv.org/abs/2405.05904)先用采样把问题按模型熟悉程度分组，结果发现，模型对原本答不出的事实学得更慢，硬去拟合这类样本，还会连带让其他题上的错误变多。如果要给模型补一整个新领域，我会把[领域续训](/LLM-Training-Pipeline-Part3-Midtraining/)和检索一起放进对照，不指望 SFT 独挑大梁。

第二件是挑 token 训练。[RHO-1](https://arxiv.org/abs/2404.07965) 在语言模型训练里，按相对参考模型的超额损失来挑 token。想把这套思路借到 SFT，可以先固定监督预算跑个小实验，翻一翻它挑出来的到底是关键的推理步骤，还是格式毛病和罕见拼写。

第三件是安全数据不能只看单边分数。[Tülu 3 表 10](https://arxiv.org/pdf/2411.15124#page=17) 里，8B 拿掉安全数据后，Safety 从 93.1 掉到 74.7，总平均从 60.1 掉到 58.0。但只看安全分上升还不够，得同时测正常请求有没有被误拒。

第四件是合成数据的多样性。还是这张表，去掉 Persona 数据，IFEval 从 72.8 掉到了 53.6。做合成时可以变换提问者身份和约束条件，但别只看生成条数，按来源抽几条出来读一读，看看不同身份最后是不是又被生成器写成了同一套腔调。

![SFT 指令数据的三条公开路线与样本准入契约](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-2.png)

*图 5：左侧并列三条公开指令数据路线，右侧按角色、模板、监督位置和生成来源检查样本。虚线表示多轮后训练里的策略回流采样。*

### 3.3 推理模型在哪一步用 SFT

SFT 既可以放在[推理 RL](/LLM-Training-Pipeline-Part6-RLVR/) 前面做冷启动，也可以在 RL 跑完之后再补一轮。

[DeepSeek-R1 修订版表 3](https://arxiv.org/pdf/2501.12948v2#page=9) 给了个很有意思的对照：不加冷启动的 R1-Zero 和加了冷启动数据的 Dev1 比，IF-Eval 从 46.6 涨到了 71.7，AIME 2024 pass@1 却从 77.9 降到了 59.0。读到这里，我更想知道的是，怎样挑一个适合继续做 RL 的起点。Dev1 刚做完冷启动 SFT，R1-Zero 已经跑过 RL；要单看这几千条示范的作用，得从同一份底座出发，把后面的 RL 预算也固定下来。真要给后面的 RL 挑起点，我会拿同一批题多采几条回答，把格式通过率、组内答案多样性和正确率一起摊开看。

[Qwen3 §4.3](https://arxiv.org/abs/2505.09388) 则在推理 RL 之后又做了一轮 SFT。它把上一阶段模型自己生成、筛过的思考样本，和非思考样本混在一起训，让同一套权重能按指令切换模式。想评估这一步到底值不值，就得把两种模式的准确率和生成长度分开报，混成一个平均分什么也看不出来。

---

## 四、全参微调和 LoRA 能差多少

前面几节给模型看的都是同一批对话和答案。等梯度算出来以后，还有最后一个岔路口：所有参数一起更新，还是把底座冻住，只在旁边挂一小块可训练参数？

### 4.1 冻结权重后省了什么

全参微调（Full FT）会更新整套权重。[LoRA（Hu 等，2021）](https://arxiv.org/abs/2106.09685)的做法是把底座权重 $$W_0$$ 冻住，只在选定的线性层旁边并一条低秩分支：

$$
h = W_0 x + \frac{\alpha}{r}\,B A x
$$

如果 $$W_0$$ 的形状是 $$m\times n$$，那 $$A$$ 是 $$r\times n$$，$$B$$ 是 $$m\times r$$，增量的秩最高就是 $$r$$。通常初始化把 $$B=0$$，第一步前向输出和原模型一模一样，同时 $$A$$ 在这一步从该分支拿到的损失梯度也是零。算笔具体的账：一个 $$4096\times4096$$ 的矩阵大约有 1,678 万个参数，取 $$r=16$$ 时低秩增量只有 131,072 个，占 0.78%。训练完部署前，把增量直接加回底座就行。

省了多少算力也要算清楚。对一个需要继续往下传梯度的大线性层，全参微调得做三次大矩阵乘：前向、算输入梯度、算权重梯度。把底座冻住，只省掉了最后那一次，还剩大约三分之二，再加上低秩分支本身的计算。放到端到端吞吐上，注意力、词表、通信和小矩阵 kernel 效率都会摊薄这份收益。

后面几个变体各补了一块短板。[QLoRA](https://arxiv.org/abs/2305.14314) 进一步压缩了底座权重的存储；[rsLoRA](https://arxiv.org/abs/2312.03732) 把缩放因子换成 $$\alpha/\sqrt r$$，解决高秩时信号衰减的问题；[LoRA+](https://arxiv.org/abs/2402.12354) 给 $$A$$ 和 $$B$$ 两个因子配不同的学习率。所以以后再比较不同 rank 的实验，缩放方式、初始化和学习率都得一并记下来。

### 4.2 先把适配器挂在哪里

[Biderman 等](https://arxiv.org/abs/2405.09673) 在代码和数学任务上看到过一个常见现象：LoRA 在目标域学得少一点，原来的能力也忘得少一点。[LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) 做过一组很适合拿来排障的对照。给注意力层挂 rank 256 的适配器，参数大约 0.25B；只给 MLP 挂 rank 128，参数大约 0.24B，效果反而更好。再把注意力层加回来，多出来的收益很小。

他们在 Llama-3.1-8B 和 Qwen3-30B-A3B-Base 上都看到了只改注意力的短板。后者是 MoE 模型，做法是给每个专家各挂一份适配器，单专家的 rank 按总 rank 除以八个激活专家来设，用来配平参数比例。自己跑 MoE 的时候，别光看框架日志里匹配了几个模块名，还得确认它到底有没有覆盖融合后的专家矩阵。

另一个经常被调低的是学习率。他们在 Tülu 3 数据上用固定学习率、$$\alpha=32$$，高秩 LoRA 的较优学习率差不多是全参微调的十倍。所以我现在做对比，会把十倍放进搜索范围，两边各自调好再比。即便如此，等到数据量涨到低秩容量吃紧，或者 batch 拉得很大时，差距还是会露出来。

换到数学 RL，结论又不一样。GSM 和 MATH 用的是 Llama-3.1-8B，DeepMath 用的是 Qwen3-8B-Base，后者训练和评测都限制在 8,192 个 token。各自选好学习率以后，低秩适配器就能贴近全参的效果，前一组实验甚至把 rank 压到了 1。一个好理解的直觉是，二元判题每次最多给一比特的结果信息。不过这组实验并没有回答长轨迹、多种过程奖励或者大规模新知识学习到底需要多大的秩。

### 4.3 换回原来的模型有多容易

LoRA 还有个很实在的工程好处：可热插拔回退。同一份底座权重上可以挂多份增量适配器，出问题随时卸掉就能退回底座，而 Full FT 回退只能切 checkpoint。显存上，LoRA 确实省掉了底座参数的梯度和 FP32 优化器状态，但**前向激活和词表 logits 一点没少算**。上下文一拉长，先打爆显存的往往是激活和 logits，而不是参数本身（见[《并行策略到底在切什么》](/What-Each-Parallelism-Actually-Shards/)和[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)）。

不管选 Full FT 还是 LoRA，只要 SFT 数据分布太窄，通用能力都可能往回掉。我会沿用[中训篇的防遗忘双指标](/LLM-Training-Pipeline-Part3-Midtraining/)：一边看冻结通用评测切片的 backward transfer $$\Delta_{\mathrm{BWT}}$$，一边看同一批通用文本上相对 SFT 起点的前向 KL。先把掉幅量出来，再决定往里混多少通用对话回放，不能把 LoRA 当成免检保险。

![Full FT 与 LoRA：梯度同样来自 T，差别在写回哪片参数](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-3.png)

*图 6：同一批监督目标，Full FT 更新整套权重，LoRA 把更新限制在所选层的低秩分支。两边都要复测通用能力。*

---

## 五、训练 loss 在降，为什么对话还是不对

只盯着一条 loss 曲线，你分不出模型到底是学会了回答问题，还是越来越擅长背那句开场白。很多毛病根本不用花一天重训，解码一条训练样本就能抓到现行。

<div style="overflow-x:auto" markdown="1">

| 上线现象 | 最先核查的信号 | 受控对照 | 优先调整项 |
|---|---|---|---|
| 回答停不下来或陷入复读 | 轮次结束符位置的 label 是否被标成 `-100` | 跑 2.4 节 `trainable_spans` 断言；查推理停止符配置 | 修正 mask 或模板 {% raw %}`{% generation %}`{% endraw %} 边界 |
| 答完后接着替用户提问 | `user` 的 header 或正文是否进了损失 | 解码全部 `labels != -100` 连续片段 | 修正 mask 策略（关闭全序列监督） |
| 训练/验证指标好，部署后掉点 | 渲染出的 token ID 与部署入口是否逐位相等 | 跑 2.4 节前缀对齐断言 + BPE 跨边界 merge 单测 | 统一模板入口并固定 `transformers` 版本 |
| 多轮推理模型第 2 轮起质量骤降 | 训练侧是否保留历史 `<think>` 而部署侧剥除 | 跑 2.4 节 `<think>` 剥除前缀比对 | 按轮展开前缀样本并在历史中同步剥除 `<think>` |
| 开场白千篇一律、背模板 | 训练集回复开头高频 n-gram；验证 loss 在第 2 epoch 是否台阶式回升 | 对比第 1 与第 2 epoch 留出集 loss 曲线 | 去同质 / 清理合成口头禅 / 减少 epoch |
| 单轮正常，多轮崩坏 | 多轮样本是否已是前缀展开形态 | 核对 1.3 节「形态 × mask」组合 | 对齐 `mask_history`（确认 prepend 逻辑） |
| 换 mask 或框架后分数偏移 | 每步有效目标数分布与归约口径（`mean` vs `sum`） | 同一 batch 用两种分母各算一次有效梯度尺度 | 固定全局有效 token 分母或 `sum` loss，再重扫 LR |
| 新加特殊 token 输出乱码 | 新增 embedding 行范数与 `requires_grad` 状态 | 改用已有词表均值初始化重跑一小段 | 均值初始化；LoRA 下显式解冻 `embed_tokens` / `lm_head` |
| LoRA 明显落后全参 | 哪些层实际有可训练参数 | 加入 MLP，对两种方法各扫学习率 | 再检查 rank、缩放与 batch |
| 通用能力退步或过度拒答 | 通用切片 $$\Delta_{\mathrm{BWT}}$$、前向 KL 与边界安全误拒率 | 对比 SFT 起点 checkpoint | 补回通用对话与反过度拒答样本（如 CoCoNot 类） |

</div>

如果第二个 epoch 一开始训练 loss 就掉了一截，先查样本顺序、重复率和学习率。再看独立留出集上的回答质量。单凭一道台阶，还区分不了记住了格式、背出了答案，还是这批样本本来就更容易。

如果用户只要一个数，写“250 kPa”还是把计算过程一并写出来，是个[回答偏好](/LLM-Training-Pipeline-Part5-Preference/)问题。可要是助手替用户问了下一道题，我会先把那段训练数据打印两遍。

第一遍解码完整输入。“换成标准大气压 atm 呢？”这句话得在，少了它，第二轮的“2.47 atm”就没了来由。

第二遍只解码标成助手要学的部分。两轮都监督时，应该读到“250 kPa”和“2.47 atm”，各自带着一个结束符。要是这回还能读到那句追问，模型倒是把我们教的东西学得很认真。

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
- [Hewitt, Initializing New Word Embeddings for Pretrained Language Models](https://www.cs.columbia.edu/~johnhew/vocab-expansion.html)
- [Hu et al., LoRA (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685) / [Dettmers et al., QLoRA (arXiv:2305.14314)](https://arxiv.org/abs/2305.14314) / [Kalajdzievski, rsLoRA (arXiv:2312.03732)](https://arxiv.org/abs/2312.03732) / [Hayou et al., LoRA+ (arXiv:2402.12354)](https://arxiv.org/abs/2402.12354)
- [Biderman et al., LoRA Learns Less and Forgets Less (arXiv:2405.09673)](https://arxiv.org/abs/2405.09673)
- [Thinking Machines Lab, LoRA Without Regret (2025-09)](https://thinkingmachines.ai/blog/lora/)
- [TRL `v0.19.1` `sft_config.py` / `sft_trainer.py`](https://github.com/huggingface/trl/tree/v0.19.1) 与 [LLaMA-Factory `v0.9.3` `supervised.py`](https://github.com/hiyouga/LLaMA-Factory/blob/v0.9.3/src/llamafactory/data/processor/supervised.py#L49-L81)
- [Transformers Chat templates (`v5.4.0`)](https://huggingface.co/docs/transformers/v5.4.0/en/chat_templating)
