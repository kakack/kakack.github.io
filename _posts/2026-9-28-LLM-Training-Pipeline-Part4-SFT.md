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

问「法国的首都是哪里」，续写「德国的首都是哪里」，对只做过预训练的模型是合理的。它见过成排的问题。SFT 要改的是这个条件，不是再换一批更干净的网页。

第三篇的原话是：只要 loss 仍铺在全部 token 上，监督位置就还没变；一旦某段数据只训 response，阶段名即使仍叫退火，语义上已经是 SFT。MiniCPM 把 SFT 风格数据放进 decay，OLMo 2 的 Dolmino 里有 FLAN，两份报告都没写明这些样本是整段算 loss，还是只算 response。这一篇把这个「没写明」变成可以问出口的问题。阶段边界由 mask 的位置定义，不由学习率日程或阶段名定义。

第一篇已经预留了 `messages`、chat template、role、loss mask 和生成 lineage。这里用它们，不重新介绍数据湖。`-100` 只是 PyTorch 交叉熵的 ignore index，不是 SFT 的数学定义。loss 怎么平均，第二篇已经写过 token-mean、sequence-mean 和梯度累积，这里只引用。

> **范围**：文本指令微调。对照 [Llama 3](https://arxiv.org/abs/2407.21783) 的 SFT、[Tulu 3](https://arxiv.org/abs/2411.15124) 的公开配方，以及 [DeepSeek-V3](https://arxiv.org/abs/2412.19437) 报告里写明的 SFT 设置。报告没写的学习率、epoch、LoRA rank 不补。工具调用只写到 SFT 要学会的格式。文中标明「算术」的数字是从定义直接算出来的，不是某次运行的结果。

---

## 一、监督位置才是目标函数的变化

### 1.1 四种 mask

SFT 仍然是条件语言建模。沿用第二篇 1.1 节的 causal shift 记法：给定渲染后的序列 $$x$$，位置 $$t$$ 已读到 $$x_{\le t}$$，输出 logit $$z_t$$ 预测下一个 token $$x_{t+1}$$，损失是

$$
\mathcal{L} = -\frac{1}{\lvert\mathcal{T}\rvert}\sum_{t \in \mathcal{T}} \log p(x_{t+1} \mid x_{\le t})
$$

和第二篇的差别只在集合 $$\mathcal{T}$$：预训练里它几乎覆盖全部 shift 后的有效位置，SFT 里它是 mask 留下来的那些预测位置。按目标位写也可以记成以 $$z_{t-1}$$ 预测 $$x_t$$，二者等价；落到代码上，Hugging Face 约定 `labels` 与 `input_ids` 等长、模型内部统一右移一位，因此实际产生交叉熵的永远是 `labels[:, 1:] != -100` 的那些位置，分母 $$\lvert\mathcal{T}\rvert$$ 也是 shift 后的有效目标数。

这里还要先分清两句容易混淆的话：**「这个位置不直接算交叉熵」不等于「这段上下文不参与梯度」**。把 prompt 或 user token 的 label 设为 `-100`，只是不要求模型去预测这些输入 token 本身；后面位于 $$\mathcal{T}$$ 内的 assistant token 依然通过因果注意力读取 prompt 位置的隐藏表示，因此反向传播照样流经 prompt 位置的激活与各层投影权重。

四种合法策略都存在，选哪一种要先看样本结构与训练目的：

| 策略 | 进入 loss 的 span | 什么时候用 |
|---|---|---|
| 全序列 | system、user、assistant、工具文本 | 模板本身也要学；或 user 内容来自模型，需要被记住 |
| 只训 completion | 样本被存成 prompt + completion 时的 completion | 旧回答被算进 prompt，不再产生梯度 |
| 每一轮 assistant | 每一轮 assistant 的 target | 多轮里每一轮回答都要学，user 和 system 不学 |
| 只训最后一轮 | 最后一轮 assistant | 历史只作条件，避免反复拟合早期回答 |

选择取决于三件事：模板要不要学，user 内容是不是模型自己生成的，以及是否担心模型把 prompt 复述回去。

![一条多轮样本上的四种 loss mask](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-1.png)

*图 1：同一条 system / user / assistant 样本。蓝色实心是参与 loss 的 span（token 资产），虚线边框是被 mask 的 span。虚线箭头是从参与 loss 的位置回到参数的梯度，沿用系列图例的反馈含义，和第二篇图 1 一致。「只训 completion」和「只训最后一轮」的差别在旧回答是留在 prompt 里，还是先编成 target 再被涂掉。*

### 1.2 同一条多轮对话，两种写法在梯度上相等

一条 $$N$$ 轮的对话有两种喂法。一种是整条进模型，每一轮 assistant 都算 loss。另一种是拆成 $$N$$ 条样本，第 $$k$$ 条把前 $$k-1$$ 轮当 prompt，只训第 $$k$$ 轮的回答。

因果注意力下，这两种写法给出的是同一组条件概率。第 $$k$$ 轮回答里每个 token 的 loss 只依赖它前面的 token，后面还有没有别的轮次，对它没有影响。所以两种写法在每个被训练的 token 上梯度相同，差别只在两处：算了多少遍前向，以及分母怎么除。

前向的账是算术。10 轮对话，每轮等长：整条喂一次，前向 10 轮的 token；拆成 10 条，前向的是 1 加到 10，共 55 轮的 token，其中 45 轮只是当条件被重复计算。轮数越多，这个比值越大。

分母的账在第四节。先记住结论：拆开之后每条样本只有一轮回答有 loss，如果每条样本内部先平均再合起来，短回答的轮次会被放大。

### 1.3 重复计数：数据已经被拆过一遍

「只训最后一轮」存在的理由，多半是数据在上游已经被拆过了。

很多公开的多轮数据集存的不是整条对话，而是每个前缀各一条：第 1 条到第 1 轮为止，第 2 条到第 2 轮为止，一直到第 $$N$$ 条。对这种数据再用「每一轮 assistant」的 mask，第 1 轮的回答会在 $$N$$ 条样本里各被训一次，最后一轮只被训一次。算术：10 轮对话展开成 10 个前缀，第 1 轮的回答得到 10 倍于最后一轮的梯度。loss 曲线不会提示这件事，模型学到的是开场白格外熟练。

所以选 mask 之前先看一眼数据是哪种形态。整条对话配「每一轮 assistant」，前缀展开的数据配「只训最后一轮」，两种组合在梯度上等价。另外两种交叉组合，一种是重复计数，一种是只学了每条对话的最后一句。

还有一种情况也该用「只训最后一轮」：历史里的 assistant 回答不是你想让模型模仿的。比如历史来自另一个模型，或者是故意放进去的错误回答，要训的是「在这样的上文之后怎样答好下一轮」。这时历史只作条件。

### 1.4 全序列什么时候是对的

全序列把 user 的内容也放进 loss。模型因此同时在学「怎样提问」和「怎样回答」。对一个助手，这通常是副作用：它会在回答结束后接着替用户写下一个问题，第二节的表里有这一行。

它是对的选择，有两种情况。一种是模板本身还没学过：特殊 token 是新加的，或者这一段训练的目的就是让模型见过完整的对话格式，第三篇 mid-training 里放进 decay 的 SFT 风格数据很可能是这种用法。另一种是 user 一侧的文本也是要学的输出，比如训练一个用户模拟器，或者 user 内容是模型自己上一步生成的、需要保持一致。

---

## 二、Chat template 是训练分布的一部分

### 2.1 渲染决定 token 边界

`messages` 进模型之前要被渲染成带特殊 token 的字符串。mask 的边界就是这次渲染结果里的 token 边界。模板、停止符和 mask 必须出自同一次渲染。训练用一套模板、推理用另一套，模型看到的是另一个分布，loss 不会报这个错。

以 Llama 3 的模板为例，一条消息渲染出来是这样一串：header 开始标记，role 的名字，header 结束标记，两个换行，正文，最后是消息结束标记 `eot_id`。整段对话最前面有一个 `begin_of_text`。推理时在末尾补上一个 assistant 的 header，让模型从正文的第一个 token 开始写，写到 `eot_id` 停。

这串 token 里，哪些进 $$\mathcal{T}$$ 要逐段声明。assistant 的 header 是 prompt 的一部分，推理时由外部补上，不需要模型自己生成。正文要进。`eot_id` 也要进：模型只有被要求预测过它，才知道回答在哪里结束。

Hugging Face 这一系的实现里，`labels` 和 `input_ids` 是同一条序列，错位由模型内部完成。所以「某个 token 进 loss」的意思是：这个位置上的 label 等于它自己，而不是 `-100`。第四节的单测断言的就是这件事。

### 2.2 三种 loss 看不出来的模板错误

下面这张表是检查清单，不是某份报告的统计。三行的共同点是训练 loss 照常下降。

| 错在哪 | 上线后的样子 | loss 为什么看不出来 |
|---|---|---|
| 终止符的 label 被设成 `-100` | 回答写完不停，一直写到长度上限，或者开始重复 | 被 mask 的位置不进损失，其余位置都学得很好 |
| user 的 header 或正文进了 loss | 答完之后接着替用户写下一个问题 | 多了一段可学的文本，loss 只会更低 |
| 训练和推理不是同一份模板 | 质量整体下降，格式偶尔漂移 | 训练集和验证集用的是同一份错的模板，两边一致 |

第三行最常见的几种形态：tokenizer 自动加了一个起始标记，模板里又写了一个，序列开头变成两个；训练时没有 system 消息，部署时框架默认塞了一条；训练时回答前面多一个换行，推理时没有。每一种只差一两个 token，但它们出现在每一条样本的固定位置，模型会把它学成格式的一部分。

防这一行的办法不是肉眼核对模板字符串，而是用**真实的部署入口**做前缀对齐断言：把同一条多轮对话截到最后一条 `user` 消息为止作为推理 history，走线上实际调用的 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)`，拿它生成的无 padding token ID，与训练样本里最后一条回答正文起始前的全部前缀（包含 BOS、各轮 header 与换行）逐位比对。模板渲染行为会随库版本变化，务必固定 `transformers` 版本（参见 [Transformers chat template 文档](https://huggingface.co/docs/transformers/v4.53.2/en/chat_templating)）。

![一条 assistant 消息渲染后的 token 与 label](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-4.png)

*图 2：以 Llama 3 模板为例。蓝色是参与损失的 token，虚线边框是被 mask 的 token，虚线箭头是回到参数的梯度。下排三格对应上表的三行。*

### 2.3 特殊 token 要落到词表上

特殊 token 如果已经在预训练词表里，SFT 只是让它们出现在新位置。Llama 3 的对话标记写在它的 128K 词表和 chat template 里，发布的 tokenizer 还留了一批保留的特殊 token，后面要加新标记时可以直接占用，不必改词表大小。

如果是这时才加进去的，embedding 是新增的行，输出头也多出对应的行，梯度只从见过这些 token 的样本来。新行怎么初始化不是小事。[Hewitt 的一篇笔记](https://nlp.stanford.edu/~johnhew/vocab-expansion.html)把问题写得很清楚：随机初始化的新行可能给出很大的 logit，新 token 在每个位置上都分走一部分概率，模型在还没训练之前的输出分布就已经偏离预训练模型；用已有 embedding 的均值初始化，新 token 的概率有上界，原来的分布基本不动。

用 LoRA 时这里还有一处容易漏。底座冻结，embedding 不在可训练的参数里，新加的那几行就永远停在初始值。新增了 token，就要把 embedding 和输出头显式列进可训练的部分。

### 2.4 工具调用在这里只是一种 role

工具调用在这一篇里只是一种 role：`tool` 或函数返回写成一段文本，mask 决定模型是在学「何时发起调用」，还是也在学工具返回的原文。默认是前者，工具返回和 user 内容一样只作条件。环境里的多轮信用分配不在这里，第七篇从这个默认值往下写。

---

## 三、数据从哪来，以及什么算一份合格样本

### 3.1 三条来源

三条来源并列，不是一条进化史。

人工撰写的公开极端是 [LIMA](https://arxiv.org/abs/2305.11206)：大约 1000 条仔细写过的样本，用来说明少量指令数据就能改变模型行为。Tulu 3 和 Llama 3 走的是另一笔预算。Tulu 3 的 SFT 混合、代码和超参是公开的：8B 学习率 $$5\times 10^{-6}$$，70B 为 $$2\times 10^{-6}$$，两个 epoch，有效 batch 128，序列长度 4096。他们试过 rejection sampling，在自己的设置里收益相对算力很小，所以没有放进最终配方。

Llama 3 把 rejection sampling 放进每一轮后训练。每个由人工标注收集来的 prompt 从当时的 chat policy 采 $$K$$ 条输出，$$K$$ 通常在 10 到 30 之间，用 reward model 留下一条，再和对其他来源的数据一起做 SFT。损失是 target token 上的交叉熵，prompt token 被 mask。最大模型的学习率是 $$10^{-5}$$，大约 8.5K 到 9K step。后训练做了六轮，每轮重新收集 SFT 数据和偏好标注。

DeepSeek-V3 的指令数据是 150 万条，覆盖多个领域，各领域的构造方式不同。SFT 在 base 上训两个 epoch，学习率从 $$5\times 10^{-6}$$ 余弦降到 $$10^{-6}$$。多条样本会打进同一条序列，并用 sample masking 让它们互相看不见。这是第一篇 4.14 节里 block-diagonal attention 的后训练版本：打包提高利用率，注意力边界和 loss mask 是两件都要断言的事。

### 3.2 三套公开配方放在一起

| | Llama 3 | Tulu 3 | DeepSeek-V3 |
|---|---|---|---|
| 规模 | 报告没有给总条数 | 约 94 万条，混合公开 | 150 万条 |
| 回答从哪来 | 人工 prompt 配拒绝采样的回答；针对特定能力的合成数据；少量人工精修 | 公开指令数据集，加按 persona 合成的技能数据 | 推理类由内部推理模型生成，非推理类由上一代模型生成、人工核验 |
| 训练量 | 最大模型约 8.5K 到 9K step | 两个 epoch | 两个 epoch |
| 学习率 | 1e-5 | 8B 为 5e-6，70B 为 2e-6 | 5e-6 余弦降到 1e-6 |
| 序列长度 | 未写 | 4096 | 未写 |
| 打包 | 未写 | 未写 | 打包，sample masking |
| 拒绝采样 | 每一轮都用 | 试过，未进最终配方 | 未写 |

三行「未写」是这张表里最该读的部分。Llama 3 没有给 SFT 的总条数和序列长度，V3 没有给序列长度，三家都没有写 loss 的归一口径。照着某一列复现时，这些格子要自己定，并且写进配置。

三家的学习率都落在预训练末段的量级附近：第二篇里 Llama 3 的余弦收在 $$8\times 10^{-7}$$，V3 的最后一级平台是 $$7.3\times 10^{-6}$$。SFT 没有回到预训练的峰值学习率。这是从三份报告的数字里读出来的共同点，报告自己没有把它写成一条原则。

### 3.3 指令数据特有的四个问题

第一篇的清洗管线对指令数据同样适用，另有四件事是网页数据没有的。

**和评测集靠得更近。** 指令数据的格式和 benchmark 的题目是同一种文体，重叠比网页多得多。Tulu 3 对训练混合和评测集做了重叠检查，把重叠明显的数据集拿掉或换成去污染的版本。第一篇 4.10 节的流程在这里要每加一个数据集就重跑一次。

**合成回答有口头禅。** 由模型生成的回答带着生成它的模型的习惯。Llama 3 的数据处理里有一步规则清洗：去掉过度使用表情和感叹号的样本，以及高频出现道歉句式的样本。第一篇 4.11 节要求抽样检查模板泄漏和固定开场，是同一件事。

**质量和难度要分开打分。** Llama 3 写了一套修剪流程：先训一个主题分类器给样本分桶；质量用两个信号，一个是 reward model 的分数，一个是让 Llama 3 的 checkpoint 按固定的评分表打分，报告说这两个信号的分歧很大，合起来用召回最好；难度是另一维，用意图标签的个数和模型打分来估；最后在每个簇里按「质量乘难度」排序，逐条挑选，和已选样本太相似的跳过。质量高而太容易的样本，和难而质量差的样本，都不是想要的。

**多样性靠构造。** Tulu 3 的合成数据按 [persona](https://arxiv.org/abs/2406.20094) 展开：先给出不同身份的提问者，再让模型以这个身份出题，用来对抗同一个 prompt 模板反复生成相似指令。

拒绝采样的账也在这里。每个 prompt 采 $$K$$ 条再留一条，生成的开销是 $$K$$ 倍。Llama 3 每轮都付这笔钱，并且在后几轮给采样加了 system prompt，用来把回答的语气和格式往想要的方向引。Tulu 3 在自己的设置里量过，收益不值这个开销。两个结论并列，各自绑定它的 RM 质量和数据规模。

### 3.4 什么算一份合格样本

一份能进训练的样本至少要回答三件事：role 是什么，哪一段参与 loss，生成它的模型和 prompt 版本是什么。最后一项是第一篇的 lineage。没有它，后面的偏好数据和蒸馏就不知道这条回答从哪来。

![SFT 指令数据的三条公开路线与样本准入契约](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-2.png)

*图 3：左侧并列三条公开指令数据路线，右侧绿色门禁卡住进训练前的三项声明（role 与模板、损失集合 $$\mathcal{T}$$、生成 lineage）。虚线表示训完的策略在多轮后训练里回流采样下一轮数据。*

---

## 四、Loss masking 的代码，和它的分母

图 1 上被 mask 的 span，在代码里就是 label 变成 ignore index 的位置。

### 4.1 两个主流框架的掩码构造（TRL `v0.19.1` 与 LLaMA-Factory `v0.9.3`）

两套开源框架把图 1 的策略拆进了不同层级，核对时务必先钉死版本号，**不要把 Trainer 配置对象的字段想当然安到数据整理器（collator）上**。

- **TRL 固定核对版本 [`v0.19.1`](https://github.com/huggingface/trl/tree/v0.19.1)**（注意：更早的 `v0.16.1` 在 `SFTConfig` 里**没有** `assistant_only_loss` 字段，[`v0.19.0`](https://github.com/huggingface/trl/blob/v0.19.0/trl/trainer/sft_config.py) 已引入该字段）：
  1. **配置开关**：[`SFTConfig`](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/sft_config.py) 提供 `completion_only_loss`（面向 prompt-completion 数据）和 `assistant_only_loss`（面向对话 `messages` 数据）；
  2. **模板生成掩码**：当 `SFTConfig(assistant_only_loss=True)` 开启时，[`SFTTrainer`](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/sft_trainer.py) 在数据集预处理阶段调用 tokenizer 的 `apply_chat_template(..., return_assistant_tokens_mask=True)`，依赖模板里的 {% raw %}`{% generation %}` / `{% endgeneration %}`{% endraw %} 标记把每条样本的 assistant 区间写入 `assistant_masks` 列；
  3. **数据整理器消费掩码与 `packing` 限定**：[`DataCollatorForLanguageModeling`](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/sft_trainer.py) 自身只有 `completion_only_loss` 属性（没有单独的 `assistant_only_loss` 属性），批处理时在 `completion_only_loss=True` 且样本含 `completion_mask` 时屏蔽 prompt，以及在样本含 `assistant_masks` 时把非 assistant 位置与 padding 位置置为 `-100`。**但务必注意 `v0.19.1` 的预处理限制**：当同时开启 `packing=True` 时，`SFTTrainer._prepare_dataset` 在调用 `pack_dataset` 之前会先执行 `dataset.select_columns("input_ids")`，直接丢弃 `assistant_masks` 与 `completion_mask` 列（`use_liger_kernel=True` 亦同理）。因此 `v0.19.1` 下这两类掩码只在不开启 `packing` 的路径上生效；若需 packing 与掩码兼得，必须升级版本并在整理后抽检真实 `labels`。
- **LLaMA-Factory 固定核对版本 [`v0.9.3`](https://github.com/hiyouga/LLaMA-Factory/blob/v0.9.3/src/llamafactory/data/processor/supervised.py)**：`SupervisedDatasetProcessor._encode_data_example` 通过 `data_args.train_on_prompt` 与 `data_args.mask_history` 控制 label（`IGNORE_INDEX = -100`）；开启 `mask_history` 时先把多轮对话倒序，使 `turn_idx == 0` 对应最后一轮，其余历史轮的 target 一律填 `IGNORE_INDEX`。

下面 10 行为两套路径的**最小逻辑示意**（非完整框架源码，具体签名以所链 tag 为准）：

```python
# 1) TRL v0.19.1 逻辑示意：SFTTrainer 预处理产出 mask 列，DataCollatorForLanguageModeling 消费该列
labels = input_ids.clone()
if mask_col in batch:                                      # "completion_mask" 或模板产出的 "assistant_masks"
    labels[batch[mask_col] == 0] = -100                    # padding 同样置 -100

# 2) LLaMA-Factory v0.9.3 (SupervisedDatasetProcessor._encode_data_example) 逻辑示意
if data_args.mask_history:
    encoded_pairs = encoded_pairs[::-1]                    # 倒序后 turn_idx == 0 为最后一轮
source_label = source_ids if data_args.train_on_prompt else [-100] * len(source_ids)
target_label = [-100] * len(target_ids) if (data_args.mask_history and turn_idx != 0) else target_ids
```

### 4.2 验收掩码要分开检查的三件事

无论用哪套框架，都必须把下面三件事分开验，不能只看「配置里写了 `True`」：

1. **配置开关存在**：确认所装框架版本支持目标字段（例如 TRL `v0.16.1` 无 `assistant_only_loss`，本文核对的 `v0.19.1` 已有，且 `v0.19.0` 已引入该字段），并把 `transformers`（如 `v4.53.2`）与训练框架版本钉死在配置里；
2. **模板确实能返回 assistant span**：单独调用 `apply_chat_template(..., return_assistant_tokens_mask=True)` 检查返回的 mask 非全零且恰好框住模板约定的回复片段（不含推理注入 header）；
3. **最终 `labels` 正确**：把 batch 真正送过数据整理器后，解码所有 `labels != -100` 的连续片段并跑 4.5 节的部署前缀对齐单测。

### 4.3 分母

mask 会让每条样本的有效 token 数差很多。sequence-mean 先在序列内平均，短回答的每个 token 梯度更大。算术：一个 batch 里一条回答 20 个 token，另一条 2000 个，各自先平均再合并，短的那条每个 token 的权重是长的 100 倍。梯度累积时如果每个 micro-batch 先 mean 再相加，有效 token 少的那一份会被再次放大。

第二篇 1.2 节的口径在这里原样适用：把各 rank、各 micro-batch 在 shift 后（`labels[:, 1:] != -100`）的 token 损失之和累加，再除以全局有效目标总数 $$N$$；默认 PyTorch DDP 同步时会对 $$R$$ 个 rank 取平均，若框架未额外缩放，各 rank 反向应传入 $$R \cdot S_{k,r}/N$$。分母 $$\lvert\mathcal{T}\rvert$$ 与分布式缩放方式要和 mask 一起写进训练配置，不能只写学习率。3.2 节那张表里，三份报告都没有写这一项。

预训练里这个问题不显眼，因为每条序列几乎都是满的。SFT 里一条样本可能只有最后十几个 token 有 loss，分母之间差两个数量级是常态。换一种 mask 策略，等于同时换了分母；只改 mask、不重新看学习率，两次实验的有效步长并不相同。

用一笔**混合预算算术**能看清 token-mean 的真实倾向：假设混合里放入 **100 条短回答**（例如单位换算题，每条 20 个受监督 token，合计 2,000 个）和 **10 条长回答**（每条 400 个受监督 token，合计 4,000 个）。在不额外重加权的 token-mean 下，长任务只占 10/110（约 **9.1%**）的样本数，却占 4,000/6,000（约 **66.7%**）的受监督位置。注意口径：**这说的是监督位置占比，不是声称长任务贡献了 66.7% 的梯度范数**（各位置梯度的幅度和方向随预测难易而变）。由此就能分清三种配平各自服务什么目标：

- **按样本数平衡**：保证短任务（单轮事实问答、格式转换）不被长文任务挤出采样；
- **按任务损失加权**：避免某类长回复任务在总 token 预算里占压倒性比重；
- **按有效 token 数平衡**：直接对齐语言建模的每 token 计算预算，也是长文/代码与短问答混训时最容易忽略的分母账。

### 4.4 打包之后，三件事各自断言

DeepSeek-V3 把多条样本打进同一条序列。打包之后有三件事要分开看。

**注意力边界。** 不加处理时，排在后面的样本能看见前面的样本。训练时它的条件里多了一段无关的对话，推理时没有。sample masking 把注意力限制在各自的样本内，是第一篇那张 block-diagonal mask 在 SFT 侧的版本。

**loss mask。** 正确的 packing 应保留样本内原有的监督策略（第一节的四种策略之一）；具体框架实现是否保留，必须检查打包后的真实 `labels`（例如 4.1 节提到 TRL `v0.19.1` 的默认 packing 路径会丢弃 mask 列）。此外，shift 之后有一条独立于注意力的边界必须守住：**样本 A 的最后一个位置，绝不能去预测样本 B 的第一个 token**。即使 block-diagonal attention 已经阻止样本 B 看见样本 A，只要样本 B 首位 token 的 label 不是 `-100`，shift 后的交叉熵就会拿样本 A 末位的 logit 去预测样本 B 的起始标记。因此打包时两条边界各守各的：**attention mask 守「后文看不见前文」，label mask 守「前文末位不预测后文首位」**。

**位置。** 位置要不要在每条样本的起点重新计数，取决于位置编码。RoPE 下注意力分数只依赖两个 token 的相对位置，样本之间又互相不可见，整条样本平移多少个位置，在精确算术下不改变任何结果。使用绝对位置编码的模型则不同：排在序列后段的样本只在靠后的位置上被训练，推理却从位置 0 开始，这是真实的分布差异。重新计数成本很低，可以当作默认的卫生习惯；V3 的报告没有写它的 SFT 打包是否重置位置，这里不替它补。

![SFT 打包后的注意力边界、loss mask 与位置](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-5.png)

*图 4：三条样本打进一条序列之后的三件事。蓝色格子是允许的注意力或参与损失的 token，虚线是被 mask 的部分。位置要不要重置，取决于位置编码是相对的还是绝对的。*

### 4.5 贯穿主案例与单测：让一条样本同时通过训练和部署两端

单测是第一篇 QA gate 里「packed sequence mask 单测」在 SFT 侧的兑现。下面用贯穿第一篇的**单位换算**主题构造同一条两轮样本（教学示例），依次走完渲染、token/label 对照、分母计数、真实部署前缀比对，以及三个必触发失败的检查项。不要写死所有模型都必须使用同一种结束标记，代码里把模板轮次结束符定义为常量 `TURN_TERMINATOR`（且显式断言它不等于 `tok.eos_token`）。

先看同一条两轮样本在两种 mask 策略下的分母对比（以下 token 数为按词片估算的教学示意切分，实际随 tokenizer 变化）：

| 片段 | 文本示意 | 「每一轮 assistant」label | 「只训最后一轮」label | 示意 token 数 |
|---|---|---|---|---:|
| system + user 1 | `只回答数值与单位，不要多余解释。` / `2.5 bar 等于多少 kPa？` | 全部 `-100` | 全部 `-100` | 22 |
| assistant 1 header | 模板注入的 role 头与换行 | 全部 `-100` | 全部 `-100` | 4 |
| assistant 1 载荷 | `250 kPa` + 结束符 | 等于自身（进损失） | 全部 `-100` | 4 |
| user 2 + assistant 2 header | `换成标准大气压 atm 呢？` + 模板注入 role 头 | 全部 `-100` | 全部 `-100` | 16 |
| assistant 2 载荷 | `2.47 atm` + 结束符 | 等于自身（进损失） | 等于自身（进损失） | 5 |
| **shift 后有效分母 `len(T)`** | **`(labels[1:] != -100).sum()`** | **9** | **5** | — |

注：上表数字为便于口算的词片示意（`9 / 5`）；下方仓库脚本采用字节级/字符级分词，对同一条两轮样本实际打印的 `shifted_valid_targets` 为 **`17 / 9`**。

把检查写成核心断言（训练打标路径与部署渲染路径各自独立；模板轮次结束符以实际模板约定的 `TURN_TERMINATOR` 如 `<|eot_id|>` 为准，**并断言不等于 `tok.eos_token`**）：

```python
# 核心断言（完整可独立运行脚本见 scripts/verify_sft_template_and_masks.py）
ex = train_encode(MSGS, policy="all_assistant")          # 训练路径：按模板 generation 区间产出 labels
ids, labels = ex["input_ids"], ex["labels"]
assert all(l in (-100, i) for i, l in zip(ids, labels))  # label 未提前手工错位
assert trainable_spans(ids, labels, decode_fn) == [f"250 kPa{TURN_TERMINATOR}", f"2.47 atm{TURN_TERMINATOR}"]
# 独立部署路径：只喂截至最后一条 user 的 history + add_generation_prompt=True
deploy_prefix = deploy_render_prefix(MSGS[:-1])
last_ans_start = max(k for k in range(1, len(labels)) if labels[k] != -100 and labels[k - 1] == -100)
assert ids[:last_ans_start] == deploy_prefix             # 逐位对齐（含 BOS、header、换行）
```

完整可运行脚本及模板文件放在仓库内：[scripts/verify_sft_template_and_masks.py](https://github.com/kakack/kakack.github.io/blob/master/scripts/verify_sft_template_and_masks.py) 与 [scripts/llama3_chat_template_snapshot.jinja](https://github.com/kakack/kakack.github.io/blob/master/scripts/llama3_chat_template_snapshot.jinja)（无需下载模型权重）：
- **固定模板的部署路径集成测试**（需 `transformers >= 4.53.2` 与 `tokenizers`）：`python3 scripts/verify_sft_template_and_masks.py --mode real`。**披露实现边界**：该模式使用本地构造的完整 256 字节级 BPE（无 merges）来调用真实的 `PreTrainedTokenizerFast.apply_chat_template` 接口，而非官方 Llama 3 分词器；仓库内的 `llama3_chat_template_snapshot.jinja` 是在 Llama-3 风格模板上补加 {% raw %}`{% generation %}` / `{% endgeneration %}`{% endraw %} 标记的改写模板，并非官方原样快照，也不声称覆盖生产服务。
- **无依赖离线 mock 验证**（仅验证断言逻辑，不可替代真实 tokenizer/template 集成测试）：`python3 scripts/verify_sft_template_and_masks.py --mode mock`。

为什么最后一条必须改用 `msgs[:-1]` 加 `add_generation_prompt=True`，而不是拿含正确答案的完整 `msgs` 重渲染一次？因为完整对话重渲染走的是模板的「闭合消息」分支，永远测不到部署入口拼接生成提示（generation prompt）时多加或少加一个换行的 bug。

最后再放**三个必捕获失败的变体测试**（变体 1 直接测模板渲染路径，变体 2 与变体 3 为截断过滤和打包边界检查器的自检），放进同一套 CI 门禁：

1. **变体 1（部署多了一个换行）**：人为把部署入口模板在 assistant header 后多加一个 `\n`。此时完整对话对照可能放过它，但上面的 `ids[:last_ans_start] == deploy_prefix` 断言会立刻报末位 token 不等。
2. **变体 2（截断恰好删光所有受监督 token，检查器自检）**：当长 prompt 截到 `max_len` 后，`labels[1:]` 全为 `-100`，shift 后有效目标数 `n_valid == 0`。若直接对单样本取 mean 会除零产生 `NaN`；单测自检预处理过滤函数是否**显式丢弃零监督样本并记入丢弃统计**（训练循环侧对全局 `N == 0` 的异常批同样跳过更新）。
3. **变体 3（packing 跨样本目标泄漏，检查器自检）**：把样本 A 与样本 B 拼进同一序列、附带 `doc_ids`，自检边界检查函数对凡是 `doc_ids[t] != doc_ids[t - 1]` 的样本首位置 `t`，是否强制要求 `labels[t] == -100`——防止 shift 后样本 A 的最后一个 logit 去预测样本 B 的开头（block-diagonal attention 断言见第一篇 4.14 节，本脚本仅覆盖 label 边界，不重复实现注意力断言）。

![从部署入口反查训练样本：逐位前缀对齐与三个必失败变体](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-6.png)

*图 5：上排是两轮单位换算样本在训练侧的 token 与 label 分布，下排是真实部署入口（`add_generation_prompt=True`）生成的前缀，绿色横条标出必须逐位相等的校验区间；底部三栏为三个必失败变体。*

模板或框架升级之后重跑这套单测。label 整体错一位、模板分隔符被算进 loss、上一轮 user 被标成可训，loss 曲线都可以照常下降。长上下文全参 SFT 里，loss 正常而模型仍然是坏的，[《512K 上下文的全参 SFT》](/512K-Long-Context-SFT-Postmortem/)已经记过现场；mask 错了是同一类问题的短序列版本。

---

## 五、Full FT 和 LoRA 改的不是同一个东西

### 5.1 更新了谁

Full FT 更新全部权重。[LoRA](https://arxiv.org/abs/2106.09685) 在选定的线性层旁边加低秩增量，底座可以冻结。对一个权重 $$W_0$$，前向变成

$$
h = W_0 x + \frac{\alpha}{r}\,B A x
$$

其中 $$A$$ 和 $$B$$ 是两个小矩阵，秩为 $$r$$，只有它们被训练。$$B$$ 初始化为零，所以第 0 步的输出和底座完全相同，训练从底座的行为出发，不从一个随机扰动出发。训练完可以把 $$\frac{\alpha}{r}BA$$ 加回 $$W_0$$，推理时没有额外的层。

梯度仍然只从 $$\mathcal{T}$$ 来，但写回的参数集合不同。参数量是算术：一个 4096 乘 4096 的权重有约 1680 万个参数；秩取 16 作为示意，增量是 $$16\times(4096+4096)$$，约 13 万个，不到 1%。这里的 16 只是为了算这笔账，不是推荐值。

作用在哪些层上会改变结论。LoRA 原论文主要加在注意力的 query 和 value 投影上。[QLoRA](https://arxiv.org/abs/2305.14314) 报告，要追上全参微调，需要把增量加到所有线性层上，秩的大小反而没有那么关键。

Llama 3 和 Tulu 3 公开的 SFT 设置是全参微调，两份报告都没有给出一套 SFT 用的 LoRA rank。没有这个数字，就不写 rank。工程上若要比较 Full FT 与 LoRA，不要只拿「可训练参数不到 1%」作卖点，应按受控对照做决定：**固定同一底座、同一数据、同一有效监督 token 预算，但分别为两者扫出各自合适的学习率**（LoRA 的最优学习率通常高于 Full FT，强行共用全参学习率会让 LoRA 欠拟合），然后并排报四项结果：峰值训练显存、实测有效吞吐、目标任务分数与冻结通用保留切片的回退。

### 5.2 可回退性和显存

可回退性不一样。LoRA 可以卸掉增量，回到底座；同一个底座上可以挂多份增量，各管一个任务。Full FT 要靠 checkpoint。

显存也不一样：LoRA 不需要给底座的权重存梯度和优化器状态，第二篇图 1 里常驻的三份东西只剩一份。但前向和反向的激活仍然要算，长上下文下的激活和 logits 仍然可能先于参数把卡打满，那是并行那篇文章和 512K 那篇的账，不在这里重算。

### 5.3 遗忘

SFT 数据过窄时，通用能力会掉。检查用第一篇冻结评测集里的通用切片。第三篇领域续训一节的两个数在这里同样适用：续训后减去续训前的 backward transfer，以及在同一批通用 token 上相对 SFT 起点的 KL。掉多少再决定要不要把通用对话加回混合，而不是等榜单出来再猜。

LoRA 在这件事上不是免费的保险，也不是没有作用。[Biderman 等](https://arxiv.org/abs/2405.09673) 在代码和数学两个领域比过：LoRA 在目标领域学到的通常比全参微调少，在原有任务上忘掉的也更少；全参微调学到的权重改变量，秩比常用的 LoRA 配置高一到两个数量级。学得少和忘得少是同一个约束的两面。用 LoRA 换来的遗忘缓解，要和它在目标任务上少学的那部分一起算。

![Full FT 与 LoRA：梯度同样来自 T，差别在写回哪片参数](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20261110-3.png)

*图 6：实线是模型交付与评测流程，虚线是来自损失集合 $$\mathcal{T}$$ 的反传梯度以及通用能力下滑时的配比回流。可训练与冻结写在节点文字里；LoRA 只把写回范围收窄到旁路低秩增量，不能省略右侧冻结通用切片上的 backward transfer 与 KL 检查。*

---

## 六、排查：loss 正常，模型不对

SFT 的故障很少表现为 loss 异常。下面这张表把前面几节的机制倒过来读，按上线后看到的现象查。它是检查顺序，不是某份报告的结论。

| 现象 | 先看的信号 | 对照 | 只动这一个旋钮 |
|---|---|---|---|
| 回答停不下来 | 终止符位置的 label 是不是 `-100` | 4.5 节第一条断言；推理侧的停止符配置 | mask，或模板里 assistant span 的范围 |
| 答完替用户提问 | user 的 span 有没有进 loss | 解码出的可训片段里是否有 user 文字 | mask 策略 |
| 训练指标好，部署后变差 | 训练和推理渲染出的 token 是否逐位相等 | 4.5 节第三条断言；开头的起始标记个数 | 统一模板入口 |
| 开场白千篇一律 | 训练集回答开头的高频 n-gram | 留出集 loss 是否在第二个 epoch 起点出现台阶 | 数据去同质；减少 epoch |
| 单轮好，多轮崩 | 多轮样本的占比；数据是不是前缀展开 | 1.3 节的两种组合 | `mask_history` 与数据形态对齐 |
| 换了 mask 之后训练不稳 | 每步有效 token 数的分布 | 同一批数据按两种分母各算一次 loss | 归一口径，然后再看学习率 |
| 新加的标记输出混乱 | 新增 embedding 行的范数；它们是否可训练 | 用均值初始化重跑一小段 | 初始化；可训练参数列表 |
| 通用能力下滑 | 通用切片上的 backward transfer 和 KL | SFT 起点的 checkpoint | 混合里加回通用数据 |

第四行里的台阶值得解释一句。训练 loss 在每个 epoch 开头突然下降一截，说明模型在第二次见到同一条样本时认出了它。这本身不是错误，但台阶很大、留出集 loss 同时上升时，模型是在背样本。同质的合成数据最容易出现这种情况，3.3 节的口头禅清洗管的就是它的来源。

---

## 七、交出去的是 instruct model

SFT 结束时，模型会按模板回答，还没有经过偏好优化。上线或进入下一环之前，先过这几道检查：阶段边界只看哪些位置进入损失集合 $$\mathcal{T}$$，模板特殊 token 进不进损失、分母 $$\lvert\mathcal{T}\rvert$$ 怎么汇总必须和 mask 一起写进配置并配单测；样本缺了 role、loss mask 或生成 lineage 就不能进训练；Full FT 与 LoRA 只改参数更新范围，不替你补通用切片上的 backward transfer 与 KL 审计。

偏好优化需要的是同一套模板下的 chosen 与 rejected，或者好/坏标签，以及产生它们时的 policy 版本。

---

## 参考资料

- [Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)（SFT 对 target token 的交叉熵、rejection sampling、数据清洗与修剪、学习率与 step）
- [Tulu 3](https://arxiv.org/abs/2411.15124)（公开 SFT 混合与超参；rejection sampling 未进入最终配方）
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（150 万条指令数据、两个 epoch、packing 与 sample masking）
- [Zhou et al., LIMA](https://arxiv.org/abs/2305.11206)
- [Ge et al., Persona Hub](https://arxiv.org/abs/2406.20094)（按 persona 合成数据）
- [Hewitt, Initializing New Word Embeddings for Pretrained Language Models](https://nlp.stanford.edu/~johnhew/vocab-expansion.html)
- [Hu et al., LoRA](https://arxiv.org/abs/2106.09685)
- [Dettmers et al., QLoRA](https://arxiv.org/abs/2305.14314)（增量加到所有线性层）
- [Biderman et al., LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)
- TRL `DataCollatorForLanguageModeling`；LLaMA-Factory `SupervisedDatasetProcessor`（`train_on_prompt` / `mask_history`）
