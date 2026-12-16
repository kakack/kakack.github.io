---
layout: post
tags: [LLM, NLP, Training]
title: 大模型是怎么炼成的（一）：训练全景与开训准备
date: 2026-8-13
author: Kyrie Chen
comments: true
toc: true
pinned: false
---

之前写 [FlashAttention](/Inside-FlashAttention/) 和[分布式并行](/What-Each-Parallelism-Actually-Shards/) 的时候，我都是从一个已经在跑的训练任务讲起的。模型有多大，序列有多长，每张卡分到多少数据，这些都已经定好了。

有一件事一直没怎么写过。假如从头训练一个大模型，第一批送进显存的 token 是从哪儿来的？一个起初学着续写网页和代码的模型，后来又是怎么学会跟人对话、解数学题，甚至自己改代码、跑测试的？

这就是我想写《大模型是怎么炼成的》这个系列的缘由。以前聊到训练流程，画三个框，预训练、指令微调、强化学习，大致也就说清楚了。现在去读各家的技术报告，有的模型在预训练期间就读了大量解题过程，有的做完强化学习，又把自己写的答案挑出来做了一轮监督微调。光看这三个框，很难解释为什么要绕这么一圈。

<!-- more -->

## 一、从网页到能回答问题的模型

![现代大模型训练生命周期总地图](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-1.png)

*图 1：沿着实线看一份数据怎样变成模型，沿着反馈线看一次失败会把人带回哪一步。后训练的几条支路可以组合，也可以跳过。*

举个很小的例子。一本设备手册里有张单位换算表，其中一行是 `1 bar = 100 kPa`。将来有人问模型，设备的压力表上写着 2.5 bar，换成 kPa 是多少？

我们希望模型直接回一句“250 kPa”。可原始网页上既没有这个问题，也没有这句回答。模型读过的是表格，要学会查表、换算，再按人的要求回答，中间还有相当长的一段路。

有时连读到表格这一步都没做到。比如抽取网页正文时把表头当成导航栏丢掉了，接着清洗程序又把短小、没有句号的几行数字删掉。最后送去训练的文本语法很通顺。

> 常见单位的换算关系见下表。

[《Beyond a Single Extractor》](https://arxiv.org/pdf/2602.19548) 比较过不同的网页正文抽取器。换一个抽取器，常规语言理解任务上的成绩很接近，表格问答 WikiTQ 却能差 **10.3 个百分点**。只看语言模型的训练 loss，很难发现那张表已经没了。

## 二、同一道换算题，在训练的不同阶段长什么样

下表也是这个系列的目录。实际训练时可以在同一个阶段做几件事，也可能反复用到同一种方法。

<div style="overflow-x:auto" markdown="1">

| 篇目 | 拿这张表做什么 | 要留下什么 |
|---|---|---|
| [二 · 预训练](/LLM-Training-Pipeline-Part2-Pretrain/) | 从原文预测下一个 token | 文档边界、分词版本、实际采样顺序 |
| [三 · Mid-training](/LLM-Training-Pipeline-Part3-Midtraining/) | 增加技术手册，拉长能读的上下文 | 来源、质量、长度、重复次数 |
| [四 · SFT](/LLM-Training-Pipeline-Part4-SFT/) | 把手册改成一问一答 | 消息角色、模板、监督位置 |
| [五 · 偏好对齐](/LLM-Training-Pipeline-Part5-Preference/) | 两个答案都对，用户更喜欢哪种说明 | 相同前缀、成对回答、偏好依据 |
| [六 · 推理 RL](/LLM-Training-Pipeline-Part6-RLVR/) | 选对数值和单位，交给程序判分 | 参考答案、容差、判题器版本 |
| [七 · Agentic 训练](/LLM-Training-Pipeline-Part7-Agentic/) | 查手册、调用计算器、交付结果 | 工具定义、环境快照、轨迹与执行结果 |
| [八 · 蒸馏与评估](/LLM-Training-Pipeline-Part8-Distill-Eval/) | 把解法教给另一个模型，限时作答 | 教师版本、采样配置、独立盲测题 |

</div>

### 2.1 手册里的原文

预训练时，一段原文就能出许多道题。读到 $$x_{\lt t}$$，让模型预测 $$x_t$$，用负对数似然衡量它猜得准不准。同一个换算关系，写成紧凑的 Markdown 表格和写成带样式的 HTML，训练要用掉的 token 数可能差很多。[Chinchilla](https://arxiv.org/abs/2203.15556) 讨论了算力怎样分给参数和数据。做数据的人还得想，同样多的 token 能装下多少有用的内容。

基础模型读完了大批通用网页，我们还可以挑出一部分材料，让它在最后一段训练里多读几遍。[Qwen3 §3.2](https://arxiv.org/pdf/2505.09388#page=4) 就把第二阶段约 5T token 的配方向数学、代码和合成数据倾斜。要是想让模型学会跨章节查表，还得找回那些被切成 4K 小段的技术手册，按页序拼回去。

### 2.2 把手册改成一道问答题

手册里写的是“1 bar = 100 kPa”。要教模型按用户的要求回答，训练样本就可以写成这样。

> 用户：2.5 bar 等于多少 kPa？只要结果。
>
> 助手：250 kPa

做监督微调时，可以把用户的问题当成上下文，只让模型学着写出回复和结束符。要是只存拼好的字符串，等换一套对话模板，再想分清哪些字该模型自己写，就麻烦了。

换个问法，“教我怎么把 bar 换成 kPa”，光写一个数就显得太省事了。要让模型体会这种差别，可以给同一个问题配一长一短两份回答，标出人更喜欢哪一份，用来训练奖励模型或者直接做 [DPO](https://arxiv.org/abs/2305.18290)。两份答案可以一个字都不改，换个问法，次序就倒过来了。

至于换算本身对不对，写个程序就能检查。假如题目允许用任意压力单位作答，“250 kPa”和“250,000 Pa”都应该过，只找数字 250 却可能放过“250 Pa”。用 [GRPO](https://arxiv.org/abs/2402.03300) 训练时，同一道题的多份解答要放在一起比较，错判其中一份，其他几份分到的训练信号也会变。

### 2.3 换成一本没读过的手册

假如用户要查的是某台设备允许的最大压力，模型得先找对手册和型号，再把表里的数换成用户指定的单位。找错了型号，和检索服务超时，是两种完全不同的失败。要分得清，得把当时能用哪些工具、实际传了什么参数、看到了什么结果都记下来。

一个大模型已经会查手册了，我们还可以把它找到答案的过程拿去教小模型。这就是蒸馏。学生照着读一遍完整解答，和自己查错了型号以后请老师指点下一步，能学到的东西不太一样。最后还得合上这本手册，换一份没在训练里出现过的资料，看它能不能自己查到。

---

## 三、把原文和筛选结果分开存

### 3.1 删掉的网页，以后还用得上吗

[DeepSeek-V3 表 1](https://arxiv.org/pdf/2412.19437#page=5) 把正式训练用掉的 278.8 万 H800 卡时分成了三部分。预训练用了 266.4 万，上下文扩展 11.9 万，后训练 0.5 万，前期探索另算。假如预训练结束才发现一大类网页都没抽对，重新处理这些网页倒还容易，已经花掉的预训练预算很难再来一次。

如果目标是拿有限的训练预算提升阅读理解，教育价值分高的文章很有吸引力。要训练一个查手册的模型，只有表格和几行注释的页面也很值钱。先把低分网页物理删除，以后想改主意，就得再抓一遍。

我会把源文件、解析出的文本和筛选结果分别存。来源限制决定哪些数据有资格进训练池。文本质量、领域和长度决定有资格的文档各取多少。实验比较时再分三项看，留出集损失、目标任务表现和每得到一个可用 token 花了多少钱。

### 3.2 几套公开数据集保留了哪些信息

<div style="overflow-x:auto" markdown="1">

| 路线 | 代表工作 | 留下的关键方法 |
|---|---|---|
| 规则清洗与语言建模 | [C4/T5](https://arxiv.org/abs/1910.10683)、[CCNet](https://arxiv.org/abs/1911.00359)、[Gopher/MassiveText](https://arxiv.org/abs/2112.11446) | 语言识别、Wikipedia-like perplexity、长度/符号/重复规则 |
| 大规模多源开放语料 | [The Pile](https://arxiv.org/abs/2101.00027)、[ROOTS](https://arxiv.org/abs/2303.03915)、[Dolma](https://arxiv.org/abs/2402.00159) | 来源配比、文档化、治理、分层消融 |
| Web 精炼与去重 | [RefinedWeb](https://arxiv.org/abs/2306.01116)、[FineWeb](https://arxiv.org/abs/2406.17557) | WARC 正文抽取、MinHash、按步骤训练代理模型 |
| 竞赛式数据选择 | [DataComp-LM/DCLM](https://arxiv.org/abs/2406.11794) | 固定原始池、算力与 53 项评估，比较可复现的 curation 配方 |
| 学习式质量评分 | [Ask-LLM](https://arxiv.org/abs/2402.09668)、[QuRating](https://arxiv.org/abs/2402.09739)、FineWeb-Edu、Nemotron-CC | LLM 标注→小分类器蒸馏、多维评分、质量与多样性平衡 |
| 数据选择与配比优化 | [DSIR](https://arxiv.org/abs/2302.03169)、[DoReMi](https://arxiv.org/abs/2305.10429)、[DoGE](https://arxiv.org/abs/2310.15393)、[RegMix](https://arxiv.org/abs/2407.01492) | 分布匹配、group DRO、双层优化、代理模型回归 |
| 合成与改写 | [Phi-1](https://arxiv.org/abs/2306.11644)、[WRAP](https://arxiv.org/abs/2401.16380)、[Cosmopedia](https://huggingface.co/blog/cosmopedia)、[Nemotron-CC](https://arxiv.org/abs/2412.02595) | 教科书合成、源约束改写、任务化重表达 |
| 解析器与数据保真 | [AICC/MinerU-HTML](https://arxiv.org/abs/2511.16397)、[Beyond a Single Extractor](https://arxiv.org/abs/2602.19548) | 保护表格/公式/代码，模型解析器，多抽取器 union |
| 多语言与全生命周期开放 | [FineWeb2](https://arxiv.org/abs/2506.20920)、[Olmo 3](https://arxiv.org/abs/2512.13961) | 语言特定处理、数据谱系、完整 model flow |

</div>

这几类实验有一个共同的前提。要让两套抽取器面对同一批网页，必须能从清洗好的样本找回未经抽取的 HTML。要让两套质量阈值只差一行筛选条件，就得把阈值之前的分数留住。

### 3.3 一份原文怎样变成训练样本

把这些方法组合到同一个生产环境，可以得到下面这张参考 DAG：来源层保留原始事实，处理层产生内容与标签，组装层再根据训练目标作版本化选择。

![预训练数据工程完整生产 DAG](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-2.png)

*图 2：来源层保留原始材料，处理层计算属性，组装层选择要进入训练的版本。右边的记录把三层连在一起。*

先去重还是先打分？如果只差一份完全相同的副本，合并计算可以省一遍打分，但各来源记录仍要留着。两份手册只差一页勘误时，先删掉一份就没机会再比较哪份更完整了。

---

## 四、从网页到训练分片

模型答错了单位换算题，往前查可能有几种结果。手册原文就写错了，抽取器漏了表格，或者表格好好的，这一版训练压根儿没采到那本手册。

下面先把开发评测集和训练文档分开，再看一条文档怎么经过抽取、打分和去重，最后进到某一个 rank 的某一个 batch 里。

### 4.1 先定训练目标，留出用来评测的题

开始下数据之前，先把目标写明白：要覆盖哪些语言和领域，上下文多长，token 预算是多少，许可边界划在哪，拿什么评测集验收。这些没定下来，“高质量”根本没法定义，后面配比优化也很容易把噪声当成信号。

每条文档进库时，我至少会记齐这几项信息：`content_id`、`source_id`、URL 或仓库文件标识、抓取或版本时间、MIME、语言和置信度、许可与权利状态、parser 版本、质量向量、policy flags、重复簇编号，以及父文档和生成谱系（lineage）。原文进不可变的 raw lake，分数和筛选决策单独放进可版本化的 sidecar。这样以后改阈值只用重算选择，不必重新抓取和解析。

落成记录是两条，用 `content_id` 连起来。取值是示意：

```json
{"content_id": "c-7f3a9e", "source_id": "cc-2025-18", "url": "https://example.org/a/17",
 "raw_uri": "raw/cc-2025-18/00412.warc.gz#88213", "canonical_sha256": "9b1c...",
 "crawl_time": "2025-05-02T08:11:00Z", "mime": "text/html", "license_status": "unknown"}
```

```json
{"content_id": "c-7f3a9e", "sidecar_version": "2026-07-14.r3", "parser": "trafilatura@1.12",
 "lang": {"id": "en", "conf": 0.97},
 "quality": {"readability": 0.81, "educational": 2.6, "spam": 0.03},
 "rules": {"reason_codes": [], "repeat_line_ratio": 0.02},
 "dedup": {"cluster_id": "m-55120", "is_representative": true},
 "decontam": {"eval_set": "holdout-v5", "hits": 0, "run": "2026-07-10"},
 "policy": {"pii_masked": 2, "tombstone": false}}
```

原始记录按采集版本存下来，处理结果每次重跑生成一个新版本。注意这里的 `license_status` 还没确认：就算分数够高、也没有撞上评测集，仍要按项目的准入策略单独做授权核验。

把原文和决策分开存，有三个马上能落袋的好处。

第一，改阈值不动原文。想把教育价值门槛从 3 降到 2.5，只在 sidecar 上重新筛一遍视图，不用重新抓取，不用重新解析，也不用重跑分类器。

第二，决策可以回放。训练用了哪一版 sidecar，manifest 里记清楚版本号。几个月后有人问「这篇文档当时凭什么留下来」，答案就在那一版 sidecar 里，不用去翻已经改过三轮的清洗脚本。

第三，删除能顺着谱系传下去。收到退出或删除请求，把 `tombstone` 设成真。下次从 sidecar 生成训练视图时，这条原文、拿它当 `parent_id` 合成的样本、它所在重复簇的代表选择，都会跟着一起重算。原文按合规政策处理，传播靠 `content_id` 和 lineage，不靠在十几个脚本里各自维护黑名单。

![不可变的 raw lake 与可版本化的 sidecar](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-7.png)

*图 3：原文写一次，决策写在多版本的 sidecar 里，两边用 `content_id` 相连。实线是主流程，虚线表示反馈：改阈值只重算选择视图；删除请求沿 lineage 传到下游，在下一次生成视图时生效。*

评测集也要在动手筛数据之前就冻结、定版本，而且必须拆成两套：开发评测集（frozen dev eval）和最终盲测（holdout blind test）。

后面用来选过滤阈值、配比和退火方案的「冻结评测集」，指的都是开发评测集。冻结版本能让多轮实验放进同一把尺子比较，但**挡不住反复择优带来的开发集过拟合**。最终盲测则要按来源、时间或题族单独留出来，至少覆盖通用能力、目标领域、语言、长尾、安全、记忆与隐私以及人工抽样；按来源、时间和重复簇切分 holdout，防止同一模板或转载文章横跨训练与验证。最终盲测看了一次分之后，这一轮发布就不要再拿它继续调参或背书。

### 4.2 记录数据来源和使用许可

<div style="overflow-x:auto" markdown="1">

| 来源 | 优势 | 特有处理 | 主要风险 |
|---|---|---|---|
| Common Crawl WARC | 规模和覆盖最大，保留 HTML | 正文抽取、模板与 spam、快照版本 | 网页可访问不等于拥有训练权；条款、司法辖区与退出要求 |
| Curated web/百科/问答 | 信号密度高 | 保留 revision、作者与许可 | 过采样导致风格单一、benchmark 重叠 |
| 代码与 Software Heritage | 代码、历史和许可元数据丰富 | repo 级解析、生成/vendor 文件、secret 扫描 | 许可兼容、凭据、训练/评测仓库泄漏 |
| PDF/论文/专利 | STEM 与长文价值高 | OCR、版面、公式/表格、引用顺序 | OCR 噪声、版权、脚注与双栏错序 |
| 书籍/新闻/授权数据 | 长篇连贯性和编辑质量 | 格式专用解析、版本管理 | 权利与地域限制 |
| 人工/合作伙伴数据 | 可控且目标明确 | consent、用途限制、审计 | 规模小、成本高、敏感信息 |

</div>

[Common Crawl](https://commoncrawl.org/overview) 提供三种格式：原始响应 WARC、元数据 WAT 和预抽文本 WET。FineWeb 的受控实验发现，在它的设置下，从 WARC 用 trafilatura 重新抽取比直接拿 WET 更好。这不代表 WET 一定不能用，而是说怎么抽正文，得拿自己的目标内容和训练实验说话。

同一段文字经常同时出现在原站和转载站。两条来源的许可、用途限制和退出状态都要分别登记，别让一次内容去重把这些差异抹平了。[Common Crawl 使用条款](https://commoncrawl.org/terms-of-use)也明说，归档里的内容仍可能受原站条款约束。真的收到退出请求，得靠稳定的 `content_id` 一路追到派生文本和已经打好的分片。

### 4.3 完整性检查与文本规范化

这一层不起眼，却直接决定后面的哈希、长度阈值和 tokenizer 统计稳不稳定。

进管线前先查基本功：压缩包、checksum、HTTP 状态、MIME 和编码有没有坏，损坏或截断的文档先隔离出去。接着解开 HTML entity，清掉不可见控制符和异常 NUL，把换行和空白统一起来。

Unicode 规范化一般选 NFC，别随手开 NFKC——NFKC 会把不少数学符号、全角字符和部分语言里的细微差异直接折叠掉。规范化后的文本（canonical text）拿去做哈希和规则判断，原文（raw text）照旧留着，方便以后审计和重抽。URL 也是一样，归一化 host 大小写、默认端口、fragment 和追踪参数，但原 URL 保留不动。至于代码、Markdown、LaTeX、表格和缩进，各自有自己的格式规矩，千万别拿清洗网页纯文本的规则一刀切。

每一步跑完都要写 manifest：输入输出版本、代码与容器版本、配置哈希、随机种子，以及文档数、字节数、token 数、每种 `reason_code` 的保留率和分布漂移。每个处理阶段尽量做到幂等、可分片、断点可恢复。

### 4.4 从 HTML、PDF 和代码里抽取正文

先看 HTML。换一个正文抽取器，哪怕后面的清洗规则一行不改，最后留下来的网页也可能换了一大批。

<div style="overflow-x:auto" markdown="1">

| 方案 | 优点 | 缺点 | 适合场景 |
|---|---|---|---|
| WET | 无需自行解析、启动快 | boilerplate 与结构保真不可控 | 原型或计算极受限 |
| trafilatura | 正文精度高、FineWeb 验证充分 | 偏保守，可能丢列表/代码/表格 | 通用网页高精度路线 |
| jusText | 较高召回、规则透明 | 需要后续更强过滤 | token 数量受限的长周期训练 |
| resiliparse | 快、资源效率高 | 仍是通用启发式抽取 | DCLM 式大规模处理 |
| 多抽取器 union/路由 | 增加覆盖，结构页面可择优 | 去重、质量归因与成本更复杂 | 内容异质、强调 code/table 的管线 |
| 模型解析器 | 能识别语义块并转 Markdown | GPU/推理成本、模型偏差 | 高价值 STEM 或结构化页面 |

</div>

看几组一手数字就有体感了。[Nemotron-CC 表 1](https://arxiv.org/pdf/2412.02595#page=3) 里，换成 jusText 并去掉启发式后过滤，相比带过滤的 trafilatura，被分类器判为高质量的 token 多了约 57.4%；这里同时动了两项，只换抽取器、保留过滤对应的是 28.6%。[多抽取器实验](https://arxiv.org/pdf/2602.19548#page=5)把不同抽取结果中通过过滤的网页取并集，并放宽部分过滤阈值，token 产量比 DCLM-Baseline 最多多出 71%，再跑完模糊去重后最多还多出 58%。[AICC](https://arxiv.org/abs/2511.16397) 则干脆拿一个 0.6B 模型做 HTML 序列标注并恢复成 Markdown，在约 62B token 的对照里，平均分比 trafilatura 版本高了 1.08 个百分点。

PDF 是另一套活。先分清是数字原生 PDF（born-digital）还是扫描件，能走版面感知文本解析的就不走 OCR，失败了再兜底。双栏阅读顺序、标题层级、公式、表格和参考文献要尽量恢复，页码和 bounding box 最好留下来，方便回头查错。

代码则要按仓库管，不要拆成一堆孤立文件。先认清语言和依赖，把 vendor、minified、自动生成、二进制和数据文件滤掉，扫一遍泄露的密钥，最后按 repository 或 commit 切分和去重。[The Stack v2](https://arxiv.org/abs/2402.19173) 基于 Software Heritage 的持久标识和仓库附属信息，是这条路线很实用的参考。

### 4.5 语言、领域与文档类型识别

跑语言识别，fastText 的 `lid.176` 够快，适合放在第一层扫全量；CLD3 和 pycld2 可以当成独立交叉信号；如果要照顾长尾多语言，[GlotLID](https://arxiv.org/abs/2310.16248) 覆盖了 1,665 种语言。不过 [CommonLID](https://arxiv.org/abs/2601.18026) 提了个醒：在干净基准上测出来的语言识别准确率，往往会高估真实网页上的表现。

很多在英文网页上调顺手的设置，换个站点就容易翻车。我会把文档级和段落级合起来判，免得一篇中文文章里贴了几段代码、引文或公式，就被整篇判成英文。阈值按语言分别校准，不用全局一刀切；拿不准的低置信文档先路由到 mixed 或 unknown 池，不要当场删掉。等语言定下来，再挂对应语言的停用词、标点、字符比例和质量模型；同时顺手打上领域和文档类型标签（论坛、论文、教程、商品页、代码文档），后面定规则和做配比都会用到。

[FineWeb 英文管线](https://arxiv.org/pdf/2406.17557#page=4)把 fastText 阈值设在 0.65。碰到公式密集、短文本和语码混杂（code-switching）的页面，我会单独抽样画混淆矩阵，再拍板每种语言的阈值。

### 4.6 怎样过滤明显的噪声，又不误删短句和表格

规则层的任务其实很单纯：花极低的 CPU 成本把一眼假的垃圾先拦在外面，省得后面烧 GPU 给它们打分。常见信号大致分几类：URL 和域名策略（成人、恶意、内容农场），文档、行和词的长度边界，字母、数字、符号、emoji、异常 Unicode 和停用词比例，句末标点、平均词长、超长词和列表省略号比例，重复行、重复段、高频 n-gram 覆盖率和模板密度，以及 lorem ipsum、cookie 横幅、SEO 堆词和机器乱码；代码和数学还要加可解析性、注释比例、测试文档和 minified 检测。

C4、Gopher/MassiveText 和 Dolma 都开源了很成熟的规则集，但千万别原封不动照抄。[C4 的后续审计](https://arxiv.org/abs/2104.08758)发现，词表黑名单会不成比例地删掉和少数群体相关的正常文本；英文的句末标点规则一搬到中文、代码或者单位换算表上，更是成片误杀。所以每条规则我都要求输出 `reason_code` 和原始数值，按语言、来源、时间和领域分层看保留率，再去人工翻边界样本。

FineWeb 就没有照搬 C4 的句末标点规则——那一条单拎出来就能删掉约 30% token。他们改用按分布差异挑出来的三条规则，具体各删了多少见第五节。把启发式规则定位成高精度拦截和特征提取器，别指望它替你判断整篇文章值不值得学。

### 4.7 学习式质量评分：先定义 rubric，再选模型

![质量过滤的成本级联](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-3.png)

*图 4：质量过滤应按单位成本级联。越靠下语义能力越强、单文档成本越高，只让少量困难样本进入昂贵阶段。*

<div style="overflow-x:auto" markdown="1">

| 路线 | 优点 | 局限 | 典型用途 |
|---|---|---|---|
| KenLM/perplexity | 极便宜、无 GPU | 倾向「像参考语料」，不等于事实或教育价值 | CCNet 式 Wikipedia-likeness |
| fastText/线性模型 | 吞吐高、易解释和部署 | 依赖浅层词汇/风格特征，容易学到捷径 | DCLM 全量筛选 |
| 小型 encoder 分类/回归 | 能理解上下文，质量更细 | GPU 成本与长度截断 | FineWeb-Edu 式 teacher→student |
| 多分类器集成 | 提高覆盖，减少单一品味 | 校准和冲突处理更复杂 | Nemotron-CC 分桶 |
| LLM 直接评分/成对比较 | rubric 灵活，可解释 | 贵、位置/长度/模型偏差 | 标注种子、灰区复核 |

</div>

DCLM 有个很说明问题的结果：拿 OpenHermes 2.5 和高分 ELI5 这类指令式文本当正例、随机网页当负例去训 fastText，在它的评测目标上明显好过传统的「像不像 Wikipedia」正例。FineWeb-Edu 走的是另一条路：先让大模型 teacher 按 0～5 的教育价值 rubric 标出一批种子，再训一个便宜的小分类器去扫全量；具体标了多少条、花了多少卡时、留下多少 token，第五节会展开。

[QuRating](https://arxiv.org/abs/2402.09739) 把写作质量、专业知识、事实信息和教育价值拆成四个维度，用 LLM 成对比较训出 QuRater，给 260B 语料打了分。它给出的启发是，质量和多样性得一起看，按连续分数软采样有时比一刀切的硬阈值更好。

落到工程上，我会按成本做成级联：规则 → fastText 或 perplexity → 小型 encoder，最贵的 LLM 只拿来抽检和复核边界灰区。另外尽量存 `quality_vector` 而不是一个总分，比如 `{readability, educational, factual_density, style, spam, toxicity, domain}`；分数画一下 reliability diagram 做校准，顺便查查分类器有没有偏袒某类语言、长度或来源。

### 4.8 去重：按粒度分层，先建簇再选代表

![分层去重与代表样本选择](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-4.png)

*图 5：同一簇里改选许可更清楚的版本，只需重选代表并调整采样。要是改了判重的相似度阈值，还得重新判断哪些文档应该连边，再更新簇。降低阈值时，原来没保留的候选也可能需要重新召回。*

<div style="overflow-x:auto" markdown="1">

| 层级 | 方案 | 优点 | 缺点/风险 |
|---|---|---|---|
| URL/版本 | canonical URL、版本和 redirect | 最便宜，保留时间关系 | 不同 URL 转载检测不到 |
| 精确文档 | canonical text hash | 快、确定、适合前置 | 轻微编辑即可绕过 |
| 段落/行 | hash 或 Bloom filter | 清模板与重复段落 | 误删免责声明、引用与必要上下文 |
| 模糊文档 | MinHash + LSH | 可扩展、公开管线中最常见 | 阈值/分片敏感，只看词面集合 |
| 精确子串 | suffix array 等 | 找跨文档长片段 | 全局内存/IO 成本高 |
| 语义重复 | embedding + ANN/聚类 | 能找改写近义样本 | 成本高、易损多样性，边界难解释 |

</div>

MinHash 把一篇文档拆成一组去重后的连续 n-gram。两篇文档的交集大小除以并集大小，得到 Jaccard 相似度 $$s$$。在独立随机排列的理想化假设下，一次最小哈希相同的概率是 $$s$$。把签名切成 $$b$$ 个 band，每个 band 有 $$r$$ 行。只要某个 band 的所有行都相同，就把这两篇列为候选。

$$
P(\text{candidate}) = 1 - (1-s^r)^b
$$

取 $$b=14,r=8$$，相似度 0.86 的两篇成为候选的概率约为 99.31%，相似度 0.5 时也有 5.33%。所以候选进来后可以再算一次实际相似度。假如 A 和 B、B 和 C 分别过线，按连通分量建簇还可能把并不相像的 A 和 C 并在一起，选代表时值得再看一遍簇内差异。

把文章的段落顺序整个倒过来，能躲开 MinHash 吗？假设有 10 段，每段 100 个 token，所有 token 互不相同，直接拼接后有 996 个连续的 5-gram。倒序排列这 10 段，段内的 960 个 5-gram 原封不动，只有跨段的 36 个换了。两篇的 Jaccard 仍有 $$960/(996+996-960)\approx 0.9302$$，按上面的参数，进入候选集的概率约为 99.999%。反过来，逐句换词即使保留了段落顺序，也可能让大量 5-gram 消失。

FineWeb 用的是 5-gram、112 个哈希、14×8 band，但最后选了每个 crawl snapshot 内部独立去重。它做过全局按时间去重的对照，结果只剩下约 4T token，而且早期 crawl 留下来的残余质量更差。这说明选谁当代表、保留哪个时间段的数据，都会反过来影响训练效果，并不是「全局去得越彻底越好」。换到长周期训练，缺的是独立 token，所以 Nemotron-CC 会把精确去重、全局 MinHash 和子串去重叠起来用。两者目标本来就不同，谈不上谁推翻了谁。

[Lee et al.](https://arxiv.org/abs/2107.06499) 早就证实过，训练数据重复会加重逐字记忆，去重能明显减少模型背出训练片段。[SemDeDup](https://arxiv.org/abs/2303.09540) 和 [D4](https://arxiv.org/abs/2308.12284) 则往 embedding 空间里看语义冗余和多样性，不过这类方法贵不少，也容易把少数派观点误伤成冗余。

所以写去重管线时，别一撞上重复就顺手「留第一篇、扔后面的」。先把 `cluster_id` 写进 sidecar，再综合质量、许可、来源可信度、结构完整度、时间和长度去选代表；必要时甚至留几个版本、靠采样权重调节。Bloom filter 适合流式判重，但有假阳性、没法直接还原重复簇，结果还跟着输入顺序走。最后切记一点：所有去重都要在 train/eval split 之前共享 cluster 信息，免得同一个重复簇一半进了训练集、一半进了验证集。

把最常用的三类去重按工程选型放成一张小表，决定上线哪一层时直接对照：

<div style="overflow-x:auto" markdown="1">

| 去重方案 | 漏掉什么 | 会误删什么 | 索引与复核成本 |
|---|---|---|---|
| 精确文档哈希（canonical SHA-256） | 改一个导航栏日期、多一行页脚或轻微改写就会漏掉 | 几乎不误删，但无法处理合法镜像里含额外注释的近重复 | 极低；单机或分布式哈希表即可完成，人工复核成本最低 |
| MinHash + LSH 候选加复核 | 翻译、大幅改写会破坏局部词序，阈值过高也容易漏掉近重复 | 表格/代码模板相近但正文不同的页面容易被误合并进同一簇 | 中等；需要维护 band 倒排索引与聚类图，且必须对簇边界抽样复核 |
| 段落/行级去重（哈希或 Bloom） | 段落被拆开、合并或改了字，整段哈希就对不上 | 误删跨文档反复出现的合法定义、公式前提、表头单位与免责声明 | 中高；段落数量远高于文档数，且删行会破坏上下文连贯性，需要抽检长文断裂 |

</div>

### 4.9 隐私、安全、毒性与权利是四个不同问题

这四件事经常被打包塞进同一个「安全过滤」步骤里，可它们的边界其实完全不一样。

隐私信息可以先用规则扫出邮箱、电话和密钥模式，再结合上下文分清楚：哪些是公开署名和论文引文，哪些是私人联系方式或者拼起来能定位到个人的信息。代码仓还要额外扫历史提交里漏过的凭据。记录处理原因时，尽量只写类别和偏移位置，别在调试日志里把原值再复制一遍。

安全和毒性也别和「低质量」混为一谈。毒性分类器面对方言、身份讨论、医学和法律文本时，常常带着系统性偏差。稳妥的做法是把 explicit content、hate、harassment、self-harm、malware 这些标签拆开记录，按模型用途和训练阶段各自定阈值，同时保留一份审过的安全知识池——如果模型从来没见过风险内容，上线后反而认不出风险。

权利与来源策略管的是许可、用途限制、退出和删除，隐私策略管的是个人可识别性和可提取风险，两者有交集但谁也替不了谁。没过策略检查的样本直接进隔离区、打上 tombstone，绝不让它继续流进合成管线和缓存。Carlini 等关于训练数据提取的研究（[2021](https://arxiv.org/abs/2012.07805)、[2022](https://arxiv.org/abs/2202.07646)）也说明，重复和异常序列会成倍放大记忆风险，过滤、去重、访问控制和训练后红队得一起配合。

### 4.10 怎样发现训练集里混进了评测题

去污染没有放之四海皆准的 n-gram 长度。[GPT-3](https://arxiv.org/abs/2005.14165) 在训练集过滤时用 13-gram，事后分析非合成任务时按数据集在 8～13 gram 之间选，少数合成任务还设了更短的 $$N$$；Llama 3 的分析则用 8-gram。分词器、语言和文档长度一变，阈值就得跟着调。[PALOMA](https://arxiv.org/abs/2312.10523) 用段落级匹配加 Bloom filter，对短段落另作处理；[污染综述](https://arxiv.org/abs/2406.04244)把精确、词面和语义检测各自的盲点盘得很细。

真做起来，我习惯按从严到宽分层扫：先拿标准化文本、题干、答案和 few-shot 示例做 exact hash；再用 token 或 character n-gram 配 Bloom 或倒排索引抓长重叠；接着用 BM25 找局部复制，用 embedding 抓翻译和改写候选；数学题重点看题干、答案和解题模板，代码重点看仓库、测试和 AST 或标识符。扫出来的相似候选交给人工抽审，把 overlap 类型和阈值记下来。最容易忘的是时机——每次新接来源，或者跑完翻译、合成、改写，都要重扫一遍，不能拖到开训前只做一次。

查出可疑重叠先放进隔离区，别二话不说直接删。常见定义和公共函数签名本来就容易撞车，人工抽查时最好把匹配段落的前后文一起打出来看。如果还想防得更实，可以把新发布的题目单列一组，和[第八篇的时间切片](/LLM-Training-Pipeline-Part8-Distill-Eval/)对着看。

### 4.11 合成、改写、翻译与结构化增强

合成数据至少有五种常见写法：

<div style="overflow-x:auto" markdown="1">

| 类型 | 做法 | 优势 | 风险 |
|---|---|---|---|
| 从零生成 | 给主题、受众和体裁，生成教材/练习 | 可精准补能力与难度 | 幻觉、覆盖受 teacher 知识限制 |
| 源约束改写 | 给原文，清洗或改成百科/问答/教程 | 保留知识广度、改善形式 | teacher 风格同质化、事实漂移 |
| 信息抽取/任务化 | 从文档生成 QA、摘要、知识列表、证明 | 同一知识产生多种监督结构 | 重复放大、答案泄漏 |
| 翻译/跨语言迁移 | 高资源语言到低资源语言 | 补长尾语言与平行信号 | 翻译腔、文化替代、名称错误 |
| 蒸馏轨迹 | teacher 生成推理/代码/工具轨迹 | 传递任务策略 | 错误链条、不可验证步骤、teacher imprint |

</div>

说到合成数据，Phi-1 常被误传成「全靠合成」，其实它组合了约 6B 筛出来的代码相关文本和约 1B 合成教材与练习题。[Cosmopedia](https://huggingface.co/blog/cosmopedia) 公开版有超过 3,000 万份文件、约 25B token，由 Mixtral-8x7B 生成，官方也坦承里面少不了幻觉。[WRAP](https://arxiv.org/abs/2401.16380) 换着风格改写 C4，在自己的设置下报告了约 3× 的学习效率提升。Nemotron-CC 的 6.3T token 里约有 1.9T 是合成出来的：低质量网页拿去写成 Wikipedia 风格，高质量网页再抽成 QA 和知识列表，从不同角度多看几遍。

合成数据进库，谱系一点不能省。每条样本都记清楚 `parent_id`、teacher 版本和 checkpoint、prompt 模板、采样参数、随机种子和 verifier 结果。有原文对照的，查一下事实蕴含和实体数字有没有写偏；代码跑测试，数学验最终答案。验完之后，再把 PII、安全、去污染、精确和语义去重重新过一遍。我还会抽样读原文，专抓模板泄漏、千篇一律的开场白、长度分布畸形和 teacher 的口头禅。真实数据配合成数据往往比封闭自产自销稳得多，别让下一代模型只盯着上一代模型的输出学。

### 4.12 数据选择、配比、课程与重复

[Llama 3 §3.1.2](https://arxiv.org/pdf/2407.21783#page=6) 给过一个大致配比：通用知识、数学与推理、代码和多语言大约各占 50%、25%、17% 和 8%。假如你也想让代码占 17%，先拿目标 token 总量乘 0.17，再除以去重后手头真正能用的代码 token 数，商就是平均要重复读几轮。要是某批优质代码仓库已经被合成数据反复引用过，还得顺着谱系把派生样本算回同一笔账里。

<div style="overflow-x:auto" markdown="1">

| 方法 | 信号与优化方式 | 优点 | 局限 |
|---|---|---|---|
| 人工比例/temperature sampling | 来源先验、规模与经验 | 简单稳定、易加入政策约束 | 交互难预测，迁移性弱 |
| DSIR | 让候选 n-gram 分布匹配目标分布 | 便宜、无需训练大模型 | 目标集选择决定偏好 |
| DoReMi | proxy model + group DRO 学 domain 权重 | 可在固定 domain 上自动调权 | 依赖 reference 与 proxy transfer |
| DoGE | 以目标域泛化做双层优化 | 目标明确 | 优化与计算更复杂 |
| RegMix | 多个微型训练实验拟合 mixture→metric 回归 | 可搜索大量组合、成本相对低 | 小模型排序可能翻转 |
| Online mixing/[Skill-It](https://arxiv.org/abs/2307.14430) | 训练中按 loss/skill 动态更新 | 能适应学习进度 | 系统更复杂、可复现性下降 |
| [CLIMB](https://arxiv.org/abs/2504.13161) | embedding 聚类发现隐式 domain 后搜索 | 不要求人工域标签 | 聚类语义和最终能力未必一致 |

</div>

我常用的配比流程分四步：先拿业务目标和合规边界划出可行域；再用 DSIR、DoReMi 或 RegMix 挑出几组候选；在相同架构、token 数、超参和多个随机种子的小模型上筛一遍；最后挑出头两名，放到较大 checkpoint 上做续训复核。之所以多这一步复核，是因为小模型并不总能替大模型拍板——[DataDecide](https://arxiv.org/abs/2504.11393) 在 25 个语料库、多个尺度和种子上测完发现，小模型和连续指标确实能低成本筛掉不少方案，但预测力会随任务和尺度波动，只跑一个 150M 模型就宣称找到了大模型最优配比，风险太大。

多 epoch 重复也是同理，别把它当成「四遍以内等同新数据」的铁律。[Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) 在最高 9B 参数、900B training tokens 的实验范围内看到，固定算力时重复到约 4 个 epoch 对 loss 影响很小，再往后边际收益就掉得明显；后续工作也指出，到底能重复几遍，还得看数据集本身的大小和分布。工程上别只盯全局总 token 数，按来源分别记下 effective epochs、重复簇曝光次数和课程安排，心里才有底。

### 4.13 换一个分词器，配比也跟着换了

[Llama 3 的报告](https://arxiv.org/pdf/2407.21783#page=7)里，换成 128K 词表后，同一批英文样本从平均每个 token 装 3.17 个字符提高到 3.94 个。量的是英文。换成中文手册或 Python 函数，压缩率差多少，可以自己跑。

我用 [tiktoken 0.9.0](https://github.com/openai/tiktoken/blob/0.9.0/tiktoken_ext/openai_public.py) 对三行原样文本做了个小实验。每行独立编码，不加换行和特殊符号。

```python
import tiktoken

encs = [tiktoken.get_encoding(m) for m in ("cl100k_base", "o200k_base")]
texts = ["1 bar = 100 kPa", "一个标准大气压等于多少千帕？",
         "def kpa(bar): return bar * 100"]
for text in texts:
    ids = [enc.encode_ordinary(text) for enc in encs]
    assert all(enc.decode(row) == text for enc, row in zip(encs, ids))
    print(len(text.encode("utf-8")), *(len(row) for row in ids))
```

<div style="overflow-x:auto" markdown="1">

| 原文 | UTF-8 字节 | cl100k_base | o200k_base |
|---|---:|---:|---:|
| 换算式 | 15 | 7 | 7 |
| 中文问题 | 42 | 18 | 12 |
| Python 函数 | 30 | 10 | 10 |

</div>

只看这三行，中文从占全部 token 的 $$18/35$$ 变成 $$12/29$$，少了约十个百分点。原文和采样次数都没动。要是训练任务按 token 分配预算，换词表后还沿用原来的文档采样概率，实际进模型的领域权重就漂了。

反过来，在固定的文本上评估两个分词器训练出的模型，直接比每 token 的 perplexity 也容易误判。我会额外看每字节的编码代价，分母用同一份原始文本的 UTF-8 字节数 $$B$$。

$$
\mathrm{bits/byte}=\frac{-\sum_t\log p(x_t\mid x_{\lt t})}{B\ln 2}.
$$

两边要能无损还原相同字节，覆盖相同的目标内容，统一首尾符号和上下文切法。要是一个分词器把空格折叠了，另一个保留了 Python 缩进，两个模型已经在预测不同的东西。

词表增大要付什么代价？假设隐藏宽度是 4,096，多加 100,000 行，光一份 BF16 嵌入表就多 819,200,000 字节，约 781 MiB。输出头不绑权重还得再存一份。词表投影变宽了，同一段话的注意力和 KV cache 又可能因序列变短而省下来。所以我会按语言、代码、公式和表格分层测每字节的成本，再拿同一批请求测首 token 延迟和吞吐。

自己训 [BPE 或 Unigram](https://arxiv.org/abs/1808.06226) 时，也要把预切分规则、规范化、字节回退和特殊 token 映射一起锁定。拿 `101.325`、连续缩进、罕见汉字和字面量控制串测一遍往返。最后重算每个来源的 token 数、长度分桶和以 token 为单位的污染索引。

### 4.14 断点恢复后，下一批应该读到谁

**先看一条序列内部。** 短文档用 EOS 拼在一起，长文可以保留原始顺序另建长文档池。做滑窗或代码中间填空（FIM）时，记下原文区间和变换种子。否则同一段原文被滑窗重复监督三次，在统计里还是一篇文档。

DeepSeek-V3 在[预训练时允许跨样本注意力（§4.1）](https://arxiv.org/pdf/2412.19437#page=22)，到了 [SFT 再把同一序列里的样本隔开（§5.1）](https://arxiv.org/pdf/2412.19437#page=29)。假设这里选择隔开。两篇文档中间放一个 EOS，能告诉模型前一篇结束了，却挡不住注意力。加上分块因果 mask，B 的 token 看不见 A，**A 的 EOS 所在那一行 logits 仍在预测 B 的第一个 token**。最后这一项要在标签上单独处理。

下面两篇文档各自带 EOS，第一篇三个 token，第二篇两个。不额外放 BOS，`labels` 还没移位，`True` 表示允许注意。

```python
import torch

ids = torch.tensor([11, 12, 2, 21, 2])
doc = torch.tensor([0, 0, 0, 1, 1])
pos = torch.tensor([0, 1, 2, 0, 1])
same = doc[:, None] == doc[None, :]
allow = torch.tril(same)
labels = ids.clone()
labels[pos == 0] = -100

assert not allow[3:, :3].any() and not allow.triu(1).any()
assert allow[4].tolist() == [False, False, False, True, True]
assert labels[1:].tolist() == [12, 2, -100, 2]
```

这四个目标依次对上前四行 logits。模型能学两个 EOS，中间跨文档的预测被忽略。若每篇另有 BOS，把忽略位放在 BOS 上，文档第一枚正文 token 就能由自己的 BOS 预测。这里显式构造方阵只为测试，长序列可以给变长注意力内核传累计长度 `[0, 3, 5]`，再抽一个小 batch 和逐篇独立前向对齐。

位置也值得单测。在固定频率、精确计算的 RoPE 里，整篇平移不改变篇内相对相位。换成绝对位置嵌入、依赖长度的频率变换，或遇到[长位置的低精度舍入](/LLM-Training-Pipeline-Part3-Midtraining/)，不能直接沿用这个结论。

**再把序列发到不同的卡上。** 假设已经离线打包，按全局顺序给每条序列编号。两份数据并行副本，每份每个 micro-batch 读两条，累积两次再更新。一次更新消耗八条，下面的 `start` 指向本次窗口的第一条。

```python
def sample_ids(start, dp, local_batch, micro, rank):
    begin = start + (micro * dp + rank) * local_batch
    return list(range(begin, begin + local_batch))

assert sample_ids(8, 2, 2, 0, 0) == [8, 9]
assert sample_ids(8, 2, 2, 0, 1) == [10, 11]
assert sample_ids(8, 2, 2, 1, 0) == [12, 13]
assert sample_ids(8, 2, 2, 1, 1) == [14, 15]
```

这些编号是顺序表里的位置。固定混合计划、shuffle 算法和种子，才能把它们映射到具体的 shard 和偏移。这里的 rank 指数据并行副本号。同一副本内做张量并行的各卡要处理同一份逻辑样本，不能按全局 GPU 编号各拿一条。

训练刚消费完编号 15，worker 已预取到 23。保存 checkpoint 时该写的下一条是 **16**。若保存的是读取线程的游标，恢复后从 24 起步，八条样本悄悄消失。反过来，崩在一次梯度累积中间，只恢复了上一次完整更新的模型和优化器，就要从上次保存的窗口边界重放。只跳过读完的 micro-batch，等于丢了对应的梯度。

预打包的静态数据，可以把下一个全局位置、顺序表版本和分片校验和跟模型一起保存。在线混合还要能重建各来源游标、随机数状态、shuffle 缓冲区和 packer 里没装满的尾巴。可以直接快照，也可以从较早的确定性边界重放。改变数据并行度后，固定全局 batch 能保住逻辑样本集合，浮点归约次序和随机数仍可能改变。

下面把一次读取定位到具体字节。这个示例中 token 用小端 uint32，`byte_offset` 从文件开头算起，各文档区间是包内左闭右开的 token 下标。

```json
{"global_step": 412800, "micro_batch": 3, "dp_rank": 17,
 "shard": "train-08812.bin", "byte_offset": 1934458880,
 "dtype": "<u4", "n_tokens": 4096,
 "spans": [["c-84ab51", 0, 1024], ["c-u103", 1024, 1172], ["c-9e77a1", 1172, 4096]],
 "sidecar_version": "2026-07-14.r3", "tokenizer": "tok-v4",
 "order_version": "mix-17", "shuffle_seed": 20260714}
```

如果第 412800 步 loss 跳了，先比[那一步的 batch 指纹](/LLM-Training-Pipeline-Part2-Pretrain/)。第二份文档从文件偏移量 $$1{,}934{,}458{,}880+4\times1{,}024=1{,}934{,}462{,}976$$ 字节处开始，共 148 个 token。按 `content_id` 找回它用的解析器和评分版本，才能知道它为什么会出现在这一步。

![打包边界、预测目标和断点恢复](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-5.png)

*图 6：先隔离篇内注意力，再单独检查移位后的目标。下方用已消费的位置恢复进度，预取队列可以丢弃重建。*

### 4.15 把单位换算表从头走一遍

现在可以定位前面那条 `c-u103` 了。下面用三份虚构的手册页演示一次选择。它们共用大段正文，只在页脚和注释上有区别。

假设抓到了三个版本：

1. `c-u101`（原版手册页）：包含完整正文、一张 3 行单位换算表（`1 bar = 100 kPa`、`1 in = 25.4 mm`、`1 ft = 0.3048 m`），以及常规导航栏；
2. `c-u102`（转载镜像页）：表格内容与 `c-u101` 完全相同，外层换了一套博客侧栏和免责声明；
3. `c-u103`（修订版）：在表尾补了一句“标准大气压 `1 atm = 101.325 kPa`，比 `1 bar` 高 1.325%”。

这三份文档依次经过解析、规范化、规则、去重、质量评分、分词与打包后，留下的前后变化如下：

<div style="overflow-x:auto" markdown="1">

| 阶段 | `c-u101`（原版） | `c-u102`（镜像） | `c-u103`（含新增注释） |
|---|---|---|---|
| 原文与抽取（§4.4） | 保留 HTML 表格并转 Markdown（含表头 `单位 / 换算值`） | 同表，侧栏被抽取器剥离 | 保留表格 + 表尾 `1 atm` 工程注释 |
| 规范化与哈希（§4.3） | NFC 规范化，`sha256: a19f...` | NFC 规范化，`sha256: b40c...`（因页脚不同，精确哈希不命中） | NFC 规范化，`sha256: c72e...` |
| 便宜规则（§4.6） | 通过；`reason_codes: []` | 通过；`reason_codes: []` | 通过；`reason_codes: []` |
| MinHash 聚类（§4.8） | 进入近重复簇 `m-40812` | 进入同一簇 `m-40812`（与 `c-u101` Jaccard 0.94） | 进入同一簇 `m-40812`（与 `c-u101` Jaccard 0.86） |
| 质量向量（§4.7） | `edu: 3.4, spam: 0.02` | `edu: 3.1, spam: 0.05` | `edu: 3.6, spam: 0.02` |
| 本轮去向 | 保留原始记录，关联到同一簇 | 标为非代表 | 保留修订版，写入 `train-08812.bin` 中这个包的 `[1024,1172)` 区间 |

</div>

逐行抽取时，先核对表头和单位。表格行往往很短，行末也没有句号。把处理散文的规则原样搬过来，最后可能只剩下“见下表”。

再看这个簇。假如按抓取时间只保留第一篇，`c-u103` 那句最容易出错的说明就丢了。这里在核验了来源和注释之后，选修订版为代表。把新增的一行抽出来，连同它引用的表头单独保存，也是一种做法。

把视野拉到一百万份文档，做一个串行过滤的算例。最后一列列出每一轮值得回看的拒绝样本。

<div style="overflow-x:auto" markdown="1">

| 串行步骤 | 进入本步文档数 | 本步逐步删除率 | 相对原始池累计保留率 | 抽查拒绝样本时看什么 |
|---|---:|---:|---:|---|
| 0. 原始抽取池 | 1,000,000 | — | 100.0% | — |
| 1. 精确哈希去重 | 1,000,000 | 18.0% | 82.0% | 跨站同文镜像的来源记录 |
| 2. 便宜规则（短行/标点/重复） | 820,000 | 24.4% | 62.0% | 含单位换算表的技术手册、中文短问答、代码片段 |
| 3. MinHash 近重复选代表 | 620,000 | 29.0% | 44.0% | 同簇内带新增勘误或工程注释的修订页（如 `c-u103`） |
| 4. 质量评分阈值（`edu >= 2.5`） | 440,000 | 31.8% | 30.0% | 非学术口语、地方百科、小语种长尾内容 |

</div>

每一步都换了分母。四个删除率加起来是 103.2%，但依次删除的文档是 18 万、20 万、18 万、14 万，彼此不重叠。最终留下 30 万份，保留率要用每步的通过率连乘。要知道规则之间重叠多少，得在同一份原始样本上把各条规则全跑一遍，保留命中位图，不能从这张表反推。

如果半年后收到对 `c-u103` 的撤回请求，还能沿同一条路径反着走。

1. 在新版本 sidecar（如 `2027-01-14.r4`）里把 `c-u103` 的 `tombstone` 置为 `true`；
2. 沿父子关系找到用它生成的问答、改写与缓存，定位历史分片 `train-08812.bin`。检查另外两个版本是否受同一来源限制，再决定能否重选代表。
3. 重建训练视图与新分片，生成新 manifest。

这几步能阻止新任务继续读它。已经训练出来的权重不会随着数据清单一起改写。旧分片的访问、原文留存和已发布模型的处置要分别跟进。

---

## 五、几条公开管线为什么会做出相反的选择

### 5.1 FineWeb 在哪些地方舍得删

[FineWeb](https://arxiv.org/pdf/2406.17557) 从 96 个 Common Crawl 快照中抽正文，做 URL 过滤、英语识别和基础清洗，得到约 36T 个 GPT-2 token。每个快照内部独立去重，再做后续过滤，最终论文版约 15T。

[§3.6 的实验](https://arxiv.org/pdf/2406.17557#page=7)刚好可以和前面那张串行表对着读。这次三条规则单独施加，删掉的 token 比例分别是 10.14%（句末带标点的行占比过低）、12.47%（重复行字符过多）和 3.73%（短行过多）。三者相加 26.34%，联合只删约 22%。同一批 token 被几条规则同时命中，才有了这次差额。原来 C4 单独一条句末标点规则就能删去约 30%，去掉它之后，余下的 C4 规则合起来约删 7%。

再往上提纯就要花 GPU 时间了。[FineWeb-Edu](https://arxiv.org/pdf/2406.17557#page=8) 用 Llama-3-70B-Instruct 给 46 万个样本打教育价值分，训练分类器，扫完 15T token 用了约 6,000 H100 GPU 小时。以 3 分为界留下约 1.3T。这个成本是给全量语料打分，标注和训练消融另算。

### 5.2 DCLM 的正例从哪来

[DataComp-LM](https://arxiv.org/pdf/2406.11794#page=8) 把约 240T token 的候选池、训练预算档位和 53 项评测放在一起比较。基线用 fastText 选分数靠前的 10% 文档。固定分类器超参，换一批正例，结果能差多少？[表 5](https://arxiv.org/pdf/2406.11794#page=9)里 OpenHermes 2.5 加 ELI5 的 CORE 是 41.0，比 GPT-3 Approx 的 37.5 高 3.5 个百分点，比 Wikipedia 的 35.7 高 5.3 个百分点。

论文在[混入 StarCoder 和 ProofPile2 的 7B、2.6T token 训练](https://arxiv.org/pdf/2406.11794#page=11)上报告 5-shot MMLU 63.7，摘要里取整写成 64。前面那 3.5 个点是正例选择消融里的 CORE 变化，不能直接加到这个数上。

### 5.3 Nemotron-CC 和 Dolma 3 怎样留下更多选择

[Nemotron-CC](https://arxiv.org/pdf/2412.02595) 想让模型训练得更久。它在抽取阶段争取更多正文，用多个分类器挑选高质量文本，再把一部分网页改写或生成问答。最终约 6.3T 个英文 token 里，约 1.9T 来自合成。[8B 模型训练 1T token 的对照](https://arxiv.org/pdf/2412.02595#page=6)只替换占比 73% 的英文网页，其余 27% 保持不变。用高质量子集替换 DCLM，MMLU 高了 5.6 个百分点。换成长周期训练，还得问高质量子集用完之后怎么办。

[Olmo 3 表 4](https://arxiv.org/pdf/2512.13961#page=14)把这个选择摊在了同一张表里。原始候选池经过处理后有 9.31T，最终预训练混合为 5.93T，快速试验的混合为 157B。保留来源标识和抽样视图，才能把小规模验证过的选择放回大池子，重新计算每个来源实际需要读几遍。

---

## 六、工具怎么选

做去重先看全局 shuffle 和索引放在哪里，做网页抽取先看对象存储和解析器能不能跟上。两者在小样本上都能跑得很快，到了几十亿文档，瓶颈常常落在不同的机器上。

<div style="overflow-x:auto" markdown="1">

| 工具 | 擅长 | 注意点 |
|---|---|---|
| [DataTrove](https://github.com/huggingface/datatrove) | FineWeb 同源组件；reader/extractor/filter/stats/token/dedup；local/Slurm/Ray | CPU/对象存储调优和全局去重仍需容量设计 |
| [Dolma toolkit](https://github.com/allenai/dolma) | tagger 与 attributes 分离、Bloom/MinHash、可审计流水线 | 应按自己的 policy 重写配置，不照抄阈值 |
| [NeMo Curator](https://github.com/NVIDIA/NeMo-Curator) | Ray/GPU 的 exact/fuzzy/semantic dedup、分类与 PII | GPU 加速是否划算取决于数据规模、网络和 IO |
| [Data-Juicer](https://arxiv.org/abs/2501.14755) | 大量文本/多模态 operators、Ray 与云上执行 | operator 多不等于配方已验证，仍需消融 |
| Spark / Beam / 自研 DAG | 复用既有数据平台、治理与 observability | NLP 算法组件和训练格式需自行集成 |

</div>

我会拿同一批分片做一次端到端压测，记录每秒处理的文档和有效 token、内存峰值、对象存储请求数与跨机流量。跑到一半停掉一个 worker，再把任务补跑完。对比最终清单，有没有文档被多写了一次？同一个重复簇还选出了同一个代表吗？

---

## 七、值得为一张表重跑一次抽取吗

如果只看最后留下多少网页，前面 Nemotron-CC 用的 jusText 很有吸引力。可要是我们希望模型读懂技术手册，我更关心它抽出来的每一列数字，还能不能找到对应的表头。

比较两个抽取器，可以先让它们处理同一批网页。按 URL 看哪些网页两边都留下了，哪些只有一边留下，哪些都没留下。在共同保留的页面上逐格比对数值、表头和单位，能看出谁读得准。把只留在一边和两边都丢掉的网页翻出来，才能看出整类手册是不是在过滤时就消失了。

[《Beyond a Single Extractor》表 3](https://arxiv.org/pdf/2602.19548#page=6) 里，20% 的 CC-Tables 混 80% 的 DCLM-Baseline，同样跑 7B-1x，WikiTQ 平均分分别是 11.9（resiliparse）、3.7（trafilatura）和 1.6（jusText）。在另一套管线里能多保留网页的 jusText，在这里排到了最后。表里完全不加 CC-Tables 的那组跑的是 7B-2x，不能用它直接算出加表格的净收益。

![从同一批网页到目标尺度复测](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-6.png)

*图 7：小模型先排除明显不合适的选项，留下少数候选在目标 checkpoint 上继续验证。*

自己做这类实验时，固定训练 token 数，还得记下两组各自读了多少独立网页、重复了几遍。小模型上选项题答对的道数没变，可以看看正确项和干扰项的对数似然差有没有拉大，换个随机种子还在不在。等候选缩到一两种，再从同一份目标模型权重出发，用相同的学习率日程和训练长度复测。小模型上很管用的数据，到了大模型上[有时几乎看不到收益](/LLM-Training-Pipeline-Part3-Midtraining/)。

验证时我会把表格问答和通用文本、代码、小语种分开看。给表格留出更多位置，总得知道少读了什么。配方定下来以后，再用一直没参与挑选的那批题测一次。

真正开训以前，还有个很便宜的办法能把整条管线串起来。让数据加载器走完十个训练步，保存状态，再往前读一批。另起进程从保存的地方恢复，看两个进程在第十一步读到的文档、位置和标签能不能一一对上。

至于手册，按前面算出来的字节偏移，从训练分片里把 `c-u103` 那 148 个 token 读出来就行了。翻到“常见单位的换算关系见下表”，往下应该能看到表头、`1 bar = 100 kPa`，还有修订版特意补上的那句大气压注释。

---

## 参考资料

### 数据集、公开配方与治理

- [C4 / T5: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)
- [CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/abs/1911.00359)
- [Gopher: Scaling Language Models — Methods, Analysis & Insights from Training Gopher](https://arxiv.org/abs/2112.11446)
- [The Pile](https://arxiv.org/abs/2101.00027)
- [ROOTS: A Multilingual Dataset for Training Language Models](https://arxiv.org/abs/2303.03915)
- [RefinedWeb](https://arxiv.org/abs/2306.01116)
- [Dolma](https://arxiv.org/abs/2402.00159) / [OLMo](https://arxiv.org/abs/2402.00838) / [OLMo 2](https://arxiv.org/abs/2501.00656) / [Olmo 3](https://arxiv.org/abs/2512.13961)
- [FineWeb](https://arxiv.org/abs/2406.17557) / [FineWeb 官方实验报告](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) / [FineWeb2](https://arxiv.org/abs/2506.20920)
- [DataComp-LM](https://arxiv.org/abs/2406.11794)
- [Nemotron-CC](https://arxiv.org/abs/2412.02595)
- [The Stack v2 / StarCoder2](https://arxiv.org/abs/2402.19173)
- [AICC](https://arxiv.org/abs/2511.16397) / [Beyond a Single Extractor](https://arxiv.org/abs/2602.19548)
- [GlotLID](https://arxiv.org/abs/2310.16248) / [CommonLID](https://arxiv.org/abs/2601.18026)
- [C4 数据审计](https://arxiv.org/abs/2104.08758) / [Data-Juicer](https://arxiv.org/abs/2501.14755)

### 质量、选择、配比与合成

- [Ask-LLM](https://arxiv.org/abs/2402.09668) / [QuRating](https://arxiv.org/abs/2402.09739)
- [Chinchilla](https://arxiv.org/abs/2203.15556) / [MiniCPM](https://arxiv.org/abs/2404.06395)
- [DSIR](https://arxiv.org/abs/2302.03169)
- [DoReMi](https://arxiv.org/abs/2305.10429) / [DoGE](https://arxiv.org/abs/2310.15393) / [RegMix](https://arxiv.org/abs/2407.01492) / [Skill-It](https://arxiv.org/abs/2307.14430) / [CLIMB](https://arxiv.org/abs/2504.13161)
- [DataDecide](https://arxiv.org/abs/2504.11393)
- [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)
- [Phi-1: Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)
- [WRAP: Rephrasing the Web](https://arxiv.org/abs/2401.16380) / [Cosmopedia](https://huggingface.co/blog/cosmopedia)

### 去重、污染、隐私与 tokenizer

- [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)
- [SemDeDup](https://arxiv.org/abs/2303.09540) / [D4](https://arxiv.org/abs/2308.12284)
- [PALOMA](https://arxiv.org/abs/2312.10523) / [Survey on Data Contamination](https://arxiv.org/abs/2406.04244)
- [GPT-3: Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805) / [Quantifying Memorization Across Neural Language Models](https://arxiv.org/abs/2202.07646)
- [SentencePiece](https://arxiv.org/abs/1808.06226) / [Tokenizer Choice](https://arxiv.org/abs/2310.08754) / [Getting the Most out of your Tokenizer](https://arxiv.org/abs/2402.01035)
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

### 偏好优化与推理 RL（对应系列总览）

- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) / [KTO](https://arxiv.org/abs/2402.01306)
- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300) / [DeepSeek-R1](https://arxiv.org/abs/2501.12948) / [DAPO](https://arxiv.org/abs/2503.14476)
