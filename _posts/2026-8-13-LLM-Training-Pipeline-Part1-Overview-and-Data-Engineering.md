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

一张网页上有一段话，下面跟着一张单位换算表。抽正文时，表头被当成导航栏删了。剩下的几行数字短、没有句号，又被网页清洗规则删了一遍。到最后，训练集里留下了一句很通顺的中文。

> 常见单位的换算关系见下表。

只读这句话，分词没错，下一词预测的 loss 也能降。这张表是在哪一步丢的？

[《Beyond a Single Extractor》](https://arxiv.org/pdf/2602.19548)做过一个很接近的实验。同一批 HTML，换正文抽取器，常规语言理解任务上的成绩很接近，能通过后续过滤的网页却差了不少。换到表格问答 WikiTQ，不同抽取器之间能差 **10.3 个百分点**。等模型训完再追这十个点，光拿一份清洗后的纯文本已经查不出来了。

<!-- more -->

## 一、一张表能走多远

![现代大模型训练生命周期总地图](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-1.png)

*图 1：沿着实线看一份数据怎样变成模型，沿着反馈线看一次失败会把人带回哪一步。后训练的几条支路可以组合，也可以跳过。*

我之前写 [FlashAttention](/Inside-FlashAttention/) 和[分布式并行](/What-Each-Parallelism-Actually-Shards/)时，大多从一个已经成形的训练任务出发。序列长度、batch 大小、模型结构都定好了，问题是怎么把这一步跑得更快。这一组文章往前多走一步，看看送进 GPU 的这些 token 是怎么选出来的。再往后走到模型上线，看看前面的决定哪些还能改，哪些已经很贵了。

比如 [DeepSeek-V3 表 1](https://arxiv.org/pdf/2412.19437#page=5)列出正式训练的 H800 卡时，预训练 266.4 万，上下文扩展 11.9 万，后训练 0.5 万。三项相加 278.8 万，前面做架构和算法探索的花费另算。要是表格在预训练前就丢了，发现得早，只要再跑一遍抽取和下游处理。发现得晚，就得判断补一轮领域续训值不值得，能不能用检索补，或者干脆把换算交给工具。

同样是“答错了一道单位换算题”，这几种补救策略对后面的训练影响完全不同。给模型一张没见过的表，让它照着读错了，和查对了数却把单位写错，是两组值得分开留的评测题。

## 二、从一道题看后面的七段训练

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

### 2.1 预训练时，一张表占多少预算

自回归模型在 $$x_{\lt t}$$ 上预测 $$x_t$$，最小化负对数似然。一个换算关系写成紧凑的 Markdown 表格和写成带样式的 HTML，传达的知识可以一样，消耗的训练位置却差很多。固定算力时，长出来的每个标签都要和其他文档争位置。[Chinchilla](https://arxiv.org/abs/2203.15556) 讨论算力怎样分给参数和数据，在数据侧还得回答同样多的 token 能装下多少有用内容。

### 2.2 续训要能把原文重新挑出来

[Qwen3 §3.2](https://arxiv.org/pdf/2505.09388#page=4) 把预训练第二阶段约 5T token 的配方向数学、代码和合成数据倾斜。给一个已经读过通用网页的模型补技术资料，要是只剩一堆打乱的 token，连这批资料之前见过几次都说不清。长文更麻烦，几百页手册切成 4K 小段很容易，想让模型跨章节查表，还得找回原来的页序和章节。

### 2.3 写成对话以后，哪些字该学

问“2.5 bar 等于多少 kPa”，学生需要学会生成“250 kPa”。问题放在上下文里，回复和结束符可以作为监督目标。如果用工具返回的表格作依据，工具原文也在上下文里。只存拼好的字符串，下一轮换模板时就很难区分哪一段该模型自己生成。

### 2.4 两个回答都正确

工程师只想核对数值，初学者想看换算过程。同样两份回答，换个用途，偏好可能掉个头。做奖励模型或 [DPO](https://arxiv.org/abs/2305.18290) 时，把约束写进共享的 prompt，并保存候选和标注理由。要是正例全来自一套带固定开场白的模板，模型可能只学会了开场白。

### 2.5 只要值和单位正确

“250 kPa”和“250,000 Pa”都应该过，单看数字 250 会漏掉后者，还可能放过“250 Pa”。用规则给 [GRPO](https://arxiv.org/abs/2402.03300) 的一组回答打分，判题器的错误还会改掉其他回答的相对优势。把容易判错的等价答案留成回归用例，往往比再采一批简单题有用。

### 2.6 表在另一个系统里

模型要先检索，再调用换算工具。一次失败可能是选错了手册版本，也可能是检索服务超时。要复现这次决策，得知道当时能调用哪些工具、实际传了什么参数、模型看到了哪段返回值。环境写回的文本还要和模型采样的动作分开记。

### 2.7 教师会做，学生能写完吗

文本接口能给出完整解答，能给指定 token 打分的教师还可以在学生写错时就提供纠正。要是服务只给 4,096 个输出位置，教师用了 8,000 个 token 才给出答案，那条正确轨迹就值得单独标出来。最后一篇会拿两个时延相差一倍多的学生算一遍，质量和时延分别要有多少证据才够上线。

---

## 三、把原文和筛选结果分开存

### 3.1 一次过滤，两个合理的答案

如果目标是拿有限的训练预算提升阅读理解，教育价值分高的文章很有吸引力。要训练一个查手册的模型，只有表格和几行注释的页面也很值钱。先把低分网页物理删除，以后想改主意，就得再抓一遍。

我会把源文件、解析出的文本和筛选结果分别存。来源限制决定哪些数据有资格进训练池。文本质量、领域和长度决定有资格的文档各取多少。实验比较时再分三项看，留出集损失、目标任务表现和每得到一个可用 token 花了多少钱。

### 3.2 不同的数据工作留下了哪些办法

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

### 3.3 从原始来源到训练样本的总装图

把这些方法组合到同一个生产环境，可以得到下面这张参考 DAG：来源层保留原始事实，处理层产生内容与标签，组装层再根据训练目标作版本化选择。

![预训练数据工程完整生产 DAG](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-2.png)

*图 2：来源层保留原始材料，处理层计算属性，组装层选择要进入训练的版本。右边的记录把三层连在一起。*

先去重还是先打分？如果只差一份完全相同的副本，合并计算可以省一遍打分，但各来源记录仍要留着。两份手册只差一页勘误时，先删掉一份就没机会再比较哪份更完整了。

---

## 四、从网页到训练分片

还是拿开头那张表来试。等模型读错单位时，我们至少得能分清三种情况。原网页就写错了，抽取器读错了，或者正确的网页根本没被采到。

下面先把开发评测集和训练文档分开，再看一条文档怎么经过抽取、打分和去重，最后进到某一个 rank 的某一个 batch 里。

### 4.1 目标、数据契约与冻结评测集

先写清目标模型的语言、领域、上下文长度、token 预算、许可边界和评测集，再下载数据。否则「高质量」无从定义，配比优化也会把噪声当信号。

每条文档至少需要以下数据契约：`content_id`、`source_id`、URL/仓库/文件标识、crawl 或版本时间、MIME、语言及置信度、许可/权利状态、parser 版本、质量向量、policy flags、duplicate cluster、父文档与生成 lineage。原文放 immutable raw lake；分数与决策放可版本化 sidecar。这样阈值改变时只重算选择，不必重新抓取和解析。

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

原始记录按采集版本保存，处理结果每次重跑生成一个新版本。这里的 `license_status` 还没确认。即使分数达标、没有命中污染检测，仍要按项目的准入策略另做授权核验。

改阈值不动原文。「教育价值分数从 3 降到 2.5」是在 sidecar 上重新做一次选择，重算的是一个过滤视图，不重新抓取，不重新解析，也不重新跑分类器。

决策可以回放。训练用的是 sidecar 的某一个版本，manifest 里记下版本号。几个月后问「这篇文档当时为什么被留下」，答案在那个版本的 sidecar 里，而不是在已经改过三轮的脚本里。

删除能传下去。退出或删除请求把 `tombstone` 置为真。下一次从 sidecar 生成训练视图时，这条内容、以它为 `parent_id` 的合成样本、它所在重复簇的代表选择，都要跟着重算。原文本身按政策处理；传播靠的是 `content_id` 和 lineage，不靠在各个脚本里维护黑名单。

![不可变的 raw lake 与可版本化的 sidecar](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-7.png)

*图 3：原文写一次，决策写在多版本的 sidecar 里，两边用 `content_id` 相连。实线是主流程，虚线表示反馈：改阈值只重算选择视图；删除请求沿 lineage 传到下游，在下一次生成视图时生效。*

评测集要在数据选择前冻结并版本化，且明确分成两套：**开发评测集（frozen dev eval）**与**最终盲测（holdout blind test）**。文中会反复用来选过滤阈值、数据配比和退火方案的「冻结评测集」都指开发评测集——冻结版本保证多轮实验可比，但**不能防止因为反复择优而对开发集过拟合**。最终盲测应按来源、时间或题族独立留出，至少覆盖通用能力、目标领域、语言、长尾、安全、记忆/隐私和人工抽样；按来源/时间/重复簇划分 holdout，防止同一模板或转载文章横跨训练与验证。最终盲测首次看过之后，就不再用它为同一轮发布继续调参或背书。

### 4.2 获取、来源登记与权利治理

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

[Common Crawl](https://commoncrawl.org/overview) 提供 WARC（原始响应）、WAT（元数据）和 WET（预抽文本）。FineWeb 的受控实验表明，在其设置中从 WARC 用 trafilatura 重新抽取优于直接使用 WET；这不是说 WET 永远不可用，而是抽取选择必须以目标内容和训练实验验证。

同一段文字可能同时出现在原站和转载站。给两条来源分别登记许可、使用范围和退出状态，别让一次内容去重把这些差异抹掉。[Common Crawl 使用条款](https://commoncrawl.org/terms-of-use)也提醒，归档内的内容仍可能受原站条款约束。接到退出请求时，通过稳定标识追到派生文本和已经生成的分片。

### 4.3 完整性检查与文本规范化

这一层常被漏掉，却决定了所有 hash、长度阈值与 tokenizer 统计是否稳定。

- 验证压缩包、checksum、HTTP 状态、MIME 与编码，隔离损坏/截断文档；
- 解码 HTML entity，移除不可见控制符和异常 NUL，统一换行与空白；
- Unicode 通常采用 NFC；不要无条件 NFKC，因为它会折叠数学符号、全角字符和某些语言差异；
- 同时保留 raw text 与 canonical text：前者用于审计/重新解析，后者用于 hash 与规则；
- 规范化 URL（host 大小写、默认端口、fragment、追踪参数）但保留原 URL；
- 代码、Markdown、LaTeX、表格和缩进使用各自的规范化策略，不能套网页纯文本规则。

所有 stage 写 manifest：输入/输出版本、代码与容器版本、配置 hash、随机种子、文档/字节/token 数、每种 reason code 的保留率及分布漂移。处理任务要幂等、可分片、可恢复。

### 4.4 来源专用抽取：HTML、PDF 与代码不能共用一把刀

先看 HTML。抽取器换了，即使后面的规则一行也没改，留下的页面也可能换了一批。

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

[Nemotron-CC 表 1](https://arxiv.org/pdf/2412.02595#page=3) 里，用 jusText 并去掉启发式后过滤，相比带过滤的 trafilatura，多得到约 57.4% 被分类器判为高质量的 token。两项同时变化，单换抽取器、保留过滤对应的是 28.6%。[多抽取器实验](https://arxiv.org/pdf/2602.19548#page=5)把不同抽取结果中通过过滤的网页取并集，并放宽部分过滤阈值，token 产量相对 DCLM-Baseline 最多多出 71%，再做模糊去重后最多多出 58%。[AICC](https://arxiv.org/abs/2511.16397) 则用 0.6B 模型做 HTML 序列标注和 Markdown 恢复，在约 62B token 的对照中，平均分比 trafilatura 版本高 1.08 个百分点。

PDF 应先检测 born-digital 还是扫描件：优先版面感知文本解析，失败再 OCR；恢复双栏阅读顺序、标题层级、公式、表格与参考文献，并保留页码/bounding box 方便追溯。代码则按仓库而非孤立文件处理：识别语言与依赖，过滤 vendor、minified、generated、二进制和数据文件，扫描 secret，并以 repository/commit 为切分与去重单位。[The Stack v2](https://arxiv.org/abs/2402.19173)基于 Software Heritage 的持久标识与多种仓库附属内容，是这条分支的重要参考。

### 4.5 语言、领域与文档类型识别

fastText `lid.176` 速度快，适合大规模第一层；CLD3/pycld2 可作独立信号；[GlotLID](https://arxiv.org/abs/2310.16248)覆盖 1,665 种语言，适合长尾多语言管线。[CommonLID](https://arxiv.org/abs/2601.18026)提示：在干净 benchmark 上的 LID 准确率可能高估真实网页表现。

有几项设置在英文网页上调得很好，换个站点就可能失效。

- 文档级 + 段落级联合判断，避免多语言、引用、代码和公式把整篇误分；
- 按语言校准阈值，不使用一个全局 confidence；
- 低置信文档路由到 mixed/unknown 池，不立即删除；
- 语言之后再跑语言特定的停用词、标点、字符比例和质量模型；
- 同时预测 domain/doc type（论坛、论文、教程、商品页、代码文档），为后续规则和混合提供条件。

[FineWeb 英文管线](https://arxiv.org/pdf/2406.17557#page=4)的 fastText 阈值是 0.65。公式密集、短文本与 code-switching 应单独抽样画混淆矩阵，再定语言级阈值。

### 4.6 便宜规则：负责明显坏，不负责定义所有好

规则层的意义是用极低成本移除确定性噪声，为昂贵模型减负。常见信号包括：

- URL/domain policy 与成人、恶意、内容农场信号；
- 文档、行、词的最小/最大长度；
- alphabetic、数字、符号、emoji、异常 Unicode 和 stopword 比例；
- 句末标点、平均词长、超长词、bullet/ellipsis 比例；
- 重复行、重复段、top n-gram 覆盖率、模板密度；
- lorem ipsum、cookie/banner、SEO 关键词堆砌、机器乱码；
- 代码/数学专用的可解析性、注释比例、测试/文档与 minified 检测。

C4、Gopher/MassiveText 和 Dolma 提供了成熟规则集，但不能原样复制。[C4 的后续审计](https://arxiv.org/abs/2104.08758)显示，blocklist 过滤会不成比例地移除关于少数群体的文本；英语句末标点规则用于中文、代码或表格也会大规模误杀。规则必须输出 `reason_code` 与原始数值，按语言、来源、时间、domain 分层看 retention rate，并人工抽查边界样本。

FineWeb 没有照搬 C4 的句末标点规则：那一条单独就会删掉约 30% token。他们改用分布差异挑出的三条规则，删除比例的拆分见第五节。启发式规则的角色是高精度拒绝和特征生产，不是单独承担全部质量判断。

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

DCLM 的一个关键结果是：用 OpenHermes 2.5 与高分 ELI5 等指令式文本作正例、随机网页作负例训练 fastText，比传统「像 Wikipedia」正例更适合它的评测目标。FineWeb-Edu 的方法是先让 teacher 模型按 0～5 的教育价值 rubric 打种子，再训一个便宜分类器去扫全量；标注量、打分成本和留下的 token 数见第五节。

[QuRating](https://arxiv.org/abs/2402.09739)把写作、专业知识、事实信息、教育价值分开，以 LLM pairwise judgment 训练 QuRater 并标注 260B 语料；其结果表明质量与多样性要同时优化，按连续 score 软采样可能优于硬阈值。

推荐实现是级联：规则 → fastText/perplexity → encoder → LLM 只审查抽样和不确定区。保留 `quality_vector` 而非单分数，例如 `{readability, educational, factual_density, style, spam, toxicity, domain}`；用 reliability diagram 校准分数，并审查 classifier 对语言、长度、来源的选择偏差。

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

FineWeb 采用 5-gram、112 个 hash、14×8 band 的配置，并最终选择每个 crawl snapshot 内独立去重：其全局按时间去重实验只留下约 4T token，而且早期 crawl 的残余质量更差。这个结果说明代表保留策略与数据时间分布会改变训练效果，不是「全局越彻底越好」。另一方面，长周期训练会更缺 unique token；Nemotron-CC 因此组合 exact、全局 MinHash 和 substring dedup。两种目标不同，不能互相推出矛盾结论。

[Lee et al.](https://arxiv.org/abs/2107.06499)显示训练数据重复会增加逐字记忆，去重可减少生成训练片段；[SemDeDup](https://arxiv.org/abs/2303.09540)与 [D4](https://arxiv.org/abs/2308.12284)进一步研究 embedding 空间中的语义冗余与多样化，但这类方法更贵，也可能把少数观点当冗余。

工程上不要在发现重复时立刻「保留第一个」。先写 `cluster_id`，再按质量、许可、来源可信度、结构完整性、时间和长度选代表；必要时保留多版本并调整采样权重。Bloom filter 适合流式 membership test，但有假阳性、不能直接恢复重复簇且结果依赖输入顺序。所有去重都应在 train/eval split 前共享 cluster 信息，防止簇跨 split。

把最常用的三类去重按工程选型放成一张小表，决定上线哪一层时直接对照：

<div style="overflow-x:auto" markdown="1">

| 去重方案 | 漏掉什么 | 会误删什么 | 索引与复核成本 |
|---|---|---|---|
| 精确文档哈希（canonical SHA-256） | 改一个导航栏日期、多一行页脚或轻微改写就会漏掉 | 几乎不误删，但无法处理合法镜像里含额外注释的近重复 | 极低；单机或分布式哈希表即可完成，人工复核成本最低 |
| MinHash + LSH 候选加复核 | 翻译、大幅改写会破坏局部词序，阈值过高也容易漏掉近重复 | 表格/代码模板相近但正文不同的页面容易被误合并进同一簇 | 中等；需要维护 band 倒排索引与聚类图，且必须对簇边界抽样复核 |
| 段落/行级去重（哈希或 Bloom） | 段落被拆开、合并或改了字，整段哈希就对不上 | 误删跨文档反复出现的合法定义、公式前提、表头单位与免责声明 | 中高；段落数量远高于文档数，且删行会破坏上下文连贯性，需要抽检长文断裂 |

</div>

### 4.9 隐私、安全、毒性与权利是四个不同问题

**隐私信息**可以先用规则识别常见的邮箱、电话和密钥模式，再结合上下文区分公开署名、引文、私人联系方式与能够相互拼接的身份信息。对代码还要考虑历史版本中的凭据。保留处理原因时尽量只记类别和位置，避免在调试日志里再复制一遍原值。

**安全/毒性** 不应与低质量合并。毒性分类器对方言、身份讨论、医学和法律文本可能有系统偏差；更稳妥的做法是分别记录 explicit content、hate、harassment、self-harm、malware 等标签，再按模型用途和训练阶段设阈值。保留经审查的安全知识池，避免模型因完全没见过风险内容而无法识别它。

**权利与来源策略** 处理许可、用途限制、退出与删除；**隐私策略** 处理个人可识别性和可提取风险。两者会重叠但不能互相替代。对 policy-fail 样本使用隔离区和 tombstone，不让它继续进入合成与缓存。Carlini 等关于训练数据提取的研究（[2021](https://arxiv.org/abs/2012.07805)、[2022](https://arxiv.org/abs/2202.07646)）说明，重复和异常序列会显著放大记忆风险；过滤、去重、访问控制和训练后红队要共同工作。

### 4.10 去污染：保护评估，不只是跑一次 13-gram

没有普适的 n-gram 长度。[GPT-3](https://arxiv.org/abs/2005.14165) 的训练集过滤使用 13-gram；其面向非合成任务的事后分析按数据集使用 8～13 gram，少数合成任务另设更短的 $$N$$。Llama 3 的分析使用 8-gram。tokenizer、语言和文档长度不同，阈值也应不同。[PALOMA](https://arxiv.org/abs/2312.10523)使用段落级匹配与 Bloom filter，并对短段落另作处理；[污染综述](https://arxiv.org/abs/2406.04244)系统总结了精确、词面与语义检测的盲点。

推荐分层：

1. 对标准化文本、题干、答案、few-shot 示例做 exact hash；
2. token/character n-gram + Bloom/倒排索引找长重叠；
3. BM25 找局部复制，embedding 找翻译/改写候选；
4. 数学检查题干、答案和解题模板，代码检查仓库、测试和 AST/标识符；
5. 人工复核相似候选，记录 overlap 类型与阈值；
6. 在每次加入新来源、翻译、合成或改写数据后重跑，而不是只在最终做一次。

先把可疑重叠放进隔离区。常见定义和公共函数签名都可能撞上，抽查时最好把匹配段落的前后文也带出来。还可以把新发布的题单列一组，和[第八篇的时间切片](/LLM-Training-Pipeline-Part8-Distill-Eval/)交叉看。

### 4.11 合成、改写、翻译与结构化增强

合成数据至少分五类：

<div style="overflow-x:auto" markdown="1">

| 类型 | 做法 | 优势 | 风险 |
|---|---|---|---|
| 从零生成 | 给主题、受众和体裁，生成教材/练习 | 可精准补能力与难度 | 幻觉、覆盖受 teacher 知识限制 |
| 源约束改写 | 给原文，清洗或改成百科/问答/教程 | 保留知识广度、改善形式 | teacher 风格同质化、事实漂移 |
| 信息抽取/任务化 | 从文档生成 QA、摘要、知识列表、证明 | 同一知识产生多种监督结构 | 重复放大、答案泄漏 |
| 翻译/跨语言迁移 | 高资源语言到低资源语言 | 补长尾语言与平行信号 | 翻译腔、文化替代、名称错误 |
| 蒸馏轨迹 | teacher 生成推理/代码/工具轨迹 | 传递任务策略 | 错误链条、不可验证步骤、teacher imprint |

</div>

Phi-1 并非「只靠合成数据」：其报告组合约 6B 筛选后的代码相关文本和约 1B synthetic textbook/exercise token。[Cosmopedia](https://huggingface.co/blog/cosmopedia)公开版本包含超过 3,000 万文件、约 25B token，由 Mixtral-8x7B 生成；官方也明确提示合成内容可能包含幻觉。[WRAP](https://arxiv.org/abs/2401.16380)以不同风格改写 C4，并报告在其设置中约 3× 的学习效率提升。Nemotron-CC 的 6.3T token 中约 1.9T 为合成数据，低质量内容做 Wikipedia-style rewrite，高质量内容做 QA/知识提取等多视角增强。

每条合成样本必须保留 `parent_id`、teacher/checkpoint、prompt/template、sampling 参数、seed 和 verifier 结果；对源文做 factual entailment/实体数字一致性检查，对代码运行测试，对数学验证最终答案；之后重新过 PII、安全、污染、exact/semantic dedup。抽样检查模板泄漏、固定开场、长度分布和 teacher 特有措辞。真实数据与合成数据混合通常比封闭递归生成更稳健；不要让下一代模型只学习上一代模型的分布。

### 4.12 数据选择、配比、课程与重复

[Llama 3 §3.1.2](https://arxiv.org/pdf/2407.21783#page=6) 报告通用知识、数学与推理、代码和多语言约占 50%、25%、17% 和 8%。如果想让代码占 17%，先按目标 token 总量乘 0.17，再除以去重后可用的代码 token 数。这个商给出计划曝光的平均轮数。若某类优质仓库已经被合成数据反复引用，还得把这些派生样本连回去看。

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

实用流程是：先用人工/政策约束给可行域；再用 DSIR/DoReMi/RegMix 等产生候选；用相同架构、token、超参和多个 seed 的小模型比较；最后在较大 checkpoint 的 continued training 上复核。代理实验并非永远可靠：[DataDecide](https://arxiv.org/abs/2504.11393)在 25 个 corpus、多个尺度和 seed 上发现，小模型/连续指标能以很低成本预测不少比较，但预测能力依任务和尺度变化，不能只跑一个 150M 模型就宣布大模型最优配比。

多 epoch 也不是「四遍以内等同新数据」的定律。[Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)在最高 9B 参数、900B training tokens 的实验范围内发现，固定算力时最多约 4 epoch 的重复对 loss 影响很小，之后重复 token 的边际价值衰减；后续研究指出可重复程度还依赖数据集大小和分布。工程上为每个来源记录 effective epochs、重复簇曝光次数与 curriculum，而不是只看全局 token 数。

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

假设抓到了三个版本。

1. **`c-u101`（原版手册页）**：包含完整正文与一张 3 行单位换算表（`1 bar = 100 kPa`、`1 in = 25.4 mm`、`1 ft = 0.3048 m`），以及常规导航栏；
2. **`c-u102`（转载镜像页）**：表格内容与 `c-u101` 完全相同，外层换了一套博客侧栏与免责声明；
3. **`c-u103`（修订版）** 在表尾补了一句“标准大气压 `1 atm = 101.325 kPa`，比 `1 bar` 高 1.325%”。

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

回到开头那张单位换算表。如果现在有两套解析器，我会先把它们跑在同一批网页上。按 URL 分成两边都保留、只有 A 保留、只有 B 保留、两边都丢弃四组。后面三组往往比随机翻几百页保留下来的优质文本更能解释召回差在哪。

接下来把两个问题分开。固定网页集合，只换抽取内容，量表头、单位、单元格对应关系能保住多少。再各自跑完整条过滤链，固定训练 token 数比较模型，另报两边实际用了多少独立网页和多少次重复。第一组问谁读得准，第二组问整条配方值不值。

[开头那篇论文的表 3](https://arxiv.org/pdf/2602.19548#page=6)给了一个很有用的对照。拿 20% 的 CC-Tables 混 80% 的 DCLM-Baseline，在同一档 7B-1x 实验里，三种抽取器的 WikiTQ 平均分依次是 11.9（resiliparse）、3.7（trafilatura）、1.6（jusText）。最高和最低相差 10.3 个点。表里还有一个完全不加 CC-Tables 的对照，但它跑的是 7B-2x。我会先看这三个同预算的结果。前面 Nemotron-CC 用 jusText 多收了不少网页，到这里在表格问答上得分最低。两个实验优化的东西确实不同。

![从同一批网页到目标尺度复测](https://raw.githubusercontent.com/kakack/kakack.github.io/master/_images/20260813-6.png)

*图 7：小模型先排除明显不合适的选项，留下少数候选在目标 checkpoint 上继续验证。*

代理实验里我会留几条曲线。选项题正确率不动时，先看正确项相对干扰项的对数似然。换几个 seed，看看差值是不是经常变号。再把通用文本、代码和小语种分开看，表格问答的提升有没有挤掉其他能力。开发集能反复用，最终留出的题等配方定下来再跑。

即使小模型的排名很稳，放到大模型上收益也可能消失。[Llama 3 团队的退火实验](/LLM-Training-Pipeline-Part3-Midtraining/)里，同一批数学数据对 8B 很管用，到了 405B，增益就小得可以忽略了。我会从同一个目标 checkpoint 分两支，保留相同学习率日程和训练长度，只改候选数据，再做一次短跑。

真要开训前，我还想看一条很普通的日志。让训练任务在第十次更新后保存，继续跑一步，记下每个副本拿到的文档、位置和标签。另起进程从那份快照恢复，再读一步。两边的第十一批对不对得上？找到那条 `c-u103`，从打包后的 token 反解回去，那句“换算关系见下表”后面，表还在不在？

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
