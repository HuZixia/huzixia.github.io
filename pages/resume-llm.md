---
layout: resume
title: 个人简历 · 大模型算法
description: 胡紫霞 · 大模型应用 / Agent 方向简历
keywords: 大模型, LLM, Agent, RAG, 微调, LoRA, SFT, LangGraph, Function Calling, Prompt, 多模态
comments: false
copyright: false
permalink: /resume-llm/
visit-stat: hidden
mermaid: false
sequence: false
flow: false
mathjax: false
mindmap: false
mindmap2: false
print_role: 大模型算法工程师 / LLM 应用与 Agent
print_title: 个人简历 · 大模型算法
---

<div align="center">

:woman_technologist: <strong>Hi 👋 there, I'm</strong> <strong><a href="https://huzixia.github.io/">huzixia</a></strong> <img height="30" src="../images/work.gif" />

<div>&nbsp;</div>

  <!-- dynamic typing effect 动态打字效果 -->
  <div>
    <a href="https://huzixia.github.io/">
      <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&pause=1000&width=435&lines=console.log(%22Hello%2C%20World%22);胡同学祝您心想事成!&center=true&size=27" />
    </a>
  </div>
  <!-- profile logo 个人资料徽标 -->
  <div>
    <a href="https://huzixia.github.io/"><img src="https://img.shields.io/badge/Website-博客-orange" /></a>&emsp;
    <a href="https://www.zhihu.com/people/hu-zi-xia-91"><img src="https://img.shields.io/badge/ZhiHu-知乎-blue" /></a>&emsp;
    <a href="https://github.com/HuZixia"><img src="https://img.shields.io/badge/GitHub-code-white" /></a>&emsp;
    <a href="https://www.cnblogs.com/huzixia"><img src="https://img.shields.io/badge/CnBlog-博客园-yellow" /></a>&emsp;

  </div>

</div>

## **求职意向**

<div style="display: flex; justify-content: space-between;">
  <div style="width: 48%; line-height: 1.2; margin: 0;">
    <p><strong>岗位：</strong>大模型算法工程师（应用与 Agent 方向）</p>
  </div>
  <div style="width: 48%; line-height: 1.2; margin: 0;">
    <p><strong>坐标：</strong>北京</p>
  </div>
</div>

---

## **基本信息**

<div style="display: flex; justify-content: space-between;">
  <div style="width: 48%; line-height: 1.2; margin: 0;">
    <p><strong>姓名：</strong>胡紫霞</p>
    <p><strong>电话 / 微信：</strong>17600431688</p>
    <p><strong>邮箱：</strong>zixiahu2024@gmail.com</p>
    <p><strong>英语：</strong>GRE, CET-6</p>
  </div>
  <div style="width: 48%; line-height: 1.2; margin: 0;">
    <p><strong>教育：</strong>中国农业大学 985 硕士</p>
    <p><strong>工龄：</strong>10 年算法研发</p>
    <p><strong>方向：</strong>大模型应用 / Agent 工程</p>
    <p><strong>Code：</strong>MetaGPT 代码贡献者</p>
  </div>
</div>

---

## **核心成果**

<div style="line-height: 1.2; margin: 0;">
  <p><strong>LLM Agent 工程化（2025—至今）：</strong>在量化研究与交易系统中落地 LangGraph 晨会流水线（行业 → 选股 → 报告 → 推送）与独立 chat worker 投研对话；LLM 研判采用固定 JSON Schema、事实核对、禁用确定性措辞、每日 Token 预算、超时熔断与模型不可用降级；累计 550 次调用（模型 382 / 降级 168）、校验无效 0、总成本 $4.55，日均 Token 83 万 → 11 万；可验证判断 1,320 条、已结算 1,174 条，到期按日线收盘结算并保留失败案例。</p>
  <p><strong>微调、RAG 与多模态（2023—2024）：</strong>ChatGLM / LLaMA 的 SFT 全流程（对话清洗标注 → 微调格式构造 → LoRA / P-Tuning V2 / QLoRA → DeepSpeed ZeRO-1/2/3）；RAG 智能客服（LangChain + ChromaDB + 关键词 / 向量 / CrossEncoder 重排 + Function Calling），支持 PDF 表格 OCR 与 GPT-4V 表格问答；按 Function Calling 的 Slot 级 F1 与文本 BLEU 双口径评估；多 Agent 协作的视频生成流水线（SD / DALL-E / 通义万相 + TTS + Moviepy）。</p>
  <p><strong>业务落地与工程底盘（2016—2025）：</strong>10 年算法工程，累计上线 100+ 次模型迭代；信贷智能路由榕树放款增量超 2 亿元、提现累计增量超 600 万元；推荐侧店长直聘 / BOSS 直聘 B/C 端 DAU 10 万→40 万 / 20 万→80 万、80 万→100 万 / 150 万→200 万，转化率 +100% / +150%、+30% / +50%。</p>
</div>

---

## **核心能力**

<div style="line-height: 1.2; margin: 0;">
  <p><strong>大模型微调与训练：</strong>SFT 数据构造（历史对话清洗 / 标注 / 指令格式）、LoRA / QLoRA / P-Tuning V2 / PEFT、DeepSpeed ZeRO-1/2/3 分布式训练与显存优化、超参调优；评估口径为 Function Calling 的 Slot 级 F1、文本 BLEU、准确率 / 召回率。</p>
  <p><strong>RAG 与知识接入：</strong>LangChain 编排、ChromaDB 向量库、Text Embedding、关键词 + 向量 + CrossEncoder 三级检索与重排、Function Calling；PDF 表格经 OCR / GPT-4V 解析后向量化检索或直接问答。</p>
  <p><strong>Agent 工程化：</strong>LangGraph 多节点编排（晨会流水线 + 独立 chat worker）、结构化输出（固定 JSON Schema）、事实核对与禁用确定性措辞、每日 Token 预算与成本控制（日均 83 万 → 11 万）、超时熔断与模型不可用降级、可验证判断到期结算（1,320 条 / 已结算 1,174 条）。</p>
  <p><strong>模型服务与数据工程：</strong>FastAPI / Starlette 服务化、Web 只读线程与执行层隔离、SQLite WAL 任务队列、MySQL / Parquet / mmap 数据管道、约 5.1 万行 Python、单测 860+；Hive / Hadoop / Spark / Flink 与特征仓库、BI 指标体系。</p>
</div>

---

## **专业技能**

<div style="line-height: 1.2; margin: 0;">
  <p><strong>大模型与 Agent（核心）：</strong>LoRA / QLoRA / P-Tuning V2 / PEFT / SFT 微调与 DeepSpeed（ZeRO-1/2/3）分布式训练；RAG（LangChain / ChromaDB、关键词 + 向量 + CrossEncoder 重排）、Function Calling、LangGraph Agent 编排；Prompt 设计与记忆机制；Slot 级 F1 / 文本 BLEU 双口径评估。</p>
  <p><strong>多模态与生成：</strong>Stable Diffusion / DALL-E / 通义万相 / TTS / Moviepy 视频生成流水线，多 Agent 协作与角色 / 内容前后一致性（Prompt 记忆）。</p>
  <p><strong>工程与数据：</strong>熟练 Python、SQL、Shell、Scala、Java；Flask / FastAPI / Starlette 服务化；Polars / Pandas / Parquet / mmap 高性能数据管道、多进程与缓存优化；Hive / Hadoop / Spark / Flink、特征仓库、BI 指标体系。</p>
  <p><strong>机器学习与决策（加分）：</strong>推荐全链路（召回 / 排序 / 重排；XGBoost / DeepFM / MMoE / PLE）、多目标建模与 A/B 实验；LightGBM 量化建模与 Walk-Forward / PIT / HAC 验证纪律。</p>
</div>

---

## **专业证书**

<div style="display: flex; justify-content: space-between;">
  <div style="width: 48%; line-height: 1.2; margin: 0;">
    <p><strong>大模型：</strong>人工智能—大模型与 AIGC（高级）</p>
    <p><strong>大数据：</strong>工信部大数据分析师（高级）</p>
  </div>
  <div style="width: 48%; line-height: 1.2; margin: 0;">
    <p><strong>Agent：</strong>AI Agent Developer 证书</p>
    <p><strong>Microsoft：</strong>AI Applied Skills 证书</p>
  </div>
</div>

---

## **工作经历**

<style>
p { margin-bottom: 0.8em; }
</style>

<div style="display: flex; justify-content: space-between;">
    <p style="font-size: 20px;"><strong>资深算法工程师 — 北京自由域智能科技有限公司</strong></p>
    <p style="font-size: 20px;"><strong>2025 — 至今</strong></p>
</div>

负责 A 股量化投研与系统落地，独立完成四个项目；其中 LLM Agent 是贯穿研究、复盘与交易研判的一层：LangGraph 晨会流水线、独立 chat worker 投研对话、交易侧结构化研判与可验证判断结算。工程底座为 FastAPI / MySQL / SQLite WAL / 多进程与自研回测框架，具备把 Agent 做到“有预算、有校验、有降级、可结算”的落地能力。

### 项目一：量化系统（Agent 编排与投研对话）

- **项目技术：** FastAPI + Uvicorn + Jinja2/Tailwind/Alpine + LangGraph + QMT（共享内存 / HTTP / miniQMT）+ MySQL + APScheduler + 策略注册中心 + 三层账本隔离 + YAML 热加载 + 多级告警
- **项目简介：** 面向模拟盘验证与实盘接入的 AI 量化工作台，集成实盘监控、回测、复盘、投研对话、晨会分析、系统状态六大模块，注册 8 组 22 个策略；以“同一策略签名、同一评估器、单一状态契约”保证主循环 / 回测 / Walk-Forward 口径一致。
- **职责描述：**
  - **Agent 编排：** LangGraph 晨会流水线（行业 → 选股 → 报告 → 推送），节点间共享同一份状态契约；独立 chat worker 承载投研对话，与 Web 只读线程隔离，长任务不阻塞页面。
  - **进程与任务边界：** Web 与执行层解耦：调度 / 引擎 / 研究 / 数据各自独立进程，任务经 SQLite WAL 队列分发；状态单一契约落盘、Web 只读，Web 退出不影响引擎与调度。
  - **策略与复盘：** 策略统一签名注册，主循环 / 回测 / Walk-Forward 四条链路共用同一评估器（8 组 22 个策略）；Brinson 归因、Walk-Forward 过拟合检测与 7 张质量卡 / 样本门槛漏斗。

---

### 项目二：量化交易（LLM 研判 Agent）

- **项目技术：** Python + Starlette/Uvicorn + Jinja2 + SQLite（WAL）+ QMT HTTP / 东财 / 新浪多源 + 跨市场外盘 + 因果缠论结构 + LLM Agent + 事务化账本 + 逐 bar 回放 + 成本/滑点撮合
- **项目简介：** 盘中盯盘与纸面执行层：覆盖盘面监测、A 股与跨市场外盘对比、指数 / 板块 / 个股结构、事件告警、LLM 研判与纸面交易；以“事实 / 规则信号 / 模型判断”三层区分与可验证判断结算为核心纪律。
- **职责描述：**
  - **Agent 研判：** 固定 JSON Schema、事实核对、禁用确定性措辞、每日 Token 预算、超时熔断、模型不可用降级规则；输出三情景与可验证判断，到期按日线收盘结算并保留失败案例。
  - **运行数据：** 累计 550 次调用（模型 382 / 降级 168）、校验无效 0、总成本 $4.55；日均 Token 83 万 → 11 万；可验证判断 1,320 条、已结算 1,174 条。
  - **运行时与采集：** 单进程 Runtime（采集 / 分析守护线程 + Web 只读线程）；30s 一轮采集，QMT 主源约 1.9s 拉全市场快照、东财 / 新浪回退，多级缓存 + K 线增量幂等写入；交易日 5m / 30m K 线走齐率 100%。
  - **交易引擎与账本：** 分层决策 + 5 个带声明的策略；账本单事务、幂等键、订单状态机与冻结、T+1 库存分离、重启恢复；信号收盘决策、下一根 K 线成交，滑点 / 参与上限 / 一字涨跌停 / 部分成交 / 冲突保守。

---

### 项目三：量化模型

- **项目技术：** LightGBM + Walk-Forward/Embargo + 不可变发布快照（PIT） + 成本阶梯 / 块自助 CI / HAC 检验 + 跨资产动量轮动 + 多进程数据工程（parquet 按年分片 / mmap） + 输入指纹增量调度 + 9 页静态看板
- **项目简介：** 一条命令完成“数据清洗 → 特征工程 → 三模型 walk-forward 训练 → 预测发布 → 归因复盘 → 9 页静态看板”；核心设计是“口径完整、证据分级”，严格区分回测、样本外、滚动模拟盘与真实资金实盘。
- **职责描述：**
  - **个股模型：** 全 A 横截面 LightGBM 排序，逐折样本外 IC 0.144 / ICIR 1.03（t=32.6）；102 个非重叠 20 日批次年化净超额 +14.2% / IR 0.92。
  - **跨资产与择时：** 5 只 ETF 动量轮动 dev 选参 / val 一次性验证，val 年化超额 +14.64%（95%CI [4.58%, 25.60%]）；大盘择时 2021-04→2026-11 净值 +14.0% vs 沪深300 −21.2%（超额 +35.2pp）。

---

### 项目四：量化看板

- **项目技术：** Python（Polars / Pandas / Flask / LightGBM） + Parquet 分层缓存 + Rank-IC/ICIR 多因子框架 + 三重障碍标签 + Walk-Forward + 声明式 DAG / fail-closed 质量门禁 + 原生 JS / ECharts
- **项目简介：** A 股量化研究与每日决策看板，收盘后一条命令完成“数据体检 → 15 任务全链刷新 → 模型重训与评分 → 页面预建 → 质量门禁”，提供大盘择时、板块轮动、热点预测、全市场选股、个股五维评分、持仓诊断、业绩归因、ETF 轮动九大视图。
- **职责描述：**
  - **质量门禁：** 声明式 DAG + fail-closed 门禁，任一数据体检不通过即中止发布，避免坏数据进入模型与页面。
  - **选股与评分：** 每日约 5200 只评分快照冻结留档；五维评分权重由 Rank-IC → ICIR 回测动态生成，叠加无前视信号胜率（8218 只 / 11.97 万确认事件，1 买 20 日 63.7%）。

---

<div style="display: flex; justify-content: space-between;">
    <p style="font-size: 20px;"><strong>资深算法工程师 — 百融云创科技股份有限公司 — 杰出贡献奖</strong></p>
    <p style="font-size: 20px;"><strong>2024 — 2025</strong></p>
</div>

在百融云创信贷云业务线，负责榕树与场景金融等核心渠道的机构智能路由，从 0 到 1 完成撞库、进件、提现全流程的算法设计与优化，并主导智能营销系统方案设计（大模型文案生成与精准触达）；核心增量：榕树放款增量超 2 亿元、提现路由累计增量超 600 万元。

### 项目一：智能营销（大模型文案）

- **项目技术：** 大模型微调 + 用户画像 + 营销文案生成 + 推荐算法 + 闭环运营链路（内容生成 → 推送 → 效果反馈）
- **项目简介：** 场景撞库环节的推荐算法方案与后续智能营销短信方案（大模型微调 + 用户画像文案生成）的设计与落地推进。
- **职责描述：**
  - **智能营销：** 设计大模型驱动的个性化短信方案（模型微调 + 用户画像文案生成），搭建“内容生成 → 推送 → 效果反馈”闭环，验证大模型在营销文案与精准触达上的应用价值。
  - **整体撞库：** 设计场景整体撞库环节的推荐算法方案，联动产品 / 运营 / 研发推进落地；优化模型耗时与特征存储方式。

---

### 项目二：进件路由与提现路由（业务落地）

- **项目技术：** 多目标学习（MTL） + 推荐系统 + 智能路由机制 + 特征工程 + A/B 实验 + 流量精细化分配算法
- **项目简介：** 20+ 进件渠道的智能分发与提现环节的个性化产品推荐，通过多目标模型、路由机制与分层 A/B，把流量分配给最合适的机构与产品。
- **职责描述：**
  - **推荐系统搭建：** 主导进件与提现两条链路的推荐系统从 0 到 1，打通“训练 → 发布 → 上线 → 校验”闭环，累计上线 100+ 次模型迭代。
  - **特征与模型：** 开发特征 1000+（集团 DTS / pid 维度统计 / 风控类 / 实时特征），10+ 个多目标模型全链路优化。
  - **效果：** 单渠道人均放款 +3%~5%、最优渠道 +30%，榕树放款增量超 2 亿元、提现累计增量超 600 万元；VIVO 人均毛利 +61.42%、钱小乐人均放款 +23.59%。

---

<div style="display: flex; justify-content: space-between;">
    <p style="font-size: 20px;"><strong>高级算法工程师 — 北京海纳金川科技有限公司</strong></p>
    <p style="font-size: 20px;"><strong>2023 — 2024</strong></p>
</div>

负责将大模型应用到实际项目，涵盖大模型微调、智能客服、视频生成与专家系统，聚焦智能化水平、内容生成能力与用户体验的提升。

### 项目一：模型微调

- **项目技术：** ChatGLM + LLaMA + SFT + LoRA + P-Tuning V2 + QLoRA + DeepSpeed
- **项目简介：** 为提升智能客服的响应效率与准确性，针对用户数据对大模型做微调：用 LoRA、P-Tuning V2、QLoRA 优化 ChatGLM 与 LLaMA，按 BLEU、准确率、召回率、F1 评估效果，并结合 DeepSpeed 做训练加速与显存优化。
- **职责描述：**
  - **数据处理：** 收集整理历史对话数据，清洗标注并构建微调格式数据集。
  - **模型微调：** 适配 LoRA（降低可训练参数量）、P-Tuning V2、QLoRA（降低模型参数量），调整超参训练；集成 DeepSpeed 尝试 ZeRO-1/2/3，分解 optimizer states、gradients、weights，在有限显存下训练更大模型。
  - **模型评估：** Function Calling 每个参数（Slot）按准确率 / 召回率 / F1 评估，文本回复按 BLEU 评估。

---

### 项目二：智能客服

- **项目技术：** RAG + LangChain + Function Calling + Text Embedding + Chromadb + ChatGLM + GPT-4V
- **项目简介：** 基于大语言模型的智能客服系统：构建常见问题、操作指南、服务流程知识库，用 RAG 检索并结合排序模型提升检索效率与回复质量，支持表格信息处理。
- **职责描述：**
  - **系统设计：** 设计整体架构、模块与数据流，选型并配置大模型，集成各功能组件。
  - **知识库构建：** 收集整理存储知识信息（常见问题、操作指南、服务流程），保证准确性与及时更新。
  - **RAG 集成：** 关键词检索 + 向量检索 + 排序模型从知识库取参考答案，与用户输入一并送入大模型生成回复。
  - **表格处理：** PDF 表格经 OCR 提取或 GPT-4V 生成描述后向量化检索，或用 GPT-4V API 做表格问答。

---

### 项目三：视频生成

- **项目技术：** Agent + Stable Diffusion + DALL-E + 通义万相 + TTS + Prompt + Moviepy + ChatGLM
- **项目简介：** 多模态大模型 + Agent 协作的视频生成系统，支持文本生成视频、文字 + 图片生成视频、文字 + 现有视频生成新视频；SD / DALL-E / 通义万相出图，TTS 配音，Moviepy 合成。
- **职责描述：**
  - **系统开发：** 设计文字 / 语音 / 音乐 / 图像 / 视频模块并集成，保证功能齐全与生成效率。
  - **Agent 协作：** 多 Agent 协作编排 workflow，减少模块衔接的延迟与错误。
  - **前后一致：** 在 Prompt 上微调并加入记忆功能，增强前后图片的角色一致性与内容连贯性。

---

<div style="display: flex; justify-content: space-between;">
    <p style="font-size: 20px;"><strong>高级算法工程师 — 北京华品博睿网络技术有限公司 — 优秀员工奖</strong></p>
    <p style="font-size: 20px;"><strong>2018 — 2023</strong></p>
</div>

在招聘平台任职期间，负责店长直聘、BOSS 直聘、蓝领交付三大业务线的推荐系统建设与优化，涵盖召回、粗排、精排、重排完整链路；通过模型架构设计、样本体系构建、特征工程与精细化增长策略，实现核心业务指标规模化提升。该阶段沉淀的大规模样本、特征与多目标建模能力，是后续做微调数据与 Agent 评估的方法论基础。

- 店长直聘 B 端 DAU 10 万→40 万、C 端 20 万→80 万，B/C 两端转化率提升超 100% / 150%；
- BOSS 直聘蓝领 B 端 DAU 80 万→100 万、C 端 150 万→200 万，B/C 两端转化率提升超 30% / 50%；
- 蓝领交付日均 20 万条线索分配，入职转化率提升 100% 以上。

### 项目一：重排算法

- **项目技术：** MTL + PSO + CEM + PointWise + PairWise + 级联模型 + 融合模型 + (1+1)-ES + RL + DDPG
- **项目简介：** 多目标融合的全局寻优与个性化寻优：MTL 融合查看、开聊、回复、达成、拒绝等目标；PSO / CEM 做离线与在线寻优；级联 / 融合模型做个性化寻优，并结合进化策略与强化学习。
- **职责描述：**
  - **寻优与融合：** PSO 离线寻优、CEM 在线寻优（只定义策略参数与 reward）；级联模型（PLE + DeepFM）主次模型解耦、帕累托融合、DDPG 强化学习与 (1+1)-ES。
  - **效果：** PLE + DeepFM pointwise 级联使同三级类曝光占比 +9.94%，pairwise 级联 +15.77%、item 平均曝光 −3.21%，均已上线。

---

### 项目二：排序与召回

- **项目技术：** XGBoost + DeepFM + Focal Loss + MMoE + PLE + ESMM + TFRA + ALS / Item2Vec / Swing / Mind / U2U2I / U2I2I
- **项目简介：** 排序层用 XGBoost / DeepFM + Focal Loss 与 MMoE / PLE 多任务框架优化多目标排序；召回层用 ALS、Content、Item2Vec、Swing、Mind 等多路向量召回并做融合。
- **职责描述：**
  - **排序：** 样本权重按样本比例与离线指标调优（list:det:add:chat:succ = 1:1:3:9:27:81），Focal Loss 处理类别不平衡；ESMM / MMoE / PLE 多任务；TFRA 动态嵌入。
  - **召回：** 相似物品召回 5 代迭代（ALS → 内容相似 → 融合 → Job2Vec 属性），Item2Vec / Job2Vec / Expect2Vec / Swing 多路线并行并全量上线。
  - **效果：** 蓝领 F1 排序一期线上人均查看 +10.31%、达成 +8.38%；多轮迭代后达成稳定在 +6%~7%。

---

### 项目三：样本与特征

- **项目技术：** Hive + Hadoop + Spark + Flink + Pearson Correlation + SHAP + XGB 特征重要性 + Label
- **项目简介：** 基于曝光 / 特征 / 行为日志构建清洗与 ETL，规范样本标签，挖掘特征并做特征选择与 BI 指标体系建设。
- **职责描述：**
  - **样本与特征：** 规范正负向行为标签，挖掘 1500+ 特征（B/C 端属性、交叉、内容、统计、行为、序列、时间、距离、相似度、活跃度）。
  - **特征选择与监控：** XGB 重要性 / 皮尔逊 / 排列重要性 / SHAP 去冗余；小时级特征监控（零值率 / 默认值率 / 异常值率）与线上线下分数一致性校验。

---

<div style="display: flex; justify-content: space-between;">
    <p style="font-size: 20px;"><strong>算法工程师 — 必要科技有限公司</strong></p>
    <p style="font-size: 20px;"><strong>2016 — 2018</strong></p>
</div>

担任电商平台算法工程师，负责用户画像、数据分析及推荐系统的设计与优化：通过精准画像与数据分析优化推荐算法和个性化策略，按用户标签做精准营销，提升购买率、减少流失率。

- **推荐系统：** GBDT + LR 建模，类别特征 one-hot、连续特征分桶归一化；商品点击率 +35%、购买转化 +25%、人均浏览时长 +15%。
- **用户画像：** XGBoost / LR 预测用户属性并打标签（预流失、夜猫子、单身一族、美妆达人等），精准营销贡献销售额 30%、预流失挽回率 +20%。

---

## **教育信息**

<div style="display: flex; justify-content: space-between;">
    <p><strong>中国农业大学</strong> · 985 · 硕士 · 预防兽医学</p>
    <p><strong>2014 — 2016</strong></p>
</div>

<div style="display: flex; justify-content: space-between;">
    <p><strong>安徽农业大学</strong> · 学士 · 动物医学（本科期间修读财务管理双学位）</p>
    <p><strong>2010 — 2014</strong></p>
</div>

---

## **荣誉奖项**

<div style="display: flex; justify-content: space-between;">
  <div style="line-height: 1.2; margin: 0;">
    <p><strong>AI创客松：</strong>Multi-Agent for X 最佳人气奖（阿里云 & 魔搭社区 & Datawhale）</p>
    <p><strong>开源社区：</strong>动手学 AI 视频生成 最佳视频奖（Datawhale & 奇想星球）</p>
    <p><strong>企业荣誉：</strong>多次荣获企业年度 A 级绩效奖、杰出贡献奖、季度之星</p>
    <p><strong>学校荣誉：</strong>多次荣获国家奖学金、国家励志奖学金等</p>
  </div>
</div>

---

## **写在最后**

十年算法，从推荐 / 多目标寻优，到信贷智能路由，再到大模型微调、RAG 与 Agent 工程化 —— 主线一直是“把模型能力做成可验收的线上收益”。期待大模型应用 / Agent 方向的机会。
