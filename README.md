# Tech-Doc Multi-Agent RAG

面向复杂科技文献与技术手册的**高精度混合检索与自适应 Multi-Agent 问答系统**，内置完整 V0 → V1 → V2 消融评测流水线、标准 MCP Server 与 Streamlit 对比演示界面，并针对 **8GB 消费级显存（RTX 5060 Ti）** 进行本地化推理优化。

## 核心架构与设计亮点

1. **评测驱动的渐进式演进（V0 → V1 → V2）**：
   - **V0 Baseline**：PyMuPDF 纯文本提取 + 定长分块 + 纯稠密向量检索（嵌入式 Qdrant，免 Docker）。
   - **V1 Hybrid RAG**：默认 PyMuPDF 提取 + **`[ref_start, appendix_start)` 参考文献区间精准挖除**（在剥离约 22.5 万字符参考文献噪声的同时 100% 保留后置附录，同时支持优先加载 `data/parsed/` 下的 MinerU Markdown 产物）+ Markdown 标题/表格感知的 **Parent-Child 父子分块** + **BM25（中英技术标识混合分词）& BGE-M3 稠密检索 + RRF 融合 + FP16 BGE-Reranker-v2-m3 重排**。
   - **V2 Adaptive Agent**：基于 **LangGraph** 拆解查询并轮询合并结果，按来源选择证据，结合证据评估、定向补检、AST 多算式计算和自适应快慢路由生成回答。
2. **标准工具协议与安全沙箱**：基于官方 `FastMCP` 将混合检索与 AST 白名单算式求值器封装为标准 **MCP Server**（拒绝 `eval()` 注入风险）。
3. **8GB 显存友好**：本地 `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` 全程 FP16 推理，合计显存占用仅 ~2.5GB；LLM 生成端采用 OpenAI 兼容接口，支持在云端 API 与私有化 `vLLM` 部署之间一键切换。

## V2 Adaptive Agent 架构图

```mermaid
flowchart LR
    Q["User Query"] --> Plan["Adaptive Planner<br/>Complexity Routing & Sub-Query Decomposition"]
    Plan --> Ret["Multi-Query Hybrid Retrieval<br/>BM25 + BGE-M3 + RRF + BGE-Reranker<br/>Round-Robin Merge"]
    Ret -->|"Single-Hop & High Confidence (Fast Path)"| AnsFast["Answer Generation + Citations"]
    Ret -->|"Multi-Hop / Comparative / Low Confidence (Slow Path)"| Grade["Evidence Grader<br/>Missing-Info Detection & Formula Extraction"]
    Grade -->|"Insufficient & Retry < Max"| Rewrite["Targeted Rewrite<br/>Focused Bilingual Sub-Queries"]
    Rewrite --> Ret
    Grade -->|"Sufficient / Out-of-Scope"| Calc["AST Safe Calculator / MCP Tool"]
    Calc --> Ans["Answer Generation + Citations"]
```

V2 在多查询或补检时优先保留各子查询的首条结果和评估器标记的有效证据，再优先覆盖不同来源。评估和回答共用最多 8 个去重父块。评估器围绕命中子块读取最多 700 个字符，生成器读取完整父块。

评估器通过 `calc_expressions` 返回独立算式数组。执行结果逐条保存在 `trace.calculations`，每条包含 `expression` 和 `result` 或 `error`。只有成功结果进入回答提示。旧的单算式字段 `calc_expression` 仍可用。

## 消融实验结果（15 篇主流 LLM/RL/RAG/Agent 论文，人工审计 102 题基准）

在[人工审计后的 102 题基准](data/eval/arxiv_bench_clean_102.jsonl)上，V2 答对 **100/102 题（98.0%）**，比启用重排的 V1 多答对 3 题。两道错题均为综合推理与计算题。四个版本的结果来自同一次评测（`eval_20261228_180242.json`）。

| 版本 | 核心改动 | Source Hit@5 | MRR@5 | Keyword Recall | Judge Acc | Fast Path % | P50 / P95 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0 Baseline** | PyMuPDF + 定长分块 + 纯 Dense | 98.9% | 0.963 | 76.1% | 77.5% | - | 1.16 / 2.06 |
| **V1-a (No Rerank)** | + 参考文献精准挖除 + 父子分块 + BM25 + RRF | 98.9% | 0.956 | 85.6% | 94.1% | - | 1.16 / 2.28 |
| **V1-b (+Reranker)** | + FP16 `bge-reranker-v2-m3` 重排 | 98.9% | 0.977 | 88.4% | 95.1% | - | 1.34 / 2.51 |
| **V2 Adaptive Agent** | + LangGraph 拆解与补检 + 证据保留 + 自适应快慢路 + AST 多算式计算 | **100.0%** | **0.989** | **89.6%** | **98.0%** | 39.2% | 2.50 / 6.72 |

Source Hit@5 和 MRR@5 只统计有 `expected_source` 标注的 88 题，按原始召回顺序检查前 5 个片段，同一论文的多个片段分别占位。首次匹配目标来源的排名为 r 时，该题分别计 1 和 1/r，前 5 个片段均未命中则两项都计 0。14 道无来源标注的拒答题仍参与全部 102 题的答案评测。

### 分题型准确率拆解（102 题）

| 题型 | 题数 | V0 | V1 (无重排) | V1 (+Reranker) | V2 Adaptive Agent | V2 − V0（百分点） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop`（单跳事实） | 38 | 78.9% | 94.7% | 94.7% | **100.0%** | +21.1 |
| `table_extract`（表格/参数提取） | 22 | 81.8% | 100.0% | 100.0% | **100.0%** | +18.2 |
| `multi_hop_calc`（综合推理与计算） | 28 | 60.7% | 85.7% | 89.3% | **92.9%** | +32.1 |
| `unanswerable`（高迷惑对抗拒答） | 14 | 100.0% | 100.0% | 100.0% | **100.0%** | 0.0 |

百分点差值按各题型的答对题数计算，最后四舍五入。历史误差分析见 [迭代日志](docs/badcase_log.md)。

### 独立跨论文评测（24 题）

[跨论文题集](data/eval/arxiv_cross_paper_24.jsonl) 使用相同的 15 篇论文，单独运行和报告结果。16 题需要两篇论文，8 题需要三篇论文。跨论文计算、方法比较和综合应用各 8 题。部分题目需要从第一篇论文识别使用的方法，再查找该方法的原论文。

新版 V2 在 **24/24 题**的前 5 个片段中找齐了必要论文，最终答对 **18/24 题（75.0%）**。其中，两篇论文题答对 13/16 题，三篇论文题答对 5/8 题。

| 版本 | All-Source Hit@5 | Source Recall@5 | MRR@5 | Keyword Recall | Judge Acc | P50 / P95 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| V0 Baseline | 33.3% | 68.8% | 0.951 | 48.5% | 4.2% | 2.42 / 4.32 |
| V1-a (No Rerank) | 29.2% | 61.8% | 0.924 | 48.8% | 12.5% | 2.47 / 4.99 |
| V1-b (+Reranker) | 45.8% | 71.5% | 0.951 | 54.0% | 29.2% | 3.53 / 5.32 |
| V2 优化前 | 62.5% | 82.6% | 0.958 | 77.9% | 58.3% | 9.93 / 13.05 |
| **V2 优化后** | **100.0%** | **100.0%** | 0.938 | **84.8%** | **75.0%** | 8.80 / 11.38 |

前四行来自首次评测（`eval_20261228_165328.json`）。调整来源均衡、证据保留、评估器输入和多算式计算后，仅对 V2 复测了相同的 24 题（`eval_20261228_173653.json`）。各版本的 Source Hit@5 均为 100.0%，两次 V2 的 Fast Path 占比均为 0.0%。

#### 跨论文分题型准确率（Judge Acc）

| 题型 | 题数 | V0 | V1 (无重排) | V1 (+Reranker) | V2 优化前 | V2 优化后 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 跨论文计算 | 8 | 0.0% | 12.5% | 12.5% | 37.5% | **75.0%** |
| 方法比较 | 8 | 0.0% | 0.0% | 12.5% | 87.5% | **87.5%** |
| 综合应用 | 8 | 12.5% | 25.0% | 62.5% | 50.0% | **62.5%** |

#### 来源标注与计分规则

`expected_sources` 数组中的论文均为必要来源，可填写完整文件名或 arXiv 编号。旧题的 `expected_source` 单字符串仍然有效。`evidence` 中的 `source`、`page` 和 `anchor` 记录每项证据的文件名、从 1 开始的 PDF 页码和定位短语。检索和回答只接收问题文本。

| 指标 | 统计规则 |
| --- | --- |
| All-Source Hit@5 | 前 5 个片段包含全部必要论文的题目占比 |
| Source Recall@5 | 每题命中的不同必要论文数除以该题必要论文总数，再对题目取平均 |
| Source Hit@5 / MRR@5 | 命中任一必要论文即计 1，倒数排名取首次命中位置 |

重复片段照常占用排名，同一论文只计一次覆盖。例如，某题需要 A、B、C 三篇论文，前五个片段来自 A、A、B、D、B，第六个才来自 C。该题的 All-Source Hit@5 为 0，Source Recall@5 为 2/3，逐题记录中的 `missing_sources` 为 C。前两项指标只统计多来源题。

来源命中只能验证召回了哪些论文。开启 `--use-judge` 后，裁判还会检查回答是否涵盖各篇的必要事实及其推导或比较。逐条核查原文可运行 `pytest tests/test_cross_paper_eval.py -v`，未下载完整 PDF 语料时会跳过页码核验。

## 快速开始（Linux / WSL2 + Conda + RTX 5060 Ti 8GB）

### 1. 创建环境并安装依赖
```bash
conda create -n doc-agent python=3.11 -y
conda activate doc-agent

# 安装适配 Blackwell (sm_120) 的 PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 安装核心、本地模型、Agent 与可选 UI 依赖
pip install -e ".[local-models,agent,ui]"
```

### 2. 配置环境变量并体检
```bash
cp .env.example .env
# 编辑 .env 填入 OpenAI 兼容的 LLM_API_KEY（支持 DeepSeek / Qwen / 本地 vLLM）
python scripts/check_env.py
```

### 3. 下载论文语料并构建索引
```bash
# 一键拉取 15 篇主流 LLM / RL / RAG / Agent 经典 arXiv 论文
python scripts/download_arxiv_papers.py --all

# 构建 V0 与 V1 索引（V1 自动剥离 References 噪声段）
python -m doc_agent.pipelines.v0_baseline ingest
python -m doc_agent.pipelines.v1_hybrid_rag ingest
```

### 4. 运行消融评测、Web 演示、MCP Server 与单元测试
```bash
# 1. 运行干净审计版 102 题消融评测（自动打印总表、Fast Path % 与分题型明细）
python scripts/build_clean_benchmark.py
python scripts/run_eval.py --eval-file data/eval/arxiv_bench_clean_102.jsonl --modes v0 v1_no_rerank v1 v2 --use-judge

# 单独运行跨论文评测，复用上述索引
python scripts/run_eval.py --eval-file data/eval/arxiv_cross_paper_24.jsonl --modes v0 v1_no_rerank v1 v2 --use-judge

# 2. 启动 V0 vs V2 同屏对比 Web 演示界面
streamlit run app.py

# 3. 启动标准 MCP Server（暴露 search_papers 与 calculate_formula 工具）
python -m doc_agent.agent.mcp_server

# 4. 运行核心模块单元测试
pytest -v
```

## 项目目录结构

```text
tech-doc-agent-rag/
├── app.py                           # Streamlit 交互演示界面（支持 V0 vs V2 同屏对比与 Agent 轨迹可视化）
├── pyproject.toml                   # 模块化依赖管理
├── data/eval/                       # 102 题基准、24 题独立跨论文集与 12 题对抗拒答集
├── docs/badcase_log.md              # 真实实验误差分析与 7 轮迭代日志
├── scripts/
│   ├── check_env.py                 # GPU (sm_120 FP16) + 依赖 + API 体检脚本
│   ├── download_arxiv_papers.py     # 15 篇经典 arXiv 论文一键下载器
│   ├── generate_eval_set.py         # 合成评测集生成脚本（自动剥离 References）
│   ├── build_clean_benchmark.py     # 评测集污染审计与合并脚本
│   └── run_eval.py                  # V0/V1/V2 自动化消融与 LLM-as-a-Judge 评测框架
├── src/doc_agent/
│   ├── eval_metrics.py              # 单来源检索指标与多来源覆盖率
│   ├── ingestion/                   # PDF/Markdown 解析、References 剥离、定长与表格感知父子分块
│   ├── retrieval/                   # FP16 BGE-M3、嵌入式 Qdrant、中英技术分词 BM25、RRF、FP16 Reranker
│   ├── pipelines/                   # V0 Baseline 与 V1 Hybrid RAG 管线
│   └── agent/                       # V2 自适应 LangGraph 状态机、AST 安全计算器、FastMCP Server
└── tests/                           # 核心模块、来源计分与跨论文题集核验
```

## Roadmap
- [x] V0 → V1 → V2 混合检索、自适应 LangGraph 状态机与 102 题完整消融评测
- [x] 标准 MCP Server 与 Streamlit V0 vs V2 同屏对比演示
- [ ] **开源小模型替代规划/评估链路**：基于本项目路由与工具调用场景构造数据集，使用 LoRA SFT + 可验证奖励 GRPO 微调 7B/8B 开源模型，并经 `vLLM` AWQ/FP8 量化私有化部署回接本系统。

## License
[MIT](LICENSE)
