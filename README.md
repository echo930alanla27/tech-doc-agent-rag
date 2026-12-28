# Tech-Doc Multi-Agent RAG

面向复杂科技文献与技术手册的**高精度混合检索与自适应 Multi-Agent 问答系统**，内置完整 V0 → V1 → V2 消融评测流水线、标准 MCP Server 与 Streamlit 对比演示界面，并针对 **8GB 消费级显存（RTX 5060 Ti）** 进行本地化推理优化。

## 核心架构与设计亮点

1. **评测驱动的渐进式演进（V0 → V1 → V2）**：
   - **V0 Baseline**：PyMuPDF 纯文本提取 + 定长分块 + 纯稠密向量检索（嵌入式 Qdrant，免 Docker）。
   - **V1 Hybrid RAG**：默认 PyMuPDF 提取 + **`[ref_start, appendix_start)` 参考文献区间精准挖除**（在剥离约 22.5 万字符参考文献噪声的同时 100% 保留后置附录，同时支持优先加载 `data/parsed/` 下的 MinerU Markdown 产物）+ Markdown 标题/表格感知的 **Parent-Child 父子分块** + **BM25（中英技术标识混合分词）& BGE-M3 稠密检索 + RRF 融合 + FP16 BGE-Reranker-v2-m3 重排**。
   - **V2 Adaptive Agent**：基于 **LangGraph** 构建显式状态机，引入 **Query Decomposition（实体隔离多子查询拆解）+ Round-Robin 轮询合并** 消除跨论文实体霸榜，结合 **Evidence Grader + 定向补检（`missing_info`）+ AST 安全公式计算器** 与 **Adaptive Fast/Slow Path 自适应双通道路由** 平衡准确率与延迟。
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

## 消融实验结果（15 篇主流 LLM/RL/RAG/Agent 论文，人工审计 102 题基准）

评测基准：[data/eval/arxiv_bench_clean_102.jsonl](data/eval/arxiv_bench_clean_102.jsonl)（经人工审计剔除 13.3% 参考文献噪声题，包含 38 道单跳事实、22 道表格参数提取、28 道跨论文多跳计算与 14 道高迷惑性对抗拒答题）。详细误差分析见 [docs/badcase_log.md](docs/badcase_log.md)。

| 版本 | 核心改动 | Source Hit@5 | MRR@5 | Keyword Recall | Judge Acc | Fast Path % | P50 / P95 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V0 Baseline** | PyMuPDF + 定长分块 + 纯 Dense | 99.0% | 0.968 | 77.0% | **78.4%** | - | 0.90 / 1.46 |
| **V1-a (No Rerank)** | + 参考文献精准挖除 + 父子分块 + BM25 + RRF | 99.0% | 0.962 | 86.1% | **93.1%** (+14.7%) | - | 0.91 / 1.80 |
| **V1-b (+Reranker)** | + FP16 `bge-reranker-v2-m3` 重排 | 99.0% | 0.980 | 89.2% | **97.1%** (+4.0%) | - | 1.06 / 1.79 |
| **V2 Adaptive Agent** | + LangGraph 拆解/轮询/补检 + 自适应快慢路 + AST 计算 | **100.0%** | **0.995** | **89.9%** | **99.0%** (+20.6%) | **38.2%** | **2.19 / 6.34** |

### 分题型准确率拆解（102 题）

| 题型 | 题数 | V0 | V1 (无重排) | V1 (+Reranker) | V2 Adaptive Agent | 相对 V0 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_hop`（单跳事实） | 38 | 78.9% | 92.1% | 100.0% | **100.0%** | +21.1% |
| `table_extract`（表格/参数提取） | 22 | 86.4% | 100.0% | 100.0% | **100.0%** | +13.6% |
| `multi_hop_calc`（跨论文/多跳计算） | 28 | 60.7% | 85.7% | 89.3% | **96.4%** | **+35.7%** |
| `unanswerable`（高迷惑对抗拒答） | 14 | 100.0% | 100.0% | 100.0% | **100.0%** | 零幻觉 |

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
├── data/eval/                       # 102 题多维评测基准与 12 题对抗拒答集
├── docs/badcase_log.md              # 真实实验误差分析与 7 轮迭代日志
├── scripts/
│   ├── check_env.py                 # GPU (sm_120 FP16) + 依赖 + API 体检脚本
│   ├── download_arxiv_papers.py     # 15 篇经典 arXiv 论文一键下载器
│   ├── generate_eval_set.py         # 合成评测集生成脚本（自动剥离 References）
│   ├── build_clean_benchmark.py     # 评测集污染审计与合并脚本
│   └── run_eval.py                  # V0/V1/V2 自动化消融与 LLM-as-a-Judge 评测框架
├── src/doc_agent/
│   ├── ingestion/                   # PDF/Markdown 解析、References 剥离、定长与表格感知父子分块
│   ├── retrieval/                   # FP16 BGE-M3、嵌入式 Qdrant、中英技术分词 BM25、RRF、FP16 Reranker
│   ├── pipelines/                   # V0 Baseline 与 V1 Hybrid RAG 管线
│   └── agent/                       # V2 自适应 LangGraph 状态机、AST 安全计算器、FastMCP Server
└── tests/test_core.py               # 分块、RRF、去噪与 AST 防注入单元测试
```

## Roadmap
- [x] V0 → V1 → V2 混合检索、自适应 LangGraph 状态机与 102 题完整消融评测
- [x] 标准 MCP Server 与 Streamlit V0 vs V2 同屏对比演示
- [ ] **开源小模型替代规划/评估链路**：基于本项目路由与工具调用场景构造数据集，使用 LoRA SFT + 可验证奖励 GRPO 微调 7B/8B 开源模型，并经 `vLLM` AWQ/FP8 量化私有化部署回接本系统。

## License
[MIT](LICENSE)
