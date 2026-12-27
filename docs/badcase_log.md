# 实验误差分析与迭代日志（Error Analysis & Iteration Log）

> 以下所有案例均基于真实自动化评测日志（`outputs/eval_*.json`）定位与复盘。

---

## Case 01：定长分块截断核心参数与表格（V0 58.3% → V1 75.0%）
- **现象**（`eval_20261227_154634.json`：`q01`, `q07`）：
  - `q01`（Transformer Base 参数）：V0 找出了 `N=6` 和 `d_model=512`，却对 `h=8` 拒答；
  - `q07`（DeepSeekMath 120B 与 MATH 51.7%）：V0 将 Table 5 与正文拆散，导致误判未提及 `DeepSeekMath-RL 7B` 得分。
- **根因分析**：固定 500 字符切分破坏语义边界与表格表头，Top-5 小片段缺乏完整上下文。
- **修复方案**：V1 引入**父子分块（Parent-Child Chunking）+ BM25/Dense 混合检索 + RRF**，用小块做精准检索、返回完整父块给 LLM。
- **验证结果**：`q01` 与 `q07` 在 V1 全部拿满分，Judge Acc 从 `58.3%` 提升至 `75.0%`（+16.7%）。

---

## Case 02：图注干扰导致只答出结论、漏答原理（V1 75.0% → V2 83.3%）
- **现象**（`q03`：LoRA 矩阵 A/B 初始化及原因）：V0 直接拒答；V1 仅招回了 Figure 1 图注 `"B=0, A=N(0, sigma^2)"`，无法回答设计原因。
- **根因分析**：单轮检索易被高字面重合的图注/摘要占据高分位，缺少“证据充分性自检”。
- **修复方案**：V2 LangGraph 引入 `Grade -> Rewrite -> Retrieve` 闭环，检测到“缺少设计原因”后自动二次检索，命中正文 *"so ΔW = BA is zero at the beginning of training"*。
- **验证结果**：`q03` 在 V2 拿满分，Judge Acc 升至 `83.3%`。

---

## Case 03：跨论文多跳与对比题的“单查询实体霸榜”（V2 v1版 83.3% → 待验证 V2-Plan版）
- **现象**（`q09`, `q10`）：
  - `q09`（Transformer Base `d_model` + LoRA 参数缩减计算）：V0/V1/V2 招回的 **7/7 个片段全来自 `lora.pdf`**，`transformer_attention.pdf` 召回数为 0；
  - `q10`（DPO vs GRPO 对比）：单查询只招回两方法同时出现的实验对比段，漏掉 DPO 原论文闭式重参数化原理段。
- **根因分析**：
  1. 复合问题直接整句检索时，实体词密度更高的论文（LoRA/DeepSeekMath）在 Dense 与 BM25 中同时霸榜 Top-K；
  2. 中文提问检索英文 arXiv 论文时，纯整句改写仍会保留高权重干扰词。
- **修复方案**：
  1. 在 V2 入口增加 **Plan（Query Decomposition）节点**，将多跳/对比题拆解为 2~3 条实体隔离的英文/双语子查询；
  2. 多子查询独立检索并按 **Round-Robin 轮询合并**，保障每篇论文都有上下文配额；
  3. `Grade` 节点显式输出 `missing_info`，驱动 `Rewrite` 只针对缺失事实做定向补检。
- **验证结果**（`eval_20261227_155805.json`）：
  - `q09` 交替召回 `lora.pdf` 与 `transformer_attention.pdf`，精准算出 `262,144 → 8,192（减少 96.875%）`；
  - `q10` 准确对比 DPO 离线隐式奖励重参数化与 GRPO 在线组采样去 Critic；
  - V2 整体 Source Hit@5 `91.7% → 100.0%`，Judge Acc `83.3% → 100.0%`（12/12）。

---

## Case 04：评测冷启动污染 P95 延迟（工程细节）
- **现象**：首次评测中 `v1` 模式 `P50 = 1.83s`，但 `P95 = 87.67s`。
- **根因分析**：`LocalReranker` 采用懒加载，第 1 题触发了模型下载与权重加载耗时并被计入延迟统计。
- **修复方案**：在 `run_eval.py` 计时循环前显式执行本地 Embedding 与 Reranker 的 GPU Warmup。
- **验证结果**：`v1` P95 延迟恢复为真实的 `4.22s`。

---

## Case 05：V2 全量多步调用导致简单题 P50 延迟过高
- **现象**：12 题评测中，引入 Plan 后 `v2` 准确率达 100%，但 `P50 = 6.45s`（`v1` 仅 `1.97s`），简单单跳题也执行了 3 次串行 LLM 调用。
- **修复方案**：在 V2 引入 **Adaptive Fast/Slow Path Routing**（简单单跳且 Reranker Top-1 高置信度直接走 Fast Path 跳过 Grade；多跳/对比/计算/低置信度走完整 Slow Path）。
- **验证结果**（`eval_20261227_171109.json`，15 篇论文 102 题）：`v2` 的 P50 延迟从 `6.45s` 降至 **`2.59s`（降幅 59.8%）**，同时整体准确率达 **`96.1%`**（单跳 100%，多跳计算 90.3%）。

---

## Case 06：合成评测集受论文 References 参考文献段污染
- **现象**（`eval_20261227_171109.json`：`auto_035`, `auto_084`）：V2 仅剩的 4 道错题中有 2 道来自论文末尾参考文献列表（例如把两个 arXiv 编号 `2407.10671` 与 `2405.09220` 做减法）。
- **根因分析**：`generate_eval_set.py` 随机采样论文块时未过滤 `References / Bibliography` 章节，引入低价值噪音题。
- **修复方案**：在解析器 `pdf_parser.py` 与出题脚本 `generate_eval_set.py` 中加入 `strip_references_section` 自动剥离参考文献段，清洗掉 12 道（13.3%）参考文献噪声题，并新增 12 道高迷惑性对抗拒答题构造 `arxiv_bench_clean_102.jsonl`。
- **验证结果**（`eval_20261227_191736.json`，干净终版 102 题）：V0 `77.5%` → V1_no_rerank `91.2%` → V1 `92.2%`（MRR@5 `0.980`）→ V2 `96.1%`（跨论文多跳计算 `60.7% → 92.9%`，14 道对抗拒答 `100%`，Fast Path 命中率 `39.2%`，P50 降至 `1.98s`）。
