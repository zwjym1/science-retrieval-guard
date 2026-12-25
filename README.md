# 科研检索 Agent：无可靠来源时如何警告与引导重试

> 题目来源、产品 UX、链接见 [PRODUCT_UX.md](PRODUCT_UX.md)；真实检索演示 `demo.html`+`guard.js`（浏览器现算 BM25+蕴含门，任意查询/可粘贴自有语料；在线演示见仓 About 的 Pages 链接）；贡献证据 [CONTRIBUTION.md](CONTRIBUTION.md)。
> **唯一头条指标（v9 融合门，SciFact dev300）**：precision **0.841**、recall 0.590、NoInfo 假阳性率 **0.188**、acc 0.673、作答覆盖 0.440；always-answer 基线 acc 0.627、假阳性率 1.000。阈值 0.7 由 train 809 五折 CV（F0.5）选定，dev 非全新留出。v1/v2/v8 为消融/历史，不再并列头条。无来源 → 警告 + 零引用 + 4 个重试 chip。

## 题目
结合 BeeAI 经验，用科研检索场景举例：Agent 找不到可靠来源时如何警告用户、引导重试，并用测试用例验证改动。可复用已有项目，附 GitHub/Gitee 仓链接。BeeAI 已合并 PR：https://github.com/i-am-bee/beeai-framework/pull/2179

## 做法
任务形式化为二分类：给定查询与语料，输出「作答（带引用）」或「拒答（警告+重试引导，引用强制为空）」。假阳性（无来源却作答/编引用）代价最高，设计取精确率优先，过度拒答走重试引导。

- 合成演示版 `retrieval_guard.py`（复用 Science Workbench 检索思路）：短语级 2/3-gram TF-IDF 余弦重排 + 蕴含代理门（余弦+概念覆盖+锚词）+ 焦点蕴含/侧面分类门（问售价/作者/期刊等语料没有的侧面，即使主题词重叠也拒答）。
- 真实版 v8 `rag_v8.py`：BM25 + 句向量（all-MiniLM-L6-v2）RRF 混合检索，NLI cross-encoder（nli-MiniLM2-L6-H768）逐句蕴含打分，8 特征逻辑回归门映射 CRAG 三档（Correct 作答 / Ambiguous 引导重试 / Incorrect 拒答警告）。范式参考 CRAG、Self-RAG、ALCE、MiniCheck（借鉴非抄代码）。
- **头条版 v9 `rag_v9.py`**：词法 8 特征 + 混合检索/NLI 8 特征融合逻辑回归门（同协议消融：仅词法 precision 0.831/FP 0.205，仅混合+NLI precision 0.733/FP 0.429，融合 0.841/0.188——两路信号互补）。输出取舍曲线、校准分箱、FP/FN 错误例。
- 无来源三件事：①明确警告「未找到可靠来源，不会编造引用」；②引用列表强制为空；③4 条重试引导（加体系/方法名、换标准术语、加年份/期刊约束、上传文献只基于其作答）。
- 引用核验 `verify_citation`：摘录必须逐字出自语料原文且与结论词项重叠 ≥50%，编造摘录被拒（有测试）。

## 验证（当前代码实测）
- 测试 13 条全过：`python3 -m pytest tests/ -q`（需先装 pytest，见 requirements.txt；无 pytest 时可逐函数直跑 tests/test_retrieval_guard.py 里的 test_* 函数）。
- 合成校准集 24 条：准确率 1.000、引用核验 16/16；去可靠性门消融 0.667——门是拒答质量主要来源。`python3 evaluate.py`
- 合成留出集（每套 240 条，120 可答/120 不可答）：首跑 v1 0.808（对抗仅 0.20，失败保留）、v2 0.950、v3 0.883；修复后最终回归 v1 0.967、v2 0.975、v3 0.983，引用核验 117/117、115/115、117/117。v2/v3 首跑与 v1 中间回归（0.946）报告归档在 `reports-archive/`（v1 首跑 0.808 原始报告未留存，仅数字与对抗 0.20 记录在归档文件 note 与本文）；重跑脚本只覆盖根目录回归报告，不动归档。`python3 heldout.py / heldout2.py / heldout3.py`
- v4 压力集 100 条纯负例（未见侧面+新近域）：100/100 全拒答。`python3 heldout4_stress.py`
- 合成集仅验方法，不代表真实文献性能；最终版无全新未污染留出集，如实披露。

## 真实语料 SciFact（独立专家标注）
SciFact（Wadden et al. EMNLP 2020，CC BY-NC 2.0）：5,183 篇真实摘要、1,409 条专家 claim；evidence 非空=有来源作答，空=NoInfo 应拒答。阈值/模型只在 train 809 拟合，dev 300 评测；dev 在 v1 已看过，后续版本非全新未污染留出，test 无标签未评。

| 版本 | 方法 | dev acc | precision | recall | NoInfo FP 率 |
|---|---|---|---|---|---|
| **v9 头条** | **词法+混合/NLI 融合门** | **0.673** | **0.841** | **0.590** | **0.188** |
| 基线 | always-answer | 0.627 | — | — | 1.000 |
| 消融 | 仅词法（=v2 特征） | 0.673 | 0.831 | 0.601 | 0.205 |
| 消融 | 仅混合+NLI（=v8 特征） | 0.653 | 0.733 | 0.702 | 0.429 |
| 历史 | v1 BM25+IDF 覆盖门 | 0.700 | 0.775 | 0.734 | 0.357 |
| 历史 | v8 原门（阈值 0.61） | 0.670 | 0.791 | 0.644 | 0.286 |

- v8 消融：去 NLI acc 0.610 / FP 率 0.411；仅 dense FP 率 0.839（稠密相似≠支撑）；仅 BM25 acc 0.640。NLI 门是拒答质量主来源。v8 headline precision 未超 v2，不宣称全面更优；价值在架构可迁移与消融证据。英文生物医学语料与材料/化学场景有域差，生产需域内标注校准。
- 报告：`rag-v9-report.json` + `rag-v9-dev-rows.json`（头条，含取舍曲线/校准/错误例）；`real-eval-report.json`（v1）、`real-eval-v2-report.json`（v2）、`rag-v8-report.json`（v8）为消融/历史。词法特征实测延迟约 41ms/claim（本机 CPU，含全语料 BM25 候选打分）。

## 产品取舍（为什么这样设计）
- **用户问题**：科研用户问 Agent 要结论+引用，最怕的不是「没答上来」，而是拿到一条看起来有引用、其实语料根本不支撑的结论（假阳性=事故，会污染后续实验/写作）。拒答的代价只是多问一次。
- **取舍**：精确率优先。头条工作点阈值 0.7（train CV 按 F0.5 选）：precision 0.841、假阳性率 0.188，代价 recall 0.590/覆盖 0.440——四成可答问题被拒，但走「警告说明缺什么 + 4 个重试 chip + 上传文献」而不是死胡同。取舍曲线（dev 展示）：阈值 0.5 时 precision 0.789/recall 0.777/覆盖 0.617，0.8 时 0.864/0.473/0.343。探索型场景可降阈值，引用进论文的场景升阈值——同一门分数，三档行为（CRAG：作答/引导重试/拒答）。
- **错误长什么样**（不藏）：FP 例「Febrile seizures increase the threshold...」gate 0.945 误作答，引用句只说「仍有争议」并不支撑方向；FN 例维生素 E 防前列腺癌 claim gate 0.166 过度拒答，检索没召回金标句。两类错误都指向同一改进：域内标注 + 更强 NLI/重排，而不是调阈值掩盖。
- **上线指标**：不看 acc，看拒答后重试成功率、假阳性投诉率、过度拒答流失；影子模式先行，假阳性率超阈值回滚；拒答可反馈「其实有来源」回流标注。
- **下一步（按序）**：①材料/化学域内标注集（200+ 平衡正负）校准阈值并冻结留出；②BGE 级句向量+DeBERTa NLI 替换 MiniLM；③真实用户小试点测重试成功率。无真实用户数据前不宣称生产可用。

## 复现
```bash
pip install -r requirements.txt   # 合成演示/测试只需 pytest；真实评测需 numpy/onnxruntime/tokenizers
python3 retrieval_guard.py        # 合成演示
node tests/demo_parity.mjs        # demo.js 与 Python 分数一致性（需 node）
python3 -m pytest tests/ -q       # 13 条测试
python3 evaluate.py && python3 heldout.py && python3 heldout2.py && python3 heldout3.py && python3 heldout4_stress.py
```
真实评测数据与模型不进仓（体积与 SciFact CC BY-NC 再分发限制），自行下载：
- SciFact：https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz （sha256 `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`），解压到 `data-real/`（含 `data/corpus.jsonl` 等），然后 `python3 real_eval.py && python3 real_eval_v2.py`。
- 句向量模型：Hugging Face `sentence-transformers/all-MiniLM-L6-v2` 仓内文件 `onnx/model_quint8_avx2.onnx`（约 22MB，v8 数字即此量化版）下载后改名为 `models/minilm/model.onnx`，同仓根目录 `tokenizer.json` 放到 `models/minilm/tokenizer.json`。不要用 `onnx/model.onnx`（fp32，约 86MB）或 avx512/arm64 量化版，数字会有小差异。
- NLI 模型：Hugging Face `cross-encoder/nli-MiniLM2-L6-H768` 仓内文件 `onnx/model_quint8_avx2.onnx`（约 79MB）改名为 `models/nli-mini/model.onnx`，同仓根目录 `tokenizer.json` 放到 `models/nli-mini/tokenizer.json`（DeBERTa-v3-base 版因本机 CPU 成本作生产替换项，未用于 v8 数字）。
- 然后 `python3 rag_v8.py`。首次冷跑要现算 5,183 篇语料嵌入 + train 809/dev 300 共 1,109 条 claim 的 NLI 特征（缓存 `models/corpus_emb.npy` 与 `rag-v8-features.json` 不进仓），普通 CPU 约需数分钟到数十分钟；`rag-v8-report.json` 里的 `runtime_sec: 2` 是缓存命中后的重跑耗时，不是冷跑耗时。

## 边界（诚实标注）
合成语料 12 条示例文档非真实文献；真实集性能中等（acc 0.67 量级）；无真实用户、无生产部署。AI 生成代码初稿，本人定规则、逐项复核。
