# 个人贡献证据链（可核查）

## 本人做了什么 / AI 做了什么
- 本人定规则：无可靠来源不编引用、警告+零引用+重试引导、精确率优先（FP=幻觉事故代价最高）、合成数据必须标注、失败首跑不许删。
- AI 生成代码初稿，本人逐项复核：阈值/侧面分类/焦点蕴含规则、评测口径、留出污染披露均经本人确认后保留。
- 不冒充：不声称手写全部代码、不声称生产部署、不声称真实用户。

## 开源证据（公开可查）
- BeeAI Framework PR #2179 已合并（2026-12-21，维护者 Tomas2D 合并）：SlidingMemory clone 配置隔离修复+回归例，作者 zwjym1，Signed-off-by 赵伟健。https://github.com/i-am-bee/beeai-framework/pull/2179 （2026-12-25 复核页面显示 Merged）
- WrenAI 二改增量：https://github.com/zwjym1/WrenAI examples/sql-task-diagnosis，9/9 诊断例。
- GitHub 主页/作品集：https://github.com/zwjym1

## 本题文件与复现
- retrieval_guard.py 合成演示三层门；real_eval.py / real_eval_v2.py 真实语料评测；rag_v8.py 混合检索+NLI 门；tests/ 13 条测试；reports-archive/ 首跑与中间报告归档。
- 数据：SciFact 官方 tarball sha256 11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be，CC BY-NC 2.0，仅本地评测不再分发语料全文。
- 报告：real-eval-report.json（v1）、real-eval-v2-report.json（逻辑回归，train CV 选参）、rag-v8-report.json（v8）。
- 决策记录：v1 合成留出对抗 0.20 保留→侧面分类扩；真实集 v1 dev 0.700 保留→v2 精确率优先阈值，召回下降如实报。
