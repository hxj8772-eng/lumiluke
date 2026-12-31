# EchoMind 固定评测集草案 v1

> 状态：AI 辅助整理的待人工审核草案，不是已验证的 500 条标注集，也没有在此环境运行模型。审核标签、冻结版本并执行后，才能把指标称为实测结果。

## 文件

- `intent_cases_draft.json`：38 条候选意图用例，覆盖 `IntentCategory` 的 19 类，每类 2 条。字段 `message` / `expected_intent` 与 `/eval/run` 的意图输入结构一致；`id` 用于人工追踪。
- `judge_cases_draft.json`：8 个端到端对话评测场景，包含对照事实与不可编造项。它们用于人工审阅和未来增强 Judge；当前 `/eval/run` 只接收 `question` 或 `turns`，会忽略这些参考字段。

## 现有内置样例在哪里

`evaluation/evaluator.py` 中，`DEFAULT_INTENT_CASES` 从第 481 行开始，共 11 条；`DEFAULT_DIALOG_CASES` 从第 495 行开始，共 5 个场景。最后一个是 3 轮对话，所以实际会产生 7 次回复及 Judge 评分，不是只有 5 次。

## 指标口径

### 意图识别

- Accuracy = 预测正确条数 / 总条数。
- Macro-F1 = 19 类各自 F1 的不加权平均，避免常见意图掩盖少数类。
- 每类 Precision / Recall / F1 用于发现具体哪类误判。
- 当前 `IntentEvaluator` 会计算 per-class 指标；但 `/eval/run` 返回结果目前没有把 `per_class` 放入 API 响应，所以接口调用者看不到完整逐类指标。

### LLM-as-Judge

当前 Judge 对每条回复按 0–1 评 `relevance`、`accuracy`、`completeness`、`helpfulness`，四项平均为 overall，overall >= 0.75 记为通过。对多轮 case 是逐轮产生回复并逐轮打分。

注意：当前 `LLMJudge` 收到的是用户问题、模型回答，以及（多轮时）先前对话历史；没有收到标准答案、预期事实或检索到的知识片段。因此当前 `accuracy` 是 Judge 的主观判断，不是基于 gold facts 的严格事实核验。`judge_cases_draft.json` 里的 `reference_facts` 和 `must_not_claim` 目前只供人工审核，必须改造评测输入/Prompt 才能真正用于评分。

### RAG

当前 `/eval/run` 不计算 Hit@K、MRR、证据覆盖率或基于标准答案的 RAG 准确率。若要报告这些指标，需要另做固定查询集，标注每个问题的相关文档/片段，并保存原始召回结果、排序结果和逐题判定。不得把 LLM Judge 的 `accuracy` 直接改称 RAG 准确率。

## 500 条数据与百分比核对

若意图集恰好是 500 条，Accuracy 每条变化 0.2 个百分点，因此 `91.3%` 不可能由“正确条数 / 500”直接得到；`88.7%` 若也是 500 条上的逐题正确率，同样不可能。请核对真实分母、正确数和是否经过多轮/多折平均。简历可写“约 500 条”仅在实际数量确实接近且能提供数据文件/报告时使用；最好保留 `correct / total` 原始计数。

## `/monitor` 能说明什么

`GET /monitor` 返回运行时状态，不是离线评测报告：

- `agent_stats`：每个 Agent 的请求数、成功率、平均耗时、路由惩罚/评分、角色、工作流和工具范围。
- `tool_stats`：每个工具的调用数、成功率、平均耗时、连续失败数和熔断器状态。
- `active_alerts`：当前阈值告警；`suggestions`：按优先级排列的运维建议。
- 代码阈值：Agent 成功率低于 90% 告警；工具成功率低于 95% 告警；Agent 平均耗时超过 3 秒告警；工具平均耗时超过 5 秒告警。工具连续失败达到 3 次会生成建议。

当前没有真实服务流量/运行进程，因此这里不能给出“监控结果数值”。运行服务并产生请求后，才能读取真实 JSON。另有两个实现边界：Prometheus 的 `requests_total` 在当前源码中定义了但没有找到递增调用；`agent_latency_ms` 是采集周期上报的 Agent 平均耗时观测，不是逐请求延迟分布。因此目前不应声称已测得请求总量或 P95 延迟。

## 如何把草案变成可用于简历的评测

1. 人工逐条确认 19 类意图的 gold label，复核含糊/跨类样本；不确定的样本应标记或剔除，而不是强行贴标签。
2. 按场景分层扩展到目标规模；生成样本的人审比例、通过率和返工记录要留档。训练/提示词样例与测试集分开，冻结一份不参与调参的测试集。
3. 固定代码版本、模型/Prompt 版本、语料版本、数据集版本和完整原始输出；报告正确数/分母、Accuracy、Macro-F1、逐类 F1、Judge 四维均值及人工抽检一致率。
4. 若比较优化前后，必须在同一固定测试集、同一 Judge 配置下跑两版；LLM-as-Judge 适合回归筛查，事实准确性仍需 gold facts 和人工抽检。
