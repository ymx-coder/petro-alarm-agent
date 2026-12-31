# 告警排查评测记录

[本次Docker回放](docker-postgres-20261231/eval_report.md) · [原始指标](docker-postgres-20261231/metrics.json) · [容器外流程及重启核对](docker-postgres-20261231/http_checks.json)

下文为较早批次的存档。早期大模型回放没有逐条区分规则拦截、远端输出和本地降级。公开百科条目仅作原型参考。

| 运行目录 | 数据库 | 模型与路由 | 向量模型 | 适用场景 |
|---|---|---|---|---|
| [真实 PG + BGE + LLM 回放](postgres-bge-llm-eval/eval_report.md) | Docker `pgvector/pgvector:pg16`（`alarm_reader` 只读账号） | `openai_compatible:deepseek-chat` | `local_bge:bge-small-zh-v1.5`（512 维） | 真实 PostgreSQL + 真实中文语义向量 + 真实大模型工具调用与摘要 |
| [离线 SQLite 对照回放](offline-sqlite-eval/eval_report.md) | 临时 `offline_sqlite` | `offline_schema_router` | `offline_lsa`（128 维） | 零密钥、无外网环境下的离线可复现对照 |

## 评测口径与数据说明

- **公开石化工程规程语料**：64 篇示例文本由 [fetch_public_sops.py](../scripts/fetch_public_sops.py) 从中文维基百科（CC-BY-SA 4.0）抓取 60 篇工程技术词条并切分生成，记录完整 URL、修订号与 SHA-256 指纹（见 [public_sops_sources.json](../data/public_sops_sources.json)）。
- **向量输入**：规程向量仅编码 `title + section + content`，不将故障码或问询口语关键词拼入向量文本；故障码仅存于 PostgreSQL 结构化 `TEXT[]` GIN 索引列，供混合检索执行精确匹配。
- **双口径 Token 消融**：同时报告“同等精简工具字段下仅历史压缩”与“完整台账+完整历史对照精简字段+滚动摘要”两组实测值。
- **可追溯指纹**：每份 `metrics.json` 均附带全部数据与提示词文件的 SHA-256 哈希、逐轮状态轨迹、50 条规程精确排名及 80 条回归三版误选明细。
