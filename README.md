# 石化园区防爆巡检机器人告警辅助排查 Agent

> **值班员**　“进料泵又报警了，刚才那个故障按哪条规程查？”

A 区同时有两台进料泵。助手先通过 `pg_trgm` 列出候选，等值班员确认位号后，再经只读工具查询该设备最新上报状态、近 24 小时告警聚合摘要与告警明细。下一轮只问“这个故障”，LangGraph 会话状态自动沿用已核对的设备号和故障码，通过**故障码精确匹配 + `pgvector` 语义混合检索**给出带公开技术出处的排查依据。

![从提问、工具选择、只读查询到带出处的回复](docs/architecture.svg)

[运行示例](scripts/demo.py) · [对话工作流](src/petro_alarm_agent/agent/graph.py) · [PostgreSQL 检索](src/petro_alarm_agent/storage/postgres_store.py) · [MCP 只读服务](src/petro_alarm_agent/mcp_server.py) · [真实 PG+BGE+LLM 评测](reports/postgres-bge-llm-eval/eval_report.md) · [离线对照评测](reports/offline-sqlite-eval/eval_report.md)

## 实测指标总览

仓库同时提供**真实 PostgreSQL (`pgvector/pgvector:pg16`) + 真实中文语义向量 (`BAAI/bge-small-zh-v1.5`, 512 维) + 真实大模型 (`deepseek-chat`)** 实测报告，以及**零密钥离线 SQLite** 对照报告。64 篇石化设备与安全规程正文由 [fetch_public_sops.py](scripts/fetch_public_sops.py) 从中文维基百科（CC-BY-SA 4.0）抓取切分并记录来源 URL 与修订号（[public_sops_sources.json](data/public_sops_sources.json)）；规程向量正文**不拼入故障码和问询口语关键词**，杜绝检索泄漏。

| 评测项 | 真实 PG + BGE-512 + DeepSeek LLM | 零密钥离线 SQLite 对照 | 统计口径 |
|---|---|---|---|
| 多轮关键槽位保留 | **20/20 组（100%）** | **20/20 组（100%）** | 20 组 × 5 轮 = 100 轮，第 2–5 轮逐轮核对 `device_id` 与 `fault_code` |
| 每轮输入 Token（仅历史压缩） | `2,258.43 → 1,075.35`（**-52.39%**） | `1,866.21 → 1,100.69`（**-41.02%**） | 同等精简工具字段下，对比完整历史 vs 近期窗口 + 滚动摘要（`cl100k_base`） |
| 每轮输入 Token（精简字段 + 摘要） | `2,621.85 → 1,075.35`（**-58.99%**） | `2,230.33 → 1,100.69`（**-50.65%**） | 对比完整台账/原始载荷 + 完整历史 vs 精简字段 + 滚动摘要 |
| 规程 Top-5 命中（50 条，零泄漏） | **34/50（68.0%）→ 50/50（100.0%）** | **29/50（58.0%）→ 48/50（96.0%）** | 纯向量仅编码标题/章节/正文；混合检索加入故障码精确匹配（纯码 6/22→22/22，口语 15/15） |
| 规程排序质量（Top-1 / MRR@5） | `27→48` / `0.5897 → 0.9707` | `25→46` / `0.5067 → 0.9367` | 前 5 命中目标规程的倒数排名均值 |
| 80 条工具选择回归（`v0→v1→v2`） | **30 → 13 → 3**（准确率 `96.25%`） | **14 → 13 → 3**（准确率 `96.25%`） | 真实 LLM 评测三版[提示词与工具描述](prompts/)；离线对照使用 TF-IDF Schema 路由 |
| 20 条分层对抗边界 | **20/20（100%）** | **20/20（100%）** | JWT 伪造 4/4（401）、跨区 RBAC 6/6（403）、注入 2/2（403/422）、控制 SSE 中断 8/8 |

> **口径说明**：设备台账（32 台）与近 24 小时告警（29 条）为固定基准时刻 `2026-09-15T10:00:00Z` 的合成工况；规程正文为抓取自公开维基百科的 CC-BY-SA 4.0 工程参考文本，请勿直接用作真实化工厂现场操作依据。工具选择回归为 80 条已知回归集上的三版迭代结果，未外推至未见分布。

## 一次请求怎样流转

```mermaid
sequenceDiagram
    autonumber
    actor U as 值班员 / Web SSE 控制台
    participant A as FastAPI (HS256 JWT + RBAC)
    participant G as LangGraph (中断 + 持久化会话)
    participant T as 只读工具 (JSON Schema 校验)
    participant D as PostgreSQL (pg_trgm + pgvector)
    U->>A: 提问与会话编号
    A->>A: 验签 JWT 并按服务端目录核验分区
    A->>G: 加载当前操作员的隔离会话
    alt 识别设备控制或写入意图
        G-->>A: LangGraph interrupt() 暂停
        A-->>U: SSE 推送 interrupt_required 人工处理提示
        U->>A: 提交现场接管工单号 (/api/v1/chat/resume)
        A->>G: Command(resume) 恢复并审计留痕
        G-->>U: 返回接管回执（不执行设备控制）
    else 只读排查
        G->>T: 经 schemas/tool_calls.schema.json 校验参数
        T->>D: 限定授权分区查询设备 / 告警聚合 / 规程混合召回
        D-->>T: 候选位号、状态与近24h聚合摘要或规程出处
        T-->>G: 精简字段投影写入上下文
        G-->>A: 生成带出处答复并更新窗口与滚动摘要
        A-->>U: SSE 分段推送（支持 asyncio.shield 取消清理）
    end
```

## 核心工程特性

- **真实 PostgreSQL（`pg_trgm` + `pgvector`）与只读账号隔离**：[sql/init.sql](sql/init.sql) 启用 `pg_trgm` GIN 三元组索引与 `pgvector` 向量列；[sql/02-reader.sql](sql/02-reader.sql) 为运行态 API 创建仅具备 `SELECT` 权限且强制 `default_transaction_read_only = on` 的 `alarm_reader` 数据库角色。
- **JSON Schema Draft-7 + Pydantic 双重工具参数校验**：[schemas/tool_calls.schema.json](schemas/tool_calls.schema.json) 严格限定 4 个只读工具参数格式与白名单，并在服务端交叉核对操作员已确认设备号。
- **HS256 JWT + 加盐 PBKDF2-HMAC-SHA256 口令校验**：彻底拒绝客户端自报权限头，开发口令采用 120,000 次迭代每账号独立加盐哈希；生产模式强制要求 ≥32 字符 `AUTH_SECRET_KEY`。
- **Web 前端 SSE 控制台 + 异步取消清理**：服务根路径 `GET /` 内置深色工业控制室 [SSE 前端控制台](src/petro_alarm_agent/api/static/index.html)，可直接登录签发 JWT、实时流式接收 `tool_result`/`answer_chunk`/`citations`/`interrupt_required` 事件并在界面提交人工接管工单；流中断与任务取消通过 `asyncio.shield` 与 `asyncio.Event` 安全落盘清理并正确重抛 `CancelledError`。
- **持久化会话与 MCP 只读工具服务**：`SessionStore` 支持 SQLite 持久化跨重启恢复槽位与摘要；[mcp_server.py](src/petro_alarm_agent/mcp_server.py) 提供标准 JSON-RPC 2.0 MCP stdio 接口暴露 4 个带 RBAC 校验的只读工具。

## Docker Compose 一键运行（真 PostgreSQL 16 + pgvector）

项目已在本机 Docker Desktop（`pgvector/pgvector:pg16` + `python:3.12-slim`）完整构建并验证通过。`requirements.txt` 仅含生产依赖，开发测试工具拆分至 `requirements-dev.txt`。

```powershell
$env:POSTGRES_PASSWORD = python -c "import secrets; print(secrets.token_hex(24))"
$env:READER_PASSWORD = python -c "import secrets; print(secrets.token_hex(24))"
$env:DEMO_OPERATOR_PASSCODE = python -c "import secrets; print(secrets.token_hex(16))"
$env:AUTH_SECRET_KEY = python -c "import secrets; print(secrets.token_hex(32))"
docker compose up -d --build
```

启动后访问：
- Web SSE 控制台：`http://127.0.0.1:8080/`
- OpenAPI 文档：`http://127.0.0.1:8080/docs`
- 就绪探针：`http://127.0.0.1:8080/readyz`
- 运行指标：`http://127.0.0.1:8080/metrics`

## 本地复现与测试

```powershell
# 1. 安装开发依赖（含 pytest / pytest-asyncio / ruff）
python -m pip install -r requirements-dev.txt

# 2. 重新抓取公开维基百科石化工程规程（CC-BY-SA 4.0）
python scripts/fetch_public_sops.py

# 3. 跑单轮演示（无需数据库与 API Key）
python scripts/demo.py

# 4. 代码检查与异步/同步全量回归（设置 TEST_POSTGRES_URL 将同时执行真实 PostgreSQL 集成测试）
ruff check --no-cache src tests scripts
pytest -q -p no:cacheprovider

# 5. 运行评测脚本（支持本地 BGE-512 + 真 PostgreSQL + OpenAI-compatible LLM，或零密钥离线对照）
python scripts/run_eval.py
```

| 关注模块 | 源码入口 |
|---|---|
| 鉴权与前端 SSE 接口 | [app.py](src/petro_alarm_agent/api/app.py) · [auth.py](src/petro_alarm_agent/auth.py) · [index.html](src/petro_alarm_agent/api/static/index.html) |
| LangGraph 编排与中断 | [graph.py](src/petro_alarm_agent/agent/graph.py) · [sessions.py](src/petro_alarm_agent/agent/sessions.py) · [memory.py](src/petro_alarm_agent/agent/memory.py) |
| JSON Schema 与只读工具 | [tool_calls.schema.json](schemas/tool_calls.schema.json) · [tool_calls.py](src/petro_alarm_agent/agent/tool_calls.py) · [readonly_tools.py](src/petro_alarm_agent/tools/readonly_tools.py) |
| MCP 只读工具服务 | [mcp_server.py](src/petro_alarm_agent/mcp_server.py) |
| 向量与 PostgreSQL 检索 | [embeddings.py](src/petro_alarm_agent/adapters/embeddings.py) · [sop_index.py](src/petro_alarm_agent/storage/sop_index.py) · [postgres_store.py](src/petro_alarm_agent/storage/postgres_store.py) |
| 公开语料抓取与评测 | [fetch_public_sops.py](scripts/fetch_public_sops.py) · [run_eval.py](scripts/run_eval.py) · [evaluation/](src/petro_alarm_agent/evaluation/) |
