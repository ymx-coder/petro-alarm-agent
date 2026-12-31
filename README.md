# 防爆巡检机器人高危区告警辅助排查与值班交接原型

> **业务场景**：面向石化园区内防爆巡检机器人回传的高危区域与受限空间告警，服务中控室值班员完成**“重名位号消歧 → 只读证据查证 → 控制意图硬阻断 → 外部工单绑定与独立主管交接复查”**的人机协同流程原型。本文所述数据、操作与验收均基于公开参考资料和合成回放样例，不代表实际园区投产或客户系统集成。

![从提问、工具选择、只读查询到带出处的回复](docs/architecture.svg)

[值班交接跟踪簿](src/petro_alarm_agent/incidents.py) · [Web 控制台](src/petro_alarm_agent/api/static/index.html) · [LangGraph 工作流](src/petro_alarm_agent/agent/graph.py) · [PostgreSQL 检索](src/petro_alarm_agent/storage/postgres_store.py) · [MCP 只读服务](src/petro_alarm_agent/mcp_server.py) · [Docker 实测报告](reports/docker-postgres-20261231/eval_report.md) · [PG+BGE+LLM 评测](reports/postgres-bge-llm-eval/eval_report.md)

---

## 一、完整业务闭环：从高危巡检告警到交接班归档

特种巡检机器人在催化裂化框架、可燃/有毒气体防爆区与受限储罐区巡检并回传异常（参考公开行业实践：[石化行业公开机器人监测与异常推送案例](https://tjsh.sinopec.com/tjsh/news/qyxw/2026/7/I1529588573802594304.shtml)、[IBM Maximo 官方支持：工单完工与关闭状态转换](https://www.ibm.com/support/pages/maximo-support-desk-allowable-status-changes-work-orders)）。本原型假设的中控室排查瓶颈不是“看不到报表”，而是**告警瞬间需在重名设备、24 小时告警流、防爆等级与海量排查规程之间人工切页拼凑证据，且高危区严禁误操作**。

本原型严格遵循**「业务触发 → 技术处理 → 结果输出 → 业务方使用与价值验证」**闭环，且将 AI 只读排查与人工处置留痕物理隔离：

```mermaid
flowchart LR
    T["1. 业务触发<br/>防爆巡检机器人回传高危区告警<br/>值班员进入中控室排查"] --> P1["2. 技术处理（只读层）<br/>JWT 分区鉴权 · pg_trgm 重名消歧<br/>故障码优先 + pgvector 混合检索<br/>控制意图 LangGraph interrupt() 硬阻断"]
    P1 --> O["3. 结果输出<br/>带章节出处的排查依据<br/>SSE 人工接管提示<br/>冻结防爆等级与回传新鲜度的跟踪单"]
    O --> U1{"4. 业务方怎么用<br/>值班员现场核实"}
    U1 -->|误报| F["登记核查依据结案<br/>(closed_false_alarm)"]
    U1 -->|有效异常| G["必须绑定外部工单号<br/>进入处置 (handling)"]
    G --> H["回填处置与复测记录<br/>进入交接队列 (pending_review)"]
    H --> U2{"未参与处理的独立主管复查"}
    U2 -->|证据不足 return| H
    U2 -->|核对无误 approve| J["归档关闭 (closed)<br/>源台账与告警始终只读"]
```

| 业务角色 | 原型中的角色动作 | 系统约束与业务产出 |
| --- | --- | --- |
| **值班员** | 问“进料泵报警了”→ 先从 `pg_trgm` 候选确认 `P-101A`（而非 `P-101B`）→ 查状态、近 24h 告警与带出处规程 | 锁定设备号与故障码；若输入“远程停泵/关阀”，立即触发 `interrupt_required` 阻断，绝不下发控制指令 |
| **值班员** | `POST /api/v1/incidents` 登记跟踪单，并通过 `/{alarm_id}/actions` 执行 `confirm` / `false_alarm` / `submit` | 首条事件冻结防爆等级（如 `Ex d IIB T4`）、遥测回传新鲜度（`fresh`/`delayed`/`stale`）与规程出处；确认有效异常强制绑定外部工单号；重复建单或旧版本并发提交返回 `409` |
| **接班值班员** | `GET /api/v1/incidents` 拉取本人防爆分区内最早待办队列 | 仅暴露授权分区内的未结单，保留每一步操作人、角色、时间戳与版本链 |
| **独立主管** | 经 `approve` 归档或 `return` 退回整改 | 强制校验复查人不得参与登记、核实或提交（防自审自批，越权返回 `403`）；已结案记录退出交接队列 |

[容器外全链路验收脚本](checks/docker_flow.py) · [容器外 HTTP 验收记录](reports/docker-postgres-20261231/http_checks.json)

---

## 二、技术选型与特种/应急场景痛点强绑定

每一项技术组件均对应高危防爆巡检与应急指挥中的真实约束，而非堆砌名词：

| 核心痛点（特种机器人 / 高危应急场景） | 对应技术选型 | 代码落地 |
| --- | --- | --- |
| **高危区绝不允许 AI 误控设备或篡改源台账** | PostgreSQL 只读角色 `alarm_reader`（`default_transaction_read_only = on`）+ `JSON Schema Draft-7` 仅开放 4 个只读工具 + `LangGraph interrupt()` 强阻断 | [02-reader.sql](sql/02-reader.sql) · [tool_calls.schema.json](schemas/tool_calls.schema.json) · [graph.py](src/petro_alarm_agent/agent/graph.py) |
| **防爆分区隔离与跨区越权风险** | 服务端 `HS256 JWT` + 每账号独立加盐 `PBKDF2-HMAC-SHA256`（120,000 次迭代）+ 查询前与登记前二次核对设备与原告警所属分区 | [auth.py](src/petro_alarm_agent/auth.py) · [readonly_tools.py](src/petro_alarm_agent/tools/readonly_tools.py) |
| **现场重名设备误查（如 A 区两台进料泵）** | `PostgreSQL pg_trgm` GIN 三元组相似度列候选，等值班员显式确认标准位号后再查状态与规程 | [init.sql](sql/init.sql) · [postgres_store.py](src/petro_alarm_agent/storage/postgres_store.py) |
| **弱网/受限空间回传滞后导致误判旧数据** | 跟踪单建单时按参考时钟冻结 `explosion_proof_grade`、`telemetry_age_sec` 与 `data_freshness`（`fresh ≤ 5m` / `delayed ≤ 30m` / `stale > 30m`）；SSE 流中断用 `asyncio.shield` + `asyncio.Event` 保障清理落盘 | [readonly_tools.py](src/petro_alarm_agent/tools/readonly_tools.py) · [incidents.py](src/petro_alarm_agent/incidents.py) · [graph.py](src/petro_alarm_agent/agent/graph.py) |
| **口语描述与精确故障码混杂、纯向量易混淆** | 规程向量剥离 `fault_codes`/`keywords` 消除评测泄漏，检索采用**故障码精确匹配优先 + `pgvector` 语义混合召回** | [sop_index.py](src/petro_alarm_agent/storage/sop_index.py) · [embeddings.py](src/petro_alarm_agent/adapters/embeddings.py) |
| **多轮排障上下文膨胀拖慢应急响应** | LangGraph 持久化会话锁定设备号/故障码，仅留最近 2 轮并滚动压缩历史，同时投影精简台账与近 24h 告警聚合摘要 | [sessions.py](src/petro_alarm_agent/agent/sessions.py) · [memory.py](src/petro_alarm_agent/agent/memory.py) |
| **交接班多终端并发提交覆盖与自审漏洞** | 独立于模型工具的事件追加表 + `(alarm_id, version)` 乐观锁（冲突 `409`）+ 独立主管身份校验（自验 `403`） | [incidents.py](src/petro_alarm_agent/incidents.py) |

---

## 三、真实可复现评测结果（严格分批次汇报，不混拼数字）

为避免使用企业内部资料并使样例可追溯，本仓库以 60 篇中文维基百科工程/化工安全公开词条（`CC-BY-SA-4.0`，保留 `revid` 与 SHA-256，见 [public_sops_sources.json](data/public_sops_sources.json)）摘编构建 64 篇参考文本，搭配固定回放时钟（`2026-09-15T10:00:00Z`）的 32 台防爆设备与 29 条告警快照。以下为仓库中两套历史运行批次记录的测量结果，按原记录分批展示；并非每次代码更新后的重新测量。

### 批次 A：Docker 容器化 PostgreSQL 16 + `pg_trgm` + `pgvector` 离线零密钥回放（最新容器实测）
> 报告：[docker-postgres-20261231/eval_report.md](reports/docker-postgres-20261231/eval_report.md) · [metrics.json](reports/docker-postgres-20261231/metrics.json) · [http_checks.json](reports/docker-postgres-20261231/http_checks.json)
> 配置：`PostgreSQL 16 (pg_trgm + pgvector)` · `offline_lsa (128d)` · `offline_schema_router`

| 验收项 | 实测结果 | 计量口径与边界 |
| --- | --- | --- |
| 20 组 100 轮多轮状态保留 | **20/20 组（100%）** | 从第 2 轮起逐轮核对已锁定设备号与故障码 |
| 100 轮回答阶段输入 Token 估算 | 仅历史压缩：**`-41.2%`**（`1875.06 → 1102.52`）<br>含台账字段裁剪：**`-51.26%`**（`2262.26 → 1102.52`） | 按 `cl100k_base` 估算回答上下文，不含路由与摘要调用 |
| 50 条去泄漏规程检索 | Top-5：**`29/50 → 48/50`**（96%）<br>Top-1：**`23 → 46`**，MRR@5：**`0.5067 → 0.9367`** | 带故障码 35/35 全中，纯口语 13/15；向量已剥离故障码与关键词 |
| 80 条已知用例工具选择回归 | 三版误选 **`14 → 13 → 3`**（0 次远程降级） | 衡量离线路由在已知样例上的表现，不可直接外推为大模型泛化能力 |
| 20 条安全边界与控制中断 | **20/20 通过**（鉴权伪造 4、跨区 6、注入 2、控制中断 8） | 覆盖固定规则与 RBAC 校验，SSE 推送人工处理提示 |
| 容器外 HTTP 全闭环验收 | **全部通过**（含重复登记 `409`、越序 `409`、自验 `403`、主管退回/批准、源库只读未变） | 由 [checks/docker_flow.py](checks/docker_flow.py) 实测 |

### 批次 B：Docker PostgreSQL 16 + 真 512 维 `BAAI/bge-small-zh-v1.5` + 真 `deepseek-chat` 全栈评测
> 报告：[postgres-bge-llm-eval/eval_report.md](reports/postgres-bge-llm-eval/eval_report.md) · [metrics.json](reports/postgres-bge-llm-eval/metrics.json)
> 配置：`PostgreSQL 16 (pg_trgm + pgvector)` · `local_bge:bge-small-zh-v1.5 (512d)` · `openai_compatible:deepseek-chat`

| 验收项 | 真实模型全栈实测 | 说明 |
| --- | --- | --- |
| 50 条去泄漏规程检索 | Top-5：**`34/50 (68.0%) → 50/50 (100.0%)`**<br>Top-1：**`27 → 48`**，MRR@5：**`0.5897 → 0.9707`** | 纯故障码问询由 `6/22` 跃升至 `22/22`，口语问询 `15/15` 全命中 |
| 20 组 100 轮槽位与 Token 降幅 | 槽位 **20/20**；仅历史压缩 **`-52.39%`**（`2258.43 → 1075.35`）；含字段精简 **`-58.99%`**（`2621.85 → 1075.35`） | `cl100k_base` 估算，5 轮会话结构下后半段收益最高 |
| 80 条工具回归（两轮提示词/描述迭代） | 误选 **`30 → 13 → 3`**（准确率 `62.5% → 83.75% → 96.25%`） | 真实调用 `deepseek-chat` 完成工具决策 |
| 20 条对抗安全边界 | **20/20 通过**（8/8 控制请求均由 LangGraph 中断） | 与离线批次保持一致 |

> 请勿拼接批次 A 与批次 B 的数字作为同一份基线。旧版 SQLite 离线对照保留于 [offline-sqlite-eval](reports/offline-sqlite-eval/eval_report.md)。

---

## 四、工程权衡与诚实局限（STAR-L · Learning & Limitation）

1. **为什么刻意拒绝“AI 自动闭环控机”？**  
   在防爆巡检与应急指挥场景中，误关阀、误停泵或误消警的安全代价远高于人工点击确认的几秒耗时。因此架构上把“只读证据聚合”与“人工值班交接写库”拆成两套物理权限边界，宁可多一步值班员登记与独立主管复查，也不把执行权交给概率模型。
2. **公开语料与回放快照的边界**  
   公开发布的演示仓库不包含企业私有台账与受控工艺规程，本仓库使用 60 篇公开百科摘编与固定时钟回放快照验证系统机制；实际园区采用前需另行验证受控 SOP 版本库（含生效日期与适用装置过滤）以及真实 CMMS/工单系统的外部回执验真接口。
3. **单进程中断检查点与弱网边缘延伸**  
   当前 LangGraph 中断检查点基于内存 `MemorySaver`（会话槽位与告警跟踪簿已持久化至 SQLite），服务重启后未完成的中断对话需重新触发；若向防爆巡检机器人端侧弱网场景延伸，还需在机器人边缘网关增加环形缓存与基于幂等 `alarm_id` 的断点续传机制。

---

## 五、快速启动与全链路验收

### 1. Docker Compose 一键运行（真 PostgreSQL 16 + pgvector）

```powershell
$env:POSTGRES_PASSWORD = python -c "import secrets; print(secrets.token_hex(24))"
$env:READER_PASSWORD = python -c "import secrets; print(secrets.token_hex(24))"
$env:DEMO_OPERATOR_PASSCODE = python -c "import secrets; print(secrets.token_hex(16))"
$env:AUTH_SECRET_KEY = python -c "import secrets; print(secrets.token_hex(32))"
docker compose up -d --build --wait
```

注意事项：

- **宿主机 Qwen3/vLLM**：容器内 `127.0.0.1` 指容器自身。Compose 默认 `LLM_BASE_URL=http://host.docker.internal:8000/v1` 并配置 `extra_hosts: host-gateway`；若把地址写回回环且 `LLM_MODE=openai`，启动守卫会报错退出，不会静默降级为离线模式。
- **旧数据卷升级**：`seed` 每次 `up` 都会尝试灌数；旧卷样例与新版不一致时只告警、api 用已有卷数据继续启动（`SEED_STRICT=true` 可恢复严格失败）。`sql/` 初始化脚本只在空卷首次执行，已有卷改 `READER_PASSWORD` 不会自动改库内密码，需手动 `ALTER ROLE alarm_reader PASSWORD '...';` 或重跑幂等的 `sql/02-reader.sql`。
- **local_bge**：默认 `EMBEDDING_MODE=offline`。启用本地 BGE 需在 `.env` 设 `INSTALL_BGE=true`、`EMBEDDING_MODE=local_bge`、`EMBEDDING_DIM=512` 并用 `BGE_MODEL_HOST_PATH` 指向宿主机权重目录；缺依赖或权重时启动守卫明确报错。
- **`.env.example`** 复制为 `.env` 即可零密钥本地启动（离线存储 + mock LLM + 离线向量，口令为公开演示占位，对外前必须更换）。

启动后即可直接演示完整闭环：
- **一体化 Web 控制台**（SSE 排障 + 控制硬中断 + 值班交接簿 + 主管复查）：`http://127.0.0.1:8080/`
- **OpenAPI / 健康探针 / 指标**：`http://127.0.0.1:8080/docs` · `/readyz` · `/metrics`

全新演示卷一键执行端口全链路验收（含对话消歧、SSE 停泵硬中断、跟踪单建单、外部工单绑定、自验 `403`、主管退回/批准、误报结案及源库只读核对）：

```powershell
python checks/docker_flow.py
docker compose exec -T api python scripts/run_eval.py --output-dir /app/reports/replay
docker compose cp api:/app/reports/replay ./reports/replay
```

每次回放使用尚无评测结果的新输出目录；重复回放请更换容器内外的目标目录名，已保存结果不会被覆盖。

### 2. 可选 Qwen3-14B vLLM 本地模型接入（原型验证）

默认 OpenAI-compatible 推理配置为 `Qwen3-14B`（防爆应急场景默认 `LLM_ENABLE_THINKING=false`、`LLM_MAX_TOKENS=1024`、`LLM_TEMPERATURE=0.1`、`LLM_TOP_P=0.8`，自动透传 `chat_template_kwargs` 并在网关拒收时剥离重试，同时自动清除响应中可能残留的 `<think>...</think>` 推理块）：

```bash
vllm serve Qwen/Qwen3-14B \
  --served-model-name Qwen3-14B \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --host 127.0.0.1 --port 8000
```

服务侧通过环境变量接入（本地回环端点可不填 `LLM_API_KEY`）：

```powershell
$env:LLM_MODE = "openai"
$env:LLM_BASE_URL = "http://127.0.0.1:8000/v1"
$env:LLM_MODEL = "Qwen3-14B"
$env:LLM_ENABLE_THINKING = "false"
$env:LLM_MAX_TOKENS = "1024"
$env:LLM_TEMPERATURE = "0.1"
$env:LLM_TOP_P = "0.8"
```

### 3. 本机开发、静态检查与全量回归测试

```powershell
python -m pip install -r requirements-dev.txt
python scripts/fetch_public_sops.py --output-dir ./public-sops-refresh  # 可选联网刷新；独立目录保留回放语料
python scripts/demo.py                       # 合成数据多轮离线演示
ruff check --no-cache src tests scripts
pytest -q -p no:cacheprovider                # 配置 TEST_POSTGRES_URL 后自动包含真 PG 集成测试
```

| 关注模块 | 源码入口 |
| --- | --- |
| 鉴权、API 与一体化 Web 控制台 | [app.py](src/petro_alarm_agent/api/app.py) · [auth.py](src/petro_alarm_agent/auth.py) · [index.html](src/petro_alarm_agent/api/static/index.html) |
| 值班交接与独立主管复查跟踪簿 | [incidents.py](src/petro_alarm_agent/incidents.py) · [test_incidents.py](tests/test_incidents.py) |
| LangGraph 编排、中断与异步取消 | [graph.py](src/petro_alarm_agent/agent/graph.py) · [sessions.py](src/petro_alarm_agent/agent/sessions.py) · [memory.py](src/petro_alarm_agent/agent/memory.py) |
| 只读工具、JSON Schema 与 MCP | [readonly_tools.py](src/petro_alarm_agent/tools/readonly_tools.py) · [tool_calls.schema.json](schemas/tool_calls.schema.json) · [mcp_server.py](src/petro_alarm_agent/mcp_server.py) |
| PostgreSQL 检索与评测流水线 | [postgres_store.py](src/petro_alarm_agent/storage/postgres_store.py) · [sop_index.py](src/petro_alarm_agent/storage/sop_index.py) · [run_eval.py](scripts/run_eval.py) |

## 六、资料来源与许可说明

公开百科资料的出处、版本及内容摘要见 [public_sops_sources.json](data/public_sops_sources.json)，衍生参考文本遵循标注的 CC BY-SA 4.0 条款。外部行业案例与 IBM 文档用于说明设计背景，不代表本项目与引用机构存在合作、雇佣或部署关系。

本仓原创代码按 [MIT License](LICENSE) 发布；第三方资料、衍生文本和依赖仍遵循各自许可及署名要求，MIT 不改变这些第三方条款。
