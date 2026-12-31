# 巡检机器人告警排查助手

值班员问“进料泵怎么了”，台账里有两台进料泵。确认是P-101A后，最近一天又查出两条告警，分别涉及轴承振动和电机温度。要找到对应的检修规程，还得知道这次排查的是哪一条。

值班员可以在同一个会话里查台账、选告警、找规程。需要现场跟进时，按告警编号登记跟踪单，处理完再交给主管复查。

## 启动服务

在仓库根目录用PowerShell运行下面的命令。Docker Compose会启动PostgreSQL，导入演示数据，再启动FastAPI。默认用本地规则选择工具，用LSA生成规程向量。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d --build --wait
Invoke-RestMethod http://127.0.0.1:8080/readyz
```

打开[值班台](http://127.0.0.1:8080/)，选择A区值班员`op_zone_a`。初次使用示例配置时，口令是`demo-passcode-change-me`。如果已有配置，使用`.env`中的`DEMO_OPERATOR_PASSCODE`。

演示数据固定在UTC时间2026年9月15日10点。会话里的“近24小时”相对于这个时间计算，每次重放都能查到同一批告警。

## 跑一遍排查流程

在同一个会话里依次发送下面四句话。

| 输入 | 观察结果 |
| --- | --- |
| 查一下进料泵的状态 | 候选设备中有P-101A和P-101B，等待确认位号。 |
| P-101A | 显示设备状态、最近上报时间和告警数量。 |
| 查它近24小时告警记录 | 列出轴承振动超标和电机绕组温度超限两条记录。 |
| ALM-PMP-101对应的处置规程是什么 | 返回告警ALM-001，引用《离心泵轴承振动异常排查规程》第3.1节。 |

两个编号用在不同的地方。`ALM-PMP-101`是故障码，同一类故障可以出现多次。`ALM-001`指向这一次上报，登记跟踪单时用它。

### 把处理结果交给下一班

1. 用`op_zone_a`为P-101A的`ALM-001`登记跟踪单，核对记录上的上报时间和设备信息。
2. 现场确认异常后填入外部工单号，例如`WO-DEMO-010`。处理完成后写下复测记录，提交主管复查。若核实为误报，填写判断依据后按误报结案。
3. 切换到主管`sup_ab`，打开待复查列表。资料齐全就批准归档，缺少复测记录就写明原因退回。值班员补齐记录后可以再次提交。

设备台账和告警库只读，跟踪单另行保存。有人在对话里要求远程停泵时，工作流会暂停并通知值班员接管。值班台记录接管回执，设备操作留给现场控制系统。

## 从提问到规程引用

![值班台、会话、只读查询与规程检索的调用关系](docs/architecture.svg)

[LangGraph工作流](src/petro_alarm_agent/agent/graph.py)负责选择工具和处理追问。[会话状态](src/petro_alarm_agent/agent/sessions.py)单独保存已确认的设备号和故障码。例如，列出两条告警后，`active_fault_code`仍为空。选中轴承振动告警后再追问“这一故障现场听诊和油质核对要点是什么”，会话沿用`P-101A`和`ALM-PMP-101`。

[只读工具](src/petro_alarm_agent/tools/readonly_tools.py)按值班员的分区查设备和告警。[PostgreSQL查询](src/petro_alarm_agent/storage/postgres_store.py)用pg_trgm查找名称相近的设备，用故障码和pgvector检索相关规程。定位一条引用时，可以从答复里的规程编号和章节回查[演示语料](data/sops.json)。

[跟踪单](src/petro_alarm_agent/incidents.py)按告警编号登记。每次提交都带上当前版本号，两个人同时处理一张单时，后提交的一方会收到HTTP 409，需要先读取最新记录。

## 开发与验证

只看对话流程可以跳过Docker。用Python 3.12在虚拟环境中运行下面的命令，脚本会用SQLite跑完一次设备确认、告警查询、规程引用和人工接管。

```powershell
python -m pip install -r requirements-dev.txt
python -X utf8 scripts/demo.py
python -m pytest -q
```

联调时打开[接口文档](http://127.0.0.1:8080/docs)。[容器验收脚本](checks/docker_flow.py)演示了从登录到主管归档的完整请求，也检查重复登记、跳过现场核实和本人审批这三种情况。运行条件和历史报告见[回放与评测](reports/README.md)。

要接入自己的模型服务，在[环境配置](.env.example)中设置`LLM_MODE=openai`、`LLM_BASE_URL`和`LLM_MODEL`，然后重新执行启动命令。地址需要从API容器内可达。工具路由和规程向量可以分别切换，便于单独比较两处改动的效果。

## 数据来源与许可

设备和告警是合成的演示数据。规程示例引用中文维基百科，衍生文本按CC BY-SA 4.0发布。[来源清单](data/public_sops_sources.json)列出了每份规程对应的原文、修订版本和内容摘要。项目代码使用[MIT许可证](LICENSE)。
