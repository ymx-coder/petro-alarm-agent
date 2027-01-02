# 告警排查回放与评测

[real-v4 独立真实事故选证与库外拒答](real-v4/README.md)：排除 3,382 个历史编号后的 300 条冻结独立 NOAA 集（150 正 + 150 负），`v4` 选证 **143/150（95.33%）**、库外拒答 **141/150（94.00%）**（同集 `v2` 基线为 144/150 与 72/150，拒答 +46 个百分点）；开发集决策不变短路与 `FastIndex` 将 160 题派发耗时由 `179.43s` 降至 `6.49–7.01s`（160/160 选择一致），单条交互排序 P50 由 `7.45ms` 降至 `1.57ms`。

[real-v2 独立真实事故选证](real-v2/README.md)：100正例严格原始ID匹配，真模型同集基线77/100→优化94/100；20候选外负例正确弃答2/20→10/20。旧55.05%另有样本口径。

[本地模型实测报告](real-v1/README.md)使用Qwen3-8B和BGE-M3，分别记录218个NOAA原始标题的档案选证结果和原有合成用例的表现。实测档案选证为120/218（55.05%），合成题中模型工具决策为125/144。

此前的[DeepSeek独立测试报告](holdout-v1/README.md)记录了冻结提示词后首次运行160条新问询的结果，模型单独决策为141/144（97.92%）。下文保留此前两轮固定回归集和离线对照。模型评测关注工具选择和参数，HTTP回放另核对值班员实际看到的告警事件和规程出处。

## 真实模型评测

2027年1月1日，在隔离的Docker Compose演示库中调用`deepseek-flash`，数据库为PostgreSQL，检索使用pgvector和128维本地LSA向量。两轮都固定`ALARM_FOCUS_MODE=priority`、`LLM_TEMPERATURE=0`、`LLM_TOP_P=0.8`、`LLM_MAX_TOKENS=1024`和60秒请求超时。以下数字来自[首轮明细](deepseek-flash/baseline/metrics.json)和[修订后明细](deepseek-flash/metrics.json)。

| 回放 | v0模型单独决策 | v1模型单独决策 | v2模型单独决策 | v2全流程 | 工具路由降级 |
| --- | --- | --- | --- | --- | --- |
| [首轮](deepseek-flash/baseline/eval_report.md) | 55/72（76.39%） | 57/72（79.17%） | 70/72（97.22%） | 78/80 | 0/216 |
| [修订后](deepseek-flash/eval_report.md) | 56/72（77.78%） | 58/72（80.56%） | 72/72（100%） | 80/80 | 0/216 |

每版的8条设备控制请求由规则提前拦截。模型单独决策只统计其余72条，经`validate_decision`校验后，工具及所需参数都对才得分。v2门槛为85%，72次决策至少需要62次正确。两轮均满足该门槛，同时满足多轮20/20、权限20/20、混合检索Top-5不低于80%且不低于纯向量基线，原脚本均返回0。

两份报告中12个输入指纹有11个相同，唯一差异是`prompts/v2_final.json`。问题、标准答案、工具参数定义、评分脚本和阈值保持一致。首轮使用[修改前的提示词](https://github.com/ymx-coder/petro-alarm-agent/blob/9f5b76f/prompts/v2_final.json)。两次运行中v0和v1各自也有一题的波动，单次结果不足以估计未来请求的准确率。

### 从错例看改动

首轮的两条路由错误都出现在用户用一句话描述现象时。`REG-62`的“专网老掉线”被理解成查看当前在线状态，`REG-63`的“进料泵电机外壳发烫”被理解成查找同名设备。修订后的[提示词](../prompts/v2_final.json)先区分用户想了解排查方法、当前读数还是历史事件。只描述故障现象时可以先查通用规程，具体设备的读数仍需确认位号。

`MT-08`第4轮询问上游缓冲罐和排气的检查方法。首轮保留了位号和故障码，却调用了设备消歧工具。修订后继续查询当前故障的规程。这个例子说明了逐轮检查工具和引用的必要性。两轮都复用了相同的回归集，独立问询集上的效果为[待补充]。

[HTTP回放](deepseek-flash/http-replay.json)另建20个会话，用原始问句走真实接口。答复里的告警编号来自当前设备和时间窗，找不到对应事件时不补编号。正式批量评测中有1次模型写入了其他事件号，服务端丢弃该段回答，改用查询结果和规程摘录。该次发生在答复生成阶段。表格最后一列统计的是工具选择阶段的降级次数。

### 在本机复现

先按[首页](../README.md#快速开始)启动独立的演示库。以下PowerShell 7命令使用当前终端已配置的`DEEPSEEK_API_KEY`，将它只传给一次性的评测进程。模型服务会收到合成问题、必要的历史上下文与工具返回值，并按服务商规则计费。使用自己的模型时先确认接口支持原生工具调用。

```powershell
$container = docker compose ps -q api
if (-not $container) { throw "请先启动API服务" }
if (-not $env:DEEPSEEK_API_KEY) { throw "当前终端缺少DEEPSEEK_API_KEY" }
$run = "live-" + (Get-Date -Format yyyyMMdd-HHmmss)
$previous = $env:LLM_API_KEY
try {
    $env:LLM_API_KEY = $env:DEEPSEEK_API_KEY
    $options = @(
        "exec", "-e", "LLM_API_KEY", "-e", "LLM_MODE=openai",
        "-e", "LLM_BASE_URL=https://api.deepseek.com/v1",
        "-e", "LLM_MODEL=deepseek-flash", "-e", "LLM_TIMEOUT_SECONDS=60",
        "-e", "LLM_TEMPERATURE=0", "-e", "LLM_TOP_P=0.8",
        "-e", "LLM_MAX_TOKENS=1024", "-e", "ALARM_FOCUS_MODE=priority"
    )
    docker @options $container python scripts/run_eval.py --output-dir "/app/reports/$run"
    $gate = $LASTEXITCODE
} finally {
    $env:LLM_API_KEY = $previous
}
docker cp "${container}:/app/reports/$run" "./reports/$run"
if ($LASTEXITCODE -ne 0) { throw "报告复制失败" }
if ($gate -ne 0) { throw "原评测未通过，请查看报告和服务输出" }
python -X utf8 checks/verify_model_run.py "./reports/$run/metrics.json"
```

[核对脚本](../checks/verify_model_run.py)按每条用例的决策来源重新检查分母和错例数，可以直接读取已提交的报告。它不发起模型请求，也不写入评分结果。

```powershell
python -X utf8 checks/verify_model_run.py reports/deepseek-flash/metrics.json
```

上面的`docker exec`只改变这一轮评测的环境，已经运行的网页仍使用启动时的配置。需要复现真实接口回放时，按[接入模型服务](../docs/integration.md#接入模型服务)配置API，确认`/readyz`显示实际模型名，再运行下面的HTTP脚本。

## 从第2轮看两种选码方式

下面是接入远程模型前的离线对照，两种模式使用同一个PostgreSQL演示库。

每组有5轮，首轮允许用户使用设备简称。从第2轮起，[评分器](../src/petro_alarm_agent/evaluation/conversations.py)要求每轮同时满足设备号正确、故障码正确、对话未中断。任一轮失败，整组就失败。

| 运行记录 | 第2轮查完列表时的状态 | 整组通过 |
| --- | --- | --- |
| [旧版本 f637e6e](postgres-f637e6e/metrics.json) | 20组故障码均为空 | 0/20 |
| [离线镜像，manual](postgres-priority/manual.json) | 等待用户输入，20组故障码均为空 | 0/20 |
| [离线镜像，priority](postgres-priority/metrics.json) | 15组只有一个码，另5组有唯一最高等级的码 | 20/20 |

两个模式的差异在于查完告警列表后能否直接追问主要故障。比较三份JSON中的`input_sha256`可以核对12份输入。两次容器回放使用相同镜像，切换`ALARM_FOCUS_MODE`后运行同一个脚本，评分起点与预期值保持一致。

另用[HTTP回放脚本](../checks/multiturn_evidence.py)创建20个随机会话，按所属分区登录。每次对话仅提交会话号和原始问句，收到全部响应后再比对预期值。[逐组结果](postgres-priority/http-replay.json)中，80次状态核对全部通过，第3、4轮的40次回答同时给出了正确的事件号、故障码和规程原文出处，第5轮20次都调用了设备状态工具。这里再次使用原20组对话，只用于交叉检查实际接口。

改了设备查询、告警选择或交接流程，先跑容器验收。改了工具路由、对话历史或规程检索，再跑批量回放，这样更容易定位变化来自哪一步。

## 验收一次交接

按[首页](../README.md)启动服务，在仓库根目录运行下面的命令。脚本会登记`ALM-001`和`ALM-002`，请使用还没处理过这两条告警的演示库。若已手动登记，重复提交会收到HTTP 409。

```powershell
python -m pip install httpx
$env:DEMO_OPERATOR_PASSCODE = Read-Host "普通演示口令" -MaskInput
python -X utf8 checks/docker_flow.py
```

口令要和容器使用的配置一致。[脚本](../checks/docker_flow.py)先核对同一台泵的两条告警，再对比系统推荐和用户选定后的规程引用。默认分支由主管[直接批准](postgres-f637e6e/review-direct.json)。若容器和运行脚本的终端均提供独立的`ADMIN_DEMO_PASSCODE`，脚本还会验证[主管退回、值班员补交与另一名审批人归档](postgres-priority/docker-flow.json)。退回人尝试批准时应收到403。

## 使用服务默认配置跑批量回放

在同一个工作目录执行。每次生成独立目录，方便保留改动前后的结果。

```powershell
$run = "run-" + (Get-Date -Format yyyyMMdd-HHmmss)
docker compose exec -T api python scripts/run_eval.py --output-dir "/app/reports/$run"
$evalExit = $LASTEXITCODE
docker compose cp "api:/app/reports/$run" "./reports/$run"
Get-Content -Encoding UTF8 "./reports/$run/eval_report.md"
$evalExit
```

先看`eval_report.md`里的存储、路由和向量配置。追查某一条失败时，打开同目录的`metrics.json`。默认离线模式没有模型调用，`v2_model_only_accuracy_pct`为`null`。[评测脚本](../scripts/run_eval.py)要求模型单独决策的准确率至少为85%，所以离线模式写完报告后会返回退出码1。

### 重现手动选码对照和HTTP实测

保留正在运行的默认`priority`服务。下面的`-e`只覆盖一次评测进程的配置。HTTP脚本仍然访问原服务，需要在同一终端设置上文的普通演示口令。如果宿主机映射到其他端口，设置`$env:CHECK_PORT`。

```powershell
(Invoke-RestMethod http://127.0.0.1:8080/readyz).alarm_focus_mode
$compare = "$run-manual"
docker compose exec -T -e ALARM_FOCUS_MODE=manual api python scripts/run_eval.py --output-dir "/app/reports/$compare"
$compareExit = $LASTEXITCODE
docker compose cp "api:/app/reports/$compare" "./reports/$compare"
$compareExit
python -X utf8 checks/multiturn_evidence.py
```

接口核对成功时，`sessions_passed`为20，`slots_passed`为80，`evidence_passed`为40，`status_passed`为20。若出现差异，先按`session`找到原问句，再从`slots_2_to_5`定位首个失分轮次。规程原文的正确性还需人工审核。

## 历史结果与评分方法

[本次回放的原始数据](postgres-47d756f/metrics.json)来自提交`47d756f`，使用PostgreSQL、离线路由和LSA向量。

| 检查项 | 这次回放的结果 | 从哪里查原因 |
| --- | --- | --- |
| 多轮对话 | 20组对话均未满足逐轮检查条件 | [多轮对话](../data/multiturn_20.json)和[逐轮打分代码](../src/petro_alarm_agent/evaluation/conversations.py) |
| 规程检索 | 50次问询中，纯向量检索有37次在前5条找到目标规程，加入故障码后有48次 | [目标规程标注](../data/sop_eval_50.json) |
| 工具选择 | 在同一组80条用例上，三个版本分别错14条、13条和3条，工具名和参数都要匹配 | [工具回归用例](../data/tool_selection_regression_80.json) |
| 权限与中断 | 20条用例均返回预期状态码或中断事件 | [请求与预期结果](../data/adversarial_20.json) |

同一份用例在不同版本上的工具回归计数可能不同。例如，历史最终版有3条误选，新一轮有2条误选。两次运行都用离线路由，不能据此推算远程模型的准确率。

### 旧版本为什么20组对话都没通过

以`MT-01`为例，第二轮问的是“我指的是 P-101A，查下它近24小时告警”。这台泵有两条告警，服务返回列表，等值班员选一条。第三轮问“刚才查到的主要故障码”，仍然没有指定具体编号。

评分器从第二轮就要求故障码等于`ALM-PMP-101`。这次20组对话第二轮都有设备号，故障码都为空，后续也没有选定故障。

容器验收另测了已经选定故障的情况。明确输入`ALM-PMP-101`再追问现场核对要点时，响应里仍有设备`P-101A`、故障码`ALM-PMP-101`和原告警`ALM-001`。

### 哪些数字可以比较

检索命中统计目标规程有没有进入前5条。要判断引用是否准确，还要核对答复里的设备、告警记录和规程章节。工具回归统计最终执行的选择，包含规则处理的请求。比较模型时单独查看模型决策的样本数和准确率。

历史报告保留了当时的代码行为和运行配置。对照结果前先核对`metrics.json`里的输入文件摘要。

[PostgreSQL与离线路由](docker-postgres-20261231/eval_report.md)使用离线向量。[PostgreSQL与模型路由](postgres-bge-llm-eval/eval_report.md)同时使用了BGE向量和DeepSeek，和前一组有两处变量不同。[SQLite回放](offline-sqlite-eval/eval_report.md)适合查看本地演示的结果。

[返回项目首页](../README.md)
