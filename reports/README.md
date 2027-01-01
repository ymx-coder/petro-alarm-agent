# 告警排查回放与评测

当前版本在同一个PostgreSQL演示库上做了两次完整回放。默认配置下，20组多轮对话全部保留了正确的设备号和故障码。运行环境与其他指标见[评测报告](postgres-priority/eval_report.md)和[首页](../README.md#评测与结果)。

## 从第2轮看两种选码方式

每组有5轮，首轮允许用户使用设备简称。从第2轮起，[评分器](../src/petro_alarm_agent/evaluation/conversations.py)要求每轮同时满足设备号正确、故障码正确、对话未中断。任一轮失败，整组就失败。

| 运行记录 | 第2轮查完列表时的状态 | 整组通过 |
| --- | --- | --- |
| [旧版本 f637e6e](postgres-f637e6e/metrics.json) | 20组故障码均为空 | 0/20 |
| [当前镜像，manual](postgres-priority/manual.json) | 等待用户输入，20组故障码均为空 | 0/20 |
| [当前镜像，priority](postgres-priority/metrics.json) | 15组只有一个码，另5组有唯一最高等级的码 | 20/20 |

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

## 跑批量回放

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
