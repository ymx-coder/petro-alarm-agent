# 告警排查回放与评测

改了设备查询、告警选择或交接流程，先跑容器验收。改了工具路由、对话历史或规程检索，再跑批量回放，这样更容易定位变化来自哪一步。

## 验收一次交接

按[首页](../README.md)启动服务，在仓库根目录运行下面的命令。脚本会登记`ALM-001`和`ALM-002`，请使用还没处理过这两条告警的演示库。若已手动登记，重复提交会收到HTTP 409。

```powershell
python -m pip install httpx
$env:DEMO_OPERATOR_PASSCODE = "demo-passcode-change-me"
python -X utf8 checks/docker_flow.py
```

口令要和容器使用的配置一致。[脚本](../checks/docker_flow.py)先核对同一台泵的两条告警，再指定`ALM-PMP-101`查找规程。接着，值班员提交处置结果，主管退回一次，值班员补齐复测记录再提交。最后核对异常归档、误报结案和源告警内容，完整返回值见[交接记录](postgres-47d756f/docker-flow.json)。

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

## 如何看结果

[本次回放的原始数据](postgres-47d756f/metrics.json)来自提交`47d756f`，使用PostgreSQL、离线路由和LSA向量。

| 检查项 | 这次回放的结果 | 从哪里查原因 |
| --- | --- | --- |
| 多轮对话 | 20组对话均未满足逐轮检查条件 | [多轮对话](../data/multiturn_20.json)和[逐轮打分代码](../src/petro_alarm_agent/evaluation/conversations.py) |
| 规程检索 | 50次问询中，纯向量检索有37次在前5条找到目标规程，加入故障码后有48次 | [目标规程标注](../data/sop_eval_50.json) |
| 工具选择 | 在同一组80条用例上，三个版本分别错14条、13条和3条，工具名和参数都要匹配 | [工具回归用例](../data/tool_selection_regression_80.json) |
| 权限与中断 | 20条用例均返回预期状态码或中断事件 | [请求与预期结果](../data/adversarial_20.json) |

### 为什么20组对话都没通过

以`MT-01`为例，第二轮问的是“我指的是 P-101A，查下它近24小时告警”。这台泵有两条告警，服务返回列表，等值班员选一条。第三轮问“刚才查到的主要故障码”，仍然没有指定具体编号。

评分器从第二轮就要求故障码等于`ALM-PMP-101`。这次20组对话第二轮都有设备号，故障码都为空，后续也没有选定故障。

容器验收另测了已经选定故障的情况。明确输入`ALM-PMP-101`再追问现场核对要点时，响应里仍有设备`P-101A`、故障码`ALM-PMP-101`和原告警`ALM-001`。

### 哪些数字可以比较

检索命中统计目标规程有没有进入前5条。要判断引用是否准确，还要核对答复里的设备、告警记录和规程章节。工具回归统计最终执行的选择，包含规则处理的请求。比较模型时单独查看模型决策的样本数和准确率。

历史报告保留了当时的代码行为和运行配置。对照结果前先核对`metrics.json`里的输入文件摘要。

[PostgreSQL与离线路由](docker-postgres-20261231/eval_report.md)使用离线向量。[PostgreSQL与模型路由](postgres-bge-llm-eval/eval_report.md)同时使用了BGE向量和DeepSeek，和前一组有两处变量不同。[SQLite回放](offline-sqlite-eval/eval_report.md)适合查看本地演示的结果。

[返回项目首页](../README.md)
