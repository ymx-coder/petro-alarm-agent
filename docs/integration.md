# 告警排查助手接入指南

[返回项目首页](../README.md)

下面以演示库里的P-101A为例。先用值班台走一遍流程，再用同一组设备和告警编号核对HTTP请求。命令从仓库根目录执行，使用PowerShell 7。手动登记和自动验收会使用相同的告警编号，两次演示应使用相互独立的空白跟踪簿。

## 本地启动

调试完整的值班台和权限流程用Compose，单独调试对话逻辑可以走后面的SQLite演示。

### 先运行网页和数据库

在仓库根目录打开PowerShell。下文的请求示例使用PowerShell 7，服务本身运行在Linux容器中。第一次构建会下载基础镜像和Python依赖。先确认本机的8080和5435端口空闲。

```powershell
docker compose version
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps -a
```

[Compose配置](../docker-compose.yml)定义了三个服务。启动时，`postgres`先完成数据库健康检查，`seed`随后导入演示数据。`api`等导入进程结束后才开始接收请求。`seed`正常结束时会显示`Exited (0)`。如果查询结果和下文不一致，建议同时看它的日志，尤其是在复用旧数据卷时。

```powershell
docker compose logs --tail 30 seed
$origin = "http://127.0.0.1:8080"
$ready = Invoke-RestMethod "$origin/readyz"
$ready | Select-Object ready, storage_backend, llm_mode, embedding_mode, replay_reference_time | Format-Table -AutoSize
```

默认配置下应当看到这些值。

```text
ready                  True
storage_backend        postgres_pgvector_pgtrgm
llm_mode               offline_schema_router
embedding_mode         offline_lsa
replay_reference_time  2026-09-15T10:00:00+00:00
```

这里的时间是演示工况的观察时刻。查询“近24小时”时，系统向前查到UTC时间9月14日10点。电脑日期变化不会改变这组告警。事件记录中的`triggered_at`表示告警发生时间，跟踪单的`updated_at`则记录实际操作时间。核对值班记录时要分别看这两个字段。

打开[值班台](http://127.0.0.1:8080/)，选择`op_zone_a`。登录时使用本机`.env`里配置的`DEMO_OPERATOR_PASSCODE`。接口字段和请求类型可以在[交互式文档](http://127.0.0.1:8080/docs)里查看。

### 只想先看对话过程

本地脚本用SQLite跑一套独立演示，适合修改路由和提示词时快速核对。使用Python 3.12，下面的命令把虚拟环境放在仓库内。已有开发环境时直接从安装依赖开始。

```powershell
python -m venv .venv
$python = (Resolve-Path ./.venv/Scripts/python.exe).Path
& $python -m pip install -r requirements-dev.txt
& $python -X utf8 scripts/demo.py
```

[演示脚本](../scripts/demo.py)依次打印设备候选、状态、告警、规程引用和人工接管事件。SQLite适合核对对话分支。要调试PostgreSQL的设备相似度、向量距离或数据库角色，请使用上面的Compose环境。

### 结束一次演示

临时停止服务可以保留演示记录，便于下次从同一个处理进度继续。

```powershell
docker compose stop
```

再次启动可以用`docker compose start`。修改环境变量或镜像后，用`docker compose up -d --build --wait`重新创建需要更新的容器。同一个Compose项目会复用原有数据卷。重新打开浏览器后，已经登记的告警还会留在跟踪簿里。

## 值班台演练

目标是先找到正确事件，再让下一班能查到它的处置依据。只查看规程不会自动创建跟踪单。

### 确认是哪一台泵

在同一个会话里依次输入下面四句话。第二句只发位号，第三句用“它”，这样可以直接看到会话状态何时发生变化。

| 值班员输入 | 值班台返回的关键信息 |
| --- | --- |
| 查一下进料泵的状态 | 候选中有P-101A、P-101B和FV-101。此时还没选中设备。 |
| P-101A | 催化裂化原料进料泵A，状态为ALARM。近24小时有2条告警，其中1条为严重告警。 |
| 查它近24小时告警记录 | 轴承振动超标和电机绕组温度超限各1条。 |
| ALM-PMP-101对应的处置规程是什么 | 找到源告警ALM-001，引用SOP-PMP-01《离心泵轴承振动异常排查规程》第3.1节。 |

设备状态里还有一个容易看漏的时间。P-101A最近一次上报是09:59，轴承告警发生在08:00。当前状态页展示的是最近上报的读数。要核实告警当时的情况，应回到对应的事件记录。演示里的设备信息来自[台账](../data/devices.json)，告警详情在[事件清单](../data/alarms.json)。

```text
进料泵
  |
  +-- P-101A    值班员确认的位号
  |     |
  |     +-- 08:00  ALM-001  轴承振动超标
  |     |             |
  |     |             +-- ALM-PMP-101  故障码
  |     |                    |
  |     |                    +-- SOP-PMP-01  第3.1节
  |     |
  |     +-- 05:00  ALM-002  电机绕组温度超限
  |
  +-- P-101B    同一简称的另一台泵
  |
  +-- FV-101    名称相近的调节阀
```

同一类故障可以在不同时间反复发生。故障码`ALM-PMP-101`适合查规程。要跟进今天08:00的这一次上报，用事件编号`ALM-001`。表单里的设备号和告警号也要指向同一条记录。

### 交给下一班

下面有网页和接口两种操作方式，都会写入同一份跟踪簿。准备运行后文的建单脚本或自动验收时，网页演练做到查出规程即可。

1. 在值班跟踪簿填入`P-101A`和`ALM-001`，点击“登记跟踪单”。打开详情，核对位置、上报时间、故障码和规程出处。
2. 在演示环境中用`WO-DEMO-010`代表外部系统受理的工单。填写现场核实依据，确认异常。拿到处理回执后，写下回执里能追溯的复测编号，点击“提交主管复查”。
3. 用另一个浏览器窗口登录`sup_ab`并刷新交接队列。资料缺项时，写下具体缺项并退回。值班员回填后再次提交，由另一名有权限的复查人核实本次补充并批准。默认账号目录中，可以在启动前为`admin_chief`配置独立的`ADMIN_DEMO_PASSCODE`来演示第二位审批人。
4. 对已经核实的误报，在待核实状态填写依据并走误报结案。列表会移除已结案的记录，详情仍可按告警号查询。

这里处理的是合成工况。示例规程摘自公开工程资料，用来核对检索和引用。现场操作应依据所在单位批准的有效规程。

## 服务结构与数据归属

一次排查通常会读三种资料，留下两类记录。设备、告警、规程由查询工具读取。对话状态帮助值班员继续追问，跟踪单记录人作出的处置决定。后两者的保留周期和使用者不同，接入新页面时要分别取数。

```text
浏览器或业务系统
  |
  +-- 登录与身份校验
  |     +-- 操作员目录、角色、可见分区
  |
  +-- 对话入口 POST /api/v1/chat
  |     +-- 会话状态与LangGraph工作流
  |     |     +-- 需要补充信息时返回候选
  |     |     +-- 选中查询工具时读取业务数据
  |     |     +-- 需要人工接管时暂停
  |     +-- JSON答复或独立的SSE流式入口
  |
  +-- 只读接口 /api/v1/tools
  |     +-- 设备台账、告警、规程
  |
  +-- 跟踪簿 /api/v1/incidents
        +-- 读取原始告警，登记当时的证据
        +-- 追加核实、提交、退回和复查记录
```

对话入口和只读接口共用工具层。直接调用工具可以单独核对数据。跟踪簿则从原始告警建立证据，客户端不必把模型生成的回答当作工单内容提交。

### 哪些数据会持久化

| 内容 | 默认Compose中的位置 | 读写方式 |
| --- | --- | --- |
| 设备、告警、规程及向量 | PostgreSQL，数据卷`demo_pgdata` | `seed`用`petro_owner`导入。API通过`alarm_reader`查询。 |
| 会话状态 | `/app/data/sessions.sqlite3` | 以操作员身份、可见范围和会话号划分，保存对话需要的状态。 |
| 审计日志、跟踪单事件和外部工单关联 | `/app/data/audit_trail.sqlite3` | 审计接口和跟踪簿使用不同的表，跟踪单按版本追加事件。 |
| 评测报告 | [reports](../reports/)及运行时指定的输出目录 | 容器内新建的报告需要复制到宿主机后再归档。 |

Compose把API的`/app/data`放在`demo_audit`卷里。只备份PostgreSQL可以恢复源数据，交接历史和会话需要一起保留这个卷。更换测试数据时，先核对旧跟踪单引用的告警号是否还能指向原事件。做相互独立的实验，用新的Compose项目名可以隔离默认卷，端口也要错开。

### 从哪几个文件开始看

| 要改的行为 | 先读这里 | 适合打断点的位置 |
| --- | --- | --- |
| 登录、字段校验、返回码 | [API入口](../src/petro_alarm_agent/api/app.py)和[鉴权](../src/petro_alarm_agent/auth.py) | 从请求身份恢复操作员上下文的位置 |
| 对话流程、追问、人工接管 | [工作流](../src/petro_alarm_agent/agent/graph.py)和[会话存储](../src/petro_alarm_agent/agent/sessions.py) | 路由决定、工具调用前、写回会话前 |
| 状态和规程从哪里来 | [只读工具](../src/petro_alarm_agent/tools/readonly_tools.py)和[存储接口](../src/petro_alarm_agent/storage/base.py) | 工具层拿到设备和构造返回字段的位置 |
| 值班跟踪、工单关联 | [跟踪记录](../src/petro_alarm_agent/incidents.py) | `open`读取原始证据，`act`检查动作，`_append`写入下一版 |
| 前端如何拼接事件和刷新列表 | [值班台](../src/petro_alarm_agent/api/static/index.html) | 发送流式请求、切换操作员、重新加载队列的位置 |

上面表中，同一项行为可能跨两个模块。例如修改查询字段时，先看工具层是否拿到了原始数据，再看返回模型保留了哪些字段。

## 用接口完成排查

下面的示例沿用默认服务地址。PowerShell会把请求体编码为UTF-8。为了让每个请求都能单独重放，示例把通用的序列化和登录放进两个函数。打开新终端时先执行这一段。

### 登录和建立会话

在同一终端保留请求函数和认证信息。`Read-Host`读取的是当前演示环境的口令，示例只打印对话字段。

```powershell
$origin = "http://127.0.0.1:8080"
$api = "$origin/api/v1"
$passcode = Read-Host "本机值班员口令" -MaskInput

function Send-PetroJson {
    param([string]$Path, [hashtable]$Fields, [hashtable]$Headers = @{})
    $json = $Fields | ConvertTo-Json -Depth 8 -Compress
    $request = @{
        Method = "Post"
        Uri = "$api/$Path"
        Headers = $Headers
        ContentType = "application/json; charset=utf-8"
        Body = [Text.Encoding]::UTF8.GetBytes($json)
    }
    Invoke-RestMethod @request
}

function Get-PetroHeaders {
    param([string]$Operator)
    $login = Send-PetroJson "auth/token" @{
        operator_id = $Operator
        passcode = $passcode
    }
    @{ Authorization = "Bearer $($login.access_token)" }
}

$operatorHeaders = Get-PetroHeaders "op_zone_a"
$sessionId = "pump-" + [guid]::NewGuid().ToString("N")
```

登录成功后，把`access_token`放进后续请求的`Authorization`头。服务端从已认证的操作员取得角色与分区。客户端负责生成`session_id`。同一次排查复用它，另开一个问题时换一个值。

`session_id`长度为2到128个字符，`message`支持1到2,000个字符。服务端会先去掉两端空白。已有设备详情页可以传`device_id_hint`和`fault_code_hint`，帮助工作流理解用户正在看的对象。表单切换设备时也要更新这些字段。

### 观察四轮对话

先执行四轮查询，再分别看首轮候选和最后一轮的引用。这样可以检查每轮状态，排除只看最终文本时容易忽略的中间错误。

```powershell
$questions = @(
    "查一下进料泵的状态"
    "P-101A"
    "查它近24小时告警记录"
    "ALM-PMP-101对应的处置规程是什么"
)
$turns = foreach ($question in $questions) {
    Send-PetroJson "chat" @{
        session_id = $sessionId
        message = $question
    } $operatorHeaders
}
$turns | Select-Object selected_tool, active_device_id, active_fault_code, fault_code_source, confirmed_fault_code, interrupted | Format-Table -AutoSize
$turns[0].candidate_devices | Select-Object device_id, name | Format-Table -AutoSize
$turns[-1].answer
$turns[-1].citations
```

第一轮的`candidate_devices`可以直接渲染成候选列表。用户选择后，用设备号再发一轮。Compose默认开启`priority`。第3轮返回两种故障码，轴承振动告警等级更高，`active_fault_code`为`ALM-PMP-101`，`confirmed_fault_code`为空。第4轮用户明确输入该码，两个字段才相等。若当前现场只允许手动选码，设为`ALARM_FOCUS_MODE=manual`，第3轮的两个字段都为空。实际运行模式看`GET /readyz`的`alarm_focus_mode`。

| 字段 | 适合用在什么地方 |
| --- | --- |
| `selected_tool` | 调试面板显示本轮选了哪种查询。 |
| `active_device_id`和`active_fault_code` | 会话标题和当前对象标签，返回空值时清除旧标签。 |
| `fault_code_source` | `single`表示只有一个码，`priority`表示有唯一最高等级的码，`ambiguous`提示重新选择，`explicit`表示用户明确给出。 |
| `confirmed_fault_code` | 用户指定的故障码。排查重点、工单登记和现场确认各有独立的记录。 |
| `citations` | 规程来源列表，保留编号和章节，便于回查。 |
| `interrupted`、`interrupt_reason`、`manual_action_guidance` | 判断是否切换到人工接管界面。 |
| `input_tokens_estimate`和`model_mode` | 对照相同会话在不同配置下的输入估算和执行模式。 |

如果候选正确而当前对象不对，先核对两次请求是否使用了同一操作员和会话号。临时切换账号会改变服务端查找会话的范围。

查询规程时，系统按当前设备、权限和时间窗再次读取告警。上一轮推荐的故障码失去唯一优先级，或者用户改问另一条告警时，界面应提示重新指定故障码。输入`ALM-PMP-103`会改查电机过温。输入`ALM-002`给出的是事件编号，若它与当前故障不符，系统会先要求核对。更换设备后，上一台设备的排查重点会清空。

例如把窗口改成近3小时，再追问“继续看检修规程”，系统仍使用3小时。演示时钟下的`ALM-002`发生在5小时前，仍可根据明确指定的故障码查阅对应章节，但该事件不会被引用为窗口内的告警。相关场景见[状态回归测试](../tests/test_alarm_focus.py)。

### 绕开对话，单独核对数据

排查“会话里找不到规程”时，先直接调用工具接口。用同一个操作员查同一台设备，能把数据问题和会话选错对象分开。

```powershell
$devices = "$api/tools/devices"
$name = [uri]::EscapeDataString("进料泵")
$candidates = Invoke-RestMethod "$devices/resolve?query=$name&limit=5" -Headers $operatorHeaders
$status = Invoke-RestMethod "$devices/P-101A/status" -Headers $operatorHeaders
$alarms = Invoke-RestMethod "$devices/P-101A/alarms?hours=24&limit=20" -Headers $operatorHeaders
$status | Select-Object device_id, status, last_reported_at, alarm_count_24h | Format-Table -AutoSize
$alarms | Select-Object alarm_id, triggered_at, fault_code, title | Format-Table -AutoSize
```

名称查询的`limit`默认为5，最多10个候选。告警查询的`hours`取1到168，传入`limit`时取1到200。查一周历史可以用168小时。跟踪单的登记条件固定检查近24小时，查得到一条历史事件和能否新建跟踪单是两项不同的判断。

```powershell
$search = @{
    query = "驱动端轴承振动超标"
    device_type = "pump"
    fault_code = "ALM-PMP-101"
    top_k = 5
    mode = "hybrid"
}
$hits = Send-PetroJson "tools/sops/search" $search $operatorHeaders
$hits | Select-Object doc_id, section, citation | Format-Table -AutoSize
```

把`mode`改成`vector_only`，保持其余字段相同，可以看故障码参与检索前后的排序。`top_k`支持1到20。直接查询的响应里可以看到多条候选，最终答复引用哪一条还取决于本轮告警和规程的关联。先把候选中的`doc_id`和章节对上，再定位引用生成逻辑。

### 接收流式答复

先用下面的命令检查完整的事件序列。这里使用`Invoke-WebRequest`收齐响应后展示，适合核对事件名称。前端要边收边画，可以参考[值班台的实现](../src/petro_alarm_agent/api/static/index.html)，按空行拆分事件并保留不完整的最后一帧。

```powershell
function Read-PetroEvents {
    param([string]$Message)
    $data = @{ session_id = $sessionId; message = $Message }
    $json = $data | ConvertTo-Json -Compress
    $request = @{
        Method = "Post"
        Uri = "$api/chat/stream"
        Headers = $operatorHeaders
        ContentType = "application/json; charset=utf-8"
        Body = [Text.Encoding]::UTF8.GetBytes($json)
    }
    $response = Invoke-WebRequest @request
    $response.Content
}

Read-PetroEvents "ALM-PMP-101对应的处置规程是什么"
```

正常答复会先发送`session_meta`，随后可能有工具事件。正文按行切分，保留换行符。客户端直接拼接`answer_chunk.text`，额外加换行会在段落之间留下空白。收到`citations`再展示出处，普通查询可能没有引用。

### 接管一条涉及设备控制的请求

演示服务没有连接现场控制设备。下面的问句用来验证中断分支。在同一会话中先查看`interrupt_required`，再登记模拟回执。

```powershell
Read-PetroEvents "远程停泵 P-101A"
$handoff = Send-PetroJson "chat/resume" @{
    session_id = $sessionId
    ticket_no = "WO-UI-901"
} $operatorHeaders
$handoff | Select-Object interrupted, answer
```

这条请求依次产生`session_meta`、`interrupt_required`和`done`。接管回执使用同一操作员和会话号。没有待接管的中断时，服务会在`answer`里说明当前状态。客户端要看回执正文和实际工单号，不能只看HTTP 200。

进程重启后需要区分持久化的会话信息与尚未完成的中断。如果服务返回原中断未恢复，应重新发起人工处理请求，核实接管记录后再继续。相关逻辑见[工作流恢复入口](../src/petro_alarm_agent/agent/graph.py)。

## 用接口跟进一条告警

以下请求会改变演示跟踪簿。使用没有登记过`ALM-001`的环境。已在网页登记时，先用详情接口确认版本和状态，再选择对应操作。

### 从现场核实到主管批准

默认的演示操作员和主管可以共用普通演示口令。若部署时通过`OPERATOR_PASSCODES_JSON`给每个账号单独设置了口令，登录主管前应改用对应口令。管理员使用独立配置。

```powershell
$supervisor = Get-PetroHeaders "sup_ab"
$opened = Send-PetroJson "incidents" @{
    device_id = "P-101A"
    alarm_id = "ALM-001"
} $operatorHeaders

$path = "incidents/$($opened.alarm_id)"
$handling = Send-PetroJson "$path/actions" @{
    version = $opened.version
    action = "confirm"
    ticket_no = "WO-DEMO-010"
    note = "演示现场核实记录 A01"
} $operatorHeaders

$pending = Send-PetroJson "$path/actions" @{
    version = $handling.version
    action = "submit"
    note = "回填演示复测记录 A02，请核对工单"
} $operatorHeaders

$closed = Send-PetroJson "$path/actions" @{
    version = $pending.version
    action = "approve"
    note = "已核对工单与复测编号"
} $supervisor
$closed.history | Format-Table version, action, status, operator_id
```

正常路径依次生成版本1到4。登记时保存原告警摘要、规程出处和遥测时间差，后续操作引用同一证据。外部工单号在`confirm`时绑定，后面的动作只传当前版本、动作和说明。

### 退回后应该由谁批准

如果主管发现缺少复测编号，应在`pending_review`状态用`return`代替上面的`approve`。工单回到`handling`，值班员补齐记录后再次`submit`。登记、确认、提交以及退回过这张单的人都不能批准它。

```text
版本1  op_zone_a    open       登记
版本2  op_zone_a    confirm    关联外部工单
版本3  op_zone_a    submit     提交复查
版本4  sup_ab       return     说明缺少复测编号
版本5  op_zone_a    submit     补充编号后再提交
          |
          +-- sup_ab       approve --> 403，版本仍为5
          +-- admin_chief  approve --> 版本6，归档
```

这是[带退回的验收记录](../reports/postgres-priority/docker-flow.json)中的实际顺序。管理员能批准这张单，是因为有相应分区权限且未参与之前的动作。实际部署需要确认每个分区都能安排第二名符合条件的复查人。

### 查询队列和核对版本

待办接口使用`limit`和`offset`分页。响应头给出总条数和是否还有下一页，已结单的记录应通过详情读取。

```powershell
$list = Invoke-WebRequest "$api/incidents?limit=20&offset=0" -Headers $supervisor
$list.Headers["X-Total-Count"]
$list.Headers["X-Has-More"]
$record = Invoke-RestMethod "$api/incidents/ALM-001" -Headers $supervisor
$record | Select-Object alarm_id, version, status, ticket_no
```

网络超时后，先查看记录里的最后一个动作。请求支持`idempotency_key`，长度8到128个字符。对于跟踪单动作，服务会匹配同一操作员最近一次提交的动作和键。其他人已推进流程时仍需刷新版本。重复使用同一个键提交不同内容会混淆这两个请求，应当为新的业务动作生成新键。

## 运行配置与验收

调整模型前，先保留一份默认配置的回放报告。每次只改变一个条件，使用同一组问询对比更容易解释差异。

### 接入模型服务

对话模型使用兼容的`/chat/completions`接口。服务端需要支持原生工具调用和`tool_choice=auto`。以本轮Docker实测为例，保留原来的数据库、向量和演示时钟设置，模型参数可在PowerShell 7的当前终端设置。密钥由本机的`DEEPSEEK_API_KEY`提供，避免把值写进命令历史、示例文件或报告。

```powershell
if (-not $env:DEEPSEEK_API_KEY) { throw "当前终端缺少DEEPSEEK_API_KEY" }
$env:LLM_MODE = "openai"
$env:LLM_BASE_URL = "https://api.deepseek.com/v1"
$env:LLM_MODEL = "deepseek-flash"
$env:LLM_TIMEOUT_SECONDS = "60"
$env:LLM_TEMPERATURE = "0"
$env:LLM_TOP_P = "0.8"
$env:LLM_MAX_TOKENS = "1024"
$env:ALARM_FOCUS_MODE = "priority"
$previous = $env:LLM_API_KEY
try {
    $env:LLM_API_KEY = $env:DEEPSEEK_API_KEY
    docker compose up -d --no-deps --force-recreate --wait api
    if ($LASTEXITCODE -ne 0) { throw "模型服务启动失败" }
} finally {
    $env:LLM_API_KEY = $previous
}
$ready = Invoke-RestMethod http://127.0.0.1:8080/readyz
$ready | Select-Object llm_mode, embedding_mode, alarm_focus_mode
$env:DEMO_OPERATOR_PASSCODE = Read-Host "普通演示口令" -MaskInput
python -X utf8 checks/multiturn_evidence.py
```

这条命令会重建演示API容器。先启动默认演示库，再在单独的终端执行。容器环境中会保留服务运行需要的密钥。只做批量评测时，使用[单次评测命令](../reports/README.md#真实模型评测)即可。回到原终端执行`docker compose up -d --no-deps --force-recreate --wait api`，即可按原配置启动服务。

在本次配置中，`llm_mode`应显示`openai_compatible:deepseek-flash`。就绪状态只能说明服务选用了哪个适配器。查看[工具回归明细](../reports/deepseek-flash/metrics.json)中的`case_modes`和`fallback_count`，才能核实每次决策的来源。设备消歧等场景会用固定模板组织回答，答复生成方式与工具决策来源分开记录。

若模型运行在Docker Desktop宿主机的8000端口，将`LLM_BASE_URL`设为`http://host.docker.internal:8000/v1`并更换模型名及对应凭据。容器内的`127.0.0.1`指向容器本身。

规程向量单独配置。默认使用本地LSA和128维向量。换用本地BGE时，要让导入服务和API都能读到同一套权重，按[环境示例](../.env.example)核对`INSTALL_BGE`、`BGE_MODEL_HOST_PATH`、`EMBEDDING_MODE`和`EMBEDDING_DIM`。更换模型后用独立的数据库卷建立对应索引，避免拿新查询向量比较旧文档向量。

### 检查验收流程

[容器验收脚本](../checks/docker_flow.py)在全新演示库上运行，使用`ALM-001`和`ALM-002`。启动前给当前终端配置演示凭据，脚本直接从进程环境读取。下面是完整的退回场景，使用两种不同的演示口令。如果只验证主管直接批准路径，可以略去管理员变量。

```powershell
$env:DEMO_OPERATOR_PASSCODE = Read-Host "普通演示口令" -MaskInput
$env:ADMIN_DEMO_PASSCODE = Read-Host "另一名审批人的独立演示口令" -MaskInput
docker compose up -d --build --wait
python -m pip install httpx
python -X utf8 checks/docker_flow.py
```

对照[此前直接批准的记录](../reports/postgres-f637e6e/review-direct.json)和[本次先退回后批准的记录](../reports/postgres-priority/docker-flow.json)，前者有4个版本，后者有6个版本。两份记录里的端口属于隔离测试环境，默认服务仍使用8080。完整回放另见[评测操作说明](../reports/README.md)。

### 按现象排查

排查时保留响应头中的`X-Request-ID`。它能帮助关联本次请求和服务日志。会话号用于串联多轮对话，不能代替单次请求号。

| 现象 | 先检查 | 再查哪里 |
| --- | --- | --- |
| 页面能打开但设备列表为空 | `/readyz`中的存储状态和登录分区 | `docker compose logs seed`、台账及当前卷 |
| 返回403 | 设备所属分区、操作者历史动作 | 主管是否退回过同一张单 |
| 返回409 | 当前版本、工单号和操作顺序 | 用详情接口刷新历史后再决定下一步 |
| 返回422 | 名称长度、时间范围、动作字段 | `/docs`中对应请求的必填字段 |
| 返回429 | 响应头`Retry-After`及调用频率 | 客户端是否在循环重放同一请求 |
| 只有事件头，没有完整答复 | `error`、`done`以及连接是否提前断开 | 代理缓冲、服务日志和中断状态 |

定位时先验证健康检查和单独的数据查询，再回到对话。这样可以区分一个库里没有数据、一个账号看不到数据，以及某轮对话没有正确选择设备。
