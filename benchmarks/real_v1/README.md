# 在Docker里复跑Qwen3-8B和BGE-M3

这套配置提供两个入口。值班对话仍查演示台账和规程，历史事故查询直接读NOAA公开档案。两者复用本地模型服务，记录分表存放，返回的证据各有来源。先读[样本与判分口径](PROTOCOL.md)，或直接看[已发布结果](../../reports/real-v1/README.md)。

## 运行环境

示例在Windows、PowerShell 7和Docker Desktop的Linux容器中执行。使用支持`!override`的Compose 2.24.4及以上版本。宿主机准备Python 3.11以上、Vulkan驱动和[llama.cpp b13880](https://github.com/ggml-org/llama.cpp/releases/tag/b13880)。本轮使用Windows x64 Vulkan版，压缩包SHA-256为`7cdfd16bd222b31295d97ef27154d55a0604b097fa6231e773dd00152900b95a`。使用其他推理引擎时需要重新校验工具调用格式及模型元数据。

模型和原始CSV均存放在仓库外。[Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF)采用Apache-2.0许可，[BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)采用MIT许可，[NOAA数据](https://incidentnews.noaa.gov/raw/index)属于公有领域。下载脚本从模型发布方的ModelScope仓库拉取权重。GGUF和ONNX权重合计约7.3GB，另需预留Docker镜像和缓存空间。每个模型文件都会核对SHA-256。官方CSV有新增行时，程序只回放已冻结的ID，并逐条核对正文及查询标题指纹。

### 1. 准备文件

在仓库根目录执行。将解压后的`llama-server.exe`及配套动态库放到下面的`llama`目录。初次下载可能较久，已有文件可直接校验。

```powershell
$env:REAL_HOME = 'D:/workspace/petro-real'
$homeDir = $env:REAL_HOME
New-Item -ItemType Directory -Force "$homeDir/out" | Out-Null
python benchmarks/real_v1/assets.py $homeDir
```

### 2. 启动语言模型

在单独的PowerShell窗口运行服务，保持仅监听回环地址。Windows上的Docker Desktop通过`host.docker.internal`访问该端口。下面使用4个并发槽，每槽3,072个上下文词元，关闭思考输出。推理批次和硬件影响耗时，复跑时请记录实际参数。

```powershell
$homeDir = 'D:/workspace/petro-real'
& "$homeDir/llama/llama-server.exe" -m "$homeDir/Qwen3-8B-Q4_K_M.gguf" `
  -a Qwen3-8B --host 127.0.0.1 --port 28423 --jinja --reasoning off `
  -np 4 -c 12288 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -t 7 -tb 8 `
  -ub 256 -b 1024 --cache-ram 512 --fit off
```

本轮工具回放按上述参数执行。公开事故选证需要一次读入五段文字，实际将`-ub 256 -b 1024 --cache-ram 512`换成`-ub 1024 -b 4096 --cache-ram 0`。两次使用相同的GGUF文件、上下文长度和生成配置，程序为两个任务分别设置输出词元上限。

### 3. 启动PostgreSQL和向量服务

回到第一个窗口。沿用已有项目的数据库环境配置也可以。下方为新项目生成仅本次终端有效的随机口令，已有数据卷需继续使用创建时的口令。使用独立项目名，避免旧库的128维向量影响评测。

```powershell
$env:POSTGRES_PASSWORD = [guid]::NewGuid().ToString('N')
$env:READER_PASSWORD = [guid]::NewGuid().ToString('N')
$env:DEMO_OPERATOR_PASSCODE = [guid]::NewGuid().ToString('N')
$env:AUTH_SECRET_KEY = [guid]::NewGuid().ToString('N')
$dc = @('compose','-p','petroreal','-f','docker-compose.yml','-f','benchmarks/real_v1/compose.yaml')
docker @dc config --quiet
docker @dc build api bge
docker @dc up -d --wait postgres bge
docker @dc run --rm --no-deps seed
docker @dc exec -T bge python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/health').read())"
Invoke-RestMethod http://127.0.0.1:28423/v1/models
```

BGE-M3通过ONNX Runtime在CPU上运行。服务启动时会检查池化输出是否与首词元向量归一化后的结果一致。每个输入最多2,048个词元，超限返回400，客户端遇到编码错误立即停止。要在值班台使用这两个模型，可继续执行`docker @dc up -d --no-deps api`，就绪地址为`http://127.0.0.1:28425/readyz`。

### 4. 跑公开档案检索与选证

```powershell
docker @dc run --rm --no-deps api python benchmarks/real_v1/noaa.py /inputs/NOAA.csv --encode /out/vectors
docker @dc run --rm --no-deps seed python benchmarks/real_v1/incidents.py /inputs/NOAA.csv /out
```

第一步用真实BGE-M3逐批编码正文和标题。第二步借用初始化容器的数据库身份建会话级临时表，载入正文向量，完成精确近邻查询后断开连接。Qwen只读前五候选的文字。评测结果写入`out/incidents.json`。临时表随连接释放，值班对话账号仍保持只读。

网络中断时可在同一工作目录继续。重跑独立实验需要新的空输出目录，避免混用此前的向量和模型响应。评测脚本拒绝覆盖完成的报告。

### 5. 查询单条档案

完成向量化之后，可以输入短标题、地点或设备描述。命令返回候选档案链接和选中的出处，模型弃答时`source`为空。这个命令不写入评测结果。下例实测选中了[11235号事件](https://incidentnews.noaa.gov/incident/11235)。

```powershell
docker @dc run --rm --no-deps seed python benchmarks/real_v1/lookup.py /inputs/NOAA.csv /out "Wellhead oil spill near Eloi Bay, Louisiana"
```

### 6. 对照巡检项目的旧题

```powershell
docker @dc run --rm --no-deps api python benchmarks/real_v1/sop.py /out/sop.json
docker run --rm -v "${PWD}:/project:ro" -v "${homeDir}/out:/out" -w /project `
  -e PYTHONPATH=/project/src petro-alarm-agent:real-v1 python benchmarks/real_v1/qwen_tools.py /out/qwen_tools.json
```

第一条命令核对64篇规程和库内向量，再运行原50条检索问询。第二条直接调用Qwen，根据原44份文件的指纹复跑160条合成问询，仅测工具选择和参数，未调用检索。评分同时检查模型实际处理的样本与预先指定的144条普通问询。任一低于85%或出现模型回退，脚本均保存报告并以非零状态退出。

### 7. 复核和关闭

```powershell
docker run --rm -v "${PWD}:/project:ro" -v "${homeDir}/out:/out:ro" -w /project `
  -e PYTHONPATH=/project/src petro-alarm-agent:real-v1 python benchmarks/real_v1/verify_results.py /out
docker @dc stop
```

复核命令不调用模型。省略最后的`/out`参数，可以用仓库内已发布的结果复算。完成后在模型窗口按Ctrl+C停止推理服务。

本轮另运行了原项目316项测试，以及[5项计分测试](test_scoring.py)，均通过。新增测试覆盖无命中、弃答、无效字母、分母、向量错位和85%阈值边界等情况，可在项目镜像内运行`python benchmarks/real_v1/test_scoring.py`。
