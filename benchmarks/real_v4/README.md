# 公开事故档案的检索、重排和拒答

输入事故标题，在候选档案中找到对应的原始记录。证据不足时返回空出处。此模块使用公开档案，和园区台账、中文规程问询分别评测。见[独立评测报告](../../reports/real-v4/README.md)、[旧版十条误选](../../reports/real-v4/misses-v2.md)和[评测前协议](PROTOCOL.md)。

## 如何判断两个描述是否指向同一事故

相同城市里可能发生两次油膜泄漏。若两份档案都没有提及查询中的船名，只看第一名领先多少，很容易把最相似的记录误认为同一事件。

```text
事故标题
    |-- BGE-M3语义向量
    |-- 单词、相邻词对、字符三元组
    |-- 事件描述与地点分别匹配
    v
多路排名融合，合并候选，保留每条路径能找出的不同记录
    v
16项绝对匹配特征 --> 逻辑回归重排 --> 前五份证据
                                       |
                         以标题与正文哈希打乱顺序
                                       v
                           Qwen3-8B盲选或弃答
                                       v
                       校准后的证据判断 --> 原始记录或空出处
```

[稀疏索引](evidence.py)在建库时生成词表、逆文档频率、BM25权重和归一化矩阵。地点单独编码，标题存在分号时分别提取事件和地点，同时保留整句检索。库中从未出现的查询词仍占覆盖率分母。系统不读取候选原始标题，也不把记录ID作为模型特征。

[重排训练](train.py)以真实标题和同一记录为正配对，以相似但来自其他记录的候选为负配对。训练数据与校准数据使用不同的查询。模型学习16个绝对匹配信号，排名用于获取候选，不用候选间的相对分差决定是否给出出处。对未被召回的正确记录不做人工补入。

[校准结果](weights.json)保留了Qwen明确弃答时的扣分。模型投票给某一候选带来的额外权重为0。最终排序取决于重排器，Qwen的作用是提示证据不足。原始输出不属于A至E或Z时记为无效，不能计作正确拒答。

## 启动和复跑

沿用[v1的权重校验及容器环境](../real_v1/README.md)。运行目录为仓库根目录，先设置REAL_HOME、数据库和演示账户变量。快照是[NOAA官方CSV](https://incidentnews.noaa.gov/raw/index)，原文件SHA-256为 `4d4358a5e29d564abb019446e2ae6ce0ce7772e1435d272e5b2c21a621ba9c75`。官方更新后的CSV可能不同，此时程序将停止，不能用新快照覆盖历史成绩。

```powershell
$dc = @('compose','-p','petro-v4','-f','docker-compose.yml','-f','benchmarks/real_v1/compose.yaml')
docker @dc up -d --wait bge postgres
docker @dc exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "CREATE EXTENSION IF NOT EXISTS vector;"'
```

在独立终端使用llama.cpp b13880的Vulkan构建。实测参数如下。

```powershell
& "$env:REAL_HOME/llama/llama-server.exe" -m "$env:REAL_HOME/Qwen3-8B-Q4_K_M.gguf" -a Qwen3-8B --host 127.0.0.1 --port 28423 --jinja --reasoning off -np 2 -c 8192 -ngl 26 -fa on -ctk q8_0 -ctv q8_0 -t 6 -tb 8 -ub 512 -b 2048 --cache-ram 0 --fit off
```

复跑时使用新输出目录，沿用已冻结的清单和参数。编码和推理分开计时。脚本按文本批次核对向量的顺序、维度和范数。

```powershell
docker @dc run --rm --no-deps -T api python benchmarks/real_v4/split.py encode /inputs/NOAA.csv /out/replay4/test
docker @dc run --rm --no-deps -T -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 seed python benchmarks/real_v4/run.py /inputs/NOAA.csv /out/replay4/test /out/replay4/heldout.json
docker @dc run --rm --no-deps -T api python benchmarks/real_v4/tools/verify.py /out/replay4/heldout.json /inputs/NOAA.csv
```

只核对已发布结果时，在安装项目依赖并设置PYTHONPATH=src的环境运行以下三行，无需下载模型。验证程序按行重新计算决策和分母，并核对快速服务索引与冻结检索的数值等价性。有原始CSV时可再传入文件路径，核对展示顺序、候选内容及提示词哈希。

```powershell
python benchmarks/real_v4/test_evidence.py
python benchmarks/real_v4/tools/test_archive.py
python benchmarks/real_v4/tools/verify.py reports/real-v4/heldout.json
```

## 单次查询与批量服务

[Archive](tools/archive.py)在进程启动时构建一次`FastIndex`（单遍文档分词、`uint64`向量化三元组、`complex64`融合`bm+1j*presence`、RRF Top-32复用Top-8、零边界前缀`topk`及`N=1`倒排`bincount`路径），与冻结[evidence.py](evidence.py)在160条开发题上保持160/160排序一致（最大logit差`4.54e-6`），实测建索引`627.8→300.0ms`（2.09×）、160题批量排序`118.0→70.4ms`（1.68×）、单条交互查询P50由`7.45ms`降至`1.57ms`（4.76×）。下面用v1开发库演示，需先按v1说明编码开发正文到/out/vectors。输出包含所选档案网址、证据状态和是否实际调用Qwen。传入多个标题时自动复用向量客户端并以2线程并行派发匹配`llama-server -np 2`。

```powershell
docker @dc run --rm --no-deps -T seed python benchmarks/real_v4/tools/archive.py /inputs/NOAA.csv /out/vectors "Wellhead oil spill near Eloi Bay, Louisiana"
```

交互路径会先枚举六种合法模型回答的最终决定。若六种回答都指向同一结果，直接返回该结果。否则真实调用模型。在160条开发集真实运行对照中，154/160条满足决策不变条件（924次反事实核对全通过），模型调用由160次降至6次，派发耗时由`179.43s`降至`6.49s`（`FastIndex`版`7.01s`），160/160最终选择完全一致（见[all对照](../../reports/real-v4/dev-dispatch-all.json)与[adaptive对照](../../reports/real-v4/dev-dispatch-adaptive.json)）。传入 `--force-model` 可强制每题完整推理。独立测试始终强制完整推理。两种路径在合法输出下可比较，模型不可用、返回非法内容或需要逐题保留推理日志时，运行语义不同。

## 开发过程

开发集复现需要v1向量和[原开发分区](dev.json)。用[开发数据脚本](dev_data.py)编码v1全部标题到/out/v4/dev。旧校准分区的向量保存在/out/v3-abstention/dev，复用798份旧正文，另外编码100份正文和160条查询。[开发集盲选输出](dev_choices.json)用于复核校准参数。[开发集性能脚本](tools/profile_dev.py)的模式为all、adaptive和audit。每个计时模式必须使用独立的输出文件。公开测试结果只供验收，后续若据此调整模型，应另外准备新的独立评测集。
