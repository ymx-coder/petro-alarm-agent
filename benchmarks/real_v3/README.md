# 独立真实事故档案 v3：校准证据不足拒答

先阅读 [冻结协议](PROTOCOL.md)、[样本清单](manifest.json)、[开发集校准](calibration.json)、[开测前冻结记录](frozen_run.json)。该实验只评估 NOAA 历史档案原始 ID 的检索与选证。与 v2 同样的 Qwen3-8B、BGE-M3、混合排序和模型提示，在同一批新独立测试题的相同原始 Qwen 响应上比较两种接受策略。`base_gate` 只否决旧策略拟接受但证据不足的记录，不把拒答改成强答。`0.5497101727341722` 是开发集五折 OOF 选择的门控分值阈值，不是模型保证正确的概率。

## 复现

沿用 [real-v1 模型准备](../real_v1/README.md) 中官方模型资产的哈希核验、原始冻结 NOAA CSV 及 BGE 启动方式，并使用新空输出目录。开发资料中的 v1 `documents.npy` 必须包含原始按输入批次指纹命名的全部向量文件；脚本逐批核对行顺序与单位范数。模型服务器应监听本机回环地址，以实际 Qwen3-8B Q4_K_M 模型提供 OpenAI 兼容 `/v1` API。以下示例假设它监听 28424，BGE 已在专用 Docker 网络 `petro-v3-eval` 上启动（容器名 `petro-v3-bge`，CPU 6 线程、端口 8000，仅网络内部访问）。

```powershell
$root = 'D:/workspace/petro-real'
$repo = (Get-Location).Path
$result = "$root/out/v3-reproduce"
New-Item -ItemType Directory $result -ErrorAction Stop | Out-Null
$mount = @('--rm','--network','petro-v3-eval',
  '--mount',"type=bind,source=$repo,target=/project,readonly",
  '--mount',"type=bind,source=$root/sources,target=/inputs,readonly",
  '--mount',"type=bind,source=$root/out/vectors,target=/old,readonly",
  '--mount',"type=bind,source=$result,target=/out",'-w','/project',
  '-e','PYTHONPATH=/project/src','-e','PYTHONDONTWRITEBYTECODE=1',
  '-e','EMBEDDING_BASE_URL=http://petro-v3-bge:8000/v1',
  '-e','LLM_BASE_URL=http://host.docker.internal:28424/v1',
  'petro-alarm-agent:real-v1')

docker run @mount python benchmarks/real_v3/encode.py /inputs/NOAA.csv /old /out/test test
docker run @mount python benchmarks/real_v3/run.py evaluate /inputs/NOAA.csv /old /out/test /out/heldout.json test
docker run @mount python benchmarks/real_v3/verify.py /out/heldout.json
docker run @mount python benchmarks/real_v3/test_v3.py
```

上述已发布冻结参数复跑不再拟合；不同推理运行可存在极少量排序/模型非确定性，以实际记录为准。若需再做开发实验，从**独立未提交工作副本**去除该副本已有 `calibration.json` 和 `frozen_run.json`，使用 `encode.py ... /out/dev dev`、`run.py evaluate ... /out/dev /out/development.json dev`、`run.py calibrate /out/development.json`（校准写入独立工作副本），随后执行 `freeze_run.py`，把新的模型权重哈希和训练报告指纹冻结后才允许测试。绝不能在共享工作副本删除旧报告或根据独立测试结果重新拟合。已发布的配置与报告保留为历史证据。

可用 `lookup.py` 在开发档案库查询用户输入；先运行开发文档编码，然后：

```powershell
docker run @mount python benchmarks/real_v3/lookup.py /inputs/NOAA.csv /old /out/dev 'Wellhead oil spill near Eloi Bay, Louisiana'
```

返回的 `source` 可能为空（证据不足），`previous_source` 为旧策略结果。此 CLI 不接入企业实际生产告警，也不修改 LangGraph 主业务路径。
