# Real-v2 复跑说明

> 历史 real-v2 94/100 的精确复现使用提交 `3acf08fe0022b8c8ee789f9bfa495d403f64b10b`；后续普通向量一致性、并发与计分契约维护未改动冻结评测脚本或已发布结果，不能将历史模型实测自动视为新版重新运行。

本版本是公开历史事故档案查询的离线工程评测，和主 Agent 的业务工具选择任务分开。阅读 [评分与冻结协议](PROTOCOL.md)、[候选及标签指纹](holdout_manifest.json)、[开发权重](rank_config.json)、[选证门控](decision_config.json) 和 [运行冻结指纹](frozen_run.json)。

## 运行环境

先按 [real-v1 模型准备和 Docker Compose 说明](../real_v1/README.md) 下载并核验 Qwen3-8B-Q4_K_M 与 BGE-M3-ONNX 权重、NOAA 原始 CSV。实验使用同一个已校验 CSV，不用重新生成清单。基于 Windows RTX 4060 Laptop GPU 8GB、宿主 llama.cpp Vulkan，实际采用2并发槽、8192总上下文、20层GPU、6 CPU线程、微批512、批2048；BGE-M3 在 Docker CPU 容器以6线程编码。具体时间受硬件、后台任务影响。

启动模型服务时参照 v1 说明，将槽位参数改成 `-np 2 -c 8192 -ngl 20 -t 6 -tb 8 -ub 512 -b 2048 --cache-ram 0`，仍关闭思考、使用 Q4_K_M 与回环地址（Compose 默认端口28423）。新建隔离 Compose 项目及空输出目录，不导入旧测试结果。启用 PostgreSQL vector 扩展；用 Compose 的 seed 服务执行仅会话内临时表检索。

## 按冻结参数复现独立测试

在仓库根目录，依照 real-v1 设置 REAL_HOME 和 `$dc`，确保 `/inputs/NOAA.csv` 为原快照、`/out` 是新的空结果目录。

```powershell
docker @dc run --rm --no-deps api python benchmarks/real_v2/encode_holdout.py /inputs/NOAA.csv /out/heldout-vectors
docker @dc run --rm --no-deps seed python benchmarks/real_v2/evaluate.py holdout /inputs/NOAA.csv /out/heldout-vectors /out/heldout.json
docker @dc run --rm --no-deps api python benchmarks/real_v2/verify_report.py /out/heldout.json
docker @dc run --rm --no-deps api python benchmarks/real_v2/test_v2.py
```

最后一个验证器独立重算100个正例、20个负例的分数，核对候选上限、ID归属及冻结哈希。没有复用旧测试题答案或根据独立测试结果更新参数。

开发过程独立记录于 [报告目录](../../reports/real-v2/README.md)。仅在 v1 旧数据上进行参数对比，应在一个可写的独立开发副本中运行；不要对冻结的 v2 测试集重复调参。初步方案和最终方案均如实记录。真实 Qwen 可能把正确的首位候选改错，因此最终门控只允许证据得分接近的模型改选；高置信排名可保留原首位，不构成模型独立验证，低证据时弃答。


## 单条历史档案查询（不计入评分）

准备 real-v1 的开发语料向量缓存后，可调用 `lookup_v2.py`，例如：

```powershell
docker @dc run --rm --no-deps seed python benchmarks/real_v2/lookup_v2.py /inputs/NOAA.csv /out/vectors "Wellhead oil spill near Eloi Bay, Louisiana"
```

这条旧开发示例实际通过真实BGE-M3与Qwen3-8B返回 NOAA 11235号记录，模型请求耗时2197ms；它不属于独立测试集，也不计入分数。
