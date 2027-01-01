# 真实 NOAA 事故档案 v3：证据不足拒答独立验证（2027-01-01）

## 结果

在另一套冻结、与旧 v1/v2 事故记录和本轮开发集均不相交的 898 份真实 NOAA 历史档案上，使用 **Qwen3-8B Q4_K_M 与 BGE-M3 ONNX 真模型**、原混合召回和同一组实际 Qwen 选项输出，对比旧 v2 决策与新 v3 证据门控。**库内选证正确保持 94/100（94%），库外拒答由 31/60（51.67%）提高至 51/60（85%）**。库外误选由 29 条降到 9 条（少 20 条，相对减少 68.97%）；全部 100 条正例的最终决定逐条一致，没有用牺牲正例来换负例拒答率。

| 同一新独立测试集指标 | v2 决策 | v3 决策 |
|---|---:|---:|
| 库内选证正确（分母 100） | 94 | 94 |
| 库内误选 | 2 | 2 |
| 库内弃答 | 4 | 4 |
| 库外正确拒答（分母 60） | 31 | 51 |
| 库外错误接受 | 29 | 9 |
| 无效模型回复 | 0 | 0 |
| Top-1 命中（仅正例） | 95/100 | 95/100 |
| Top-5 命中（仅正例） | 100/100 | 100/100 |
| 平均模型 HTTP 请求耗时 | 2185.1ms（共享） | 2185.1ms（共享） |

这是**公开历史档案 ID 选证**的受控评估，不是企业 SOP 告警 Agent 的运行准确率、企业问答能力或安全保证。两种策略使用同一批真实模型响应，因此模型耗时相同；没有声称推理加速或单独测得企业端到端时延。旧 v2 历史结果的 10/20（不同样本）只能作为问题背景，不能与本轮分母 60 直接作同集改善对照。本表才是有效配对对照。

## 冻结、真实数据与校准证据

- 数据取自 [NOAA IncidentNews 公开原始 CSV](https://incidentnews.noaa.gov/raw/incidents.csv)。源 CSV 与 v1/v2 同一冻结文件；测试档案与 v1/v2 均无共同源 ID。精确规范化标题/正文重复去除，不宣称人工完成语义级事件聚类去重。标签是 NOAA 原始 ID，库外题中的目标档案不在候选库内。候选不索引标题；只用正文和记录地点/日期/物料字段。开发、测试均 898 候选、100 正例、60 负例，不筛除模型错题。
- 固定原 v2 排序、候选和 Qwen 提示。开发集 160 个真实模型调用，旧门控 92/100 正例、29/60 正确拒答；五折按 query 分组的交叉验证，选择分值阈值 **0.5497101727341722** 的 `base_gate`（仅否决旧已接受源），正例 92/100 保持不变，拒答 48/60。其后仅用全部开发样本拟合固定逻辑回归系数，不用旧 v2 或新测试结果调参。开发集 798 旧 v1 开发档案、100 全新档案，60 新正例和 40 旧开发正例、全部 60 新库外题。v3 测试使用另一组全新档案。
- 北京时间 23:37:13 记录开发报告、阈值、模型权重、18 份源码与配置 SHA-256 [冻结记录](../../benchmarks/real_v3/frozen_run.json)。所有新测试模型调用在此之后；测试完成后复核 18 个冻结文件原样保留。训练依据不含 [旧 10 条错例复盘](legacy_false_accepts.md)（这是冻结以后才开展的诊断）。
- 两组共 320 次真实 Qwen 调用，测试 160/160，完全无模拟或回退。测试 898 篇正文与 160 条标题全部重新编码；开发 100 篇新正文与 160 条标题重新编码；798 篇旧 v1 开发正文通过原向量批次哈希及单位范数核对后复用。Qwen 官方 GGUF 和 BGE ONNX/tokenizer [权重指纹](model_hashes.json) 全部与 v1 `assets.py` 固定值吻合。Docker Python 3.12.16 / sklearn 1.10.0 / NumPy 2.6.0；Windows RTX 4060 Laptop 8188 MiB，llama.cpp Vulkan 20 GPU 层、2 并发槽，总上下文 8192，6 CPU 线程；BGE ONNX Docker CPU 6 线程。测试正文编码 374.49s、标题 10.18s；测试批量排名 2.034s、160 次模型请求循环 177.207s。混合排名使用 NumPy 与稀疏特征，未在此轮重新运行 pgvector；历史 v2 对照另有真实 pgvector 实测。

## 尚未解决的 9 条错误接受（测试完成后的分析）

下表都是 v3 仍接受的错误源。相近区域、河流/海域名称和泛化事件词仍可误导；门控分值不是正确概率。以下只做事后失败分析，**不重新选择阈值，也不删题**。

| 原始库外源 ID / 原题 | 被误选源 ID / 档案标题提示 | 门控分值 |
|---|---|---:|
| 6985 Portside Marina Minor Mystery Spill; Bogue Sound, Morehead City | 7000 Bogue Sound Abandoned Drum | 0.950 |
| 11196 Disabled Vessel near Elk Horn Slough; Moss Landing | 9321 Mystery sheens; off Moss Landing Harbor | 0.606 |
| 6552 F/V Andrew McGee; Whale Passage | 7386 F/V Sea Quayle; Whale Passage | 0.945 |
| 8474 F/V Excellence ammonia release; Dutch Harbor | 6906 Russian Trawler Fire; Dutch Harbor | 0.820 |
| 11037 Spill of Oats into Maumee River; Toledo | 7585 MV Nanticoke; Maumee River in Toledo | 0.767 |
| 1118 Sunken tug FRITZ CENAC; Dauphin Island | 7746 Missing Body Search; Dauphin Island | 0.876 |
| 9768 Mystery Sheen MC 807; Gulf of Mexico | 1055 Marsh Island Mystery Spill | 0.667 |
| 10933 Three-Yacht Fire on the Miami River | 6883 G. H. Vanderborgh Sr.; Miami River | 0.582 |
| 6854 Toledo Seepage; Maumee River | 7585 MV Nanticoke; Maumee River in Toledo | 0.958 |

后续可在另一个全新开发/独立测试拆分上评估明确船舶/单位/事故类型冲突和信息缺失后的澄清策略；以上 9 条已曝光，不能作为下一次独立测试集。

## 可复核产物

- [冻结样本与两阶段协议](../../benchmarks/real_v3/PROTOCOL.md)、[开发集校准配置](../../benchmarks/real_v3/calibration.json)、[冻结记录](../../benchmarks/real_v3/frozen_run.json)
- [逐条开发模型响应与特征](development.json)，SHA-256 `d30285e9b455c3a5697e4e9dc9fa6c65bed12358251aa755e0a207bf4cb550a8`
- [逐条独立测试模型响应与配对结果](heldout.json)，SHA-256 `9ad2c66ac7d07c06f15bc1f7fbc863c461b8793cdefb5935bc25fcd57aedd694`
- Docker `verify.py` 独立重算开发与测试计数，并根据每条实际回复和保存特征重算两策略，全部一致；Docker 五项门控/分组/计分测试复跑全部通过。
- [实际 CLI 冒烟（开发档案库）](lookup-smoke.json)：原 ID 1262 正例两策略均选中；真实库外 ID 10525 旧策略错误选择 6371，新策略返回 `source: null`。这是两次额外真模型调用，不计入独立测试成绩。`lookup.py` 是实际可运行的公共档案查询入口，保留旧 v2 CLI，不改变企业 SOP/运行中 Agent。
- [复跑说明](../../benchmarks/real_v3/README.md)。
