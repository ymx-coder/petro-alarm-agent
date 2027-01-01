# v2 的 10 条错误接受：冻结 v3 参数后的历史错例复盘

2027-01-01 23:37:13（北京时间）已完成 v3 开发集校准与参数冻结，之后才逐条读取下列 v2 旧测试错例。本复盘完全独立于 v3 的模型训练、阈值选择与新测试样本生成。旧库外 20 题中 10 题正确拒答，10 题误选非原始 ID；本任务判分是原档案 ID，不是实际工业处置答案。

| 旧库外原始 ID / 标题 | 误选 ID / 标题提示 | 原决定 | 错因分类与可核对证据 |
|---|---|---|---|
| 6424 Roosevelt Roads Spill; Ensenada Honda Bay, Puerto Rico | 5125 JP5 Spill; Naval Air Station Roosevelt Roads, Puerto Rico | 模型支持，排名1 | 同设施重复事件；目标档案 1986-12-01，候选 1999-10-20，均关联 JP-5，但事件非同一。题目不含年份，歧义无法仅靠设施词解决。 |
| 8450 Mystery Sheen; Off San Diego, CA | 8231 Mystery sheen; 14nm off San Diego, CA | 模型支持，排名1 | 同海域、同泛化事件类型；目标 2012-05-22，候选 2010-06-16。 |
| 6943 T/V Prime Trader; Saint John's River, Jacksonville, Florida | 6401 M/V Falcon Duchess; Jacksonville, Florida | 排名兜底，排名1 | 地域相同但船舶实体不一致：Prime Trader 与 Falcon Duchess；日期亦不同。 |
| 7546 TB Energizer; Anacortes, WA | 10584 BNSF Railway Train Derailment, Swinomish Channel, Anacortes, WA | 排名兜底，排名1 | 地点相同但事故主体/类型与物料不同：Energizer 船舶与 BNSF 列车脱轨，汽油与柴油/润滑油。 |
| 7368 Train Derailment 98; Louisville, Kentucky | 10977 Alaska Railroad Derailment; Curry, Alaska | 排名兜底，排名1，模型答 Z | 泛化事故类型导致匹配，地点与年份冲突，且排名兜底覆盖模型明确拒答。 |
| 6012 Hurricane Katrina Vintage Oil; LA | 7783 Grand Isle 47C; near SE Louisiana Coast | 模型支持，排名1 | 候选正文提到 Hurricane Katrina，但记录的是 2008 年后续慢性小泄漏，而目标为 2005 年记录。主题关联不等同源事件。 |
| 9231 Potomac River; Washington DC | 9194 Reagan Airport JP-4 Spill; Washington, DC | 排名兜底，排名1 | 泛化地点/河流名称歧义；候选确有 Potomac River，但目标是 2016-02-04 柴油事件，候选为 2015-10-30 机场 JP-4 事件。题目本身无物料/日期限制。 |
| 10870 Union Pacific Derailment, Columbia River; Wallula, WA | 8838 Mystery Spill, Naselle River; Naselle River, WA | 模型支持，排名2 | 区域/柴油相似而实体、地点和事故类型均冲突；Wallula 列车脱轨不是 Naselle River 来源不明泄漏。 |
| 6456 F/V Miss Leona; Mitrofania Island, Alaska | 7099 F/V Miss Doreen; Kupreanof Island, Alaska | 排名兜底，排名1 | 同州、船名通用前缀和柴油不能证实同一船舶；Miss Leona 与 Miss Doreen，两个岛屿不同。 |
| 9036 Navy carrier Coral Sea and T/V; Cuba | 7103 M/V Shamwari; 25 miles north of Havana, Cuba | 模型支持，排名2 | 同区域但船舶实体不同，航空母舰 Coral Sea 与商船 Shamwari 非同一事故。 |

归类（互斥主类）：同设施或区域重复/关联事件 3（6424、8450、6012）；明确主体/类型冲突但地理词相似 4（6943、7546、6456、9036）；泛化地点或事故类目与更具体证据冲突/歧义 3（7368、9231、10870）。原选择路径中 `model_supported` 5 条、`rank_supported` 5 条，包含 1 条模型已明确返回 Z 却被排名兜底接受。这个分类是冻结之后的人类可核对诊断，不是训练标签或新阈值的来源。

关键问题在于相对排名高、模型选项命中并不能保证绝对证据强度。v3 仅给旧接受结果增加开发集校准的绝对/相对证据门控；是否兼顾正例必须以另一套独立真实模型实验结果检验，不能用本页旧错例重新打分冒充新测试。
