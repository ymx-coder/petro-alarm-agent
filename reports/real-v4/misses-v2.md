# 旧版10条库外误选逐条复核

原始记录见[同一次冻结复跑](../real-v2/frozen-replay.json)，只统计hybrid路径中库外仍给出档案的10条。编号链接到NOAA公开记录。模型看不到原查询对应的完整档案，下面出现的日期和部分细节用于事后辨认不同事故。不能把源记录中才有的日期当成查询条件。

旧策略有两个出口。五次沿用模型所选候选，五次由首位分差放行。在后五次中，四次模型选择的是另一份错误记录，一次明确输出Z。修复对象包括候选打分和最终放行两个环节。

| 库外目标 | 错误返回 | 决策路径 | 误选依据与缺失证据 |
| --- | --- | --- | --- |
| [6424](https://incidentnews.noaa.gov/incident/6424) | [5125](https://incidentnews.noaa.gov/incident/5125) | 模型选中首位 | 两份记录都涉及Roosevelt Roads和航空燃油。查询提到Ensenada Honda Bay，候选只支撑相同基地，分别是1986年、1999年的事故。 |
| [8450](https://incidentnews.noaa.gov/incident/8450) | [8231](https://incidentnews.noaa.gov/incident/8231) | 模型选中首位 | 同在圣迭戈近海发现不明油膜。原题不含年份，单靠标题难以区分2012年和2010年的记录。这类题适合追问发现日期或位置。 |
| [6943](https://incidentnews.noaa.gov/incident/6943) | [6401](https://incidentnews.noaa.gov/incident/6401) | 首位覆盖模型选择 | 河流和城市吻合，船名分别为Prime Trader和Falcon Duchess。只按地名排序会掩盖船名缺失。 |
| [7546](https://incidentnews.noaa.gov/incident/7546) | [10584](https://incidentnews.noaa.gov/incident/10584) | 首位覆盖模型选择 | Anacortes相同，但标题指向驳船，候选写的是铁路脱轨。地点信息比事件主体完整，分差会高估支持度。 |
| [7368](https://incidentnews.noaa.gov/incident/7368) | [10977](https://incidentnews.noaa.gov/incident/10977) | 首位覆盖Z | 查询给出肯塔基州路易斯维尔，候选事故在阿拉斯加。只对上了列车脱轨。候选即使明显领先其他项，也缺少地点支持。 |
| [6012](https://incidentnews.noaa.gov/incident/6012) | [7783](https://incidentnews.noaa.gov/incident/7783) | 模型选中首位 | 候选把卡特里娜飓风作为设施曾受损的历史背景。原题中的Vintage Oil未获对应支持，背景词被误当作当前事件主体。 |
| [9231](https://incidentnews.noaa.gov/incident/9231) | [9194](https://incidentnews.noaa.gov/incident/9194) | 首位覆盖模型选择 | 两份档案都与华盛顿和机场周边有关。原事件是河面油膜，候选为机场管道破裂。原标题过短，不能从地名推出同一次事故。 |
| [10870](https://incidentnews.noaa.gov/incident/10870) | [8838](https://incidentnews.noaa.gov/incident/8838) | 模型选中第二位 | Columbia River出现在接报单位名称中。实际事发地是Naselle River，候选也未支持Wallula和Union Pacific脱轨。 |
| [6456](https://incidentnews.noaa.gov/incident/6456) | [7099](https://incidentnews.noaa.gov/incident/7099) | 首位覆盖模型选择 | 两艘渔船共享船名前缀和州名，Leona与Doreen、Mitrofania与Kupreanof均不同。单词与字符局部重叠没有充分区分专名。 |
| [9036](https://incidentnews.noaa.gov/incident/9036) | [7103](https://incidentnews.noaa.gov/incident/7103) | 模型选中第二位 | 古巴近海只提供地理关联。目标涉及Coral Sea航母与油轮相撞，候选写的是另一艘船倾覆。 |

改动分三层。词项、相邻词对、字符片段、地点、事件主体和向量各自召回，再合并候选。重排器从旧开发文档学习真实配对与高相似误配之间的差异，未命中的查询词仍计入覆盖率分母。最后按单个候选的证据分决定是否给出处，不因其他候选更差而直接放行。

表中的船名、地名和编号均未写入判定代码。相似事件与同名地点依然可能无法区分。若标题缺少区别信息，最终产品可以请求补充日期或设备编号。本次评测只允许选一个档案或拒答。
