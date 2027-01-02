# 逐条复核历史选证错例

将[旧版逐题输出](../real-v1/incidents.json)中的错误按检索位置分组。原始数据来自[NOAA事故档案](https://incidentnews.noaa.gov/raw/index)。第一列与第三列分别链接目标和误选档案。Z表示模型放弃选择。

最后两列记录复核时的判断和可尝试的改法，不能据此确定模型内部的推理过程。调整依据只取自开发集。冻结后的判定逻辑见[代码](../../benchmarks/real_v2/decision.py)，本表列出的每条建议未必都能转成通用规则。

## 未进入前五（54条）

|目标|原向量排名|原输出|复核发现|改进方向|
|---|---|---|---|---|
|[1039](https://incidentnews.noaa.gov/incident/1039)|前五外|[9753](https://incidentnews.noaa.gov/incident/9753)|目标未入前五。目标只写回收了17.5桶油和野生动物救护，未提地点或管线。误选明确写 Terrebonne Bay 输送管线针孔泄漏，符合标题。|标题缺少日期等区分线索，正文信息又不对称时拒绝单选。|
|[1045](https://incidentnews.noaa.gov/incident/1045)|前五外|[8458](https://incidentnews.noaa.gov/incident/8458)|目标未入前五。两段都写天然气管线泄漏，均未明确事发地为 Mobile。目标提到充氮，误选写海上凝析液和天然气外泄。|通报单位不能替代事发地。需补充位置或处置方式再区分。|
|[1046](https://incidentnews.noaa.gov/incident/1046)|前五外|[9831](https://incidentnews.noaa.gov/incident/9831)|目标未入前五。目标写管线故障及修复，未列地点。误选地点吻合 Lake Washington 和 Port Sulphur，但故障在井口套管。|先核对发生故障的设备，排除井口套管与管线混淆的候选。|
|[1081](https://incidentnews.noaa.gov/incident/1081)|前五外|[9985](https://incidentnews.noaa.gov/incident/9985)|目标未入前五。目标为管道腐蚀泄漏，未列地点。误选写 Belle Chasse 炼厂漏油，未提管线，地名与 Belle Isle 也不同。|核对完整地名和泄漏设施，避免只按地名首词匹配。|
|[1196](https://incidentnews.noaa.gov/incident/1196)|前五外|[6151](https://incidentnews.noaa.gov/incident/6151)|目标未入前五。目标写管线破裂泄漏50至100桶，未给湖名。误选称 Grand Bay 小规模泄漏，无法据此确认 Lake Grande Ecaille。|核实湖泊与海湾的地名关系。缺乏位置依据时拒绝单选。|
|[1225](https://incidentnews.noaa.gov/incident/1225)|前五外|[8499](https://incidentnews.noaa.gov/incident/8499)|目标未入前五。目标写 MP 151区块，误选明确写 West Delta 31区块。两段都提到飞越现场观察油膜。|核对 Main Pass 的缩写 MP，联合匹配海域和区块编号。|
|[1263](https://incidentnews.noaa.gov/incident/1263)|前五外|[10804](https://incidentnews.noaa.gov/incident/10804)|目标未入前五。目标正文仅有 Burn 一词，无法确认地点和设施。误选明确提到 Delta Farms 油田管线泄漏及考虑现场燃烧。|对极短正文标记证据不足，补充原始通报或日期后再判定。|
|[6145](https://incidentnews.noaa.gov/incident/6145)|前五外|[8727](https://incidentnews.noaa.gov/incident/8727)|目标未入前五。两段均为得州近海管线泄漏，均未出现 Planes。目标位于离岸约20英里处，误选在距 Bolivar Point 约8英里的废弃平台。|需确认管线名称或具体位置。只有州名和近海特征时拒绝单选。|
|[6596](https://incidentnews.noaa.gov/incident/6596)|前五外|[6121](https://incidentnews.noaa.gov/incident/6121)|目标未入前五。目标写施工击中地下喷气燃料管线，未列县名。误选在新泽西州，但泄漏物是六号残油。|核对 JP-4 对应的燃料类别，排除与标题油品明显冲突的候选。|
|[6744](https://incidentnews.noaa.gov/incident/6744)|前五外|[7052](https://incidentnews.noaa.gov/incident/7052)|目标未入前五。目标写宾夕法尼亚州 Knapp Run 山体滑坡致管线断裂。误选虽点名 Buckeye，泄漏地却是康涅狄格州 Little River。|将州名和具体河段共同核对，排除业主相同但地点冲突的记录。|
|[6861](https://incidentnews.noaa.gov/incident/6861)|前五外|[8677](https://incidentnews.noaa.gov/incident/8677)|目标未入前五。目标同时写出 CONOCO 与 Grand Isle 43区块。误选写 Grand Bay 一号储罐区的排放管针孔泄漏。|组合检索业主和完整区块名，避免以设施编号代替区块号。|
|[6900](https://incidentnews.noaa.gov/incident/6900)|前五外|[5091](https://incidentnews.noaa.gov/incident/5091)|目标未入前五。两段均为 Texaco 管线泄漏，均未提 Timbalier Island。目标写飓风中钻井装置撞断管线，误选写 Lake Barre 漏油。|核实岛名与漏点的关系。仅凭同一公司和州名无法判定时拒答。|
|[6935](https://incidentnews.noaa.gov/incident/6935)|前五外|[7052](https://incidentnews.noaa.gov/incident/7052)|目标未入前五。目标写36英寸供暖油管破裂，未列业主或城市。误选明确写 Buckeye 管线及康涅狄格州，与标题中的公司和州均冲突。|先排除业主、州名冲突项，再补查缺少地点或业主的记录。|
|[7170](https://incidentnews.noaa.gov/incident/7170)|前五外|[6894](https://incidentnews.noaa.gov/incident/6894)|目标未入前五。目标点明 Tosco Bayway 炼厂换热器破裂。误选是弗吉尼亚州 BP 设施转运事故，Elizabeth 指河名。|区分城市和河流名称，以炼厂全名及州名核实身份。|
|[7175](https://incidentnews.noaa.gov/incident/7175)|前五外|Z|目标未入前五。目标写印第安纳州西南部油井管线漏油流入 Long Run。模型返回 Z，未选任何记录。|将州名和油井管线作为补充检索词。候选不支持标题时保留拒答。|
|[7222](https://incidentnews.noaa.gov/incident/7222)|前五外|[5091](https://incidentnews.noaa.gov/incident/5091)|目标未入前五。目标写 Texaco 暂时承担责任，误选写 Lake Barre 的 Texaco 管线泄漏。两段都未提 South Timbalier 270区块。|核对区块与实际漏点。不能以指挥部或附近城市替代事故区块。|
|[7261](https://incidentnews.noaa.gov/incident/7261)|前五外|[6835](https://incidentnews.noaa.gov/incident/6835)|目标未入前五。标题只写得州管线破裂。目标为1998年外海管线事件，误选为1991年 High Island 码头附近事件。|多个事件都符合宽泛标题时，索取年份或海域再选择。|
|[7443](https://incidentnews.noaa.gov/incident/7443)|前五外|[9431](https://incidentnews.noaa.gov/incident/9431)|目标未入前五。两段都在 Cook Inlet。目标写 Dillon 平台至 Nikiski 的输油管线，误选写 A 平台至岸边的天然气管线。|按标题中的平台名定位管线，避免仅匹配海湾名。|
|[7564](https://incidentnews.noaa.gov/incident/7564)|前五外|[6753](https://incidentnews.noaa.gov/incident/6753)|目标未入前五。目标明确提示缺少摘要。误选写 Galveston Bay 船舶碰撞，休斯敦只是拖船目的地，未提 Green Bayou 炼厂。|缺失摘要时标记证据不足，补充原始通报再判定。|
|[7591](https://incidentnews.noaa.gov/incident/7591)|前五外|[9209](https://incidentnews.noaa.gov/incident/9209)|目标未入前五。目标写 Bessie Heights 沼泽以北的 JP-8 泄漏。误选写 Sabine Pass 外海原油泄漏，Port Arthur 是通报单位名称的一部分。|区分通报单位和事发地，核实管线经营方与位置。|
|[7619](https://incidentnews.noaa.gov/incident/7619)|前五外|[10679](https://incidentnews.noaa.gov/incident/10679)|目标未入前五。目标写拖轮撞到井口平台、螺旋桨切断连接管，未提地点。误选写 Little Lake 的 Extex 油井泄漏。|分别核对井口平台和事故地点，缺少年份或事故经过时拒绝单选。|
|[7702](https://incidentnews.noaa.gov/incident/7702)|前五外|[10545](https://incidentnews.noaa.gov/incident/10545)|目标未入前五。目标写 High Island 与 Sabine Pass 之间的管线针孔泄漏。误选写 Trinity Bay 管道修复。两段均未点名 Sterling Exploration。|把坐标与县界核对，不能凭同州和同类设施确认事故。|
|[7833](https://incidentnews.noaa.gov/incident/7833)|前五外|[7420](https://incidentnews.noaa.gov/incident/7420)|目标未入前五。目标只写距路易斯安那州海岸约2.5至3英里的管线故障。误选虽写 Ship Shoal，却明确是241区块，与标题7区块冲突。|核对区块编号。仅有离岸距离而不能确认区块时拒答。|
|[7847](https://incidentnews.noaa.gov/incident/7847)|前五外|[10773](https://incidentnews.noaa.gov/incident/10773)|目标未入前五。目标写 Cameron Parish 外海冒气泡及管线浮标。误选写 West Cameron 管线针孔泄漏。两段都未给出20区块。|区分区块编号、日期和管径。缺少具体区块证据时拒绝单选。|
|[7924](https://incidentnews.noaa.gov/incident/7924)|前五外|[8016](https://incidentnews.noaa.gov/incident/8016)|目标未入前五。目标写阀门之间的短接头断裂、井口漏油，但未列湾名。误选明确写 Turtle Bay 井喷漏油。|区分井口部件故障与井喷。位置和故障形式不能同时核实时拒答。|
|[7954](https://incidentnews.noaa.gov/incident/7954)|前五外|[10956](https://incidentnews.noaa.gov/incident/10956)|目标未入前五。目标写 Kaplan 西南沼泽管线漏油，拼法与标题 Kaplin 接近。误选提到 TPIC，地点却写 Main Pass JK North。|检索时容许地名微小拼写差异，再核对方位和环境。|
|[8050](https://incidentnews.noaa.gov/incident/8050)|前五外|[10078](https://incidentnews.noaa.gov/incident/10078)|目标未入前五。两段都提 Marsh Island。目标称附近管线可能是油膜来源，误选已确认是井口立管针孔泄漏。|比对泄漏设施和证据状态，区分疑似来源与已确认来源。|
|[8401](https://incidentnews.noaa.gov/incident/8401)|前五外|[7824](https://incidentnews.noaa.gov/incident/7824)|目标未入前五。目标写 Timbalier Island 以南的天然气管线破裂。误选写 Timbalier Bay 的25号储罐区泄漏，未提管线。|核实设施类型，同时区分同名岛屿、海湾和区块。|
|[8416](https://incidentnews.noaa.gov/incident/8416)|前五外|[1280](https://incidentnews.noaa.gov/incident/1280)|目标未入前五。目标仅写管线破裂及安排飞行观察，未列漏点。误选明确写 Grand Isle 东缘附近的管线泄漏。|标题地点仅在另一份报告中出现，缺少日期或油品等线索时拒绝单选。|
|[8420](https://incidentnews.noaa.gov/incident/8420)|前五外|[1280](https://incidentnews.noaa.gov/incident/1280)|目标未入前五。目标写自升式平台支腿落到管线上，未列地名。误选写 Grand Isle 附近的 Barataria Bay，未提管线遭撞。|优先检索撞击经过，同时区分 Barataria Pass 与 Barataria Bay。|
|[8439](https://incidentnews.noaa.gov/incident/8439)|前五外|[8495](https://incidentnews.noaa.gov/incident/8495)|目标未入前五。目标写5月管线泄漏和沿岸油膜，未列三角洲地名。误选写8月密西西比河三角洲西南口附近的井与管线连接处泄漏。|宽泛区域内可能有多次泄漏，需补充月份或具体漏点再选择。|
|[8458](https://incidentnews.noaa.gov/incident/8458)|前五外|[7420](https://incidentnews.noaa.gov/incident/7420)|目标未入前五。目标写离岸约6英里的浅水天然气管线破损，未给湾名。误选写 Atchafalaya Bay 东南偏南、离岸约30英里的管线事故。|海湾名不足以定位唯一事故，需核对离岸距离或事故经过。|
|[8483](https://incidentnews.noaa.gov/incident/8483)|前五外|[9208](https://incidentnews.noaa.gov/incident/9208)|目标未入前五。目标写 Timbalier Bay 东南64英里的管线，与标题约60英里接近。误选仅写离岸约45英里，未给海湾名。|检索时保留参照地和方位，允许距离近似，不混用不同参照点。|
|[8683](https://incidentnews.noaa.gov/incident/8683)|前五外|[9327](https://incidentnews.noaa.gov/incident/9327)|目标未入前五。目标写 Delta 保护区 Romere Pass 59号井，未列业主。误选点名 TPIC，地点为 Southwest Pass 附近的运河。|分开核实业主和井位。仅有三角洲范围而无井号或日期时谨慎拒答。|
|[8844](https://incidentnews.noaa.gov/incident/8844)|前五外|[9357](https://incidentnews.noaa.gov/incident/9357)|目标未入前五。目标写 Grand Isle 以北沼泽管线破裂，误选写 Bay Long 挖泥船撞管。两段都未写 Hilcorp 或 Bay St. Elaine。|补查业主与具体管线所在位置。缺乏专名对应证据时拒绝单选。|
|[8911](https://incidentnews.noaa.gov/incident/8911)|前五外|[7491](https://incidentnews.noaa.gov/incident/7491)|目标未入前五。目标写凝析油管线针孔泄漏及潜水员维修，未给湾名。误选明确写 Galveston Bay，并据油膜推测有凝析油外泄。|区分已知输送介质与现场推测。两条线索都可能吻合时补查日期。|
|[8967](https://incidentnews.noaa.gov/incident/8967)|前五外|[10679](https://incidentnews.noaa.gov/incident/10679)|目标未入前五。目标写沼泽管线泄漏，未列湖名。误选写 Little Lake 油井泄漏。两段都提到原油和天然气凝析液。|先比对湖名和泄漏设施，不能仅凭泄漏物相同就确认事件。|
|[9020](https://incidentnews.noaa.gov/incident/9020)|前五外|[10417](https://incidentnews.noaa.gov/incident/10417)|目标写漏点在新奥尔良东南。误选中的新奥尔良是海岸警卫队通报单位名称的一部分，泄漏点写作 Southwest Pass。|区分事发地和通报单位，优先匹配事发地及其相对方位。|
|[9208](https://incidentnews.noaa.gov/incident/9208)|前五外|[7420](https://incidentnews.noaa.gov/incident/7420)|标题指 Ship Shoal 233区块。目标只写离岸约45英里，未给区块号。误选虽有同名海域，却明确写241区块。|对照同一海域下的区块编号，排除号码冲突项。其余证据不足时拒答。|
|[9325](https://incidentnews.noaa.gov/incident/9325)|前五外|[10561](https://incidentnews.noaa.gov/incident/10561)|目标写管线内阀门故障，未给公司和湖名。误选同时命中 Hilcorp 和湖名，只说明平台排油，未指明管线。|单独核对泄漏设备。平台归属与地点匹配仍需管线泄漏证据，无法确定时拒答。|
|[9367](https://incidentnews.noaa.gov/incident/9367)|前五外|[9208](https://incidentnews.noaa.gov/incident/9208)|两段都未提 Manilla。目标写油管泄漏1桶，误选写离岸约45英里的管线漏油，标题未提供这些区分信息。|若无法从正文定位标题地名，且仅有管线漏油这一共同线索，拒绝单选。|
|[9434](https://incidentnews.noaa.gov/incident/9434)|前五外|[9139](https://incidentnews.noaa.gov/incident/9139)|目标写海上管线排出原油，未给公司及海域。误选提到 Ship Shoal，描述渔船撞击钻井平台后报告井喷。|优先比对设备及事故类型，区分井口与管线。仅凭海上管线无法唯一定位时拒答。|
|[9578](https://incidentnews.noaa.gov/incident/9578)|前五外|[1245](https://incidentnews.noaa.gov/incident/1245)|目标提到 Colonial，计划拆除两条停用管线，明确未泄漏。误选写得州天然气管线失效并排放，未提 Colonial。|保留公司名称和否定信息，标题仅含管线名称时避免预设发生泄漏。|
|[9753](https://incidentnews.noaa.gov/incident/9753)|前五外|[9950](https://incidentnews.noaa.gov/incident/9950)|两段均写 Terrebonne Bay。目标明确输送管有针孔，未给公司名。误选指 Hilcorp 设施泄漏，未说明设备。|识别 transfer line 为输送管，分别比对公司和设备，证据仍有歧义时拒答。|
|[9983](https://incidentnews.noaa.gov/incident/9983)|前五外|[10160](https://incidentnews.noaa.gov/incident/10160)|目标写平台管线密封处漏油，未给区块号。误选虽提 TPIC 和 Venice，却写67区平台爆炸起火，泄漏未确认。标题指69区。|核对区块编号和泄漏状态，区分平台起火与已确认的管线泄漏。|
|[10082](https://incidentnews.noaa.gov/incident/10082)|前五外|[7604](https://incidentnews.noaa.gov/incident/7604)|标题指 Main Pass 75。目标写疑似管线针孔漏油，未给区块。误选写 South East Pass，两段均未明确标题区块。|完整匹配水域专名及区块号，单个 Pass 证据不足。缺少可核实定位时拒答。|
|[10127](https://incidentnews.noaa.gov/incident/10127)|前五外|[7420](https://incidentnews.noaa.gov/incident/7420)|目标提到 Fieldwood 和 Green Canyon 40，对应标题 GC40。误选写墨西哥湾 Shell 管线及 Ship Shoal 241区块。|核对区块简称、编号及业主，降低宽泛海域名的权重。|
|[10195](https://incidentnews.noaa.gov/incident/10195)|前五外|[7626](https://incidentnews.noaa.gov/incident/7626)|目标写 S2 Energy 在 East Timbalier Island 西南发现立管漏油。误选为 Marsh Island 附近船舶加油时泄漏，误选原因不明。|保留公司名中的数字，核对岛名及设备，区分立管与船舶加油事故。|
|[10361](https://incidentnews.noaa.gov/incident/10361)|前五外|[8879](https://incidentnews.noaa.gov/incident/8879)|目标写洛杉矶和长滩辖区通报离岸黑油，未指明 Huntington Beach 或管线。误选有管线试压泄漏，地点为 Martinez。|分开识别通报辖区与事发地，排查城市冲突，无法核实油源和地点时拒答。|
|[10612](https://incidentnews.noaa.gov/incident/10612)|前五外|[10457](https://incidentnews.noaa.gov/incident/10457)|两段都写约2桶原油从管线进入沼泽。目标明确管线破裂，未写 Hackberry。误选明示 Hackberry，未说明破裂。|分开核对破裂与一般泄漏，若地名和破裂证据分属两条记录且无法消歧，拒答。|
|[10630](https://incidentnews.noaa.gov/incident/10630)|前五外|[1121](https://incidentnews.noaa.gov/incident/1121)|两段均写 Barataria Bay 管线漏油。目标明确为 bulk transfer pipeline，误选只写管线，未说明用途。|保留设备用途修饰词，在同一海湾内优先比对管线用途。|
|[10643](https://incidentnews.noaa.gov/incident/10643)|前五外|[8099](https://incidentnews.noaa.gov/incident/8099)|目标写油从管线泄入水域及邻近沼泽，未给地名。误选写 Bayou Bienvenue 附近燃气逸入大气，与标题所指 Joseph Bayou 不符。|核对完整河道名和污染物去向，区分入水与排入大气，无法定位时拒答。|
|[11082](https://incidentnews.noaa.gov/incident/11082)|前五外|[1262](https://incidentnews.noaa.gov/incident/1262)|目标明确管线输送采出水，由阿拉巴马州 Mobile 辖区通报，未提岛名。误选只提路易斯安那州 Bateman Island 管线事故。|核对介质和事发州，优先匹配采出水，避免仅按岛屿和管线通用词判断。|
|[11083](https://incidentnews.noaa.gov/incident/11083)|前五外|[6107](https://incidentnews.noaa.gov/incident/6107)|两段均提 Breton Sound。目标起初油源不明，后经空中巡查认定为 TPIC 管线。误选写 Chevron 平台设备故障，未指明管线。|按调查进展更新泄漏源，优先使用后续确认的设备信息。|

## 排在第一位却未选中（23条）

|目标|原向量排名|原输出|复核发现|改进方向|
|---|---|---|---|---|
|[1224](https://incidentnews.noaa.gov/incident/1224)|1|[8215](https://incidentnews.noaa.gov/incident/8215)|目标写路易斯安那州近海 Mississippi 69区块。误选写 Delta 野生动物保护区内的运河，未提69区块。|优先核对区块名和编号，区分海上区块与同名保护区。|
|[1262](https://incidentnews.noaa.gov/incident/1262)|1|[9357](https://incidentnews.noaa.gov/incident/9357)|目标虽只是开通热线的简讯，却明确写出 Bateman Island 管线泄漏。误选写 Bay Long 水下管线被挖泥船击中。|保留简讯里的完整地名和事件类型，优先匹配直接证据。|
|[1267](https://incidentnews.noaa.gov/incident/1267)|1|[9331](https://incidentnews.noaa.gov/incident/9331)|目标仅写 W and T 管线。误选虽有 Main Pass，却写 TPIC 的24号井，所在区块为35而非69。|分别比对经营方、设施和区块，发现区块冲突时排除。|
|[5006](https://incidentnews.noaa.gov/incident/5006)|1|[6473](https://incidentnews.noaa.gov/incident/6473)|两段都是雪佛龙管线漏油流入珍珠港。目标为1996年六号燃料油进入东湾，误选为1987年航煤进入中湾。|同一公司在同一港区多次泄漏时，缺少年份、油品或水域细节就拒绝单选。|
|[6021](https://incidentnews.noaa.gov/incident/6021)|1|[7420](https://incidentnews.noaa.gov/incident/7420)|目标简短但明确写 Vermilion 管线255区块。误选发生在 Ship Shoal 241区块。|联合比对区块名称和编号，两项均冲突时排除。|
|[6835](https://incidentnews.noaa.gov/incident/6835)|1|[7260](https://incidentnews.noaa.gov/incident/7260)|两段都写 Amoco 管线破裂和压力变化。目标明确在 High Island 附近码头，误选写从 Galveston Island 延伸至外海的管线。|区分码头与海上管线，核对岛名及事故位置。|
|[7420](https://incidentnews.noaa.gov/incident/7420)|1|[1121](https://incidentnews.noaa.gov/incident/1121)|目标写 Shell 管线位于 Atchafalaya Bay 东南偏南。误选写 Barataria Bay，未列管线业主。|联合核对业主和海湾名称，保留事发地相对方位。|
|[7724](https://incidentnews.noaa.gov/incident/7724)|1|[8215](https://incidentnews.noaa.gov/incident/8215)|目标明确写 Red Pass，泄漏源当时尚未确认。误选写 Delta 保护区一条无名运河，虽提管线却未提 Red Pass。|优先核对具体水道名，区分已知事发地与尚未确认的泄漏源。|
|[8215](https://incidentnews.noaa.gov/incident/8215)|1|[9258](https://incidentnews.noaa.gov/incident/9258)|两段均写 Delta 保护区内的管线事故。目标为2010年疑似管线遭撞，误选为2016年 TPIC 漏油。两段均未列标题中的 NRC 编号。|补查 NRC 编号对应的通报。缺少编号、日期等区分线索时拒绝单选。|
|[8861](https://incidentnews.noaa.gov/incident/8861)|1|[10541](https://incidentnews.noaa.gov/incident/10541)|两段都写 Garden Island Bay。目标明确是4英寸管线漏油，误选写 Whitney 的259号井泄漏。|先核实泄漏源是管线还是井，分开比对管径和设备编号。|
|[8879](https://incidentnews.noaa.gov/incident/8879)|1|[9903](https://incidentnews.noaa.gov/incident/9903)|两段均为 Martinez 的 Shell 炼厂。目标写2015年管线水压测试时漏油，误选写2019年火炬排放二氧化硫。|仅有厂名和城市无法区分，需询问日期、介质或泄漏设备。|
|[8898](https://incidentnews.noaa.gov/incident/8898)|1|[10228](https://incidentnews.noaa.gov/incident/10228)|目标写炼厂火灾和装置放空燃烧，未提 Beaumont。误选写 Richmond Long Wharf 管线漏燃油，未提火灾。|同时检索火灾与泄漏，核对现场事件类型和地点。|
|[9083](https://incidentnews.noaa.gov/incident/9083)|1|[6299](https://incidentnews.noaa.gov/incident/6299)|两段均指美孚管线在 Marsh Island 约20英里外泄漏。目标详述油膜变化，误选提到51区块，标题无法区分。|业主、地点和事件类型均吻合，缺少日期或区块等额外线索时拒绝单选。|
|[9135](https://incidentnews.noaa.gov/incident/9135)|1|[10705](https://incidentnews.noaa.gov/incident/10705)|标题指 Tukwila。目标只提 Green River 等水系，误选明确指 Conway。两段都有 Olympic 管线和 I-5。|优先排查冲突地名，核实水系与标题地点的关系，无法确认时拒答。|
|[9425](https://incidentnews.noaa.gov/incident/9425)|1|[6050](https://incidentnews.noaa.gov/incident/6050)|目标提到 New Haven Terminal，油从土壤渗入合流制排口，未明说管线。误选发生在同城码头，漏油源明确为驳船。|区分码头、排放路径和泄漏源。船舶漏油不能仅凭靠泊地点归为岸上管线事故。|
|[9463](https://incidentnews.noaa.gov/incident/9463)|1|[6660](https://incidentnews.noaa.gov/incident/6660)|两段都提到 Anna 平台和 Cook Inlet。目标写海底生产管线漏油，误选写阀门疑似故障导致储罐溢流。|同一平台发生多次事故时，按实际泄漏设备区分管线与储罐。|
|[9731](https://incidentnews.noaa.gov/incident/9731)|1|[1301](https://incidentnews.noaa.gov/incident/1301)|两段均提 Pass A Loutre 管理区。目标报告管线可能泄漏，误选为井口井喷。两段都未提 Whitney。|同一保护区内按泄漏源区分管线与井口，保留可能泄漏的表述。|
|[10212](https://incidentnews.noaa.gov/incident/10212)|1|[9660](https://incidentnews.noaa.gov/incident/9660)|目标写 Yuma 在 Breton Sound 的停用井口滴漏。误选匹配 Yuma 和 Main Pass 4，起火部件是平台加热器，明确未漏油。|优先核对标题所指井口，区分井口滴漏与平台加热器起火。|
|[10261](https://incidentnews.noaa.gov/incident/10261)|1|[9431](https://incidentnews.noaa.gov/incident/9431)|两段都写 Cook Inlet 天然气管线泄漏并提到 A 平台。目标直接写 Hilcorp 管线，误选未给公司名。|地点、介质和设备相同时，优先选择直接写明标题所列公司的记录。|
|[10426](https://incidentnews.noaa.gov/incident/10426)|1|[8912](https://incidentnews.noaa.gov/incident/8912)|两段均为伊利诺伊州 Cahokia Canal 管线泄漏。目标明确在 Edwardsville 附近，误选未提城市。目标估计3000桶，误选上限3000加仑。|同一水道优先比对城市，提取数量时保留单位。|
|[10610](https://incidentnews.noaa.gov/incident/10610)|1|[10152](https://incidentnews.noaa.gov/incident/10152)|两段均写 Corpus Christi 内港起火。目标为炼油厂换热器起火，误选为挖泥船撞击水下管线后发生爆炸和火灾。|核对起火设施和起因，标题指定炼油厂时优先保留厂内设备起火记录。|
|[10753](https://incidentnews.noaa.gov/incident/10753)|1|[7342](https://incidentnews.noaa.gov/incident/7342)|标题 Midsteam 与目标所列 Midstream 拼写相近。目标写码头过滤系统漏油波及密西西比河，误选写河口三角洲附近管线泄漏。|容许公司名轻微拼写差异，区分报告方名称与泄漏设备，并核对河流是否受影响。|
|[10773](https://incidentnews.noaa.gov/incident/10773)|1|[10511](https://incidentnews.noaa.gov/incident/10511)|目标写 West Cameron 租赁区管线针孔泄漏，未标564。误选提到498区报告及550区油膜，未明确漏点在564区。|分开提取报告区块、油膜位置和泄漏点，漏点编号缺失且无法区分时拒答。|

## 进入前五但首位有误（21条）

|目标|原向量排名|原输出|复核发现|改进方向|
|---|---|---|---|---|
|[6007](https://incidentnews.noaa.gov/incident/6007)|4|[6129](https://incidentnews.noaa.gov/incident/6129)|目标写 Houma 附近管线破裂，油流入沼泽。误选虽提卡特里娜飓风，泄漏却发生在驳船打捞期间。|区分灾害背景与实际泄漏源，优先检查受损设施。|
|[6388](https://incidentnews.noaa.gov/incident/6388)|3|[9519](https://incidentnews.noaa.gov/incident/9519)|两段都涉及帕斯卡古拉雪佛龙炼厂和驳船。目标为1986年码头爆炸起火，误选为2017年驳船垫片泄漏。|同厂多起事件仅凭厂名与城市无法区分，需补充年份或事故类型。|
|[6563](https://incidentnews.noaa.gov/incident/6563)|3|[6792](https://incidentnews.noaa.gov/incident/6792)|两段均写 Anacortes 一带炼厂泄漏北坡原油。目标点名 Shell，误选写 Texaco。|按标题比对炼厂经营方，避免以同城、同油品代替厂名。|
|[6689](https://incidentnews.noaa.gov/incident/6689)|2|[10228](https://incidentnews.noaa.gov/incident/10228)|两段都写雪佛龙 Richmond Long Wharf。目标为1989年裂化塔爆炸起火，误选为2021年管线漏油。标题只给厂名和地点。|同一厂区多次出事时，缺少设备、年份或事故类型就拒绝单选。|
|[6740](https://incidentnews.noaa.gov/incident/6740)|4|[1274](https://incidentnews.noaa.gov/incident/1274)|两段均写 Arthur Kill 和二号油。目标点名 Exxon 水下管线，误选只写 Elizabethport Reach 漏油，未给业主。|优先匹配标题中的业主与水道，区分同一水道的不同漏点。|
|[6852](https://incidentnews.noaa.gov/incident/6852)|5|[7251](https://incidentnews.noaa.gov/incident/7251)|目标明确记载 CONOCO 管线破裂并给出坐标。误选写离岸约90英里的 East Cameron 338区块，未提 CONOCO。|优先核对业主，将坐标与标题方位对照，不把离岸距离当成距城镇的距离。|
|[7133](https://incidentnews.noaa.gov/incident/7133)|3|[7072](https://incidentnews.noaa.gov/incident/7072)|目标点明圣迭戈的美国海军地下航油管道。误选同在圣迭戈，写的是 SFPP 设施将燃料排入溪流。|核对管线归属和泄漏路径，区分海军管线与其他机构的设施。|
|[7260](https://incidentnews.noaa.gov/incident/7260)|2|[7261](https://incidentnews.noaa.gov/incident/7261)|两段报告的 AMOCO 破裂时间、管线走向和泄漏量估计一致，疑为同一事件。误选详述空中监测，标题无法区分。|标记疑似同一事件的多份通报，人工核实后再决定是否按同一事件计分。|
|[7455](https://incidentnews.noaa.gov/incident/7455)|2|[7456](https://incidentnews.noaa.gov/incident/7456)|两段都写半潜式钻井装置的锚损坏离岸60英里的 Equilon 管线，疑为同一事件。两段均未提332区块。|用坐标核实区块，疑似同一事件的多份通报交由人工核对。|
|[7517](https://incidentnews.noaa.gov/incident/7517)|5|[9325](https://incidentnews.noaa.gov/incident/9325)|目标明确写路易斯安那州北部的稻田漏油。误选里的 Louisiana Sweet Crude 是油品名，未说明事发地在该州北部。|区分油品名称与事发地点，保留州名的方位限定。|
|[7604](https://incidentnews.noaa.gov/incident/7604)|2|[10417](https://incidentnews.noaa.gov/incident/10417)|目标明确写 South East Pass，误选写 Southwest Pass。目标中的西南指油膜前缘相对方向。|展开 SE 并匹配完整地名，区分地点方位与油膜移动方向。|
|[7706](https://incidentnews.noaa.gov/incident/7706)|3|[9209](https://incidentnews.noaa.gov/incident/9209)|目标写距岸5海里、位于 Sabine River 与 Galveston 之间。误选写距 Sabine Pass 约12英里。两段都未明说 Sabine Bank。|区分河流、航道和浅滩，核实海域范围，无法定位时拒答。|
|[7723](https://incidentnews.noaa.gov/incident/7723)|4|[10679](https://incidentnews.noaa.gov/incident/10679)|两段都发生在 Little Lake。目标写拖轮碰到无主管线，误选写 Extex 油井泄漏，未提废弃管线。|将废弃状态与管线类型联合核对，避免只匹配湖名。|
|[7808](https://incidentnews.noaa.gov/incident/7808)|2|[6007](https://incidentnews.noaa.gov/incident/6007)|目标明确写 Lake Long 与沿岸航道之间的水道及附近同名设施。误选只写 Houma 附近沼泽管线破裂。|优先核对湖名及设施名，避免仅按附近城市匹配。|
|[8706](https://incidentnews.noaa.gov/incident/8706)|2|[1121](https://incidentnews.noaa.gov/incident/1121)|两段均为 Barataria Bay 管线泄漏。目标写约2桶油进入围护区，误选称管线关停前已泄漏约350桶。|核对标题中的小规模和围控情况，区分关停管线与控制溢油范围。|
|[8768](https://incidentnews.noaa.gov/incident/8768)|4|[6862](https://incidentnews.noaa.gov/incident/6862)|两段都提 Nikiski。目标写水下天然气供应管线泄漏，误选虽提 Cook Inlet，泄漏物却是含油压载水。|匹配输送介质及管线用途，排除介质不符的同地事件。|
|[8868](https://incidentnews.noaa.gov/incident/8868)|2|[9427](https://incidentnews.noaa.gov/incident/9427)|目标明确写 Port Sulphur 的4英寸管线泄漏。误选是该地以南约3.7英里的平台漏油，未指明管线。|同地多起泄漏时优先匹配明确写出管线的记录。|
|[9258](https://incidentnews.noaa.gov/incident/9258)|2|[10111](https://incidentnews.noaa.gov/incident/10111)|两段均写 TPIC 小量泄漏。目标写 Delta National Wildlife Refuge，误选写 Delta Duck National Refuge。|展开 NWR 比对保护区全称，保留专名中的区别词。|
|[9322](https://incidentnews.noaa.gov/incident/9322)|2|[1121](https://incidentnews.noaa.gov/incident/1121)|目标点名 Swift Energy，地点写 Hackberry Bay。误选匹配标题的 Barataria Bay，未说明业主。|分别提取责任方与海湾名，核实地名关系，无法解释冲突时拒答。|
|[9607](https://incidentnews.noaa.gov/incident/9607)|2|[9674](https://incidentnews.noaa.gov/incident/9674)|目标只写 Grand Bay 管线泄漏。误选在同地，明确写 Lobo Operating 和输送管针孔泄漏。标题未提供可排除误选的细节。|同地多条记录都符合，且仅一条提到公司名时，若仍有歧义，缺日期或设施编号就拒答。|
|[11110](https://incidentnews.noaa.gov/incident/11110)|2|[11122](https://incidentnews.noaa.gov/incident/11122)|两段均写路易斯安那州井口漏油。目标明确流入 West Cote Blanche Bay，误选只写 West Bay，未见其为同一海湾的依据。|完整匹配海湾专名，保留中间词，无别名依据时不将两个名称合并。|
