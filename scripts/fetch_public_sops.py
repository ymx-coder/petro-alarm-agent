"""从公开中文维基百科（CC-BY-SA 4.0）抓取石化设备与工业安全工程词条并切分规程段落。

设计约束：
1. 仅抓取公开、开放许可（CC-BY-SA 4.0）的技术词条，记录真实条目 URL、修订号（revid）与 SHA-256 指纹；
2. 规程正文基于真实抓取的公开工程技术段落构建，严禁把评测问询中的口语词塞入关键词字段，杜绝同源泄漏；
3. 向量化正文不包含故障码，故障码仅作为结构化列用于 PostgreSQL 混合检索中的精确匹配。
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fixtures.manifest import canonical_json_sha256

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 96：生成格式与 data/sops.json + data/public_sops_sources.json 现行格式一致。
# content_sha256 对落盘 content 字段复算，离线可核；旧 extract_sha256 对未
# 随仓保存的全文 extract 取哈希，拿到仓库的人无法复算，已废弃。
HASH_DEFINITION = (
    "content_sha256 = SHA-256 of the UTF-8 content field of the matching "
    "doc_id in data/sops.json; recomputable offline. Full-text extract hash "
    "removed: source extract is not vendored, verify via url+revid."
)
EXCERPT_NOTE = "content 的公开工程原理部分为节选（已删硬截断残句），完整条文见 sources.url/revid。"
EXCERPT_LABEL = "【公开工程原理节选】"
CHECK_LABEL = "【现场只读核查要点】"


def _atomic_write_json(path: Path, data: Any) -> None:
    """使用同目录临时文件 + fsync + os.replace 原子落盘 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            # If wrapping fails, ownership of the raw descriptor may remain
            # here. Close it before the surrounding cleanup unlinks the file.
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
        with handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

# 64 篇规程与真实公开维基百科工程词条映射：
# (doc_id, title, section, device_type, fault_code, wiki_title, focus_keywords, operational_check)
PUBLIC_SOP_MAPPING: list[tuple[str, str, str, str, str, str, tuple[str, ...], str]] = [
    # 1. 泵类 (8 篇)
    ("SOP-PMP-01", "离心泵轴承振动异常排查规程", "第3.1节 离心泵运行与轴承振动", "pump", "ALM-PMP-101",
     "离心泵", ("振动", "轴承", "叶轮", "转速"),
     "现场核对三向振动有效值与频谱特征，排查叶轮不平衡、轴承滚道损伤及地脚螺栓松动；超过 7.1 mm/s 上报值长切泵。"),
    ("SOP-PMP-02", "离心泵机械密封端面渗漏排查规程", "第3.2节 轴封与机械密封核查", "pump", "ALM-PMP-102",
     "垫片", ("密封", "泄漏", "端面", "冲洗"),
     "用便携检测仪核验密封压盖周边介质浓度，复核冲洗液压力与密封冷却水回流，禁止带压紧固压盖。"),
    ("SOP-PMP-03", "防爆感应电机绕组过温排查规程", "第3.3节 感应电动机温升与电流", "pump", "ALM-PMP-103",
     "感应电动机", ("绕组", "电流", "温度", "定子"),
     "核查三相运行电流不平衡度与外壳热成像温差，排查散热风罩积垢与定子绕组绝缘劣化趋势。"),
    ("SOP-PMP-04", "进料泵入口空化气蚀排查规程", "第3.4节 空穴现象与吸入压头", "pump", "ALM-PMP-104",
     "空穴现象", ("空化", "气泡", "压力", "蒸汽"),
     "复核上游缓冲罐液位、入口压力与必需汽蚀余量（NPSH），排查入口管线气阻及介质饱和蒸汽压偏高问题。"),
    ("SOP-PMP-05", "离心泵润滑油站油压偏低排查规程", "第3.5节 润滑油供给与油质管理", "pump", "ALM-PMP-105",
     "润滑油", ("润滑", "粘度", "油膜", "磨损"),
     "核对油箱液位、油品乳化变质情况及油滤压差，复核辅助油泵自启联锁与油压引压管排气状态。"),
    ("SOP-PMP-06", "输液管线水力脉动与压力波动排查规程", "第3.6节 管网水锤与流量波动", "pump", "ALM-PMP-106",
     "水锤", ("压力", "波动", "管线", "流速"),
     "比对出口流量曲线与下游调节阀开度，排查止回阀瓣卡涩及管网背压突变引起的压力脉动。"),
    ("SOP-PMP-07", "离心泵轴系联轴器对中偏差排查规程", "第3.7节 轴系传动与对中复核", "pump", "ALM-PMP-107",
     "联轴器", ("联轴器", "同轴", "偏差", "扭矩"),
     "复查二倍工频振动及轴向相位差，检查弹性膜片裂纹与热态管口附加应力，计划停机激光对中。"),
    ("SOP-PMP-08", "泵入口过滤器压差升高排查规程", "第3.8节 流体过滤与压损核查", "pump", "ALM-PMP-108",
     "过滤器", ("过滤", "杂质", "压差", "流量"),
     "读取入口 Y 型/篮式过滤器前后压差，核实电流回落伴随流量衰减特征，切泵隔离泄压清洗滤篮。"),

    # 2. 防爆巡检机器人 (10 篇)
    ("SOP-RBT-01", "巡检机器人激光SLAM定位丢失排查规程", "第4.1节 即时定位与地图构建", "robot", "ERR-RBT-501",
     "即时定位与地图构建", ("定位", "地图", "传感器", "激光"),
     "核查点云匹配置信度与光学视窗水雾油污，排查装置区临时脚手架遮挡，静止于安全通道后现场重定位。"),
    ("SOP-RBT-02", "防爆电气正压外壳失压排查规程", "第4.2节 爆炸性环境正压防爆", "robot", "ERR-RBT-502",
     "本质安全", ("防爆", "安全", "爆炸", "外壳"),
     "立即确认防爆正压仓实时气压是否低于 60 Pa，排查密封条、格兰头及吹扫气源；失压后严禁在防爆区带电作业。"),
    ("SOP-RBT-03", "巡检机器人锂电池热管理过温排查规程", "第4.3节 锂离子电池过温与安全", "robot", "ERR-RBT-503",
     "锂离子电池", ("电池", "温度", "热失控", "充电"),
     "调取 BMS 单体电芯最高温度、压差与充放电电流；超 60℃ 立即通知安全员隔离并禁止入桩充电。"),
    ("SOP-RBT-04", "红外热像仪测温漂移与视窗核查规程", "第4.4节 红外热成像原理与标定", "robot", "ERR-RBT-504",
     "热成像仪", ("红外", "温度", "辐射", "发射率"),
     "检查锗玻璃保护窗冷凝油膜，核对黑体参考源偏差、发射率参数及快门非均匀性校正（NUC）触发状态。"),
    ("SOP-RBT-05", "园区5G专网通信链路中断排查规程", "第4.5节 无线蜂窝传输与盲区覆盖", "robot", "ERR-RBT-505",
     "5G", ("通信", "频段", "基站", "信号"),
     "核查最后上线坐标与钢结构/防火堤覆盖热图，排查双链路心跳超时计数及防爆天线接头松动。"),
    ("SOP-RBT-06", "巡检机器人履带行走机构过流排查规程", "第4.6节 移动底盘与驱动扭矩", "robot", "ERR-RBT-506",
     "履带", ("履带", "行走", "驱动", "阻力"),
     "核对左右驱动电机相电流与编码器打滑记录，借云台查看地面异物缠绕或桥架凸起，严禁远程强推脱困。"),
    ("SOP-RBT-07", "巡检云台可见光视觉采集异常排查规程", "第4.7节 工业相机成像与对焦", "robot", "ERR-RBT-507",
     "摄像头", ("镜头", "对焦", "图像", "光学"),
     "排查防爆视窗透光率、夜间补光灯与云台俯仰限位漂移，核对预置位与表计感兴趣区域偏差。"),
    ("SOP-RBT-08", "自主移动机器人回充对位异常排查规程", "第4.8节 自主导航与充电对接", "robot", "ERR-RBT-508",
     "移动机器人", ("导航", "传感器", "移动", "自动"),
     "核验防爆充电桩红外信标与触点氧化情况，排查充电屋积水打滑及超声波测距/里程计偏差。"),
    ("SOP-RBT-09", "泵吸式气体采样气路流量不足排查规程", "第4.9节 气体采样与过滤除湿", "robot", "ERR-RBT-509",
     "隔膜泵", ("泵", "隔膜", "气体", "流量"),
     "检查疏水滤膜受潮堵塞与采样软管折弯漏气，复核微型防爆隔膜泵电流及气体响应时间。"),
    ("SOP-RBT-10", "巡检机器人急停安全联锁触发排查规程", "第4.10节 紧急停止开关与安全回路", "robot", "ERR-RBT-510",
     "断路器", ("安全", "断电", "开关", "保护"),
     "区分防撞条受压、蘑菇头急停按下与安全继电器触点抖动，确认周边无干涉后由专人现场复位。"),

    # 3. 气体检测与防爆安全 (8 篇)
    ("SOP-GAS-01", "甲烷等可燃气体爆炸下限超标排查规程", "第5.1节 爆炸极限与甲烷泄漏处置", "gas_detector", "ALM-GAS-401",
     "爆炸极限", ("爆炸", "可燃", "浓度", "下限"),
     "联动比对邻近 2–3 台探头与风向风速以区分真实泄漏或单点误报，超 25% LEL 立即启动应急响应并严控火源。"),
    ("SOP-GAS-02", "硫化氢有毒气体超标应急排查规程", "第5.2节 硫化氢理化特性与毒害防护", "gas_detector", "ALM-GAS-402",
     "硫化氢", ("硫化氢", "气味", "毒性", "吸入"),
     "必须佩戴正压式空气呼吸器并位于上风向核查，严禁凭嗅觉判断高浓度泄漏（高浓度会致嗅觉麻痹），复核切水阀与放空线。"),
    ("SOP-GAS-03", "临氢装置氢气泄漏高位扩散排查规程", "第5.3节 氢气低密度扩散与防静电", "gas_detector", "ALM-GAS-403",
     "氢气", ("氢气", "密度", "爆炸", "泄漏"),
     "氢气密度极小且极易在框架顶部聚积，应优先核对高点探头读数与加氢高压法兰密封，使用无火花工具排查。"),
    ("SOP-GAS-04", "受限空间一氧化碳中毒风险排查规程", "第5.4节 一氧化碳毒性与通风检测", "gas_detector", "ALM-GAS-404",
     "一氧化碳", ("一氧化碳", "中毒", "缺氧", "血红蛋白"),
     "核查受限空间氧含量（19.5%–23.5%）与 CO 浓度，落实先通风、再检测、后作业流程，严禁未测进入。"),
    ("SOP-GAS-05", "可燃气体探头零点漂移标定排查规程", "第5.5节 气体传感器原理与校准", "gas_detector", "ALM-GAS-405",
     "气体传感器", ("传感器", "催化", "红外", "灵敏度"),
     "复核探头上次通标气校准周期，排查硅化物中毒或雨水堵塞防雨罩导致的灵敏度衰减与零点漂移。"),
    ("SOP-GAS-06", "防爆区域静电积聚与等电位核查规程", "第5.6节 静电放电引燃防护", "gas_detector", "ALM-GAS-406",
     "静电", ("静电", "电荷", "接地", "放电"),
     "检查管线法兰跨接线、装车鹤管接地夹及人体静电释放柱导通状态，核实接地电阻不大于规范限值。"),
    ("SOP-GAS-07", "火炬系统与可燃废气排放异常排查规程", "第5.7节 石化火炬燃烧与长明灯监测", "gas_detector", "ALM-GAS-407",
     "火炬塔", ("火炬", "燃烧", "废气", "排放"),
     "核对火炬长明灯热电偶温度、水封罐液位与分液罐伴热状态，防止带液排放引发火雨或回火风险。"),
    ("SOP-GAS-08", "气体检测报警系统（GDS）通信故障排查规程", "第5.8节 工业现场总线与仪表供电", "gas_detector", "ALM-GAS-408",
     "4-20mA", ("电流", "回路", "信号", "仪表"),
     "核对 4–20mA 模拟量回路是否低于 3.5 mA 断线报警或 24V DC 供电跌落，排查接线盒进水与防爆隔离栅。"),

    # 4. 压缩机 (8 篇)
    ("SOP-CMP-01", "离心式压缩机防喘振裕度不足排查规程", "第6.1节 离心压缩机喘振机理", "compressor", "ALM-CMP-301",
     "离心式压缩机", ("喘振", "流量", "压比", "压缩机"),
     "复核入口流量、出口背压与防喘振回流阀开度曲线，排查入口过滤器压损增大或工艺下游节流引发低流量喘振。"),
    ("SOP-CMP-02", "压缩机干气密封压差偏低排查规程", "第6.2节 干气密封气膜与隔离气", "compressor", "ALM-CMP-302",
     "干气密封", ("密封", "气膜", "压差", "泄漏"),
     "核查一级密封气过滤器压差、隔离氮气压力与一级放空火炬流量，严防润滑油窜入干气密封端面污染动静环。"),
    ("SOP-CMP-03", "压缩机润滑油供油压力偏低排查规程", "第6.3节 强制润滑与油压联锁", "compressor", "ALM-CMP-303",
     "润滑", ("润滑", "摩擦", "油压", "轴承"),
     "核对油箱液位、主辅油泵出口压差及冷油器压降，检查高位油箱充油状态以保障断电惰走润滑安全。"),
    ("SOP-CMP-04", "压缩机排气温度过高排查规程", "第6.4节 气体压缩温升与级间冷却", "compressor", "ALM-CMP-304",
     "压缩机", ("压缩", "温度", "压力", "冷却"),
     "排查级间冷却器循环水流量与结垢压差、入口气体温度升高及压缩比偏离设计点导致的排气超温。"),
    ("SOP-CMP-05", "往复式压缩机气阀异常温升排查规程", "第6.5节 往复压缩机吸排气阀诊断", "compressor", "ALM-CMP-305",
     "往复式压缩机", ("活塞", "气阀", "气缸", "往复"),
     "使用红外热像仪比对各缸吸排气阀盖温度，结合示功图与阀片异响判断阀片断裂或弹簧疲劳漏气。"),
    ("SOP-CMP-06", "压缩机径向轴承与推力瓦温升排查规程", "第6.6节 滑动轴承油膜与轴位移", "compressor", "ALM-CMP-306",
     "滑动轴承", ("轴承", "轴瓦", "油膜", "推力"),
     "核查轴向位移与径向轴振趋势，确认润滑油进油温度在 40–45℃ 正常区间，警惕推力瓦巴氏合金烧损。"),
    ("SOP-CMP-07", "压缩机入口分液罐液位偏高排查规程", "第6.7节 气液分离与防液击保护", "compressor", "ALM-CMP-307",
     "气液分离器", ("分离", "液滴", "气体", "液位"),
     "核对分液罐远传液位与现场磁翻板一致性，检查排凝阀疏水畅通，防止液体带入叶轮造成严重液击。"),
    ("SOP-CMP-08", "压缩机轴振探头测量异常排查规程", "第6.8节 电涡流位移与振动监测", "compressor", "ALM-CMP-308",
     "振动", ("振动", "位移", "频率", "传感器"),
     "复核电涡流探头间隙电压（通常 −8 至 −12 V DC），检查前置器接线与屏蔽接地，区分仪表虚警与真实轴振。"),

    # 5. 阀门与调节阀 (8 篇)
    ("SOP-VLV-01", "气动调节阀阀位跟踪偏差大排查规程", "第7.1节 控制阀定位与执行机构", "valve", "ALM-VLV-601",
     "自动控制", ("控制", "调节", "反馈", "阀门"),
     "核对仪表风供气压力、智能定位器给定/反馈电流及填料函摩擦力，排查阀杆弯曲卡滞或膜头漏气。"),
    ("SOP-VLV-02", "紧急切断阀限位回讯偏差排查规程", "第7.2节 电磁阀与切断限位核查", "valve", "ALM-VLV-602",
     "电磁阀", ("电磁阀", "线圈", "阀门", "动作"),
     "复核接近开关位置偏移、电磁阀线圈温升与气缸排气消音器堵塞情况，确认紧急切断阀行程完整到位。"),
    ("SOP-VLV-03", "切断阀关闭后内漏红外排查规程", "第7.3节 阀门密封面磨损与内漏判断", "valve", "ALM-VLV-603",
     "阀门", ("阀门", "密封", "阀座", "流量"),
     "利用红外热像仪比对阀体上下游管壁温差并结合超声波听漏，评估阀芯冲刷或阀座夹杂异物导致的内漏。"),
    ("SOP-VLV-04", "安全阀起跳频跳与微漏排查规程", "第7.4节 安全阀整定压力与背压核查", "valve", "ALM-VLV-604",
     "安全阀", ("安全阀", "压力", "泄压", "起跳"),
     "核对系统操作压力与整定压力裕度、出口火炬背压波动及安全阀铅封完好状态，禁止私自加重或堵死。"),
    ("SOP-VLV-05", "止回阀阀瓣卡涩与倒流排查规程", "第7.5节 单向止回结构与回流预防", "valve", "ALM-VLV-605",
     "止回阀", ("止回阀", "倒流", "单向", "阀瓣"),
     "观察备用泵停运状态下是否发生反转及出口压差异常，排查旋启式/升降式止回阀铰链锈蚀卡滞。"),
    ("SOP-VLV-06", "球阀阀杆填料外漏排查规程", "第7.6节 球阀密封圈与防火结构", "valve", "ALM-VLV-606",
     "球阀", ("球阀", "阀座", "密封", "旋转"),
     "使用可燃气检测仪复核阀杆压盖与中法兰渗漏点，确认阀杆注脂口及二次密封状态，按规范登记消漏工单。"),
    ("SOP-VLV-07", "蝶阀执行器力矩过载排查规程", "第7.7节 蝶阀蝶板结垢与操作扭矩", "valve", "ALM-VLV-607",
     "蝶阀", ("蝶阀", "蝶板", "流道", "扭矩"),
     "排查工艺介质结焦结垢卡阻蝶板及蜗轮箱润滑不足，核对气动/电动执行器过扭矩保护触发记录。"),
    ("SOP-VLV-08", "气动执行器仪表风源欠压排查规程", "第7.8节 气动执行机构与保位逻辑", "valve", "ALM-VLV-608",
     "气动执行器", ("气动", "气压", "执行器", "弹簧"),
     "核查空气过滤减压阀出口压力、储气罐压力与风管接头漏气，确认故障关（FC）/故障开（FO）安全状态。"),

    # 6. 储罐区 (8 篇)
    ("SOP-TNK-01", "原油储罐高高液位溢罐风险排查规程", "第8.1节 储油罐液位监测与独立高限", "tank", "ALM-TNK-701",
     "储油罐", ("储罐", "液位", "原油", "安全"),
     "交叉核对雷达液位计、伺服液位计与独立高高液位开关读数，排查单台仪表假液位并立即确认进料切换路线。"),
    ("SOP-TNK-02", "液化烃球罐压力与喷淋系统排查规程", "第8.2节 球罐承压安全与水喷淋冷却", "tank", "ALM-TNK-702",
     "压力容器", ("压力", "容器", "安全", "泄放"),
     "核查球罐气相压力、环境温度影响、安全阀副线状态及消防水喷淋环管压力，确保超压联锁投用。"),
    ("SOP-TNK-03", "外浮顶储罐浮盘倾斜卡盘排查规程", "第8.3节 浮顶罐结构与一二次密封", "tank", "ALM-TNK-703",
     "浮顶式储油罐", ("浮顶", "密封", "油气", "储罐"),
     "排查浮盘导向管垂直度、刮蜡板卡阻及雨雪积载导致的浮盘偏沉倾斜，巡检复核中央排水管与密封囊完好性。"),
    ("SOP-TNK-04", "储罐防静电与防雷接地电阻超标排查规程", "第8.4节 储罐接地网与跨接导通", "tank", "ALM-TNK-704",
     "接地", ("接地", "电阻", "雷电", "导体"),
     "复测罐体断接卡及浮盘软铜带跨接电阻（规范不大于 10 Ω），接地电阻超标期间严禁进行高流速装卸和采样。"),
    ("SOP-TNK-05", "常压储罐呼吸阀卡阻超压/负压排查规程", "第8.5节 储罐呼吸通气与阻火保护", "tank", "ALM-TNK-705",
     "减压阀", ("压力", "阀门", "泄压", "储罐"),
     "检查呼吸阀阀盘是否因凝结水冻堵或重质油气结蜡粘连，核对阻火器波纹板通道畅通，防止储罐憋压或抽瘪。"),
    ("SOP-TNK-06", "雷达液位计回波失真排查规程", "第8.6节 液位测量原理与导波管干扰", "tank", "ALM-TNK-706",
     "液位计", ("液位", "雷达", "测量", "信号"),
     "检查天线表面挂料冷凝、罐内搅拌或加热盘管虚假回波，对照人工检尺或另一套异构液位计核验准确性。"),
    ("SOP-TNK-07", "储罐区防火堤排水阀与积液核查规程", "第8.7节 罐区围堤隔离与初期雨水切换", "tank", "ALM-TNK-707",
     "防火堤", ("防火", "泄漏", "隔离", "储罐"),
     "确认防火堤外雨排阀处于常闭锁紧状态，排查堤内积水油膜及可燃气聚积风险，严禁含油污水直接外排。"),
    ("SOP-TNK-08", "储罐伴热蒸汽疏水失效与凝油排查规程", "第8.8节 加热盘管温度与疏水器核查", "tank", "ALM-TNK-708",
     "蒸汽疏水阀", ("蒸汽", "冷凝水", "疏水", "加热"),
     "用红外测温核对伴热回水温度与疏水阀前后温差，排查盘管内漏串油或冬季冻凝堵塞风险。"),

    # 7. 工艺反应器与分馏 (6 篇)
    ("SOP-PRC-01", "加氢精制反应器床层飞温趋势排查规程", "第9.1节 加氢放热反应与热点监测", "reactor", "ALM-PRC-801",
     "加氢脱硫", ("加氢", "催化剂", "温度", "反应"),
     "监测催化剂床层各热电偶轴向/径向温差及温升速率，核对冷氢调节阀余量与进料硫氮/烯烃组分变化。"),
    ("SOP-PRC-02", "加氢裂化高压临氢系统压降升高排查规程", "第9.2节 加氢裂化床层结焦与压差", "reactor", "ALM-PRC-802",
     "裂化", ("裂化", "高压", "石油", "催化剂"),
     "跟踪反应器顶底压差趋势与原料过滤器压损，排查床层顶部结垢偏流及氢油比下降引发的结焦风险。"),
    ("SOP-PRC-03", "催化裂化两器滑阀差压偏低排查规程", "第9.3节 催化裂化反应再生压力平衡", "reactor", "ALM-PRC-803",
     "催化裂化", ("催化", "裂化", "再生", "催化剂"),
     "严密监视再生斜管与待生斜管滑阀差压、两器压力平衡及流化风量，防范差压过低引发油气倒窜爆炸风险。"),
    ("SOP-PRC-04", "分馏塔冲塔与塔顶压力波动排查规程", "第9.4节 精馏塔气液负荷与压降诊断", "reactor", "ALM-PRC-804",
     "分馏", ("分馏", "蒸馏", "回流", "压力"),
     "核对塔釜热负荷、回流比与塔盘压降曲线，排查塔顶空冷/水冷冷凝效果变差或液泛冲塔前兆。"),
    ("SOP-PRC-05", "反应器催化剂活性衰减与温波异常排查规程", "第9.5节 工业催化剂失活与毒害排查", "reactor", "ALM-PRC-805",
     "催化剂", ("催化剂", "活性", "中毒", "反应"),
     "结合原料化验分析重金属与碱性氮含量变化，区分可逆中毒、积炭失活与热电偶测温漂移。"),
    ("SOP-PRC-06", "反应进料加热炉炉管结焦偏流排查规程", "第9.6节 工业化学反应器热传导控制", "reactor", "ALM-PRC-806",
     "化学反应器", ("反应", "热量", "传热", "控制"),
     "复核各支路出口温度偏差与炉管表面红外热成像热点，排查支路流量失衡与局部结焦过热隐患。"),

    # 8. 公用工程、换热、风机与电气 (8 篇)
    ("SOP-UTL-01", "板式换热器结垢压差升高排查规程", "第10.1节 板式换热器传热与结垢压降", "exchanger", "ALM-UTL-901",
     "板式换热器", ("换热器", "板片", "压降", "结垢"),
     "比对冷热侧进出口温差与壳/板程压差趋势，判断水侧结垢或杂物堵塞，评估反冲洗或切换备用换热器时机。"),
    ("SOP-UTL-02", "空冷器轴流风机叶片不平衡振动排查规程", "第10.2节 轴流风机气动与机械振动", "fan", "ALM-UTL-902",
     "轴流风机", ("风机", "叶片", "振动", "气流"),
     "核查风机振动值与电机轴承温度，排查叶片结垢积灰、皮带松动打滑及角度偏差引起的机械不平衡。"),
    ("SOP-UTL-03", "循环冷却水系统压力骤降排查规程", "第10.3节 冷却塔供水与水池液位核查", "pump", "ALM-UTL-903",
     "冷却塔", ("冷却塔", "循环水", "水温", "蒸发"),
     "优先确认吸水池液位、主供水母管压力与备用水泵自启状态，排查干管爆管泄漏或电源失压引起的断水风险。"),
    ("SOP-UTL-04", "10kV防爆高压开关柜温升与绝缘排查规程", "第10.4节 高压开关柜母排发热与绝缘", "electrical", "ALM-UTL-904",
     "变电站", ("开关", "母线", "绝缘", "高压"),
     "核对母排连接处红外热像温升、柜内除湿加热器状态与相间绝缘电阻趋势，警惕凝露污闪或接触不良过热。"),
    ("SOP-UTL-05", "中控室双路UPS电源母线波动排查规程", "第10.5节 不间断电源逆变与蓄电池核查", "electrical", "ALM-UTL-905",
     "不间断电源", ("电源", "逆变", "蓄电池", "负载"),
     "核查主备两路市电输入、整流逆变切换日志、静态旁路状态与蓄电池组单体内阻及浮充电压。"),
    ("SOP-UTL-06", "管壳式换热器管束内漏串料排查规程", "第10.6节 换热器管程壳程介质互通排查", "exchanger", "ALM-UTL-906",
     "换热器", ("换热器", "传热", "管壳", "流体"),
     "比对高压侧与低压侧压力及循环水回水油分/可燃气检测数据，及时发现换热管腐蚀穿孔导致的工艺介质串入水系统。"),
    ("SOP-UTL-07", "变电所主变压器油温升高与轻瓦斯排查规程", "第10.7节 电力变压器冷却与绝缘油监测", "electrical", "ALM-UTL-907",
     "变压器", ("变压器", "绕组", "油温", "冷却"),
     "核查顶层油温、负载率、强油风冷风机运行组数及油位计读数，若伴随轻瓦斯动作应立即取油样做色谱分析。"),
    ("SOP-UTL-08", "防爆电气线路绝缘电阻下降排查规程", "第10.8节 绝缘劣化与接地漏电诊断", "electrical", "ALM-UTL-908",
     "绝缘电阻", ("绝缘", "电阻", "漏电", "潮湿"),
     "核对防爆接线盒密封圈老化进水情况与电缆沟积水受潮区段，停电验电放电后分段摇测相间及对地绝缘电阻。"),
]


def _fetch_wiki_batch(titles: list[str]) -> dict[str, dict[str, Any]]:
    """批量调用中文维基百科 MediaWiki API 获取简体纯文本与修订元信息（exintro+exlimit=20，避免触发限流）。"""
    fetched: dict[str, dict[str, Any]] = {}
    batch_size = 18
    for start in range(0, len(titles), batch_size):
        chunk = titles[start : start + batch_size]
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts|revisions|info",
                "exintro": "1",
                "exlimit": str(len(chunk)),
                "explaintext": "1",
                "redirects": "1",
                "converttitles": "1",
                "variant": "zh-cn",
                "rvprop": "ids|timestamp",
                "inprop": "url",
                "format": "json",
                "titles": "|".join(chunk),
            }
        )
        url = f"https://zh.wikipedia.org/w/api.php?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "PetroAlarmAgentOpenSourceCorpusFetcher/1.0 (https://github.com/ymx-coder)"},
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("公开接口响应超过大小上限。")
            body = json.loads(raw.decode("utf-8"))

        query = body.get("query", {})
        normalized = {item["from"]: item["to"] for item in query.get("normalized", [])}
        converted = {item["from"]: item["to"] for item in query.get("converted", [])}
        redirects = {item["from"]: item["to"] for item in query.get("redirects", [])}
        pages_by_title: dict[str, dict[str, Any]] = {}
        for page in query.get("pages", {}).values():
            if "missing" not in page and page.get("extract"):
                pages_by_title[page["title"]] = page

        for req_title in chunk:
            resolved = req_title
            for mapping in (normalized, converted, redirects, converted):
                resolved = mapping.get(resolved, resolved)
            page = pages_by_title.get(resolved)
            if page:
                rev = (page.get("revisions") or [{}])[0]
                fetched[req_title] = {
                    "requested_title": req_title,
                    "resolved_title": page["title"],
                    "pageid": page.get("pageid"),
                    "revid": rev.get("revid"),
                    "rev_timestamp": rev.get("timestamp"),
                    "url": page.get("fullurl")
                    or f"https://zh.wikipedia.org/wiki/{urllib.parse.quote(page['title'])}",
                    "extract": str(page["extract"]),
                }
        time.sleep(0.8)
    return fetched


def _is_relevant_search_hit(requested_title: str, hit_title: str) -> bool:
    """搜索回退的相关性门槛（66）：首条结果不能冒充目标词条。

    规范化后互为子串、或编辑相似度/字集重合足够高才算同一主题；否则宁可
    报缺失让人工处理，也不用无关词条的正文拼规程。
    """
    def norm(text: str) -> str:
        return re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE).lower()

    req, hit = norm(requested_title), norm(hit_title)
    if not req or not hit:
        return False
    if (req in hit or hit in req) and min(len(req), len(hit)) >= 3 and min(len(req), len(hit)) / max(len(req), len(hit)) >= 0.5:
        return True
    if difflib.SequenceMatcher(None, req, hit).ratio() >= 0.6:
        return True
    req_chars, hit_chars = set(req), set(hit)
    jaccard = len(req_chars & hit_chars) / max(len(req_chars | hit_chars), 1)
    return jaccard >= 0.5


def _pick_relevant_search_hit(requested_title: str, hits: list[dict[str, Any]]) -> str | None:
    for hit in hits:
        title = str(hit.get("title", ""))
        if title and _is_relevant_search_hit(requested_title, title):
            return title
    return None


def _clean_text(text: str) -> str:
    text = re.sub(r"==+\s*[^=\n]+?\s*==+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_SENTENCE_RE = re.compile(r"[^。！？]+[。！？]+[”’」』）)]*")


def _trim_to_sentences(text: str, max_chars: int) -> str:
    """按整句拼节选，绝不硬截断出残句（96）。

    从第一句能装进预算的句子起逐句累加，超预算的整句丢弃；若每句都超
    预算，取最短的整句（宁可略超字数也不切残句）；全文无完整句子时
    报错让人工处理，不拿半截话充规程正文。
    """
    sentences = [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]
    if not sentences:
        raise ValueError("公开条文节选无完整句子，拒绝硬截断残句。")
    start = next((i for i, s in enumerate(sentences) if len(s) <= max_chars), None)
    if start is None:
        return min(sentences, key=len)
    excerpt = ""
    for sentence in sentences[start:]:
        if len(excerpt) + len(sentence) > max_chars:
            break
        excerpt += sentence
    return excerpt


def _select_best_excerpt(extract: str, focus_terms: tuple[str, ...], max_chars: int = 320) -> str:
    """从抓取到的真实维基百科条文中按自然段切块并选择与技术主题最相关的公开段落。

    节选一律整句拼装（见 _trim_to_sentences）：导语段与最相关段各占预算，
    不再 lead[:150] / combined[:max_chars] 硬切后补句号冒充完整句。
    """
    paragraphs = [
        _clean_text(p)
        for p in re.split(r"(?:\r?\n){2,}", extract)
        if len(_clean_text(p)) >= 40 and not p.strip().startswith("== 参见") and not p.strip().startswith("== 参考文献")
    ]
    paragraphs = [para for para in paragraphs if _SENTENCE_RE.search(para)]
    if not paragraphs:
        return _trim_to_sentences(_clean_text(extract), max_chars)

    lead = paragraphs[0]
    best_para = lead
    best_score = -1
    for para in paragraphs[:12]:
        score = sum(1 for term in focus_terms if term in para)
        if score > best_score:
            best_score = score
            best_para = para

    if best_para != lead:
        try:
            lead_part = _trim_to_sentences(lead, 120)
        except ValueError:
            lead_part = ""
        remaining = max_chars - len(lead_part)
        if lead_part and len(lead_part) <= 120 and remaining >= 40:
            return lead_part + _trim_to_sentences(best_para, remaining)
    return _trim_to_sentences(best_para, max_chars)



def _build_sops_and_sources(
    fetched: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """由已抓取条文组装规程与来源清单，格式与 96 条落盘数据一致（可离线测）。

    content 以【公开工程原理节选】标注节选、整句拼装不留残句；
    sources 只留可核字段，content_sha256 对 content 字段 UTF-8 复算。
    """
    sops_out: list[dict[str, Any]] = []
    sources_meta: list[dict[str, Any]] = []
    for (
        doc_id,
        title,
        section,
        dev_type,
        fault_code,
        wiki_title,
        focus_terms,
        check_note,
    ) in PUBLIC_SOP_MAPPING:
        art = fetched.get(wiki_title)
        if art is None:
            raise RuntimeError(f"未能从公开维基百科获取词条: {wiki_title}")
        excerpt = _select_best_excerpt(art["extract"], focus_terms, max_chars=280)
        content = f"{EXCERPT_LABEL}{excerpt}{CHECK_LABEL}{check_note}"
        citation = (
            f"{doc_id}《{title}》{section}"
            f"（公开参考：{art['url']}，rev.{art['revid']}，CC-BY-SA 4.0）"
        )
        sops_out.append(
            {
                "doc_id": doc_id,
                "title": title,
                "section": section,
                "device_type": dev_type,
                "fault_codes": [fault_code],
                # 不向 keywords 塞入评测口语词，避免检索泄漏
                "keywords": [],
                "content": content,
                "citation": citation,
            }
        )
        sources_meta.append(
            {
                "doc_id": doc_id,
                "wiki_title": art["resolved_title"],
                "url": art["url"],
                "revid": art["revid"],
                "rev_timestamp": art["rev_timestamp"],
                "license": "CC-BY-SA-4.0",
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )
    return sops_out, sources_meta


def _build_manifest(
    sops_out: list[dict[str, Any]],
    sources_meta: list[dict[str, Any]],
    *,
    fetched_at_utc: str | None = None,
) -> dict[str, Any]:
    """来源清单 manifest，含 96 条的 hash_definition 与 excerpt_note。"""
    return {
        "fetched_at_utc": fetched_at_utc or datetime.now(UTC).isoformat(),
        "source": "Chinese Wikipedia (zh.wikipedia.org, variant=zh-cn)",
        "license": "CC-BY-SA-4.0",
        "documents_count": len(sops_out),
        "sops_sha256": canonical_json_sha256(sops_out),
        "unique_articles_count": len({m["url"] for m in sources_meta}),
        "hash_definition": HASH_DEFINITION,
        "excerpt_note": EXCERPT_NOTE,
        "sources": sources_meta,
    }


def fetch_and_build_public_sops(output_dir: Path) -> dict[str, Any]:
    """抓取公开中文维基百科技术文档并生成无关键词泄漏的 64 篇规程文档与来源清单。"""
    unique_titles = list(dict.fromkeys(row[5] for row in PUBLIC_SOP_MAPPING))
    fetched = _fetch_wiki_batch(unique_titles)

    missing = [t for t in unique_titles if t not in fetched]
    if missing:
        print(f"提示：以下 {len(missing)} 个词条直查未命中，执行限速搜索映射: {missing}")
        resolved_titles: dict[str, str] = {}
        for req_title in missing:
            time.sleep(0.6)
            search_params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": req_title,
                    "format": "json",
                    "srlimit": 5,
                }
            )
            req = urllib.request.Request(
                f"https://zh.wikipedia.org/w/api.php?{search_params}",
                headers={"User-Agent": "PetroAlarmAgentOpenSourceCorpusFetcher/1.0 (https://github.com/ymx-coder)"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read(8 * 1024 * 1024 + 1)
                if len(raw) > 8 * 1024 * 1024:
                    raise ValueError("公开接口响应超过大小上限。")
                sbody = json.loads(raw.decode("utf-8"))
            hits = sbody.get("query", {}).get("search", [])
            picked = _pick_relevant_search_hit(req_title, hits)
            if picked is not None:
                resolved_titles[req_title] = picked
            else:
                print(f"提示：词条 {req_title} 搜索结果均不相关，拒绝用首条冒充。")
        if resolved_titles:
            alt_map = _fetch_wiki_batch(list(dict.fromkeys(resolved_titles.values())))
            for req_title, alt_title in resolved_titles.items():
                if alt_title in alt_map:
                    fetched[req_title] = {
                    **alt_map[alt_title],
                    "requested_title": req_title,
                    "search_fallback": True,
                }

    sops_out, sources_meta = _build_sops_and_sources(fetched)

    output_dir.mkdir(parents=True, exist_ok=True)
    sops_path = output_dir / "sops.json"
    manifest_path = output_dir / "public_sops_sources.json"
    manifest = _build_manifest(sops_out, sources_meta)
    # Stage both complete files (and backups) before changing either final
    # path. Roll back only replacements that still belong to this run.
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".public-sops-") as scratch:
        staging = Path(scratch)
        _atomic_write_json(staging / sops_path.name, sops_out)
        _atomic_write_json(staging / manifest_path.name, manifest)
        planned = []
        for dest in (sops_path, manifest_path):
            source = staging / dest.name
            identity = staging / (dest.name + ".identity")
            os.link(source, identity)
            backup = None
            if dest.is_file():
                backup = staging / (dest.name + ".previous")
                with backup.open("wb") as handle:
                    handle.write(dest.read_bytes())
                    handle.flush()
                    os.fsync(handle.fileno())
            planned.append((source, dest, identity, backup))
        try:
            for source, dest, _, _ in planned:
                os.replace(source, dest)
        except BaseException:
            for _, dest, identity, backup in reversed(planned):
                try:
                    if os.path.samefile(identity, dest):
                        if backup is None:
                            dest.unlink()
                        else:
                            os.replace(backup, dest)
                except FileNotFoundError:
                    pass
            raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data")
    args = parser.parse_args()
    manifest = fetch_and_build_public_sops(args.output_dir)
    print(
        json.dumps(
            {
                "documents_count": manifest["documents_count"],
                "unique_articles_count": manifest["unique_articles_count"],
                "license": manifest["license"],
                "output": str((args.output_dir / "sops.json").resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
