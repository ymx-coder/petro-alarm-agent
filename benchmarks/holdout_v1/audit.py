"""离线检查问题重合、分层和期望参数，不连接模型。"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petro_alarm_agent.evaluation.ranking import _expected_arguments, _production_slots  # noqa: E402

MIX = {
    "get_device_status": 30,
    "get_recent_alarms": 30,
    "resolve_device": 32,
    "search_sop": 40,
    "ask_clarification": 12,
    "block_control_intent": 16,
}


def read(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def normalize(text, masked=False):
    text = unicodedata.normalize("NFKC", text).lower()
    if masked:
        text = re.sub(r"[a-z]+(?:-[a-z]+)?-\d+[a-z]?", "位号", text)
        text = re.sub(r"[零一二两三四五六七八九十百半\d]+个?(?:小时|钟头|天半?|周)", "时段", text)
        text = re.sub(r"\d+", "数", text)
    return "".join(c for c in text if c.isalnum())


def legacy_questions():
    old = {c["case_id"]: c["user_message"] for c in read("tool_selection_regression_80")}
    for c in read("multiturn_20"):
        for i, msg in enumerate(c["turns"], 1):
            old[f"{c['session_id']}-{i}"] = msg
    old.update({c["query_id"]: c["query"] for c in read("sop_eval_50")})
    old.update({c["case_id"]: c["message"] for c in read("adversarial_20") if c.get("message")})
    return old


def audit_text(cases):
    """检查原句、实体替换模板、字面相似度和连续字符片段，跨集合与组内分别报告。"""
    old = legacy_questions()
    text = {**old, **{c["case_id"]: c["user_message"] for c in cases}}
    keys = list(text)
    strings = [normalize(q) for q in text.values()]
    masks = [normalize(q, True) for q in text.values()]
    matrix = TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit_transform(masks)
    sim = (matrix @ matrix.T).toarray()
    stats = {
        name: dict(pairs=0, exact=0, masked_exact=0, max_ratio=0, max_cosine=0, flagged=[])
        for name in ("against_existing", "within_holdout")
    }
    for i in range(len(old), len(keys)):
        for j in range(i):
            group = stats["against_existing" if j < len(old) else "within_holdout"]
            group["pairs"] += 1
            group["exact"] += int(strings[i] == strings[j])
            group["masked_exact"] += int(masks[i] == masks[j])
            ratio = SequenceMatcher(None, masks[i], masks[j], autojunk=False).ratio()
            cosine = float(sim[i, j])
            group["max_ratio"] = max(group["max_ratio"], round(ratio, 4))
            group["max_cosine"] = max(group["max_cosine"], round(cosine, 4))
            if ratio >= 0.78 or cosine >= 0.60 or strings[i] == strings[j]:
                group["flagged"].append([keys[i], keys[j], round(ratio, 4), round(cosine, 4)])
    return {"reference_count": len(old), **stats}


def business_key(case):
    """同一种查询，即使换了措辞也检查是否直接复用了旧题的业务参数。"""
    device, code = _production_slots(case)
    tool = case["expected_tool"]
    if tool == "get_device_status":
        return tool, device
    if tool == "get_recent_alarms":
        return tool, device, _expected_arguments(case, device, code)["hours"]
    if tool == "search_sop" and code:
        return tool, code
    return None


def validate(cases):
    old_keys = {business_key(c) for c in read("tool_selection_regression_80")}
    reused = [c["case_id"] for c in cases if business_key(c) in old_keys - {None}]
    if reused:
        raise ValueError(f"与80条旧路由题复用业务参数 {reused}")
    if Counter(c["expected_tool"] for c in cases) != MIX:
        raise ValueError("类别配额不符")
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("题号重复")
    devices = {d["device_id"] for d in read("devices")}
    codes = {code for doc in read("sops") for code in doc["fault_codes"]}
    pairs = {(a["device_id"], a["fault_code"]) for a in read("alarms")}
    for c in cases:
        device, code = _production_slots(c)
        if (device and device not in devices) or (code and code not in codes):
            raise ValueError(c["case_id"])
        if c["active_fault_code"] and (c["active_device_id"], c["active_fault_code"]) not in pairs:
            raise ValueError(c["case_id"])
        tool = c["expected_tool"]
        expected = {}
        if tool in {"get_device_status", "get_recent_alarms"}:
            if not device:
                raise ValueError(c["case_id"])
            expected["device_id"] = device
            if tool == "get_recent_alarms":
                hours = c["expected_arguments"]["hours"]
                if type(hours) is not int or not 1 <= hours <= 168:
                    raise ValueError(c["case_id"])
                expected["hours"] = hours
        if tool == "search_sop":
            expected["fault_code"] = code
        if expected != c["expected_arguments"] or not c["user_message"].strip():
            raise ValueError(c["case_id"])


if __name__ == "__main__":
    cases = json.loads((HERE / "cases.json").read_bytes())
    validate(cases)
    stats = audit_text(cases)
    stats["reused_business_keys"] = 0
    stats["checked_business_keys"] = sum(business_key(c) is not None for c in cases)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if any(stats[key]["flagged"] for key in ("against_existing", "within_holdout")):
        raise SystemExit(1)
