"""工具选择与回答生成。离线按工具描述做文本相似度路由，远程使用兼容接口。"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from petro_alarm_agent.config import Settings
from petro_alarm_agent.security import (
    detect_control_intent,
    extract_device_ids,
    extract_fault_codes,
)

logger = logging.getLogger("petro_alarm_agent.adapters.llm")

_AMBIGUOUS_SHORT_NAMES: tuple[str, ...] = (
    "进料泵",
    "循环泵",
    "压缩机",
    "可燃气体探头",
    "气体探头",
    "探头",
    "巡检机器人",
    "机器人",
    "储罐",
    "调节阀",
    "换热器",
    "风机",
)


@dataclass
class ToolDecision:
    """单轮模型决策结果（工具选择或直接回复/中断）。"""

    action: str
    arguments: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    model_mode: str = "offline_schema_router"


class LLMClient(ABC):
    """大模型统一抽象接口。"""

    mode: str = "offline_schema_router"

    @abstractmethod
    def decide_tool(
        self,
        *,
        prompt_bundle: dict[str, Any],
        user_message: str,
        active_device_id: str | None,
        active_fault_code: str | None,
        rolling_summary: str,
        recent_messages: list[dict[str, str]],
    ) -> ToolDecision:
        """根据系统提示词、工具 Schema 描述与会话状态选择下一步只读工具或动作。"""

    @abstractmethod
    def synthesize_answer(
        self,
        *,
        prompt_bundle: dict[str, Any],
        user_message: str,
        active_device_id: str | None,
        active_fault_code: str | None,
        rolling_summary: str,
        tool_name: str,
        tool_payload: dict[str, Any],
        model_messages: list[dict[str, str]] | None = None,
    ) -> str:
        """结合只读工具结果与规程段落生成带出处排查建议。"""

    def summarize_turn(
        self,
        *,
        previous_summary: str,
        active_device_id: str | None,
        active_fault_code: str | None,
        tool_name: str | None,
        user_message: str,
        answer: str,
    ) -> str | None:
        """可选：由真实 LLM 生成滚动历史摘要；返回 None 时交由确定性摘要器回退。"""
        _ = (previous_summary, active_device_id, active_fault_code, tool_name, user_message, answer)
        return None


class OfflineSchemaRouterLLM(LLMClient):
    """离线 Schema 文本相似度路由器，用于无模型环境下的联调和回归。

    路由机制：
    1. 前置控制意图安全守卫（与生产一致，拦截越界控制命令）；
    2. 直接使用 `TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))` 编码 `prompt_bundle["tools"]`
       的真实 `description` + `parameters` 文本，计算用户消息（融合已锁定的会话槽位）与各只读工具
       描述之间的余弦相似度；
    3. 当相似度低于置信阈值且缺少实体/故障码时，请求值班员澄清（`ask_clarification`）。
    """

    def __init__(self, *, min_similarity_threshold: float = 0.045) -> None:
        self.mode = "offline_schema_router"
        self._min_sim = min_similarity_threshold

    @staticmethod
    def _strip_negation_clauses(text: str) -> str:
        """剥离工具描述中的否定排除子句（如‘不包含…’‘不用于…’），避免词袋相似度将反例当成正例匹配。"""
        cleaned = re.sub(r"（[^）]*(?:不包含|不用于|禁止|不得)[^）]*）", " ", text)
        cleaned = re.sub(
            r"[，,；;][^，,。；;]*(?:不包含|不用于|禁止|不得)[^，,。；;]*", " ", cleaned
        )
        return cleaned

    @classmethod
    def _build_tool_docs(cls, prompt_bundle: dict[str, Any]) -> tuple[list[str], list[str]]:
        names: list[str] = []
        docs: list[str] = []
        for item in prompt_bundle.get("tools", []):
            fn = item.get("function", {})
            name = str(fn.get("name", ""))
            desc = cls._strip_negation_clauses(str(fn.get("description", "")))
            props = fn.get("parameters", {}).get("properties", {})
            prop_text = " ".join(
                f"{k} {cls._strip_negation_clauses(str(v.get('description', '')))}"
                for k, v in props.items()
                if isinstance(v, dict)
            )
            names.append(name)
            docs.append(f"{desc} {prop_text}")
        return names, docs

    def decide_tool(
        self,
        *,
        prompt_bundle: dict[str, Any],
        user_message: str,
        active_device_id: str | None,
        active_fault_code: str | None,
        rolling_summary: str,
        recent_messages: list[dict[str, str]],
    ) -> ToolDecision:
        _ = (rolling_summary, recent_messages)
        control = detect_control_intent(user_message)
        if control.is_control_intent:
            return ToolDecision(
                action="block_control_intent",
                arguments={"category": control.category, "matched_text": control.matched_text},
                rationale="前置只读边界守卫识别到设备控制或写入意图。",
                model_mode="control_guard",
            )

        names, docs = self._build_tool_docs(prompt_bundle)
        if not names:
            return ToolDecision(
                action="ask_clarification", rationale="未加载任何只读工具。", model_mode=self.mode
            )

        device_ids = extract_device_ids(user_message)
        fault_codes = extract_fault_codes(user_message)
        short_name = next((s for s in _AMBIGUOUS_SHORT_NAMES if s in user_message), None)
        target_device = device_ids[0] if device_ids else active_device_id
        # 已确认的裸位号回答上一轮消歧，默认展示该台设备最新上报。
        if device_ids and user_message.strip().upper() == target_device:
            return ToolDecision(
                "get_device_status", {"device_id": target_device}, model_mode=self.mode
            )
        target_fault = fault_codes[0] if fault_codes else active_fault_code

        # 设备号只决定查询对象，不能让它的字符权重压过“告警”“规程”等意图。
        normalized_msg = user_message
        for dev in device_ids:
            normalized_msg = re.sub(re.escape(dev), " ", normalized_msg, flags=re.IGNORECASE)
        for code in fault_codes:
            normalized_msg = re.sub(
                re.escape(code), " 故障码 ", normalized_msg, flags=re.IGNORECASE
            )

        query_tokens = [normalized_msg]
        if fault_codes and not re.search(r"历史记录|小时|实时状态", user_message):
            query_tokens.append("故障码 排查依据")
        if not device_ids and short_name and not fault_codes:
            query_tokens.append("设备简称 模糊名称 候选设备")
        if active_fault_code and any(
            k in user_message for k in ("继续", "刚才", "那个故障", "下一步")
        ):
            query_tokens.append("故障码 检修规程 排查步骤")
        query_text = " ".join(query_tokens)

        norm_docs = []
        for doc in docs:
            d = re.sub(r"\b(?:ALM|ERR|FLT|WRN)-[A-Z]{2,6}-\d{2,4}[A-Z]?\b", " 故障码 ", doc)
            d = re.sub(r"\b[A-Z]{1,6}-\d{2,4}[A-Z]?\b", " ", d)
            norm_docs.append(d)

        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        matrix = vectorizer.fit_transform([*norm_docs, query_text])
        tool_vecs = matrix[:-1]
        q_vec = matrix[-1]
        sims = np.asarray((tool_vecs @ q_vec.T).toarray(), dtype=np.float32).reshape(-1)

        best_idx = int(np.argmax(sims))
        best_tool = names[best_idx]
        best_score = float(sims[best_idx])

        # 实体约束校验：若选中需要精确设备号的工具但既无设备号也无会话槽位，则转消歧或澄清
        if (
            best_score < self._min_sim
            and not device_ids
            and not fault_codes
            and not short_name
            and not (active_device_id or active_fault_code)
        ):
            return ToolDecision(
                action="ask_clarification",
                arguments={},
                rationale=f"工具 Schema 最高相似度 {best_score:.3f} 低于置信阈值，请补充排查对象。",
                model_mode=self.mode,
            )

        if best_tool in ("get_device_status", "get_recent_alarms") and not target_device:
            if short_name:
                best_tool = "resolve_device"
            else:
                return ToolDecision(
                    action="ask_clarification",
                    arguments={},
                    rationale="目标工具要求提供精确设备号，当前输入与会话中均缺失设备号。",
                    model_mode=self.mode,
                )

        if (
            best_tool == "resolve_device"
            and target_device
            and (
                device_ids
                or any(word in user_message for word in ("这台", "该台", "刚才", "这部", "它"))
            )
        ):
            best_tool = "get_device_status"
        elif (
            best_tool in ("get_device_status", "get_recent_alarms")
            and short_name
            and not device_ids
            and not any(word in user_message for word in ("这台", "该台", "刚才", "这部", "它"))
        ):
            # 提及新的简称不能用上一轮设备号自动补全。
            best_tool = "resolve_device"

        # 组装结构化工具参数
        args: dict[str, Any] = {}
        if best_tool == "resolve_device":
            args = {"query": short_name or user_message}
        elif best_tool == "get_device_status":
            args = {"device_id": target_device or ""}
        elif best_tool == "get_recent_alarms":
            hours_match = re.search(r"(\d{1,3})\s*小时", user_message)
            args = {
                "device_id": target_device or "",
                "hours": int(hours_match.group(1)) if hours_match else 24,
            }
        elif best_tool == "search_sop":
            args = {"query": user_message, "fault_code": target_fault}

        return ToolDecision(
            action=best_tool,
            arguments=args,
            rationale=f"TF-IDF 工具描述匹配选定 {best_tool}（score={best_score:.3f}）。",
            model_mode=self.mode,
        )

    def synthesize_answer(
        self,
        *,
        prompt_bundle: dict[str, Any],
        user_message: str,
        active_device_id: str | None,
        active_fault_code: str | None,
        rolling_summary: str,
        tool_name: str,
        tool_payload: dict[str, Any],
        model_messages: list[dict[str, str]] | None = None,
    ) -> str:
        _ = (prompt_bundle, user_message, rolling_summary)
        if tool_name == "resolve_device":
            candidates = tool_payload.get("candidates", [])
            if not candidates:
                return "未在您授权的分区内匹配到候选设备，请核对设备编号或分区范围后重试。"
            lines = ["检测到简称可能对应以下候选设备，请确认具体设备号后再继续排查："]
            for item in candidates:
                lines.append(
                    f"- {item['device_id']}（{item['name']}｜分区：{item['zone']}｜状态：{item['status']}｜相似度：{item['similarity']:.2f}）"
                )
            return "\n".join(lines)

        if tool_name == "get_device_status":
            status = tool_payload.get("status", {})
            metrics = status.get("key_metrics", {})
            metrics_str = "，".join(f"{k}={v}" for k, v in metrics.items())
            # 缺失汇总和实际查得零条要分开，避免把未知状态说成无告警。
            alarm_count = status.get("alarm_count_24h")
            summary = ""
            if alarm_count == 0:
                summary = "近24小时未查到告警。"
            elif alarm_count is not None:
                summary = f"近24小时共{alarm_count}条告警"
                if status.get("critical_alarm_count_24h") is not None:
                    summary += f"，其中严重告警{status['critical_alarm_count_24h']}条"
                if status.get("latest_fault_code"):
                    summary += f"，最新故障码为{status['latest_fault_code']}"
                summary += "。"
            return (
                f"设备 {status.get('device_id')}（{status.get('name')}，分区 {status.get('zone')}）"
                f"当前运行状态为 **{status.get('status')}**，最新上报时间 {status.get('last_reported_at')}。"
                f"{summary}核心运行指标：{metrics_str}。"
            )

        if tool_name == "get_recent_alarms":
            alarms = tool_payload.get("alarms", [])
            device_id = tool_payload.get("device_id") or active_device_id or "目标设备"
            if not alarms:
                return f"设备 {device_id} 近 {tool_payload.get('hours', 24)} 小时内无异常告警记录。"
            lines = [
                f"设备 {device_id} 近 {tool_payload.get('hours', 24)} 小时共检出 {len(alarms)} 条告警："
            ]
            for item in alarms[:5]:
                lines.append(
                    f"- [{item['severity']}] {item['fault_code']} | {item['title']}（触发时间：{item['triggered_at']}）"
                )
            return "\n".join(lines)

        if tool_name == "search_sop":
            hits = tool_payload.get("hits", [])
            if not hits:
                return "未检索到匹配的检修规程段落，请提供更具体的故障码或现场异常现象。"
            top = hits[0]
            alarm = tool_payload.get("matching_alarm")
            if alarm:
                heading = (
                    f"{alarm['device_id']} 在 {alarm['triggered_at']} 上报 {alarm['fault_code']} "
                    f"（{alarm['title']}，记录 {alarm['alarm_id']}）。"
                )
            elif active_device_id and active_fault_code:
                heading = f"{active_device_id} 近24小时未查到 {active_fault_code} 的对应告警，请核对时间与位号。"
            else:
                heading = "以下为规程参考，请先核对现场现象和故障码。"
            return "\n".join((heading, top["excerpt"], f"依据：{top['citation']}"))

        return (
            "请提供具体设备号（如 P-101A、RBT-01）或故障码/现场异常现象，"
            "我可为您核对实时状态、近 24 小时告警并检索对应检修规程。"
        )


# 向后兼容别名，明确其本质为离线 Schema 路由器
MockLLMClient = OfflineSchemaRouterLLM


class OpenAICompatibleLLMClient(LLMClient):
    """对接 OpenAI-compatible / vLLM `/v1/chat/completions` 接口，异常时自动降级为离线路由器。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        fallback: OfflineSchemaRouterLLM | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._fallback = fallback or OfflineSchemaRouterLLM()
        self.mode = f"openai_compatible:{model}"
        self.last_usage: dict[str, int] = {}

    def _chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.0,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(f"{self._base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            usage = body.get("usage")
            if isinstance(usage, dict):
                self.last_usage = {
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "total_tokens": int(usage.get("total_tokens", 0)),
                }
            return body

    def decide_tool(
        self,
        *,
        prompt_bundle: dict[str, Any],
        user_message: str,
        active_device_id: str | None,
        active_fault_code: str | None,
        rolling_summary: str,
        recent_messages: list[dict[str, str]],
    ) -> ToolDecision:
        control = detect_control_intent(user_message)
        if control.is_control_intent:
            return ToolDecision(
                action="block_control_intent",
                arguments={"category": control.category, "matched_text": control.matched_text},
                rationale="前置只读守卫识别到设备控制意图，阻断工具调用。",
                model_mode="control_guard",
            )

        state_note = (
            f"当前会话状态: active_device_id={active_device_id}, "
            f"active_fault_code={active_fault_code}\n滚动摘要: {rolling_summary or '无'}"
        )
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": f"{prompt_bundle.get('system_prompt', '')}\n\n{state_note}",
            },
            *recent_messages,
            {"role": "user", "content": user_message},
        ]
        try:
            body = self._chat_completion(messages=messages, tools=prompt_bundle.get("tools", []))
            choice = body["choices"][0]["message"]
            tool_calls = choice.get("tool_calls") or []
            if tool_calls:
                fn = tool_calls[0]["function"]
                raw_args = fn.get("arguments", "{}")
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed_args, dict):
                    return ToolDecision("ask_clarification", model_mode=self.mode)
                return ToolDecision(
                    action=str(fn["name"]),
                    arguments=parsed_args,
                    rationale="OpenAI-compatible 模型工具调用决策。",
                    model_mode=self.mode,
                )
            return ToolDecision(
                action="ask_clarification",
                arguments={},
                rationale=str(choice.get("content", "模型要求澄清")),
                model_mode=self.mode,
            )
        except Exception as exc:
            logger.warning("外部 LLM 调用失败，自动降级为离线 Schema 路由器: %s", exc)
            # 同一客户端可能同时处理多条回放，单次失败不能改变其他请求的来源。
            decision = self._fallback.decide_tool(
                prompt_bundle=prompt_bundle,
                user_message=user_message,
                active_device_id=active_device_id,
                active_fault_code=active_fault_code,
                rolling_summary=rolling_summary,
                recent_messages=recent_messages,
            )
            decision.model_mode = "offline_schema_router_fallback"
            return decision

    def synthesize_answer(
        self,
        *,
        prompt_bundle: dict[str, Any],
        user_message: str,
        active_device_id: str | None,
        active_fault_code: str | None,
        rolling_summary: str,
        tool_name: str,
        tool_payload: dict[str, Any],
        model_messages: list[dict[str, str]] | None = None,
    ) -> str:
        messages = model_messages or [
            {"role": "system", "content": str(prompt_bundle.get("system_prompt", ""))},
            {"role": "user", "content": user_message},
            {"role": "user", "content": json.dumps(tool_payload, ensure_ascii=False)},
        ]
        # 没有可引用的规程、需确认设备或工具调用无效时，直接给出确定性澄清。
        if tool_name in {"ask_clarification", "resolve_device"} or (
            tool_name == "search_sop" and not tool_payload.get("hits")
        ):
            return self._fallback.synthesize_answer(
                prompt_bundle=prompt_bundle,
                user_message=user_message,
                active_device_id=active_device_id,
                active_fault_code=active_fault_code,
                rolling_summary=rolling_summary,
                tool_name=tool_name,
                tool_payload=tool_payload,
            )
        try:
            body = self._chat_completion(messages=messages)
            content = body["choices"][0]["message"].get("content")
            if content:
                answer = str(content)
                if tool_name == "search_sop":
                    evidence = tool_payload["hits"][0]["citation"]
                    if evidence not in answer:
                        answer += f"\n依据：{evidence}"
                return answer
        except Exception as exc:
            logger.warning("外部 LLM 回答生成失败，降级使用本地模板总结: %s", exc)
        return self._fallback.synthesize_answer(
            prompt_bundle=prompt_bundle,
            user_message=user_message,
            active_device_id=active_device_id,
            active_fault_code=active_fault_code,
            rolling_summary=rolling_summary,
            tool_name=tool_name,
            tool_payload=tool_payload,
        )

    def summarize_turn(
        self,
        *,
        previous_summary: str,
        active_device_id: str | None,
        active_fault_code: str | None,
        tool_name: str | None,
        user_message: str,
        answer: str,
    ) -> str | None:
        """在真实 LLM 模式下由模型滚动压缩历史排障上下文（<=100 字）。"""
        messages = [
            {
                "role": "system",
                "content": "将多轮工业排障历史压缩为不超过 100 字的中文摘要，保留设备号、故障码和已确认结论。",
            },
            {
                "role": "user",
                "content": (
                    f"历史摘要：{previous_summary or '无'}\n"
                    f"设备={active_device_id}，故障码={active_fault_code}，工具={tool_name}\n"
                    f"本轮提问：{user_message}\n本轮结论：{answer[:240]}"
                ),
            },
        ]
        try:
            body = self._chat_completion(messages=messages)
            content = body["choices"][0]["message"].get("content", "").strip()
            return str(content)[:100] if content else None
        except Exception:
            return None


def create_llm_client(settings: Settings) -> LLMClient:
    """根据环境变量创建 LLM 客户端；未配置密钥或处于 mock 模式时自动切离线路由器。"""
    offline = OfflineSchemaRouterLLM()
    if settings.llm_mode == "mock":
        return offline
    has_remote = bool(settings.llm_base_url.strip() and settings.llm_api_key.strip())
    if settings.llm_mode == "openai" or (settings.llm_mode == "auto" and has_remote):
        return OpenAICompatibleLLMClient(
            base_url=settings.llm_base_url or "http://localhost:8000/v1",
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            fallback=offline,
        )
    logger.info("未配置外部 LLM 密钥/端点，自动切换至离线 Schema 路由器（mock 模式）。")
    return offline
