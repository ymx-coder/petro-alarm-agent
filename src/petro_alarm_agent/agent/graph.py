"""基于 LangGraph StateGraph + MemorySaver + interrupt() 的只读告警排查编排图。"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from concurrent.futures import Executor
from typing import Any

import anyio
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from petro_alarm_agent.adapters.llm import LLMClient, parse_hours_window
from petro_alarm_agent.agent.alarm_focus import focus_label, select_focus
from petro_alarm_agent.agent.evidence import collect_sop_evidence
from petro_alarm_agent.agent.memory import (
    build_optimized_model_messages,
    compact_answer_preserving_citations,
    count_messages_tokens,
    count_tokens,
    filter_recent_messages,
    make_summary_entry,
    render_rolling_summary,
)
from petro_alarm_agent.agent.prompts import load_prompt_bundle
from petro_alarm_agent.agent.sessions import SessionSlotSnapshot, SessionStore
from petro_alarm_agent.agent.state import TroubleshootingState
from petro_alarm_agent.agent.tool_calls import validate_decision
from petro_alarm_agent.config import Settings
from petro_alarm_agent.exceptions import (
    AuthorizationError,
    ControlOperationBlockedError,
    PetroAgentError,
)
from petro_alarm_agent.schemas import (
    ChatTurnResponse,
    DeviceCandidate,
    OperatorContext,
)
from petro_alarm_agent.security import detect_control_intent, validate_operator_context
from petro_alarm_agent.storage.audit_store import AuditStore
from petro_alarm_agent.tools.readonly_tools import ReadonlyToolService

logger = logging.getLogger("petro_alarm_agent.agent.graph")

_MAX_ALARMS_FOR_MODEL_CONTEXT = 20


class AlarmTroubleshootingAgent:
    """石化园区防爆巡检告警辅助排查 LangGraph Agent。"""

    def __init__(
        self,
        *,
        settings: Settings,
        tool_service: ReadonlyToolService,
        llm_client: LLMClient,
        audit_store: AuditStore | None = None,
        prompt_version: str | None = None,
    ) -> None:
        self._settings = settings
        self._tools = tool_service
        self._llm = llm_client
        self._audit = audit_store
        self._prompt_version = prompt_version or settings.prompt_version
        self._prompt_bundle = load_prompt_bundle(settings.prompts_dir, self._prompt_version)
        self._checkpointer = MemorySaver()
        self._sessions = SessionStore(
            ttl_seconds=settings.session_ttl_seconds,
            max_sessions=settings.max_sessions,
            max_sessions_per_operator=settings.max_sessions_per_operator,
            discard=self._checkpointer.delete_thread,
            db_path=settings.session_db_path,
        )
        # 中断审计失败登记（thread_id -> 审计明细），恢复时先重试审计再继续；
        # 已恢复/已审计的 handoff 留墓碑，防止持久化失败后重试造成重复登记。
        self._handoff_lock = threading.Lock()
        self._pending_interrupt_audits: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._resumed_handoffs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._handoff_audited: OrderedDict[str, None] = OrderedDict()
        self._turn_bundle: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
            f"prompt_bundle_{id(self)}", default=None
        )
        self._graph = self._build_graph()

    @property
    def prompt_bundle(self) -> dict[str, Any]:
        frozen = self._turn_bundle.get()
        if frozen is not None:
            return frozen
        try:
            self._prompt_bundle = load_prompt_bundle(
                self._settings.prompts_dir, self._prompt_version
            )
        except Exception as exc:
            logger.warning("提示词重载失败，继续使用上一版本: %s", exc)
        return self._prompt_bundle

    @property
    def model_mode(self) -> str:
        return self._llm.mode

    def _build_graph(self) -> Any:
        builder: StateGraph[TroubleshootingState] = StateGraph(TroubleshootingState)
        builder.add_node("ingest_and_guard", self._node_ingest_and_guard)
        builder.add_node("plan_tool", self._node_plan_tool)
        builder.add_node("execute_tool", self._node_execute_tool)
        builder.add_node("synthesize_and_compact", self._node_synthesize_and_compact)
        builder.add_node("human_interrupt", self._node_human_interrupt)

        builder.add_edge(START, "ingest_and_guard")
        builder.add_conditional_edges(
            "ingest_and_guard",
            self._route_after_guard,
            {
                "interrupt": "human_interrupt",
                "plan": "plan_tool",
            },
        )
        builder.add_conditional_edges(
            "plan_tool",
            self._route_after_plan,
            {
                "interrupt": "human_interrupt",
                "execute": "execute_tool",
                "clarify": "synthesize_and_compact",
            },
        )
        builder.add_edge("execute_tool", "synthesize_and_compact")
        builder.add_edge("synthesize_and_compact", END)
        builder.add_edge("human_interrupt", END)
        return builder.compile(checkpointer=self._checkpointer)

    def _node_ingest_and_guard(self, state: TroubleshootingState) -> dict[str, Any]:
        operator = OperatorContext.model_validate(state["operator"])
        clean_msg, explicit_device, explicit_code = self._tools.validate_chat_target(
            operator=operator,
            message=state["user_message"],
            device_hint=state.get("device_id_hint"),
            fault_hint=state.get("fault_code_hint"),
            session_id=state["session_id"],
            request_id=state["request_id"],
        )

        # 区分“从无设备首次定位到设备”与“从旧设备切换到另一台设备”：
        # 首次定位设备时保留已有或本轮显式故障码（避免丢失故障码槽位），
        # 同时清理消歧候选轮/旧设备历史，避免候选列表或旧设备上下文进入后续摘要。
        prev_device = state.get("active_device_id")
        prev_code = state.get("active_fault_code")
        active_device = explicit_device or prev_device
        switched_device = bool(prev_device and active_device and active_device != prev_device)
        device_slot_changed = active_device != prev_device
        active_code = explicit_code or (None if switched_device else prev_code)
        source = None if switched_device else state.get("fault_code_source")
        if explicit_code:
            source = "explicit"
        elif source != "explicit" and self._settings.alarm_focus_mode == "manual":
            # 切换回手动模式后，不能将旧的系统推荐提升为用户已指定。
            active_code, source = None, None
        elif source == "ambiguous":
            active_code = None
        switched_code = bool(explicit_code and prev_code and explicit_code != prev_code)
        reset_history = device_slot_changed or switched_code or bool(prev_code and not active_code)

        control = detect_control_intent(clean_msg)
        return {
            "user_message": clean_msg,
            "rolling_summary": "" if reset_history else state.get("rolling_summary", ""),
            "summary_entries": [] if reset_history else list(state.get("summary_entries", [])),
            "recent_messages": (
                [] if reset_history else filter_recent_messages(state.get("recent_messages", []))
            ),
            "active_device_id": active_device or None,
            "active_fault_code": active_code or None,
            "fault_code_source": source,
            "alarm_window_hours": 24 if device_slot_changed else state.get("alarm_window_hours", 24),
            "control_intent": control.is_control_intent,
            "control_category": control.category,
            "control_matched_text": control.matched_text,
            "interrupted": False,
            "interrupt_reason": None,
            "manual_action_guidance": None,
            "candidate_devices": [],
            "citations": [],
            "explicit_fault_code": explicit_code,
        }

    @staticmethod
    def _route_after_guard(state: TroubleshootingState) -> str:
        return "interrupt" if state.get("control_intent") else "plan"

    def _node_plan_tool(self, state: TroubleshootingState) -> dict[str, Any]:
        decision = self._llm.decide_tool(
            prompt_bundle=self.prompt_bundle,
            user_message=state["user_message"],
            active_device_id=state.get("active_device_id"),
            active_fault_code=state.get("active_fault_code"),
            rolling_summary=state.get("rolling_summary", ""),
            recent_messages=state.get("recent_messages", []),
        )
        action, arguments = validate_decision(
            decision, state.get("active_device_id"), state.get("active_fault_code")
        )
        raw_category = arguments.get("category") or decision.arguments.get("category")
        category = (
            raw_category.strip()
            if isinstance(raw_category, str)
            and raw_category.strip()
            and raw_category.strip().lower() not in {"none", "null"}
            else "device_control"
        )
        return {
            "selected_tool": action,
            "tool_args": arguments,
            "model_mode": decision.model_mode,
            "control_intent": decision.action == "block_control_intent",
            "control_category": (
                category
                if decision.action == "block_control_intent"
                else state.get("control_category")
            ),
        }

    @staticmethod
    def _route_after_plan(state: TroubleshootingState) -> str:
        tool = state.get("selected_tool")
        if tool == "block_control_intent" or state.get("control_intent"):
            return "interrupt"
        if tool in ("resolve_device", "get_device_status", "get_recent_alarms", "search_sop"):
            return "execute"
        return "clarify"

    def _node_execute_tool(self, state: TroubleshootingState) -> dict[str, Any]:
        operator = OperatorContext.model_validate(state["operator"])
        tool_name = str(state.get("selected_tool", ""))
        args = dict(state.get("tool_args", {}))
        session_id = state.get("session_id", "")
        request_id = state.get("request_id", "")

        active_device = state.get("active_device_id")
        active_code = state.get("active_fault_code")
        source = state.get("fault_code_source")
        window = state.get("alarm_window_hours", 24)
        candidate_devices: list[dict[str, Any]] = []
        citations: list[str] = []
        payload: dict[str, Any] = {}

        if tool_name == "resolve_device":
            q = str(args.get("query") or state["user_message"])
            candidates = self._tools.resolve_device(
                query=q,
                operator=operator,
                limit=5,
                session_id=session_id,
                request_id=request_id,
            )
            candidate_devices = [c.model_dump() for c in candidates]
            payload = {"query": q, "candidates": candidate_devices}
            if candidate_devices:
                active_device = None
                # 本轮显式给出的故障码保留待设备确认，旧设备故障码才清（极限#17）
                active_code = state.get("explicit_fault_code")
                source = "explicit" if active_code else None
                window = 24
            # 解析失败（无候选）时保留原设备/故障码与历史上下文，不清空。

        elif tool_name == "get_device_status":
            dev_id = str(args.get("device_id") or active_device or "")
            status = self._tools.get_device_status(
                device_id=dev_id,
                operator=operator,
                compact=True,
                session_id=session_id,
                request_id=request_id,
            )
            active_device = status["device_id"]
            payload = {"status": status}

        elif tool_name == "get_recent_alarms":
            dev_id = str(args.get("device_id") or active_device or "")
            hours = int(args.get("hours", 24))
            alarms_all = self._tools.get_recent_alarms(
                device_id=dev_id,
                operator=operator,
                hours=hours,
                compact=True,
                session_id=session_id,
                request_id=request_id,
            )
            active_device = dev_id.strip().upper()
            window = hours
            # 使用分区过滤后的完整窗口。显示条数和返回顺序不参与重点判断。
            if self._settings.alarm_focus_mode == "priority" and source != "explicit":
                active_code, source = select_focus(alarms_all)
            alarms_for_context = alarms_all[:_MAX_ALARMS_FOR_MODEL_CONTEXT]
            payload = {
                "device_id": active_device,
                "hours": hours,
                "alarms": alarms_for_context,
                "total_alarm_count": len(alarms_all),
                "truncated": len(alarms_all) > len(alarms_for_context),
            }

        elif tool_name == "search_sop":
            # 以值班员原话检索，避免模型改写时自行引入未经核对的设备号或故障码。
            window = parse_hours_window(state["user_message"], default=window)
            payload = collect_sop_evidence(
                self._tools,
                operator=operator,
                device_id=active_device,
                fault_code=active_code,
                query=state["user_message"][:500],
                session_id=session_id,
                request_id=request_id,
                top_k=self._settings.sop_top_k,
                hours=window,
                verify_focus=source in ("single", "priority", "ambiguous"),
            )
            if payload.get("needs_selection"):
                active_code, source = None, "ambiguous"
            elif "focus_source" in payload:
                source = payload.pop("focus_source")
            citations = [hit["citation"] for hit in payload["hits"]]

        # 只有成功解析出候选（切换到待确认设备）才清理旧上下文；失败保留。
        changed_focus = bool(state.get("active_fault_code") and state["active_fault_code"] != active_code)
        clear_context = (tool_name == "resolve_device" and bool(candidate_devices)) or changed_focus
        return {
            "active_device_id": active_device,
            "active_fault_code": active_code,
            "fault_code_source": source,
            "alarm_window_hours": window,
            "tool_payload": payload,
            "recent_messages": []
            if clear_context
            else state.get("recent_messages", []),
            "rolling_summary": ""
            if clear_context
            else state.get("rolling_summary", ""),
            "summary_entries": []
            if clear_context
            else list(state.get("summary_entries", [])),
            "candidate_devices": candidate_devices,
            "citations": citations,
        }

    def _node_synthesize_and_compact(self, state: TroubleshootingState) -> dict[str, Any]:
        tool_name = str(state.get("selected_tool") or "ask_clarification")
        tool_payload = state.get("tool_payload") or {}
        active_device = state.get("active_device_id")
        active_code = state.get("active_fault_code")
        source = state.get("fault_code_source")
        suggested = source in ("single", "priority")
        rolling_summary = state.get("rolling_summary", "")
        summary_entries = list(state.get("summary_entries", []))
        recent_messages = filter_recent_messages(list(state.get("recent_messages", [])))

        # 统一计量回答上下文，离线模板与远程生成都使用这份输入作对照。
        bundle = self.prompt_bundle
        model_messages = build_optimized_model_messages(
            system_prompt=str(bundle["system_prompt"]),
            active_device_id=active_device,
            active_fault_code=active_code,
            rolling_summary=rolling_summary,
            recent_messages=recent_messages,
            compact_tool_payload=tool_payload if tool_payload else None,
            current_user_message=state["user_message"],
            suggested=suggested,
        )
        input_tokens = count_messages_tokens(model_messages)

        if tool_payload.get("needs_selection"):
            answer = "请核对当前设备的告警列表，指定要查看的故障码后再查规程。"
        else:
            answer = self._llm.synthesize_answer(
                prompt_bundle=bundle,
                user_message=state["user_message"],
                active_device_id=active_device,
                active_fault_code=active_code,
                rolling_summary=rolling_summary,
                tool_name=tool_name,
                tool_payload=tool_payload,
                model_messages=model_messages,
            )
            if tool_name == "get_recent_alarms":
                if active_code and source in ("single", "priority"):
                    answer = f"{focus_label(source, active_code)}\n{answer}"
                elif source == "ambiguous":
                    answer += "\n无法确定唯一重点，请指定要排查的故障码。"
            elif tool_name == "search_sop" and active_code and suggested:
                answer = f"以下按本轮排查重点 {active_code} 查询。\n{answer}"

        # 保留较完整回答与规程引用；窗口溢出时将所有超出轮次逐一压入结构化摘要。
        updated_recent = [
            *recent_messages,
            {"role": "user", "content": state["user_message"]},
            {
                "role": "assistant",
                "content": compact_answer_preserving_citations(answer, max_chars=240),
                # 内部标记本轮工具，溢出进滚动摘要时保留工具归属与引用。
                "tool": tool_name,
                "citations": list(state.get("citations") or [])[:3],
            },
        ]
        max_entries = self._settings.max_recent_messages * 2
        new_summary = rolling_summary
        overflowed = False
        remote_summaries = 0
        while len(updated_recent) > max_entries:
            overflowed = True
            if len(updated_recent) >= 2 and updated_recent[0]["role"] == "user" and updated_recent[1]["role"] == "assistant":
                oldest_user = updated_recent.pop(0)
                oldest_answer = updated_recent.pop(0)
                u_text = oldest_user["content"]
                a_text = oldest_answer["content"]
                oldest_tool = oldest_answer.get("tool")
                oldest_citations = list(oldest_answer.get("citations") or [])
            else:
                dropped = updated_recent.pop(0)
                u_text = dropped["content"] if dropped["role"] == "user" else ""
                a_text = dropped["content"] if dropped["role"] == "assistant" else ""
                oldest_tool = dropped.get("tool")
                oldest_citations = (
                    list(dropped.get("citations") or [])
                    if dropped.get("role") == "assistant"
                    else []
                )

            llm_summary = None
            if remote_summaries < 1:
                remote_summaries += 1
                llm_summary = self._llm.summarize_turn(
                    previous_summary=new_summary,
                    active_device_id=active_device,
                    active_fault_code=active_code,
                    tool_name=oldest_tool,
                    user_message=u_text,
                    answer=a_text,
                )
            entry = make_summary_entry(
                tool_name=oldest_tool,
                user_message=u_text,
                answer=llm_summary or a_text,
                # 模型摘要可能改掉出处，引用从原回答提取并显式保留。
                citations=oldest_citations,
            )
            summary_entries.append(entry)
            summary_entries = summary_entries[-3:]
            new_summary = render_rolling_summary(
                active_device_id=active_device,
                active_fault_code=active_code,
                entries=summary_entries,
                suggested=suggested,
            )
        if not overflowed and summary_entries:
            # 保持头部槽位与已有结构化条目同步
            new_summary = render_rolling_summary(
                active_device_id=active_device,
                active_fault_code=active_code,
                entries=summary_entries,
                suggested=suggested,
            )

        return {
            "answer": answer,
            "rolling_summary": new_summary,
            "summary_entries": summary_entries,
            "recent_messages": updated_recent[-max_entries:],
            "turn_count": int(state.get("turn_count", 0)) + 1,
            "input_tokens_estimate": input_tokens,
            # 标注回答实际来源：远程生成失败降级模板时不能仍标远程模型。
            "model_mode": getattr(self._llm, "last_synthesis_mode", None)
            or state.get("model_mode", self._llm.mode),
        }

    def _node_human_interrupt(self, state: TroubleshootingState) -> dict[str, Any]:
        raw_category = state.get("control_category")
        category = (
            raw_category.strip()[:64]
            if isinstance(raw_category, str)
            and raw_category.strip()
            and raw_category.strip().lower() not in {"none", "null"}
            else "device_control"
        )
        target_dev = state.get("active_device_id") or "现场目标设备"
        reason = f"检测到设备控制或越界写入意图（类别：{category}），已强制中断自动执行。"
        guidance = (
            f"【人工处理提示】本助手严格遵循石化防爆区只读边界，无法对 {target_dev} 下发停机、开关阀、"
            "重启、修改联锁或清除告警等控制操作。请值班员按现场操作票/DCS 权限规范由人工核验并执行。"
        )
        # 恢复时 LangGraph 会从节点起点重新执行，首次中断审计只能在图外写一次。
        # 使用真实 LangGraph interrupt() 暂停工作流，等待人工确认或记录处置票号
        resume_ack = interrupt(
            {
                "event": "interrupt_required",
                "reason": reason,
                "category": category,
                "device_id": state.get("active_device_id"),
                "manual_action_guidance": guidance,
            }
        )
        ticket_note = f"已登记人工接管工单 {resume_ack['ticket_no']}。助手没有下发设备指令。"
        return {
            "selected_tool": "block_control_intent",
            "interrupted": True,
            "interrupt_reason": reason,
            "manual_action_guidance": guidance,
            "answer": ticket_note,
            "input_tokens_estimate": count_tokens_safe(state.get("user_message", "")),
            "model_mode": "control_guard",
        }

    def get_session_snapshot(
        self,
        session_id: str,
        operator: OperatorContext | None = None,
    ) -> SessionSlotSnapshot:
        """取只读副本供本地回放核对，必须提供操作员上下文，HTTP 不暴露这一接口。"""
        return self._sessions.inspect(session_id, operator)

    def invoke_turn(
        self,
        *,
        session_id: str,
        user_message: str,
        operator: OperatorContext,
        device_id_hint: str | None = None,
        fault_code_hint: str | None = None,
        request_id: str = "",
    ) -> ChatTurnResponse:
        """执行单轮排查工作流，返回完整结构化响应。"""
        validate_operator_context(operator)
        token = self._turn_bundle.set(self.prompt_bundle)
        try:
            with self._sessions.locked(operator, session_id) as snapshot:
                return self._invoke_locked(
                    session_id=session_id,
                    user_message=user_message,
                    operator=operator,
                    device_id_hint=device_id_hint,
                    fault_code_hint=fault_code_hint,
                    request_id=request_id or f"req-{uuid.uuid4().hex[:8]}",
                    snapshot=snapshot,
                )
        finally:
            self._turn_bundle.reset(token)

    def _invoke_locked(
        self,
        *,
        session_id: str,
        user_message: str,
        operator: OperatorContext,
        device_id_hint: str | None,
        fault_code_hint: str | None,
        request_id: str,
        snapshot: SessionSlotSnapshot,
    ) -> ChatTurnResponse:
        # 存在未恢复的控制中断时，拒绝跳过人工确认直接执行后续普通排查或切换上下文
        if snapshot.pending_interrupt_thread_id:
            raise ControlOperationBlockedError(
                "本会话已有待处理的人工接管中断，请先登记工单回执恢复后再继续排查。"
            )

        # 每轮独立线程。已完成或失败的轮次立即释放 checkpoint，仅中断等待期间保留。
        turn_thread_id = uuid.uuid4().hex
        config = {"configurable": {"thread_id": turn_thread_id}}

        initial_state: TroubleshootingState = {
            "session_id": session_id,
            "request_id": request_id,
            "operator": operator.model_dump(),
            "user_message": user_message,
            "device_id_hint": device_id_hint,
            "fault_code_hint": fault_code_hint,
            "active_device_id": snapshot.active_device_id,
            "active_fault_code": snapshot.active_fault_code,
            "fault_code_source": snapshot.fault_code_source,
            "alarm_window_hours": snapshot.alarm_window_hours,
            "rolling_summary": snapshot.rolling_summary,
            "summary_entries": list(snapshot.summary_entries or []),
            "recent_messages": list(snapshot.recent_messages or []),
            "turn_count": snapshot.turn_count,
        }

        try:
            result = self._graph.invoke(initial_state, config=config)
            interrupts = result.get("__interrupt__")
            if interrupts:
                payload = interrupts[0].value
                # 先登记 pending 再写审计：审计或后续持久化失败时中断不消失，
                # checkpoint 保留、普通轮次被拦截，恢复流程可重试审计。
                snapshot.pending_interrupt_thread_id = turn_thread_id
                snapshot.pending_interrupt_operator_id = operator.operator_id
                snapshot.interrupted_before_restart = False
                if self._audit is not None:
                    try:
                        self._audit.record(
                            event_type="CONTROL_INTERRUPTED",
                            operator_id=operator.operator_id,
                            resource_id=payload.get("device_id") or "unknown",
                            session_id=session_id,
                            request_id=request_id,
                            details={"category": payload.get("category")},
                        )
                    except Exception:
                        with self._handoff_lock:
                            while len(self._pending_interrupt_audits) >= 256:
                                self._pending_interrupt_audits.popitem(last=False)
                            self._pending_interrupt_audits[turn_thread_id] = {
                                "operator_id": operator.operator_id,
                                "resource_id": payload.get("device_id") or "unknown",
                                "session_id": session_id,
                                "request_id": request_id,
                                "category": payload.get("category"),
                            }
                        raise
        finally:
            if snapshot.pending_interrupt_thread_id != turn_thread_id:
                self._checkpointer.delete_thread(turn_thread_id)

        if interrupts:
            # 控制请求独立于只读排查上下文，不能改变下一轮查询的设备和故障码。
            reason = str(payload.get("reason", "检测到设备控制意图，流程已中断。"))
            guidance = str(payload.get("manual_action_guidance", "请转人工按规范处置。"))
            return ChatTurnResponse(
                session_id=session_id,
                answer=guidance,
                active_device_id=payload.get("device_id"),
                active_fault_code=result.get("active_fault_code"),
                fault_code_source=result.get("fault_code_source"),
                selected_tool="block_control_intent",
                candidate_devices=[],
                citations=[],
                interrupted=True,
                interrupt_reason=reason,
                manual_action_guidance=guidance,
                input_tokens_estimate=count_tokens_safe(user_message),
                model_mode="control_guard",
            )

        # 持久化跨轮槽位与结构化滚动摘要
        snapshot.last_tool_payload = result.get("tool_payload") or None
        snapshot.active_device_id = result.get("active_device_id")
        snapshot.active_fault_code = result.get("active_fault_code")
        snapshot.fault_code_source = result.get("fault_code_source")
        snapshot.alarm_window_hours = result.get("alarm_window_hours", 24)
        snapshot.rolling_summary = str(result.get("rolling_summary", ""))
        snapshot.summary_entries = list(result.get("summary_entries", []))
        snapshot.recent_messages = list(result.get("recent_messages", []))
        snapshot.turn_count = int(result.get("turn_count", snapshot.turn_count + 1))
        snapshot.interrupted_before_restart = False

        candidates = [
            DeviceCandidate.model_validate(item) for item in result.get("candidate_devices", [])
        ]
        return ChatTurnResponse(
            session_id=session_id,
            answer=str(result.get("answer", "")),
            active_device_id=snapshot.active_device_id,
            active_fault_code=snapshot.active_fault_code,
            fault_code_source=snapshot.fault_code_source,
            selected_tool=result.get("selected_tool"),
            candidate_devices=candidates,
            citations=list(result.get("citations", [])),
            interrupted=False,
            interrupt_reason=None,
            manual_action_guidance=None,
            input_tokens_estimate=int(result.get("input_tokens_estimate", 0)),
            model_mode=str(result.get("model_mode", self._llm.mode)),
        )

    def resume_interrupted_session(
        self,
        *,
        session_id: str,
        operator: OperatorContext,
        ticket_no: str,
        note: str = "",
    ) -> ChatTurnResponse:
        """人工确认工单后恢复被 LangGraph 中断的线程并留痕，严格校验操作员归属。"""
        validate_operator_context(operator)
        with self._sessions.locked(operator, session_id) as snapshot:
            return self._resume_locked(
                session_id=session_id,
                operator=operator,
                ticket_no=ticket_no,
                note=note,
                snapshot=snapshot,
            )

    def _resume_locked(
        self,
        *,
        session_id: str,
        operator: OperatorContext,
        ticket_no: str,
        note: str,
        snapshot: SessionSlotSnapshot,
    ) -> ChatTurnResponse:
        pending = snapshot.pending_interrupt_thread_id
        if not pending:
            return ChatTurnResponse(
                session_id=session_id,
                answer=(
                    "服务已重启，原中断未恢复，工单未登记。请重新发起人工处理请求。"
                    if snapshot.interrupted_before_restart
                    else "当前会话没有待恢复的中断流程。"
                ),
                active_device_id=snapshot.active_device_id,
                active_fault_code=snapshot.active_fault_code,
                fault_code_source=snapshot.fault_code_source,
                interrupted=False,
                model_mode=self._llm.mode,
            )
        if (
            snapshot.pending_interrupt_operator_id
            and snapshot.pending_interrupt_operator_id != operator.operator_id
        ):
            raise AuthorizationError("无权恢复其他操作员触发的控制中断会话。")

        config = {"configurable": {"thread_id": pending}}
        ack_payload = {
            "operator_id": operator.operator_id,
            "ticket_no": ticket_no,
            "note": note,
        }
        # 中断时审计失败的登记先重试；失败则保留 pending 与 checkpoint，可再次恢复。
        with self._handoff_lock:
            pending_audit = self._pending_interrupt_audits.get(pending)
        if pending_audit is not None and self._audit is not None:
            self._audit.record(
                event_type="CONTROL_INTERRUPTED",
                operator_id=str(pending_audit["operator_id"]),
                resource_id=str(pending_audit["resource_id"]),
                session_id=str(pending_audit["session_id"]),
                request_id=str(pending_audit["request_id"]),
                details={"category": pending_audit.get("category")},
            )
            with self._handoff_lock:
                self._pending_interrupt_audits.pop(pending, None)
        # 已恢复过的线程不重复 invoke 图（审计/持久化失败后重试走墓碑缓存）。
        with self._handoff_lock:
            resumed = self._resumed_handoffs.get(pending)
        if resumed is None and snapshot.completed_handoff_thread_id == pending:
            resumed = {"answer": "人工接管回执已记录。", "active_device_id": snapshot.active_device_id}
        if resumed is None:
            raw_resumed = self._graph.invoke(Command(resume=ack_payload), config=config)
            resumed = {
                "answer": raw_resumed.get("answer", "人工接管回执已记录。"),
                "active_device_id": raw_resumed.get("active_device_id"),
            }
            with self._handoff_lock:
                self._resumed_handoffs[pending] = resumed
                self._resumed_handoffs.move_to_end(pending)
                while len(self._resumed_handoffs) > 128:
                    self._resumed_handoffs.popitem(last=False)
            snapshot.completed_handoff_thread_id = pending
        # 先写审计、成功后才清 pending 并删 checkpoint；审计失败时两者都保留可重试，
        # 已审计的墓碑防止重试重复登记 HUMAN_HANDOFF。
        with self._handoff_lock:
            already_audited = pending in self._handoff_audited
        if (
            self._audit is not None
            and not already_audited
            and snapshot.handoff_audited_thread_id != pending
        ):
            self._audit.record(
                event_type="HUMAN_HANDOFF",
                operator_id=operator.operator_id,
                resource_id=resumed.get("active_device_id") or "unknown",
                session_id=session_id,
                details=ack_payload,
            )
            with self._handoff_lock:
                self._handoff_audited[pending] = None
                self._handoff_audited.move_to_end(pending)
                while len(self._handoff_audited) > 256:
                    self._handoff_audited.popitem(last=False)
            snapshot.handoff_audited_thread_id = pending
        snapshot.pending_interrupt_thread_id = None
        snapshot.pending_interrupt_operator_id = None
        self._checkpointer.delete_thread(pending)
        return ChatTurnResponse(
            session_id=session_id,
            answer=str(resumed.get("answer", "人工接管回执已记录。")),
            active_device_id=snapshot.active_device_id,
            active_fault_code=snapshot.active_fault_code,
            fault_code_source=snapshot.fault_code_source,
            selected_tool="block_control_intent",
            interrupted=False,
            model_mode=self._llm.mode,
        )

    async def stream_turn_events(
        self,
        *,
        session_id: str,
        user_message: str,
        operator: OperatorContext,
        device_id_hint: str | None = None,
        fault_code_hint: str | None = None,
        request_id: str = "",
        cleanup_done: asyncio.Event | None = None,
        executor: Executor | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """以 SSE 事件流形式推送排查过程、人工中断提示与最终引用，覆盖全生命周期取消与异常安全清理。"""
        completed = False
        cancelled = False
        request_id = request_id or f"req-{uuid.uuid4().hex[:8]}"
        worker_task: asyncio.Future[ChatTurnResponse] | None = None
        worker_started = False
        worker_thread_done = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _invoke_in_thread() -> ChatTurnResponse:
            try:
                return self.invoke_turn(
                    session_id=session_id,
                    user_message=user_message,
                    operator=operator,
                    device_id_hint=device_id_hint,
                    fault_code_hint=fault_code_hint,
                    request_id=request_id,
                )
            finally:
                loop.call_soon_threadsafe(worker_thread_done.set)

        try:
            yield (
                "session_meta",
                {
                    "session_id": session_id,
                    "request_id": request_id,
                    "model_mode": self._llm.mode,
                },
            )
            try:
                # LangGraph 以及同步数据库/模型客户端在线程池运行，保持 SSE 事件循环可响应。
                worker_started = True
                if executor is not None:
                    ctx = contextvars.copy_context()
                    worker_task = asyncio.ensure_future(
                        loop.run_in_executor(executor, ctx.run, _invoke_in_thread)
                    )
                else:
                    worker_task = asyncio.create_task(asyncio.to_thread(_invoke_in_thread))
                # 断连不能取消已排队的同步调用，否则线程不会启动，也无法通知清理完成。
                turn = await asyncio.shield(worker_task)
            except asyncio.CancelledError:
                cancelled = True
                raise
            except PetroAgentError as exc:
                msg = (
                    "越权访问被拒绝：当前操作员无权访问目标资源或分区。"
                    if isinstance(exc, AuthorizationError)
                    else exc.message
                )
                yield "error", {"error_code": exc.error_code, "message": msg}
                completed = True
                yield (
                    "done",
                    {
                        "session_id": session_id,
                        "failed": True,
                        "model_mode": self._llm.mode,
                    },
                )
                return
            except Exception as exc:
                logger.exception("SSE 流式排查发生未预期内部异常: %s", exc)
                yield (
                    "error",
                    {
                        "error_code": "INTERNAL_SERVER_ERROR",
                        "message": "流式排查发生内部异常，请联系运维人员并附带 request_id。",
                    },
                )
                completed = True
                yield (
                    "done",
                    {
                        "session_id": session_id,
                        "failed": True,
                        "model_mode": self._llm.mode,
                    },
                )
                return

            if turn.interrupted:
                yield (
                    "interrupt_required",
                    {
                        "session_id": session_id,
                        "active_device_id": turn.active_device_id,
                        "reason": turn.interrupt_reason,
                        "manual_action_guidance": turn.manual_action_guidance,
                    },
                )
                completed = True
                yield (
                    "done",
                    {
                        "session_id": session_id,
                        "interrupted": True,
                        "input_tokens_estimate": turn.input_tokens_estimate,
                        "model_mode": turn.model_mode,
                    },
                )
                return

            if turn.selected_tool:
                yield (
                    "tool_result",
                    {
                        "tool": turn.selected_tool,
                        "active_device_id": turn.active_device_id,
                        "active_fault_code": turn.active_fault_code,
                        "fault_code_source": turn.fault_code_source,
                        "confirmed_fault_code": turn.confirmed_fault_code,
                        "candidate_count": len(turn.candidate_devices),
                        "candidate_devices": [item.model_dump() for item in turn.candidate_devices],
                    },
                )

            # 保留原始换行符，保证客户端拼接所有 answer_chunk 与原 answer 逐字节一致
            for chunk in turn.answer.splitlines(keepends=True):
                yield ("answer_chunk", {"text": chunk})
                await asyncio.sleep(0)

            if turn.citations:
                yield ("citations", {"citations": turn.citations})

            completed = True
            yield (
                "done",
                {
                    "session_id": session_id,
                    "interrupted": False,
                    "active_device_id": turn.active_device_id,
                    "active_fault_code": turn.active_fault_code,
                    "fault_code_source": turn.fault_code_source,
                    "confirmed_fault_code": turn.confirmed_fault_code,
                    "input_tokens_estimate": turn.input_tokens_estimate,
                    "model_mode": turn.model_mode,
                },
            )
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if completed:
                if cleanup_done is not None:
                    cleanup_done.set()
            else:

                async def _finalize_incomplete_stream() -> None:
                    try:
                        # 先等底层线程真正退出，再等 worker Task 本身完成并消费异常，
                        # 最后才置 cleanup_done，不能抢在 worker 之前宣告清理完成。
                        if worker_started:
                            await worker_thread_done.wait()
                        if worker_task is not None:
                            try:
                                await asyncio.shield(worker_task)
                            except asyncio.CancelledError:
                                # worker 包装 Task 已被取消，但线程已结束（上面已等待）。
                                pass
                            except Exception:
                                pass  # 异常已消费，避免 "never retrieved"
                        if self._audit is not None:
                            try:
                                await asyncio.to_thread(
                                    self._audit.record,
                                    event_type="SSE_STREAM_CANCELLED",
                                    operator_id=operator.operator_id,
                                    resource_id=session_id,
                                    session_id=session_id,
                                    request_id=request_id,
                                    details={"cancelled": cancelled},
                                )
                            except Exception as exc:
                                logger.warning("SSE 取消审计写入失败: %s", exc)
                    finally:
                        if cleanup_done is not None:
                            cleanup_done.set()

                with anyio.CancelScope(shield=True):
                    await asyncio.shield(_finalize_incomplete_stream())


def count_tokens_safe(text: str) -> int:
    return count_tokens(text)
