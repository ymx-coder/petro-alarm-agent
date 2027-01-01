"""核对规程答复中的事件、故障码和引用，模型响应由测试替身提供。"""

from petro_alarm_agent.adapters.llm import OpenAICompatibleLLMClient

ALARM = {
    "alarm_id": "ALM-520",
    "device_id": "P-590A",
    "fault_code": "ALM-PMP-520",
    "title": "温度异常",
    "triggered_at": "2026-09-15T09:00:00Z",
}
CITATION = "SOP-PMP-52《温度核对规程》第2节"


def answer_with(monkeypatch, text, *, alarm=ALARM, limit=500):
    client = OpenAICompatibleLLMClient(
        base_url="http://localhost", api_key="", model="test", max_response_chars=limit
    )
    monkeypatch.setattr(
        client, "_chat_completion", lambda **kw: {"choices": [{"message": {"content": text}}]}
    )
    reply = client.synthesize_answer(
        prompt_bundle={},
        user_message="继续查规程",
        active_device_id=ALARM["device_id"],
        active_fault_code=ALARM["fault_code"],
        rolling_summary="",
        tool_name="search_sop",
        tool_payload={
            "matching_alarm": alarm,
            "hits": [{"citation": CITATION, "excerpt": "核对现场读数。"}],
        },
    )
    return reply, client.last_synthesis_mode


def test_missing_reference_is_filled_from_authorized_event(monkeypatch):
    reply, source = answer_with(monkeypatch, "核对温度变化。")
    assert source == "openai_compatible:test"
    assert "核对温度变化。" in reply
    assert all(value in reply for value in ("ALM-520", "P-590A", "ALM-PMP-520", CITATION))


def test_existing_reference_is_not_repeated(monkeypatch):
    text = f"P-590A ALM-520 ALM-PMP-520\n{CITATION}"
    assert answer_with(monkeypatch, text)[0] == text


def test_long_body_keeps_the_event_and_citation(monkeypatch):
    reply, _ = answer_with(monkeypatch, "说明" * 200 + "P-590A ALM-520 ALM-PMP-520", limit=110)
    assert len(reply) <= 110 and reply.endswith(CITATION)
    assert "ALM-520" in reply and "ALM-PMP-520" in reply


def test_wrong_event_causes_template_fallback(monkeypatch):
    reply, source = answer_with(monkeypatch, "根据 ALM-999 需要复核另一台泵。")
    assert source == "offline_schema_router_fallback"
    assert "另一台泵" not in reply and "ALM-999" not in reply
    assert "ALM-520" in reply and CITATION in reply


def test_no_event_in_window_cannot_be_invented(monkeypatch):
    reply, _ = answer_with(monkeypatch, "参考 ALM-520。", alarm=None)
    assert "ALM-520" not in reply and "未查到" in reply and CITATION in reply
