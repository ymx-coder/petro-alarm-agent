"""适配器降级与日志脱敏健壮性测试。"""

from __future__ import annotations

from pathlib import Path

from petro_alarm_agent.adapters.embeddings import OpenAICompatibleEmbeddingClient
from petro_alarm_agent.adapters.llm import OpenAICompatibleLLMClient
from petro_alarm_agent.agent.prompts import load_prompt_bundle
from petro_alarm_agent.logging_utils import mask_sensitive_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_openai_compatible_adapters_fallback_cleanly_when_unreachable() -> None:
    emb = OpenAICompatibleEmbeddingClient(
        base_url="http://127.0.0.1:19999/v1",
        api_key="sk-test-unreachable-key",
        model="bge-m3",
        dimension=128,
        timeout_seconds=0.5,
    )
    vecs = emb.embed_texts(["进料泵轴承振动超标排查规程"])
    assert vecs.shape == (1, 128)
    assert emb.mode == "offline_lsa_fallback"

    llm = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:19999/v1",
        api_key="sk-test-unreachable-key",
        model="Qwen2.5-14B-Instruct",
        timeout_seconds=0.5,
    )
    bundle = load_prompt_bundle(PROJECT_ROOT / "prompts", "v2_final")
    decision = llm.decide_tool(
        prompt_bundle=bundle,
        user_message="查下 P-101A 近24小时告警记录",
        active_device_id=None,
        active_fault_code=None,
        rolling_summary="",
        recent_messages=[],
    )
    assert decision.action == "get_recent_alarms"
    assert decision.model_mode == "offline_schema_router_fallback"


def test_secret_redaction_masks_tokens_and_passwords() -> None:
    raw = "Authorization: Bearer abcdef1234567890 key=sk-secret99999999 password=my_db_pwd"
    masked = mask_sensitive_text(raw)
    assert "abcdef1234567890" not in masked
    assert "sk-secret99999999" not in masked
    assert "my_db_pwd" not in masked
    assert masked.count("[REDACTED]") == 3
