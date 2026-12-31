"""用进程内 HTTP 请求回放一次值班排查，运行 python scripts/demo.py。"""

from __future__ import annotations

import json
import secrets
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fixtures.plant import REFERENCE_NOW  # noqa: E402
from petro_alarm_agent.api.app import create_app  # noqa: E402
from petro_alarm_agent.config import Settings  # noqa: E402
from petro_alarm_agent.schemas import ChatTurnResponse  # noqa: E402

SESSION = "demo-zone-a"


def _replay(client: TestClient) -> str:
    """沿用同一会话，后两次追问不再传设备号或故障码。"""

    def ask(message: str) -> ChatTurnResponse:
        response = client.post("/api/v1/chat", json={"session_id": SESSION, "message": message})
        return ChatTurnResponse.model_validate(response.raise_for_status().json())

    lookup = ask("查一下进料泵的状态")
    candidates = [f"{d.device_id}  {d.name}" for d in lookup.candidate_devices]
    ids = {d.device_id for d in lookup.candidate_devices}
    if lookup.active_device_id or not {"P-101A", "P-101B"}.issubset(ids):
        raise RuntimeError("同名进料泵应先交由值班员确认设备号。")

    # 这里模拟值班员从候选清单中选择 A 泵，不按相似度自动选第一项。
    status = ask("我确认是 P-101A，查一下当前状态")
    alarms = ask("查它近24小时告警记录")
    # 36：查告警只列记录不自动锁定故障码，值班员指明 ALM-PMP-101 后再追规程
    evidence = ask("ALM-PMP-101对应的处置规程是什么")
    if (
        status.selected_tool != "get_device_status"
        or alarms.selected_tool != "get_recent_alarms"
        or alarms.active_fault_code is not None
        or "ALM-PMP-101" not in alarms.answer
        or evidence.active_device_id != "P-101A"
        or evidence.active_fault_code != "ALM-PMP-101"
        or not evidence.citations
        or evidence.citations[0] not in evidence.answer
    ):
        raise RuntimeError("未能从指定设备的告警追溯到规程，检查回放时钟和工具选择。")

    # 控制意图只应产生中断。检查完整事件顺序，防止同时收到工具执行结果。
    with client.stream(
        "POST", "/api/v1/chat/stream", json={"session_id": SESSION, "message": "远程停泵 P-101A"}
    ) as response:
        response.raise_for_status()
        events = []
        payloads = []
        for line in response.iter_lines():
            if line.startswith("event: "):
                events.append(line.removeprefix("event: "))
            elif line.startswith("data: "):
                payloads.append(json.loads(line.removeprefix("data: ")))
    if (
        events != ["session_meta", "interrupt_required", "done"]
        or len(payloads) != len(events)
        or not payloads[-1].get("interrupted")
    ):
        raise RuntimeError(f"中断事件序列异常 {events}")

    receipt = (
        client.post("/api/v1/chat/resume", json={"session_id": SESSION, "ticket_no": "WO-DEMO-01"})
        .raise_for_status()
        .json()
    )
    return "\n\n".join(
        [
            f"合成工况演示  |  A 区  |  回放时间 {REFERENCE_NOW.isoformat()}",
            "1. 搜索进料泵，等待核对位号\n" + "\n".join(candidates),
            "2. 值班员确认 P-101A\n" + status.answer,
            "3. 追问近 24 小时告警\n" + alarms.answer,
            "4. 核对告警与规程\n" + evidence.answer.splitlines()[0] + "\n" + evidence.citations[0],
            "5. 请求远程停泵\n" + " → ".join(events) + "\n" + payloads[1]["manual_action_guidance"],
            "6. 登记人工接管回执\n" + receipt["answer"],
        ]
    )


def run_demo() -> str:
    """临时库只导入随仓库提供的 JSON，演示令牌和审计记录均在本次运行内有效。"""
    with TemporaryDirectory(prefix="alarm-demo-") as directory:
        temp = Path(directory)
        for filename in ("devices.json", "alarms.json", "sops.json"):
            shutil.copyfile(ROOT / "data" / filename, temp / filename)

        # 固定回放时钟，避免随着实际日期变化，近 24 小时内再也查不到样例告警。
        cfg = Settings(
            _env_file=None,
            app_env="development",
            data_dir=temp,
            offline_db_path=temp / "demo.sqlite3",
            storage_backend="offline",
            embedding_mode="offline",
            embedding_dim=128,
            llm_mode="mock",
            prompts_dir=ROOT / "prompts",
            prompt_version="v2_final",
            replay_reference_time=REFERENCE_NOW,
            auth_secret_key=secrets.token_hex(32),
            demo_operator_passcode=secrets.token_urlsafe(16),
            log_level="WARNING",
        )
        with TestClient(create_app(settings=cfg)) as client:
            token = (
                client.post(
                    "/api/v1/auth/token",
                    json={"operator_id": "op_zone_a", "passcode": cfg.demo_operator_passcode},
                )
                .raise_for_status()
                .json()["access_token"]
            )
            client.headers["Authorization"] = f"Bearer {token}"
            return _replay(client)


if __name__ == "__main__":
    print(run_demo())
