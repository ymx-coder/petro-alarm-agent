"""Run the fixed ordinary-business regression cases in a temporary SQLite database."""

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / "scripts")]
from fixtures.plant import REFERENCE_NOW  # noqa: E402
from petro_alarm_agent.adapters import create_embedding_client, create_llm_client  # noqa: E402
from petro_alarm_agent.agent.memory import is_token_estimate_fallback  # noqa: E402
from petro_alarm_agent.config import Settings  # noqa: E402
from petro_alarm_agent.evaluation.conversations import eval_multiturn_20  # noqa: E402
from petro_alarm_agent.evaluation.ranking import eval_sop_retrieval_50, eval_tool_selection_80  # noqa: E402
from petro_alarm_agent.schemas import AlarmRecord, DeviceRecord, SOPDocument  # noqa: E402
from petro_alarm_agent.storage import create_repository  # noqa: E402
from petro_alarm_agent.storage.audit_store import AuditStore  # noqa: E402
from petro_alarm_agent.tools import ReadonlyToolService  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    data = root / "data"
    names = [
        "devices.json",
        "alarms.json",
        "sops.json",
        "multiturn_20.json",
        "sop_eval_50.json",
        "tool_selection_regression_80.json",
    ]
    raw = {n: (data / n).read_bytes() for n in names}
    obj = {n: json.loads(b) for n, b in raw.items()}
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        cfg = Settings(
            app_env="development",
            storage_backend="offline",
            llm_mode="mock",
            embedding_mode="offline",
            alarm_focus_mode="priority",
            data_dir=data,
            prompts_dir=root / "prompts",
            offline_db_path=p / "demo.sqlite3",
            session_db_path=None,
        )
        embed = create_embedding_client(cfg)
        repo = create_repository(cfg, embed)
        repo.seed_data(
            devices=[DeviceRecord.model_validate(x) for x in obj["devices.json"]],
            alarms=[AlarmRecord.model_validate(x) for x in obj["alarms.json"]],
            sops=[SOPDocument.model_validate(x) for x in obj["sops.json"]],
        )
        llm = create_llm_client(cfg)
        audit = AuditStore(p / "audit.sqlite3")
        tools = ReadonlyToolService(repo, audit_store=audit, reference_time=REFERENCE_NOW)
        mt = eval_multiturn_20(
            settings=cfg,
            tools=tools,
            llm_client=llm,
            audit_store=audit,
            sessions_data=obj["multiturn_20.json"],
        )
        sop = eval_sop_retrieval_50(repo=repo, queries_data=obj["sop_eval_50.json"], top_k=5)
        reg = eval_tool_selection_80(
            settings=cfg, llm_client=llm, cases_data=obj["tool_selection_regression_80.json"]
        )
        result = {
            "commit": args.source_revision,
            "executed_utc": datetime.now(UTC).isoformat(),
            "runtime": {
                "storage_backend": repo.backend_name,
                "llm_mode": llm.mode,
                "embedding_mode": embed.mode,
                "token_estimate_mode": "character_fallback"
                if is_token_estimate_fallback()
                else "cl100k_base",
            },
            "input_sha256": {n: hashlib.sha256(b).hexdigest() for n, b in raw.items()},
            "multiturn_state_and_tokens": mt,
            "sop_retrieval_50": sop,
            "tool_selection_regression_80": reg,
        }
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        print(
            json.dumps(
                {
                    "runtime": result["runtime"],
                    "multiturn": {k: v for k, v in mt.items() if not isinstance(v, (list, dict))},
                    "sop": {k: v for k, v in sop.items() if not isinstance(v, (list, dict))},
                    "tool": {
                        k: {a: b for a, b in v.items() if not isinstance(b, (list, dict))}
                        for k, v in reg["iterations"].items()
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
