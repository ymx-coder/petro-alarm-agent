"""Replay the original 50 synthetic SOP questions using the real PostgreSQL search path."""

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from petro_alarm_agent.adapters import create_embedding_client
from petro_alarm_agent.config import get_settings
from petro_alarm_agent.evaluation.ranking import eval_sop_retrieval_50
from petro_alarm_agent.schemas import AlarmRecord, DeviceRecord, SOPDocument
from petro_alarm_agent.storage import PostgresRepository, create_repository


def run(target):
    settings = get_settings()
    if (settings.embedding_mode, settings.embedding_dim, settings.embedding_model) != (
        "openai",
        1024,
        "BAAI/bge-m3",
    ):
        raise ValueError("Requires the BGE-M3 endpoint")
    started = datetime.now(UTC)
    encoder = create_embedding_client(settings)
    repository = create_repository(settings, encoder)
    if not isinstance(repository, PostgresRepository):
        raise ValueError("Expected PostgreSQL")
    hashes = {}

    def read(name):
        payload = (settings.data_dir / name).read_bytes()
        hashes[name] = hashlib.sha256(payload).hexdigest()
        return json.loads(payload)

    docs = [SOPDocument.model_validate(row) for row in read("sops.json")]
    cases = read("sop_eval_50.json")
    if (
        len(cases) != 50
        or len(docs) != 64
        or not repository.matches_data_manifest(
            devices=[DeviceRecord.model_validate(row) for row in read("devices.json")],
            alarms=[AlarmRecord.model_validate(row) for row in read("alarms.json")],
            sops=docs,
        )
    ):
        raise ValueError("Corpus, vector or query mismatch")
    print("Verified stored vectors for all 64 SOPs", flush=True)
    scores = eval_sop_retrieval_50(repo=repository, queries_data=cases, top_k=5)
    if encoder.mode != "openai_compatible":
        raise ValueError("Unexpected embedding mode")
    report = {
        "sample": "synthetic_sop_50",
        "model": settings.embedding_model,
        "dimensions": encoder.dimension,
        "backend": repository.backend_name,
        "sha256": hashes,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "results": scores,
    }
    with target.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(scores["vector_only_hits"], scores["hybrid_hits"], scores["breakdown_by_query_type"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
