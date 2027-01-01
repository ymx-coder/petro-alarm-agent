"""Record immutable code, dev results and threshold fingerprints before test calls."""
import argparse
from datetime import UTC, datetime
from pathlib import Path
from run import CONFIG, HERE, V2, fingerprint, read, save

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("development", type=Path)
    p.add_argument("model_hashes", type=Path)
    a=p.parse_args()
    cfg=read(CONFIG)
    assert cfg["manifest_sha256"]==fingerprint(HERE/"manifest.json")
    assert cfg["development_report_sha256"]==fingerprint(a.development)
    assert cfg["runner_sha256"]==fingerprint(HERE/"run.py")
    obj={"frozen_utc":datetime.now(UTC).isoformat(),
        "model_weights":read(a.model_hashes),
        "development_report_sha256":fingerprint(a.development),
        "files":{str(x.relative_to(HERE.parent)):fingerprint(x) for x in (
            HERE/"manifest.py", HERE/"manifest.json", HERE/"encode.py", HERE/"run.py", HERE/"calibration.json",
            HERE/"verify.py", HERE/"test_v3.py", HERE/"lookup.py", HERE/"PROTOCOL.md", HERE/"freeze_run.py",
            V2/"rank_config.json", V2/"decision_config.json",V2/"evaluate.py",V2/"decision.py",V2/"development.py",V2/"compare_extra.py",
            HERE.parent/"real_v1"/"noaa.py", HERE.parent/"real_v1"/"incidents.py")}}
    save(HERE/"frozen_run.json",obj)
    print(obj["frozen_utc"], fingerprint(HERE/"frozen_run.json"))
