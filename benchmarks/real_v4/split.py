"""Immutable, source-level separation. No model results enter sampling."""

import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = "petro-20270102-v4-first"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def normalized(s):
    return " ".join(s.casefold().split())


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    rows = {
        r["id"]: {
            k: r[k].strip() for k in ("name", "description", "location", "open_date", "commodity")
        }
        for r in records
    }
    assert len(records) == len(rows)
    return rows


def create(path):
    rows = read(path)
    old = set(json.loads((HERE / "excluded.json").read_text()))
    assert len(old) == 3382 and old <= rows.keys()
    names = {normalized(rows[k]["name"]) for k in old}
    bodies = {normalized(rows[k]["description"]) for k in old}
    fresh = []
    for k in sorted(rows.keys() - old, key=lambda k: sha((SEED + ":" + k).encode())):
        r = rows[k]
        title, body = normalized(r["name"]), normalized(r["description"])
        if not title or not body or r["open_date"] < "1985" or title in names or body in bodies:
            continue
        names.add(title)
        bodies.add(body)
        fresh.append(k)

    def eligible(ids):
        return [
            k for k in ids if normalized(rows[k]["name"]) not in normalized(rows[k]["description"])
        ][:150]

    corpus = fresh[:898]
    positive, negative = eligible(corpus), eligible(fresh[898:])
    assert (len(corpus), len(positive), len(negative)) == (898, 150, 150), len(fresh)
    return dict(
        csv_sha256=sha(path.read_bytes()),
        seed=SEED,
        corpus=corpus,
        positive=positive,
        negative=negative,
    )


def load(path):
    m = json.loads((HERE / "manifest.json").read_text())
    assert m == create(path)
    rows = read(path)
    ids = sorted(m["positive"] + m["negative"], key=lambda k: sha(("shuffle:" + k).encode()))
    return {k: rows[k] for k in m["corpus"]}, {k: rows[k]["name"] for k in ids}


if __name__ == "__main__":
    path = Path(sys.argv[2])
    if sys.argv[1] == "freeze":
        data = create(path)
        with (HERE / "manifest.json").open("x", newline="\n") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(sha((HERE / "manifest.json").read_bytes()))
    elif sys.argv[1] == "encode":
        sys.path.insert(0, str(HERE.parent / "real_v1"))
        from noaa import encode

        docs, q = load(path)
        encode({k: r["description"] for k, r in docs.items()}, q, Path(sys.argv[3]))
