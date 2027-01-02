"""Only v1 development aliases are used for learning candidate-level support."""

import sys
from pathlib import Path

from split import HERE, read

sys.path.insert(0, str(HERE.parent / "real_v1"))
from noaa import encode, load


def corpus(src):
    bodies, _ = load(src)
    rows = read(src)
    return {i: rows[i] for i in bodies}, {i: rows[i]["name"] for i in bodies}


if __name__ == "__main__":
    docs, titles = corpus(Path(sys.argv[1]))
    # Encode titles in one pass. Positional identity is checked again during training.
    encode({k: r["description"] for k, r in docs.items()}, titles, Path(sys.argv[2]))
