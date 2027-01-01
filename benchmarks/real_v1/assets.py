"""Fetch the public inputs into a caller-specified directory. Never replace an existing model."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

MODELS = {
    "Qwen3-8B-Q4_K_M.gguf": (
        "Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf",
        "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
    ),
    "bge/model.onnx": (
        "BAAI/bge-m3/resolve/master/onnx/model.onnx",
        "f84251230831afb359ab26d9fd37d5936d4d9bb5d1d5410e66442f630f24435b",
    ),
    "bge/model.onnx_data": (
        "BAAI/bge-m3/resolve/master/onnx/model.onnx_data",
        "1eebfb28493f67bba03ce0ef64bfdc7fc5a3bd9d7493f818bb1d78cd798416b4",
    ),
    "bge/tokenizer.json": (
        "BAAI/bge-m3/resolve/master/tokenizer.json",
        "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
    ),
}


def fetch(url: str, path: Path, expected: str, *, mutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    source = path if path.exists() else path.with_suffix(path.suffix + ".download")
    if source != path:
        print("Downloading", path, flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, source.open("wb") as target:
            shutil.copyfileobj(response, target, length=4 * 1024 * 1024)
    with source.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        if not mutable:
            raise ValueError(f"Unexpected model SHA-256 at {source}: {actual}")
        print("NOAA updated the CSV. noaa.py will check each frozen field before encoding.")
    if source != path:
        source.rename(path)
    print(actual, path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    for name, (resource, checksum) in MODELS.items():
        fetch("https://modelscope.cn/models/" + resource, root / name, checksum)
    data = json.loads(Path(__file__).with_name("noaa_manifest.json").read_bytes())
    fetch(data["source"], root / "sources/NOAA.csv", data["csv_sha256"], mutable=True)
