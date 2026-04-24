from __future__ import annotations

import sys
from pathlib import Path
from shutil import copyfileobj
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

BASE_URL = "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/main"
FILES = [
    "onnx/model.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
]

TARGET_DIR = Path(__file__).resolve().parent.parent / "src" / "chapek_embedder" / "_model"
TARGET_DIR.mkdir(parents=True, exist_ok=True)


def _download_file(remote_path: str, target_path: Path) -> None:
    url = f"{BASE_URL}/{remote_path}"
    print(f"Downloading {remote_path} -> {target_path.name}")
    try:
        with urlopen(url) as response, target_path.open("wb") as out_file:
            copyfileobj(response, out_file)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP error downloading {remote_path}: {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError(f"URL error downloading {remote_path}: {exc.reason}") from exc


def main() -> int:
    for remote_path in FILES:
        target_name = Path(remote_path).name
        target_path = TARGET_DIR / target_name
        if target_path.exists():
            print(f"Skipping existing {target_name}")
            continue
        _download_file(remote_path, target_path)
    print("Downloaded model files to:", TARGET_DIR)
    print("Build wheel after downloading: python -m pip install -e .")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
