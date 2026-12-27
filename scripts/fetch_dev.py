#!/usr/bin/env python3
"""Fetch the pinned official development annotations without altering them."""
import hashlib
from pathlib import Path
import urllib.request

REVISION = "2fd7505c6a576376b4a92aafaff6d87494765bb7"
EXPECTED_SHA256 = "d7793bfef610c026890b20bcf71f91ce3131eb932f3c93c6625c69c1a1987325"
DESTINATION = Path(__file__).resolve().parents[1] / "data/mmdocrag/dev_20.jsonl"


def main():
    if DESTINATION.exists() and hashlib.sha256(DESTINATION.read_bytes()).hexdigest() == EXPECTED_SHA256:
        print("Pinned development dataset already verified.")
        return
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    temporary = DESTINATION.with_suffix(".download")
    digest = hashlib.sha256()
    url = f"https://raw.githubusercontent.com/MMDocRAG/MMDocRAG/{REVISION}/dataset/dev_20.jsonl"
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                digest.update(block)
                stream.write(block)
        if digest.hexdigest() != EXPECTED_SHA256:
            raise ValueError("download checksum mismatch")
        temporary.replace(DESTINATION)
    finally:
        temporary.unlink(missing_ok=True)
    print("Downloaded and verified official dev_20.jsonl.")


if __name__ == "__main__":
    main()
