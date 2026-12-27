#!/usr/bin/env python3
"""Fetch every image in the P0 online candidate pool, without reading targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.data import image_path, sha256
from activeprobe.utility_measurement import write_new
from scripts.fetch_images import RemoteZip

REVISION = "04b58dbc5c6c4955291124eed411b09114728061"


def fetch(bundle, out):
    locks = json.loads((bundle / "preparation-lock.json").read_text())
    source = bundle / "online-examples.json"
    if sha256(source) != locks["online-examples.json"]:
        raise ValueError("online calibration input changed")
    examples = json.loads(source.read_text())
    paths = sorted({c["img_path"] for e in examples for c in e["candidates"] if c["modality"] == "image"})
    out.mkdir(parents=True, exist_ok=False)
    write_new(out / "required-images.json", {"revision": REVISION, "source_sha256": sha256(source),
                                             "scope": "all calibration candidates; no gold filtering", "paths": paths})
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/MMDocIR/MMDocRAG/tree/{REVISION}", timeout=30) as response:
        archive = next(x for x in json.load(response) if x["path"] == "images.zip")
    url = f"https://huggingface.co/datasets/MMDocIR/MMDocRAG/resolve/{REVISION}/images.zip"

    def worker(group):
        remote = RemoteZip(url, archive["size"], max_bytes=16 * 1024 * 1024)
        files = []
        with zipfile.ZipFile(remote) as zipped:
            for relative in group:
                member = zipped.getinfo(relative)
                if member.file_size > 32 * 1024 * 1024:
                    raise ValueError("oversized image")
                path = image_path(ROOT / "data/mmdocrag", relative)
                cached = path.is_file()
                data = path.read_bytes() if cached else zipped.read(member)
                if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
                    raise ValueError("pinned archive checksum mismatch; existing file not overwritten")
                if not cached:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as stream:
                        stream.write(data)
                files.append({"path": relative, "bytes": len(data), "crc32": member.CRC,
                              "sha256": hashlib.sha256(data).hexdigest(), "cached": cached})
                print(f"{'verified' if cached else 'downloaded'} {relative}", flush=True)
        return files, remote.downloaded

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(worker, [paths[i::4] for i in range(4)]))
    files = sorted([f for rows, _ in results for f in rows], key=lambda f: f["path"])
    manifest = {"revision": REVISION, "archive": archive, "files": files,
                "source_sha256": sha256(source), "fetch_source_sha256": sha256(Path(__file__)),
                "transferred_bytes": sum(n for _, n in results), "new_model_api_calls": 0,
                "scope": "all candidate images; ZIP size and CRC verified, SHA256 recorded"}
    write_new(out / "images.manifest.json", manifest)
    print(json.dumps({"images": len(files), "downloaded": sum(not f["cached"] for f in files),
                      "transferred_bytes": manifest["transferred_bytes"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "outputs/utility-p0-calibration-v1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fetch(args.bundle, args.out)
