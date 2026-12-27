#!/usr/bin/env python3
"""Fetch only required official image ZIP members using validated HTTP ranges."""
import argparse
import hashlib
import io
from itertools import islice
import json
from pathlib import Path
import re
import sys
import urllib.request
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from activeprobe.data import image_path, load_dataset, sha256


class RemoteZip(io.RawIOBase):
    def __init__(self, url, size, max_bytes=64 * 1024 * 1024):
        self.url, self.size, self.position = url, size, 0
        self.max_bytes, self.downloaded = max_bytes, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        pos = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if pos < 0 or pos > self.size:
            raise ValueError("invalid seek")
        self.position = pos
        return pos

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if not size:
            return b""
        if self.downloaded + size > self.max_bytes:
            raise ValueError("subset download exceeds configured transfer cap")
        start, end = self.position, self.position + size - 1
        # Unique query avoids a cached redirect that was signed for a different range.
        request = urllib.request.Request(self.url + f"?range={start}-{end}",
                                         headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                raise ValueError("server ignored byte range; refusing full archive download")
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("incomplete range")
        self.position += size
        self.downloaded += size
        return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--root", type=Path, default=Path("data/mmdocrag"))
    parser.add_argument("--revision", help="HF commit; if omitted resolve once and persist in manifest")
    parser.add_argument("--gold-only", action="store_true", help="offline oracle diagnostic images only; never use for selection experiments")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("limit must be positive")
    revision = args.revision
    if revision is None:
        with urllib.request.urlopen("https://huggingface.co/api/datasets/MMDocIR/MMDocRAG", timeout=30) as response:
            revision = json.load(response)["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("invalid dataset revision")
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/MMDocIR/MMDocRAG/tree/{revision}", timeout=30) as response:
        tree = json.load(response)
    archive = next(x for x in tree if x["path"] == "images.zip")
    needed = set()
    for example, target in islice(load_dataset(args.dataset), args.limit):
        needed.update(c.img_path for c in example.candidates if c.modality == "image"
                      and (not args.gold_only or c.quote_id in target.gold_quotes))
    remote = RemoteZip(f"https://huggingface.co/datasets/MMDocIR/MMDocRAG/resolve/{revision}/images.zip", archive["size"])
    files = []
    with zipfile.ZipFile(remote) as zipped:
        for relative in sorted(needed):
            path = image_path(args.root, relative)
            member = zipped.getinfo(relative)
            if member.file_size > 32 * 1024 * 1024:
                raise ValueError("image too large")
            data = path.read_bytes() if path.is_file() else b""
            cached = len(data) == member.file_size and zlib.crc32(data) == member.CRC
            # Cached bytes must match the pinned ZIP's size and CRC.
            if not cached:
                data = zipped.read(member)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            files.append({"path": relative, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "cached": cached})
            print(f"{'verified cache' if cached else 'downloaded'} {len(files)}/{len(needed)} images", flush=True)
    manifest = {"dataset": "MMDocIR/MMDocRAG", "revision": revision,
                "archive": archive, "transferred_bytes": remote.downloaded, "files": files,
                "source_jsonl_sha256": sha256(args.dataset), "gold_only_diagnostic": args.gold_only}
    args.root.mkdir(parents=True, exist_ok=True)
    suffix = f"-gold-{sha256(args.dataset)[:12]}" if args.gold_only else ""
    (args.root / f"images-first-{args.limit}{suffix}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done: {len(files)} images, {remote.downloaded / 1024 / 1024:.2f} MiB transferred")


if __name__ == "__main__":
    main()
