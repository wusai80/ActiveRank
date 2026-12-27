"""Fetch only public, pinned M3Doc PDF and ColPali assets into a task directory."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--endpoint", default="https://hf-mirror.com")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "180"
    from huggingface_hub import snapshot_download
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    docs = sorted(json.loads(Path(args.corpus).read_text()))
    jobs = [
        ("backbone", "vidore/colpaligemma-3b-pt-448-base", "model", "30ab955d073de4a91dc5a288e8c97226647e3e5a",
         ["*.json", "*.model", "*.safetensors"]),
        ("adapter", "vidore/colpali-v1.2", "model", "6e6cf48566f6fbb8eb429a4bf90f39006d703317",
         ["*.json", "*.model", "adapter_model.safetensors"]),
        ("dataset", "ad6398/m3docvqa", "dataset", "61639bd223e0e73f0e057df72504eccd61d00814",
         [f"pdfs_dev/{d}.pdf" for d in (docs[:3] if args.pilot else docs)]),
    ]
    for name, repo, kind, revision, patterns in jobs:
        start = time.perf_counter()
        print(json.dumps({"event": "download_start", "asset": name, "revision": revision}), flush=True)
        snapshot_download(repo_id=repo, repo_type=kind, revision=revision,
                          local_dir=root / name, allow_patterns=patterns,
                          ignore_patterns=["checkpoint-*/*", "1_Dense/*"], max_workers=4, token=False)
        print(json.dumps({"event": "download_complete", "asset": name,
                          "elapsed_seconds": time.perf_counter() - start}), flush=True)
    needed = docs[:3] if args.pilot else docs
    missing = [d for d in needed if not (root / "dataset/pdfs_dev" / f"{d}.pdf").is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} requested PDFs")
    print(json.dumps({"event": "assets_ready", "pdfs": len(needed), "pilot_only": args.pilot}), flush=True)


if __name__ == "__main__":
    main()
