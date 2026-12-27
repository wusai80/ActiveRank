#!/usr/bin/env python3
"""Materialize P0 common text observations and pending image requests; no API."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.data import sha256
from activeprobe.utility_measurement import write_new
from activeprobe.utility_readouts import prepare_readouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "outputs/utility-p0-calibration-v1")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.bundle / "online-examples.json"
    locks = json.loads((args.bundle / "preparation-lock.json").read_text())
    if sha256(source) != locks["online-examples.json"]:
        raise ValueError("online candidate input changed")
    manifest_path = args.assets / "images.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["source_sha256"] != sha256(source):
        raise ValueError("asset manifest belongs to another candidate pool")
    result = prepare_readouts(json.loads(source.read_text()), manifest, ROOT / "data/mmdocrag")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in result.items():
        write_new(args.out / (name + ".json"), value)
    write_new(args.out / "source-manifest.json", {
        "online_examples_sha256": sha256(source), "image_manifest_sha256": sha256(manifest_path),
        "reader_source_sha256": sha256(ROOT / "activeprobe/utility_readouts.py"),
        "legacy_image_prompt_source_sha256": sha256(ROOT / "activeprobe/backend.py"),
        "scope": "shared representation preparation; no initial answers or predictions generated"})
    write_new(args.out / "readout-lock.json", {p.name: sha256(p) for p in sorted(args.out.glob("*.json"))})
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
