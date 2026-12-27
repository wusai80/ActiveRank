#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m unittest discover -s tests -v
python3 -m activeprobe validate tests/fixtures/synthetic.jsonl
python3 -m activeprobe run tests/fixtures/synthetic.jsonl --backend mock --limit 3 --out "${1:-outputs/smoke}"
