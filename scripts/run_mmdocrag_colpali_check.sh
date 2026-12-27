#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ws/ActiveRank-mmdocrag-check-20261129
PYTHON=/home/ws/ActiveRank-m3doc-20261116/.venv/bin/python
"$PYTHON" -u "$ROOT/mmdocrag_remote_prepare.py"
export CUDA_VISIBLE_DEVICES=0 USE_FLAX=0 USE_TF=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export LD_LIBRARY_PATH=/home/ws/ActiveRank-m3doc-20261116/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib
exec "$PYTHON" -u "$ROOT/mmdocrag_colpali_remote.py"
