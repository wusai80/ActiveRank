#!/usr/bin/env bash
# Run only after pilot rendering/encoding validation. No gold is present here.
set -euo pipefail
TASK_ROOT="${1:?Pass the isolated remote task directory}"
cd "$TASK_ROOT"
exec 9>pipeline.lock
flock -n 9 || { echo 'Another pipeline owns this task directory'; exit 2; }
export CUDA_VISIBLE_DEVICES=0
export USE_FLAX=0 USE_TF=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$TASK_ROOT/hf-cache"
export PATH="$TASK_ROOT/render-env/bin:$PATH"
export LD_LIBRARY_PATH="$TASK_ROOT/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
TASK_PYTHON="$TASK_ROOT/.venv/bin/python"
trap 'printf "{\"status\":\"failed\",\"exit_code\":%s}\n" "$?" > pipeline-failure.json' ERR
test -f encoding-pilot-summary.json
test -f scorer-smoke.json
# A completed corpus needs no further hub requests. The model verification
# receipt was produced only after checking every required official file hash.
if "$TASK_PYTHON" -c 'import json,sys; from pathlib import Path; r=Path(sys.argv[1]); ds=json.loads((r/"inputs/corpus-doc-ids.json").read_text()); complete=(r/"model-asset-verification.json").exists() and all((r/"assets/dataset/pdfs_dev"/(d+".pdf")).is_file() for d in ds); sys.exit(0 if complete else 1)' "$TASK_ROOT"; then
    printf '{"status":"reusing_verified_models_and_complete_pdf_download"}\n' > full-assets.log
else
    "$TASK_PYTHON" -u scripts/m3doc_download_assets.py \
        --root "$TASK_ROOT/assets" --corpus inputs/corpus-doc-ids.json \
        > full-assets.log 2>&1
fi
"$TASK_PYTHON" -u scripts/m3doc_encode_corpus.py --root "$TASK_ROOT" \
    > encoding-full.log 2>&1
"$TASK_PYTHON" -u scripts/run_m3doc_retrieval_probe.py \
    --run inputs --embeddings embeddings --backbone assets/backbone \
    --adapter assets/adapter --upstream-colpali upstream/colpali.py \
    --device cuda --output retrieval-results > retrieval.log 2>&1
printf '{"status":"retrieval_completed_awaiting_local_evaluation","answer_calls":0}\n' > pipeline-complete.json
