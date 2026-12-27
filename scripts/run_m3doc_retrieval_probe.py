"""Run frozen questions against a complete existing M3DocRAG embedding cache.

Uses the pinned upstream ColPali encoder and MaxSim scorer. Streams documents
instead of constructing the upstream all-token float32 FAISS copy in RAM.
This is exact MaxSim, not a reproduction of the paper's approximate index.
No gold, reference answer, VQA model, or network request is needed.
"""
import argparse
import hashlib
import heapq
import importlib.util
import json
import math
import os
from pathlib import Path
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--upstream-colpali", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    run = Path(args.run)
    lock = json.loads((run / "sample-lock.json").read_text())
    queries = [json.loads(s) for s in (run / "queries.jsonl").read_text().splitlines()]
    if [q["qid"] for q in queries] != lock["qids"]:
        raise ValueError("Questions do not match the frozen sample")
    if any(set(q) != {"qid", "question"} for q in queries):
        raise ValueError("Queries must not include labels or answers")
    corpus = json.loads((run / "corpus-doc-ids.json").read_text())
    paths = {doc: Path(args.embeddings) / f"{doc}.safetensors" for doc in corpus}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    for s in (args.backbone, args.adapter, args.upstream_colpali):
        if not Path(s).exists():
            missing.append(s)
    if missing:
        print(json.dumps({"status": "missing_execution_inputs", "missing_count": len(missing),
                          "first_missing": missing[:5], "rankings_produced": False}))
        raise SystemExit(2)
    upstream_hash = sha(args.upstream_colpali)
    expected = json.loads((run / "upstream-lock.json").read_text())["colpali_sha256"]
    if upstream_hash != expected:
        raise ValueError("Upstream encoder/scorer is not the audited version")
    if args.check_only:
        print(json.dumps({"status": "files_present_runtime_not_tested", "documents": len(corpus),
                          "questions": len(queries)}))
        return
    out = Path(args.output)
    if out.exists():
        raise ValueError("Refusing to overwrite an existing run")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from safetensors import safe_open
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Metal unavailable in this process")
    spec = importlib.util.spec_from_file_location("frozen_m3doc_colpali", args.upstream_colpali)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    start = time.perf_counter()
    retriever = upstream.ColPaliRetrievalModel(args.backbone, args.adapter, dtype=dtype)
    retriever.model.to(args.device)
    embeddings = retriever.encode_queries([q["question"] for q in queries],
                                         batch_size=1, to_cpu=True)
    query_seconds = time.perf_counter() - start
    heaps = [[] for _ in queries]
    receipts = []
    start = time.perf_counter()
    for i, (doc, path) in enumerate(sorted(paths.items())):
        with safe_open(path, framework="pt", device="cpu") as f:
            pages = f.get_tensor("embeddings")
        if pages.ndim != 3 or not pages.shape[0] or pages.shape[-1] != 128:
            raise ValueError(f"Invalid embedding shape: {doc}")
        scores = retriever.retrieve(doc_embeds=pages, query_embeds=embeddings,
                                    return_top_1=False, to_cpu=True).float().cpu()
        if tuple(scores.shape) != (len(queries), pages.shape[0]):
            raise ValueError("Scorer returned an unexpected shape")
        for qi, row in enumerate(scores.tolist()):
            for pi, score in enumerate(row):
                if not math.isfinite(score):
                    raise ValueError("Nonfinite MaxSim score")
                # Equal-score ties deterministically prefer lexically larger
                # doc IDs/page indices. The same frozen order serves all K.
                item = (score, doc, pi)
                if len(heaps[qi]) < 30:
                    heapq.heappush(heaps[qi], item)
                elif item > heaps[qi][0]:
                    heapq.heapreplace(heaps[qi], item)
        receipts.append({"doc_id": doc, "sha256": sha(path), "pages": pages.shape[0]})
        if (i + 1) % 100 == 0:
            print(json.dumps({"documents_scored": i + 1, "total_documents": len(corpus)}), flush=True)
    predictions = {q["qid"]: {"page_retrieval_results": [
        [doc, page, score] for score, doc, page in sorted(heap, reverse=True)]}
        for q, heap in zip(queries, heaps)}
    if any(len(x["page_retrieval_results"]) != 30 for x in predictions.values()):
        raise ValueError("Incomplete candidate pools")
    out.mkdir(parents=True)
    files = {"predictions.json": predictions, "embedding-receipts.json": receipts,
             "execution.json": {"status": "completed", "retrieval": "upstream exact MaxSim; streamed documents; not FAISS",
                 "upstream_sha256": upstream_hash, "queries_sha256": sha(run / "queries.jsonl"),
                 "device": args.device, "torch_version": torch.__version__,
                 "query_encoding_seconds": query_seconds, "scoring_seconds": time.perf_counter() - start,
                 "documents": len(corpus), "pages": sum(r["pages"] for r in receipts),
                 "questions": len(queries), "answer_model_calls": 0}}
    for name, value in files.items():
        with (out / name).open("x") as f:
            json.dump(value, f, indent=2)
            f.write("\n")
    print(json.dumps(files["execution.json"]))


if __name__ == "__main__":
    main()
