"""Encode complete PDFs with the fixed upstream renderer and ColPali implementation.

No question, answer, or support label is read. A document can be resumed only
when its receipt binds the PDF, encoder configuration and safetensors bytes.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--max-docs", type=int)
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()
    root = Path(args.root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PATH"] = str(root / "render-env/bin") + os.pathsep + os.environ["PATH"]
    import torch
    from safetensors.torch import save_file
    from safetensors import safe_open
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    free, total = torch.cuda.mem_get_info()
    if free < 19 * 1024**3:
        raise ValueError("Selected GPU no longer has 19 GiB free; do not disrupt other jobs")
    doc_ids = json.loads((root / "inputs/corpus-doc-ids.json").read_text())
    doc_ids = sorted(doc_ids)[:args.max_docs] if args.max_docs else sorted(doc_ids)
    config = {
        "colpali_sha256": sha(root / "upstream/colpali.py"),
        "pdf_renderer_sha256": sha(root / "upstream/pdfs.py"),
        "backbone_revision": "30ab955d073de4a91dc5a288e8c97226647e3e5a",
        "adapter_revision": "6e6cf48566f6fbb8eb429a4bf90f39006d703317",
        "pdf_mirror_revision": "61639bd223e0e73f0e057df72504eccd61d00814",
        "dpi": 144, "dtype": "bfloat16", "batch_size": args.batch_size,
        "autocast": "cuda_bfloat16; equivalent to upstream Accelerate mixed precision",
    }
    expected = json.loads((root / "inputs/upstream-lock.json").read_text())["colpali_sha256"]
    if config["colpali_sha256"] != expected:
        raise ValueError("Wrong upstream encoder revision")
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    emb_dir = root / "embeddings"
    receipt_dir = root / "encoding-receipts"
    emb_dir.mkdir(exist_ok=True)
    receipt_dir.mkdir(exist_ok=True)
    upstream = load_module("frozen_colpali", root / "upstream/colpali.py")
    renderer = load_module("frozen_renderer", root / "upstream/pdfs.py")
    start = time.perf_counter()
    retriever = upstream.ColPaliRetrievalModel(str(root / "assets/backbone"),
                                              str(root / "assets/adapter"), dtype=torch.bfloat16)
    retriever.model.to("cuda:0")
    print(json.dumps({"event": "model_loaded", "seconds": time.perf_counter() - start,
                      "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
                      "configuration": config, "config_sha256": config_hash}), flush=True)
    elapsed_start = time.perf_counter()
    new_pages = new_docs = skipped = 0
    for i, doc in enumerate(doc_ids):
        pdf = root / "assets/dataset/pdfs_dev" / f"{doc}.pdf"
        output = emb_dir / f"{doc}.safetensors"
        receipt_path = receipt_dir / f"{doc}.json"
        pdf_hash = sha(pdf)
        if output.exists() or receipt_path.exists():
            if not (output.exists() and receipt_path.exists()):
                raise ValueError(f"Incomplete previous document artifact: {doc}")
            receipt = json.loads(receipt_path.read_text())
            if (receipt["pdf_sha256"] != pdf_hash or receipt["config_sha256"] != config_hash
                    or receipt["embedding_sha256"] != sha(output)):
                raise ValueError(f"Resume provenance mismatch: {doc}")
            with safe_open(output, framework="pt", device="cpu") as f:
                if list(f.get_slice("embeddings").get_shape()) != receipt["embedding_shape"]:
                    raise ValueError("Resume tensor shape mismatch")
            skipped += 1
            continue
        start = time.perf_counter()
        images = renderer.get_images_from_pdf(pdf)
        render_seconds = time.perf_counter() - start
        if not images:
            raise ValueError(f"PDF has no pages: {doc}")
        if i == 0:
            # A public non-query-selected rendering for visual integrity QA.
            images[0].save(root / "render-preview.png")
        start = time.perf_counter()
        # The upstream example uses Accelerator(mixed_precision='bf16'). Its
        # model wrapper casts float32 processor pixels for bf16 convolutions.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            vectors = retriever.encode_images(images, batch_size=args.batch_size, to_cpu=True)
        encoded = torch.stack(vectors).contiguous()
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - start
        if encoded.shape[0] != len(images) or encoded.shape[-1] != 128 or not torch.isfinite(encoded).all():
            raise ValueError(f"Invalid page encoding: {doc}")
        temp = output.with_suffix(".partial")
        save_file({"embeddings": encoded}, str(temp))
        os.replace(temp, output)
        receipt = {"doc_id": doc, "pdf_sha256": pdf_hash,
                   "embedding_sha256": sha(output), "embedding_shape": list(encoded.shape),
                   "pages": len(images), "config_sha256": config_hash,
                   "render_seconds": render_seconds, "encode_seconds": encode_seconds,
                   "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()}
        with receipt_path.open("x") as f:
            json.dump(receipt, f, indent=2)
        new_docs += 1
        new_pages += len(images)
        for image in images:
            image.close()
        del images, vectors, encoded
        print(json.dumps({"event": "document_encoded", "position": i + 1, "target_documents": len(doc_ids),
                          **receipt}), flush=True)
    summary = {"status": "pilot_completed" if args.max_docs else "full_corpus_completed",
               "new_documents": new_docs, "new_pages": new_pages, "resumed_documents": skipped,
               "elapsed_seconds": time.perf_counter() - elapsed_start,
               "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
               "config_sha256": config_hash}
    name = "encoding-pilot-summary.json" if args.max_docs else "encoding-full-summary.json"
    with (root / name).open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
