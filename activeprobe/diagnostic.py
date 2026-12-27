"""Explicit offline oracle diagnostic. Never registered as a selector method."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
from .backend import APIBackend, MockBackend, ModelError
from .budget import BudgetExceeded, Ledger
from .config import load_credentials
from .data import parse_record, sha256
from .selector import EvidenceStore, render_answer

KIND = "gold_evidence_reader_diagnostic"


def modality_group(example, target):
    modalities = {c.modality for c in example.candidates if c.quote_id in target.gold_quotes}
    return "cross_modal" if len(modalities) == 2 else "image_only" if modalities == {"image"} else "text_only"


def prepare_sample(dataset, out, size=6, seed=42, exclude=(0,), max_gold=5):
    """Deterministic, balanced by gold modalities; source rows are copied unchanged."""
    if size < 1 or max_gold < 1 or "evaluation" in Path(dataset).name.lower():
        raise ValueError("positive size/max_gold and a development file are required")
    if out.exists() and any(out.iterdir()):
        raise ValueError("sample directory must be empty")
    buckets = {k: [] for k in ("cross_modal", "image_only", "text_only")}
    invalid, excluded, seen = [], [], set()
    with Path(dataset).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                raw = json.loads(line)
                example, target = parse_record(raw)
                if example.q_id in seen:
                    raise ValueError("duplicate question ID")
                seen.add(example.q_id)
            except (ValueError, KeyError, TypeError) as exc:
                invalid.append({"line": line_no, "error": str(exc)})
                continue
            if example.q_id in exclude or not 1 <= len(target.gold_quotes) <= max_gold:
                excluded.append(example.q_id)
                continue
            buckets[modality_group(example, target)].append((example, target, line))
    available = {k: len(v) for k, v in buckets.items()}
    if sum(available.values()) < size:
        raise ValueError("not enough eligible questions")
    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    chosen = []
    while len(chosen) < size:
        for group, bucket in buckets.items():
            if bucket and len(chosen) < size:
                chosen.append((group, *bucket.pop()))
    out.mkdir(parents=True, exist_ok=True)
    sample = out / "sample.jsonl"
    # Keep each official row exactly, including answers, for OFFLINE review only.
    sample.write_text("".join(line if line.endswith("\n") else line + "\n" for _, _, _, line in chosen))
    manifest = {"kind": KIND, "not_a_selector_benchmark": True,
                "source_dataset": str(dataset), "source_dataset_sha256": sha256(dataset),
                "sample_sha256": sha256(sample), "seed": seed, "max_gold": max_gold,
                "excluded_q_ids": sorted(exclude), "ineligible_q_ids": excluded,
                "invalid_source_records": invalid, "eligible_by_group": available,
                "sampling": "round-robin across shuffled gold-modality strata; diagnostic only, not representative",
                "items": [{"q_id": e.q_id, "group": g, "gold_count": len(t.gold_quotes)} for g, e, t, _ in chosen]}
    (out / "sample.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run_gold_diagnostic(example, target, backend, image_root):
    if target.q_id != example.q_id or not target.gold_quotes:
        raise ValueError("diagnostic requires matching nonempty gold evidence")
    ids = [c.quote_id for c in example.candidates if c.quote_id in target.gold_quotes]
    if set(ids) != set(target.gold_quotes):
        raise ValueError("gold ID outside pool")
    started = time.perf_counter()
    store = EvidenceStore(example, Path(image_root), backend, len(ids))
    status, error, answer, citations = "ok", None, "", []
    try:
        store.open(ids)
        response = backend.call("answer", {"question": example.question, "observations": store.observations})
        answer, citations = render_answer(response, ids)
    except (BudgetExceeded, ModelError, OSError) as exc:
        status = "budget_exhausted" if isinstance(exc, BudgetExceeded) else "error"
        error = str(exc)
    return {"kind": KIND, "not_a_selector_benchmark": True, "q_id": example.q_id,
            "group": modality_group(example, target), "backend": backend.name,
            "status": status, "error": error, "opened_ids": store.opened_ids,
            "answer": answer, "citations": citations, "observations": store.observations,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "cost_usd_upper": backend.ledger.spent_usd_upper, "trace": backend.ledger.events,
            "quality_assessment": "unreviewed; no accuracy or evidence-selection F1 is assigned"}


def execute_sample(sample_dir, config_path, out, image_root, backend_name="api", prompt=False,
                   max_run_usd=.20, per_question_usd=.10):
    sample = sample_dir / "sample.jsonl"
    definition = json.loads((sample_dir / "sample.manifest.json").read_text())
    if definition.get("kind") != KIND or sha256(sample) != definition["sample_sha256"]:
        raise ValueError("diagnostic sample missing or modified")
    pairs = [parse_record(json.loads(line)) for line in sample.read_text().splitlines()]
    if [e.q_id for e, _ in pairs] != [x["q_id"] for x in definition["items"]]:
        raise ValueError("sample IDs do not match preregistration")
    if out.exists() and any(out.iterdir()):
        raise ValueError("output directory must be empty")
    total = Ledger(max_run_usd)
    Ledger(per_question_usd)
    config = json.loads(config_path.read_text()) if backend_name == "api" else None
    roles = ("reader", "answer")
    keys = load_credentials(config, prompt, roles) if config else None
    if config:
        APIBackend(config, keys, Ledger(per_question_usd), required_roles=roles)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    source_hash = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"kind": KIND, "created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
                "config_sha256": config_hash, "source_sha256": source_hash, "sample": definition,
                "sample_manifest_sha256": sha256(sample_dir / "sample.manifest.json"),
                "max_run_usd": max_run_usd, "per_question_usd": per_question_usd,
                "disabled_stages": ["plan", "find", "select", "update"],
                "warning": "gold input diagnostic; do not mix with selector or answer benchmark results"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results, review, abort = [], [], False
    with (out / "diagnostic.jsonl").open("w") as stream:
        for example, target in pairs:
            remaining = max_run_usd - total.spent_usd_upper
            if remaining <= 0:
                abort = True
                break
            ledger = Ledger(min(per_question_usd, remaining))
            backend = APIBackend(config, keys, ledger, required_roles=roles) if config else MockBackend(ledger)
            result = run_gold_diagnostic(example, target, backend, image_root)
            result.update(config_sha256=config_hash, sample_sha256=definition["sample_sha256"], source_sha256=source_hash)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            total.record({"cost_usd_upper": result["cost_usd_upper"]})
            results.append(result)
            # Reference answer enters ONLY this offline review artifact, after inference.
            review.append({"q_id": example.q_id, "group": result["group"], "question": example.question,
                           "reference_answer": target.answer_short, "model_answer": result["answer"],
                           "gold_quotes": list(target.gold_quotes), "observations": result["observations"],
                           "verdict": "unreviewed", "notes": ""})
            print(f"oracle q={example.q_id} {result['group']}: {result['status']}; ceiling=${result['cost_usd_upper']:.6f}", flush=True)
            if result["status"] != "ok":
                abort = True
                break
    (out / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n")
    summary = {"kind": KIND, "aborted": abort, "n": len(results), "n_ok": sum(r["status"] == "ok" for r in results),
               "groups": dict(Counter(r["group"] for r in results)), "total_cost_usd_upper": total.spent_usd_upper,
               "quality_status": "unreviewed", "note": "execution success is not answer accuracy"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="OFFLINE gold-evidence reader diagnostic; not a selector")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("dataset", type=Path)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--size", type=int, default=6)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--exclude-qids", nargs="*", type=int, default=[0])
    run = commands.add_parser("run")
    run.add_argument("sample_dir", type=Path)
    run.add_argument("--config", type=Path, default=Path("configs/deepseek-flash.json"))
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--image-root", type=Path, default=Path("data/mmdocrag"))
    run.add_argument("--backend", choices=("api", "mock"), default="api")
    run.add_argument("--key-prompt", action="store_true")
    run.add_argument("--max-run-usd", type=float, default=.20)
    run.add_argument("--max-usd-per-question", type=float, default=.10)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_sample(args.dataset, args.out, args.size, args.seed, args.exclude_qids)
        print(json.dumps(result["items"], indent=2))
    else:
        result = execute_sample(args.sample_dir, args.config, args.out, args.image_root, args.backend,
                                args.key_prompt, args.max_run_usd, args.max_usd_per_question)
        if result["aborted"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
