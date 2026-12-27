import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
from .backend import APIBackend, MockBackend
from .budget import Ledger
from .config import load_credentials
from .data import load_dataset, parse_record, sha256
from .eval import score, summarize
from .selector import METHODS, run
from .index import CheapIndex


def main():
    parser = argparse.ArgumentParser(description="ActiveProbe: bounded evidence inspection")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("dataset", type=Path)
    validate.add_argument("--report", type=Path)
    execute = commands.add_parser("run")
    execute.add_argument("dataset", type=Path)
    execute.add_argument("--backend", choices=("mock", "api"), default="mock")
    execute.add_argument("--config", type=Path, default=Path("configs/deepseek-flash.json"))
    execute.add_argument("--key-prompt", action="store_true", help="read a key without echo; never persist it")
    execute.add_argument("--image-root", type=Path, default=Path("data/mmdocrag"))
    execute.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    execute.add_argument("--budgets", nargs="+", type=int, choices=(2, 3, 5), default=[2, 3, 5])
    execute.add_argument("--limit", type=int, default=3)
    execute.add_argument("--seed", type=int, default=42)
    index_options = execute.add_mutually_exclusive_group()
    index_options.add_argument("--index-mode", choices=CheapIndex.MODES, default="lexical")
    index_options.add_argument("--index-modes", nargs="+", choices=CheapIndex.MODES,
                               help="paired index variants, randomized with methods for each question")
    execute.add_argument("--max-usd-per-question", type=float, default=.10)
    execute.add_argument("--max-run-usd", type=float, default=.50)
    execute.add_argument("--allow-early-stop", action="store_true")
    execute.add_argument("--out", type=Path, default=Path("outputs/smoke"))
    args = parser.parse_args()
    if args.command == "validate":
        count, pools, images, empty_texts, issues, seen = 0, Counter(), 0, 0, [], set()
        with args.dataset.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                count += 1
                try:
                    raw = json.loads(line)
                    quotes = raw["text_quotes"] + raw["img_quotes"]
                    pools[len(quotes)] += 1
                    images += len(raw["img_quotes"])
                    empty_texts += sum(not q["text"].strip() for q in raw["text_quotes"])
                    example, _ = parse_record(raw)
                    if example.q_id in seen:
                        raise ValueError("duplicate question ID")
                    seen.add(example.q_id)
                except (ValueError, KeyError, TypeError) as exc:
                    issues.append({"line": line_no, "error": str(exc)})
        report = {"records": count, "candidate_counts": dict(sorted(pools.items())),
                  "image_candidates": images, "empty_text_candidates": empty_texts, "sha256": sha256(args.dataset),
                  "valid_records": count - len(issues), "issues": issues,
                  "strict_validation": "failed" if issues else "passed"}
        rendered = json.dumps(report, indent=2) + "\n"
        print(rendered, end="")
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(rendered)
        if issues:
            raise SystemExit(1)
        return
    if args.limit <= 0 or not args.methods or len(args.methods) != len(set(args.methods)) or len(args.budgets) != len(set(args.budgets)):
        parser.error("limit must be positive; methods and budgets must be unique")
    index_modes = args.index_modes or [args.index_mode]
    if len(index_modes) != len(set(index_modes)):
        parser.error("index modes must be unique")
    # Final split must not accidentally enter a development run.
    if "evaluation" in args.dataset.name.lower():
        parser.error("evaluation split is locked in this development runner")
    run_ledger = Ledger(args.max_run_usd)
    Ledger(args.max_usd_per_question)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("output directory must be empty (no silent overwrite or mixed runs)")
    config, key = None, None
    if args.backend == "api":
        config = json.loads(args.config.read_text())
        key = load_credentials(config, args.key_prompt)
        APIBackend(config, key, Ledger(args.max_usd_per_question))
    pairs = []
    for pair in load_dataset(args.dataset):
        pairs.append(pair)
        if len(pairs) == args.limit:
            break
    if not pairs:
        parser.error("empty dataset")
    if args.backend == "mock" and any(c.modality == "image" for e, _ in pairs for c in e.candidates):
        parser.error("mock requires a text-only synthetic fixture; it cannot evaluate visual evidence")
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    source_hash = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()
    data_hash = sha256(args.dataset)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
                "platform": platform.platform(), "backend": args.backend, "config": config,
                "config_sha256": config_hash, "source_sha256": source_hash, "dataset_sha256": data_hash,
                "dataset": str(args.dataset), "q_ids": [e.q_id for e, _ in pairs],
                "seed": args.seed, "methods": args.methods, "budgets": args.budgets,
                "index_modes": index_modes,
                "max_usd_per_question": args.max_usd_per_question, "max_run_usd": args.max_run_usd,
                "matched_open_count": not args.allow_early_stop,
                "warning": "mock plumbing only" if args.backend == "mock" else "pilot; not a research conclusion"}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    rows = []
    rng = random.Random(args.seed)
    abort = False
    with (args.out / "trace.jsonl").open("w", encoding="utf-8") as stream:
        for example, target in pairs:
            arms = [(mode, method, k) for k in args.budgets for method in args.methods for mode in index_modes]
            rng.shuffle(arms)  # reduce systematic cache/time-of-day ordering bias
            for mode, method, k in arms:
                remaining = args.max_run_usd - run_ledger.spent_usd_upper
                if remaining <= 0:
                    abort = True
                    break
                ledger = Ledger(min(args.max_usd_per_question, remaining))
                backend = MockBackend(ledger) if args.backend == "mock" else APIBackend(config, key, ledger)
                result = run(example, backend, method, k, args.image_root, args.seed,
                             exact_count=not args.allow_early_stop, index_mode=mode)
                result.update(dataset_sha256=data_hash, config_sha256=config_hash, source_sha256=source_hash)
                result["metrics"] = score(result, target)  # evaluation labels enter only after the run
                run_ledger.record({"cost_usd_upper": result["cost_usd_upper"]})
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(result)
                print(f"q={example.q_id} {mode}/{method} K={k}: {result['status']}, opened={len(result['opened_ids'])}, cost ceiling=${result['cost_usd_upper']:.6f}", flush=True)
                if result["status"] != "ok":
                    abort = True  # do not repeat failing/unknown-billed requests
                    break
            if abort:
                break
    summary = {"backend": args.backend, "warning": manifest["warning"], "aborted": abort,
               "total_cost_usd_upper": run_ledger.spent_usd_upper, "groups": summarize(rows)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / "official_responses.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps({"q_id": row["q_id"], "method": row["method"], "open_budget": row["open_budget"],
                                    "index_mode": row["index_mode"],
                                    "response": row["answer"],
                                    "in_tok": sum(e.get("input_tokens", 0) for e in row["trace"]),
                                    "out_tok": sum(e.get("output_tokens", 0) for e in row["trace"])}) + "\n")
    if abort:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
