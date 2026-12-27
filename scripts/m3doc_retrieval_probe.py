"""Freeze a fresh MMQA-derived sample and audit M3DocRAG page rankings.

No inference, network access, or answer judging is performed by this module.
Retrieval inputs contain questions only; support labels are used by audit only.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SEED = "m3doc-retrieval-probe-20261115-v1"
KS = (4, 8, 16, 30)
UPSTREAM_REVISION = "29e6ac2294d6b87075a1d45b8a8df175b214248a"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read_rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_qids(qids, excluded, count):
    eligible = set(qids) - set(excluded)
    if len(eligible) < count:
        raise ValueError("Insufficient eligible questions")
    return sorted(eligible, key=lambda q: digest(f"{SEED}|{q}".encode()))[:count]


def prepare(args):
    out = Path(args.output)
    if out.exists():
        raise ValueError("Refusing to overwrite an existing frozen run")
    rows = read_rows(args.dev)
    by_id = {r["qid"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate source question IDs")
    # Prior v16 measured every one of these 84 questions, even though only six
    # were manually answered. Conservatively exclude the entire measured set.
    prior = ROOT / "outputs/mmqa-fusion-v16/inventory.json"
    excluded = {r["qid"] for r in json.loads(prior.read_text())}
    exclusion_sources = [{"path": str(prior.relative_to(ROOT)),
                          "sha256": digest(prior.read_bytes()),
                          "matched_qids": sorted(excluded)}]
    # Audit only pre-existing, pre-20261115 development artifacts. The later
    # LANCER experiment's untouched inputs and official gold stay unopened.
    scanned = 0
    token_re = re.compile(rb"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
    dev_ids = set(by_id)
    for folder in sorted((ROOT / "outputs").iterdir()):
        if not folder.is_dir() or "20261115" in folder.name or folder == out:
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or p.suffix not in {".json", ".jsonl", ".txt", ".md"}:
                continue
            data = p.read_bytes()
            scanned += 1
            hits = {m.decode() for m in token_re.findall(data)} & dev_ids
            if hits:
                excluded.update(hits)
                exclusion_sources.append({"path": str(p.relative_to(ROOT)),
                                          "sha256": digest(data), "matched_qids": sorted(hits)})
    ids = select_qids(by_id, excluded, args.count)
    all_doc_ids = sorted({c["doc_id"] for r in rows for c in r["supporting_context"]})
    selected = [by_id[q] for q in ids]
    protocol = {
        "stage": "retrieval_only", "seed": SEED, "sample_size": args.count,
        "upstream_revision": UPSTREAM_REVISION,
        "selection": "SHA256(seed|qid), after conservative prior-qid exclusions; no difficulty or result filtering",
        "candidate_pool": 30, "prefix_budgets": list(KS),
        "corpus": "all dev supporting document IDs, never just sample-support documents",
        "label_granularity": "document ID, not PDF evidence page",
        "metrics": ["macro_support_document_recall", "all_support_documents_recalled",
                    "unique_document_fraction", "doc_level_complete_at_30_but_not_4",
                    "doc_level_feasible_with_4_but_incomplete_at_4"],
        "score_policy": "retrieve once at 30 then truncate; never run ANN separately at each K",
        "incomplete_policy": "fail closed on missing query, fewer than 30 pages, duplicate page or invalid score",
        "evaluation": "only the frozen sample is the denominator; gold never enters query inputs",
        "answer_model_calls": 0,
        "limits": ["Document hits do not establish sufficient evidence pages.",
                   "Document-level headroom does not establish LLM benefit.",
                   "More than four distinct supporting documents is infeasible under the four-page doc-ID proxy.",
                   "Fresh relative to recorded project IDs, not guaranteed model-training unseen."],
    }
    labels = {r["qid"]: sorted({c["doc_id"] for c in r["supporting_context"]}) for r in selected}
    write(out / "protocol.json", protocol)
    write(out / "sample-lock.json", {"qids": ids, "seed": SEED,
          "source_sha256": digest(Path(args.dev).read_bytes()),
          "eligible_count": len(dev_ids - excluded), "excluded_count": len(excluded & dev_ids)})
    write(out / "exclusions.json", {"excluded_qids": sorted(excluded & dev_ids),
          "scanned_legacy_files": scanned, "sources": exclusion_sources,
          "scope": "Conservative ID occurrence audit; old MMDocRAG uses a different benchmark. LANCER untouched pool not read."})
    write(out / "corpus-doc-ids.json", all_doc_ids)
    write(out / "evaluation" / "support-labels.json", labels)
    with (out / "queries.jsonl").open("x") as f:
        for r in selected:
            f.write(json.dumps({"qid": r["qid"], "question": r["question"]}, ensure_ascii=False) + "\n")
    write(out / "sample-profile.json", {
        "support_doc_counts": dict(sorted(Counter(map(len, labels.values())).items())),
        "more_than_four_support_docs": sum(len(x) > 4 for x in labels.values()),
        "modalities": dict(Counter("+".join(sorted(set(r["metadata"]["modalities"]))) for r in selected)),
        "questions": len(selected), "corpus_doc_ids": len(all_doc_ids),
        "sample_support_doc_ids": len({d for ds in labels.values() for d in ds}),
        "retrieval_completed": False,
    })
    write(out / "source-files.json", {"dev": {"path": str(Path(args.dev).resolve()),
          "sha256": digest(Path(args.dev).read_bytes())},
          "script_sha256": digest(Path(__file__).read_bytes())})
    print(json.dumps({"status": "sample_frozen_retrieval_not_run", "questions": len(ids),
                      "excluded": len(excluded & dev_ids), "corpus_documents": len(all_doc_ids)}))


def validate_ranking(ranking, corpus, pool_size=30):
    if not isinstance(ranking, list) or len(ranking) != pool_size:
        raise ValueError(f"Expected exactly {pool_size} frozen pages")
    seen = set()
    previous = math.inf
    for item in ranking:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError("Expected [doc_id, zero_based_page_idx, score]")
        doc, page, score = item
        if not isinstance(doc, str) or doc not in corpus or type(page) is not int or page < 0:
            raise ValueError("Invalid document/page identity")
        if type(score) not in (int, float) or not math.isfinite(score) or score > previous:
            raise ValueError("Scores must be finite and nonincreasing")
        if (doc, page) in seen:
            raise ValueError("Duplicate page in frozen candidate pool")
        seen.add((doc, page))
        previous = score


def evaluate(rankings, labels, corpus, ks=KS):
    if set(labels) - set(rankings):
        raise ValueError("Missing selected query predictions; do not silently change denominator")
    if not labels:
        raise ValueError("Empty evaluation sample")
    records = []
    for qid, support in labels.items():
        gold = set(support)
        if not gold or not gold <= corpus:
            raise ValueError("Invalid support labels")
        pages = rankings[qid]["page_retrieval_results"]
        validate_ranking(pages, corpus, max(ks))
        metrics = {}
        for k in ks:
            docs = {p[0] for p in pages[:k]}
            metrics[str(k)] = {"support_recall": len(gold & docs) / len(gold),
                               "all_support": gold <= docs,
                               "unique_document_fraction": len(docs) / k}
        diversity, seen = [], set()
        for p in pages:
            if p[0] not in seen:
                diversity.append(p)
                seen.add(p[0])
            if len(diversity) == 4:
                break
        div_docs = {p[0] for p in diversity}
        records.append({"qid": qid, "support_doc_count": len(gold), "prefix_metrics": metrics,
                        "diverse4": {"pages_selected": len(diversity),
                                     "support_recall": len(gold & div_docs) / len(gold),
                                     "all_support": gold <= div_docs}})
    n = len(records)
    summary = {"status": "retrieval_audit_completed", "questions": n,
               "ignored_extra_predictions": len(set(rankings) - set(labels)),
               "label_granularity": "document ID only; no evidence-page or answer success claim",
               "by_k": {str(k): {
                   "macro_support_document_recall": sum(r["prefix_metrics"][str(k)]["support_recall"] for r in records) / n,
                   "all_support_documents_recalled": sum(r["prefix_metrics"][str(k)]["all_support"] for r in records),
                   "mean_unique_document_fraction": sum(r["prefix_metrics"][str(k)]["unique_document_fraction"] for r in records) / n,
               } for k in ks},
               "complete_at_30_but_not_4": sum(r["prefix_metrics"]["30"]["all_support"] and not r["prefix_metrics"]["4"]["all_support"] for r in records),
               "doc_proxy_feasible_with_4_but_incomplete_at_4": sum(r["support_doc_count"] <= 4 and r["prefix_metrics"]["30"]["all_support"] and not r["prefix_metrics"]["4"]["all_support"] for r in records),
               "incomplete_at_30": sum(not r["prefix_metrics"]["30"]["all_support"] for r in records),
               "more_than_four_support_docs": sum(r["support_doc_count"] > 4 for r in records),
               "diverse4_all_support": sum(r["diverse4"]["all_support"] for r in records)}
    return summary, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dev", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--count", type=int, default=50)
    p = sub.add_parser("audit")
    p.add_argument("--run", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        root = Path(args.run)
        labels = json.loads((root / "evaluation/support-labels.json").read_text())
        corpus = set(json.loads((root / "corpus-doc-ids.json").read_text()))
        source = Path(args.predictions)
        summary, records = evaluate(json.loads(source.read_text()), labels, corpus)
        summary["predictions_sha256"] = digest(source.read_bytes())
        summary["protocol_sha256"] = digest((root / "protocol.json").read_bytes())
        write(Path(args.output) / "summary.json", summary)
        write(Path(args.output) / "per-query.json", records)
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
