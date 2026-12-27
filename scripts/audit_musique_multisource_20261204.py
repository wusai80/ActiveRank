"""Label-blind corpus/ranking preparation, followed by a separate gold diagnostic.

This is a derived sharded retrieval task, NOT official MuSiQue QA evaluation.
No model API calls or gold question decomposition are used for retrieval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/musique-official-v1/musique_ans_v1.0_dev.jsonl"
OUT = ROOT / "outputs/musique-multisource-feasibility-20261204"
DEPS = Path("/private/tmp/activerank-musique-audit-deps")
sys.path.insert(0, str(DEPS))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def doc_id(title, text):
    return hashlib.sha256(json.dumps([title, text], ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def canonical_title(title):
    return " ".join(unicodedata.normalize("NFKC", title).replace("_", " ").casefold().split())


def shard(title, seed, n):
    return int(hashlib.sha256((seed + ":" + canonical_title(title)).encode()).hexdigest(), 16) % n


def prepare():
    import bm25s
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "task": "MuSiQue-Ans dev shared-context-corpus, hash-sharded retrieval feasibility",
        "data_sha256": sha(DATA), "script_sha256": sha(__file__),
        "sample": "all official dev questions, no outcome-based filtering",
        "corpus": "deduplicated exact (title, paragraph_text) union of all dev contexts",
        "document_id": "SHA256 of compact UTF-8 JSON [title, paragraph_text]",
        "title_normalization": "Unicode NFKC, underscore to space, casefold, whitespace collapse",
        "partition": "int(SHA256(seed + ':' + canonical_title),16) modulo number of sources",
        "source_counts": [2, 3],
        "seeds": [f"ease-musique-shards-v1-{i}" for i in range(3)],
        "primary_seed": "ease-musique-shards-v1-0",
        "retriever": {"package": "bm25s", "version": bm25s.__version__,
                      "implementation_sha256": sha(bm25s.__file__),
                      "method": "lucene", "k1": 1.5, "b": 0.75,
                      "stopwords": "english", "stemming": False,
                      "indexed_fields": ["title", "paragraph_text"],
                      "query": "original question only", "statistics": "independent per source",
                      "tie_break": "ascending document SHA256"},
        "horizon": 800, "budgets": [10, 20, 30, 40],
        "initial_paid_records_per_source": 2,
        "equal_quota": "B//S plus one for first B%S sources in source-ID order",
        "prefix_allocation_envelope": "sum_s max(2, maximum annotated support rank in s) <= B",
        "primary_denominator": "all questions; cross-source subsets reported separately",
        "gold_access": "support labels and decomposition length only in evaluate after ranking lock",
        "claims_excluded": ["EASE performance", "answer accuracy", "natural domain sources",
                            "native official MuSiQue retrieval score", "proof of evidence necessity"],
        "llm_calls": 0,
    }
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        raise RuntimeError("Protocol already exists; refusing to overwrite frozen audit")
    # Freeze choices before inspecting support labels or running retrieval.
    save(protocol_path, protocol)
    docs, questions, context_sizes = {}, [], []
    for line in DATA.open():
        raw = json.loads(line)
        questions.append({"id": raw["id"], "question": raw["question"]})
        context_sizes.append(len(raw["paragraphs"]))
        for p in raw["paragraphs"]:
            # Whitelist public retrieval fields; deliberately discard all labels.
            d = {"title": p["title"], "text": p["paragraph_text"]}
            key = doc_id(d["title"], d["text"])
            if key in docs:
                assert docs[key] == d
            docs[key] = d
    corpus = [{"doc_id": k, **docs[k]} for k in sorted(docs)]
    assert len({q["id"] for q in questions}) == len(questions)
    with (OUT / "public_corpus.jsonl").open("w") as f:
        for d in corpus:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    save(OUT / "public_questions.json", questions)
    partitions, files = [], ["protocol.json", "public_corpus.jsonl", "public_questions.json"]
    for n in protocol["source_counts"]:
        for seed_i, seed in enumerate(protocol["seeds"]):
            a = np.array([shard(d["title"], seed, n) for d in corpus], dtype=np.int8)
            name = f"partition-s{n}-seed{seed_i}.npy"
            np.save(OUT / name, a)
            files.append(name)
            by_title = {}
            for d, s in zip(corpus, a.tolist()):
                title = canonical_title(d["title"])
                assert by_title.setdefault(title, s) == s
            partitions.append({"sources": n, "seed_index": seed_i,
                               "documents_per_source": np.bincount(a, minlength=n).tolist()})
    save(OUT / "preparation.json", {
        "questions": len(questions), "documents": len(corpus),
        "canonical_titles": len({canonical_title(d["title"]) for d in corpus}),
        "original_context_size_min": min(context_sizes),
        "original_context_size_max": max(context_sizes),
        "original_context_size_mean": float(np.mean(context_sizes)),
        "partitions": partitions,
    })
    save(OUT / "preparation-lock.json", {p: sha(OUT / p) for p in files})
    print((OUT / "preparation.json").read_text(), flush=True)


def verify_lock(name):
    lock = json.loads((OUT / name).read_text())
    for file, expected in lock.items():
        assert sha(OUT / file) == expected, file


def rank():
    import bm25s
    verify_lock("preparation-lock.json")
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert sha(__file__) == protocol["script_sha256"]
    corpus = [json.loads(s) for s in (OUT / "public_corpus.jsonl").open()]
    questions = json.loads((OUT / "public_questions.json").read_text())
    tokens = bm25s.tokenize([d["title"] + "\n" + d["text"] for d in corpus],
                           return_ids=False, show_progress=False)
    query_tokens = bm25s.tokenize([q["question"] for q in questions],
                                 return_ids=False, show_progress=False)
    rank_files, timing = [], []
    for n in protocol["source_counts"]:
        for seed_i in range(len(protocol["seeds"])):
            partitions = np.load(OUT / f"partition-s{n}-seed{seed_i}.npy")
            for source in range(n):
                start = time.monotonic()
                ids = np.flatnonzero(partitions == source)
                model = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
                model.index([tokens[i] for i in ids], show_progress=False)
                h = min(protocol["horizon"], len(ids))
                ranks = np.empty((len(questions), h), dtype=np.int32)
                positive = np.empty(len(questions), dtype=np.int32)
                for qi, qtokens in enumerate(query_tokens):
                    scores = model.get_scores(qtokens)
                    # ids are already in ascending hash order; stable ties preserve it.
                    order = np.argsort(-scores, kind="stable")[:h]
                    ranks[qi] = ids[order]
                    positive[qi] = int(np.count_nonzero(scores > 0))
                    assert np.all(scores[order][:-1] >= scores[order][1:])
                name = f"ranks-s{n}-seed{seed_i}-source{source}.npy"
                positive_name = f"positive-s{n}-seed{seed_i}-source{source}.npy"
                np.save(OUT / name, ranks)
                np.save(OUT / positive_name, positive)
                rank_files.extend([name, positive_name])
                item = {"sources": n, "seed_index": seed_i, "source": source,
                        "seconds": round(time.monotonic() - start, 3),
                        "documents": len(ids), "horizon": h}
                timing.append(item)
                print(json.dumps(item), flush=True)
                del model
    save(OUT / "ranking-timing.json", timing)
    # Evaluation cannot begin until all public rankings have been fixed.
    save(OUT / "ranking-lock.json", {p: sha(OUT / p) for p in rank_files})


def evaluate():
    verify_lock("preparation-lock.json")
    verify_lock("ranking-lock.json")
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert sha(DATA) == protocol["data_sha256"]
    assert sha(__file__) == protocol["script_sha256"]
    corpus = [json.loads(s) for s in (OUT / "public_corpus.jsonl").open()]
    questions = json.loads((OUT / "public_questions.json").read_text())
    lookup = {d["doc_id"]: i for i, d in enumerate(corpus)}
    gold, hops = [], []
    for qi, line in enumerate(DATA.open()):
        raw = json.loads(line)
        assert raw["id"] == questions[qi]["id"]
        support = {lookup[doc_id(p["title"], p["paragraph_text"])]
                   for p in raw["paragraphs"] if p["is_supporting"]}
        assert support and raw["answerable"]
        gold.append(support)
        hops.append(len(raw["question_decomposition"]))
    all_rows, summaries = [], []
    for n in protocol["source_counts"]:
        for seed_i in range(len(protocol["seeds"])):
            partitions = np.load(OUT / f"partition-s{n}-seed{seed_i}.npy")
            ranked = [np.load(OUT / f"ranks-s{n}-seed{seed_i}-source{s}.npy") for s in range(n)]
            rows = []
            for qi, supports in enumerate(gold):
                ranks_by_source = [[] for _ in range(n)]
                support_sources = set()
                for s in range(n):
                    source_gold = supports.intersection(np.flatnonzero(partitions == s).tolist())
                    if source_gold:
                        support_sources.add(s)
                    positions = {int(d): rank + 1 for rank, d in enumerate(ranked[s][qi])}
                    ranks_by_source[s] = [positions.get(d) for d in sorted(source_gold)]
                flattened = [r for rs in ranks_by_source for r in rs]
                available = all(r is not None for r in flattened)
                costs = [max([2] + rs) for rs in ranks_by_source] if available else None
                row = {"id": questions[qi]["id"], "sources": n, "seed_index": seed_i,
                       "hops": hops[qi], "support_documents": len(supports),
                       "support_source_count": len(support_sources),
                       "support_ranks_by_source": ranks_by_source,
                       "all_support_in_h800": available,
                       "all_support_in_h200": available and max(flattened) <= 200,
                       "minimum_prefix_quotas": costs,
                       "minimum_total_prefix_cost": sum(costs) if costs else None,
                       "budgets": {}}
                for budget in protocol["budgets"]:
                    quota = [budget // n + int(s < budget % n) for s in range(n)]
                    equal = available and all(c <= k for c, k in zip(costs, quota))
                    envelope = available and sum(costs) <= budget
                    assert not equal or envelope
                    assert sum(quota) == budget and min(quota) >= 2
                    row["budgets"][str(budget)] = {
                        "equal": equal, "prefix_envelope": envelope,
                        "allocation_rescuable": envelope and not equal}
                rows.append(row)
            all_rows.extend(rows)
            subsets = {"all": rows,
                       "cross_source": [r for r in rows if r["support_source_count"] >= 2]}
            if n == 3:
                subsets["three_sources"] = [r for r in rows if r["support_source_count"] == 3]
            stats = {}
            for subset, chosen in subsets.items():
                stats[subset] = {
                    "questions": len(chosen),
                    "all_support_in_h800": sum(r["all_support_in_h800"] for r in chosen),
                    "all_support_in_h200": sum(r["all_support_in_h200"] for r in chosen),
                    "budgets": {str(b): {
                        metric: sum(r["budgets"][str(b)][metric] for r in chosen)
                        for metric in ("equal", "prefix_envelope", "allocation_rescuable")}
                        for b in protocol["budgets"]},
                    "by_hops": {str(h): {
                        "questions": sum(r["hops"] == h for r in chosen),
                        "B30_equal": sum(r["hops"] == h and r["budgets"]["30"]["equal"] for r in chosen),
                        "B30_prefix_envelope": sum(r["hops"] == h and r["budgets"]["30"]["prefix_envelope"] for r in chosen),
                    } for h in sorted(set(hops))},
                }
            summaries.append({"sources": n, "seed_index": seed_i, "subsets": stats})
    with (OUT / "per-query-diagnostics.jsonl").open("w") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")
    result = {"preparation": json.loads((OUT / "preparation.json").read_text()),
              "settings": summaries, "llm_calls": 0,
              "support_mapping_complete": True,
              "warning": "Gold-aware envelope is a diagnostic, not an executable EASE result."}
    save(OUT / "summary.json", result)
    report = ["# MuSiQue multi-source feasibility audit", "",
              "No LLM calls. All 2,417 official MuSiQue-Ans dev questions are retained.", "",
              "This is a derived task: the shared corpus is the deduplicated union of dev contexts, "
              "partitioned by page-title hashes into anonymous libraries. It is not a native "
              "multi-library benchmark, a full-Wikipedia retrieval run, or a MuSiQue QA score.", "",
              "Independent BM25S Lucene rankings use original questions only. Gold support labels "
              "are accessed only after public rankings are frozen. Same-title paragraphs always "
              "stay together. Seed 0 is primary; all seeds are reported.", "",
              "Complete coverage means every annotated supporting paragraph is selected. "
              "It does not establish answer accuracy or rule out alternate evidence. The prefix "
              "envelope is gold-aware, with at least two paid records per source. It measures "
              "possible quota benefit under prefix selection, not EASE or non-prefix selection.", "",
              "| Sources | Seed | Population | N | All in H800 | B10 equal / envelope | B20 | B30 | B40 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for setting in summaries:
        for label, stats in setting["subsets"].items():
            vals = [f'{stats["budgets"][str(b)]["equal"]} / {stats["budgets"][str(b)]["prefix_envelope"]}'
                    for b in protocol["budgets"]]
            report.append(f'| {setting["sources"]} | {setting["seed_index"]} | {label} | '
                          f'{stats["questions"]} | {stats["all_support_in_h800"]} | ' + " | ".join(vals) + " |")
    report += ["", "## Interpretation boundaries", "",
               "- Cross-source labels describe annotated evidence placement, not independently verified necessity.",
               "- Title-hash shards have no natural domain identity. A controller would need query-specific head/cue evidence to estimate useful budgets; semantic source names alone cannot help.",
               "- Prefix-envelope gaps cannot be claimed as realized LLM quota gains. A matched non-prefix selector comparison is needed before any EASE claim.",
               "- This corpus construction supplies every gold paragraph somewhere in the shared corpus, but does not use its label in ranking or partitioning.",
               "- No parameters or seeds were selected based on outcomes; protocol and public inputs were frozen before label evaluation.",
               "", "## Files", "",
               "`protocol.json`, `preparation-lock.json`, and `ranking-lock.json` record fixed choices and hashes. "
               "`per-query-diagnostics.jsonl` contains offline gold diagnostics and must never be used as controller input.",
               "", "Sources: https://github.com/StonyBrookNLP/musique ; https://arxiv.org/abs/2108.00573 ; https://github.com/xhluca/bm25s", ""]
    (OUT / "REPORT.md").write_text("\n".join(report))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "rank", "evaluate"])
    args = parser.parse_args()
    {"prepare": prepare, "rank": rank, "evaluate": evaluate}[args.phase]()
