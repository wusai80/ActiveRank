# ActiveRank

ActiveRank contains the research implementation of **EASE (Evidence-guided Allocation and Selection)** and the earlier ActiveProbe experiments. EASE constructs a bounded context from independently ranked sources. A small initial observation guides evidence requirements and source quotas. The local selector can defer candidates and use later matches without reading every record with a language model.

## Quick start

Use Python 3.10 or newer. From the repository root, the following smoke test uses a synthetic fixture and a mock backend. It does not require credentials, a GPU, or benchmark downloads.

```bash
python3 -m activeprobe validate tests/fixtures/synthetic.jsonl
python3 -m activeprobe run tests/fixtures/synthetic.jsonl --backend mock --limit 3 --out outputs/smoke
```

The mock example exercises the ActiveProbe pipeline. Use a fresh output path for each run. For offline tests of selection and budget accounting, install pytest and run the following command.

```bash
python3 -m pytest -q tests/test_cheap_queue_metadata.py tests/test_metadata_jump_probe.py tests/test_fif_b30_budget.py
```

## EASE implementation

| Component | Code |
| --- | --- |
| Metadata preview and source cues | [cheap_queue_metadata.py](activeprobe/cheap_queue_metadata.py) |
| Requirement-conditioned source allocation | [need_conditioned_online.py](activeprobe/need_conditioned_online.py) |
| Initial non-prefix selection | [metadata_jump_probe.py](activeprobe/metadata_jump_probe.py) |
| Checkpoint and feedback controls | [aggregate_comparison.py](activeprobe/aggregate_comparison.py) |
| Streaming selection, screening and deferred fallback | [streaming_skip_probe.py](activeprobe/streaming_skip_probe.py) |
| Frozen continuation adapter | [ease_h800_adapter.py](scripts/ease_h800_adapter.py) |
| Evaluation pipeline | [runner](scripts/run_ease_independent100.py), [evaluation](scripts/evaluate_ease_independent100.py) |
| FiF comparison | [budget adapter](scripts/fif_b30_adapter.py), [usage audit](scripts/audit_fif100_llm.py) |

The MMQA configuration uses two ranked sources, text and images, with the table supplied as shared context. The initial preview covers up to 36 titles per source. Local continuation can scan up to 800 candidate positions per source. The selected context is capped at 30 records in total. Checkpoint feedback can change priorities and stop acquisition while preserving the initial source quotas.

## Research runs

The dated scripts document individual experimental runs. Some require additional Python packages, local model caches, upstream author implementations, provider access, or a configured remote GPU host. Review the paths and settings in the relevant script before running it. The full historical test suite also includes replay tests that depend on local experiment artifacts.

This code snapshot excludes datasets, inference logs, cached selections, third-party checkouts, and manuscript files. It includes the synthetic test fixture. Supply credentials through environment variables referenced in the configuration files. Keep credentials and generated data out of Git.
