"""Seal the pilot before reading annotations; report acquisition, not QA accuracy."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/fif-author-pilot-20261206'
load = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    protocol = load(OUT / 'pilot-protocol.json')
    for path, digest in protocol['hashes'].items():
        assert sha(ROOT / path) == digest, path
    completed = sorted((OUT / 'calls').glob('*/validated.json'))
    assert len(completed) == 4
    assert not list((OUT / 'calls').glob('*/failed.json'))
    results = [load(p) for p in sorted(OUT.glob('initial-result-*.json'))]
    assert [r['qid'] for r in results] == protocol['qids']
    for r in results:
        assert r['acquired_count'] == len(set(r['acquired_records'])) == 30
        assert r['budget_remaining'] == 0 and not r['full_fif_run']
    selected_files = sorted(OUT.glob('initial-result-*.json'))
    lock = dict(protocol_sha256=sha(OUT/'pilot-protocol.json'),
                selection_hashes={p.name:sha(p) for p in selected_files},
                call_hashes={str(p.relative_to(OUT)):sha(p) for p in completed})
    lockpath = OUT/'initial-selection-lock.json'
    if lockpath.exists(): assert load(lockpath) == lock
    else: lockpath.write_text(json.dumps(lock, indent=2)+'\n')
    # No labels are read before the selection lock above.
    prior = {r['qid']:r for r in load(ROOT/'outputs/ease-independent100-evaluation-20261206/results100.json')}
    rows=[]
    for r in results:
        old=prior[r['qid']]
        selected={s:{key.split(':',1)[1] for key in r['acquired_records'] if key.startswith(s+':')} for s in ['text','image']}
        gold={s:set(ids) for s,ids in old['support_ids'].items()}
        hits={s:len(selected[s]&gold[s]) for s in gold}
        row=dict(qid=r['qid'],index=old['index'],source_counts={s:len(v) for s,v in selected.items()},
                 support_counts={s:len(v) for s,v in gold.items()},support_hits=hits,
                 complete_coverage=all(gold[s]<=selected[s] for s in gold),
                 all_subtasks_judged_answerable=all(s['answerability'] is True for s in r['subtasks']),
                 native_initial_status=r['status'],prior_outcomes=old['outcomes'])
        rows.append(row)
    usage=Counter()
    for p in completed:
        d=load(p)
        usage.update(d['usage'])
    summary=dict(status='two-question initial-step diagnostic complete',questions=2,
        valid_llm_calls=4,acquisition_budget=30,initial_batch=30,
        complete_evidence_coverage=sum(r['complete_coverage'] for r in rows),
        full_fif_runs=0,backtracking_steps=0,final_qa_tests=0,
        usage=dict(usage),rows=rows,
        limitation='B30 exhausted by native first30; no test of graph traversal/backtracking. GME/GPT and metadata graph are explicit adaptations. No superiority claim from two questions.')
    (OUT/'initial-diagnostic-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
