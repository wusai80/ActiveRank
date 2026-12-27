"""Audit and seal all FiF selections before evaluating the frozen 100 questions."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from mmqa_gpt_native_transport import ROOT, sha, write, validate_trace

OUT = ROOT / 'outputs/fif-b30-independent100-20261206'
OLD = ROOT / 'outputs/fif-author-pilot-20261206'


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    if path.exists():
        assert load(path) == obj, path
    else:
        write(path, obj)


def main():
    protocol = load(OUT / 'protocol.json')
    assert load(OUT / 'status.json')['stage'] == 'retrieval_complete'
    assert (OUT / 'exit-status').read_text().strip() == '0'
    for name, digest in protocol['hashes'].items():
        assert sha(ROOT / name) == digest, name
    paths = list((OUT / 'terminal').glob('*.json'))
    assert len(paths) == 98
    for reused in protocol['reused'].values():
        p = Path(reused['terminal'])
        assert sha(p) == reused['sha256']
        assert sha(Path(reused['pilot_selection_lock'])) == reused['pilot_lock_sha256']
        paths.append(p)
    paths.sort(key=lambda p: load(p)['index'])
    assert [load(p)['qid'] for p in paths] == protocol['qids']
    assert [load(p)['index'] for p in paths] == list(range(1, 101))
    lock = {'protocol_sha256': sha(OUT / 'protocol.json'), 'files': {}}
    audited = []
    def seal(p):
        lock['files'][str(p.relative_to(ROOT))] = sha(p)
    for p in paths:
        run = load(p)
        base = p.parent.parent
        assert run['status'] == 'complete'
        seal(p)
        paid = []
        for ledger in sorted((base / 'ledger' / run['qid']).glob('*.json')):
            d = load(ledger)
            assert not set(d['new']) & set(paid)
            assert set(d['repeated']) <= set(paid)
            paid.extend(d['new'])
            assert len(paid) == len(set(paid)) == d['cumulative'] <= 30
            assert set(d['shown']) <= set(paid)
            seal(ledger)
        assert paid == run['acquired'] and len(paid) == run['paid']
        native_path = base / 'native/details' / f"{run['index']}.json"
        native = load(native_path)
        seal(native_path)
        final = set()
        for (_, cid), score in native['retrieved_nids']:
            source, ident = cid.split('_', 1)
            assert source in ('text', 'image')
            final.add(source + ':' + ident)
        assert final <= set(paid)
        calls = sorted((base / 'calls').glob(f"P{run['index']:03}-*/validated.json"))
        assert len(calls) == run['new_calls']
        if run['index'] <= 2:
            calls.append(OLD / 'calls' / f"P{run['index']:03}-plan" / 'validated.json')
        usage = Counter()
        for call in calls:
            folder = call.parent
            assert not (folder / 'failed.json').exists()
            workspace = call.parents[2] / 'inputs' / folder.name
            verified = validate_trace(folder / 'stdout.jsonl', workspace, False)
            saved = load(call)
            for field in ('trace_sha256', 'response', 'usage', 'tools_used'):
                assert verified[field] == saved[field], (call, field)
            assert load(folder / 'started.json')['request_sha256'] == sha(folder / 'request.json')
            usage.update(saved['usage'])
            for name in ('validated.json', 'request.json', 'started.json', 'stdout.jsonl'):
                seal(folder / name)
        audited.append((run, final, dict(usage), len(calls)))
    assert not list((OUT / 'calls').glob('*/failed.json'))
    save(OUT / 'selection-lock.json', lock)
    # Only after all 100 selections are sealed, open the evaluation annotations.
    prior_path = ROOT / 'outputs/ease-independent100-evaluation-20261206/results100.json'
    prior = {r['qid']: r for r in load(prior_path)}
    assert set(prior) == set(protocol['qids'])
    rows = []
    totals = Counter()
    for run, final, usage, calls in audited:
        old = prior[run['qid']]
        gold = {s + ':' + i for s, ids in old['support_ids'].items() for i in ids}
        assert gold
        paid = set(run['acquired'])
        totals.update(usage)
        rows.append(dict(index=run['index'], qid=run['qid'], paid=len(paid),
            gold_count=len(gold), acquired_gold_count=len(gold & paid),
            complete_coverage=gold <= paid, recall=len(gold & paid)/len(gold),
            final_retained=len(final), final_complete_coverage=gold <= final,
            missing=sorted(gold-paid), calls_including_reused=calls, usage=usage,
            prior_outcomes=old['outcomes']))
    comparison = {key: sum(r['prior_outcomes'][key] for r in rows)
                  for key in rows[0]['prior_outcomes']}
    comparison['FiF_B30_acquired'] = sum(r['complete_coverage'] for r in rows)
    comparison['FiF_B30_final_retained'] = sum(r['final_complete_coverage'] for r in rows)
    summary = dict(status='complete', questions=100, budget=30, initial_batch=10,
        metric='Questions with all annotated text/image evidence covered; not QA accuracy',
        comparison_counts=comparison,
        mean_paid_records=mean(r['paid'] for r in rows), max_paid_records=max(r['paid'] for r in rows),
        mean_evidence_recall=mean(r['recall'] for r in rows),
        batch_new_valid_calls=len(list((OUT/'calls').glob('*/validated.json'))),
        calls_including_reused_pilot=sum(r['calls_including_reused'] for r in rows),
        usage_including_reused_pilot=dict(totals),
        paired_ease_only=sum(r['prior_outcomes']['E_ease'] and not r['complete_coverage'] for r in rows),
        paired_fif_only=sum(r['complete_coverage'] and not r['prior_outcomes']['E_ease'] for r in rows),
        limitations=['Author-code FiF-B30 adaptation with metadata graph, no native hyperlinks or subcomponents.',
                    'Shared GPT/GME backends; not a reproduction of native FiF benchmark scores.',
                    'First two engineering-pilot results were exposed; remaining 98 were frozen.',
                    'No final answer generation; token totals include CLI overhead and repeated inputs.'],
        evaluation_reference_sha256=sha(prior_path), selection_lock_sha256=sha(OUT/'selection-lock.json'))
    save(OUT/'results100.json', rows)
    save(OUT/'summary100.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
