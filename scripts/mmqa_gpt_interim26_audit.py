"""User-requested descriptive interim audit; never mutates frozen inference inputs."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPT = ROOT / 'outputs/mmqa-single-gpt-scale36-20261123'
GROK = ROOT / 'outputs/mmqa-single-grok-scale36-20261122'
OUT = ROOT / 'outputs/mmqa-gpt-interim26-20261123'
ARMS = ('static', 'rethink', 'dynamic')


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, obj):
    with (OUT / name).open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def score(q, ranks, quotas):
    supports = {s: {r['doc_id'] for r in q['supporting_context'] if r['doc_part'] == s}
                for s in ('text', 'image')}
    assert all(supports.values())
    orders = {'text': ranks['text'], 'image': ranks['image_clip']}
    depths, covered, hits = {}, {}, 0
    for s, ids in supports.items():
        pos = {d: i + 1 for i, d in enumerate(orders[s])}
        depths[s] = max(pos[d] for d in ids) if ids <= pos.keys() else None
        selected = set(orders[s][:quotas[s]])
        covered[s] = ids <= selected
        hits += len(ids & selected)
    minimum = sum(max(2, d) for d in depths.values()) if all(d is not None for d in depths.values()) else None
    return dict(covered=all(covered.values()), source_covered=covered,
                support_depths=depths, minimum_budget_with_initial2_each=minimum,
                annotation_feasible=minimum is not None and minimum <= 12,
                support_recall=hits / sum(map(len, supports.values())))


def compare(a, b, ids):
    return dict(wins=[q for q in ids if a[q]['covered'] and not b[q]['covered']],
                losses=[q for q in ids if b[q]['covered'] and not a[q]['covered']],
                quota_changes=sum(a[q]['quotas'] != b[q]['quotas'] for q in ids))


def main():
    OUT.mkdir(exist_ok=False)
    protocol = load(GPT / 'protocol.json')
    completed = set.intersection(*[{p.stem for p in (GPT / 'terminal' / a).glob('*.json')} for a in ARMS])
    questions = [q for q in protocol['questions'] if q['qid'] in completed]
    assert len(questions) == 26
    ids = [q['qid'] for q in questions]
    assert sha(GPT / 'rankings.json') == sha(GROK / 'rankings.json')
    assert load(GPT / 'allocator-config.json') == load(GROK / 'allocator-config.json')
    ranks = load(GPT / 'rankings.json')
    inputs = [Path(__file__), GPT / 'protocol.json', GPT / 'rankings.json',
              GPT / 'allocator-config.json', GROK / 'evaluation/results.json']
    terms = {}
    for model, base in [('gpt', GPT), ('grok', GROK)]:
        for q in questions:
            for arm in ARMS:
                terminal = base / 'terminal' / arm / (q['qid'] + '.json')
                lockfile = base / 'final-context-locks' / arm / (q['qid'] + '.json')
                t, lock = load(terminal), load(lockfile)
                assert all(v >= 2 for v in t['quotas'].values()) and sum(t['quotas'].values()) <= 12
                directory = base / 'final-contexts' / arm / q['qid']
                assert {str(f.relative_to(directory)): sha(f) for f in directory.rglob('*') if f.is_file()} == lock['hashes']
                assert lock['selected_ids'] == {s: ranks[q['qid']]['image_clip' if s == 'image' else s][:t['quotas'][s]] for s in ('text', 'image')}
                terms[model, arm, q['qid']] = t
                inputs += [terminal, lockfile]
    before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    save('pre-scoring-lock.json', dict(qids=ids, input_hashes=before,
         authorization='User explicitly requested scoring the 26 fully completed cases before all36 finish.',
         scope='Completion-defined interim subset; no inference changes, no question replacement, no tuning. Not a full36 evaluation.'))
    with gzip.open(ROOT / 'data/mmqa/MMQA_train.jsonl.gz', 'rt') as f:
        labels = {q['qid']: q for line in f if (q := json.loads(line))['qid'] in completed}
    assert set(labels) == completed
    published = {(r['qid'], r['arm']): r for r in load(GROK / 'evaluation/results.json')}
    rows = []
    for q in questions:
        for model in ('gpt', 'grok', 'ordinary'):
            arms = ARMS if model != 'ordinary' else ('uniform_6_6', 'preset_4_8')
            for arm in arms:
                t = terms.get((model, arm, q['qid']))
                quotas = t['quotas'] if t else ({'text': 6, 'image': 6} if arm == 'uniform_6_6' else {'text': 4, 'image': 8})
                result = score(labels[q['qid']], ranks[q['qid']], quotas)
                if model != 'gpt':
                    old = published[q['qid'], arm]
                    assert all(old[k] == v for k, v in result.items())
                rows.append(dict(**q, model=model, arm=arm, quotas=quotas,
                                 fallback=bool(t['fallback']) if t else False,
                                 feedback_calls=t['feedback_calls'] if t else 0, **result))
    groups = {}
    for r in rows:
        groups.setdefault(r['model'] + '/' + r['arm'], {})[r['qid']] = r
    summary = {key: dict(n=len(part), covered=sum(r['covered'] for r in part.values()),
                        feasible=sum(r['annotation_feasible'] for r in part.values()),
                        selected_raw_records=sum(sum(r['quotas'].values()) for r in part.values()),
                        mean_support_recall=sum(r['support_recall'] for r in part.values()) / len(part),
                        fallbacks=sum(r['fallback'] for r in part.values()))
               for key, part in groups.items()}
    pairs = {a: compare(groups['gpt/' + a], groups['grok/' + a], ids) for a in ARMS}
    within = {a: compare(groups['gpt/dynamic'], groups['gpt/' + a], ids) for a in ('static', 'rethink')}
    ordinary = compare(groups['gpt/dynamic'], groups['ordinary/uniform_6_6'], ids)
    save('results.json', rows)
    save('summary.json', dict(summary=summary, gpt_vs_grok=pairs,
         gpt_dynamic_vs=within, gpt_dynamic_vs_uniform=ordinary,
         limitations=['26 completed cases, not random26 or all36; completion selection can favor easier/shorter trajectories.',
                     'Annotated text/image support coverage, not answer accuracy; fixed table C01 excluded from B12.',
                     'GPT native images versus Grok Cursor access: model and transport both differ.',
                     'User-authorized interim unblinding; subsequent final report must disclose it. No tuning performed.']))
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    save('audit.json', dict(verified_final_contexts=156, grok_and_baseline_rows_reproduced=130,
                           frozen_inputs_unchanged=True, model_calls=0,
                           label_file_sha256=sha(ROOT / 'data/mmqa/MMQA_train.jsonl.gz')))
    print(json.dumps(load(OUT / 'summary.json'), ensure_ascii=False, indent=2))
    for q in questions:
        result = {k: f"{int(v[q['qid']]['covered'])} ({v[q['qid']]['quotas']['text']}+{v[q['qid']]['quotas']['image']})" for k, v in groups.items()}
        print(json.dumps(dict(**q, support_depths=groups['gpt/static'][q['qid']]['support_depths'], results=result), ensure_ascii=False))


if __name__ == '__main__':
    main()
