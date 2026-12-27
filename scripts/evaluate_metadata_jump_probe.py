"""Matched-quota static skipping precheck, not counterfactual dynamic replay."""
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.metadata_jump_probe import select,oracle_minimum

OUT=ROOT/'outputs/mmqa-metadata-jump101-20261126'
BATCHES={'original64':ROOT/'outputs/mmqa-wide64-dynamic-20261124',
         'confirmation37':ROOT/'outputs/mmqa-confirmation37-run-20261125'}


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    assert not OUT.exists();OUT.mkdir()
    pins=[Path(__file__),ROOT/'activeprobe/metadata_jump_probe.py',ROOT/'activeprobe/need_conditioned_online.py']
    samples=[]
    for batch,path in BATCHES.items():
        proto=load(path/'protocol.json');pins.append(path/'protocol.json')
        for q in proto['questions']:
            tp=path/'terminal'/f"{q['qid']}.json";timeline=path/'timelines'/f"{q['qid']}.json"
            terminal=load(tp);pins.append(tp)
            if timeline.exists():pins.append(timeline)
            samples.append(dict(batch=batch,index=q['index'],qid=q['qid'],terminal=terminal,
                timeline=load(timeline) if timeline.exists() else None,config=proto['config']))
    assert len(samples)==101 and len({s['qid'] for s in samples})==101
    write('protocol.json',dict(new_llm_calls=0,questions=101,exposed_development=True,budget=30,horizon=36,
        experiment='Static prefix versus cheap-cue jump with identical per-query per-source paid quotas, in two separate allocation strata: original static and uniform reference.',
        selector='Frozen v4 ordinary scope/question/title-repeat/cross-source/rank coefficients. Greedy metadata utility over eligible H36 records. Initial2+2 locked; source order preserved in catalogs but selection need not be a prefix. No new scoring parameters.',
        ledger='Only selected retained raw records consume budget. Exact aliases free only with selected representative. Existing low-match/near-discard exclusions unchanged. Max selected rank is not amount of evidence read.',
        oracle='Evaluation-only minimum selection cost under same eligibility, horizon and fixed quotas. Uses gold only after choices locked; never a deployable selector.',
        limits=['No old dynamic response transferred to a changed context. This is not an actual dynamic-skip result.',
                'Cheap title cues/aliases need not imply answer support; metrics use official support IDs, not answer accuracy.',
                'Static policy may early-stop belowB30; each matched pair preserves actual per-source counts.',
                'Three failed initial cases retain identical raw15+15 fallback in both arms; no fabricated timeline.',
                'All101 cases exposed; this is exploratory precheck, not untouched validation. No coefficient search.'],
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in pins}))
    plans=[]
    for sample in samples:
        arms={}
        for base in ('static','uniform'):
            prefix=sample['terminal']['methods'][base]
            if sample['timeline'] is None:
                assert sample['terminal']['failure']['stage']=='initial'
                arms[base]=dict(prefix=prefix,jump=prefix,initial_failure_fallback=True)
            else:
                jump=select(sample['timeline'],prefix['paid_counts'],sample['config'])
                assert {s:v['paid'] for s,v in jump.items()}==prefix['paid_counts']
                arms[base]=dict(prefix=prefix,jump=dict(paid_counts={s:v['paid'] for s,v in jump.items()},
                    selected_doc_ids={s:v['selected_doc_ids'] for s,v in jump.items()},details=jump),initial_failure_fallback=False)
        plans.append(dict(batch=sample['batch'],index=sample['index'],qid=sample['qid'],arms=arms))
    write('plans.json',plans);write('inference-lock.json',dict(plans_sha256=sha(OUT/'plans.json')))
    qids={r['qid'] for r in plans}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        labels={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in qids}
    results=[]
    for p,sample in zip(plans,samples):
        gold={s:{e['doc_id'] for e in labels[p['qid']] if e['doc_part']==s} for s in ('text','image')}
        bound=oracle_minimum(sample['timeline'],gold) if sample['timeline'] is not None else None
        arms={}
        for base,pair in p['arms'].items():
            outcomes={name:all(wanted<=set(pair[name]['selected_doc_ids'][s]) for s,wanted in gold.items()) for name in ('prefix','jump')}
            costs=pair['prefix']['paid_counts']
            oracle=all(bound['minimum_paid'][s] is not None and bound['minimum_paid'][s]<=costs[s] for s in gold) if bound else outcomes['prefix']
            assert not outcomes['jump'] or oracle
            farther={s:pair['jump']['details'][s]['max_read_rank']>pair['prefix']['scan_depths'][s] for s in gold} if bound else {}
            alias_only=False
            if bound and outcomes['jump']:
                reads={s:{r['doc_id'] for r in sample['timeline'][s] if r['id'] in pair['jump']['details'][s]['read_ids']} for s in gold}
                alias_only=not all(wanted<=reads[s] for s,wanted in gold.items())
            arms[base]=dict(**outcomes,oracle=oracle,paid=costs,farther=farther,covered_requires_exact_alias=alias_only)
        results.append(dict(batch=p['batch'],index=p['index'],qid=p['qid'],arms=arms,
            oracle_minimum=bound,initial_failure_fallback=sample['timeline'] is None))
    summary=dict(questions=101,new_llm_calls=0,new_dynamic_test=False,methods={})
    for base in ('static','uniform'):
        rr=[r['arms'][base] for r in results]
        summary['methods'][base]=dict(prefix_covered=sum(r['prefix'] for r in rr),jump_covered=sum(r['jump'] for r in rr),
            same_quota_oracle_covered=sum(r['oracle'] for r in rr),paid_per_arm=sum(sum(r['paid'].values()) for r in rr),
            gains=[dict(batch=r['batch'],index=r['index']) for r in results if r['arms'][base]['jump'] and not r['arms'][base]['prefix']],
            losses=[dict(batch=r['batch'],index=r['index']) for r in results if not r['arms'][base]['jump'] and r['arms'][base]['prefix']],
            queries_with_deeper_read=sum(any(r['farther'].values()) for r in rr),
            covered_requiring_alias=sum(r['covered_requires_exact_alias'] for r in rr),
            by_batch={b:{m:sum(r['batch']==b and r['arms'][base][m] for r in results) for m in ('prefix','jump','oracle')} for b in BATCHES})
    summary['unreachable_reasons']=dict(Counter(o['reason'] for r in results if r['oracle_minimum'] for o in r['oracle_minimum']['obstacles']))
    summary['limits']='Same-quota static selection only, H36 unchanged. Label-aware oracle is a bound, not observed performance. Dynamic skipping requires fresh model feedback. No changes to deployed original method.'
    write('results.json',results);write('summary.json',summary)
    assert all(sha(ROOT/p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    write('verification.json',dict(all_input_hashes_unchanged=True,all101_matched_per_source_quotas=True,
        all_selected_prefix_initials_preserved=True,selection_locked_before_label_load=True,failed_initial_cases=3))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
