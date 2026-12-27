"""Frozen zero-LLM depth/coverage curves on all256 newly selected questions."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.offline_prefix_coverage import quota, support_depths, covered, first_complete, ideal_minimum

POOL = ROOT / 'outputs/mmqa-offline256-pool-20261125'
OUT = ROOT / 'outputs/mmqa-offline256-coverage-20261125'
BUDGETS = (8, 12, 16, 20, 30, 36, 48, 60, 72)
POLICIES = dict(text25=1, equal50=2, text75=3)
HORIZON = 36


def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name, data):
    with (OUT / name).open('x') as f: json.dump(data, f, ensure_ascii=False, indent=2); f.write('\n')


def prepare():
    assert not OUT.exists(); OUT.mkdir()
    write('protocol.json', dict(questions=256, budgets=list(BUDGETS), initial=dict(text=2,image=2),
        horizon_each=HORIZON, fixed_policies=POLICIES,
        quota_rule='Text quota floor(share*B), subject to first2 each and source horizon36; remaining slots go to images. Same policy at all budgets, no label-conditioned action.',
        metric='First budget at which every annotated text/image support document is selected. All preceding irrelevant or duplicate records count; no per-record model reading or final answering.',
        oracle='Separate gold-aware lower bound max(2,last_text_rank)+max(2,last_image_rank), attainable only if both depths<=36. Not an implemented dynamic method.',
        labels_read_before_rank_lock=False, model_calls=0, need_based_filter=False, answer_accuracy_measured=False,
        ranking='Frozen existing original-question BM25 and CLIP ViT-B/32 on a shared metadata-built expanded corpus.',
        reporting='All256 retained. Missing assets, evidence beyond horizon and budgets without full support are failures, not exclusions. No resampling. Compare methods only within this expanded corpus.',
        scripts={str(p):sha(p) for p in [Path(__file__), ROOT/'activeprobe/offline_prefix_coverage.py',
            ROOT/'scripts/prepare_mmqa_offline256.py', ROOT/'scripts/rank_mmqa_offline256.py']}))
    print('Locked offline coverage protocol before grading.', flush=True)


def evaluate():
    protocol=load(OUT/'protocol.json')
    for name,digest in protocol['scripts'].items():assert sha(Path(name))==digest
    lock=load(POOL/'rankings-lock.json')
    assert sha(POOL/'rankings.json')==lock['rankings_sha256']
    assert sha(POOL/'image-embeddings.json')==lock['embeddings_sha256']
    for name,digest in load(POOL/'corpus-lock.json')['hashes'].items():assert sha(POOL/name)==digest
    questions=load(POOL/'questions.json'); ranks=load(POOL/'rankings.json')
    assert len(questions)==256 and {q['qid'] for q in questions}==set(ranks)
    write('pre-grading-lock.json',dict(ranking_lock_sha256=sha(POOL/'rankings-lock.json'),
        sample_lock_sha256=sha(POOL/'sample-lock.json'),protocol_sha256=sha(OUT/'protocol.json')))
    # Evaluation-only labels first opened after the sealed ranking artifacts.
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        labels={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ranks}
    rows=[]
    for q in questions:
        order=dict(text=ranks[q['qid']]['text'],image=ranks[q['qid']]['image_clip'])
        gold={s:[e['doc_id'] for e in labels[q['qid']] if e['doc_part']==s] for s in order}
        depths,positions=support_depths(order,gold)
        first={name:first_complete(depths,n,HORIZON) for name,n in POLICIES.items()}
        minimum=ideal_minimum(depths,HORIZON)
        assert all((value is None) or (minimum is not None and minimum<=value['budget']) for value in first.values())
        # Independent membership replay of every measured first crossing.
        for name,value in first.items():
            if value is None:continue
            k=value['quotas']; assert all(set(gold[s])<=set(order[s][:k[s]]) for s in order)
            if value['budget']>4:
                previous=quota(value['budget']-1,POLICIES[name],horizon=HORIZON)
                assert not all(set(gold[s])<=set(order[s][:previous[s]]) for s in order)
        rows.append(dict(index=q['index'],qid=q['qid'],question=q['question'],type=q['metadata']['type'],
            support_positions=positions,required_depths=depths,first_complete=first,ideal_minimum_budget=minimum,
            ideal_minimum_without_horizon=None if None in depths.values() else sum(depths.values()),
            unreachable_sources=[s for s,v in depths.items() if v is None or v>HORIZON]))
    curves=[]
    for b in range(4,73):
        methods={name:dict(quotas=quota(b,n,horizon=HORIZON),covered=sum(covered(r['required_depths'],quota(b,n,horizon=HORIZON)) for r in rows)) for name,n in POLICIES.items()}
        oracle=sum(r['ideal_minimum_budget'] is not None and r['ideal_minimum_budget']<=b for r in rows)
        assert max(v['covered'] for v in methods.values())<=oracle
        curves.append(dict(budget=b,methods=methods,ideal_covered=oracle,
            ideal_gain_over_equal=oracle-methods['equal50']['covered'],
            ideal_gain_over_best_of_three=oracle-max(v['covered'] for v in methods.values())))
    assert all(all(curves[i]['methods'][m]['covered']<=curves[i+1]['methods'][m]['covered'] for m in POLICIES) for i in range(len(curves)-1))
    b30=next(c for c in curves if c['budget']==30)
    opportunity=[r['index'] for r in rows if r['ideal_minimum_budget'] is not None and r['ideal_minimum_budget']<=30
        and not covered(r['required_depths'],dict(text=15,image=15))]
    summary=dict(n=256,llm_calls=0,answer_accuracy_measured=False,dynamic_method_tested=False,
        budget_results=[c for c in curves if c['budget'] in BUDGETS],
        both_sources_within_horizon=sum(not r['unreachable_sources'] for r in rows),
        beyond_horizon_questions=sum(bool(r['unreachable_sources']) for r in rows),
        missing_support_questions=sum(any(v is None for v in r['required_depths'].values()) for r in rows),
        b30=dict(equal_covered=b30['methods']['equal50']['covered'],ideal_covered=b30['ideal_covered'],
            opportunity_indices=opportunity,depth_feasible_but_over_budget=sum(r['ideal_minimum_budget'] is not None and r['ideal_minimum_budget']>30 for r in rows)),
        type_counts=dict(Counter(r['type'] for r in rows)),
        qualification='Question-disjoint train subset; resource overlap allowed, expanded shared corpus, original-query raw prefixes. No need-based filter, learned allocation or LLM feedback simulated.')
    write('per-question-depths.json',rows);write('all-budget-curves.json',curves);write('summary.json',summary)
    write('audit.json',dict(no_llm_calls=True,all256_retained=True,first_crossings_independently_replayed=True,
        labels_used_only_for_grading=True,rankings_sha256=sha(POOL/'rankings.json'),
        outputs={n:sha(OUT/n) for n in ('per-question-depths.json','all-budget-curves.json','summary.json')}))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('prepare','evaluate')
    globals()[sys.argv[1]]()
