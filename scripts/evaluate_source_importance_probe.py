"""Frozen four-arm descriptive ablation on61 archived initial LLM states."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from activeprobe.source_importance_probe import importance, allocate

SOURCE=ROOT/'outputs/mmqa-wide64-dynamic-20261124'
OUT=ROOT/'outputs/mmqa-source-importance-probe-20261125'
ARMS={'balanced':(False,False),'ordinary_cues':(True,False),
      'need_share_only':(False,True),'ordinary_plus_need_share':(True,True)}


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
    with (OUT/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    assert not OUT.exists();OUT.mkdir()
    protocol=load(SOURCE/'protocol.json');cfg=protocol['config']
    pins=[Path(__file__),ROOT/'activeprobe/source_importance_probe.py',SOURCE/'protocol.json',
          ROOT/'activeprobe/dependency_routing.py',ROOT/'activeprobe/need_conditioned_online.py']
    cases=[];missing=[]
    for q in protocol['questions']:
        path=SOURCE/'initial'/f"{q['qid']}.json"
        if not path.exists():missing.append(q);continue
        timeline=SOURCE/'timelines'/f"{q['qid']}.json"
        pins.extend([path,timeline]);cases.append((q,load(path),load(timeline)))
    write('protocol.json',dict(new_llm_calls=0,posthoc_exposed_development=True,budget=30,horizon=36,
        assigned=64,valid_archived_initials=len(cases),failed_initial_indices=[q['index'] for q in missing],
        arms=ARMS,config=cfg,shared_conditions='Original per-question filtered source rankings; first2+2 irrevocably paid; all arms spend up to30 retained records. No semantic early stops, reserves, native entity bindings or feedback in this diagnostic head.',
        signal='LLM-derived open explicit-need responsibility: split each need by frozen direct/auxiliary affinity, average exact-deduplicated needs within hypothesis, combine frozen hypothesis priorities, normalize source mean to1. No unresolved needs yields neutral fallback.',
        ordinary='Existing native-title scope/question/cross-source flags, title novelty, rank prior, and exposure discount; coefficients frozen from v4, not refitted.',
        cautions=['Not direct importance ratings and not the original v4 planner.',
                  'All arms share LLM-dependent filters and initial inputs; ordinary arm is not an end-to-end LLM-free baseline.',
                  'Equal weight across distinct needs is an unvalidated proxy sensitive to semantic need granularity.',
                  'No parameter search or per-case rules; zero-shared-demand neutral fallback avoids inventing importance.',
                  'Historical dynamic23/64 is a separate descriptive reference, not a matched diagnostic head comparison.'],
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in pins}))
    plans=[]
    for q,a,timeline in cases:
        signal=importance(a['state'],a['parameters'],a['priorities'],cfg)
        arms={}
        for name,(ordinary,use_need) in ARMS.items():
            arms[name]=allocate(a['state'],timeline,cfg,
                signal['weights'] if use_need else dict.fromkeys(timeline,1.0),ordinary)
        assert len({sum(p['paid_counts'].values()) for p in arms.values()})==1
        for p in arms.values():
            for s in timeline:
                assert sum(r['action']=='read' for r in timeline[s][:p['scan_depths'][s]])==p['paid_counts'][s]
        plans.append(dict(index=q['index'],qid=q['qid'],importance=signal,arms=arms))
    write('plans.json',plans);write('inference-lock.json',dict(plans_sha256=sha(OUT/'plans.json')))

    # Gold-derived minimum paid depths are loaded only after plan sealing.
    label_file=ROOT/'outputs/mmqa-wide64-allocation-gap-20261125/per-question.json'
    labels={r['qid']:r for r in load(label_file)}
    results=[]
    for r in plans:
        gold=labels[r['qid']];need=gold['minimum_paid']
        arm_results={name:dict(paid=p['paid_counts'],scan=p['scan_depths'],
            covered=all(need[s] is not None and p['paid_counts'][s]>=need[s] for s in need))
            for name,p in r['arms'].items()}
        direction='not_equal_split_allocation_opportunity'
        if gold['oracle_covered'] and not gold['methods']['uniform']['covered']:
            deficient=next(s for s in need if need[s]>15)
            other=next(s for s in need if s!=deficient)
            delta=r['importance']['weights'][deficient]-r['importance']['weights'][other]
            direction='aligned' if delta>1e-10 else 'opposite' if delta < -1e-10 else 'tied'
        results.append(dict(index=r['index'],qid=r['qid'],importance_weights=r['importance']['weights'],
            oracle_feasible=gold['oracle_covered'],minimum_paid=need,signal_direction=direction,arms=arm_results))
    def comparison(a,b):
        return dict(gains=[r['index'] for r in results if r['arms'][a]['covered'] and not r['arms'][b]['covered']],
                    losses=[r['index'] for r in results if not r['arms'][a]['covered'] and r['arms'][b]['covered']],
                    quota_changes=sum(r['arms'][a]['paid']!=r['arms'][b]['paid'] for r in results))
    fallback=sum(labels[q['qid']]['methods']['uniform']['covered'] for q in missing)
    summary=dict(valid_initial_cases=len(results),assigned_cases=64,new_llm_calls=0,
        covered_valid61={name:sum(r['arms'][name]['covered'] for r in results) for name in ARMS},
        covered_all64_with_common_raw_uniform_fallback={name:sum(r['arms'][name]['covered'] for r in results)+fallback for name in ARMS},
        paid_valid61={name:sum(sum(r['arms'][name]['paid'].values()) for r in results) for name in ARMS},
        comparisons={'combined_vs_ordinary':comparison('ordinary_plus_need_share','ordinary_cues'),
                     'need_only_vs_balanced':comparison('need_share_only','balanced'),
                     'ordinary_vs_balanced':comparison('ordinary_cues','balanced')},
        importance_direction=dict(Counter('image' if r['importance_weights']['image']>r['importance_weights']['text']+1e-10
            else 'text' if r['importance_weights']['text']>r['importance_weights']['image']+1e-10 else 'tied' for r in results)),
        neutral_no_open_need_fallback=sum(p['importance']['neutral_fallback'] for p in plans),
        equal_split_recoverable_signal_direction=dict(Counter(r['signal_direction'] for r in results if r['signal_direction']!='not_equal_split_allocation_opportunity')),
        grade_scope='Annotated evidence coverage only; equal selected-record budgets, no readers or real dynamic feedback. Need share is a proxy, not a test of fresh direct LLM importance judgments.',
        original_method_reference=dict(static64=21,dynamic64=23,oracle64=27))
    write('results.json',results);write('summary.json',summary)
    assert all(sha(ROOT/p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    write('verification.json',dict(all_input_hashes_unchanged=True,all_arm_paid_totals_matched=True,
        all_paid_scan_ledgers_checked=True,labels_sha256=sha(label_file),plan_lock_valid=sha(OUT/'plans.json')==load(OUT/'inference-lock.json')['plans_sha256']))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
