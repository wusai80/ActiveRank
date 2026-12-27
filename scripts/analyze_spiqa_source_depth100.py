#!/usr/bin/env python3
"""Offline native-prefix feasibility; no model calls or inferred EASE predictions."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/spiqa-source-depth100-20261129'
RANK = ROOT / 'outputs/spiqa-testc-native-20261129/rankings.json'
GOLD = ROOT / 'outputs/spiqa-testc-baselines-20261129/evaluation-gold.json'
BUDGETS = (10, 20, 30)

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def allocation(budget, capacities, redistribute=False):
    # Even budgets used here. Text receives odd spare unit for completeness.
    k = {'text': min((budget + 1)//2, capacities['text']),
         'image': min(budget//2, capacities['image'])}
    if redistribute:
        while sum(k.values()) < budget:
            available = [s for s in k if k[s] < capacities[s]]
            if not available:
                break
            s = min(available, key=lambda s: (k[s], s != 'text'))
            k[s] += 1
    return k

def case(q, groups, ranks):
    depths, details = {}, {}
    for source in ('text', 'image'):
        lookup = {r['id']:i+1 for i,r in enumerate(ranks[source])}
        gs = []
        for ids in groups.get(source, []):
            found = [lookup[x] for x in ids if x in lookup]
            gs.append({'alternatives': [{'id':x,'rank':lookup.get(x)} for x in ids],
                       'minimum_rank': min(found) if found else None})
        details[source] = gs
        depths[source] = (None if any(g['minimum_rank'] is None for g in gs)
                          else max((g['minimum_rank'] for g in gs), default=0))
    finite = all(v is not None for v in depths.values())
    oracle = sum(depths.values()) if finite else None
    capacities = {s:len(ranks[s]) for s in ('text','image')}
    def covers(k):
        return finite and all(k[s] >= depths[s] for s in depths)
    results = {}
    for b in BUDGETS:
        eq = allocation(b, capacities)
        cap = allocation(b, capacities, True)
        ec, cc = covers(eq), covers(cap)
        feasible = finite and oracle <= b
        results[str(b)] = {'equal_allocation':eq,'equal_covered':ec,
            'capacity_aware_equal_allocation':cap,'capacity_aware_equal_covered':cc,
            'oracle_prefix_feasible':feasible,
            'category': ('horizon_limited' if not finite else 'equal_covered' if ec
                         else 'allocation_sensitive' if feasible else 'budget_limited'),
            'allocation_sensitive_after_capacity_reallocation': feasible and not cc}
    return {'index':q['index'],'qid':q['qid'],'question':q['question'],
            'source_depths':depths,'support_group_ranks':details,
            'native_queue_lengths':capacities,'oracle_minimum_prefix_budget':oracle,
            'equal_even_minimum_budget':2*max(depths.values()) if finite else None,
            'capacity_aware_equal_minimum_budget':next((b for b in range(sum(capacities.values())+1)
                if covers(allocation(b,capacities,True))),None), 'budgets':results}

def aggregate(rows):
    return {'n':len(rows),'by_budget':{str(b):{
        'equal_covered':sum(q['budgets'][str(b)]['equal_covered'] for q in rows),
        'capacity_aware_equal_covered':sum(q['budgets'][str(b)]['capacity_aware_equal_covered'] for q in rows),
        'oracle_prefix_feasible':sum(q['budgets'][str(b)]['oracle_prefix_feasible'] for q in rows),
        'categories':dict(collections.Counter(q['budgets'][str(b)]['category'] for q in rows)),
        'allocation_sensitive_after_capacity_reallocation':sum(q['budgets'][str(b)]['allocation_sensitive_after_capacity_reallocation'] for q in rows)
    } for b in BUDGETS}}

def main():
    audit=read(OUT/'audit.json'); lock=read(OUT/'audit-lock.json')
    assert digest(OUT/'audit.json')==lock['audit_sha256']
    packs=read(OUT/'evidence-packs.json'); by={q['qid']:q for q in packs}
    ranks=read(RANK); gold=read(GOLD)
    admitted=[case(by[qid],g,ranks[qid]) for qid,g in audit['audited_support_groups'].items()]
    proxy=[]
    for q in packs:
        g=gold[q['qid']]
        if {x['source'] for x in g}=={'text','image'}:
            proxy.append(case(q,{s:[x['ids'] for x in g if x['source']==s] for s in ('text','image')},ranks[q['qid']]))
    proxy_counts=collections.Counter(next(x['classification'] for x in audit['findings'] if x['qid']==q['qid']) for q in proxy)
    summary={'audit':audit['summary'],'admitted_joint':aggregate(admitted),
        'dual_annotation_proxy':aggregate(proxy),
        'dual_annotation_proxy_audit_classes':dict(proxy_counts),
        'new_external_model_calls':0,
        'method':'Native BM25 text / native-image ranking prefixes, H36 per source; no filtering or new ranking. Support AND groups contain OR alternatives.',
        'interpretation':'Prefix feasibility is a diagnostic upper bound over allocations, not EASE performance or answer accuracy. Dual annotation is not verified joint necessity.',
        'inputs':{str(p.relative_to(ROOT)):digest(p) for p in [OUT/'audit.json',RANK,GOLD]},
        'audit_amendments':'audit-amendments.json (reason-wording correction only; no class/group change)'}
    for name,obj in [('admitted-depths.json',admitted),('dual-annotation-proxy-depths.json',proxy),('summary.json',summary)]:
        (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    lines=['SPIQA-C fixed100 source-necessity and native-prefix depth audit','',
        'Scope:100 questions,88 papers,97 distinct question texts. No new external model calls.',
        'Reference-visible assistant judgments; not independent/blind validation.',
        '77 single-source witnesses;20 unresolved/support problems;1 plausible but unproven;2 admitted joint cases.',
        'Classifications/support groups sealed before loading rankings; prior Q86 result exposure disclosed.',
        '', 'Admitted cases (raw native queue ranks):',
        'qid | text depth | image depth | oracle minimum prefix budget | equal even minimum budget']
    for q in admitted:
        lines.append(f"{q['qid']} | {q['source_depths']['text']} | {q['source_depths']['image']} | {q['oracle_minimum_prefix_budget']} | {q['equal_even_minimum_budget']}")
    lines.extend(['','Both cases are covered by equal allocation at B10, B20 and B30.',
        'Q86: prose defines the no-pixel baseline; a table supplies its performance.',
        'Q95: prose binds the proposed method to ALCrowd; two tables supply three F1 values. This is a simple entity-binding case; a last/bold-row heuristic might answer without prose.',
        'The admitted groups are audited sufficient evidence sets, not proven exhaustive minimal supports.',
        '',f"Dual-annotation proxy only: {len(proxy)} questions; audit classes {dict(proxy_counts)}.",
        'B | equal covered | capacity-aware equal covered | oracle prefix feasible | allocation-sensitive after capacity reallocation'])
    for b,v in summary['dual_annotation_proxy']['by_budget'].items():
        lines.append(f"{b} | {v['equal_covered']} | {v['capacity_aware_equal_covered']} | {v['oracle_prefix_feasible']} | {v['allocation_sensitive_after_capacity_reallocation']}")
    lines.extend(['',
        'Proxy rows measure collection of official annotated groups, including potentially redundant evidence. They do not demonstrate required cross-source synthesis or achievable EASE gains.',
        'Equal allocation spends at most B and may leave capacity unused. Capacity-aware equal transfers unused quota. No duplicate filtering is applied in this diagnostic.',
        'Outside-H36 support is censored, not treated as nonexistent.',
        '', 'Decision: Do not scale paid SPIQA-C controller experiments under this paper-local setup. Keep the complete audit and negative diagnostic. This fixed100 does not establish that SPIQA as a whole is easy, nor does it refute EASE.',
        'A broader multi-paper retrieval setting would be a separate benchmark adaptation requiring a predeclared candidate pool and necessity checks, not selective addition of distractors.',
        'Audit amendment: Q26 reason corrected to Caffe/Caffe2/Theano/TensorFlow; class and support unchanged.'])
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:summary[k] for k in ['admitted_joint','dual_annotation_proxy','dual_annotation_proxy_audit_classes']},indent=2))

if __name__=='__main__':
    main()
