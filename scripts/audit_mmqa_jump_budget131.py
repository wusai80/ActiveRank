"""Offline B30/40/50 reachability; no model calls, training, or parameter fit.

Keep H36 fixed. Separate actual archived plans, deterministic continuation,
and gold-aware source-count diagnostics in a frozen within-source order.
"""
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.aggregate_once import continue_selection, pack
from activeprobe.metadata_jump_probe import select

OUT = ROOT/'outputs/mmqa-jump-budget131-20261126'
BATCHES = [
    ('original64', 'mmqa-wide64-dynamic-20261124', 'mmqa-wide64-pool-20261124'),
    ('confirmation37', 'mmqa-confirmation37-run-20261125', 'mmqa-confirmation37-preparation-20261125'),
    ('aggregate30', 'mmqa-aggregate30-run-20261126', 'mmqa-aggregate30-pool-20261126'),
]
SOURCES = ('text', 'image')
load = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def quotas_for_budget(start, caps, weights, budget):
    """Deterministic nested source schedule, with already-paid counts locked."""
    counts = dict(start)
    assert sum(counts.values()) <= budget
    assert all(counts[s] <= caps[s] for s in SOURCES)
    while sum(counts.values()) < budget:
        available = [s for s in SOURCES if counts[s] < caps[s]]
        if not available:
            break
        # Positive floor is a diagnostic exploration schedule, not a fitted model.
        s = min(available, key=lambda s: (-max(weights[s], 1)/(counts[s]-1), s))
        counts[s] += 1
    return counts


def minimum_in_order(timeline, order, paid, gold):
    required = {}; locations = []; obstacles = []
    for s in SOURCES:
        bydoc = {r['doc_id']: r for r in timeline[s]}
        positions = {rid: n for n, rid in enumerate(order[s], 1)}
        need = len(paid[s]); blocked = False
        for did in sorted(gold[s]):
            row = bydoc.get(did)
            if row is None or row['action'] not in ('read', 'exact_alias'):
                reason = 'outside_horizon' if row is None else row['action']
                obstacles.append(dict(source=s, doc_id=did, reason=reason))
                locations.append(dict(source=s, doc_id=did, action=reason,
                                      rank=None if row is None else row['rank'], paid_position=None))
                blocked = True
                continue
            rid = row['representative'] if row['action'] == 'exact_alias' else row['id']
            pos = positions[rid]; need = max(need, pos)
            locations.append(dict(source=s, doc_id=did, rank=row['rank'], action=row['action'],
                                  paid_position=pos, already_selected=rid in paid[s]))
        required[s] = None if blocked else need
    return dict(required_paid=required,
                total=None if any(v is None for v in required.values()) else sum(required.values()),
                obstacles=obstacles, support_locations=locations)


def main():
    assert not OUT.exists(), 'Keep prior audits immutable'
    OUT.mkdir()
    pins = {Path(__file__), ROOT/'activeprobe/aggregate_once.py', ROOT/'activeprobe/metadata_jump_probe.py'}
    pilot = ROOT/'outputs/mmqa-aggregate-once8-20261126'
    pins.add(pilot/'prepared-plans.json')
    overlays = {p['qid']: p for p in load(pilot/'prepared-plans.json')}
    plans = []; seen = set()
    for batch, run_name, pool_name in BATCHES:
        run = ROOT/'outputs'/run_name; pool = ROOT/'outputs'/pool_name
        proto = load(run/'protocol.json'); ranks = load(pool/'rankings.json')
        pins.update([run/'protocol.json', pool/'rankings.json'])
        cats = None
        for q in proto['questions']:
            qid = q['qid']; assert qid not in seen; seen.add(qid)
            path = run/'terminal'/f'{qid}.json'; terminal = load(path); pins.add(path)
            historical = deepcopy(terminal['methods'])
            baseline = terminal['methods'].get('static_jump', terminal['methods'].get('static'))
            latest = terminal['methods'].get('joint_dynamic', terminal['methods'].get('dynamic'))
            latest_origin = str(path.relative_to(ROOT)); decisions = []
            timeline_path = run/'timelines'/f'{qid}.json'
            fallback = not timeline_path.exists()
            if fallback:
                # Preserve initial failures, but do not invent cached LLM filters.
                if cats is None:
                    cats = {s: {x['id']: x for x in load(pool/f'{s}-catalog.json')} for s in SOURCES}
                    pins.update(pool/f'{s}-catalog.json' for s in SOURCES)
                timeline = {s: [dict(id=('T' if s == 'text' else 'I')+f'{i:02}',
                    rank=i, doc_id=did, title=cats[s][did]['title'], action='read')
                    for i, did in enumerate(ranks[qid]['text' if s == 'text' else 'image_clip'][:36], 1)] for s in SOURCES}
            else:
                timeline = load(timeline_path); pins.add(timeline_path)
            initial_timeline = deepcopy(timeline)
            if batch != 'aggregate30':
                cps = sorted((run/'checkpoints').glob(f"W{q['index']:02}F*.json"))
                if cps:
                    pins.add(cps[-1]); timeline = load(cps[-1])['timeline']
            elif terminal['feedback_valid']:
                receipt = run/'calls'/f"A{q['index']:02}F"/'validated.json'
                pins.add(receipt); decisions = load(receipt)['response']['candidate_decisions']
            if qid in overlays:
                p = overlays[qid]; op = pilot/'terminal'/f"{p['job']}.json"
                ot = load(op); pins.add(op)
                historical.update({'aggregate_pilot_'+k: v for k, v in ot['methods'].items()})
                latest = ot['methods']['joint_dynamic']; latest_origin = str(op.relative_to(ROOT))
                timeline = p['timelines']
                rp = pilot/'calls'/p['job']/'validated.json'; pins.add(rp)
                decisions = load(rp)['response']['candidate_decisions'] if not ot['failure'] else []
            paid = {}
            for s in SOURCES:
                if 'details' in latest:
                    paid[s] = latest['details'][s]['read_ids']
                else:
                    paid[s] = [r['id'] for r in timeline[s] if r['action'] == 'read'
                               and r['doc_id'] in latest['selected_doc_ids'][s]]
                assert len(paid[s]) == latest['paid_counts'][s]
            rebuilt = pack(timeline, paid)
            # Old prefix ledgers include aliases only up to their scanned rank.
            # Jumping can use all known H36 exact aliases of an already-paid record.
            assert all(set(latest['selected_doc_ids'][s]) <= set(rebuilt['selected_doc_ids'][s]) for s in SOURCES)
            caps = {s: sum(r['action'] == 'read' for r in timeline[s]) for s in SOURCES}
            full = continue_selection(timeline, paid, {s: caps[s]-len(paid[s]) for s in SOURCES}, decisions, proto['config'])
            order = {s: full['details'][s]['read_ids'] for s in SOURCES}
            fresh_caps = {s: sum(r['action'] == 'read' for r in initial_timeline[s]) for s in SOURCES}
            fresh = select(initial_timeline, fresh_caps, proto['config'])
            fresh_order = {s: fresh[s]['read_ids'] for s in SOURCES}
            prefix_order = {s: [r['id'] for r in initial_timeline[s] if r['action'] == 'read'] for s in SOURCES}
            arms = {}
            for budget in (30, 40, 50):
                arms[str(budget)] = {}
                for mode, weights in [('balanced', dict(text=1, image=1)),
                                      ('initial_share', {s: max(baseline['paid_counts'][s]-2, 1) for s in SOURCES})]:
                    fq = quotas_for_budget(dict(text=2, image=2), fresh_caps, weights, budget)
                    rq = quotas_for_budget({s: len(paid[s]) for s in SOURCES}, caps, weights, budget)
                    arms[str(budget)]['fresh_jump_'+mode] = pack(initial_timeline, {s: fresh_order[s][:fq[s]] for s in SOURCES})
                    arms[str(budget)]['fresh_prefix_'+mode] = pack(initial_timeline, {s: prefix_order[s][:fq[s]] for s in SOURCES})
                    arms[str(budget)]['resume_jump_'+mode] = pack(timeline, {s: order[s][:rq[s]] for s in SOURCES})
            plans.append(dict(**q, batch=batch, initial_failure_fallback=fallback, latest_origin=latest_origin,
                archived_methods=historical, latest=latest, latest_with_global_aliases=rebuilt,
                timeline=timeline, initial_timeline=initial_timeline,
                paid=paid, resume_order=order, fresh_order=fresh_order, prefix_order=prefix_order,
                plans=arms, raw_support_rank_lookup={s: {did:i for i,did in enumerate(
                    ranks[qid]['text' if s=='text' else 'image_clip'],1)} for s in SOURCES}))
    assert len(plans) == 131 and len(overlays) == 8
    def write(name, obj):
        with (OUT/name).open('x') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2); f.write('\n')
    write('protocol.json', dict(questions=131, duplicate_pilot_questions=8, new_llm_calls=0,
        budgets=[30,40,50], metadata_horizon=36, training=False,
        scope='Current B30 main cohorts64+37+30; pilot8 overlays37, not8 new queries. Earlier nested experiments and offline256 without LLM initial states are not pooled as comparable runs.',
        continuation='Latest archived per-question plan is locked as irrevocably paid; old64/37 dynamic, pilot8 joint overlay, new30 joint. Continue frozen priority order without new feedback; override early stops for reachability diagnosis only.',
        fresh='Initial2+2 locked; same ordinary jump weights and original filters. Two source schedules: balanced and extrapolated initial allocation share. Not fresh B40/B50 LLM allocation decisions.',
        upper_bound='Use official labels only after complete candidate orders/plans are sealed. Minimum source counts in a fixed order are oracle allocations, not deployed performance.',
        horizons='Primary H36 remains unchanged. Native ranks37..50 are reported as separate preview-expansion candidates, not as evaluated H50 coverage.',
        aliases='Exact aliases anywhere in H36 are recognized only when their representative is selected. Historical prefix ledgers may stop earlier; alias-only recovery is reported separately.',
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(pins)}))
    # Freeze all label-blind choices before loading annotations. Avoid duplicating full rank maps.
    write('plans.json', [{k:v for k,v in p.items() if k!='raw_support_rank_lookup'} for p in plans])
    write('selection-lock.json',dict(plans_sha256=sha(OUT/'plans.json')))
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        labels = {q['qid']: q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in seen}
    results = []; checks = 0
    for p in plans:
        gold = {s:{e['doc_id'] for e in labels[p['qid']] if e['doc_part']==s} for s in SOURCES}
        def covered(selection):
            return all(gold[s] <= set(selection['selected_doc_ids'][s]) for s in SOURCES)
        first = {s:[r['id'] for r in p['initial_timeline'][s][:2]] for s in SOURCES}
        bounds = {
            'fresh_jump': minimum_in_order(p['initial_timeline'],p['fresh_order'],first,gold),
            'fresh_prefix': minimum_in_order(p['initial_timeline'],p['prefix_order'],first,gold),
            'resume_jump': minimum_in_order(p['timeline'],p['resume_order'],p['paid'],gold),
        }
        for bound in bounds.values():
            for loc in bound['support_locations']:
                loc['native_rank'] = p['raw_support_rank_lookup'][loc['source']].get(loc['doc_id'])
        outcomes = {}
        for budget, methods in p['plans'].items():
            outcomes[budget] = {}
            for method, choice in methods.items():
                tl = p['timeline'] if method.startswith('resume') else p['initial_timeline']
                for s in SOURCES:
                    ids = choice['details'][s]['read_ids']; byid = {r['id']:r for r in tl[s]}
                    assert len(ids) == len(set(ids)) == choice['paid_counts'][s]
                    assert all(byid[i]['action']=='read' for i in ids)
                    if method.startswith('resume'): assert set(p['paid'][s]) <= set(ids)
                    docs = {byid[i]['doc_id'] for i in ids}
                    docs |= {r['doc_id'] for r in tl[s] if r['action']=='exact_alias' and r['representative'] in ids}
                    assert docs == set(choice['selected_doc_ids'][s]); checks += 1
                assert sum(choice['paid_counts'].values()) <= int(budget)
                outcomes[budget][method] = dict(covered=covered(choice),paid_counts=choice['paid_counts'])
        raw = {s:[p['raw_support_rank_lookup'][s].get(did) for did in gold[s]] for s in SOURCES}
        latest_covered = covered(p['latest'])
        hist = {m:covered(v) for m,v in p['archived_methods'].items()}
        preview50 = all(v is not None and v<=50 for rr in raw.values() for v in rr) and any(
            v is not None and v>36 for rr in raw.values() for v in rr)
        results.append(dict(batch=p['batch'],index=p['index'],qid=p['qid'],question=p['question'],
            initial_failure_fallback=p['initial_failure_fallback'],latest_covered=latest_covered,
            latest_paid=p['latest']['paid_counts'],archived_coverage=hist,ever_archived_covered=any(hist.values()),
            alias_only_recovery=not latest_covered and covered(p['latest_with_global_aliases']),
            bounds=bounds,outcomes=outcomes,raw_support_ranks=raw,requires_preview_expansion_to50=preview50))
    methods = list(results[0]['outcomes']['30'])
    summary = dict(questions=131,new_llm_calls=0,duplicate_pilot_questions=8,
        valid_cached_timeline_questions=sum(not r['initial_failure_fallback'] for r in results),
        latest_covered=sum(r['latest_covered'] for r in results),
        ever_archived_covered=sum(r['ever_archived_covered'] for r in results),
        deterministic_coverage={b:{m:sum(r['outcomes'][b][m]['covered'] for r in results) for m in methods} for b in ('30','40','50')},
        fixed_order_oracle_coverage={b:{m:sum(r['bounds'][m]['total'] is not None and r['bounds'][m]['total']<=int(b) for r in results)
            for m in ('fresh_prefix','fresh_jump','resume_jump')} for b in ('30','40','50')},
        preview50_candidates=sum(not r['latest_covered'] and r['requires_preview_expansion_to50'] for r in results),
        independent_source_ledger_checks=checks)
    def refs(rows): return [dict(batch=r['batch'],index=r['index'],qid=r['qid']) for r in rows]
    summary['candidate_groups'] = {}
    for kind in ('fresh_jump','resume_jump'):
        for lo,hi in ((30,40),(40,50)):
            summary['candidate_groups'][f'{kind}_minimum_{lo+1}_to_{hi}'] = refs([r for r in results
                if not r['latest_covered'] and r['bounds'][kind]['total'] is not None and lo<r['bounds'][kind]['total']<=hi])
    for budget in ('40','50'):
        summary['candidate_groups']['actual_miss_deterministic_resume_'+budget] = refs([r for r in results if not r['latest_covered']
            and any(r['outcomes'][budget]['resume_jump_'+mode]['covered'] for mode in ('balanced','initial_share'))])
    summary['miss_obstacle_queries'] = dict(Counter(reason for r in results if not r['latest_covered']
        for reason in {o['reason'] for o in r['bounds']['resume_jump']['obstacles']}))
    write('results.json',results);write('summary.json',summary)
    assert all(sha(ROOT/p)==h for p,h in load(OUT/'protocol.json')['input_hashes'].items())
    assert sha(OUT/'plans.json')==load(OUT/'selection-lock.json')['plans_sha256']
    write('verification.json',dict(input_hashes_unchanged=True,selection_hash_verified=True,
        selection_sealed_before_labels=True,unique_questions=131,source_checks=checks,
        no_new_model_calls=True,official_labels_used_only_in_evaluation=True))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
