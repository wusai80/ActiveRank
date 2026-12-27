"""Diagnostic gate ablation on 30 archived H36/B30 questions; zero inference.

Hold all other screening decisions, source quotas, scores and checkpoint feedback
fixed. This measures execution of saved decisions, not newly elicited feedback.
The diagnostic stratum uses known availability failures and is not held-out.
"""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.aggregate_once import pack, continue_selection
from activeprobe.metadata_jump_probe import select

OUT = ROOT/'outputs/mmqa-filter-ablation30-20261203'
COMMON = ROOT/'outputs/mmqa-common400-results-20261130/results400.json'
SOURCES = ('text', 'image')
VARIANTS = ('original', 'no_text_low', 'no_image_near', 'both')
load = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')

def main():
    assert not OUT.exists(), 'Preserve existing pilot outputs'
    OUT.mkdir()
    rows = load(COMMON)
    diagnostic = [r for r in rows if r['raw_pool_covers'] and not r['eligible_pool_covers']]
    assert len(diagnostic) == 18
    excluded = {r['qid'] for r in diagnostic}
    controls = sorted([r for r in rows if r['qid'] not in excluded],
        key=lambda r: hashlib.sha256(('filter-pilot-20261203:'+r['qid']).encode()).hexdigest())[:12]
    sample = [dict(r, stratum='filter_availability_loss') for r in diagnostic]
    sample += [dict(r, stratum='hash_control') for r in controls]
    write(OUT/'sample-lock.json', dict(seed='filter-pilot-20261203',
        diagnostic='All 18 known H36 raw-complete/filtered-incomplete cases; outcome-selected diagnostic set.',
        controls='First 12 SHA256(seed:qid) among the other 382; no selection on pilot outcomes.',
        questions=[{k:r[k] for k in ('qid','index','combined_index','cohort','stratum')} for r in sample]))
    pins = {str(COMMON.relative_to(ROOT)):sha(COMMON),str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    def read(p):
        pins[str(p.relative_to(ROOT))] = sha(p)
        return load(p)
    cfg = read(ROOT/'configs/need-conditioned-dependencies-v4.json')
    feedback = {}
    for stem in ('old100-common400','validation300'):
        run = ROOT/f'outputs/mmqa-{stem}-run-20261130'
        wanted = {read(run/'terminal'/f"{r['qid']}.json")['question'] for r in sample
            if ('old100-common400' if r['cohort']=='original100_reconciled' else 'validation300')==stem}
        for f in sorted((run/'calls').glob('*/validated.json')):
            d = load(f)['response']
            if not isinstance(d,dict) or 'candidate_decisions' not in d: continue
            ip = run/'inputs'/f.parent.name/'input.json'
            inp = load(ip)
            if inp['question'] not in wanted: continue
            key = (stem,inp['question'])
            if key in feedback: assert feedback[key][0] == d
            feedback[key] = (read(f)['response'],read(ip))
    plans = []
    for r in sample:
        stem = 'old100-common400' if r['cohort']=='original100_reconciled' else 'validation300'
        run = ROOT/f'outputs/mmqa-{stem}-run-20261130'
        comp = read(run/'comparator-plans'/f"{r['qid']}.json")
        terminal = read(run/'terminal'/f"{r['qid']}.json")
        allsel = read(run/'all-selections'/f"{r['qid']}.json")
        scores = read(ROOT/f'outputs/mmqa-{stem}-gme-20261130/remote-results/terminal'/f"P{r['index']:03}.json")['scores']
        scores = sorted(scores,key=lambda x:(-x['score'],x['id']))
        original = comp['timeline']
        quotas = terminal['methods']['static_jump']['paid_counts']
        variants = {}
        response = feedback[(stem,terminal['question'])][0] if terminal['feedback_valid'] else None
        cp = terminal['checkpoint_paid']
        if response is not None:
            inp = feedback[(stem,terminal['question'])][1]
            assert {x['id'] for x in inp['documents']+inp['images'] if x['id'] != 'C01'}=={i for s in cp for i in cp[s]}
        for name in VARIANTS:
            tl = deepcopy(original)
            restored = []
            for s in SOURCES:
                for d in tl[s]:
                    off = (s=='text' and d['action']=='low_match_discard' and name in ('no_text_low','both'))
                    off |= (s=='image' and d['action']=='near_discard' and name in ('no_image_near','both'))
                    if off:
                        restored.append(dict(source=s,id=d['id'],rank=d['rank'],doc_id=d['doc_id'],previous_action=d['action']))
                        d['action']='read'
            if terminal['no_feedback_reason']=='shared_initial_failure':
                initial=terminal['methods']['static_jump']
            else:
                chosen=select(tl,quotas,cfg)
                initial=pack(tl,{s:chosen[s]['read_ids'] for s in SOURCES})
            if response is None:
                full=initial
            else:
                full=continue_selection(tl,cp,response['additional_quota'],response['candidate_decisions'],cfg)
                assert full['paid_counts']==terminal['methods']['joint_dynamic']['paid_counts']
                assert all(set(cp[s])<=set(full['details'][s]['read_ids']) for s in SOURCES)
            available={d['id'] for ds in tl.values() for d in ds if d['action']=='read'}
            gmeids=[d['id'] for d in scores if d['id'] in available][:30]
            gme=pack(tl,{s:[i for i in gmeids if i.startswith('T' if s=='text' else 'I')] for s in SOURCES})
            pool=pack(tl,{s:[d['id'] for d in tl[s] if d['action']=='read'] for s in SOURCES})
            methods=dict(initial_jump=initial,cached_feedback_continuation=full,gme_top30=gme)
            for m in methods.values():assert sum(m['paid_counts'].values())<=30
            assert initial['paid_counts']==quotas
            if name=='original':
                assert initial==terminal['methods']['static_jump']
                assert full==terminal['methods']['joint_dynamic']
                assert gme==allsel['methods']['gme_fixed_top30']
            variants[name]=dict(restored=restored,methods=methods,pool=pool)
        plans.append(dict(**{k:r[k] for k in ('qid','combined_index','cohort','stratum')},
            question=terminal['question'],timeline=original,variants=variants,
            raw_gme=allsel['methods']['gme_raw_fixed_top30'],original_outcomes=r['outcomes'],
            feedback_valid=terminal['feedback_valid'],no_feedback_reason=terminal['no_feedback_reason']))
    write(OUT/'selections.json',plans)
    write(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),input_hashes=pins))
    write(OUT/'protocol.json',dict(questions=30,budget=30,horizon=36,variants=list(VARIANTS),new_llm_calls=0,
        original_endpoint_reproductions=90,
        intervention='Disable saved text low-match and/or image near-duplicate rejection gates. Exact aliases and all other saved screening decisions remain unchanged; no cascading reclassification.',
        held_fixed=['source rankings','initial quotas','selection weights','initial 2+2','feedback checkpoint','cached feedback source quotas, priorities and stop decisions'],
        qualifications=['Diagnostic sample is outcome-enriched; report its 18 cases separately from 12 hash controls.',
            'Newly eligible candidates have no new LLM feedback labels and retain neutral priority.',
            'Cached feedback describes the original pool. This is an execution ablation, not a fresh end-to-end no-filter policy.',
            'No final answer generation or H200 experiment. Selection decisions sealed before pilot scoring.']))
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        ids={r['qid'] for r in sample}
        gold={q['qid']:q['supporting_context'] for line in f if (q:=json.loads(line))['qid'] in ids}
    def metric(m,g):
        docs={s:set(m['selected_doc_ids'][s]) for s in SOURCES}
        return dict(complete=all(g[s]<=docs[s] for s in SOURCES),
            recall=sum(len(g[s]&docs[s]) for s in SOURCES)/sum(map(len,g.values())),
            selected=sum(m['paid_counts'].values()),counts=m['paid_counts'])
    results=[]
    for p in plans:
        g={s:{e['doc_id'] for e in gold[p['qid']] if e['doc_part']==s} for s in SOURCES}
        result={k:p[k] for k in ('qid','combined_index','cohort','stratum','question')}
        result['variants']={name:dict(methods={m:metric(v,g) for m,v in arm['methods'].items()},
            pool_complete=metric(arm['pool'],g)['complete'],restored_count=len(arm['restored'])) for name,arm in p['variants'].items()}
        result['raw_gme']=metric(p['raw_gme'],g)
        evidence=[]
        for s in SOURCES:
            bydoc={d['doc_id']:d for d in p['timeline'][s]}
            for did in sorted(g[s]):
                d=bydoc.get(did)
                evidence.append(dict(source=s,doc_id=did,rank=None if d is None else d['rank'],
                    title=None if d is None else d['title'],action='outside_horizon' if d is None else d['action'],
                    similarity=None if d is None else d.get('similarity'),max_need_similarity=None if d is None else d.get('max_need_similarity'),
                    selected_by={name:{m:did in arm['methods'][m]['selected_doc_ids'][s] for m in arm['methods']} for name,arm in p['variants'].items()}))
        result['gold_positions']=evidence
        for m,oldname in [('initial_jump','static_jump'),('cached_feedback_continuation','joint_dynamic'),('gme_top30','gme_fixed_top30')]:
            assert result['variants']['original']['methods'][m]['complete']==p['original_outcomes'][oldname]
        results.append(result)
    def summarize(rs):
        out=dict(questions=len(rs),raw_gme_complete=sum(r['raw_gme']['complete'] for r in rs),variants={})
        for name in VARIANTS:
            methods={}
            for m in ('initial_jump','cached_feedback_continuation','gme_top30'):
                vs=[r['variants'][name]['methods'][m] for r in rs]
                methods[m]=dict(complete=sum(v['complete'] for v in vs),mean_recall=sum(v['recall'] for v in vs)/len(rs),
                    mean_selected=sum(v['selected'] for v in vs)/len(rs),
                    wins=sum(r['variants'][name]['methods'][m]['complete'] and not r['variants']['original']['methods'][m]['complete'] for r in rs),
                    losses=sum(not r['variants'][name]['methods'][m]['complete'] and r['variants']['original']['methods'][m]['complete'] for r in rs))
            out['variants'][name]=dict(pool_complete=sum(r['variants'][name]['pool_complete'] for r in rs),methods=methods)
        return out
    summary={k:summarize(rs) for k,rs in [('diagnostic18',[r for r in results if r['stratum']=='filter_availability_loss']),
        ('controls12',[r for r in results if r['stratum']=='hash_control']),('all30_diagnostic_only',results)]}
    write(OUT/'results30.json',results);write(OUT/'summary.json',summary)
    assert all(sha(ROOT/n)==h for n,h in pins.items())
    assert sha(OUT/'selections.json')==load(OUT/'selection-lock.json')['selections_sha256']
    lines=['H36/B30 screening execution ablation; 30 archived questions; zero new LLM calls.',
        '18 outcome-selected filtering failures + 12 hash controls; do not extrapolate pooled percentages.',
        'Initial quotas and cached feedback/checkpoint held fixed. Restored candidates have neutral feedback priority.',
        'Gate ablation preserves other saved screening decisions; not a fresh end-to-end run.']
    for group in summary:
        block=summary[group];lines += ['',group,f"Raw GME complete: {block['raw_gme_complete']}/{block['questions']}",
            'variant | pool complete | initial jump | cached feedback | GME']
        for name,v in block['variants'].items():
            lines.append(name+' | '+str(v['pool_complete'])+' | '+' | '.join(str(v['methods'][m]['complete'])+f" (W{v['methods'][m]['wins']}/L{v['methods'][m]['losses']})" for m in ('initial_jump','cached_feedback_continuation','gme_top30')))
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))

if __name__=='__main__':main()
