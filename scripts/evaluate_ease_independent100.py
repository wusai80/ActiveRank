"""Seal all predeclared B30 controls, then score strict evidence-ID coverage.

No support annotations are accessed by seal(). The matched GME adaptation uses
the same initial needs and cheap screening predicates, globally ordered by GME.
Screening is relative to this arm's own acquired records, as for EASE.
"""
import argparse, gzip, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from activeprobe.rag_baseline_adapters import Upstream, adaptive_k
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.need_conditioned_online import table_keys, entity_key
from activeprobe.text_read_filter import TextScreen
from ease_h800_adapter import first200
from evaluate_gme_baseline131 import paired

RUN=ROOT/'outputs/ease-independent100-run-20261205'
POOL=ROOT/'outputs/ease-independent100-pool-20261205'
RAW=ROOT/'outputs/ease-independent100-gme-20261205'
MATCH=ROOT/'outputs/ease-independent100-gme-matched-20261206'
OUT=ROOT/'outputs/ease-independent100-evaluation-20261206'
SOURCES=('text','image')
load=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert load(p)==d,p;return
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def verify_encoder(folder,protocol):
    enc=load(folder/'encoder-summary.json')
    assert enc['questions']==100 and enc['status']=='complete'
    assert enc['protocol_sha256']==sha(protocol)
    assert enc['runner_sha256']==sha(RAW/'payload/runner.py')
    assert len(enc['terminal_hashes'])==100
    for n,h in enc['terminal_hashes'].items():assert sha(folder/'terminal'/n)==h
    return enc

def pack(ids,lookup):
    assert len(ids)==len(set(ids))<=30
    return dict(selected={s:[i for i in ids if lookup[i]['library']==s] for s in SOURCES},
                docs={s:[lookup[i]['doc_id'] for i in ids if lookup[i]['library']==s] for s in SOURCES})

def matched_selection(q,scored,cats,table,matcher,cfg,docs):
    """Global greedy eligible Top30; no source quotas and no feedback inputs."""
    order={s:[r['doc_id'] for r in sorted(scored,key=lambda r:r['rank']) if r['library']==s] for s in SOURCES}
    a=load(RUN/'initial'/f"{q['qid']}.json");profile=load(RUN/'profiles'/f"{q['qid']}.json")
    notes=profile['notes'];scores={r['id']:max(r['per_need'].values()) for r in profile['scores']}
    prefix,scores=first200(q['question'],order,cats,table,a['parameters'],scores,notes,matcher,cfg)
    old={r['id']:r for rs in prefix.values() for r in rs}
    scope=table_keys(table)
    literal={title_key(c) for row in table['rows'] for c in row if isinstance(c,str) and len(title_key(c))>=3 and any(v.isalpha() for v in title_key(c))}
    qkey=' '+title_key(q['question'])+' ';seen=defaultdict(set)
    for s in SOURCES:
        for did in order[s][:2]:seen[title_key(cats[s][did]['title'][:160])].add(s)
    bound={title_key(t) for h in a['parameters']['hypotheses'].values() for p in h.values() for t in p['entity_titles']}
    protected=set();records=[]
    for row in scored:
        if row['library']!='text':continue
        eid=row['id'];did=row['doc_id'];title=cats['text'][did]['title']
        if eid in old:
            r=old[eid];cues=bool(r.get('scope_match') or r.get('question_match') or r.get('cross_source_match'))
            protect=r.get('reason')=='visible_scope_or_binding_cue' or r.get('protected',False) or cues
            scores.setdefault(eid,r.get('max_need_similarity'))
        else:
            key=title_key(title[:160]);truncated=len(title)>160
            tm=not truncated and key in literal
            qm=bool(key and len(key)>=3 and not truncated and ' '+key+' ' in qkey)
            obs=seen.get(key,set()) if not truncated else set()
            protect=bool(tm or qm or obs or key in bound or entity_key(title) in scope)
        if protect:protected.add(eid)
        records.append(dict(id=eid,content=cats['text'][did]['text']))
    byid={r['id']:r for r in records}
    class Scores(dict):
        def get(self,eid,default=None):
            if eid not in self and int(eid[1:])>200:
                self[eid]=matcher.score(byid[eid]['content'],notes)
            return super().get(eid,default)
    screen=TextScreen(records,['T01','T02'],Scores(scores),protected,near=cfg['text_near'],low=cfg['text_low'])
    lookup={r['id']:r for r in scored};paid=['T01','T02','I01','I02'];trace=[]
    hashes={docs['image:'+lookup[e]['doc_id']]['image_sha256']:e for e in ['I01','I02']}
    for r in sorted(scored,key=lambda r:(-r['score'],r['id'])):
        if len(paid)>=30:break
        eid=r['id']
        if eid in paid:continue
        if r['library']=='text':
            d=screen.decide(eid)
            if d['action']=='read':screen.paid.append(eid)
        else:
            h=docs['image:'+r['doc_id']]['image_sha256']
            d=dict(action='exact_alias',representative=hashes[h]) if h in hashes else dict(action='read')
            if d['action']=='read':hashes[h]=eid
        if d['action']=='read':paid.append(eid)
        trace.append(dict(id=eid,**d))
    return dict(**pack(paid,lookup),screening_trace=trace,adaptation=True)

def seal():
    from run_ease_independent100 import Matcher
    OUT.mkdir(exist_ok=True)
    proto=load(RUN/'protocol.json');lock=load(RUN/'selection-lock.json')
    assert lock['protocol_sha256']==sha(RUN/'protocol.json')
    assert len(lock['files'])==100
    for n,h in lock['files'].items():assert sha(RUN/'h800'/n)==h
    for n,h in proto['input_hashes'].items():assert sha(n)==h,n
    verify_encoder(RAW/'remote-results',RAW/'payload/protocol.json')
    verify_encoder(MATCH/'remote-results',MATCH/'protocol.json')
    mlock=load(MATCH/'preparation-lock.json')
    assert mlock['protocol_sha256']==sha(MATCH/'protocol.json') and mlock['queries_sha256']==sha(MATCH/'questions.json')
    for n,h in mlock['expansion_hashes'].items():assert sha(n)==h
    qs=load(RAW/'payload/questions.json');assert len(qs)==100
    cats={s:{r['id']:r for r in load(POOL/f'{s}-catalog.json')} for s in SOURCES}
    tables=load(RUN/'common-tables.json');docs=load(RAW/'payload/documents.json')
    up=Upstream(ROOT/'upstream/rag-baseline-sources-20261126');matcher=Matcher()
    space='GME-Qwen2-VL-2B@'+load(RAW/'payload/protocol.json')['revision']+':default-instruction:unit-cosine'
    selection_files=[]
    for q in qs:
        target=OUT/'selections'/f"{q['qid']}.json"
        if target.exists():selection_files.append(target);continue
        base=load(RUN/'h800'/f"{q['qid']}.json");methods=dict(base['methods'])
        raw=load(RAW/'remote-results/terminal'/f"P{q['index']:03}.json")
        mat=load(MATCH/'remote-results/terminal'/f"P{q['index']:03}.json")
        assert raw['qid']==mat['qid']==q['qid']
        expected={(('T' if s=='text' else 'I')+f'{i:02}',s,did) for s,ids in q['candidates'].items() for i,did in enumerate(ids,1)}
        for d in [raw,mat]:
            assert len(d['scores'])==1600
            assert {(r['id'],r['library'],r['doc_id']) for r in d['scores']}==expected
        lookup={r['id']:r for r in raw['scores']}
        ak=adaptive_k(up,[dict(r,score_space=space) for r in raw['scores']],score_space=space,cap=30)
        methods['GME_raw_top30']=pack(ak['ordered_ids'][:30],lookup)
        methods['GME_raw_adaptive_k']=pack(ak['selected_ids'],lookup)
        if (RUN/'initial-failures'/f"{q['qid']}.json").exists():
            methods['GME_needs_eligible_top30']=dict(methods['A_equal_prefix'],shared_failure_fallback=True)
        else:
            methods['GME_needs_eligible_top30']=matched_selection(q,mat['scores'],cats,tables[q['qid']],matcher,proto['config'],docs)
        terminal=load(RUN/'terminal'/f"{q['qid']}.json")
        for name,m in methods.items():
            ids=[e for s in SOURCES for e in m['selected'][s]]
            assert len(ids)==len(set(ids))<=30
            assert all(m['docs'][s]==[lookup[e]['doc_id'] for e in m['selected'][s]] for s in SOURCES)
            if not name.startswith('GME_raw'):assert {'T01','T02','I01','I02'}<=set(ids)
        if terminal['failure'] is None:
            for name in ['D_initial_jump','E_ease']:
                assert all(set(terminal['checkpoint_paid'][s])<=set(methods[name]['selected'][s]) for s in SOURCES)
        save(target,dict(qid=q['qid'],index=q['index'],methods=methods,adaptive_natural_k=ak['natural_k'],
            failure=terminal['failure'],feedback_valid=terminal['feedback_valid'],feedback_stop=terminal['feedback_stop'],no_feedback_reason=terminal['no_feedback_reason']))
        selection_files.append(target)
        print(json.dumps(dict(stage='sealed_question',completed=len(selection_files))),flush=True)
    save(OUT/'all-selection-lock.json',dict(files={f.name:sha(f) for f in selection_files},
        evaluator_sha256=sha(Path(__file__)),ease_lock_sha256=sha(RUN/'selection-lock.json'),
        encoder_summaries={str(p):sha(p) for p in [RAW/'remote-results/encoder-summary.json',MATCH/'remote-results/encoder-summary.json']},
        labels_accessed=False,methods=8,questions=100))

def evaluate():
    lock=load(OUT/'all-selection-lock.json');assert lock['evaluator_sha256']==sha(Path(__file__))
    assert len(lock['files'])==100
    for n,h in lock['files'].items():assert sha(OUT/'selections'/n)==h
    sels=sorted([load(OUT/'selections'/n) for n in lock['files']],key=lambda r:r['index'])
    wanted={s['qid'] for s in sels}
    # First access to official evidence labels, after ALL EIGHT arms are sealed.
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in SOURCES}
              for line in f if (q:=json.loads(line))['qid'] in wanted}
    assert set(gold)==wanted and all(all(g.values()) for g in gold.values())
    meta={q['qid']:q['metadata'] for q in load(POOL/'questions.json')}
    candidates={q['qid']:q['candidates'] for q in load(RAW/'payload/questions.json')}
    rows=[]
    for sel in sels:
        g=gold[sel['qid']];details={}
        for name,m in sel['methods'].items():
            hit={s:g[s]&set(m['docs'][s]) for s in SOURCES}
            details[name]=dict(covered=all(hit[s]==g[s] for s in SOURCES),
                source_complete={s:hit[s]==g[s] for s in SOURCES},
                source_recall={s:len(hit[s])/len(g[s]) for s in SOURCES},
                recall=sum(map(len,hit.values()))/sum(map(len,g.values())),
                paid=sum(map(len,m['selected'].values())),source_counts={s:len(m['selected'][s]) for s in SOURCES},
                max_selected_rank={s:max([int(e[1:]) for e in m['selected'][s]],default=0) for s in SOURCES},
                missing={s:sorted(g[s]-hit[s]) for s in SOURCES},scans=m.get('scans'))
        rows.append(dict(qid=sel['qid'],index=sel['index'],question_type=meta[sel['qid']]['type'],
            table_id=meta[sel['qid']]['table_id'],outcomes={n:d['covered'] for n,d in details.items()},details=details,
            pool_covers=all(g[s]<=set(candidates[sel['qid']][s]) for s in SOURCES),
            support_ids={s:sorted(g[s]) for s in SOURCES},failure=sel['failure'],feedback_valid=sel['feedback_valid'],feedback_stop=sel['feedback_stop']))
    names=list(rows[0]['details']);groups=[r['table_id'] for r in rows]
    comparisons=[('E_ease',n) for n in names if n!='E_ease']+[('B_initial_prefix','A_equal_prefix'),('D_initial_jump','C_equal_jump'),('C_equal_jump','A_equal_prefix'),('D_initial_jump','B_initial_prefix')]
    usage=Counter();initial=Counter();feedback=Counter();images=0;time_seconds=0.
    for p in (RUN/'calls').glob('*/validated.json'):
        r=load(p);usage.update(r['usage']);images+=r['opened_images'];time_seconds+=r['wall_seconds']
        (feedback if p.parent.name.startswith('A') else initial).update(r['usage'])
    stats={n:dict(covered=sum(r['outcomes'][n] for r in rows),coverage_percent=sum(r['outcomes'][n] for r in rows),
        mean_paid=float(np.mean([r['details'][n]['paid'] for r in rows])),
        mean_source_counts={s:float(np.mean([r['details'][n]['source_counts'][s] for r in rows])) for s in SOURCES},
        macro_recall=float(np.mean([r['details'][n]['recall'] for r in rows])),
        source_complete={s:sum(r['details'][n]['source_complete'][s] for r in rows) for s in SOURCES},
        macro_source_recall={s:float(np.mean([r['details'][n]['source_recall'][s] for r in rows])) for s in SOURCES}) for n in names}
    summary=dict(questions=100,budget=30,source_horizon=800,metric='Strict complete annotated text+image evidence-ID coverage; NOT answer accuracy',
        methods=stats,paired=[paired(rows,a,b,groups) for a,b in comparisons],
        pool_ceiling=sum(r['pool_covers'] for r in rows),
        by_type={t:dict(questions=sum(r['question_type']==t for r in rows),coverage={n:sum(r['outcomes'][n] for r in rows if r['question_type']==t) for n in names}) for t in sorted({r['question_type'] for r in rows})},
        valid_calls=len(list((RUN/'calls').glob('*/validated.json'))),initial_calls=len(list((RUN/'calls').glob('W*/validated.json'))),feedback_calls=len(list((RUN/'calls').glob('A*/validated.json'))),
        usage=dict(usage),initial_usage=dict(initial),feedback_usage=dict(feedback),native_image_exposures=images,call_wall_seconds=time_seconds,
        initial_failures=sum(bool(r['failure'] and r['failure']['stage']=='initial') for r in rows),
        feedback_valid=sum(bool(r['feedback_valid']) for r in rows),feedback_stops=sum(bool(r['feedback_stop']) for r in rows),
        no_feedback_reasons=dict(Counter(s['no_feedback_reason'] for s in sels if s['no_feedback_reason'])),
        answer_generation_calls=0,new_generation_calls_for_statistics=0,
        qualifications=['Question-disjoint within familiar MMQA corpus; not a second benchmark or official held-out test.',
          'Numerical source quotas are fixed after initial planning; feedback changes priorities/stopping only.',
          'Raw GME uses original question only. Matched GME uses frozen needs, shared paid initial4 and identical cheap screening predicates, evaluated against its own acquired set; this is an adaptation.',
          'B30 is the selected/read record cap, not equal compute. Cheap metadata scans and encoder work are separate.',
          'All100 retained, including two initial failures with shared15+15 fallback. Strict ID coverage gives no alias credit.',
          'Source order retained; non-prefix controls share frozen inputs. Table-cluster CIs do not remove all shared-resource dependence.'])
    save(OUT/'results100.json',rows);save(OUT/'summary.json',summary)
    save(OUT/'completion-audit.json',dict(selection_lock_sha256=sha(OUT/'all-selection-lock.json'),evaluator_sha256=sha(Path(__file__)),
        label_file_sha256=sha(ROOT/'data/mmqa/MMQA_train.jsonl.gz'),all_methods_sealed_before_labels=True,all100_retained=True))
    lines=['Frozen new100 MMQA: B30 / H800',summary['metric'],'', 'Method | Complete/100 | Mean selected | Text complete | Image complete']
    for n,s in stats.items():lines.append(f"{n} | {s['covered']} | {s['mean_paid']:.2f} | {s['source_complete']['text']} | {s['source_complete']['image']}")
    lines+=['','Paired comparisons (first minus second, percentage points):']
    for p in summary['paired']:lines.append(f"{p['first']} vs {p['second']}: {p['difference_pp']:.1f}; wins/losses={p['wins']}/{p['losses']}; table-cluster95={p['table_group_bootstrap95_pp']}")
    lines+=['',*summary['qualifications']]
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(coverage={n:s['covered'] for n,s in stats.items()},pool_ceiling=summary['pool_ceiling'],paired=summary['paired'],calls=summary['valid_calls']),indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['seal','evaluate']);args=ap.parse_args()
    (seal if args.action=='seal' else evaluate)()
