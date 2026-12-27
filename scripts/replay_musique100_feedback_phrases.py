"""Zero-call frozen-feedback repair and notes-only ablation; original scores untouched."""
import argparse,json
from collections import Counter
from pathlib import Path
import run_musique_full_ease100_20261205 as exp
import musique_feedback_phrase_continuation as fixed
from diagnose_musique100_selection_limits import CachedMatcher

ROOT=exp.ROOT;OUT=ROOT/'outputs/musique100-feedback-state-repair-v3'
load,save,sha=exp.load,exp.save,exp.sha
VARIANTS=('notes_only','notes_and_cues')

def prepare():
    assert not OUT.exists()
    sample=load(exp.OUT/'sample.json');save(OUT/'sample.json',sample)
    files=[Path(__file__),Path(fixed.__file__),ROOT/'activeprobe/feedback_cue_state.py',ROOT/'activeprobe/feedback_phrase_state.py',ROOT/'tests/test_feedback_phrase_state.py',
      ROOT/'activeprobe/streaming_skip_probe.py',ROOT/'activeprobe/text_read_filter.py',
      ROOT/'activeprobe/cheap_queue_metadata.py',ROOT/'activeprobe/local_need_match.py',
      ROOT/'scripts/musique_full_ease_engine.py',ROOT/'scripts/diagnose_musique100_selection_limits.py',
      ROOT/'tests/test_feedback_cue_state.py',OUT/'sample.json',exp.OUT/'summary.json',exp.OUT/'results.json']
    for q in sample:
        root=exp.OLD if q['index']<=30 else exp.NEW;name=f"M{q['index']:02}.json"
        files.extend(root/sub/name for sub in ('terminal','plans','initial'))
    save(OUT/'protocol.json',dict(n=100,budget=30,scan_horizon=800,variants=list(VARIANTS),new_llm_calls=0,
      unchanged='Initial needs and parameters, H36 allocation, initial numerical quotas, checkpoint8, all paid charges, early stops, low-match0.20 and near-duplicate0.95 thresholds, original queues and corpus.',
      repair='Use feedback open/conflicted explicit relations as source-scoped notes, invalidate old need-score cache; grounded whole-name phrase cues shared by an active relation, a cited feedback claim and its paid body can promote current candidate titles across sources.',
      grounding='Lexical provenance only, not an entailment guarantee or exclusive entity commitment. No future titles/bodies used to construct cues. Same positive-cue protection semantics as the existing selector.',
      schema_alignment='Match cached feedback to original requirement span/kind; preserve original IDs. Ignore added requirements; retain original notes for missing or ambiguous matches. V1 stopped before scoring due to schema equality. V2 single-token cues regressed20/100; V3 keeps complete name spans and changes no numerical thresholds. V2 remains archived.',
      limitations='Exploratory cached-feedback repair on exposed100, not independent confirmation; no new answer generation. Scores computed after both variants are sealed. Do not tune on results.',
      inputs={str(f):sha(f) for f in files}))
    print(json.dumps(dict(stage='prepared',n=100,new_llm_calls=0)),flush=True)

def verify():
    p=load(OUT/'protocol.json')
    for f,h in p['inputs'].items():assert sha(f)==h,f
    return p

def replay():
    p=verify();exp.configure();matcher=CachedMatcher()
    corpus,_,ranks=exp.base.prior.resources();cfg=load(exp.NEW/'protocol.json')['config']
    checked=0
    for q in load(OUT/'sample.json'):
        target=OUT/'terminal'/f"M{q['index']:03}.json"
        if target.exists():continue
        root=exp.OLD if q['index']<=30 else exp.NEW;name=f"M{q['index']:02}.json"
        old=load(root/'terminal'/name);plan=load(root/'plans'/name);initial=load(root/'initial'/name)
        rows=exp.base.engine.records(q['question'],{s:ranks[s][q['corpus_query_index']].tolist() for s in exp.base.SOURCES},corpus)
        unchanged=old['feedback_response'] is None or old['feedback_stop'] is True
        methods={};traces={}
        for variant in VARIANTS:
            if unchanged:methods[variant]=old['methods']['full_ease'];continue
            t=fixed.continuation(q['question'],rows,plan,initial,old['feedback_response'],cfg,matcher,promote_cues=variant=='notes_and_cues')
            m=exp.base.engine.materialize(rows,t['selected'],t['quotas'],t['scans'])
            assert t['quotas']==plan['quotas'] and m['paid']<=30
            for s in exp.base.SOURCES:
                assert set(plan['checkpoint'][s])<=set(t['selected'][s])
                assert len(t['selected'][s])<=plan['quotas'][s]
            for s,cs in t['feedback_state']['cues'].items():
                for word,items in cs.items():
                    for item in items:
                        for origin in item['provenance']:
                            assert set(origin['evidence_ids'])<=set(t['feedback_state']['paid_evidence_ids'])
            methods[variant]=m;traces[variant]=t;checked+=1
        if unchanged:assert all(m==old['methods']['full_ease'] for m in methods.values())
        save(target,dict(**q,unchanged_stopped_or_no_feedback=unchanged,methods=methods))
        save(OUT/'traces'/f"M{q['index']:03}.json",traces)
        if q['index']%10==0:print(json.dumps(dict(stage='replaying',completed=q['index'],new_llm_calls=0)),flush=True)
    files=sorted((OUT/'terminal').glob('*.json'));assert len(files)==100
    verify()
    save(OUT/'selection-lock.json',dict(protocol_sha256=sha(OUT/'protocol.json'),files={str(f):sha(f) for f in files},
      traces={str(f):sha(f) for f in (OUT/'traces').glob('*.json')}))
    print(json.dumps(dict(stage='selections_sealed',n=100,new_llm_calls=0)),flush=True)

def evaluate():
    verify();lock=load(OUT/'selection-lock.json');assert lock['protocol_sha256']==sha(OUT/'protocol.json')
    for group in ('files','traces'):
        for f,h in lock[group].items():assert sha(f)==h
    corpus,_,_=exp.base.prior.resources();lookup={(d['title'],d['text']):i for i,d in enumerate(corpus)}
    old={r['index']:r for r in load(exp.OUT/'results.json')};gold={}
    raw=ROOT/'data/musique-official-v1/musique_ans_v1.0_dev.jsonl'
    assert sha(raw)==load(exp.base.AUDIT/'protocol.json')['data_sha256']
    for line in raw.open():
        r=json.loads(line);gold[r['id']]={lookup[(d['title'],d['paragraph_text'])] for d in r['paragraphs'] if d['is_supporting']}
    rows=[]
    for f in sorted(lock['files']):
        r=load(f);g=gold[r['qid']]
        for m in r['methods'].values():
            ds={d for v in m['docs'].values() for d in v};m.update(complete=g<=ds,recall=len(g&ds)/len(g))
        rows.append(r)
    from scipy.stats import binomtest
    summaries={}
    for cohort,rr in [('old30',rows[:30]),('new70',rows[30:]),('all100',rows)]:
        stats={}
        for variant in VARIANTS:
            wins=[r['index'] for r in rr if r['methods'][variant]['complete'] and not old[r['index']]['methods']['full_ease']['complete']]
            losses=[r['index'] for r in rr if not r['methods'][variant]['complete'] and old[r['index']]['methods']['full_ease']['complete']]
            stats[variant]=dict(complete=sum(r['methods'][variant]['complete'] for r in rr),n=len(rr),
              mean_recall=sum(r['methods'][variant]['recall'] for r in rr)/len(rr),mean_paid=sum(r['methods'][variant]['paid'] for r in rr)/len(rr),
              wins=wins,losses=losses,mcnemar_p=binomtest(len(wins),len(wins)+len(losses)).pvalue if wins or losses else 1.)
        summaries[cohort]=stats
    promoted_questions=sum(bool(load(f).get('notes_and_cues',{}).get('matched_title_cues')) for f in lock['traces'])
    summary=dict(cohorts=summaries,new_llm_calls=0,promoted_cue_questions=promoted_questions,
      stopped_trajectories_unchanged=sum(r['unchanged_stopped_or_no_feedback'] for r in rows),exploratory=True)
    save(OUT/'results.json',rows);save(OUT/'summary.json',summary)
    report=['# Feedback-state propagation repair: frozen-feedback replay','',
      'Exploratory replay of exposed100 MuSiQue questions; zero new LLM calls. The official original22/100 result is unchanged. B30, H800, initial quotas, paid checkpoint and early stopping remain unchanged.',
      '', '| Method | Old30 | New70 | All100 | Mean selected |','|---|---:|---:|---:|---:|',
      '| Original EASE | 8 | 14 | 22 | 28.12 |']
    for variant in VARIANTS:
        s=summaries['all100'][variant]
        report.append(f"| {variant} | {summaries['old30'][variant]['complete']} | {summaries['new70'][variant]['complete']} | {s['complete']} | {s['mean_paid']:.2f} |")
    report+=['| GME Top30 (unchanged) | 9 | 23 | 32 | 30.00 |','',
      'Notes-only updates unresolved relations and invalidates stale semantic scores. Notes-and-cues also promotes current candidate titles using whole-name phrase cues shared by unresolved relations, cited feedback claims and their paid bodies. This is a lexical grounding check, not trained NER or semantic entailment. Original positive-cue filtering exemptions apply; exact duplicate checks remain active.',
      '',json.dumps(summary,indent=2),'',
      'No new requirements, per-question rules, global tail reranking or quota changes were introduced. All variants were selected and sealed before opening gold for this replay. However, this repair was motivated by exposed failures, so improvements require future independent validation. Earlier stopping errors cannot be repaired in this ablation.']
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','replay','evaluate']);a=p.parse_args()
    {'prepare':prepare,'replay':replay,'evaluate':evaluate}[a.phase]()
