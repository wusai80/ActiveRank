"""No-generation causal streaming probe on the frozen400 checkpoint states."""
import gzip,json,hashlib,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from activeprobe.streaming_skip_probe import stream_source,text_feature
from activeprobe.aggregate_once import continue_selection
RUN=ROOT/'outputs/mmqa-best400-run-20261203'
DEEP=ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
OUT=ROOT/'outputs/mmqa-streaming-skip400-20261203'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')


def main():
 assert not OUT.exists();OUT.mkdir()
 proto=load(RUN/'protocol.json');cfg=proto['config'];terminals=load(RUN/'all-selections.json')
 assert sha(RUN/'all-selections.json')==load(RUN/'selection-lock.json')['selections_sha256']
 hashes=load(DEEP/'canonical-image-hashes.json')
 texts={r['id']:r['text'] for r in load(ROOT/'outputs/mmqa-validation300-pool-20261130/text-catalog.json')}
 save(OUT/'protocol.json',dict(questions=400,paid_budget=30,per_source_scan_guard=200,new_llm_calls=0,
  policies=['baseline_h36','positive_feedback_h36','screen_only','cue_defer'],
  preserved='Initial source quotas, already-paid checkpoint records, existing initial/feedback stops and failures. No new LLM semantic observations claimed.',
  screen='Exact payload duplicates against already paid records; text near-overlap0.95 with critical-token guard and cached initial-need similarity below0.20 for unprotected texts. No approximate-image discard or title-only image redundancy.',
  cue_defer='Read current candidate if frozen positive LLM priority or current native metadata scope/question/observed-entity cue; otherwise buffer as uncertain. At scan guard, fill from buffer in original rank order after rechecking against paid evidence.',
  causality='One candidate at a time; no global suffix sort or score comparison. Subsequent records are not inspected after quota fills. Current-source paid set is the only redundancy reference.',
  scope='Continuation replay from oldH36 checkpoints; this does not validate a new online LLM-feedback loop. Cached initial local need scores are reused; missing scores fail open.',
  alias_credit='Exact aliases credited only among previously visibleH36 metadata and newly scanned prefix. Never credit aliases from an unscanned tail.',
  limitation='All400 development queries; outputs sealed before reading support labels. scan_guard200 is reported as computation limit, not future access or paid-read budget.',
  input_hashes={str(RUN/'all-selections.json'):sha(RUN/'all-selections.json'),str(Path(__file__)):sha(Path(__file__)),str(ROOT/'activeprobe/streaming_skip_probe.py'):sha(ROOT/'activeprobe/streaming_skip_probe.py')}))
 selections=[];input_hashes={};features_cache={}
 for t in terminals:
  path=RUN/'plans'/f"{t['qid']}.json";p=load(path);input_hashes[str(path)]=sha(path)
  path=DEEP/'selections'/f"{t['qid']}.json";deep=load(path);input_hashes[str(path)]=sha(path)
  rows=deep['timeline'];assert all(len(rs)==200 for rs in rows.values())
  byid={r['id']:r for rs in rows.values() for r in rs}
  base=t['methods']['ease'];basereads={s:base['details'][s]['read_ids'] for s in rows}
  methods={'baseline_h36':dict(selected=basereads,scans={s:36 for s in rows},traces={},preserved=True)}
  if not t['feedback_valid'] or t['feedback_stop']:
   for name in ['positive_feedback_h36','screen_only','cue_defer']:methods[name]=methods['baseline_h36']
  else:
   cp=p['checkpoint'];more={s:p['initial_quotas'][s]-len(cp[s]) for s in cp}
   positive=[d for d in t['response']['candidate_decisions'] if d['decision']=='prioritize'];positive_ids={d['id'] for d in positive}
   neutral=continue_selection(p['timeline'],cp,more,positive,cfg)
   methods['positive_feedback_h36']=dict(selected={s:neutral['details'][s]['read_ids'] for s in rows},scans={s:36 for s in rows},traces={},preserved=False)
   profilepath=ROOT/f"outputs/mmqa-{p['cohort']}-run-20261130/profiles/{t['qid']}.json"
   profile=load(profilepath);input_hashes[str(profilepath)]=sha(profilepath)
   scores={r['id']:max(r['per_need'].values()) for r in profile['scores']}
   scores.update({r['id']:max(r['per_need'].values()) for r in deep['new_local_text_scores']})
   accessed={};missing_scores=set()
   def feature(eid):
    if eid in accessed:return accessed[eid]
    r=byid[eid];source='text' if eid.startswith('T') else 'image'
    cues=bool(r.get('scope_match') or r.get('question_match') or r.get('cross_source_match'))
    if source=='image':f=dict(hash=hashes[r['doc_id']],source=source)
    else:
     did=r['doc_id']
     if did not in features_cache:features_cache[did]=text_feature(texts[did])
     score=scores.get(eid,r.get('max_need_similarity'))
     protected=r.get('reason')=='visible_scope_or_binding_cue' or cues
     if score is None and not protected:missing_scores.add(eid)
     f=dict(features_cache[did],source=source,need_score=score,protected=protected)
    f['positive_cue']=cues or eid in positive_ids;accessed[eid]=f;return f
   for mode in ['screen_only','cue_defer']:
    traces={s:stream_source(iter(rows[s]),cp[s],p['initial_quotas'][s],feature,cfg,mode,scan_guard=200) for s in rows}
    methods[mode]=dict(selected={s:d['read_ids'] for s,d in traces.items()},scans={s:d['scan_depth'] for s,d in traces.items()},traces=traces,preserved=False)
   diagnostics=dict(unique_features_accessed=len(accessed),missing_need_scores_fail_open=sorted(missing_scores))
  diagnostics=locals().get('diagnostics',{}) if not methods['screen_only']['preserved'] else {}
  groups={}
  for source,rs in rows.items():
   byhash=defaultdict(list)
   visible=max(36,max(m['scans'][source] for m in methods.values()))
   for r in rs:
    if r['rank']<=visible:byhash[hashes[r['doc_id']] if source=='image' else text_feature(texts[r['doc_id']])['hash']].append(r)
   groups[source]=byhash
  for name,m in methods.items():
   assert sum(map(len,m['selected'].values()))<=30
   assert all(len(m['selected'][s])<=len(basereads[s]) for s in rows)
   strict={s:{byid[eid]['doc_id'] for eid in ids} for s,ids in m['selected'].items()}
   uniform={s:set(ds) for s,ds in strict.items()}
   for source,gs in groups.items():
    visible=max(36,m['scans'][source])
    for members in gs.values():
     if any(r['doc_id'] in strict[source] for r in members):uniform[source].update(r['doc_id'] for r in members if r['rank']<=visible)
   m.update(strict_docs={s:sorted(ds) for s,ds in strict.items()},uniform_docs={s:sorted(ds) for s,ds in uniform.items()})
  selections.append(dict(qid=t['qid'],index=t['index'],cohort=p['cohort'],methods=methods,feature_diagnostics=diagnostics))
  if len(selections)%100==0:print('Selected',len(selections),flush=True)
 save(OUT/'selections.json',selections);save(OUT/'selection-lock.json',dict(sha256=sha(OUT/'selections.json'),input_hashes=input_hashes))
 wanted={r['qid'] for r in selections}
 with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
  gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']} for line in f if (q:=json.loads(line))['qid'] in wanted}
 results=[]
 for r in selections:
  g=gold[r['qid']];out={}
  eval_rows=load(DEEP/'selections'/f"{r['qid']}.json")['timeline']
  eval_docs={s:{x['id']:x['doc_id'] for x in rows} for s,rows in eval_rows.items()}
  for name,m in r['methods'].items():
   ds={s:set(v) for s,v in m['uniform_docs'].items()};st={s:set(v) for s,v in m['strict_docs'].items()}
   out[name]=dict(complete=all(g[s]<=ds[s] for s in g),strict_complete=all(g[s]<=st[s] for s in g),
    recall=sum(len(g[s]&ds[s]) for s in g)/sum(map(len,g.values())),paid=sum(map(len,m['selected'].values())),
    max_scanned=max(m['scans'].values()),scanned_total=sum(max(36,v) for v in m['scans'].values()),
    selected_beyond36=sum(byrank>36 for ids in m['selected'].values() for eid in ids if (byrank:=int(eid[1:]))),
    skipped_gold={a:sum(x['id'] not in m['selected'][s] and eval_docs[s][x['id']] in g[s] for s,tr in m['traces'].items() for x in tr['trace'] if x['action']==a) for a in ['exact_alias','near_discard','low_match_discard','defer_unknown']})
  results.append(dict(qid=r['qid'],index=r['index'],cohort=r['cohort'],methods=out))
 def summarize(rs):
  out={}
  for name in rs[0]['methods']:
   vals=[r['methods'][name] for r in rs];base=[r['methods']['baseline_h36'] for r in rs]
   out[name]=dict(covered=sum(v['complete'] for v in vals),strict_covered=sum(v['strict_complete'] for v in vals),
    macro_recall_percent=100*sum(v['recall'] for v in vals)/len(vals),mean_paid=sum(v['paid'] for v in vals)/len(vals),
    wins=sum(v['complete'] and not b['complete'] for v,b in zip(vals,base)),losses=sum(b['complete'] and not v['complete'] for v,b in zip(vals,base)),
    mean_metadata_records=sum(v['scanned_total'] for v in vals)/len(vals),queries_scanned_beyond36=sum(v['max_scanned']>36 for v in vals),
    queries_hit_scan_guard=sum(v['max_scanned']>=200 for v in vals),records_selected_beyond36=sum(v['selected_beyond36'] for v in vals),
    skipped_gold_occurrences={a:sum(v['skipped_gold'][a] for v in vals) for a in vals[0]['skipped_gold']})
  return out
 summary=dict(all400=summarize(results),cohorts={c:summarize([r for r in results if r['cohort']==c]) for c in ['old100-common400','validation300']},new_llm_calls=0,
  qualification='Offline causal continuation replay; no new LLM reading or answer accuracy. Metadata compute is counted separately from selected-record slots. Gold skip diagnostics may count an exact alias whose payload was paid under another ID.')
 assert summary['all400']['baseline_h36']['covered']==152
 assert summary['all400']['positive_feedback_h36']['covered']==155
 save(OUT/'results400.json',results);save(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
