"""Frozen streaming policy at scan guards200/400/800; B30, no generation.

Candidate features are accessed lazily. Existing <=200 features reproduce the
previous run; new text matching uses the same local frozen MiniLM and notes.
Selections are sealed before gold is opened. No new semantic feedback assumed.
"""
import gzip,hashlib,io,json,sys,time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
import numpy as np
from PIL import Image,ImageOps
from activeprobe.streaming_skip_probe import stream_source,text_feature
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.need_conditioned_online import entity_key,table_keys
from activeprobe.local_need_match import LocalNeedMatcher,MODEL
RUN=ROOT/'outputs/mmqa-best400-run-20261203'
DEEP=ROOT/'outputs/mmqa-common400-deeper-initial-20261202'
PRIOR=ROOT/'outputs/mmqa-streaming-skip400-20261203'
POOL=ROOT/'outputs/mmqa-validation300-pool-20261130'
OUT=ROOT/'outputs/mmqa-streaming-scan-limits400-20261204'
GUARDS=(200,400,800)
load=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p,d):
 p.parent.mkdir(exist_ok=True,parents=True)
 if p.exists():assert load(p)==d,p;return
 tmp=p.with_suffix('.next.json');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)


def status(stage,**extra):
 d=dict(stage=stage,completed=len(list((OUT/'selections').glob('*.json'))),total=400,new_llm_calls=0,updated_unix=time.time(),**extra)
 tmp=OUT/'status.next.json';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'status.json');print(json.dumps(d),flush=True)


class Matcher:
 def __init__(self):
  self.model=None;self.new=0;self.prior_hits=0;self.new_cache_hits=0;self.seconds=0.
  (OUT/'local-embedding-cache').mkdir(exist_ok=True)
 @lru_cache(maxsize=None)
 def encode(self,text):
  key=hashlib.sha256(text.encode()).hexdigest()+'.npy'
  old=DEEP/'local-embedding-cache'/key;new=OUT/'local-embedding-cache'/key
  if old.exists():self.prior_hits+=1;return np.load(old,allow_pickle=False)
  if new.exists():self.new_cache_hits+=1;return np.load(new,allow_pickle=False)
  start=time.perf_counter()
  if self.model is None:self.model=LocalNeedMatcher()
  v=self.model.encode(text);np.save(new,v,allow_pickle=False);self.new+=1;self.seconds+=time.perf_counter()-start
  return v
 def score(self,text,notes):
  d=self.encode(text);return max(float((d@self.encode(n['text']).T).max()) for n in notes)


def main():
 start=time.perf_counter();OUT.mkdir(exist_ok=True)
 proto=load(RUN/'protocol.json');cfg=proto['config'];terminals=load(RUN/'all-selections.json')
 assert sha(RUN/'all-selections.json')==load(RUN/'selection-lock.json')['selections_sha256']
 assert sha(PRIOR/'selections.json')==load(PRIOR/'selection-lock.json')['sha256']
 prior={r['qid']:r for r in load(PRIOR/'selections.json')}
 sources={stem:dict(ranks=load(ROOT/f'outputs/mmqa-{stem}-pool-20261130/rankings.json'),tables=load(ROOT/f'outputs/mmqa-{stem}-run-20261130/common-tables.json')) for stem in ['old100-common400','validation300']}
 cats={s:{r['id']:r for r in load(POOL/f'{s}-catalog.json')} for s in ['text','image']}
 receipts=load(POOL/'image-receipts.json')['files'];hashes=load(DEEP/'canonical-image-hashes.json');matcher=Matcher()
 pins={str(f):sha(f) for f in [Path(__file__),ROOT/'activeprobe/streaming_skip_probe.py',ROOT/'activeprobe/local_need_match.py',ROOT/'activeprobe/cheap_queue_metadata.py',ROOT/'activeprobe/text_read_filter.py',RUN/'protocol.json',RUN/'all-selections.json',PRIOR/'selections.json',DEEP/'canonical-image-hashes.json',POOL/'text-catalog.json',POOL/'image-catalog.json',POOL/'image-receipts.json']}
 for name in ['model.safetensors','config.json','tokenizer.json']:pins[str(MODEL/name)]=sha(MODEL/name)
 for stem in sources:
  for f in [ROOT/f'outputs/mmqa-{stem}-pool-20261130/rankings.json',ROOT/f'outputs/mmqa-{stem}-run-20261130/common-tables.json']:pins[str(f)]=sha(f)
 for t in terminals:
  p=load(RUN/'plans'/f"{t['qid']}.json")
  for f in [RUN/'plans'/f"{t['qid']}.json",DEEP/'selections'/f"{t['qid']}.json"]:pins[str(f)]=sha(f)
  if t['feedback_valid'] and not t['feedback_stop']:
   for sub in ['profiles','initial']:
    f=ROOT/f"outputs/mmqa-{p['cohort']}-run-20261130/{sub}/{t['qid']}.json";pins[str(f)]=sha(f)
 save(OUT/'protocol.json',dict(questions=400,guards=GUARDS,budget=30,new_llm_calls=0,input_hashes=pins,
  rule='Exactly the previous stream_source cue_defer policy. Quotas, paid checkpoint, stops, image exact-only and text0.20/0.95 thresholds frozen. Only compute scan guard changes.',
  features='For <=200 reuse identical cached features including missing-score fail-open. Beyond200 compute the same literal title cues and local MiniLM needs scores lazily. No future contents or gold enter selection.',
  accounting='Selected records plus retained checkpoint <=30 per query. Metadata processed locally. Native images not sent to an LLM. Local matcher inference and preprocessing tracked separately.',
  timing='Observed pass time includes cold feature/cache work; warm replay time isolates selector plus cached feature access and must reproduce outputs. Not an LLM token or latency benchmark.',
  evaluation='Seal all selections first, then use official supports. Report coverage, strictIDs, paired wins/losses, lost cases, depth and records. Development replay only.'))
 @lru_cache(maxsize=None)
 def tf(did):return text_feature(cats['text'][did]['text'])
 def ih(did):
  if did not in hashes:
   receipt=receipts[did];path=Path(receipt['path']);assert sha(path)==receipt['sha256']
   with Image.open(path) as im:
    rgba=ImageOps.exif_transpose(im).convert('RGBA');rgb=Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB');b=io.BytesIO();rgb.save(b,format='PNG')
   hashes[did]=hashlib.sha256(b.getvalue()).hexdigest()
  return hashes[did]
 for t in terminals:
  dest=OUT/'selections'/f"{t['qid']}.json"
  if dest.exists():continue
  p=load(RUN/'plans'/f"{t['qid']}.json");deep=load(DEEP/'selections'/f"{t['qid']}.json");original=prior[t['qid']]['methods']['cue_defer']
  methods={};timings={};feature_counts={};rows_by_id={}
  if original['preserved']:
   methods={str(h):original for h in GUARDS};timings={str(h):dict(observed_seconds=0,warm_seconds=0) for h in GUARDS}
  else:
   oldrun=ROOT/f"outputs/mmqa-{p['cohort']}-run-20261130";a=load(oldrun/'initial'/f"{t['qid']}.json");profile=load(oldrun/'profiles'/f"{t['qid']}.json");notes=profile['notes']
   scores={r['id']:max(r['per_need'].values()) for r in profile['scores']};scores.update({r['id']:max(r['per_need'].values()) for r in deep['new_local_text_scores']})
   ranking=sources[p['cohort']]['ranks'][t['qid']];order=dict(text=ranking['text'],image=ranking['image_clip']);table=sources[p['cohort']]['tables'][t['qid']]
   scope=table_keys(table);literal={title_key(cell) for row in table['rows'] for cell in row if isinstance(cell,str) and len(title_key(cell))>=3 and any(c.isalpha() for c in title_key(cell))}
   qkey=' '+title_key(p['question'])+' ';seen=defaultdict(set)
   for s,ds in order.items():
    for did in ds[:2]:seen[title_key(cats[s][did]['title'][:160])].add(s)
   bound={title_key(title) for hh in a['parameters']['hypotheses'].values() for r in hh.values() for title in r['entity_titles']}
   positive={d['id'] for d in t['response']['candidate_decisions'] if d['decision']=='prioritize'}
   oldrows={r['id']:r for rs in deep['timeline'].values() for r in rs};features={};scores_new=0
   def current_row(s,i):
    eid=('T' if s=='text' else 'I')+f'{i:02}'
    if eid in oldrows:r=oldrows[eid]
    else:
     did=order[s][i-1];title=cats[s][did]['title'];short=title[:160];key=title_key(short);truncated=len(title)>160
     tablematch=not truncated and key in literal;mentioned=bool(key and len(key)>=3 and not truncated and ' '+key+' ' in qkey)
     obs=seen.get(key,set()) if not truncated else set()
     r=dict(id=eid,rank=i,doc_id=did,title=title,scope_match=tablematch or entity_key(title) in scope,question_match=mentioned,cross_source_match=any(x!=s for x in obs),protected=bool(tablematch or mentioned or obs or key in bound))
    rows_by_id[eid]=r;return r
   def records(s):
    for i in range(1,min(max(GUARDS),len(order[s]))+1):yield current_row(s,i)
   def feature(eid):
    nonlocal scores_new
    if eid in features:return features[eid]
    s='text' if eid.startswith('T') else 'image';r=rows_by_id.get(eid) or current_row(s,int(eid[1:]));cues=bool(r.get('scope_match') or r.get('question_match') or r.get('cross_source_match'))
    if s=='image':f=dict(hash=ih(r['doc_id']),source=s)
    else:
     protected=r.get('reason')=='visible_scope_or_binding_cue' or r.get('protected',False) or cues
     score=scores.get(eid,r.get('max_need_similarity'))
     if r['rank']>200 and score is None and not protected:
      score=matcher.score(cats[s][r['doc_id']]['text'],notes);scores[eid]=score;scores_new+=1
     f=dict(tf(r['doc_id']),source=s,need_score=score,protected=protected)
    f['positive_cue']=cues or eid in positive;features[eid]=f;return f
   for h in GUARDS:
    before=len(features);scorebefore=scores_new;beg=time.perf_counter()
    traces={s:stream_source(records(s),p['checkpoint'][s],p['initial_quotas'][s],feature,cfg,'cue_defer',scan_guard=h) for s in ['text','image']}
    elapsed=time.perf_counter()-beg
    beg=time.perf_counter();warm={s:stream_source(records(s),p['checkpoint'][s],p['initial_quotas'][s],feature,cfg,'cue_defer',scan_guard=h) for s in ['text','image']};warmtime=time.perf_counter()-beg;assert warm==traces
    m=dict(selected={s:d['read_ids'] for s,d in traces.items()},scans={s:d['scan_depth'] for s,d in traces.items()},traces=traces,preserved=False)
    assert {s:len(v) for s,v in m['selected'].items()}=={s:len(v) for s,v in original['selected'].items()}
    # Evidence aliases only from currently exposed metadata, evaluated after selection.
    m['strict_docs']={s:sorted(rows_by_id[i]['doc_id'] for i in ids) for s,ids in m['selected'].items()};uniform={s:set(ds) for s,ds in m['strict_docs'].items()}
    for s in ['text','image']:
     selected_hashes={feature(i)['hash'] for i in m['selected'][s]}
     for did in order[s][:max(36,m['scans'][s])]:
      if (ih(did) if s=='image' else tf(did)['hash']) in selected_hashes:uniform[s].add(did)
    m['uniform_docs']={s:sorted(ds) for s,ds in uniform.items()}
    methods[str(h)]=m;timings[str(h)]=dict(observed_seconds=elapsed,warm_seconds=warmtime);feature_counts[str(h)]=dict(new_feature_requests=len(features)-before,new_text_need_scores=scores_new-scorebefore)
   assert methods['200']==original,(t['qid'],'200 replay mismatch')
   # Until the smaller scan guard, irrevocable reads and scan decisions match.
   for lo,hi in [(200,400),(400,800)]:
    for s in ['text','image']:
     first=[x for x in methods[str(lo)]['traces'][s]['trace'] if x.get('phase')!='deferred_fallback']
     second=[x for x in methods[str(hi)]['traces'][s]['trace'] if x.get('phase')!='deferred_fallback' and x['rank']<=lo]
     assert first==second,(t['qid'],s,lo,hi)
  save(dest,dict(qid=t['qid'],index=t['index'],cohort=p['cohort'],methods=methods,timings=timings,feature_counts=feature_counts))
  if len(list((OUT/'selections').glob('*.json')))%10==0:status('selecting',active_index=t['index'],new_local_encodings=matcher.new,elapsed_seconds=round(time.perf_counter()-start,2))
 files=sorted((OUT/'selections').glob('*.json'));assert len(files)==400
 save(OUT/'selection-lock.json',dict(files={f.name:sha(f) for f in files},protocol_sha256=sha(OUT/'protocol.json')))
 save(OUT/'canonical-image-hashes.json',hashes)
 save(OUT/'execution.json',dict(wall_seconds=time.perf_counter()-start,new_local_encodings=matcher.new,prior_embedding_hits=matcher.prior_hits,new_cache_hits=matcher.new_cache_hits,local_model_seconds=matcher.seconds,new_llm_calls=0))
 status('selections_sealed')
 # Gold is opened only here, after all selector outputs have been sealed.
 rows=[load(f) for f in files];wanted={r['qid'] for r in rows}
 with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
  gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']} for line in f if (q:=json.loads(line))['qid'] in wanted}
 results=[]
 for row in rows:
  g=gold[row['qid']];metrics={}
  for h,m in row['methods'].items():
   ds={s:set(v) for s,v in m['uniform_docs'].items()};strict={s:set(v) for s,v in m['strict_docs'].items()}
   metrics[h]=dict(complete=all(g[s]<=ds[s] for s in g),strict_complete=all(g[s]<=strict[s] for s in g),recall=sum(len(g[s]&ds[s]) for s in g)/sum(map(len,g.values())),paid=sum(map(len,m['selected'].values())),
    metadata_records=sum(max(36,v) for v in m['scans'].values()),max_scan=max(m['scans'].values()),selected_beyond200=sum(int(eid[1:])>200 for ids in m['selected'].values() for eid in ids))
  results.append(dict(qid=row['qid'],index=row['index'],cohort=row['cohort'],metrics=metrics))
 def stats(rs):
  res={}
  for h in map(str,GUARDS):
   ms=[r['metrics'][h] for r in rs];base=[r['metrics']['200'] for r in rs]
   res[h]=dict(covered=sum(m['complete'] for m in ms),strict_covered=sum(m['strict_complete'] for m in ms),macro_recall_percent=100*sum(m['recall'] for m in ms)/len(ms),mean_paid=sum(m['paid'] for m in ms)/len(ms),
    wins_vs200=sum(m['complete'] and not b['complete'] for m,b in zip(ms,base)),losses_vs200=sum(b['complete'] and not m['complete'] for m,b in zip(ms,base)),mean_metadata_records=sum(m['metadata_records'] for m in ms)/len(ms),hit_guard_queries=sum(m['max_scan']>=int(h) for m in ms),records_selected_beyond200=sum(m['selected_beyond200'] for m in ms))
  return res
 timing={str(h):dict(observed_seconds=sum(r['timings'][str(h)]['observed_seconds'] for r in rows),warm_seconds=sum(r['timings'][str(h)]['warm_seconds'] for r in rows)) for h in GUARDS}
 summary=dict(all400=stats(results),cohorts={c:stats([r for r in results if r['cohort']==c]) for c in ['old100-common400','validation300']},timings=timing,execution=load(OUT/'execution.json'),new_llm_calls=0,
  interpretation='Only scan guard changes. Same per-query source counts, checkpoints and cached stop decisions; prior200 reproduced exactly. Coverage is not answer accuracy. All400 are previously exposed development cases.')
 assert summary['all400']['200']['covered']==228
 save(OUT/'results400.json',results);save(OUT/'summary.json',summary)
 save(OUT/'regressions.json',[dict(qid=r['qid'],index=r['index'],outcomes=r['metrics']) for r in results if any(r['metrics']['200']['complete'] and not r['metrics'][str(h)]['complete'] for h in [400,800])])
 status('complete',summary=summary)


if __name__=='__main__':main()
