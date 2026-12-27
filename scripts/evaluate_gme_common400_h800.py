"""Matched raw candidate horizons, Top30 total, labels only after plan seal."""
import gzip,hashlib,json
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/mmqa-gme-common400-h800-20261204'
EASE=ROOT/'outputs/mmqa-streaming-scan-limits400-20261204'
load=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 if p.exists():assert load(p)==d,p;return
 p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def text_hash(text):return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()

def main():
 encoder=load(OUT/'remote-results/encoder-summary.json');assert encoder['questions']==400
 assert encoder['protocol_sha256']==sha(OUT/'payload/protocol.json')
 elock=load(EASE/'selection-lock.json');assert elock['protocol_sha256']==sha(EASE/'protocol.json')
 docs=load(OUT/'payload/documents.json');questions=load(OUT/'payload/questions.json');hashes={key:d['image_sha256'] if d['library']=='image' else text_hash(d['content']) for key,d in docs.items()}
 plans=[]
 for q in questions:
  scorepath=OUT/'remote-results/terminal'/f"P{q['index']:03}.json";assert sha(scorepath)==encoder['terminal_hashes'][scorepath.name]
  scored=load(scorepath);assert scored['qid']==q['qid']
  ep=EASE/'selections'/f"{q['qid']}.json";assert sha(ep)==elock['files'][ep.name];e=load(ep)
  arms={}
  for h in [36,200,400,800]:
   rows=[r for r in scored['scores'] if r['rank']<=h];assert len(rows)==2*h
   selected=sorted(rows,key=lambda r:(-r['score'],r['id']))[:30]
   strict={s:{r['doc_id'] for r in selected if r['library']==s} for s in ['text','image']}
   grouped={}
   for s,ids in q['candidates'].items():
    gs=defaultdict(set)
    for did in ids[:h]:gs[hashes[s+':'+did]].add(did)
    grouped[s]={did:others for others in gs.values() for did in others}
   uniform={s:{a for did in ids for a in grouped[s][did]} for s,ids in strict.items()}
   arm=dict(gme=dict(strict_docs={s:sorted(v) for s,v in strict.items()},uniform_docs={s:sorted(v) for s,v in uniform.items()},paid=30,source_counts={s:len(ids) for s,ids in strict.items()},selected_ids=[r['id'] for r in selected]))
   if h!=36:
    m=e['methods'][str(h)];estrict={s:set(ids) for s,ids in m['strict_docs'].items()};euniform={s:sorted({a for did in ids for a in grouped[s][did]}) for s,ids in estrict.items()}
    arm['ease']=dict(strict_docs=m['strict_docs'],uniform_docs=euniform,actual_exposure_alias_docs=m['uniform_docs'],paid=sum(map(len,m['selected'].values())),source_counts={s:len(ids) for s,ids in m['selected'].items()})
   arms[str(h)]=arm
  plans.append(dict(qid=q['qid'],index=q['index'],arms=arms))
 save(OUT/'all-selections.json',plans);save(OUT/'selection-lock.json',dict(sha256=sha(OUT/'all-selections.json'),encoder_summary_sha256=sha(OUT/'remote-results/encoder-summary.json'),ease_lock_sha256=sha(EASE/'selection-lock.json'),evaluator_sha256=sha(Path(__file__))))
 wanted={q['qid'] for q in questions}
 with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
  gold={q['qid']:{s:{e['doc_id'] for e in q['supporting_context'] if e['doc_part']==s} for s in ['text','image']} for line in f if (q:=json.loads(line))['qid'] in wanted}
 results=[]
 for p in plans:
  g=gold[p['qid']];arms={}
  for h,methods in p['arms'].items():
   arms[h]={}
   for name,m in methods.items():
    strict={s:set(v) for s,v in m['strict_docs'].items()};uniform={s:set(v) for s,v in m['uniform_docs'].items()}
    arms[h][name]=dict(strict_complete=all(g[s]<=strict[s] for s in g),uniform_complete=all(g[s]<=uniform[s] for s in g),
     strict_recall=sum(len(g[s]&strict[s]) for s in g)/sum(map(len,g.values())),uniform_recall=sum(len(g[s]&uniform[s]) for s in g)/sum(map(len,g.values())),paid=m['paid'],source_counts=m['source_counts'])
    if name=='ease':arms[h][name]['actual_exposure_alias_complete']=all(g[s]<=set(m['actual_exposure_alias_docs'][s]) for s in g)
  results.append(dict(qid=p['qid'],index=p['index'],arms=arms))
 summary={}
 for h in ['36','200','400','800']:
  methods={}
  for name in results[0]['arms'][h]:
   ds=[r['arms'][h][name] for r in results]
   methods[name]=dict(strict_covered=sum(d['strict_complete'] for d in ds),uniform_exact_covered=sum(d['uniform_complete'] for d in ds),
    strict_recall_percent=100*sum(d['strict_recall'] for d in ds)/400,uniform_recall_percent=100*sum(d['uniform_recall'] for d in ds)/400,
    mean_paid=sum(d['paid'] for d in ds)/400,mean_source_counts={s:sum(d['source_counts'][s] for d in ds)/400 for s in ['text','image']})
   if name=='ease':methods[name]['actual_exposure_alias_covered']=sum(d['actual_exposure_alias_complete'] for d in ds)
  pair={}
  if h!='36':
   for metric in ['strict_complete','uniform_complete']:
    pair[metric]=dict(ease_wins=sum(r['arms'][h]['ease'][metric] and not r['arms'][h]['gme'][metric] for r in results),gme_wins=sum(r['arms'][h]['gme'][metric] and not r['arms'][h]['ease'][metric] for r in results))
  summary[h]=dict(methods=methods,paired=pair)
 assert summary['36']['methods']['gme']['strict_covered']==131
 result=dict(questions=400,budget=30,horizons=summary,encoder=encoder,new_generation_calls=0,
  qualifications=['Same original source rankings and raw per-source horizon; GME selects30 total across modalities.',
   'Strict documentID coverage is primary to avoid unequal alias exposure. Uniform exact credit gives both methods the same raw-horizon equivalence groups; EASE actual scanned-alias metric also retained.',
   'GME query contains original question only, no LLM needs/table; unchanged baseline algorithm. EASE uses existing table/needs and paid checkpoint. Equal candidate access is not equal total compute or information conditioning.',
   '400 previously inspected development queries; evidence coverage only, no generated answers. Encoder costs are real and separate from final context slots.'])
 save(OUT/'results400.json',results);save(OUT/'summary.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
