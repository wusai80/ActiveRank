"""Verify shared selector against sealed pilot decisions without loading labels."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),'/private/tmp/activerank-wide-eval-deps-20261124']
import run_ease_attribution_20261204 as a
from ease_frozen_stream_selector import select
from activeprobe.cheap_queue_metadata import title_key
OUT=ROOT/'outputs/ease-quota-fresh30-selector-verification-20261204'
OUT.mkdir(exist_ok=True)
PILOT=ROOT/'outputs/ease-explicit-quota-pilot12-20261204'
cfg=a.load(a.RUN/'protocol.json')['config'];qs={q['qid']:q for q in a.load(a.GME/'payload/questions.json')}
cats={s:{r['id']:r for r in a.load(a.POOL/f'{s}-catalog.json')} for s in a.SOURCES}
hashes=a.load(a.OUT/'canonical-image-hashes.json');matcher=a.Matcher();checks=[]
for f in sorted((PILOT/'terminal').glob('*.json')):
 r=a.load(f);qid=r['qid'];old=ROOT/f"outputs/mmqa-{r['cohort']}-run-20261130"
 init=a.load(old/'initial'/f'{qid}.json');notes=a.load(old/'profiles'/f'{qid}.json')['notes'];table=a.load(old/'common-tables.json')[qid]
 bound={title_key(t) for hh in init['parameters']['hypotheses'].values() for v in hh.values() for t in v['entity_titles']}
 got=select(qs[qid]['question'],qs[qid]['candidates'],cats,table,[n['text'] for n in notes],bound,{n:v['quotas'] for n,v in r['arms'].items()},cfg,matcher,hashes.__getitem__)
 for name in got:assert got[name]['docs']==r['arms'][name]['docs'],(qid,name)
 checks.append(dict(qid=qid,methods=len(got)))
assert matcher.new==0
v=dict(questions=len(checks),method_query_checks=sum(c['methods'] for c in checks),no_labels_read=True,new_llm_calls=0,new_encodings=0,selector_sha256=a.sha(ROOT/'scripts/ease_frozen_stream_selector.py'),pilot_selection_lock_sha256=a.sha(PILOT/'selection-lock.json'),checks=checks)
a.save(OUT/'verification.json',v);print(json.dumps({k:v for k,v in v.items() if k!='checks'}))
