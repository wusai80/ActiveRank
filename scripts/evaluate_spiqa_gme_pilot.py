"""Pinned Adaptive-k and GME Top-B on the five SPIQA pilot pools."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from activeprobe.rag_baseline_adapters import Upstream,adaptive_k
from replay_mmqa_budget_10_20_30 import credited_docs
from evaluate_spiqa_selection import score,summarize
OUT=ROOT/'outputs/spiqa-gme-pilot5-20261129'
EASE=ROOT/'outputs/spiqa-ease-pilot5-20261129'
BASE=ROOT/'outputs/spiqa-testc-baselines-20261129'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 enc=load(OUT/'remote-results/encoder-summary.json');proto=load(OUT/'payload/protocol.json')
 assert enc['questions']==5 and enc['protocol_sha256']==sha(OUT/'payload/protocol.json')
 assert enc['runner_sha256']==sha(OUT/'payload/runner.py')
 for n,h in proto['inputs'].items():assert sha(OUT/'payload'/n)==h
 for n,h in enc['terminal_hashes'].items():assert sha(OUT/'remote-results/terminal'/n)==h
 up=Upstream('/tmp/activerank-rag-source-review-20261126');space='gme-qwen2vl2b-official-unit-cosine'
 selections=[]
 for q in load(EASE/'protocol.json')['questions']:
  packet=load(OUT/'remote-results/terminal'/f"P{q['index']:03}.json")
  timeline=load(EASE/'timelines'/f"{q['qid']}.json")
  eligible={r['id'] for rows in timeline.values() for r in rows if r['action']=='read'}
  for pool in ['raw','filtered']:
   candidates=[dict(r,score_space=space) for r in packet['scores'] if pool=='raw' or r['id'] in eligible]
   for b in [10,20,30]:
    sel=adaptive_k(up,candidates,score_space=space,cap=b)
    for name,ids in [('gme_top',sel['ordered_ids'][:b]),('gme_adaptive_k',sel['selected_ids'])]:
     bysource={s:[x for x in ids if x.startswith('T' if s=='text' else 'I')] for s in ['text','image']}
     docs=credited_docs(timeline,bysource,raw=pool=='raw')
     selections.append(dict(qid=q['qid'],method=name+'_'+pool,budget=b,selected_ids=ids,selected_doc_ids=docs))
 write(OUT/'selections.json',selections);write(OUT/'selection-lock.json',dict(selections_sha256=sha(OUT/'selections.json'),encoder_summary_sha256=sha(OUT/'remote-results/encoder-summary.json')))
 gold=load(BASE/'evaluation-gold.json');rows=[]
 for s in selections:
  value=score(sum(s['selected_doc_ids'].values(),[]),gold[s['qid']]);value['selected']=len(s['selected_ids'])
  rows.append(dict(qid=s['qid'],method=s['method'],budget=s['budget'],**value))
 summary=[summarize([r for r in rows if r['method']==m and r['budget']==b],'pilot5',m,b) for m in dict.fromkeys(r['method'] for r in rows) for b in [10,20,30]]
 write(OUT/'results.json',rows);write(OUT/'summary.json',dict(questions=5,engineering_pilot=True,methods=summary,generation_calls=0,encoder=enc,all_selections_sealed_before_scoring=True))
 print(json.dumps([r for r in summary if r['budget']==30],indent=2))
if __name__=='__main__':main()
