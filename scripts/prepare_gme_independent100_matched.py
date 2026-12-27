"""Freeze the predeclared needs-expanded encoder control, without reading labels."""
import json, hashlib, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'outputs/ease-independent100-gme-20261205/payload'
RUN=ROOT/'outputs/ease-independent100-run-20261205'
OUT=ROOT/'outputs/ease-independent100-gme-matched-20261206'
load=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=False)
    qs=load(RAW/'questions.json'); failures=[]; expansion_hashes={}
    for q in qs:
        p=RUN/'gme-expanded-queries'/f"{q['qid']}.json"
        if p.exists():
            d=load(p);assert d['qid']==q['qid'];q['question']=d['query'];expansion_hashes[str(p)]=sha(p)
        else:
            assert (RUN/'initial-failures'/f"{q['qid']}.json").exists()
            failures.append(q['qid'])
    (OUT/'questions.json').write_text(json.dumps(qs,ensure_ascii=False)+'\n')
    p=load(RAW/'protocol.json')
    p['inputs']['questions.json']=sha(OUT/'questions.json')
    p['query']='Frozen original question plus initial non-computation evidence requirements; original question for initial failures.'
    p['control']='Adaptation; same observed initial four records retained and paid; then greedy globally ranked eligible candidates until B30. Initial failures use shared raw15+15.'
    (OUT/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n')
    shutil.copyfile(RAW/'runner.py',OUT/'runner.py')
    (OUT/'preparation-lock.json').write_text(json.dumps(dict(protocol_sha256=sha(OUT/'protocol.json'),queries_sha256=sha(OUT/'questions.json'),runner_sha256=sha(OUT/'runner.py'),initial_failures=failures,expansion_hashes=expansion_hashes,labels_accessed=False),indent=2)+'\n')
    print(json.dumps(dict(questions=len(qs),expanded=len(expansion_hashes),shared_fallbacks=len(failures),new_generation_calls=0)))

if __name__=='__main__':main()
