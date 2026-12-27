"""Freeze30 unexposed official-train questions, then assemble metadata corpus."""
import sys,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import prepare_mmqa_offline256 as inv
from mmqa_gpt_native_transport import write,sha
OUT=ROOT/'outputs/mmqa-fresh30-sample-20261203'
SEED='ease-exact-only-fixed-quota-train30-20261203-v1'
def main():
 assert not OUT.exists();inv.OUT=OUT
 seen,texts,hashes=inv.inventory()
 source=ROOT/'data/mmqa/MMQA_train.jsonl.gz'
 dev=[dict(qid=q['qid'],question=q['question'],metadata={k:q['metadata'][k] for k in ['table_id','text_doc_ids','image_doc_ids','modalities','type']}) for q in inv.records(source)]
 texts|={inv.norm(q['question']) for q in dev if q['qid'] in seen}
 eligible=[q for q in dev if set(q['metadata']['modalities'])=={'text','image'} and q['metadata']['text_doc_ids'] and q['metadata']['image_doc_ids'] and q['qid'] not in seen and inv.norm(q['question']) not in texts]
 eligible.sort(key=lambda q:hashlib.sha256((SEED+':'+q['qid']).encode()).hexdigest())
 chosen=[];unique=set()
 for q in eligible:
  k=inv.norm(q['question'])
  if k in unique:continue
  unique.add(k);chosen.append(dict(q,index=len(chosen)+1))
  if len(chosen)==30:break
 assert len(chosen)==30
 OUT.mkdir();write(OUT/'questions.json',chosen);write(OUT/'inference-questions.json',[{k:q[k] for k in ['index','qid','question']} for q in chosen])
 write(OUT/'sample-lock.json',dict(seed=SEED,split='official_train',selected=30,eligible=len(eligible),qids=[q['qid'] for q in chosen],registered_qids=len(seen),
  questions_sha256=sha(OUT/'questions.json'),source_sha256=sha(source),exposure_input_hashes=hashes,
  selection='Fixed SHA256 order; unique normalized questions; exclude registered prior IDs/text; declared modalities exactly text+image. No rank, support reachability, answers or outcome selection; all30 retained.',
  qualification='Previously unexposed questions within the project, not pretraining-clean or resource-disjoint. All matching dev questions were already exposed; fixed-hash sampling uses remaining unexposed train questions. Corpus expanded using native candidate metadata, never gold support labels.'))
 print(json.dumps(dict(selected=30,eligible=len(eligible),seen=len(seen),split='train')))
if __name__=='__main__':main()
