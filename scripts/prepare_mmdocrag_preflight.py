"""Build full per-document queues and validate released quote IDs; no LLMs/ranking."""
from pathlib import Path
import json,hashlib,collections,zipfile,re
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/mmdocrag-preflight-20261129'
DATA=ROOT/'data/mmdocrag-04b58dbc'
LAY=ROOT/'data/mmdocir-bdcb36ec/layout_content'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def norm(s):return ' '.join(s.split())
def main():
 qs=json.loads((OUT/'sample100.json').read_text());catalog={};source_hashes={};needed=[];excluded=[]
 for doc in sorted({q['doc_name'] for q in qs}):
  p=LAY/(doc+'_layout.jsonl');source_hashes[doc]=sha(p);rows=[json.loads(l) for l in p.open()];c={'text':[],'image':[]}
  for r in rows:
   rec={'id':f"{doc}:layout{r['layout']}",'layout_id':r['layout'],'page_id':r['page_idx'],'type':r['type']}
   if r['type'] in ['text','equation'] and r.get('text','').strip():
    rec['text']=r['text'];c['text'].append(rec)
   elif r['type'] in ['table','image']:
    if not r['img_path'].startswith('layout_images/'):
     excluded.append({'doc_name':doc,'layout_id':r['layout'],'type':r['type'],'img_path':r['img_path'],'reason':'Not present in released MMDocRAG native-image archive; stored in parent text-image archive'});continue
    index=Path(r['img_path']).stem.rsplit('_',1)[1]
    filename=f'images/{doc}_image{index}.jpg';needed.append(filename)
    rec.update(file=str((DATA/filename).relative_to(ROOT)),caption=r.get('table_caption',r.get('img_caption','')),footnote=r.get('table_footnote',r.get('img_footnote','')))
    c['image'].append(rec)
  catalog[doc]=c
 save('excluded-layouts.json',excluded);save('catalog.json',catalog);save('inference-questions.json',[{'qid':str(q['q_id']),'doc_name':q['doc_name'],'question':q['question']} for q in qs])
 save('layout-lock.json',source_hashes)
 # Map every local quote to stable document-layout identity; no fuzzy replacements.
 mappings={};problems=[]
 for q in qs:
  doc=q['doc_name'];lookup={r['layout_id']:(s,r) for s in ['text','image'] for r in catalog[doc][s]};m={}
  for src,k in [('text','text_quotes'),('image','img_quotes')]:
   for x in q[k]:
    found=lookup.get(x['layout_id']);errors=[]
    if not found:errors.append('missing_layout')
    else:
     s,r=found
     if s!=src:errors.append('source_mismatch')
     if r['page_id']!=x['page_id']:errors.append('page_mismatch')
     if src=='text' and norm(r.get('text',''))!=norm(x['text']):errors.append('text_mismatch')
     if src=='image' and not r.get('file','').endswith(x['img_path']):errors.append('image_path_mismatch')
    m[x['quote_id']]={'source':src,'id':found[1]['id'] if found else None,'errors':errors}
    if errors:problems.append({'qid':q['q_id'],'quote_id':x['quote_id'],'errors':errors})
  mappings[str(q['q_id'])]=m
 save('quote-mapping.json',mappings);save('mapping-problems.json',problems)
 save('image-manifest.json',needed)
 save('preparation-summary.json',{'questions':len(qs),'documents':len(catalog),'text_records':sum(len(x['text']) for x in catalog.values()),'image_records':len(needed),'mapping_problems':len(problems),'gold_mapping_problems':sum(bool(mappings[str(q['q_id'])][g]['errors']) for q in qs for g in q['gold_quotes']),'unavailable_visual_layouts':len(excluded),'native_image_status':'pending extraction','llm_calls':0})
 print(json.dumps(json.loads((OUT/'preparation-summary.json').read_text()),indent=2))
 if Path('/tmp/activerank-mmdocrag-images.zip').exists() and zipfile.is_zipfile('/tmp/activerank-mmdocrag-images.zip'):
  with zipfile.ZipFile('/tmp/activerank-mmdocrag-images.zip') as z:
   missing=[n for n in needed if n not in z.namelist()];assert not missing,missing[:5]
   for n in needed:
    target=DATA/n;target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.write_bytes(z.read(n))
  for c in catalog.values():
   for r in c['image']:r['sha256']=sha(ROOT/r['file'])
  save('catalog.json',catalog)
  s=json.loads((OUT/'preparation-summary.json').read_text());s['native_image_status']='extracted';save('preparation-summary.json',s)
  save('candidate-lock.json',{n:sha(OUT/n) for n in ['catalog.json','inference-questions.json','layout-lock.json','sample-lock.json']})
  print('Images extracted and candidate lock sealed.')
if __name__=='__main__':main()
