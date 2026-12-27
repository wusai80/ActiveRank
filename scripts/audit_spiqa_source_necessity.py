"""Prepare reproducible evidence packs for qualitative source-sufficiency review.
No retrieval outcomes or model calls are used. Judgments are recorded separately.
"""
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/spiqa-source-necessity20-20261129'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    sample_path = ROOT / 'outputs/spiqa-testc-preflight-20261129/validation100.json'
    raw_path = ROOT / 'data/spiqa-testc-1774b715/SPIQA_testC.json'
    catalog_path = ROOT / 'outputs/spiqa-testc-preflight-20261129/paper-catalog.json'
    sample = json.loads(sample_path.read_text())[:20]
    raw = json.loads(raw_path.read_text())
    catalog = json.loads(catalog_path.read_text())
    OUT.mkdir(exist_ok=True)
    protocol = dict(sample_rule='First 20 of the pre-existing fixed-hash validation100; no selection by EASE outcomes, supports, or modality requirements.',
        sample_qids=[q['qid'] for q in sample], sample_sha256=sha(sample_path), metadata_sha256=sha(raw_path),
        text_source='All released prose paragraphs and section headings; no visual captions/previews.',
        image_source='Native figures/table images and their own captions; no paper prose.',
        criterion='An explicit sufficient answer witness in either source disproves strict joint necessity. Failure to find one does not establish necessity.',
        review='Qualitative current-assistant audit with reference answers visible, not blind source ablation or independent adjudication.',
        scope='Within-paper source sufficiency, independent of budget, retrievability, rank, or actual selected context.',
        old_pilot_cases=5, new_cases=15, new_external_model_calls=0,
        caveat='Both sources here are prose and visual records of the same scientific paper, not independent document collections.')
    protocol_path=OUT/'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol
    else:
        protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
    packs=[]
    for n,q in enumerate(sample,1):
        p=raw[q['paper_id']]; c=catalog[q['paper_id']]
        i=[str(k) for k in p['question_key']].index(q['qid'].split(':')[1])
        packs.append(dict(index=n,**q,title=p['paper_title'],reference=p['answer'][i],
            referred_visuals=p['referred_figures_tables'][i],text=c['text'],image=c['image']))
    (OUT/'evidence-packs.json').write_text(json.dumps(packs,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(OUT),questions=len(packs),unique_papers=len({q['paper_id'] for q in sample}),external_model_calls=0)))
if __name__=='__main__': main()
