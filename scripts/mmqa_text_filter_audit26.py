"""Text duplicate / all-needs-low-match ablations using local MiniLM only."""
from functools import cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from activeprobe.text_read_filter import fill_text
from activeprobe.cheap_queue_metadata import title_key
import mmqa_single_grok_scale36 as engine

SOURCE = ROOT / 'outputs/mmqa-gpt-b30-h36-screened26-20261123'
OUT = ROOT / 'outputs/mmqa-text-filter-audit26-20261124'
MODEL = Path('/Users/wusai/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42')
load, write, sha, tree = engine.load, engine.write, engine.sha, engine.tree
POLICIES = {'exact_only': (None,None), 'near_0.95': (.95,None),
            'low_0.15': (None,.15), 'low_0.25': (None,.25),
            'near_0.95_low_0.15': (.95,.15), 'near_0.95_low_0.25': (.95,.25)}


def main():
    OUT.mkdir(exist_ok=False)
    p = load(SOURCE / 'protocol.json'); ranks = load(SOURCE / 'rankings.json')
    catalog = {r['id']: r for r in load(engine.POOL / 'text-catalog.json')}
    files = [Path(__file__), ROOT / 'activeprobe/text_read_filter.py', SOURCE / 'protocol.json',
             SOURCE / 'rankings.json', engine.POOL / 'text-catalog.json',
             MODEL / 'model.safetensors', MODEL / 'tokenizer.json', MODEL / 'config.json',
             MODEL / '1_Pooling/config.json', MODEL / 'sentence_bert_config.json']
    files += list((SOURCE / 'initial').glob('*.json'))
    hashes = {str(f): sha(f) for f in files}
    write(OUT / 'protocol.json', dict(budget=30, horizon=36, initial2each=True, policies=POLICIES,
        input_hashes=hashes, new_llm_calls=0, local_encoder=str(MODEL),
        near_rule='Candidate trigram containment>=0.95 versus ONE retained text, with no new capitalized token, number/date or negation marker. Heuristic, not semantic equivalence.',
        low_rule='Maximum cosine over every full-text chunk and every frozen text-eligible non-computation need AND original question below threshold; protect visible title scope/cross-source/binding cues. All frozen needs used, including supported needs, so contradictions are not excluded solely by status.',
        encoding='Local cached MiniLM mean token pooling and L2 normalization. Every text token covered in126-token chunks with stride96. Max-over-chunks avoids whole-document averaging hiding a short useful passage. No remote encoder or LLM calls.',
        accounting='Already read first2 texts retained. Free skips filled in original order up to rank36. No cross-source slot redistribution. Exact text keeps source aliases; near discards receive no equivalence credit.',
        scope='Same26 exposed queries; frozen initial quotas and uniform15+15, both using same initial LLM needs. Threshold sensitivity, no best threshold selected. No fresh dynamic run or final reader. Image handling unchanged.'))
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model, info = AutoModel.from_pretrained(MODEL, local_files_only=True, output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys']
    assert set(info['unexpected_keys']) <= {'embeddings.position_ids'}
    model.eval()

    @cache
    def encode(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        chunks = []
        start = 0
        while start < len(ids):
            chunks.append(ids[start:start+126])
            if start+126 >= len(ids): break
            start += 96
        chunks = chunks or [[]]
        result = []
        for offset in range(0, len(chunks), 16):
            pack = chunks[offset:offset+16]
            rows = [dict(input_ids=[tokenizer.cls_token_id]+c+[tokenizer.sep_token_id],
                         attention_mask=[1]*(len(c)+2), token_type_ids=[0]*(len(c)+2)) for c in pack]
            batch = tokenizer.pad(rows, padding=True, return_tensors='pt')
            assert batch['input_ids'].shape[1] <= 128
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden*mask).sum(1) / mask.sum(1).clamp_min(1)
                vector = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            result.append(vector.astype('float64'))
        return np.concatenate(result)

    unique = sorted({did for q in p['questions'] for did in ranks[q['qid']]['text'][:36]})
    print(json.dumps({'encoding_unique_texts':len(unique),'new_llm_calls':0}), flush=True)
    doc_vectors = {}
    for n, did in enumerate(unique,1):
        doc_vectors[did] = encode(catalog[did]['text'])
        if n%50 == 0: print(json.dumps({'encoded_texts':n,'total':len(unique)}), flush=True)
    selections, profiles = [], []
    for q in p['questions']:
        a = load(SOURCE / 'initial' / (q['qid']+'.json'))
        notes = [dict(id='original_question', text=q['question'])]
        notes += [dict(id=r['id'],text=r.get('question_span','')+' '+r.get('relation',''))
                  for r in a['state']['requirements'] if r['kind']!='computation' and 'text' in r['sources']]
        note_vectors = [encode(n['text']) for n in notes]
        order = ranks[q['qid']]['text']
        records = [dict(id=f'T{k:02d}',rank=k,doc_id=did,title=catalog[did]['title'],content=catalog[did]['text'])
                   for k,did in enumerate(order[:36],1)]
        scores, details = {}, []
        bound = {title_key(t) for h in a['parameters']['hypotheses'].values()
                 for params in h.values() for t in params['entity_titles']}
        protected_ranks = {r['rank'] for r in a['preview']['text']
                           if r.get('table_match_count',0) or r.get('title_mentioned_in_question',False)
                           or r.get('same_title_as_observed') or title_key(r['title']) in bound}
        protected_ids = {r['id'] for r in records if r['rank'] in protected_ranks}
        for r in records:
            per_need = {n['id']:float((doc_vectors[r['doc_id']]@nv.T).max()) for n,nv in zip(notes,note_vectors)}
            scores[r['id']] = max(per_need.values())
            details.append(dict(id=r['id'],rank=r['rank'],doc_id=r['doc_id'],per_need=per_need,
                                max_need_similarity=scores[r['id']],protected=r['id'] in protected_ids))
        profiles.append(dict(**q,notes=notes,scores=details))
        for arm, quotas in [('frozen_initial',a['plan']['quotas']),('uniform_15_15',dict(text=15,image=15))]:
            for policy,(near,low) in POLICIES.items():
                result=fill_text(records,2,quotas['text'],scores,protected_ids,near,low)
                selections.append(dict(**q,arm=arm,policy=policy,requested_quotas=quotas,
                    paid_counts=dict(text=result['paid_count'],image=quotas['image']),text_selection=result,
                    selected_doc_ids=dict(text=[order[int(eid[1:])-1] for eid in result['evidence_ids']],
                                          image=ranks[q['qid']]['image_clip'][:quotas['image']])))
    write(OUT/'profiles.json',profiles);write(OUT/'selections.json',selections)
    assert all(sha(Path(f))==h for f,h in hashes.items())
    write(OUT/'selection-lock.json',tree(OUT))
    qids={q['qid'] for q in p['questions']}
    with gzip.open(ROOT/'data/mmqa/MMQA_train.jsonl.gz','rt') as f:
        labels={q['qid']:q for line in f if (q:=json.loads(line))['qid'] in qids}
    baseline={r['qid']:r for r in load(SOURCE/'evaluation/results.json') if r['arm']=='frozen_initial'}
    results=[]
    for r in selections:
        supports={s:{e['doc_id'] for e in labels[r['qid']]['supporting_context'] if e['doc_part']==s} for s in ['text','image']}
        missing={s:sorted(supports[s]-set(r['selected_doc_ids'][s])) for s in supports}
        decisions=r['text_selection']['decisions']
        discarded=[d for d in decisions if d['action'] in ('near_discard','low_match_discard')]
        lost=[d for d in discarded if ranks[r['qid']]['text'][d['rank']-1] in supports['text']]
        results.append(dict(index=r['index'],qid=r['qid'],arm=r['arm'],policy=r['policy'],
            covered=not any(missing.values()),missing=missing,paid_counts=r['paid_counts'],
            scanned_text_depth=r['text_selection']['scanned_depth'],
            exact_aliases=len(r['text_selection']['aliases']),
            near_discards=sum(d['action']=='near_discard' for d in decisions),
            low_discards=sum(d['action']=='low_match_discard' for d in decisions),
            discarded_support=lost))
    summaries={}
    for arm,policy in sorted({(r['arm'],r['policy']) for r in results}):
        part=[r for r in results if r['arm']==arm and r['policy']==policy]
        summaries[arm+'/'+policy]=dict(n=len(part),covered=sum(r['covered'] for r in part),
            paid_records=sum(sum(r['paid_counts'].values()) for r in part),
            exact_aliases=sum(r['exact_aliases'] for r in part),near_discards=sum(r['near_discards'] for r in part),
            low_discards=sum(r['low_discards'] for r in part),
            wins=[r['index'] for r in part if r['covered'] and not baseline[r['qid']]['covered']],
            losses=[r['index'] for r in part if not r['covered'] and baseline[r['qid']]['covered']],
            support_discard_questions=[r['index'] for r in part if r['discarded_support']])
    write(OUT/'results.json',results);write(OUT/'summary.json',summaries)
    write(OUT/'audit.json',dict(new_llm_calls=0,local_encoder_texts=encode.cache_info().currsize,
        unique_documents=len(unique),no_document_truncation=True,selection_frozen_before_labels=True,
        source_hashes_unchanged=True,fresh_dynamic_run=False,final_answers_tested=False))
    print(json.dumps(summaries,indent=2),flush=True)


if __name__=='__main__':main()
