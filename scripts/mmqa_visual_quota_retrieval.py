"""Full native-corpus retrieval/headroom audit before any quota-model calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

from inspect_mmqa_library_structure import records, FILES, DEV, CORPUS, entity_key, sha
from mmqa_need_guided import save
from herb_fusion_v14 import BM25
import mmqa_fusion_v16 as assets

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-visual-quota-retrieval-20261117'
PRIOR = ROOT / 'outputs/mmqa-complex-visual-difficulty-20261117'
CATALOG = ROOT / 'outputs/mmqa-need-guided-20261117/catalog.json'
CACHE = ROOT / 'outputs/mmqa-fusion-v16'
WEIGHTS = Path('/private/tmp/activerank-clip-ViT-B-32.pt')
CLIP_SOURCE = Path('/private/tmp/CLIP-d05afc436d78f1c48dc0dbf8e5980a9d471f35f6')


def load(p):
    return json.loads(Path(p).read_text())


def prepare():
    assert not OUT.exists()
    questions = load(PRIOR / 'protocol.json')['questions']
    corpus = set(load(CORPUS))
    catalog = [dict(r, entity_key=entity_key(r['title'], r['url'])) for r in records(FILES['image']) if r['id'] in corpus]
    assert len(catalog) == 844
    old = load(CACHE / 'image-receipts.json')['files']
    new = load(PRIOR / 'image-receipts.json')['files']
    plan = {}
    for r in catalog:
        did = r['id']
        dest = OUT / 'original-images' / (did + Path(r['path']).suffix)
        available = new.get(did) or old.get(did)
        if available:
            assert sha(available['path']) == available['sha256']
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(available['path'], dest)
        plan[did] = {'path': r['path'], 'output_path': str(dest)}
    save(OUT / 'image-catalog.json', catalog)
    save(OUT / 'questions.json', questions)
    save(OUT / 'image-download-plan.json', plan)
    shutil.copy2(CACHE / 'zip-index.json', OUT / 'zip-index.json')
    protocol = {
        'population': 'Same frozen8 selected/exposed complex questions; all8 retained regardless of prior difficulty outcomes.',
        'corpus': {'tables': 934, 'images': 844, 'definition': 'Existing3366-record M3Doc dev corpus, native table and image records; not question-specific gold pools.'},
        'table_retrieval': 'Existing BM25 on full native table text, original question only; sort score descending then doc-ID ascending.',
        'image_retrieval': 'Existing official CLIP ViT-B/32 checkpoint and preprocessing, original question only, normalized cosine similarity. CPU float32,2 threads, no model fitting. Reuse exact-checkpoint image vectors with byte-verified source images.',
        'additional_ordinary_controls': ['BM25 on native image titles only, same parameters; audit only.', 'Top1 BM25 table static cell links identify image entities. Stable partition global CLIP ranking into linked then unlinked records. No labels, query rewriting, LLM, or intra-partition reranking. This is cross-library entity-link assistance, not independent retrieval.'],
        'budgets': {'primary_records': 8, 'sensitivity_records': 16},
        'fixed_allocation_baselines': 'Equal table4/image4 and fixed table1/image7 for primary K8.',
        'headroom': 'After rankings freeze, inspect annotated-support prefix requirements. Report all-support coverage separately from answer-associated image coverage when the annotation explicitly gives image IDs. Neither is guaranteed minimum necessary evidence.',
        'model_call_gate': 'Do not run quota models on a retrieval view with no prefix-coverage opportunity beyond equal allocation. Report fixed-skew baseline rather than comparing only to uniform.',
        'no_gold_in_retrieval': True, 'new_model_calls': 0,
        'scope': 'Offline retrieval and feasibility diagnosis, not answer or LLM-fusion efficacy.',
        'inputs': {str(p): sha(p) for p in [CORPUS, FILES['image'], CATALOG, PRIOR / 'protocol.json', CACHE / 'clip-encoder.json', CACHE / 'image-receipts.json', WEIGHTS]},
        'script_sha256': sha(__file__),
    }
    save(OUT / 'protocol.json', protocol)
    save(OUT / 'prepared-manifest.json', {str(p.relative_to(OUT)): sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'images':844, 'cached_images':sum(Path(x['output_path']).exists() for x in plan.values()), 'questions':8}), flush=True)


def fetch():
    assets.OUT = OUT
    assets.fetch_images()


def rank():
    p = load(OUT / 'protocol.json')
    assert sha(__file__) == p['script_sha256']
    for name, checksum in p['inputs'].items():
        assert sha(name) == checksum, name
    receipts = load(OUT / 'image-receipts.json')['files']
    assert len(receipts) == 844
    for receipt in receipts.values():
        assert sha(receipt['path']) == receipt['sha256']
    old = load(CACHE / 'clip-encoder.json')
    assert old['checkpoint_sha256'] == sha(WEIGHTS)
    vectors = dict(zip(old['image_ids'], old['image_embeddings']))
    old_receipts = load(CACHE / 'image-receipts.json')['files']
    vectors = {d:v for d,v in vectors.items() if d in receipts and receipts[d]['sha256'] == old_receipts[d]['sha256']}
    reused = len(vectors)
    sys.path.insert(0, str(CLIP_SOURCE))
    sys.path.insert(0, '/private/tmp/activerank-mmqa-v16-deps')
    import clip
    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(2)
    model, preprocess = clip.load(str(WEIGHTS), device='cpu', jit=False)
    model.eval()
    missing = sorted(set(receipts)-set(vectors))
    started = time.monotonic()
    with torch.no_grad():
        for start in range(0, len(missing), 16):
            ids = missing[start:start+16]
            batch = []
            for did in ids:
                with Image.open(receipts[did]['path']) as im:
                    batch.append(preprocess(im))
            features = model.encode_image(torch.stack(batch)).float()
            features = features / features.norm(dim=-1, keepdim=True)
            vectors.update(zip(ids, features.cpu().numpy().tolist()))
            if start % 80 == 0 or start+16 >= len(missing):
                print(json.dumps({'new_images_encoded':min(start+16,len(missing)), 'new_images_total':len(missing), 'cached_vectors':reused}), flush=True)
    ids = sorted(vectors)
    matrix = np.array([vectors[d] for d in ids], dtype=np.float32)
    catalog = load(OUT / 'image-catalog.json')
    images = {r['id']:r for r in catalog}
    tables = [r for r in load(CATALOG) if r['library'] == 'table']
    table_byid = {r['id']:r for r in tables}
    ti = BM25(tables)
    ii = BM25([{'id':r['id'], 'text':r['title']} for r in catalog])
    ranked = {}
    truncations = []
    with torch.no_grad():
        for q in load(OUT / 'questions.json'):
            n = len(clip.clip._tokenizer.encode(q['question']))+2
            if n > 77:
                truncations.append({'qid':q['qid'], 'original_tokens':n})
            feature = model.encode_text(clip.tokenize([q['question']], truncate=True)).float()
            feature = feature / feature.norm(dim=-1, keepdim=True)
            scores = matrix @ feature[0].cpu().numpy()
            cs = {d:float(s) for d,s in zip(ids,scores)}
            image_order = sorted(ids, key=lambda d:(-cs[d],d))
            ts = ti.scores(q['question'])
            table_order = sorted(ti.ids, key=lambda d:(-ts.get(d,0),d))
            links = set(table_byid[table_order[0]]['linked_entities'])
            linked_ids = {d for d in ids if images[d]['entity_key'] in links}
            linked_order = [d for d in image_order if d in linked_ids] + [d for d in image_order if d not in linked_ids]
            bs = ii.scores(q['question'])
            title_order = sorted(ids, key=lambda d:(-bs.get(d,0),d))
            ranked[q['qid']] = {
                'table': [{'doc_id':d,'score':ts.get(d,0)} for d in table_order],
                'image_clip': [{'doc_id':d,'score':cs[d]} for d in image_order],
                'image_linked_clip': [{'doc_id':d,'score':cs[d],'linked_from_top_table':d in linked_ids} for d in linked_order],
                'image_title_bm25': [{'doc_id':d,'score':bs.get(d,0)} for d in title_order],
                'top_table':table_order[0], 'linked_image_count':len(linked_ids)}
    save(OUT / 'image-embeddings.json', {'image_ids':ids, 'image_embeddings':[vectors[d] for d in ids], 'checkpoint_sha256':sha(WEIGHTS)})
    save(OUT / 'rankings.json', ranked)
    save(OUT / 'execution.json', {'status':'ranked', 'images':844, 'tables':len(tables), 'questions':8, 'cached_vectors':reused,
                                 'new_vectors':len(missing), 'seconds':time.monotonic()-started, 'torch':torch.__version__, 'device':'cpu', 'query_truncations':truncations})
    save(OUT / 'rankings-lock.json', {'rankings_sha256':sha(OUT / 'rankings.json'), 'protocol_sha256':sha(OUT / 'protocol.json')})
    print(json.dumps(load(OUT / 'execution.json')), flush=True)


def audit():
    ranked = load(OUT / 'rankings.json')
    assert sha(OUT / 'rankings.json') == load(OUT / 'rankings-lock.json')['rankings_sha256']
    qids = set(ranked)
    gold = {q['qid']:q for q in records(DEV) if q['qid'] in qids}
    results = []
    for q in load(OUT / 'questions.json'):
        supports = {(s['doc_part'],s['doc_id']) for s in gold[q['qid']]['supporting_context']}
        r = ranked[q['qid']]
        tablepos = {x['doc_id']:i+1 for i,x in enumerate(r['table'])}
        row = dict(q, views={})
        for view in ('image_clip','image_linked_clip','image_title_bm25'):
            imagepos = {x['doc_id']:i+1 for i,x in enumerate(r[view])}
            positions = [{'library':k,'doc_id':d,'rank':(tablepos if k=='table' else imagepos).get(d)} for k,d in sorted(supports)]
            assert all(s['rank'] is not None for s in positions)
            needed = {k:max(s['rank'] for s in positions if s['library']==k) for k in ('table','image')}
            budgets = {}
            for k in (8,16):
                uniform = all(v <= k//2 for v in needed.values())
                feasible = sum(needed.values()) <= k
                skew = needed['table']<=1 and needed['image']<=k-1
                budgets[str(k)] = {'uniform_all_support':uniform,'fixed_skew_all_support':skew,'any_prefix_all_support':feasible,'headroom_over_uniform':feasible and not uniform,'headroom_over_fixed_skew':feasible and not skew}
            row['views'][view] = {'support_positions':positions,'min_prefix_depths':needed,'budgets':budgets}
        row['linked_image_count'] = r['linked_image_count']
        results.append(row)
    summary = {'questions':8, 'views':{}, 'model_calls':0,
               'interpretation':'Official-support coverage is diagnostic, not a minimum-evidence theorem. No answer evaluation or model superiority established. Linked CLIP uses cross-library static links and must not be described as independent retrieval.'}
    for view in ('image_clip','image_linked_clip','image_title_bm25'):
        summary['views'][view] = {k:{field:sum(r['views'][view]['budgets'][k][field] for r in results) for field in ('uniform_all_support','fixed_skew_all_support','any_prefix_all_support','headroom_over_uniform','headroom_over_fixed_skew')} for k in ('8','16')}
    save(OUT / 'audit-cases.json', results)
    save(OUT / 'audit-summary.json', summary)
    save(OUT / 'manifest.json', {str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare','fetch','rank','audit'])
    globals()[p.parse_args().command]()
