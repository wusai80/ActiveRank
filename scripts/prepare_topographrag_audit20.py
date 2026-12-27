"""Build a frozen, document-local TopoGraphRAG pilot without model calls."""
from pathlib import Path
import collections, hashlib, json

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'outputs/multimodal-benchmark-refresh-20261205'
OUT = ROOT / 'outputs/topographrag-audit20-20261205'
DATA = ROOT / 'data/topographrag-8fa57cd3'

def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def main():
    OUT.mkdir(exist_ok=True)
    sample = json.loads((SRC / 'topo-audit20-ids.json').read_text())
    questions = {q.get('mh_id', q.get('sq_id', q.get('sh_id'))): q
                 for q in json.loads((SRC / 'topo-benchmark.json').read_text())}
    manifest = {d['doc_id']: d for d in json.loads((SRC / 'topo-manifest.json').read_text())['documents']}
    catalog, images, hashes, problems, gold, samples = {}, [], {}, [], {}, []
    for doc_id in sorted({s['doc_id'] for s in sample}):
        d = manifest[doc_id]
        f = DATA / d['files']['layout_content']
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        hashes[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
        upstream = ROOT / 'data/mmdocir-bdcb36ec' / d['files']['layout_content']
        same = f.read_bytes() == upstream.read_bytes()
        c = {'text': [], 'image': [], 'upstream_layout_identical': same}
        for r in rows:
            rec = {'id': f"{doc_id}:{r['layout']}", 'layout_id': r['layout'],
                   'page_id': r['page_idx'], 'type': r['type']}
            if r['type'] in ['text', 'equation'] and r.get('text', '').strip():
                rec['text'] = r['text']; c['text'].append(rec)
            elif r['type'] in ['image', 'table']:
                image_path = r.get('img_path', '')
                if not image_path.startswith('layout_images/'):
                    problems.append({'doc_id': doc_id, 'layout_id': r['layout'], 'error': 'nonstandard_visual_path'})
                    continue
                index = Path(image_path).stem.rsplit('_', 1)[1]
                archive_name = f"images/{d['document_base']}_image{index}.jpg"
                rec.update(file=f"data/topographrag-8fa57cd3/reused/{archive_name}",
                           caption=r.get('img_caption', r.get('table_caption', '')),
                           upstream_image_path=image_path)
                c['image'].append(rec); images.append(archive_name)
        catalog[str(doc_id)] = c
    for s in sample:
        q = questions[s['id']]
        samples.append({'qid': s['id'], 'doc_id': q['doc_id'], 'question': q['question']})
        evid = q.get('evidence_sources') or [
            {'layout_id': e['source_layout'], 'page_id': e['source_page'], 'modality': e['source_modality']}
            for e in q['answer']['evidence_points']
            if e['fact_id'] in q['evidence_validation']['required']]
        c = catalog[str(q['doc_id'])]
        lookup = {r['layout_id']: (source, r) for source in ['text','image'] for r in c[source]}
        gs = {'text': [], 'image': []}
        for e in evid:
            found = lookup.get(e['layout_id'])
            expected = 'text' if e['modality'] == 'text' else 'image'
            if not found or found[0] != expected or found[1]['page_id'] != e['page_id']:
                problems.append({'qid': s['id'], 'evidence': e, 'error': 'gold_mapping'})
            else: gs[expected].append(found[1]['id'])
        gold[s['id']] = gs
    save('catalog.json', catalog); save('questions.json', samples)
    save('gold-evidence.json', gold); save('image-manifest.json', sorted(set(images)))
    save('mapping-problems.json', problems); save('layout-hashes.json', hashes)
    summary = {'questions':len(sample), 'documents':len(catalog), 'mapping_problems':len(problems),
               'text_records':sum(len(c['text']) for c in catalog.values()),
               'image_records':sum(len(c['image']) for c in catalog.values()),
               'identical_upstream_layouts':sum(c['upstream_layout_identical'] for c in catalog.values()),
               'external_llm_calls':0, 'scope':'Full question-associated document; supplied doc ID, not open-corpus retrieval',
               'images':'Reuse MMDocRAG native crops from verified archive; not byte-compared with TopoGraphRAG image archive'}
    save('preparation.json',summary);print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
