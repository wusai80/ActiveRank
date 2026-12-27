#!/usr/bin/env python3
"""Build label-free OCR and native-image candidate packets for all 24 v10 cases."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.set_pilot_v8 import bm25, Encoder, similarity
from activeprobe.evidence_sets_v8 import action_space, select

OUT = ROOT / 'outputs/native-context-v12-preparation'
V10 = ROOT / 'outputs/composition-prevalence-v10'
ASSETS = ROOT / 'outputs/composition-prevalence-v10-assets'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, v):
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open('x') as f:
        json.dump(v, f, ensure_ascii=False, indent=2, allow_nan=False)


def ocr(record):
    p = ASSETS / record['path']
    if sha(p) != record['sha256']:
        raise ValueError('image hash mismatch: ' + record['path'])
    name = record['sha256']
    target = OUT / 'ocr' / (name + '.json')
    if target.exists():
        r = read(target)
        if r['image_sha256'] != record['sha256']:
            raise ValueError('OCR cache mismatch')
        return r
    start = time.monotonic()
    try:
        proc = subprocess.run(['tesseract', str(p), 'stdout', '-l', 'eng', '--psm', '3',
                               '-c', 'preserve_interword_spaces=1'], capture_output=True, text=True, timeout=60)
        result = {'status': 'ok' if proc.returncode == 0 else 'failed', 'text': proc.stdout if proc.returncode == 0 else '',
                  'stderr': proc.stderr, 'exit_code': proc.returncode}
    except subprocess.TimeoutExpired:
        result = {'status': 'timeout', 'text': '', 'stderr': 'timeout after 60 seconds', 'exit_code': None}
    result.update(path=record['path'], image_sha256=record['sha256'], elapsed_seconds=time.monotonic()-start)
    write(target, result)
    return result


def main():
    protocol = ROOT / 'docs/native-context-v12-preparation.md'
    inputs = [V10 / 'cases.json', V10 / 'sampling.json', ASSETS / 'images.manifest.json', protocol,
              Path(__file__), ROOT / 'activeprobe/set_pilot_v8.py', ROOT / 'activeprobe/evidence_sets_v8.py',
              ROOT / 'activeprobe/crossmodal_v7.py']
    if not OUT.exists():
        OUT.mkdir()
        shutil.copyfile(protocol, OUT / 'PREPARATION.md')
        shutil.copyfile(Path(__file__), OUT / 'prepare-snapshot.py')
        write(OUT / 'input-lock.json', {str(p.relative_to(ROOT)): sha(p) for p in inputs})
        write(OUT / 'ocr-config.json', {'engine': subprocess.check_output(['tesseract','--version'],text=True).splitlines()[0],
                                      'language': 'eng', 'psm': 3, 'preserve_interword_spaces': 1})
    for name, h in read(OUT / 'input-lock.json').items():
        if sha(ROOT / name) != h:
            raise ValueError('preparation input changed: ' + name)
    cases = read(V10 / 'cases.json')
    records = read(ASSETS / 'images.manifest.json')['files']
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(ocr, records))
    by_image = {r['path']: r for r in results}
    print(f'OCR complete: {len(results)} images; failures {sum(r["status"] != "ok" for r in results)}', flush=True)
    encoder = Encoder()
    packets = []
    for c in cases:
        dest = OUT / 'cases' / c['case_id']
        if (dest / 'packet.json').exists():
            packets.append(read(dest / 'packet.json'))
            continue
        sources = []
        for s in c['sources']:
            item = {'quote_id': s['quote_id'], 'modality': 'image' if 'img_path' in s else 'text',
                    'page_id': s['page_id'], 'layout_id': s['layout_id'],
                    'content': by_image[s['img_path']]['text'] if 'img_path' in s else s['text']}
            if 'img_path' in s:
                item.update(img_path=s['img_path'], image_sha256=by_image[s['img_path']]['image_sha256'],
                            ocr_status=by_image[s['img_path']]['status'])
            sources.append(item)
        texts = [s for s in sources if s['modality'] == 'text']
        images = [s for s in sources if s['modality'] == 'image']
        if not texts:
            raise ValueError('no initial text; explicit handling required, do not drop case')
        t_scores = bm25(c['question'], texts)
        i_scores = bm25(c['question'], images) if images else {}
        t_order = sorted(t_scores, key=lambda i: (-t_scores[i], i))
        i_order = sorted(i_scores, key=lambda i: (-i_scores[i], i))
        initial_id = t_order[0]
        rankings = {m: seq for m, seq in {'text':t_order[1:4], 'image':i_order[:3]}.items() if seq}
        selected = {i for seq in rankings.values() for i in seq}
        candidates = sorted([s for s in sources if s['quote_id'] in selected], key=lambda s:s['quote_id'])
        initial = next(s for s in sources if s['quote_id'] == initial_id)
        if len(candidates) < 2:
            raise ValueError('insufficient candidates; explicit handling required')
        vectors = {'question': encoder.encode(c['question'])}
        for s in sources:
            vectors[s['quote_id']] = encoder.encode(s['content'])
        actions = action_space(candidates, rankings, 2)
        shared_bm = bm25(c['question'], candidates)
        reciprocal = {i:1/n for seq in rankings.values() for n,i in enumerate(seq,1)}
        shared_order = sorted(shared_bm, key=lambda i:(-shared_bm[i],i))
        joint_rank = {i:1/n for n,i in enumerate(shared_order,1)}
        layout = {s['quote_id']:joint_rank[s['quote_id']] + (.25/(1+abs(s['layout_id']-initial['layout_id']))
                  if s['page_id']==initial['page_id'] else 0) for s in candidates}
        sem = {s['quote_id']:similarity(vectors['question']['vector'],vectors[s['quote_id']]['vector']) for s in candidates}
        scores = {m:{a:sum(v[i] for i in ids) for a,ids in actions.items()}
                  for m,v in {'bm25':shared_bm,'rank':reciprocal,'semantic':sem,'layout':layout}.items()}
        packet = {'case_id':c['case_id'],'question':c['question'],'initial_observations':[initial],
                  'candidates':candidates,'within_modality_rankings':rankings,'actions':actions,
                  'ordinary':{m:{'scores':v,'choice':select(v,actions)} for m,v in scores.items()},
                  'raw_images_transmitted':False,'has_new_answer':False}
        write(dest / 'public-pool.json',sources)
        write(dest / 'embeddings.json',vectors)
        write(dest / 'retrieval.json',{'text_bm25':t_scores,'image_ocr_bm25':i_scores,'initial_id':initial_id})
        write(dest / 'packet.json',packet)
        packets.append(packet)
        print(c['case_id'], 'candidate packet ready', flush=True)
    if not (OUT / 'packets.json').exists():
        write(OUT / 'packets.json',packets)
        write(OUT / 'summary.json',{'cases':len(packets),'source_images':len(results),
              'ocr_failed':sum(r['status']!='ok' for r in results),
              'ocr_empty':sum(not r['text'].strip() for r in results),'new_task_answer_calls':0,
              'candidate_counts':{p['case_id']:len(p['candidates']) for p in packets},
              'used_gold_or_img_description_or_v10_annotations':False,'effect_experiment_complete':False})
        write(OUT / 'preparation-lock.json',{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print('All 24 cases retained; preparation only, no task answers generated.', flush=True)


if __name__ == '__main__':
    main()
