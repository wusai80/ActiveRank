"""MMQA given-pool fusion diagnostic; inputs and labels are separate artifacts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from herb_fusion_v14 import BM25
from fetch_images import RemoteZip

OUT = ROOT / 'outputs/mmqa-fusion-v16'
RAW = Path('/private/tmp/activerank-mmqa-v16-upstream')
SEED = 'activerank-mmqa-v16-20261113'
REV = '4dd14328c6d02a4daa357cc6032915a0b14602e3'
URL = 'https://multimodalqa-images.s3-us-west-2.amazonaws.com/final_dataset_images/final_dataset_images.zip'
SIZE = 2362869144


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f:
        json.dump(x, f, ensure_ascii=False, indent=2)
        f.write('\n')


def load(name):
    with gzip.open(Path('/private/tmp') / f'activerank-mmqa-{name}.jsonl.gz', 'rt') as f:
        return [json.loads(line) for line in f]


def table_view(t):
    table = t['table']
    return {'id': t['id'], 'title': t['title'], 'table_name': table['table_name'],
            'header': [c['column_name'] for c in table['header']],
            'rows': [[c['text'] for c in row] for row in table['table_rows']]}


def prepare():
    rows = load('dev')
    selected = [x for x in rows if set(x['metadata']['modalities']) == {'text', 'image'}]
    assert len(selected) == 84
    sample = []
    for typ, count in [('Compose(TextQ,ImageListQ)', 2), ('Compose(ImageQ,TextQ)', 2),
                       ('Compare(Compose(TableQ,ImageQ),Compose(TableQ,TextQ))', 1),
                       ('Intersect(ImageListQ,TextQ)', 1)]:
        candidates = [r for r in selected if r['metadata']['type'] == typ]
        sample.extend(sorted(candidates, key=lambda r: sha(f'{SEED}|{r["qid"]}'.encode()))[:count])
    write(OUT / 'sample-lock.json', {'seed': SEED, 'qids': [x['qid'] for x in sample],
                                   'protocol_sha256': sha((ROOT / 'docs/mmqa-fusion-v16-protocol.md').read_bytes())})
    texts = {r['id']: r for r in load('texts')}
    images = {r['id']: r for r in load('images')}
    tables = {r['id']: r for r in load('tables')}
    inventory, needed = [], {}
    for r in selected:
        meta = r['metadata']
        cs = []
        for mod, ids, corpus in [('text', meta['text_doc_ids'], texts), ('image', meta['image_doc_ids'], images)]:
            assert len(ids) == len(set(ids))
            for cid in sorted(ids):
                c = corpus[cid]
                item = {'id': mod + ':' + cid, 'doc_id': cid, 'modality': mod, 'title': c['title']}
                if mod == 'text':
                    item['text'] = c['text']
                else:
                    item['image_path'] = str(RAW / 'images' / (cid + Path(c['path']).suffix))
                    needed[cid] = {'path': c['path'], 'output_path': item['image_path']}
                cs.append(item)
        # No label-derived content enters the visible request.
        write(OUT / 'requests' / f'{r["qid"]}.json', {'qid': r['qid'], 'question': r['question'],
              'common_table': table_view(tables[meta['table_id']]), 'budget': 4, 'candidates': cs})
        support = sorted(set(c['doc_part'] + ':' + c['doc_id'] for c in r['supporting_context']))
        assert set(support) <= {c['id'] for c in cs}
        write(OUT / 'labels' / f'{r["qid"]}.json', {'qid': r['qid'], 'answers': r['answers'],
              'support_ids': support, 'type': meta['type'], 'raw_support_entries': len(r['supporting_context'])})
        inventory.append({'qid': r['qid'], 'type': meta['type'], 'text_candidates': len(meta['text_doc_ids']),
                          'image_candidates': len(meta['image_doc_ids']), 'support_count': len(support),
                          'distinct_text_support': sum(s.startswith('text:') for s in support)})
    write(OUT / 'inventory.json', inventory)
    write(OUT / 'image-download-plan.json', needed)
    manifest = {'revision': REV, 'raw_files': {}, 'n_questions': len(selected), 'n_unique_images': len(needed),
                'protocol_sha256': sha((ROOT / 'docs/mmqa-fusion-v16-protocol.md').read_bytes())}
    expected = {'dev': '7b268187629fe10e2f7678b039baf49c50b29e80', 'texts': 'debfcc4389f2ddd84647f8b6a2bde3ef41431343',
                'images': '4a389fe5be9cd4ceabb00191590fda7af2bb9959'}
    for n in ['dev', 'texts', 'images', 'tables']:
        p = Path('/private/tmp') / f'activerank-mmqa-{n}.jsonl.gz'
        b = p.read_bytes()
        blob = hashlib.sha1(f'blob {len(b)}\0'.encode() + b).hexdigest()
        if n in expected:
            assert blob == expected[n], n
        manifest['raw_files'][n] = {'path': str(p), 'sha256': sha(b), 'git_blob': blob}
    write(OUT / 'source-manifest.json', manifest)
    print(json.dumps({'questions': len(selected), 'images': len(needed), 'sample_qids': [r['qid'] for r in sample]}))


def fetch_images():
    plan = read(OUT / 'image-download-plan.json')
    if not (OUT / 'zip-index.json').exists():
        remote = RemoteZip(URL, SIZE, max_bytes=24*1024*1024)
        with zipfile.ZipFile(remote) as z:
            entries = {}
            for info in z.infolist():
                entries[info.filename] = {'filename': info.filename, 'offset': info.header_offset,
                    'compressed_size': info.compress_size, 'size': info.file_size, 'crc': info.CRC,
                    'compression': info.compress_type}
        write(OUT / 'zip-index.json', {'url': URL, 'size': SIZE, 'index_transfer': remote.downloaded, 'entries': entries})
    index = read(OUT / 'zip-index.json')
    bybase = {}
    for name, v in index['entries'].items():
        bybase.setdefault(Path(name).name, []).append(v)
    def fetch(pair):
        cid, c = pair
        matches = [v for v in index['entries'].values() if v['filename'] == c['path'] or v['filename'].endswith('/'+c['path'])]
        if not matches:
            matches = bybase.get(Path(c['path']).name, [])
        if len(matches) != 1:
            raise ValueError(f'ambiguous archive path for {cid}')
        member = matches[0]; p = Path(c['output_path'])
        if p.exists():
            b = p.read_bytes()
            if len(b) != member['size'] or zlib.crc32(b) != member['crc']:
                raise ValueError('corrupted cache')
            transferred = 0
        else:
            # Fetch one whole local record with extra space for its variable header.
            start = member['offset']; end = min(SIZE-1, start + 30 + 4096 + member['compressed_size']-1)
            req = urllib.request.Request(URL + f'?range={start}-{end}', headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(req, timeout=45) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
                    raise ValueError('server did not honor requested byte range')
                record = response.read(end-start+2)
            if len(record) != end-start+1 or record[:4] != b'PK\x03\x04':
                raise ValueError('invalid local ZIP record')
            namelen, extralen = struct.unpack('<HH', record[26:30]); offset = 30+namelen+extralen
            if namelen+extralen > 4096:
                raise ValueError('header exceeds reserved range')
            data = record[offset:offset+member['compressed_size']]
            b = zlib.decompress(data, -15) if member['compression'] == 8 else data
            if member['compression'] not in (0,8) or len(b) != member['size'] or zlib.crc32(b) != member['crc']:
                raise ValueError('ZIP integrity check failed')
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b); transferred = len(record)
        from PIL import Image
        with Image.open(p) as im:
            im.verify()
        return cid, {**member, 'path': str(p), 'sha256': sha(b), 'transferred': transferred}
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        fs = {pool.submit(fetch, item): item[0] for item in plan.items()}
        for i, f in enumerate(as_completed(fs), 1):
            try:
                cid, receipt = f.result(); results[cid] = receipt
            except Exception as e:
                errors[fs[f]] = repr(e)
            if i % 50 == 0 or i == len(fs):
                print(f'images {i}/{len(fs)}, failed={len(errors)}', flush=True)
    suffix = 'image-receipts.json' if not errors else 'image-download-attempt.json'
    write(OUT / suffix, {'files': results, 'errors': errors})
    if errors:
        raise RuntimeError(f'{len(errors)} images unavailable; successful files retained for resume')


def ranking(scores):
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def roundrobin(left, right):
    return [item for i in range(max(len(left),len(right))) for group in (left,right) if i < len(group) for item in [group[i]]]


def normalized_merge(groups, kind):
    combined = {}
    for scores in groups:
        vals = list(scores.values()); mean = sum(vals)/len(vals)
        lo, hi = min(vals), max(vals)
        sd = math.sqrt(sum((x-mean)**2 for x in vals)/len(vals))
        for cid, v in scores.items():
            combined[cid] = ((v-lo)/(hi-lo) if hi>lo else 0) if kind == 'minmax' else ((v-mean)/sd if sd else 0)
    return ranking(combined)


def text_scores():
    from activeprobe.set_pilot_v8 import Encoder, MODEL_PATH
    import numpy as np
    enc = Encoder(); cache = {}
    for i,p in enumerate(sorted((OUT/'requests').glob('*.json')),1):
        req = read(p); q = enc.encode(req['question']); cs = req['candidates']
        scores = {}
        for mod in ['text','image']:
            rows = [{'id': c['id'], 'text': c['title']+'\n'+c.get('text','')} for c in cs if c['modality']==mod]
            raw = BM25(rows).scores(req['question'])
            scores[mod+'_bm25'] = {c['id']: raw.get(c['id'],0.) for c in rows}
        for c in cs:
            if c['modality'] == 'text' and c['id'] not in cache:
                cache[c['id']] = enc.encode(c['title']+'\n'+c['text'])
        scores['text_dense'] = {c['id']: float(np.dot(q['vector'], cache[c['id']]['vector'])) for c in cs if c['modality']=='text'}
        write(OUT/'text-scores'/p.name, scores)
        if i%10==0: print(f'text scoring {i}/84',flush=True)
    write(OUT/'text-encoder.json', {'path':str(MODEL_PATH),'document_embeddings':cache,
                                  'file_hashes':{str(p.relative_to(MODEL_PATH)):sha(p.read_bytes()) for p in MODEL_PATH.rglob('*') if p.is_file()}})


def baselines():
    all_rows = []
    for p in sorted((OUT/'requests').glob('*.json')):
        req = read(p); scores = read(OUT/'text-scores'/p.name)
        clip = read(OUT/'clip-scores'/p.name)
        scores['image_clip'] = clip['scores']
        br, dr, ir, tr = [ranking(scores[k]) for k in ['text_bm25','text_dense','image_clip','image_bm25']]
        mix = {cid:1/(60+br.index(cid)+1)+1/(60+dr.index(cid)+1) for cid in br}
        methods = {'title_roundrobin':roundrobin(br,tr),'bm25_clip_roundrobin':roundrobin(br,ir),
                   'dense_clip_roundrobin':roundrobin(dr,ir),'hybrid_clip_roundrobin':roundrobin(ranking(mix),ir)}
        for kind in ['minmax','zscore']:
            methods['bm25_clip_'+kind] = normalized_merge([scores['text_bm25'],scores['image_clip']],kind)
        write(OUT/'baselines'/p.name, {'qid':req['qid'],'rankings':methods,'local_scores':scores})
        gold = read(OUT/'labels'/p.name); gs=set(gold['support_ids'])
        for method, rank in methods.items():
            for k in [2,4,6]:
                selected=rank[:k]; ss=set(selected); chosen=[c for c in req['candidates'] if c['id'] in ss]
                row={'qid':req['qid'],'method':method,'k':k,'selected_ids':selected,
                     'support_recall':len(ss&gs)/len(gs),'all_support':gs<=ss,'gold_count':len(gs),
                     'words':sum(len(c.get('text','').split()) for c in chosen),
                     'images':sum(c['modality']=='image' for c in chosen),
                     'type':gold['type']}
                for mod in ['text','image']:
                    mg={x for x in gs if x.startswith(mod+':')}
                    row[mod+'_recall']=len(mg&ss)/len(mg)
                all_rows.append(row)
    write(OUT/'coverage-details.json',all_rows)
    summary=[]
    for method in sorted(set(r['method'] for r in all_rows)):
        for k in [2,4,6]:
            rows=[r for r in all_rows if r['method']==method and r['k']==k]
            summary.append({'method':method,'k':k,'n':len(rows),'all_support_count':sum(r['all_support'] for r in rows),
                **{key:sum(r[key] for r in rows)/len(rows) for key in ['support_recall','text_recall','image_recall','words','images']}})
    write(OUT/'coverage-summary.json',summary)
    print(json.dumps([r for r in summary if r['k']==4],indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','images','text-scores','baselines'])
    args=parser.parse_args()
    {'prepare':prepare,'images':fetch_images,'text-scores':text_scores,'baselines':baselines}[args.phase]()


if __name__=='__main__':
    main()
