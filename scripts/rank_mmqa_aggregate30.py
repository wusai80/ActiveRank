"""Original-query BM25/CLIP on the sealed metadata-built shared corpus."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-aggregate30-pool-20261126'
sys.path.insert(0, '/private/tmp/activerank-wide-eval-deps-20261124')
sys.path.insert(0, str(ROOT / 'scripts'))
from herb_fusion_v14 import BM25
from prepare_mmqa_expanded_pool import load, sha, records


def write(name, data):
    with (OUT / name).open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    assert not (OUT / 'rankings.json').exists()
    lock = load(OUT / 'corpus-lock.json')
    for name, digest in lock['hashes'].items():
        assert sha(OUT / name) == digest
    weights = Path('/private/tmp/activerank-clip-ViT-B-32.pt')
    prior = ROOT / 'outputs/mmqa-confirmation37-preparation-20261125'
    cache = load(prior / 'image-embeddings.json')
    assert sha(weights) == cache['checkpoint_sha256']
    source = prior / 'encoder-source/clip'
    target = OUT / 'encoder-source/clip'
    target.mkdir(parents=True, exist_ok=True)
    for filename in ('model.py', 'simple_tokenizer.py', 'bpe_simple_vocab_16e6.txt.gz'):
        shutil.copyfile(source / filename, target / filename)
    shutil.copyfile(source / 'clip.py', target / 'clip.py')
    (target / '__init__.py').write_text('')
    sys.path.insert(0, str(target.parent))
    import numpy as np
    import torch
    import torchvision
    import nltk
    from PIL import Image
    from clip.model import build_model
    from clip.clip import _transform, tokenize
    torch.set_num_threads(2)
    receipts = load(OUT / 'image-receipts.json')['files']
    unavailable = load(OUT / 'asset-quality.json')['unavailable']
    assert len(receipts) + len(unavailable) == lock['image_count']
    assert not set(receipts) & set(unavailable)
    for item in receipts.values():
        assert sha(Path(item['path'])) == item['sha256']
    old_receipts = load(prior / 'image-receipts.json')['files']
    vectors = {did: v for did, v in zip(cache['image_ids'], cache['image_embeddings'])
               if did in receipts and receipts[did]['sha256'] == old_receipts[did]['sha256']}
    reused = len(vectors)
    missing = sorted(set(receipts) - set(vectors))
    check_ids = sorted(vectors)[:8]
    write('ranking-protocol.json', {'script_sha256': sha(Path(__file__)),
        'corpus_lock_sha256': sha(OUT / 'corpus-lock.json'), 'weights_sha256': sha(weights),
        'torch': torch.__version__, 'torchvision': torchvision.__version__, 'nltk': nltk.__version__,
        'source_hashes': {p.name: sha(p) for p in target.iterdir() if p.is_file()},
        'image_receipts_sha256': sha(OUT / 'image-receipts.json'),
        'asset_quality_sha256': sha(OUT / 'asset-quality.json'),
        'unavailable_images': sorted(unavailable),
        'missing_asset_policy': 'Exclude original zero-byte archive member from all methods equally; retain all30 questions and all gold supports for evaluation. No replacement image or question.',
        'reuse_vectors': reused, 'new_image_encodings': len(missing),
        'model': 'Official CLIP ViT-B/32, CPU float32, eval mode, official preprocessing',
        'text': 'Existing BM25, original question, score descending then ID',
        'labels_read_for_ranking': False, 'llm_calls': 0})
    started = time.monotonic()
    checkpoint = torch.jit.load(str(weights), map_location='cpu').eval()
    model = build_model(checkpoint.state_dict()).float().eval()
    del checkpoint
    preprocess = _transform(model.visual.input_resolution)
    largest_error = 0.0
    with torch.no_grad():
        todo = check_ids + missing
        for start in range(0, len(todo), 16):
            ids = todo[start:start + 16]
            tensors = []
            for did in ids:
                with Image.open(receipts[did]['path']) as im:
                    tensors.append(preprocess(im))
            encoded = model.encode_image(torch.stack(tensors)).float()
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            for did, vector in zip(ids, encoded.cpu().numpy()):
                if did in vectors:
                    largest_error = max(largest_error, float(np.max(np.abs(vector - vectors[did]))))
                else:
                    vectors[did] = vector.tolist()
            if start % 160 == 0:
                print(json.dumps({'encoded': min(start + 16, len(todo)), 'total': len(todo)}), flush=True)
        assert largest_error < 2e-5, largest_error
        image_ids = sorted(vectors)
        matrix = np.asarray([vectors[x] for x in image_ids], dtype=np.float32)
        qs = load(OUT / 'questions.json')
        orders = {}; truncations = []
        for start in range(0, len(qs), 16):
            batch = qs[start:start+16]
            texts = [q['question'] for q in batch]
            for q in batch:
                try:
                    tokenize([q['question']], truncate=False)
                except RuntimeError:
                    truncations.append(q['qid'])
            encoded = model.encode_text(tokenize(texts, truncate=True)).float()
            encoded = encoded / encoded.norm(dim=-1, keepdim=True)
            scores = encoded.cpu().numpy() @ matrix.T
            for q, row in zip(batch, scores):
                score = dict(zip(image_ids, row.tolist()))
                orders[q['qid']] = {'image_clip': sorted(image_ids, key=lambda d: (-score[d], d))}
    index = BM25(load(OUT / 'text-catalog.json'))
    for q in qs:
        scores = index.scores(q['question'])
        orders[q['qid']]['text'] = sorted(index.ids, key=lambda d: (-scores.get(d, 0), d))
    write('image-embeddings.json', {'image_ids': image_ids,
        'image_embeddings': [vectors[x] for x in image_ids], 'checkpoint_sha256': sha(weights)})
    write('rankings.json', orders)
    write('rankings-lock.json', {'rankings_sha256': sha(OUT / 'rankings.json'),
        'protocol_sha256': sha(OUT / 'ranking-protocol.json'),
        'embeddings_sha256': sha(OUT / 'image-embeddings.json')})
    write('ranking-execution.json', {'questions': len(qs), 'reused_vectors': reused,
        'new_vectors': len(missing), 'cached_vector_replay_count': len(check_ids),
        'cached_vector_max_abs_difference': largest_error, 'query_truncations': truncations,
        'seconds': time.monotonic() - started, 'llm_calls': 0})
    print(json.dumps(load(OUT / 'ranking-execution.json')), flush=True)


if __name__ == '__main__':
    main()
