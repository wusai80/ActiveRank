"""Score two author-generated subqueries against frozen H800 candidates.

Run on the existing server. Reuse pinned GME component vectors, encode only
the two new query strings. CPU mode avoids interfering with occupied GPUs.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def main(root):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    torch.set_num_threads(4)
    base = Path('/home/ws/ActiveRank-gme-independent100-20261205')
    load = lambda p: json.loads(p.read_text())
    protocol = load(base / 'protocol.json')
    model_path = snapshot_download(protocol['model'], revision=protocol['revision'],
        cache_dir=protocol['remote_model_cache'], local_files_only=True)
    spec = importlib.util.spec_from_file_location('pinned_gme', base / 'gme_inference.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder = module.GmeQwen2VL(model_path=str(model_path), device='cpu', max_length=1800,
        local_files_only=True, trust_remote_code=False, attn_implementation='sdpa')
    documents = load(base / 'documents.json')
    questions = {q['qid']: q for q in load(base / 'questions.json')}
    for path in sorted(root.glob('plan-*.json')):
        plan = load(path)
        out = root / f"scores-{plan['index']:03}.json"
        if out.exists(): continue
        query = plan['tasks'][0]
        print('Encoding query', plan['index'], flush=True)
        v = encoder.embed([query], [None], is_query=True).detach().float().cpu()[0]
        v = torch.nn.functional.normalize(v, dim=0).numpy()
        scores = []
        for library, ids in questions[plan['qid']]['candidates'].items():
            for did in ids:
                key = library + ':' + did
                doc = documents[key]
                if library == 'text':
                    identity = ['text', doc['content'], False]
                else:
                    image_path = base / doc['image_path']
                    identity = ['image', hashlib.sha256(image_path.read_bytes()).hexdigest()]
                digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()
                vec = np.load(base / 'vector-cache' / (digest + '.npy'), allow_pickle=False)
                scores.append(dict(key=key, score=float(v @ vec)))
        assert len(scores) == 1600
        out.write_text(json.dumps(dict(qid=plan['qid'], index=plan['index'], query=query,
            scores=scores, encoder=protocol['model'], revision=protocol['revision'],
            device='cpu', new_document_encodings=0, new_query_encodings=1), indent=2))
        print('Scored', plan['index'], flush=True)


if __name__ == '__main__': main(Path(sys.argv[1]))
