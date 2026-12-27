"""Label-free, resumable GME encoding; frozen settings from the four-case pilot."""
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(obj,f,ensure_ascii=False)


def main(root):
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from huggingface_hub import snapshot_download
    root=Path(root).resolve();load=lambda p:json.loads(p.read_text())
    protocol=load(root/'protocol.json');ph=sha(root/'protocol.json')
    for name,h in protocol['inputs'].items():assert sha(root/name)==h,name
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    model_dir=Path(snapshot_download(protocol['model'],revision=protocol['revision'],
        cache_dir=protocol['remote_model_cache'],local_files_only=True))
    weights={r['path']:r['lfs']['oid'] for r in load(root/'official-model-tree.json') if r['path'].endswith('.safetensors')}
    for name,h in weights.items():assert sha(model_dir/name)==h,name
    print(json.dumps(dict(stage='weights_verified',files=len(weights))),flush=True)
    if torch.cuda.mem_get_info()[0]<10*1024**3:raise RuntimeError('GPU has less than10GiB free')
    spec=importlib.util.spec_from_file_location('pinned_gme',root/'gme_inference.py')
    upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
    gme=upstream.GmeQwen2VL(model_path=str(model_dir),device='cuda',max_length=1800,
        local_files_only=True,trust_remote_code=False,attn_implementation='sdpa')
    packets=[load(p) for p in sorted((root/'packets').glob('*.json'))]
    assert len(packets)==300
    lengths=[]
    for p in packets:
        for text in [p['question']]+[r['content'] for r in p['records'] if r['library']=='text']:
            msg=f'<|im_start|>system\n{gme.default_instruction}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<|endoftext|>'
            n=len(gme.processor.tokenizer(msg)['input_ids']);lengths.append(n)
            if n>1800:raise RuntimeError(f"Text exceeds frozen length limit for {p['qid']}: {n}")
    print(json.dumps(dict(stage='lengths_verified',max_tokens=max(lengths))),flush=True)
    cache={};fresh=0;disk_hits=0;started=time.monotonic()
    (root/'vector-cache').mkdir(exist_ok=True)
    def encode(text=None,image_path=None,is_query=False):
        nonlocal fresh,disk_hits
        identity=['image',sha(image_path)] if image_path else ['text',text,is_query]
        key=hashlib.sha256(json.dumps(identity,ensure_ascii=False).encode()).hexdigest()
        if key in cache:return cache[key]
        path=root/'vector-cache'/f'{key}.npy'
        if path.exists():v=torch.from_numpy(np.load(path,allow_pickle=False));disk_hits+=1
        else:
            if image_path:
                with Image.open(image_path) as im:v=gme.embed([None],[im.convert('RGB')],is_query=is_query)
            else:v=gme.embed([text],[None],is_query=is_query)
            v=torch.nn.functional.normalize(v.detach().float().cpu()[0],dim=0)
            temp=path.with_suffix('.tmp.npy');np.save(temp,v.numpy(),allow_pickle=False);temp.replace(path);fresh+=1
        assert v.shape==(1536,) and torch.isfinite(v).all() and abs(float(v.norm())-1)<1e-5
        cache[key]=v;return v
    terminal=root/'terminal';terminal.mkdir(exist_ok=True)
    reused=0
    for p in packets:
        target=terminal/f"P{p['case_n']:03}.json"
        if target.exists():
            prior=load(target);assert prior['protocol_sha256']==ph and prior['qid']==p['qid']
            continue
        cached=root/'reuse'/f"{p['qid']}.json"
        if cached.exists():
            result=load(cached);reused+=1
            assert result['qid']==p['qid']
            result=dict(result,case_n=p['case_n'],provenance='verified_four_case_score_cache')
        else:
            query=encode(text=p['question'],is_query=True);rows=[]
            for r in p['records']:
                v=encode(text=r['content']) if r['library']=='text' else encode(image_path=root/r['image_path'])
                rows.append(dict(id=r['id'],doc_id=r['doc_id'],library=r['library'],score=float(query@v)))
            result=dict(case_n=p['case_n'],qid=p['qid'],scores=rows,provenance='new_offline_encoding')
        assert {(r['id'],r['doc_id'],r['library']) for r in result['scores']}=={(r['id'],r['doc_id'],r['library']) for r in p['records']}
        save(target,dict(result,protocol_sha256=ph))
        print(json.dumps(dict(stage='case_complete',case_n=p['case_n'],completed=len(list(terminal.glob('*.json'))),fresh_encodings=fresh)),flush=True)
    summary=dict(status='encoding_complete',questions=len(packets),new_unique_encodings=fresh,disk_cache_hits=disk_hits,
        four_case_scores_reused=reused,max_text_tokens=max(lengths),text_truncations=0,encoding_seconds=time.monotonic()-started,
        generation_calls=0,training=False,model=protocol['model'],revision=protocol['revision'],
        versions=dict(torch=torch.__version__,transformers=transformers.__version__),official_weight_hashes=weights,
        protocol_sha256=ph,runner_sha256=sha(Path(__file__)),terminal_hashes={p.name:sha(p) for p in terminal.glob('*.json')})
    save(root/'encoder-summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(exist_ok=True)
    with (root/'runner.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main(root)
