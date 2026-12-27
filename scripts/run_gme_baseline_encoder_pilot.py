"""Standalone remote, label-free GME encoder check on frozen old-case packets.

No generation, training, score calibration, or changes to Adaptive-k.
Invoke with the isolated task directory. Model downloads stay in that directory.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    with p.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2)


def main(root):
    import torch
    from huggingface_hub import snapshot_download
    from PIL import Image
    root=Path(root).resolve();protocol=json.loads((root/'protocol.json').read_text())
    for name,digest in protocol['inputs'].items():assert sha(root/name)==digest,name
    assert not (root/'encoder-results.json').exists()
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    free,total=torch.cuda.mem_get_info()
    if free<10*1024**3:raise RuntimeError('GPU has less than10GiB free; do not compete with other jobs')
    print(json.dumps(dict(stage='downloading_pinned_model',free_gpu_bytes=free)),flush=True)
    model_dir=snapshot_download(protocol['model'],revision=protocol['revision'],
        cache_dir=str(root/'hf-cache'),max_workers=2,
        allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json'],
        ignore_patterns=['results.json','modules.json','config_sentence_transformers.json','1_Pooling/*'])
    spec=importlib.util.spec_from_file_location('pinned_gme',root/'gme_inference.py')
    upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
    print(json.dumps(dict(stage='loading_model')),flush=True)
    gme=upstream.GmeQwen2VL(model_path=model_dir,device='cuda',max_length=1800,
        local_files_only=True,trust_remote_code=False,attn_implementation='sdpa')
    cache={};cases=[];lengths=[];started=time.monotonic()
    def encode(text=None,image_path=None,is_query=False):
        key=('image',sha(image_path)) if image_path else ('text',text,is_query)
        if key in cache:return cache[key]
        if image_path:
            with Image.open(image_path) as im:
                v=gme.embed([None],[im.convert('RGB')],is_query=is_query)
        else:
            msg=f'<|im_start|>system\n{gme.default_instruction}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<|endoftext|>'
            n=len(gme.processor.tokenizer(msg)['input_ids']);lengths.append(n)
            if n>gme.max_length:raise RuntimeError(f'Text length{n} exceeds official wrapper max_length; no silent truncation')
            v=gme.embed([text],[None],is_query=is_query)
        v=torch.nn.functional.normalize(v.detach().float().cpu()[0],dim=0)
        assert v.shape==(1536,) and torch.isfinite(v).all()
        cache[key]=v;return v
    for path in sorted((root/'packets').glob('*.json')):
        p=json.loads(path.read_text());q=encode(text=p['question'],is_query=True);rows=[]
        for r in p['records']:
            v=encode(text=r['content']) if r['library']=='text' else encode(image_path=root/r['image_path'])
            rows.append(dict(id=r['id'],doc_id=r['doc_id'],library=r['library'],score=float(q@v)))
        cases.append(dict(case_n=p['case_n'],qid=p['qid'],scores=rows))
        print(json.dumps(dict(stage='case_complete',case_n=p['case_n'],candidates=len(rows),unique_encodings=len(cache))),flush=True)
    save(root/'encoder-results.json',dict(model=protocol['model'],revision=protocol['revision'],cases=cases,
        unique_encodings=len(cache),max_text_tokens=max(lengths),text_truncations=0,
        embedding_seconds=time.monotonic()-started,model_generation_calls=0,training=False,
        instructions='Official default for query and corpus; no modality-dependent query prompt or score normalization.',
        versions=dict(torch=torch.__version__),gpu=torch.cuda.get_device_name(0),
        model_asset_hashes={str(p.relative_to(model_dir)):sha(p) for p in Path(model_dir).rglob('*') if p.is_file()},
        protocol_sha256=sha(root/'protocol.json'),runner_sha256=sha(Path(__file__))))


if __name__=='__main__':main(sys.argv[1])
