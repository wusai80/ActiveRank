"""Frozen official CLIP ViT-B/32, image pixels versus unexpanded question."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from mmqa_fusion_v16 import OUT, read, write, sha


def main():
    source=Path('/private/tmp/CLIP-d05afc436d78f1c48dc0dbf8e5980a9d471f35f6')
    sys.path.insert(0,str(source))
    sys.path.insert(0,'/private/tmp/activerank-mmqa-v16-deps')
    import clip
    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(2)
    weight=Path('/private/tmp/activerank-clip-ViT-B-32.pt')
    assert sha(weight.read_bytes())=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
    model,preprocess=clip.load(str(weight),device='cpu',jit=False)
    model.eval()
    receipts=read(OUT/'image-receipts.json')['files']
    ids=sorted(receipts); vec=[]
    with torch.no_grad():
        for start in range(0,len(ids),16):
            ims=[]
            for cid in ids[start:start+16]:
                p=Path(receipts[cid]['path']);assert sha(p.read_bytes())==receipts[cid]['sha256']
                with Image.open(p) as im:ims.append(preprocess(im))
            features=model.encode_image(torch.stack(ims)).float()
            features=features/features.norm(dim=-1,keepdim=True)
            vec.extend(features.cpu().numpy().tolist())
            if start%80==0:print(f'CLIP images {min(start+16,len(ids))}/{len(ids)}',flush=True)
    lookup={cid:np.array(v) for cid,v in zip(ids,vec)}
    truncated=[]
    with torch.no_grad():
        for p in sorted((OUT/'requests').glob('*.json')):
            r=read(p)
            n=len(clip.clip._tokenizer.encode(r['question']))+2
            if n>77: truncated.append({'qid':r['qid'],'original_tokens':n})
            tok=clip.tokenize([r['question']],truncate=True)
            q=model.encode_text(tok).float();q=q/q.norm(dim=-1,keepdim=True);q=q[0].cpu().numpy()
            scores={c['id']:float(lookup[c['doc_id']]@q) for c in r['candidates'] if c['modality']=='image'}
            write(OUT/'clip-scores'/p.name,{'qid':r['qid'],'scores':scores,'query_tokens':n})
    write(OUT/'clip-encoder.json',{'model':'OpenAI CLIP ViT-B/32','device':'cpu','checkpoint_sha256':sha(weight.read_bytes()),
          'source_commit':'d05afc436d78f1c48dc0dbf8e5980a9d471f35f6',
          'source_files':{str(p.relative_to(source)):sha(p.read_bytes()) for p in source.rglob('*') if p.is_file() and '__pycache__' not in str(p)},
          'question_truncations':truncated,'image_ids':ids,'image_embeddings':vec,'preprocess':str(preprocess),
          'torch_version':torch.__version__})
    print('CLIP completed',len(ids),'images,84 questions')


if __name__=='__main__':main()
