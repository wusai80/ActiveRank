"""Cached local MiniLM chunk matching; no generation, network or text truncation."""
from functools import lru_cache
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = Path('/Users/wusai/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42')


class LocalNeedMatcher:
    def __init__(self):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        self.np, self.torch = np, torch
        torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model, info = AutoModel.from_pretrained(MODEL, local_files_only=True, output_loading_info=True)
        assert not info['missing_keys'] and not info['mismatched_keys']
        assert set(info['unexpected_keys']) <= {'embeddings.position_ids'}
        self.model.eval()

    @lru_cache(maxsize=None)
    def encode(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunks, start = [], 0
        while start < len(ids):
            chunks.append(ids[start:start+126])
            if start+126 >= len(ids): break
            start += 96
        chunks = chunks or [[]]
        output = []
        for offset in range(0, len(chunks), 16):
            rows = [dict(input_ids=[self.tokenizer.cls_token_id]+c+[self.tokenizer.sep_token_id],
                         attention_mask=[1]*(len(c)+2), token_type_ids=[0]*(len(c)+2))
                    for c in chunks[offset:offset+16]]
            batch = self.tokenizer.pad(rows, padding=True, return_tensors='pt')
            assert batch['input_ids'].shape[1] <= 128
            with self.torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
                output.append(self.torch.nn.functional.normalize(pooled,p=2,dim=1).cpu().numpy().astype('float64'))
        return self.np.concatenate(output)

    def score(self, text, notes):
        doc = self.encode(text)
        return {n['id']:float((doc@self.encode(n['text']).T).max()) for n in notes}
