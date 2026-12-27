"""Frozen shared-view semantic retrieval and evidence-set baselines for v8."""
from collections import Counter
from pathlib import Path
import math
import os
from .crossmodal_v7 import tokens
from .evidence_sets_v8 import select, predictor_payload, prompt

MODEL_PATH = Path.home() / '.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
METHODS = ('bm25_sum', 'rank_sum', 'semantic_sum', 'semantic_diversity', 'relevance', 'utility', 'individual_utility')


def bm25(question, candidates):
    docs = [Counter(tokens(c['content'])) for c in candidates]
    n = len(docs); avg = sum(sum(d.values()) for d in docs) / n
    df = Counter(t for d in docs for t in d)
    return {c['quote_id']: math.fsum(math.log(1 + (n-df[t]+.5)/(df[t]+.5)) * d[t]*2.2 /
            (d[t] + 1.2*(.25+.75*sum(d.values())/max(avg,1))) for t in sorted(set(tokens(question))) if d[t])
            for c, d in zip(candidates, docs)}


class Encoder:
    def __init__(self):
        os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ.setdefault('MPLCONFIGDIR', '/tmp/activerank-v8-mpl')
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(2)
        self.torch = torch
        self.model = SentenceTransformer(str(MODEL_PATH), device='cpu')
        self.model.eval()

    def encode(self, text):
        """No truncation: exact token chunks, token-weighted pooled embeddings."""
        import numpy as np
        tokenizer = self.model.tokenizer
        ids = tokenizer.encode(text, add_special_tokens=False)
        size = self.model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
        chunks = [ids[i:i+size] for i in range(0,len(ids),size)] or [[]]
        # This cached model's fast tokenizer inserts CLS/SEP in its Rust
        # postprocessor, while prepare_for_model omits them but creates longer
        # token_type_ids. Build the verified single-sequence format explicitly.
        if tokenizer.num_special_tokens_to_add(pair=False) != 2 or tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
            raise ValueError('unexpected tokenizer special-token format')
        rows = [{'input_ids': [tokenizer.cls_token_id] + c + [tokenizer.sep_token_id],
                 'attention_mask': [1]*(len(c)+2), 'token_type_ids': [0]*(len(c)+2)} for c in chunks]
        if len(chunks) == 1 and rows[0]['input_ids'] != tokenizer.encode(text, add_special_tokens=True):
            raise ValueError('manual chunk encoding differs from tokenizer')
        encoded = tokenizer.pad(rows, padding=True, return_tensors='pt')
        assert encoded['input_ids'].shape[1] <= self.model.max_seq_length
        with self.torch.no_grad(): vectors = self.model(encoded)['sentence_embedding'].cpu().numpy().astype('float64')
        pooled = np.average(vectors, axis=0, weights=[max(len(c),1) for c in chunks])
        norm = float(np.linalg.norm(pooled))
        vector = pooled/norm if norm else pooled
        return {'vector': vector.tolist(), 'tokens': len(ids), 'chunks': len(chunks), 'chunk_limit': size}


def similarity(a, b):
    if len(a) != len(b) or not a: raise ValueError('vector dimensions disagree')
    return math.fsum(x*y for x,y in zip(a,b))


def ordinary(state, ranks, embeddings, state_vector):
    p = predictor_payload(state, ranks); actions = p['actions']; candidates = state['candidates']
    bm = bm25(state['question'], candidates)
    rank = {i: 1/n for seq in ranks.values() for n,i in enumerate(seq,1)}
    semantic = {c['quote_id']: similarity(embeddings['question'], embeddings[c['quote_id']]) for c in candidates}
    all_scores = {m: {} for m in METHODS[:4]}
    for a, ids in actions.items():
        x, y = ids
        all_scores['bm25_sum'][a] = math.fsum(bm[i] for i in ids)
        all_scores['rank_sum'][a] = math.fsum(rank[i] for i in ids)
        all_scores['semantic_sum'][a] = math.fsum(semantic[i] for i in ids)/2
        all_scores['semantic_diversity'][a] = all_scores['semantic_sum'][a] - .25*similarity(embeddings[x], embeddings[y]) - .25*math.fsum(similarity(embeddings[i],state_vector) for i in ids)/2
    return {m: {'scores': scores, 'choice': select(scores, actions)} for m,scores in all_scores.items()}


INDIVIDUAL_PROMPT = ('Predict the improvement in YOUR revised answer from adding each candidate INDIVIDUALLY, relative to reconsidering the current answer without new evidence. '
    'The supplied pairs are the eventual budget-two choices, but here score each single candidate independently, not its best possible pair. '
    'Consider current evidence, initial answer, missing facts, redundancy and scope. Within-modality rank is advisory. '
    'Return only JSON {"scores":{candidate_quote_id: numeric_gain}} with exactly all supplied candidate IDs and finite gains in [-1,1]. Do not answer the question.')


def individual_choice(result, candidates, actions):
    if set(result) != {'scores'} or not isinstance(result['scores'],dict): raise ValueError('invalid individual scores')
    scores = result['scores']
    if set(scores) != {c['quote_id'] for c in candidates}: raise ValueError('individual coverage mismatch')
    if any(type(v) not in (int,float) or not math.isfinite(v) or not -1 <= v <= 1 for v in scores.values()): raise ValueError('invalid individual value')
    summed = {a: math.fsum(scores[i] for i in ids) for a,ids in actions.items()}
    return {'scores': scores, 'pair_scores': summed, 'choice': select(summed,actions)}
