"""Freeze thirty question-unseen cases before ranking or support inspection."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import prepare_mmqa_offline256 as inventory

OUT = ROOT/'outputs/mmqa-aggregate30-pool-20261126'
BASE = ROOT/'outputs/mmqa-confirmation37-preparation-20261125'
SEED = 'mmqa-aggregate-once-confirmation30-20261126-v1'
load, sha, records = inventory.load, inventory.sha, inventory.records


def write(name, obj):
    inventory.write(OUT/name, obj)


def main():
    assert not OUT.exists()
    inventory.OUT = OUT
    seen, texts, hashes = inventory.inventory()
    train = [dict(qid=q['qid'], question=q['question'], metadata={k: q['metadata'][k]
        for k in ('table_id', 'text_doc_ids', 'image_doc_ids', 'modalities', 'type')})
        for q in records(ROOT/'data/mmqa/MMQA_train.jsonl.gz')]
    texts |= {inventory.norm(q['question']) for q in train if q['qid'] in seen}
    old_resources = set().union(*(inventory.resources(q) for q in train if q['qid'] in seen))
    eligible = [q for q in train if set(q['metadata']['modalities']) == {'text', 'image'}
        and q['metadata']['text_doc_ids'] and q['metadata']['image_doc_ids']
        and q['qid'] not in seen and inventory.norm(q['question']) not in texts]
    eligible.sort(key=lambda q: hashlib.sha256((SEED+':'+q['qid']).encode()).hexdigest())
    chosen = []; selected_texts = set()
    for q in eligible:
        key = inventory.norm(q['question'])
        if key in selected_texts: continue
        chosen.append(dict(q, index=len(chosen)+1)); selected_texts.add(key)
        if len(chosen) == 30: break
    assert len(chosen) == 30
    assert not seen & {q['qid'] for q in chosen}
    OUT.mkdir()
    write('exposure-registry.json', dict(seen_qids=sorted(seen), normalized_questions=sorted(texts), input_hashes=hashes))
    write('questions.json', chosen)
    write('inference-questions.json', [{k: q[k] for k in ('index', 'qid', 'question')} for q in chosen])
    write('sample-lock.json', dict(seed=SEED, qids=[q['qid'] for q in chosen], selected_count=30,
        eligible_count=len(eligible), seen_qid_count=len(seen), support_labels_or_scores_used=False,
        selection='First30 unique normalized questions in one predeclared hash order; no budget/initial-state/outcome filtering and no replacements.',
        questions_sharing_prior_metadata_resources=sum(bool(inventory.resources(q)&old_resources) for q in chosen),
        type_counts=dict(Counter(q['metadata']['type'] for q in chosen)),
        qualification='Question/text unseen in conservative local exposure registry. Official train split. Not resource-disjoint, pretraining-clean or official test evaluation.'))
    text = {r['id']: r for r in load(BASE/'text-catalog.json')}
    image = {r['id']: r for r in load(BASE/'image-catalog.json')}
    old_t, old_i = set(text), set(image)
    need_t = {i for q in chosen for i in q['metadata']['text_doc_ids']}
    need_i = {i for q in chosen for i in q['metadata']['image_doc_ids']}
    for d in records(ROOT/'data/mmqa/MMQA_texts.jsonl.gz'):
        if d['id'] in need_t and d['id'] not in text:
            text[d['id']] = dict(d, library='text', text=d['title']+'\n'+d['text'], entity_key=inventory.entity_key(d['title'], d['url']))
    for d in records(ROOT/'data/mmqa/MMQA_images.jsonl.gz'):
        if d['id'] in need_i: image.setdefault(d['id'], d)
    assert need_t <= text.keys() and need_i <= image.keys()
    write('text-catalog.json', [text[i] for i in sorted(text)])
    write('image-catalog.json', [image[i] for i in sorted(image)])
    table_ids = {q['metadata']['table_id'] for q in chosen}
    tables = [t for t in records(ROOT/'data/mmqa/MMQA_tables.jsonl.gz') if t['id'] in table_ids]
    assert {t['id'] for t in tables} == table_ids
    write('common-tables.json', tables)
    write('protocol.json', dict(questions=30, budget=30, horizon=36, max_model_calls=90,
        initialization='Two fresh same-model original needs/parameter calls, shared by all arms.',
        feedback='At most one fresh aggregation response per question after8 static-jump reads; retain naturally early initial stops and failures in all30 denominator.',
        methods=['static_jump', 'candidate_only', 'candidate_stop', 'joint_dynamic'],
        training=False, parameter_tuning=False, outcome_based_sampling=False,
        final_answer_calls=False, scoring='Complete official support coverage, planned reading counts, actual call/token cost; labels only after all plans sealed.',
        failure='Keep every sampled case. Initial failure shared fallback; feedback contract failure shared baseline. No semantic retries or replacements.',
        backend='Same GPT model as pilot. User authorized at most90 effective model calls on20261126.'))
    write('preparation-summary.json', dict(questions=30, eligible=len(eligible), new_texts=len(set(text)-old_t),
        new_images=len(set(image)-old_i), total_texts=len(text), total_images=len(image), tables=len(tables), model_calls=0))
    write('preparation-lock.json', dict(hashes={p.name: sha(p) for p in sorted(OUT.glob('*.json'))},
        source_train_sha256=sha(ROOT/'data/mmqa/MMQA_train.jsonl.gz'), support_labels_used=False, script_sha256=sha(Path(__file__))))
    print(json.dumps(load(OUT/'preparation-summary.json')), flush=True)


if __name__ == '__main__': main()
