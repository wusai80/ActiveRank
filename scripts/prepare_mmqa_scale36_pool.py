"""Metadata-only, direct-resource-disjoint expansion; never outcome selection."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/private/tmp/activerank-expanded-deps-20261122')
from inspect_mmqa_library_structure import entity_key

SOURCE = ROOT/'outputs/mmqa-expanded-pool-20261122'
OUT = ROOT/'outputs/mmqa-scale36-pool-20261122'
SEED = 'single-llm-dynamic-scale-v1'


def load(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f: json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n')
def records(p):
    with gzip.open(p, 'rt') as f:
        yield from map(json.loads, f)
def norm(s): return re.sub(r'\W+', ' ', unicodedata.normalize('NFKC', s).casefold()).strip()
def resources(q):
    m = q['metadata']
    return {'table:'+m['table_id']} | {'text:'+s for s in m['text_doc_ids']} | {'image:'+s for s in m['image_doc_ids']}


def inventory():
    """Conservative local exposure registry; no answers or support labels."""
    paths = set()
    output = ROOT/'outputs'
    for name in ('protocol.json', 'sample-lock.json'):
        paths.update(output.rglob(name))
    for directory in output.glob('*/inputs'):
        paths.update(directory.glob('*.json'))
    paths.update(output.glob('*/jobs/*/input.json'))
    paths.update(output.glob('*/requests/*.json'))
    ids, texts, manifest, hits = set(), set(), {}, {}
    for p in sorted(paths):
        obj = load(p)
        if not isinstance(obj, dict): continue
        qi, qt = set(), set()
        if p.name == 'sample-lock.json': qi.update(q for q in obj.get('qids', []) if isinstance(q, str))
        if p.name == 'protocol.json':
            questions = obj.get('questions', [])
            # Some historical protocols record only a question count here.
            if isinstance(questions, int): questions = []
            assert isinstance(questions, (list, dict)), str(p)
            for q in questions:
                if isinstance(q, dict):
                    if isinstance(q.get('qid'), str): qi.add(q['qid'])
                    if isinstance(q.get('question'), str): qt.add(norm(q['question']))
        elif p.name != 'sample-lock.json':
            if isinstance(obj.get('qid'), str): qi.add(obj['qid'])
            if isinstance(obj.get('question'), str): qt.add(norm(obj['question']))
        if qi or qt:
            ids |= qi; texts |= qt; manifest[str(p)] = sha(p)
            hits[str(p)] = {'qid_count':len(qi), 'question_count':len(qt)}
    return ids, texts, manifest, hits


def prepare():
    assert not OUT.exists()
    for name, digest in load(SOURCE/'delivery-manifest.json').items(): assert sha(SOURCE/name) == digest
    old = load(SOURCE/'sample-lock.json'); seen_ids, seen_texts, exposure_manifest, hits = inventory()
    # Strip answers/support immediately; selection can access only these fields.
    train = {q['qid']: {'qid':q['qid'], 'question':q['question'], 'metadata':{
        k:q['metadata'][k] for k in ('table_id','text_doc_ids','image_doc_ids','modalities','type')}}
        for q in records(ROOT/'data/mmqa/MMQA_train.jsonl.gz')}
    seen_ids |= set(old['qids']); prior_train = seen_ids & set(train)
    previous_resources = set().union(*(resources(train[q]) for q in prior_train))
    previous_texts = seen_texts | {norm(train[q]['question']) for q in prior_train}
    group_by = {q:g for g,qs in old['all_eligible_groups'].items() for q in qs}
    eligible = set(group_by)
    candidates = {q:train[q] for q in eligible if q not in seen_ids
                  and norm(train[q]['question']) not in previous_texts
                  and not resources(train[q]) & previous_resources}
    order = sorted(candidates, key=lambda q:hashlib.sha256((SEED+':'+q).encode()).hexdigest())
    selected, skipped, used, question_keys = [], [], set(), set()
    for q in order:
        rs = resources(candidates[q]); text = norm(candidates[q]['question'])
        if rs & used or text in question_keys:
            skipped.append(q); continue
        selected.append(q); used |= rs; question_keys.add(text)
    assert len(selected) >= 20, 'Insufficient directly disjoint questions for first20 gate'
    # No alternate seeds, greedy reordering, score/label filters or replacements.
    chosen = [dict(candidates[q], index=i, original_connected_group=group_by[q]) for i,q in enumerate(selected,1)]
    write(OUT/'exposure-registry.json', {'seen_qids':sorted(seen_ids),'normalized_question_count':len(seen_texts),
        'prior_train_qids':sorted(prior_train),'input_hashes':exposure_manifest,'file_counts':hits})
    write(OUT/'sample-lock.json', {'qids':selected, 'seed':SEED, 'candidate_qids_in_hash_order':order,
        'skipped_conflicting_qids':skipped,'candidate_count':len(candidates),'selected_count':len(selected),
        'target100_not_reached':'Fixed-order greedy direct-resource-disjoint selection; no relaxing overlap or changing seed to inflate sample.',
        'selection':'Exclude all locally recorded prior qids/normalized questions and their metadata resources; eligible pool already excludes every official-dev metadata resource. Select greedily by fixed hash with pairwise resource and normalized-question uniqueness.',
        'group_qualification':'Selected direct metadata resources are disjoint, but original full-universe transitive connected groups have been seen. Not new-connected-group generalization.',
        'original_group_counts':dict(Counter(group_by[q] for q in selected)),
        'first_gate_indices':list(range(1,21)), 'labels_or_retrieval_scores_used':False})
    write(OUT/'questions.json', chosen)
    old_text = {d['id']:d for d in load(SOURCE/'text-catalog.json')}
    old_image = {d['id']:d for d in load(SOURCE/'image-catalog.json')}
    tids = set(old_text) | {x for q in chosen for x in q['metadata']['text_doc_ids']}
    iids = set(old_image) | {x for q in chosen for x in q['metadata']['image_doc_ids']}
    for d in records(ROOT/'data/mmqa/MMQA_texts.jsonl.gz'):
        if d['id'] in tids and d['id'] not in old_text:
            old_text[d['id']] = dict(d, library='text', text=d['title']+'\n'+d['text'], entity_key=entity_key(d['title'],d['url']))
    for d in records(ROOT/'data/mmqa/MMQA_images.jsonl.gz'):
        if d['id'] in iids: old_image.setdefault(d['id'],d)
    assert set(old_text)==tids and set(old_image)==iids
    write(OUT/'text-catalog.json',[old_text[k] for k in sorted(old_text)])
    write(OUT/'image-catalog.json',[old_image[k] for k in sorted(old_image)])
    table_ids = {q['metadata']['table_id'] for q in chosen}
    tables = [t for t in records('/private/tmp/activerank-mmqa-tables.jsonl.gz') if t['id'] in table_ids]
    assert {t['id'] for t in tables} == table_ids
    write(OUT/'common-tables.json',tables)
    receipts = load(SOURCE/'image-receipts.json')['files']; plan={}; copied=0
    for did,d in sorted(old_image.items()):
        dest=OUT/'original-images'/(did+Path(d['path']).suffix)
        if did in receipts:
            assert sha(receipts[did]['path'])==receipts[did]['sha256']
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(receipts[did]['path'],dest);copied+=1
        plan[did]={'path':d['path'],'output_path':str(dest)}
    write(OUT/'image-download-plan.json',plan);shutil.copyfile(SOURCE/'zip-index.json',OUT/'zip-index.json')
    names=['sample-lock.json','questions.json','text-catalog.json','image-catalog.json','common-tables.json','image-download-plan.json']
    write(OUT/'corpus-lock.json',{'questions':len(chosen),'text_count':len(tids),'image_count':len(iids),'cached_images':copied,
        'new_images':len(iids)-copied,'hashes':{n:sha(OUT/n) for n in names},'support_labels_used':False,
        'script_sha256':sha(Path(__file__)),'source_manifest_sha256':sha(SOURCE/'delivery-manifest.json')})
    print(json.dumps({'selected':len(selected),'candidate_count':len(candidates),'prior_train_excluded':len(prior_train),
        'texts':len(tids),'images':len(iids),'cached_images':copied,'new_images':len(iids)-copied,
        'original_component_counts':dict(Counter(group_by[q] for q in selected))}))


def fetch():
    import mmqa_fusion_v16 as assets
    assets.OUT=OUT
    assets.fetch_images()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','fetch'])
    globals()[parser.parse_args().command]()
