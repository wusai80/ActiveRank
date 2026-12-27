#!/usr/bin/env python3
"""Freeze document-disjoint sampling before question/source inspection."""
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeprobe.data import parse_record, sha256
from activeprobe.utility_measurement import write_new

OUT = ROOT / 'outputs/evidence-sets-pilot-v8'
SEED = 'evidence-sets-v8-20261112-01'


def order(value): return hashlib.sha256((SEED + ':' + str(value)).encode()).hexdigest()


def main():
    old = json.loads((ROOT / 'outputs/utility-p0-calibration-v1/manifest.json').read_text())
    excluded = set(old['exposed_document_names']); cached_docs = set(); valid = {}; docs = {}; invalid = []
    dataset = ROOT / 'data/mmdocrag/dev_20.jsonl'
    # parse_record validates labels, but only its label-free Example leaves this step.
    # No quality, gold modality, gold IDs, or answer text enters sampling decisions.
    for line in dataset.read_text().splitlines():
        raw = json.loads(line)
        try: example, _ = parse_record(raw)
        except ValueError:
            invalid.append(raw['q_id']); continue
        valid[example.q_id] = example; docs[example.q_id] = raw['doc_name']
        if any((ROOT / 'data/mmdocrag' / c.img_path).is_file() for c in example.candidates if c.modality == 'image'):
            cached_docs.add(raw['doc_name'])
    excluded |= cached_docs
    eligible = defaultdict(list)
    for q, example in valid.items():
        if docs[q] not in excluded and sum(c.modality == 'text' for c in example.candidates) >= 4 and sum(c.modality == 'image' for c in example.candidates) >= 3:
            eligible[docs[q]].append(q)
    selected_docs = sorted(eligible, key=order)[:4]
    if len(selected_docs) != 4: raise ValueError('not enough eligible documents')
    selected = [min(eligible[d], key=order) for d in selected_docs]
    OUT.mkdir(parents=True, exist_ok=False)
    write_new(OUT / 'sampling.json', {'seed': SEED, 'rule': 'first4 docs by SHA256(seed:doc), then first eligible q per doc by SHA256(seed:q)',
              'dataset_sha256': sha256(dataset), 'source_script_sha256': sha256(Path(__file__)),
              'exposed_registry_sha256': sha256(ROOT / 'outputs/utility-p0-calibration-v1/manifest.json'),
              'known_content_exposed_q_ids': old['all_exposed_q_ids'], 'excluded_documents': sorted(excluded),
              'additional_cached_image_documents': sorted(cached_docs - set(old['exposed_document_names'])),
              'eligible_document_count': len(eligible), 'eligible_question_count': sum(map(len, eligible.values())),
              'invalid_q_ids': invalid, 'selected': [{'q_id': q, 'doc_name': docs[q]} for q in selected],
              'selection_uses_labels': False, 'global_question_modality_metadata_previously_inspected': True,
              'claim': 'Development pilot, disjoint from recorded content-exposed/cached-image documents, not pristine external test',
              'replacement_policy': 'No substitution after source/answer inspection; reference uncertainty and retrieval misses retained'})
    write_new(OUT / 'online-examples.json', [asdict(valid[q]) for q in selected])
    write_new(OUT / 'sampling-lock.json', {p.name: sha256(p) for p in OUT.iterdir() if p.is_file()})
    print('Frozen 4 documents/questions before inspecting their contents; full image pool will be read before semantic shortlist construction.')
    for q in selected:
        e = valid[q]
        print(q, docs[q], 'texts', sum(c.modality == 'text' for c in e.candidates), 'images', sum(c.modality == 'image' for c in e.candidates))


if __name__ == '__main__': main()
