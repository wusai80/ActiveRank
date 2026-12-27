"""Find existing table->text chains. Gold is used for audit only, never ranking."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from inspect_mmqa_library_structure import records, FILES, DEV, CORPUS, entity_key, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-table-text-candidates-20261117'
REFERENCE = '871e09ce0d6dd22c33e2abc5e070ded3'
SEED = 'mmqa-table-text-structure-audit-20261117-v1'


def norm(value):
    return re.sub(r'\W+', ' ', str(value).casefold()).strip()


def main():
    OUT.mkdir(exist_ok=False)
    corpus = set(json.loads(CORPUS.read_text()))
    queries = [q for q in records(DEV) if q['metadata']['type'] == 'Compose(TextQ,TableQ)']
    needed_text = {s['doc_id'] for q in queries for s in q['supporting_context'] if s['doc_part'] == 'text'}
    texts = {x['id']: x for x in records(FILES['text']) if x['id'] in needed_text}
    tables = {x['id']: x for x in records(FILES['table'])}
    inventory, packets = [], {}
    for q in queries:
        m = q['metadata']
        t = tables[m['table_id']]
        support = [texts[s['doc_id']] for s in q['supporting_context'] if s['doc_part'] == 'text']
        support_keys = {entity_key(x['title'], x['url']) for x in support}
        intermediate = [a for step in m['intermediate_answers'] for a in step]
        indices = sorted({tuple(ij) for a in intermediate for ij in a.get('table_indices', [])})
        cells = [t['table']['table_rows'][i][j] for i, j in indices]
        cell_links = {entity_key(link.get('wiki_title', ''), link.get('url', ''))
                      for cell in cells for link in cell['links']}
        table_content = ' ' + norm(' '.join(c['text'] for row in t['table']['table_rows'] for c in row)) + ' '
        qcontent = ' ' + norm(q['question']) + ' '
        bridges = [str(a['answer']) for a in intermediate]
        answers = [str(a['answer']) for a in q['answers']]
        lexical_answers = [a for a in q['answers'] if a['type'] != 'yesno']
        rec = {
            'qid': q['qid'], 'table_id': t['id'], 'support_text_ids': [x['id'] for x in support],
            'intermediate_cell_links_to_support': bool(cell_links & support_keys),
            'all_support_text_entities_linked_from_intermediate_cells': support_keys <= cell_links,
            'all_support_ids_in_current_corpus': all(s['doc_id'] in corpus for s in q['supporting_context']),
            'intermediate_cell_count': len(indices), 'support_text_count': len(support),
            'answer_types': sorted({a['type'] for a in q['answers']}),
            'bridge_literal_in_question': any(norm(a) and ' ' + norm(a) + ' ' in qcontent for a in bridges),
            'all_nonboolean_answers_literal_in_table': bool(lexical_answers) and all(
                norm(a['answer']) and ' ' + norm(a['answer']) + ' ' in table_content for a in lexical_answers),
        }
        inventory.append(rec)
        packets[q['qid']] = {
            'qid': q['qid'], 'question': q['question'], 'gold_answers_audit_only': answers,
            'intermediate_answers_audit_only': bridges, 'flags': rec,
            'table': t, 'intermediate_table_indices_audit_only': indices, 'support_texts': support,
        }
    linked = [r for r in inventory if r['intermediate_cell_links_to_support']]
    order = sorted((r['qid'] for r in linked if r['qid'] != REFERENCE),
                   key=lambda qid: hashlib.sha256((SEED + qid).encode()).hexdigest())
    sample = [REFERENCE] + order[:20]
    locked = {
        'purpose': 'Existing dev questions matching table entity identification followed by text answering.',
        'seed': SEED, 'selection': 'Reference plus 20 smallest SHA256(seed+qid) among other exact-link candidates.',
        'audit_sample_ids': sample,
        'remaining_unread_linked_candidate_ids': [qid for qid in order if qid not in sample],
        'remaining_ids_are_not_guaranteed_unexposed': True,
        'generation_policy': 'Defer generation when at least 100 exact-link candidates exist; this is a pilot supply threshold, not a power calculation.',
        'causal_necessity': 'Not established by annotations, exact links, or lexical flags. Requires controlled single-library and joint answering.',
        'audit_gold_is_not_selector_input': True,
        'synthetic_questions_generated': 0,
    }
    counts = Counter()
    for r in linked:
        for key in ('all_support_text_entities_linked_from_intermediate_cells', 'all_support_ids_in_current_corpus',
                    'bridge_literal_in_question', 'all_nonboolean_answers_literal_in_table'):
            counts[key] += r[key]
        counts['yesno'] += 'yesno' in r['answer_types']
    summary = {
        'table_text_annotated_queries': 411, 'matching_direction_queries': len(queries),
        'exact_intermediate_cell_link_candidates': len(linked),
        'exact_link_unique_tables': len({r['table_id'] for r in linked}),
        'exact_link_unique_support_texts': len({tid for r in linked for tid in r['support_text_ids']}),
        'exact_link_flags': dict(counts), 'audit_sample_count': len(sample),
        'lexical_flags_are_only_heuristics': True,
    }
    for name, value in [('selection-lock.json', locked), ('summary.json', summary)]:
        (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    for name, values in [('candidate-inventory.jsonl', inventory), ('audit-packets.jsonl', [packets[qid] for qid in sample])]:
        with (OUT / name).open('x') as f:
            for value in values:
                f.write(json.dumps(value, ensure_ascii=False) + '\n')
    manifest = {
        'inputs': {str(p): sha(p) for p in [FILES['text'], FILES['table'], DEV, CORPUS]},
        'scripts': {str(p): sha(p) for p in [Path(__file__), ROOT / 'scripts/inspect_mmqa_library_structure.py']},
        'outputs': {p.name: sha(p) for p in OUT.iterdir() if p.is_file()},
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
