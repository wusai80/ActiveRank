"""Record assistant source review; this is not independent scoring or a reader run."""
from collections import Counter
import json
from pathlib import Path
from inspect_mmqa_library_structure import sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/mmqa-table-text-candidates-20261117'

# Indices refer to the previously frozen sample; decisions were made after
# reading complete native tables and all annotated supporting text paragraphs.
REVIEWS = [
    ('priority_ablation', [], 'Year 2007 uniquely identifies I Am Legend in the supplied table; paragraph names Willow Smith. Yes/no and prior-knowledge risks remain.'),
    ('wording_review', ['underspecified_relation'], '0:59 identifies the track, but the question omits music video and asks who is the dwarf in U2. Source identifies an actor in the promotional video.'),
    ('scoring_review', ['long_gold_span', 'named_character_shortcut_risk'], 'Elgin maps to You Got Served; Lil Saint description is supported, but gold includes a death event beyond a concise identity answer.'),
    ('wording_review', ['underspecified_referent'], '1993 identifies The Pelican Brief. Paragraph says a CIA agent killed Khamel, but does not explicitly identify Khamel as the assassin.'),
    ('scoring_review', ['long_gold_span'], 'Years 2012 and 2015 identify Royal Albert Hall; person is Prince Albert, whereas gold is a full explanatory clause.'),
    ('text_only_support_chain', ['table_relation_repeated_in_text'], 'Alan Ruck paragraph already gives Stuart Bondek, Spin City, and The Exorcist adaptation; second text gives 1973. All required relationships occur in text alone.'),
    ('scoring_review', ['long_gold_span', 'answer_granularity', 'duplicate_support_payloads'], 'Role identifies Jingle All the Way; locations are supported, but gold mixes cities, a mall, and a sentence about California. Three support entries repeat the same paragraph.'),
    ('priority_ablation', [], 'Role identifies the show; text gives July 28, 2008, while table gives only the year. Need test whether other text records repeat the role.'),
    ('shortcut_risk_review', ['partial_table_relation_repeated_in_text', 'yesno'], 'Text already names Miranda Cosgrove and Jack Black and describes the latter as a guitarist, although Summer Hathaway is absent. Table contribution may be small.'),
    ('priority_ablation', [], 'Actor-role table identifies Man in the Wilderness; text gives filming location near Covaleda. No explicit actor-role match in supplied text.'),
    ('wording_review', ['wrong_media_type'], 'Question calls Dora the Explorer a film, but source explicitly describes a series; table notes an episode. Do not silently correct the original question.'),
    ('priority_ablation', [], 'April Drennan maps to Hot Tub Time Machine; text gives Kodiak Valley Ski Resort. No explicit actor-role match in supplied text.'),
    ('priority_ablation', [], 'Exact $110 million budget identifies Real Steel; narrative text gives 2020, distinct from the 2011 production year.'),
    ('shortcut_risk_review', ['named_character_shortcut_risk'], 'Rizwan Khan is directly named in question and text alongside autism. Filmography is structurally linked but may be unnecessary for retrieval and answering.'),
    ('wording_review', ['character_actor_ambiguity'], 'Gold yes fits one actress playing both twins; literal question asks whether two characters are the same person. Supplied text describes distinct sisters.'),
    ('scoring_review', ['long_gold_span', 'answer_granularity'], 'Role identifies House on Haunted Hill; source distinguishes Ennis House exteriors from sound stages. Gold is a full sentence rather than a location set.'),
    ('wording_review', ['date_granularity', 'year_already_in_question'], 'Table identifies The Lion King, but question already says 1994 and asks when. Gold expects a full date without specifying granularity.'),
    ('wording_review', ['event_specific_vs_general_fact'], '18th place identifies Kentucky Derby. Text gives a general annual blanket count, not an explicitly dated blanket for that race; question wording also pluralizes the horse name.'),
    ('text_only_support_chain', ['table_relation_repeated_in_text'], 'A single text states 2016, Swara Bhaskar, the movie name and its meaning; it contains the table selection conditions and final answer.'),
    ('priority_ablation', ['named_character_shortcut_risk'], '2016 identifies Central Intelligence; text identifies Phil as Black Badger. Named-character retrieval might bypass the table and must be tested.'),
    ('wording_review', ['organization_vs_competition_roster'], 'Table roster does not contain Rug; text describes Rug as a noncompetitive YouTuber in the organization. Gold yes conflates organization membership with tournament team membership.'),
]


def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    for name, digest in manifest['outputs'].items():
        assert sha(OUT / name) == digest, name
    packets = [json.loads(line) for line in (OUT / 'audit-packets.jsonl').read_text().splitlines()]
    inventory = [json.loads(line) for line in (OUT / 'candidate-inventory.jsonl').read_text().splitlines()]
    assert len(packets) == len(REVIEWS) == 21
    reviewed = [dict(qid=p['qid'], disposition=category, issues=issues, explanation=why)
                for p, (category, issues, why) in zip(packets, REVIEWS)]
    conservative = [r for r in inventory if r['intermediate_cell_links_to_support']
                    and r['all_support_text_entities_linked_from_intermediate_cells']
                    and not r['bridge_literal_in_question']
                    and not r['all_nonboolean_answers_literal_in_table']]
    candidate_ids = {r['qid'] for r in conservative}
    counts = Counter(r['disposition'] for r in reviewed)
    review = {
        'reviewer': 'Codex assistant source inspection; not independent adjudication',
        'scope': '21 frozen sample questions, complete source tables and annotated text paragraphs',
        'sample': 'One previously exposed reference plus 20 deterministic sampled exact-link candidates.',
        'decisions_are_post_inspection': True,
        'counts': dict(counts), 'cases': reviewed,
        'conservative_structure_pool': {
            'criteria': ['Exact intermediate table-cell hyperlink matches supporting text entity',
                         'All supporting text entities matched by those cells',
                         'No literal intermediate answer in question',
                         'Not all nonboolean final answers literally present in table'],
            'count': len(conservative), 'unique_tables': len({r['table_id'] for r in conservative}),
            'yesno': sum('yesno' in r['answer_types'] for r in conservative),
            'ids': sorted(candidate_ids),
            'audited_dispositions_within_pool': dict(Counter(r['disposition'] for r in reviewed if r['qid'] in candidate_ids)),
            'warning': 'Heuristics are not semantic necessity tests. Includes candidates with audit issues; do not label all as clean.'
        },
        'decision': 'Existing supply is sufficient for a pilot screening pool; generate zero synthetic questions now.',
        'priority_question_ids': [r['qid'] for r in reviewed if r['disposition'] == 'priority_ablation'],
        'next_validation': ['Fixed separate table/text retrieval lists and fixed total context budget',
                            'Compare table-only, text-only, and fused contexts with the same reader',
                            'Keep no-context control to assess memorization',
                            'Do not insert gold support or intermediate labels into retrieval or fusion prompts',
                            'Keep sampling groups by table/entity to reduce train/test leakage'],
        'not_established': ['Actual single-library failure', 'Joint-reader success', 'LLM fusion advantage',
                            'Required sample size for a final statistical claim', 'Prevalence outside this selected question type'],
        'inference_calls_in_this_audit': 0, 'synthetic_questions_generated': 0,
    }
    target = OUT / 'source-review-addendum.json'
    with target.open('x') as f:
        json.dump(review, f, ensure_ascii=False, indent=2)
        f.write('\n')
    # Question-only artifact is separate from gold-bearing audit packets.
    qpath = OUT / 'priority-ablation-queries.jsonl'
    priority = set(review['priority_question_ids'])
    with qpath.open('x') as f:
        for p in packets:
            if p['qid'] in priority:
                f.write(json.dumps({'qid': p['qid'], 'question': p['question']}, ensure_ascii=False) + '\n')
    with (OUT / 'review-manifest.json').open('x') as f:
        json.dump({'parent_manifest_sha256': sha(OUT / 'manifest.json'),
                   'review_script_sha256': sha(Path(__file__)),
                   'outputs': {p.name: sha(p) for p in [target, qpath]}}, f, indent=2)
        f.write('\n')
    print(json.dumps({'source_review_counts': dict(counts), 'conservative_structure_candidates': len(conservative),
                      'priority_ablation_queries': len(priority), 'synthetic_questions_generated': 0}))


if __name__ == '__main__':
    main()
