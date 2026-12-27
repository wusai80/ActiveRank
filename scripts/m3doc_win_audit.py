"""Post-hoc, local-only audit of frozen M3Doc/Grok outcomes. No model calls."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'outputs/m3doc-grok-comparison-20261116'
OUT = ROOT / 'outputs/m3doc-win-audit-20261117'

# Human-readable observations from direct inspection of the saved PNG pixels.
# These are exploratory explanations, not independent labels or causal tests.
NOTES = {
    'eb292e02d2bf514866014b4aab480af3': {
        'short_name': 'Liberton Tower castle',
        'interpretation': 'Conflicting evidence / answer-versus-abstention, not a clean joint-complementarity win.',
        'observation': 'P01 infobox says Built 15th century; P07 table says 17th century. Both LLM selectors include P01 and P07. Joint reader cites exactly those shared pages; relevance reader abstains. Joint replaces P14 with P05, not the central evidence pair.',
        'key_ids': ['P01', 'P07'], 'visually_checked_ids': ['P01', 'P07'],
        'caveat': 'No repeat or page ablation: conflict handling, distractors, presentation, and reader variability remain confounded.'},
    'bf9ceb53d6cd876e29ecb40a865cc664': {
        'short_name': 'Actor in Brooklyn Nine-Nine and Big Love',
        'interpretation': 'Recover a named subject / direct answer page.',
        'observation': 'P01 is an unnamed filmography continuation with both shows. P02 is the same document’s title/lead naming Joel McKinnon Miller and both roles. Baseline document dedup excludes P02 despite its retrieval rank 2. Both LLM readers cite only P02.',
        'key_ids': ['P02'], 'visually_checked_ids': ['P01', 'P02'],
        'caveat': 'P02 alone supplies the answer; this is not evidence that cross-document combination is necessary.'},
    'a7674510ffb962fbfdf99d5a4b1d34fa': {
        'short_name': 'Atanu Ghosh 2007 Bengali telefilms',
        'interpretation': 'Recover table ownership and headers across a page break.',
        'observation': 'P01 has the three 2007 Bengali rows without the table heading. P02 supplies Telefilms, the director’s name, and Year/Film/Language/Cast column headers. Both LLM contexts select four pages from this single document.',
        'key_ids': ['P01', 'P02'], 'visually_checked_ids': ['P01', 'P02'],
        'caveat': 'Question says featured Atanu Ghosh speaking Bengali; the table says directed by him and lists other actors. Gold follows the table-filter intent, not the literal question premise.'},
    '3a0601e3f6eb5c24d63a6b4c4dd127bc': {
        'short_name': 'Compare Geoff Stults film dates',
        'interpretation': 'Select the requested temporal attribute after identifying the film.',
        'observation': 'Baseline already includes the relevant film and actor documents but lacks P07, the filmography page showing She’s Out of My League (2010) and L!fe Happens (2011). Both LLM selectors add P07 and use the same four-page context.',
        'key_ids': ['P07'], 'visually_checked_ids': ['P07'],
        'caveat': 'Page-content explanation; not a controlled removal test.'},
    '871e09ce0d6dd22c33e2abc5e070ded3': {
        'short_name': 'Willow Smith in the 2007 Goldsman film',
        'interpretation': 'Recover the specific cast relation inside an already-found document.',
        'observation': 'P02 contains a casting paragraph explicitly identifying Willow Smith as Marley. It belongs to the same I Am Legend document as baseline P01, and was removed by document dedup. Both LLM contexts contain four pages from this one document.',
        'key_ids': ['P02'], 'visually_checked_ids': ['P02'],
        'caveat': 'Gold supporting-document recall stays 0.5 because the PDF contains alternative evidence; support-ID coverage is not answer sufficiency.'},
    'c7d053145a537576d3fd3670fb94a2ac': {
        'short_name': 'Robert Harvey playing club',
        'interpretation': 'Answer naming / exact-match artifact.',
        'observation': 'Baseline says St Kilda; both LLM methods say St Kilda Football Club. Shared P01 names the same club and supports Harvey’s playing, coaching, and Brownlow history. This official EM gain does not establish recovery of a different fact.',
        'key_ids': ['P01'], 'visually_checked_ids': ['P01'],
        'caveat': 'Keep official EM unchanged; semantic equivalence is an audit observation, not a new official score.'},
    '630efae1a0386b020e92c5e498915294': {
        'short_name': 'Publication country of two magazines',
        'interpretation': 'Recover the exact requested country field rather than another topical page.',
        'observation': 'Baseline P03 is Golf Digest recognition/cover discussion. LLMs add P20, the same document’s first page whose infobox explicitly states Country United States; the other magazine’s country was already available in P01.',
        'key_ids': ['P20'], 'visually_checked_ids': ['P03', 'P20'],
        'caveat': 'Strong page-level field-selection example, but both relevance and joint prompts succeed.'},
    'de367b46c7a85e3dd1c1faabcdbaa475': {
        'short_name': 'Korabi undisclosed-fee transfers',
        'interpretation': 'Reject a topical footer and restore a cross-page table for exhaustive enumeration.',
        'observation': 'Baseline P01 is the article footer, club-season links and transfer-window navigation. P07 contains Transfers/In headers and initial From/Fee rows; P04 continues the table with more source clubs. Both LLMs select the two table pages, yielding nine distinct clubs.',
        'key_ids': ['P04', 'P07'], 'visually_checked_ids': ['P01', 'P04', 'P07'],
        'caveat': 'Both LLM methods select four pages of one document. Cross-page completeness is useful; cross-source fusion is not established.'},
    '8d86a18b1ca49b592daa45413c77ed7d': {
        'short_name': 'Nora’s boyfriend',
        'interpretation': 'Negative control: evidence retained, reader abstains on a questionable relationship premise.',
        'observation': 'All three methods retain P01/P02. P01 cast list calls Bud McNulty Nora’s husband; added LLM P03 again says she is married to him. Baseline answers Bud McNulty; both LLM readers abstain. Key answer-bearing evidence was not dropped.',
        'key_ids': ['P01', 'P02'], 'visually_checked_ids': ['P01', 'P03'],
        'caveat': 'Question says boyfriend. Premise mismatch is plausible; causation of abstention is not demonstrated without an intervention.'},
    '82cc8e753747c05a332a9505c8cfbea9': {
        'short_name': 'Wrestling event promoters (F1-only change)',
        'interpretation': 'Small surface-form gain, no EM improvement.',
        'observation': 'F1 rises 0.45 to 0.50, while both remain EM=0. Baseline and LLM answers name the same two organizations with accent/acronym differences.',
        'key_ids': [], 'visually_checked_ids': [],
        'caveat': 'Not counted among the eight EM wins; no visual attribution claimed.'},
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    scores = json.loads((RUN / 'evaluation/per-query.json').read_text())
    preds_path = ROOT / 'outputs/m3doc-retrieval-results-20261116/raw/predictions.json'
    preds = json.loads(preds_path.read_text())
    gold_path = Path('/private/tmp/activerank-mmqa-dev.jsonl.gz')
    with gzip.open(gold_path, 'rt') as f:
        gold = {x['qid']: x for x in map(json.loads, f) if x['qid'] in scores}
    wins = [q for q, v in scores.items() if v['joint_selection']['list_em'] > v['document_diversity']['list_em']]
    losses = [q for q, v in scores.items() if v['joint_selection']['list_em'] < v['document_diversity']['list_em']]
    assert len(scores) == 50 and len(wins) == 8 and len(losses) == 1
    def modalities(q):
        return '+'.join(sorted(set(gold[q]['metadata']['modalities'])))
    cases = []
    inspected = {}
    for qid, note in NOTES.items():
        v = scores[qid]
        page_ids = set(i for arm in v.values() for i in arm['selected_ids'])
        pages = {}
        for pid in sorted(page_ids):
            doc, page, score = preds[qid]['page_retrieval_results'][int(pid[1:]) - 1]
            asset = RUN / 'candidate-images' / f'{doc}-p{page:04d}.png'
            pages[pid] = {'doc_id': doc, 'page_number': page + 1, 'retrieval_rank': int(pid[1:]),
                          'retrieval_score': score, 'image': str(asset)}
            if pid in note['visually_checked_ids']:
                inspected[str(asset)] = sha(asset)
        bdocs = {pages[i]['doc_id'] for i in v['document_diversity']['selected_ids']}
        added = set(v['joint_selection']['selected_ids']) - set(v['document_diversity']['selected_ids'])
        cases.append({'qid': qid, 'question': gold[qid]['question'], 'modalities': modalities(qid),
            'gold_answers': [a['answer'] for a in gold[qid]['answers']], 'official_scores_and_outputs': v,
            'pages': pages, 'joint_added_pages_from_already_selected_documents': sorted(i for i in added if pages[i]['doc_id'] in bdocs),
            'manual_posthoc_audit': note})
    def recall_change(q):
        d = scores[q]['joint_selection']['document_recall'] - scores[q]['document_diversity']['document_recall']
        return 'up' if d > 0 else 'down' if d < 0 else 'unchanged'
    raw4 = ['P01', 'P02', 'P03', 'P04']
    cached_raw4 = sum(any(x['selected_ids'] == raw4 for x in v.values()) for v in scores.values())
    summary = {
        'scope': 'Exploratory post-hoc audit of all 8 joint EM wins, 1 loss, and 1 F1-only improvement; no new inference.',
        'joint_vs_baseline': {'wins': 8, 'losses': 1, 'ties': 41},
        'relevance_vs_baseline': {'wins': 7, 'losses': 1, 'ties': 42},
        'win_modalities': dict(Counter(modalities(q) for q in wins)),
        'all50_modalities': dict(Counter(modalities(q) for q in scores)),
        'baseline_abstentions_among_joint_wins': sum(not scores[q]['document_diversity']['answers'] for q in wins),
        'support_document_recall_changes_among_wins': dict(Counter(recall_change(q) for q in wins)),
        'wins_adding_pages_from_existing_baseline_documents': sum(bool(c['joint_added_pages_from_already_selected_documents']) for c in cases if c['qid'] in wins),
        'main_interpretation': 'Most observed gains fit page-level answer sufficiency and restoring context lost by strict one-page-per-document deduplication. Not established as uniquely multimodal or uniquely LLM capability.',
        'critical_caveats': ['St Kilda vs St Kilda Football Club is a same-entity EM artifact.',
            'The sole joint-over-relevance EM win has conflicting dates, and both methods retain the two central evidence pages.',
            'The sole loss retains baseline answer-bearing pages; relation premise differs from visible evidence.',
            'Atanu Ghosh question wording says speaking/featured; the table actually lists films he directed.',
            'No deletion/insertion tests or repeated readers; case explanations are not causal estimates.',
            'Current baseline is strict document-diversity selection, not an exhaustive comparison to ordinary IR methods.'],
        'next_minimal_control_not_executed': {'method': 'Original ColPali top four pages with no document deduplication',
            'existing_identical_contexts_reusable': cached_raw4, 'new_reader_calls_needed': 50 - cached_raw4,
            'reason': 'Separates LLM benefit from repairing the document-deduplication heuristic.'},
        'official_metrics_unchanged': True,
    }
    OUT.mkdir(exist_ok=True)
    for name, value in [('summary.json', summary), ('cases.json', cases), ('visually-inspected-images.json', inspected)]:
        with (OUT / name).open('x') as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write('\n')
    manifest = {'inputs': {str(p): sha(p) for p in [RUN / 'manifest.json', RUN / 'evaluation/per-query.json', preds_path, gold_path]},
                'script_sha256': sha(__file__), 'outputs': {p.name: sha(p) for p in OUT.iterdir() if p.is_file()}}
    with (OUT / 'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
