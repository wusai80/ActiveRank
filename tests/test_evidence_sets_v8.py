from copy import deepcopy
import unittest
from activeprobe.evidence_sets_v8 import action_space, predictor_payload, rank_sum_baseline, validate_output


def fixture():
    return {'q_id': 1, 'question': 'Which facts complete the answer?', 'observations': [{'quote_id': 'prior', 'content': 'Background'}],
            'initial_answer': {'answer': 'Missing details.', 'citations': ['prior']},
            'candidates': [{'quote_id': i, 'modality': m, 'content': i} for m, ids in [('text', ['t1', 't2']), ('image', ['i1', 'i2'])] for i in ids]}


class EvidenceSetTests(unittest.TestCase):
    def test_lower_ranked_pair_can_win_without_modality_quota(self):
        s = fixture(); ranks = {'text': ['t1', 't2'], 'image': ['i1', 'i2']}
        p = predictor_payload(s, ranks); self.assertEqual(len(p['actions']), 6)
        target = next(a for a, ids in p['actions'].items() if set(ids) == {'t2', 'i2'})
        scores = {a: float(a == target) for a in p['actions']}
        self.assertEqual(validate_output({'scores': scores}, p['actions'], 'utility'), target)
        self.assertEqual(len(rank_sum_baseline(s['candidates'], ranks)['scores']), 6)

    def test_action_identity_independent_of_rank_and_input_order(self):
        s = fixture(); a = action_space(s['candidates'], {'text': ['t1', 't2'], 'image': ['i1', 'i2']})
        b = action_space(list(reversed(s['candidates'])), {'image': ['i2', 'i1'], 'text': ['t2', 't1']})
        self.assertEqual(a, b)

    def test_arbitrary_modality_count_and_combinatorial_guard(self):
        s = fixture(); s['candidates'].append({'quote_id': 'audio1', 'modality': 'audio', 'content': 'Transcript'})
        ranks = {'text': ['t1', 't2'], 'image': ['i1', 'i2'], 'audio': ['audio1']}
        self.assertEqual(len(action_space(s['candidates'], ranks, budget=3)), 10)
        with self.assertRaises(ValueError): action_space(s['candidates'], ranks, budget=3, max_sets=9)

    def test_rank_coverage_duplicates_and_modality_mismatch_rejected(self):
        s = fixture()
        for ranks in ({'text': ['t1'], 'image': ['i1', 'i2']}, {'text': ['t1', 't1'], 'image': ['i1', 'i2']}, {'text': ['i1', 't2'], 'image': ['t1', 'i2']}):
            with self.assertRaises(ValueError): action_space(s['candidates'], ranks)

    def test_labels_and_reused_evidence_rejected_at_input_boundary(self):
        ranks = {'text': ['t1', 't2'], 'image': ['i1', 'i2']}
        for mutate in (lambda s: s.update(required_units=[]), lambda s: s['candidates'][0].update(gold=True),
                       lambda s: s['observations'][0].update(quote_id='t1')):
            s = fixture(); mutate(s)
            with self.assertRaises(ValueError): predictor_payload(s, ranks)
        s = fixture(); p = predictor_payload(s, ranks); p['candidates'][0]['content'] = 'changed'
        self.assertNotEqual(p['candidates'], s['candidates'])

    def test_unknown_missing_nonfinite_and_out_of_range_scores_rejected(self):
        a = action_space(fixture()['candidates'], {'text': ['t1', 't2'], 'image': ['i1', 'i2']})
        good = {i: 0. for i in a}
        for value in (True, float('nan'), float('inf'), 2, -2):
            bad = deepcopy(good); bad[next(iter(a))] = value
            with self.assertRaises(ValueError): validate_output({'scores': bad}, a, 'utility')
        for bad in ({}, {**good, 'invented': 1}):
            with self.assertRaises(ValueError): validate_output({'scores': bad}, a, 'relevance')


if __name__ == '__main__': unittest.main()
