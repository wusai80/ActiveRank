import copy
import unittest
from activeprobe.capped_feedback import validate_capped


class CappedFeedbackTest(unittest.TestCase):
    def setUp(self):
        needs = [{'id': 'n', 'question_span': 'color', 'kind': 'explicit_constraint',
                  'relation': 'color of object', 'sources': ['image']}]
        self.payload = {'question': 'What color?', 'documents': [], 'images': [],
                        'observed_prefix_depths': {'text': 2, 'image': 2},
                        'frozen_requirements': needs, 'total_candidate_budget': 8}
        self.response = {'answers': [], 'evidence_ids': [], 'insufficient_evidence': True,
            'requirements': needs, 'hypotheses': [{'id': 'H1', 'interpretation': 'unresolved object',
                'priority': 'protected', 'priority_reason': 'only branch', 'anchor_ids': [],
                'conditions': [{'requirement_id': 'n', 'status': 'open', 'evidence_ids': [], 'note': 'missing'}]}],
            'source_decisions': {'text': {'open_hypotheses': [], 'recovery_reason': 'no text need'},
                                 'image': {'open_hypotheses': ['H1'], 'recovery_reason': 'uncertain recovery'}},
            'quotas': {'text': 2, 'image': 3}, 'allocation_reason': 'one extra image',
            'stopping_status': 'low_expected_gain', 'stop_reason': 'weak recovery prospects'}

    def test_unused_budget_permitted_without_claiming_semantic_truth(self):
        r = validate_capped(self.response, self.payload)
        self.assertEqual(r['unused_budget'], 3)
        self.assertFalse(r['stopping_semantically_validated'])

    def test_no_refund_no_overrun_no_silent_stop(self):
        for quotas, status in [({'text': 1, 'image': 3}, 'low_expected_gain'),
                               ({'text': 4, 'image': 5}, 'use_cap'),
                               ({'text': 2, 'image': 3}, 'use_cap')]:
            r = dict(self.response, quotas=quotas, stopping_status=status)
            with self.assertRaises(ValueError): validate_capped(r, self.payload)

    def test_full_cap_and_frozen_needs(self):
        r = copy.deepcopy(self.response)
        r.update(quotas={'text': 4, 'image': 4}, stopping_status='use_cap')
        validate_capped(r, self.payload)
        r['requirements'][0]['relation'] = 'changed'
        with self.assertRaises(ValueError): validate_capped(r, self.payload)

    def test_dynamic_requires_new_evidence_accounting(self):
        p = dict(self.payload, previous_decision=self.response, new_observation_ids=['I03'],
                 observed_prefix_depths={'text': 2, 'image': 3})
        r = dict(self.response, changed_quota=False, feedback=[{'evidence_id': 'I03',
            'impact': 'ambiguous', 'requirement_ids': ['n'], 'summary': 'still unresolved'}])
        validate_capped(r, p)
        r['changed_quota'] = True
        with self.assertRaises(ValueError): validate_capped(r, p)


if __name__ == '__main__': unittest.main()
