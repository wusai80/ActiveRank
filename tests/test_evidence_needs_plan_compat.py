"""Background-only compatibility must not relax unresolved retrieval needs."""
import copy
import unittest
from activeprobe.evidence_needs_plan_compat import validate_needs_plan


class BackgroundSourcesTest(unittest.TestCase):
    def plan(self):
        return {'answer_type': 'entity', 'abstract_steps': ['Compare attributes of scoped entities'],
            'requirements': [{'id': 'N1', 'question_span': 'listed people', 'kind': 'given_scope',
                'relation': 'Population supplied in the fixed table', 'sources': [], 'status': 'given', 'evidence_ids': ['C01']}],
            'bindings': [], 'alternatives': [], 'optional_checks': [], 'reader_contract_risks': [],
            'source_need_ids': {'text': [], 'image': []}}

    def test_resolved_background_does_not_mutate_response(self):
        plan = self.plan(); original = copy.deepcopy(plan)
        report = validate_needs_plan(plan, 'Among listed people', ['C01'])
        self.assertEqual(report['resolved_background_empty_sources'], 1)
        self.assertEqual(plan, original)
        self.assertFalse(report['semantic_correctness_verified'])

    def test_open_empty_source_still_fails(self):
        plan = self.plan(); plan['requirements'][0]['status'] = 'open'
        with self.assertRaises(ValueError):
            validate_needs_plan(plan, 'Among listed people', ['C01'])

    def test_no_ranked_source_can_claim_background_only_requirement(self):
        plan = self.plan(); plan['source_need_ids']['image'] = ['N1']
        with self.assertRaises(ValueError):
            validate_needs_plan(plan, 'Among listed people', ['C01'])


if __name__ == '__main__':
    unittest.main()
