import copy
import unittest
from activeprobe.evidence_needs_plan_adapter import validate_needs_plan


class SourceDemandTest(unittest.TestCase):
    def plan(self):
        return {'answer_type': 'entity', 'abstract_steps': ['Compare dates once identities are resolved'],
            'requirements': [{'id': 'N1', 'question_span': 'earlier', 'kind': 'explicit_constraint',
                'relation': 'Compare two dates after resolving identities', 'sources': [], 'status': 'open', 'evidence_ids': []}],
            'bindings': [], 'alternatives': [], 'optional_checks': [], 'reader_contract_risks': [],
            'source_need_ids': {'text': [], 'image': []}}

    def test_computation_can_remain_open_without_new_retrieval(self):
        plan = self.plan(); original = copy.deepcopy(plan)
        result = validate_needs_plan(plan, 'Which is earlier?', ['C01'])
        self.assertEqual(result['requirements_without_source_demand'], 1)
        self.assertEqual(plan, original)
        self.assertFalse(result['semantic_correctness_verified'])

    def test_empty_source_demand_cannot_justify_image_budget(self):
        plan = self.plan(); plan['source_need_ids']['image'] = ['N1']
        with self.assertRaises(ValueError):
            validate_needs_plan(plan, 'Which is earlier?', ['C01'])

    def test_supported_comparison_still_requires_evidence(self):
        plan = self.plan(); plan['requirements'][0]['status'] = 'supported'
        with self.assertRaises(ValueError):
            validate_needs_plan(plan, 'Which is earlier?', ['C01'])


if __name__ == '__main__':
    unittest.main()
