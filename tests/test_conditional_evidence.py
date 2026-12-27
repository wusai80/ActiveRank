import copy
import unittest
from activeprobe.conditional_evidence import validate_conditional_response


def fixture():
    payload = {'question': 'Find the red item made locally', 'documents': [{'id': 'T01', 'library': 'text', 'rank': 1}],
               'images': [{'id': 'I02', 'library': 'image', 'rank': 2}]}
    requirements = [dict(id='R1', question_span='red', kind='explicit_constraint', relation='Has red color', sources=['image']),
                    dict(id='R2', question_span='made locally', kind='explicit_constraint', relation='Has local origin', sources=['text'])]
    def branch(hid, visual, textual):
        return dict(id=hid, interpretation=f'Item {hid}', anchor_ids=[], priority='protected', priority_reason='Plausible partial match',
                    conditions=[dict(requirement_id='R1', status=visual, evidence_ids=['I02'] if visual == 'supported' else [], note='Color for this item'),
                                dict(requirement_id='R2', status=textual, evidence_ids=['T01'] if textual == 'supported' else [], note='Origin for this item')])
    response = dict(answers=[], evidence_ids=[], insufficient_evidence=True, requirements=requirements,
                    hypotheses=[branch('A', 'supported', 'open'), branch('B', 'open', 'supported')],
                    source_decisions={'text': dict(open_hypotheses=['A'], recovery_reason='A needs origin'),
                                      'image': dict(open_hypotheses=['B'], recovery_reason='B needs color')},
                    quotas={'text': 4, 'image': 4}, allocation_reason='Preserve both possibilities')
    return payload, response


class ConditionalEvidenceTest(unittest.TestCase):
    def test_cross_candidate_facts_do_not_make_a_complete_answer(self):
        p, r = fixture(); before = copy.deepcopy(r)
        report = validate_conditional_response(r, p)
        self.assertEqual(report['joint_evidence_ready_hypotheses'], [])
        self.assertEqual(report['open_hypotheses_by_source'], {'text': ['A'], 'image': ['B']})
        self.assertEqual(r, before)

    def test_false_global_closure_is_rejected(self):
        p, r = fixture(); r['source_decisions']['image']['open_hypotheses'] = []
        with self.assertRaises(ValueError): validate_conditional_response(r, p)

    def test_protected_evidence_must_reach_reader(self):
        p, r = fixture(); r['quotas'] = {'text': 7, 'image': 1}
        with self.assertRaises(ValueError): validate_conditional_response(r, p)

    def test_all_conditions_required_in_each_branch(self):
        p, r = fixture(); r['hypotheses'][1]['conditions'].pop()
        with self.assertRaises(ValueError): validate_conditional_response(r, p)

    def test_no_unseen_support(self):
        p, r = fixture(); r['hypotheses'][0]['conditions'][0]['evidence_ids'] = ['I05']
        with self.assertRaises(ValueError): validate_conditional_response(r, p)

    def test_computation_does_not_create_a_retrieval_demand(self):
        p, r = fixture(); p['question'] += ' then compare'
        r['requirements'].append(dict(id='R3', question_span='compare', relation='Compare resolved values', sources=[], kind='computation'))
        for h in r['hypotheses']:
            h['conditions'].append(dict(requirement_id='R3', status='compute', evidence_ids=[], note='Compare after facts are resolved'))
        report = validate_conditional_response(r, p)
        self.assertEqual(report['open_hypotheses_by_source'], {'text': ['A'], 'image': ['B']})

    def test_deprioritization_is_explicit_and_does_not_hide_open_branch(self):
        p, r = fixture(); r['hypotheses'][0]['priority'] = 'deprioritized'; r['quotas'] = {'text': 7, 'image': 1}
        report = validate_conditional_response(r, p)
        self.assertEqual(report['open_hypotheses_by_source']['text'], ['A'])
        self.assertEqual(report['retention_floor'], {'text': 1, 'image': 0})


if __name__ == '__main__': unittest.main()
