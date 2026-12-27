import copy
import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
import io
import tempfile
from unittest.mock import patch
from activeprobe.backend import MockBackend, ModelError
from activeprobe.budget import Ledger, BudgetExceeded
from activeprobe.data import parse_record
from activeprobe.explore import branch_ledger, summarize_exploration
from activeprobe.explore import main as explore_main
from activeprobe.probing import prepare_prefix, run_branch, run_one_shot, verify_next


class RecordingBackend(MockBackend):
    def __init__(self, ledger, stop=False):
        super().__init__(ledger)
        self.requests = []
        self.stop = stop

    def call(self, stage, payload, media=None):
        self.requests.append((stage, copy.deepcopy(payload)))
        result = super().call(stage, payload, media)
        # Nonzero synthetic charge exercises shared-prefix accounting.
        self.ledger.record({'stage': 'test_charge', 'cost_usd_upper': .001})
        if stage == 'probe_next' and self.stop:
            result.update(assessments=[{'quote_id': o['quote_id'], 'status': 'supports'}
                                       for o in payload['observations']], missing_slots=[],
                          sufficient=True, ids=[], stop=True)
        return result


class ProbingTests(unittest.TestCase):
    def setUp(self):
        raw = json.loads((Path(__file__).parent / 'fixtures/synthetic.jsonl').read_text().splitlines()[0])
        self.example, self.target = parse_record(raw)
        self.prefix = prepare_prefix(self.example, RecordingBackend(Ledger(1)), '.', 3)

    def branch(self, method, stop=False):
        model = RecordingBackend(branch_ledger(self.prefix, 1, 1), stop)
        return run_branch(self.example, model, '.', self.prefix, method), model

    def test_matched_prefix_and_hidden_feedback(self):
        before = copy.deepcopy(self.prefix)
        blind, bm = self.branch('blind_fixed')
        seen, sm = self.branch('feedback_fixed')
        self.assertEqual(blind['status'], 'ok', blind['error'])
        self.assertEqual(seen['status'], 'ok', seen['error'])
        self.assertEqual(blind['shared_prefix_id'], seen['shared_prefix_id'])
        self.assertEqual(bm.requests[0][1]['observations'], [])
        self.assertEqual(bm.requests[0][1]['observed_ids'], [])
        self.assertEqual(sm.requests[0][1]['observed_ids'], self.prefix['opened_ids'])
        self.assertEqual(sm.requests[0][1]['observations'], self.prefix['observations'])
        self.assertEqual(bm.requests[0][1]['handles'], sm.requests[0][1]['handles'])
        self.assertEqual(len(bm.requests[-1][1]['observations']), 3)
        self.assertEqual(len(blind['opened_ids']), 3)
        self.assertEqual(len(seen['opened_ids']), 3)
        self.assertEqual(self.prefix, before)

    def test_call_reduction_and_accounting(self):
        row, _ = self.branch('feedback_fixed')
        self.assertEqual(sum(e.get('mock_calls', 0) for e in row['trace']), 5)
        self.assertAlmostEqual(row['cost_usd_upper'], .005)
        self.assertAlmostEqual(row['incremental_physical_cost_usd_upper'], .003)
        self.assertEqual(row['rounds'], 2)
        shot = run_one_shot(self.example, RecordingBackend(Ledger(1)), '.')
        self.assertEqual(shot['status'], 'ok', shot['error'])
        self.assertEqual(sum(e.get('mock_calls', 0) for e in shot['trace']), 3)

    def test_valid_early_stop(self):
        row, model = self.branch('feedback_stop', stop=True)
        self.assertEqual(row['status'], 'ok', row['error'])
        self.assertEqual(row['stop_reason'], 'sufficient')
        self.assertEqual(row['opened_ids'], self.prefix['opened_ids'])
        self.assertEqual([s for s, _ in model.requests], ['probe_next', 'answer'])
        self.assertEqual(row['rounds'], 1)

    def test_no_repeated_or_unoffered_probe(self):
        class Illegal(RecordingBackend):
            def call(self, stage, payload, media=None):
                result = super().call(stage, payload, media)
                if stage == 'probe_next':
                    result['ids'] = ['text999', payload['already_opened_ids'][0]]
                return result
        row = run_branch(self.example, Illegal(branch_ledger(self.prefix, 1, 1)), '.', self.prefix, 'feedback_fixed')
        self.assertEqual(row['status'], 'error')
        self.assertEqual(row['opened_ids'], self.prefix['opened_ids'])
        self.assertFalse(row['decisions'][-1]['valid'])

    def test_control_cannot_infer_hidden_observations(self):
        handles = [{'quote_id': 'text2'}]
        base = {'assessments': [], 'sufficient': False, 'missing_slots': ['invented gap'],
                'ids': ['text2'], 'stop': False}
        with self.assertRaises(ModelError):
            verify_next(base, handles, [], 1, True, False, ['original'])

    def test_assessments_must_cover_visible_ids(self):
        base = {'assessments': [], 'sufficient': False, 'missing_slots': ['need'], 'ids': ['text2'], 'stop': False}
        with self.assertRaises(ModelError):
            verify_next(base, [{'quote_id':'text2'}], [{'quote_id':'text1'}], 1, True, True, ['need'])

    def test_sufficiency_cannot_conflict_with_stop_or_support(self):
        base = {'assessments': [{'quote_id':'text1','status':'irrelevant'}], 'sufficient': True,
                'missing_slots': [], 'ids': [], 'stop': True}
        with self.assertRaises(ModelError):
            verify_next(base, [], [{'quote_id':'text1'}], 1, False, True, ['need'])

    def test_remaining_cash_excludes_already_paid_prefix(self):
        ledger = branch_ledger(self.prefix, 1, .001)
        self.assertAlmostEqual(ledger.limit_usd, .003)
        ledger.check(.001)
        with self.assertRaises(BudgetExceeded):
            ledger.check(.002)

    def test_bad_prefix_cost_is_rejected(self):
        with self.assertRaises(ValueError):
            run_branch(self.example, RecordingBackend(Ledger(1)), '.', self.prefix, 'blind_fixed')

    def test_runner_charges_shared_prefix_once_physically(self):
        fixture = Path(__file__).parent / 'fixtures/synthetic.jsonl'
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'run'
            with patch('activeprobe.explore.MockBackend', RecordingBackend), \
                    patch('sys.argv', ['explore', str(fixture), '--limit', '1', '--out', str(output)]), \
                    redirect_stdout(io.StringIO()):
                explore_main()
            summary = json.loads((output / 'summary.json').read_text())
            self.assertFalse(summary['aborted'])
            self.assertAlmostEqual(summary['actual_physical_cost_usd_upper'], .014)
            rows = [json.loads(line) for line in (output / 'trace.jsonl').read_text().splitlines()]
            self.assertAlmostEqual(sum(r['cost_usd_upper'] for r in rows), .018)
            self.assertEqual(len(rows), 4)


if __name__ == '__main__':
    unittest.main()
