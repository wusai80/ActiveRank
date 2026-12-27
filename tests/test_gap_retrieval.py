from copy import deepcopy
import json
from pathlib import Path
import unittest
from activeprobe.backend import MockBackend
from activeprobe.budget import Ledger
from activeprobe.data import parse_record
from activeprobe.explore import branch_ledger
from activeprobe.probing import prepare_prefix, run_branch
from scripts.replay_gap_retrieval import next_ids, replay


class GapRetrievalTests(unittest.TestCase):
    def setUp(self):
        raw = json.loads((Path(__file__).parent/'fixtures/synthetic.jsonl').read_text().splitlines()[0])
        for item in raw['text_quotes']:
            item['text'] = 'Revenue growth driven by Asia. ' + item['text']
        raw['text_quotes'].append({'quote_id':'text7', 'type':'text', 'text':'Zebra renewal details.',
                                   'page_id':7, 'layout_id':7})
        self.example, _ = parse_record(raw)
        self.prefix = prepare_prefix(self.example, MockBackend(Ledger(1)), '.')

    def test_gap_can_retrieve_outside_frozen_handles(self):
        response = {'missing_slots':['Zebra renewal'], 'sufficient':False}
        queries, handles, ids = next_ids(self.example, self.prefix, response, True)
        self.assertNotIn('text7', [h['quote_id'] for h in self.prefix['handles']])
        self.assertIn('text7', ids)
        self.assertEqual(queries, ['Zebra renewal'])
        self.assertFalse(set(ids) & set(self.prefix['opened_ids']))
        self.assertEqual(len(ids), 2)
        self.assertEqual(next_ids(self.example, self.prefix, response, False)[0], self.prefix['slots'])

    def test_replay_only_makes_reader_and_answer_calls(self):
        source = run_branch(self.example, MockBackend(branch_ledger(self.prefix,1,1)), '.', self.prefix, 'feedback_fixed')
        ledger = Ledger(1)
        for event in source['trace']:
            ledger.record(deepcopy(event))
            if event['stage'] == 'probe_next':
                break
        before = deepcopy(self.prefix)
        row = replay(self.example, MockBackend(ledger), Path('.'), self.prefix, source, True)
        self.assertEqual(row['status'], 'ok', row['error'])
        new = row['trace'][row['reused_event_count']:]
        self.assertEqual([e['stage'] for e in new], ['open','inspect','answer'])
        self.assertEqual(len(row['opened_ids']), 3)
        self.assertEqual(self.prefix, before)

    def test_sufficient_fixed_quota_falls_back_to_original_slots(self):
        queries, _, ids = next_ids(self.example,self.prefix,{'missing_slots':[],'sufficient':True},True)
        self.assertEqual(queries,self.prefix['slots'])
        self.assertEqual(len(ids),2)


if __name__ == '__main__':
    unittest.main()
