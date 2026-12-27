import copy
import json
import unittest
from activeprobe.cheap_queue_metadata import make_preview, metadata_ledger
from activeprobe.source_need_router import next_action


class CheapMetadataTest(unittest.TestCase):
    def setUp(self):
        self.rank={'text':['t1','t2','t3','t4'],'image':['i1','i2','i3','i4']}
        self.catalog={s:{d:{'title':d,'text':'BODY_SECRET','caption':'CAPTION_SECRET',
                            'support_label':'GOLD_SECRET','url':'URL_SECRET'} for d in ids}
                      for s,ids in self.rank.items()}
        self.catalog['image']['i3']['title']='Todor Veselinović'
        self.table={'rows':[['Todor Veselinovic','37'],['Someone else','63']]}
        self.obs={'text':2,'image':2}

    def preview(self,**kw):
        return make_preview(self.rank,self.catalog,self.obs,8,'Who is white-haired?',self.table,**kw)

    def test_native_titles_only_and_not_charged_to_raw_budget(self):
        before=copy.deepcopy((self.rank,self.obs,self.catalog))
        p=self.preview();encoded=json.dumps(p)
        for sentinel in ['BODY_SECRET','CAPTION_SECRET','GOLD_SECRET','URL_SECRET']:self.assertNotIn(sentinel,encoded)
        self.assertEqual(metadata_ledger(p)['raw_evidence_records_charged'],0)
        self.assertEqual(before,(self.rank,self.obs,self.catalog))
        self.assertEqual(p['sources']['image'][0]['exact_title_matches_visible_table'],[{'row_index':0,'column_index':0}])

    def test_window_is_a_prefix_not_label_selected(self):
        p=self.preview(horizon=3)
        self.assertEqual([r['rank'] for r in p['sources']['image']],[3])
        self.assertEqual([r['rank'] for r in p['sources']['text']],[3])

    def test_metadata_can_show_unreachable_candidate_without_refunding_reads(self):
        self.obs={'text':4,'image':3}
        p=make_preview(self.rank,self.catalog,self.obs,7,'Question',self.table)
        self.assertFalse(p['sources']['image'][0]['reachable_under_remaining_raw_cap'])
        self.assertEqual(p['sources']['image'][0]['additional_raw_records_to_reach'],1)

    def test_long_title_is_bounded_not_treated_as_full_match(self):
        self.catalog['image']['i3']['title']='abcdefghijk'
        self.table={'rows':[['abcdefgh']]}
        r=self.preview(max_title_chars=8)['sources']['image'][0]
        self.assertEqual(r['title'],'abcdefgh');self.assertTrue(r['title_truncated'])
        self.assertEqual(r['table_match_count'],0)

    def test_repeated_title_reports_source_not_semantic_redundancy(self):
        self.catalog['text']['t1']['title']='Todor Veselinović'
        r=self.preview()['sources']['image'][0]
        self.assertEqual(r['same_title_as_observed'],[{'source':'text','rank':1}])

    def test_metadata_ids_cannot_be_cited_as_raw_evidence(self):
        need={'id':'white','question_span':'white-haired','kind':'explicit_constraint','relation':'identify person','sources':['image']}
        p={'question':'Who is white-haired?','frozen_requirements':[need],'observed_prefix_depths':self.obs,
           'queue_lengths':{'text':4,'image':4},'total_candidate_budget':8,'cheap_metadata_preview':self.preview(),
           'documents':[{'id':f'T{i}','library':'text','rank':i} for i in (1,2)],
           'images':[{'id':f'I{i}','library':'image','rank':i} for i in (1,2)]}
        r={'answers':[],'evidence_ids':[],'insufficient_evidence':True,'requirements':[need],
           'hypotheses':[{'id':'H1','interpretation':'candidate','priority':'protected','priority_reason':'visible title',
             'anchor_ids':[],'conditions':[{'requirement_id':'white','status':'supported','evidence_ids':['MI03'],'note':'title match'}]}],
           'source_decisions':{'text':{'open_hypotheses':[],'recovery_reason':'none'},'image':{'open_hypotheses':[],'recovery_reason':'done'}},
           'action':'stop_sufficient','probe_source':None,'target_requirement_ids':[],'allocation_reason':'stop'}
        with self.assertRaises(ValueError):next_action(r,p)


if __name__=='__main__':unittest.main()
