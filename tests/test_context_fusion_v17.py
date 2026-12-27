import copy
import unittest
from activeprobe.context_fusion_v17 import make_request,score_features,materialize,validate_decision


def request(variant='score_utility'):
    cs=[{'id':f't{i}','library':'articles','modality':'text','title':str(i),'text':f'original text {i}',
         'answer':'SECRET_LABEL'} for i in range(3)]
    cs+=[{'id':'i0','library':'photos','modality':'image','title':'photo','image_path':'/original.png','image_sha256':'0'*64}]
    scores={'bm25':{'library':'articles','scores':{'t0':10.,'t1':5.,'t2':1.}},'clip':{'library':'photos','scores':{'i0':.2}}}
    return make_request('q','question',cs,scores,['t0','i0'],2,variant=variant)


def decision(r,ids):
    return {'request_id':r['request_id'],'selected_ids':ids,
            'evidence_notes':[{'candidate_id':c,'role':'audit only, must not reach reader'} for c in ids],
            'links':[],'unresolved':[]}


class ContextFusionTest(unittest.TestCase):
    def test_lower_rank_can_replace_top_without_prefix_constraint(self):
        r=request();context,delta=materialize(r,decision(r,['t2','i0']))
        self.assertEqual([c['id'] for c in context['evidence']],['t2','i0'])
        self.assertEqual(delta['removed'],['t0']);self.assertEqual(delta['added'],['t2'])

    def test_reader_gets_only_original_selected_sources(self):
        r=request();d=decision(r,['t2']);c,_=materialize(r,d)
        self.assertEqual(c['evidence'][0]['text'],'original text 2')
        self.assertNotIn('retrieval_features',c['evidence'][0]);self.assertNotIn('evidence_notes',c)
        self.assertNotIn('initial_context_ids',c);self.assertNotIn('unresolved',c)
        self.assertEqual(set(c),{'qid','question','common_table','evidence'})

    def test_ablation_retains_identical_source_order_and_seed(self):
        a=request();b=request('no_score_utility')
        stripped=[{k:v for k,v in c.items() if k!='retrieval_features'} for c in a['candidates']]
        self.assertEqual(stripped,b['candidates']);self.assertEqual(a['initial_context_ids'],b['initial_context_ids'])

    def test_label_fields_dropped(self):
        for c in request()['candidates']:self.assertNotIn('answer',c)

    def test_flat_scores_do_not_invent_confidence(self):
        f=score_features({'b':4.,'a':4.})
        self.assertEqual(f['a']['rank'],1)
        for x in f.values():self.assertTrue(x['flat']);self.assertEqual(x['minmax'],0.);self.assertEqual(x['tie_count'],2)

    def test_nonfinite_scores_rejected(self):
        for v in [float('nan'),float('inf'),True]:
            with self.assertRaises(ValueError):score_features({'a':v})

    def test_invalid_ids_and_budget_rejected(self):
        r=request()
        for ids in [['unknown'],['t0','t0'],['t0','t1','t2']]:
            with self.assertRaises(ValueError):validate_decision(r,decision(r,ids))

    def test_no_change_and_empty_selection_valid(self):
        r=request()
        for ids in [r['initial_context_ids'],[]]:
            context,_=materialize(r,decision(r,ids));self.assertEqual(len(context['evidence']),len(ids))

    def test_links_cannot_reference_unselected_evidence(self):
        r=request();d=decision(r,['t0','i0']);d['links']=[{'source_id':'t0','target_id':'t2','relation':'hidden'}]
        with self.assertRaises(ValueError):validate_decision(r,d)

    def test_request_mutation_rejected(self):
        r=request();d=decision(r,['t0']);r['question']='tampered'
        with self.assertRaises(ValueError):validate_decision(r,d)

    def test_mismatched_response_rejected(self):
        r=request();d=decision(r,['t0']);d['request_id']='different'
        with self.assertRaises(ValueError):validate_decision(r,d)


if __name__=='__main__':unittest.main()
