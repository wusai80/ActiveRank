from copy import deepcopy
from activeprobe.metadata_jump_probe import select,oracle_minimum


def fixture():
    rows=[dict(id=f'T{i}',doc_id=f'd{i}',title=f'title{i}',rank=i,action='read') for i in range(1,7)]
    cfg=dict(metadata_horizon=36,repeat_title_discount=.25,exploration_weight=.2,scope_weight=.4,
             cross_source_weight=.2,rank_weight=.2,rank_offset=60)
    return {'text':rows},cfg


def test_jump_reaches_later_cue_without_charging_skipped_rows():
    t,c=fixture();t['text'][5]['scope_match']=True
    r=select(t,{'text':3},c)['text']
    assert r['read_ranks']==[1,2,6] and r['paid']==3


def test_alias_requires_read_representative_and_discard_remains_ineligible():
    t,c=fixture();t['text'][5].update(action='exact_alias',representative='T5')
    t['text'][3].update(action='low_match_discard',scope_match=True)
    r=select(t,{'text':3},c)['text'];assert 'd6' not in r['selected_doc_ids'] and 'd4' not in r['selected_doc_ids']
    t['text'][4]['scope_match']=True
    r=select(t,{'text':3},c)['text'];assert 'd6' in r['selected_doc_ids']
    bound=oracle_minimum(t,{'text':{'d6'}});assert bound['minimum_paid']['text']==3


def test_selection_does_not_read_support_labels_or_mutate_input():
    t,c=fixture();before=deepcopy(t);a=select(t,{'text':4},c);assert t==before
    for r in t['text']:r['gold_support']=True
    assert select(t,{'text':4},c)==a
