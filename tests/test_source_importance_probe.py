from copy import deepcopy

from activeprobe.source_importance_probe import importance, allocate


def fixture():
    state = dict(observed_prefix_depths=dict(text=2,image=2),total_candidate_budget=8,
        requirements=[dict(id='a',kind='explicit_constraint',question_span='visual feature',relation='identify it'),
                      dict(id='b',kind='given_scope',question_span='scope',relation='scope')],
        hypotheses=[dict(id='H',conditions=[dict(requirement_id='a',status='open'),dict(requirement_id='b',status='open')])])
    params = dict(hypotheses={'H':{'a':dict(source_affinity=dict(text='none',image='direct')),
                                 'b':dict(source_affinity=dict(text='direct',image='none'))}})
    config=dict(affinity_values=dict(none=0,auxiliary=.5,direct=1),exposure_exponent=.5,
                repeat_title_discount=.25,exploration_weight=.2,scope_weight=.4,cross_source_weight=.2,
                rank_weight=.2,rank_offset=60)
    timelines={s:[dict(id=s+str(i),rank=i,title=s+str(i),action='read') for i in range(1,9)] for s in ('text','image')}
    return state,params,config,timelines


def test_scope_and_closed_needs_do_not_create_demand():
    s,p,c,t=fixture()
    assert importance(s,p,None,c)['weights']==dict(text=0,image=2)
    s['hypotheses'][0]['conditions'][0]['status']='supported'
    assert importance(s,p,None,c)['weights']==dict(text=1,image=1)


def test_exact_duplicate_and_hypothesis_cloning_invariance():
    s,p,c,t=fixture();before=importance(s,p,None,c)['weights']
    s['requirements'].append({**s['requirements'][0],'id':'a2'})
    s['hypotheses'][0]['conditions'].append(dict(requirement_id='a2',status='open'))
    p['hypotheses']['H']['a2']=deepcopy(p['hypotheses']['H']['a'])
    assert importance(s,p,None,c)['weights']==before
    s['hypotheses'].append({**deepcopy(s['hypotheses'][0]),'id':'H2'})
    p['hypotheses']['H2']=deepcopy(p['hypotheses']['H'])
    assert importance(s,p,None,c)['weights']==before


def test_neutral_factor_matches_control_and_ledger_is_irrevocable():
    s,p,c,t=fixture();old=deepcopy(s)
    a=allocate(s,t,c,dict(text=1,image=1),False)
    assert a['paid_counts']==dict(text=4,image=4) and s==old
    b=allocate(s,t,c,importance(s,p,None,c)['weights'],False)
    assert b['paid_counts']==dict(text=2,image=6)


def test_free_discard_advances_scan_without_refunding_reads_and_labels_ignored():
    s,p,c,t=fixture();t['image'][2]['action']='near_discard'
    w=dict(text=0,image=2);a=allocate(s,t,c,w,False)
    assert a['paid_counts']==dict(text=2,image=6) and a['scan_depths']['image']==7
    for rows in t.values():
        for r in rows:r['gold_support']=True
    assert allocate(s,t,c,w,False)==a
