import pytest
from activeprobe.text_read_filter import fill_text


def rows(tail):
    texts = ['Alice built the Tower in 1900. ' + 'The building has a long red wall. '*30,
             'Another independent record.', tail]
    return [dict(id=f'T{i}', rank=i, doc_id=str(i), title=f'Source {i}', content=t) for i,t in enumerate(texts,1)]


def test_exact_text_retains_source_identity_without_an_extra_read():
    r = rows('');r[2]['content'] = r[0]['content']
    out = fill_text(r,2,3,{},set())
    assert out['paid_count']==2 and out['evidence_ids']==['T1','T2','T3']
    assert out['aliases'][0]['title']=='Source 3'


@pytest.mark.parametrize('suffix', ['The date is 1901.', 'It was not built then.', 'Bob built it.'])
def test_small_answer_changing_additions_block_near_dedup(suffix):
    r = rows('');r[2]['content'] = r[0]['content'] + suffix
    out = fill_text(r,2,3,{},set(),near=.90)
    assert out['decisions'][0]['action']=='read'


def test_low_need_match_is_only_a_proxy_and_metadata_can_protect():
    r = rows('Basalt crystallizes underground.')
    out = fill_text(r,2,3,{'T3':.01},set(),low=.15)
    assert out['decisions'][0]['action']=='low_match_discard'
    assert not out['decisions'][0]['semantic_irrelevance_proven']
    protected = fill_text(r,2,3,{'T3':.01},{'T3'},low=.15)
    assert protected['paid_count']==3


def test_unknown_score_keeps_record_and_prior_reads_cannot_be_refunded():
    r = rows('Some new relation.')
    assert fill_text(r,2,3,{},set(),low=.15)['paid_count']==3
    with pytest.raises(ValueError): fill_text(r,2,1,{},set())
