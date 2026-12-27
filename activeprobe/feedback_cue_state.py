"""Project a paid-evidence feedback state into cheap, source-scoped cues.

This is lexical provenance, not entity resolution or entailment verification.
It never creates new requirements, reads unseen bodies, or changes quotas.
"""
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.text_read_filter import critical_tokens


def words(text):
    return set(title_key(text).split())


def project_feedback(question, initial_requirements, feedback, paid_documents, sources):
    sources=tuple(sources)
    initial={r['id']:r for r in initial_requirements}
    observed={d['id']:d for d in paid_documents}
    if len(observed)!=len(paid_documents):raise ValueError('Duplicate paid evidence ID')
    proposed=feedback['requirements']
    if len({r['id'] for r in proposed})!=len(proposed):raise ValueError('Duplicate feedback requirement')
    for r in proposed:
        if not set(r['sources'])<=set(sources):raise ValueError('Unknown source')
        if not set(r['evidence_ids'])<=set(observed):raise ValueError('Unpaid evidence citation')
    # The legacy feedback schema permits rewording/splitting and extra scope
    # notes. Project conservatively onto original span/kind identities. Added
    # needs are not adopted; ambiguous/missing matches retain the original need.
    requirements=[];alignment={};used=set()
    for rid,old in initial.items():
        matches=[r for r in proposed if r['question_span']==old['question_span'] and r['kind']==old['kind']]
        if len(matches)==1:
            r=matches[0];requirements.append(dict(r,id=rid));used.add(r['id']);alignment[rid]=r['id']
        else:
            requirements.append(dict(old,status='given' if old['kind']=='given_scope' else 'open',evidence_ids=[]))
            alignment[rid]=None
    # A cue must occur in a cited summary claim AND the cited, already-paid body.
    # Reuse the existing capital-token extractor; exclude function words. Cues
    # remain alternatives, never exclusive entity commitments or answer facts.
    grounded={}
    for claim in feedback['evidence_summary']:
        refs=claim['evidence_ids']
        if not refs or not set(refs)<=set(observed):raise ValueError('Unpaid summary citation')
        for token in critical_tokens(claim['claim']):
            key=title_key(token)
            if not token[0].isupper() or len(key)<3 or key in ENGLISH_STOP_WORDS:continue
            # Single lexical tokens only; no word splitting or substring matches.
            if len(key.split())!=1:continue
            citing=[eid for eid in refs if key in words(observed[eid]['content'])]
            if citing:
                grounded.setdefault(key,[]).append(dict(claim=claim['claim'],evidence_ids=citing))
    active=[r for r in requirements if r['status'] in ('open','conflicted') and r['kind']=='explicit_constraint']
    notes={s:list(dict.fromkeys([question]+[r['question_span']+' '+r['relation'] for r in active if s in r['sources']])) for s in sources}
    cues={s:{} for s in sources}
    for r in active:
        for key in sorted(words(r['relation'])&set(grounded)):
            for source in r['sources']:
                cues[source].setdefault(key,[]).append(dict(requirement_id=r['id'],provenance=grounded[key]))
    return dict(notes=notes,cues=cues,active_requirement_ids=[r['id'] for r in active],
                requirement_alignment=alignment,ignored_feedback_requirement_ids=[r['id'] for r in proposed if r['id'] not in used],
                paid_evidence_ids=sorted(observed),provenance='cached_feedback_and_cited_paid_bodies_only')


def title_cues(title, source, state):
    """Inspect only the current candidate title, with whole-token boundaries."""
    return sorted(words(title)&set(state['cues'][source]))
