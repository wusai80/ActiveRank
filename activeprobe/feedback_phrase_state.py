"""Conservative whole-name feedback cues; never split a name into token cues.

Capitalized spans are a cheap English lexical heuristic, not a trained NER or
entailment model. Original requirements and paid-evidence grounding still apply.
"""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from activeprobe.cheap_queue_metadata import title_key
from activeprobe.feedback_cue_state import project_feedback as project_notes

NAME_WORD=r"(?:[A-Z]\.)+|[A-Z][\w’'-]*"
NAME_SPAN=re.compile(r"\b(?:"+NAME_WORD+r")(?:\s+(?:(?:of|the|and|for|de|van|von)\s+)*(?:"+NAME_WORD+r"))*")


def contains(text,phrase):
    return ' '+phrase+' ' in ' '+title_key(text)+' '


def name_phrases(text):
    names=set()
    for match in NAME_SPAN.finditer(text):
        tokens=title_key(match.group()).split()
        while tokens and tokens[0] in ENGLISH_STOP_WORDS:tokens.pop(0)
        while tokens and tokens[-1] in ENGLISH_STOP_WORDS:tokens.pop()
        phrase=' '.join(tokens)
        if len(phrase)>=3:names.add(phrase)
    return sorted(names)


def project_feedback(question,initial_requirements,feedback,paid_documents,sources):
    state=project_notes(question,initial_requirements,feedback,paid_documents,sources)
    observed={d['id']:d for d in paid_documents}
    grounded={}
    for claim in feedback['evidence_summary']:
        for phrase in name_phrases(claim['claim']):
            citing=[eid for eid in claim['evidence_ids'] if contains(observed[eid]['content'],phrase)]
            if citing:grounded.setdefault(phrase,[]).append(dict(claim=claim['claim'],evidence_ids=citing))
    proposed={r['id']:r for r in feedback['requirements']}
    original={r['id']:r for r in initial_requirements}
    cues={s:{} for s in sources}
    for rid in state['active_requirement_ids']:
        aligned=state['requirement_alignment'][rid]
        r=proposed[aligned] if aligned is not None else original[rid]
        for phrase,provenance in grounded.items():
            if contains(r['relation'],phrase):
                for s in r['sources']:cues[s].setdefault(phrase,[]).append(dict(requirement_id=rid,provenance=provenance))
    state.update(cues=cues,cue_representation='whole_capitalized_name_spans_no_token_expansion')
    return state


def title_cues(title,source,state):
    return sorted(phrase for phrase in state['cues'][source] if contains(title,phrase))
