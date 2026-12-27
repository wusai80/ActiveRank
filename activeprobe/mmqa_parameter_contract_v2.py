"""ID-only native-title bindings; lossless transport into the frozen allocator.

This vocabulary is NOT an entity linker. Names inside a document/table do not
become titles. Unknown IDs fail; no fuzzy matching or response repair occurs.
"""
from copy import deepcopy

from activeprobe.cheap_queue_metadata import title_key
from activeprobe.mmqa_parameter_contract import PARAMETER_PROMPT, parse_parameters


def binding_catalog(payload):
    rows = list(payload['documents']) + list(payload['images'])
    rows += [row for source in payload['cheap_metadata_preview']['sources'].values()
             for row in source]
    titles = {}
    for row in rows:
        title = row.get('title', '')
        if title_key(title):
            titles.setdefault(title_key(title), title)
    return [{'id': f'NT{i:02d}', 'title': title}
            for i, (_, title) in enumerate(sorted(titles.items()), 1)]


_OLD = '''entity_titles is an optional list of exact native titles occurring in the
supplied records or preview. An empty list leaves entity candidates open. A
nonempty list restricts this need's scoring to those titles; use it only when
the observed evidence warrants that restriction. Do not use it as a disguised
rank choice or guess an unseen entity. Never return individual image scores.'''
_NEW = '''native_title_ids is an optional list of IDs from native_title_catalog.
Use only the listed NT IDs, never title strings, people, film names, or evidence
IDs. A name occurring inside prose or a table cell is NOT a native document
title. The catalog is only routing vocabulary, not evidence of any relationship.
An empty list [] leaves candidates open; use [] whenever no justified title
restriction exists. A nonempty list restricts this need's scoring to precisely
those native titles. Do not use it as a disguised rank choice, guess an unseen
entity, or force a person/film name to a vaguely related catalog entry. Never
return individual image scores. Do not return an entity_titles field.'''
assert _OLD in PARAMETER_PROMPT
PARAMETER_PROMPT_V2 = PARAMETER_PROMPT.replace(_OLD, _NEW).replace(
    'entity_titles:[TITLE,...]', 'native_title_ids:[NT_ID,...]')


def parse_parameters_v2(payload, response, preview, config):
    catalog = binding_catalog(payload)
    if payload.get('native_title_catalog') != catalog:
        raise ValueError('Native title catalog is not the exact visible-input catalog')
    lookup = {row['id']: row['title'] for row in catalog}
    converted = deepcopy(response)
    for needs in converted['parameters']['hypotheses'].values():
        for params in needs.values():
            if set(params) != {'source_affinity', 'cue_channels', 'native_title_ids'}:
                raise ValueError('Expected ID-only per-need parameter schema')
            ids = params.pop('native_title_ids')
            if (not isinstance(ids, list) or any(not isinstance(x, str) for x in ids)
                    or len(set(ids)) != len(ids) or any(x not in lookup for x in ids)):
                raise ValueError('Unknown or duplicate native title ID')
            params['entity_titles'] = [lookup[x] for x in ids]
    return parse_parameters(payload, converted, preview, config)
