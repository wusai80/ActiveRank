"""Accept resolved background-only requirements without a ranked-source demand.

The original validator interpreted `sources` as all context sources, but the
prompt did not require a nonempty list and models also use it for retrieval
demand. A cited, resolved background condition can therefore have no source
demand. This validation-only normalization does not alter stored model output,
source judgments, quotas, answers, or reader inputs.
"""
from copy import deepcopy
from activeprobe.evidence_needs_plan import validate_needs_plan as strict_validate


def validate_needs_plan(plan, question, evidence_ids, sources=("text", "image"), context_sources=("text", "image", "table")):
    normalized = deepcopy(plan)
    count = 0
    if isinstance(normalized, dict) and isinstance(normalized.get('requirements'), list):
        for requirement in normalized['requirements']:
            if not isinstance(requirement, dict) or requirement.get('sources') != []:
                continue
            # This adapter's sole fixed background record is C01. Empty demands
            # for open/conflicted conditions or candidates remain invalid.
            if (requirement.get('status') in ('given', 'supported')
                    and requirement.get('evidence_ids') == ['C01'] and 'C01' in evidence_ids
                    and 'table' in context_sources):
                requirement['sources'] = ['table']
                count += 1
    result = strict_validate(normalized, question, evidence_ids, sources, context_sources)
    result['resolved_background_empty_sources'] = count
    return result
