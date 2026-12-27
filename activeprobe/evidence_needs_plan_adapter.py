"""Budget adapter: an empty source demand is valid for given scope or computation.

The prompt expressly distinguishes pure comparison from new retrieval. Whether a
source-free step is semantically justified is a review question, not a format
constraint. Use a private sentinel only inside validation to reuse the frozen
validator; never alter a model's response or imply table support.
"""
from copy import deepcopy
from activeprobe.evidence_needs_plan import validate_needs_plan as strict_validate


def validate_needs_plan(plan, question, evidence_ids, sources=("text", "image"), context_sources=("text", "image", "table")):
    normalized = deepcopy(plan); count = 0
    sentinel = '__no_ranked_source_demand__'
    if isinstance(normalized, dict) and isinstance(normalized.get('requirements'), list):
        for requirement in normalized['requirements']:
            if not isinstance(requirement, dict):
                continue
            if sentinel in (requirement.get('sources') or []):
                raise ValueError('Private validation sentinel is not a model source')
            if requirement.get('sources') == []:
                requirement['sources'] = [sentinel]; count += 1
    report = strict_validate(normalized, question, evidence_ids, sources, (*context_sources, sentinel))
    report['requirements_without_source_demand'] = count
    return report
