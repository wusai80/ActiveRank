import copy
import unittest
from activeprobe.evidence_needs_plan import validate_needs_plan


class EvidencePlanValidation(unittest.TestCase):
    def setUp(self):
        self.question = "Which organization with a triangular emblem was founded earlier?"
        self.plan = {
            "answer_type": "organization", "abstract_steps": ["Identify candidate organizations and compare foundation dates."],
            "requirements": [{"id": "N1", "question_span": "triangular emblem", "kind": "explicit_constraint", "relation": "The candidate emblem is triangular.", "sources": ["image"], "status": "open", "evidence_ids": []}],
            "bindings": [], "alternatives": [], "optional_checks": [], "reader_contract_risks": [],
            "source_need_ids": {"text": [], "image": ["N1"]},
        }

    def validate(self, plan):
        return validate_needs_plan(plan, self.question, {"I01", "T01", "C01"})

    def test_open_plan_does_not_require_invented_entity(self):
        self.assertFalse(self.validate(self.plan)["semantic_correctness_verified"])

    def test_rejects_unseen_tail_as_support(self):
        p = copy.deepcopy(self.plan)
        p["requirements"][0].update(status="supported", evidence_ids=["I05"])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            self.validate(p)

    def test_rejects_unanchored_extra_requirement(self):
        p = copy.deepcopy(self.plan)
        p["requirements"][0]["question_span"] = "verify the founder's identity"
        with self.assertRaisesRegex(ValueError, "question span"):
            self.validate(p)

    def test_requires_support_for_entity_binding(self):
        p = copy.deepcopy(self.plan)
        p["bindings"] = [{"requirement_id": "N1", "candidate": "UnseenCo", "status": "tentative", "evidence_ids": []}]
        with self.assertRaisesRegex(ValueError, "requires evidence"):
            self.validate(p)

    def test_question_constraint_cannot_be_declared_given(self):
        p = copy.deepcopy(self.plan)
        p["requirements"][0]["status"] = "given"
        with self.assertRaisesRegex(ValueError, "cannot simply be given"):
            self.validate(p)

    def test_optional_check_is_not_a_budget_requirement(self):
        p = copy.deepcopy(self.plan)
        p["optional_checks"] = [{"check": "Verify a founder", "why_optional": "Question requests a date comparison."}]
        self.validate(p)
        p["source_need_ids"]["text"] = ["Verify a founder"]
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.validate(p)


if __name__ == "__main__":
    unittest.main()
