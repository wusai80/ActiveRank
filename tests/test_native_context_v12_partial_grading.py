import unittest
from scripts import native_context_v12_partial_grading as partial
from scripts.native_context_v12_run import JUDGES


class ProviderStopTests(unittest.TestCase):
    def setUp(self):
        self.jobs=[{'name':'grade-c22-J1','model':JUDGES['J1']}]+[
            {'name':n,'model':JUDGES['J2']} for n in sorted(partial.BLOCKED)]

    def test_only_unsubmitted_unaffected_judge_can_continue(self):
        self.assertEqual(partial.remaining(self.jobs,set()),self.jobs[:1])

    def test_submitted_failure_is_not_retried(self):
        self.assertEqual(partial.remaining(self.jobs,{'grade-c22-J1'}),[])

    def test_unexpected_missing_job_does_not_expand_resume_scope(self):
        self.jobs.append({'name':'grade-c01-J1','model':JUDGES['J1']})
        with self.assertRaises(AssertionError):partial.remaining(self.jobs,set())


if __name__=='__main__':unittest.main()
