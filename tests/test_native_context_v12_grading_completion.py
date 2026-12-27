import inspect,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts import native_context_v12_stage2 as original
from scripts import native_context_v12_grading_completion as completion


class GradeCompletionTests(unittest.TestCase):
    def test_transport_only_changes_wait_deadline(self):
        old=inspect.getsource(original.invoke_locked).strip()
        new=inspect.getsource(completion.invoke_locked).strip()
        self.assertEqual(new.replace('timeout=600','timeout=240'),old)
        self.assertEqual(inspect.getsource(completion.batch).strip(),inspect.getsource(original.batch).strip())

    def test_only_timeouts_selected_without_considering_score(self):
        jobs=[{'name':n} for n in ['success','timeout','format','client']]
        grades={'success':{'status':'ok','value':{'score':0}},'timeout':{'status':'failed','error':'timeout'},
                'format':{'status':'failed','error':'invalid grade object'},'client':{'status':'failed','error':'client_exit'}}
        self.assertEqual(completion.eligible_jobs(jobs,grades),[{'name':'timeout'}])
        grades['success']['value']['score']=1
        self.assertEqual(completion.eligible_jobs(jobs,grades),[{'name':'timeout'}])

    def test_failed_completion_is_not_submitted_again(self):
        with tempfile.TemporaryDirectory() as d,patch.object(completion,'OUT',Path(d)),patch.object(completion.subprocess,'Popen') as process:
            job={'name':'grade-test-J2','kind':'grading'};folder=Path(d)/'calls'/job['name'];folder.mkdir(parents=True)
            (folder/'request.json').write_text(json.dumps({'job':job}));old={'status':'failed','error':'timeout'}
            (folder/'record.json').write_text(json.dumps(old))
            self.assertEqual(completion.invoke_locked(job,1),old);process.assert_not_called()


if __name__=='__main__':unittest.main()
