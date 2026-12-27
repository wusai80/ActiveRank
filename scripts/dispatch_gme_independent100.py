"""Transfer public baseline inputs and queue encoding without preempting GPU work."""
from pathlib import Path
import json,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/ease-independent100-gme-20261205'
REMOTE='/home/ws/ActiveRank-gme-independent100-20261205'
HOST='dbpruner-remote'
def main():
    summary=json.loads((OUT/'preparation-summary.json').read_text());archive=OUT/'payload.tar.gz'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==summary['archive_sha256']
    subprocess.run(['ssh','-x','-o','BatchMode=yes',HOST,'mkdir','-p',REMOTE],check=True)
    subprocess.run(['rsync','-a','--partial','-e','ssh -x -o BatchMode=yes',str(archive),HOST+':'+REMOTE+'/payload.tar.gz'],check=True)
    script=f'''set -eu
cd {REMOTE}
test "$(sha256sum payload.tar.gz | cut -d ' ' -f1)" = {summary['archive_sha256']}
if [ ! -f prepared ]; then
 tar -xzf payload.tar.gz
 mkdir -p vector-cache
 cp -an --reflink=auto /home/ws/ActiveRank-gme-common400-h800-20261204/vector-cache/. vector-cache/
 touch prepared
fi
cat > wait-and-run.py <<'QUEUE'
import subprocess,json,time,os
from pathlib import Path
r=Path('{REMOTE}')
if (r/'encoder-summary.json').exists():raise SystemExit(0)
while True:
 result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
 choices=[(int(i.strip()),int(mem.strip())) for i,mem in (line.split(',') for line in result.stdout.splitlines())]
 available=[i for i,mem in choices if mem>11000]
 if available:break
 (r/'queue-status.json').write_text(json.dumps(dict(stage='waiting_for_gpu',free_memory_mib=choices,updated_unix=time.time())))
 time.sleep(30)
gpu=available[0]
(r/'queue-status.json').write_text(json.dumps(dict(stage='encoding',gpu=gpu,updated_unix=time.time())))
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
with (r/'run.log').open('a') as log:
 code=subprocess.run(['/home/ws/ActiveRank-m3doc-20261116/.venv/bin/python','-u',str(r/'runner.py'),str(r)],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
(r/'exit-status').write_text(str(code))
(r/'queue-status.json').write_text(json.dumps(dict(stage='complete' if code==0 else 'failed',returncode=code,updated_unix=time.time())))
QUEUE
if [ -f job.pid ] && kill -0 "$(cat job.pid)" 2>/dev/null; then cat job.pid; exit 0; fi
nohup python3 wait-and-run.py > launcher.log 2>&1 </dev/null &
echo $! > job.pid
cat job.pid
'''
    r=subprocess.run(['ssh','-x','-o','BatchMode=yes',HOST,'bash','-s'],input=script,text=True,capture_output=True,check=True)
    state=dict(stage='submitted_waiting_for_free_gpu',remote=REMOTE,pid=r.stdout.strip(),new_llm_calls=0)
    (OUT/'dispatch-status.json').write_text(json.dumps(state,indent=2)+'\n');print(json.dumps(state))
if __name__=='__main__':main()
