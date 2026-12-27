"""Resumable transfer; detached remote encoder; retrieve sealed public scores."""
import hashlib,json,subprocess,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/mmqa-gme-common400-h800-20261204'
REMOTE='/home/ws/ActiveRank-gme-common400-h800-20261204'
ARCHIVE=Path('/private/tmp/activerank-gme-common400-h800-20261204.tar.gz')
REMOTE_ARCHIVE='/tmp/activerank-gme-common400-h800-20261204.tar.gz'
HOST='dbpruner-remote'
def run(args,**kw):return subprocess.run(args,check=True,**kw)
def ssh(cmd):return run(['ssh','-x','-o','BatchMode=yes','-o','ConnectTimeout=15',HOST,'bash','-s'],input=cmd,text=True,capture_output=True).stdout.strip()
def status(stage,**extra):
 d=dict(stage=stage,updated_unix=time.time(),**extra);tmp=OUT/'dispatch-status.next.json';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'dispatch-status.json');print(json.dumps(d),flush=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 proto=json.loads((OUT/'payload/protocol.json').read_text());prior=json.loads((ROOT/'outputs/mmqa-validation300-gme-20261130/payload/protocol.json').read_text())
 for k in ['model','revision','remote_model_cache']:assert proto[k]==prior[k]
 for n in ['gme_inference.py','official-model-tree.json']:assert proto['inputs'][n]==prior['inputs'][n]
 digest=sha(ARCHIVE);assert digest==json.loads((OUT/'preparation-summary.json').read_text())['archive_sha256']
 status('transferring_public_candidates')
 run(['rsync','-a','--partial','-e','ssh -x -o BatchMode=yes',str(ARCHIVE),f'{HOST}:{REMOTE_ARCHIVE}'])
 status('starting_remote_encoder',gpu=2)
 output=ssh(f'''set -eu
test "$(sha256sum {REMOTE_ARCHIVE} | cut -d ' ' -f1)" = {digest}
if [ ! -f {REMOTE}/prepared ]; then
 mkdir -p {REMOTE}
 tar -xzf {REMOTE_ARCHIVE} -C {REMOTE}
 mkdir -p {REMOTE}/vector-cache
 for src in /home/ws/ActiveRank-gme-validation300-20261130 /home/ws/ActiveRank-gme-old100-common400-20261130 /home/ws/ActiveRank-gme-fresh30-20261203; do
  if [ -d "$src/vector-cache" ]; then cp -an --reflink=auto "$src/vector-cache/." {REMOTE}/vector-cache/; fi
 done
 touch {REMOTE}/prepared
fi
test "$(sha256sum {REMOTE}/protocol.json | cut -d ' ' -f1)" = {sha(OUT/'payload/protocol.json')}
if [ -f {REMOTE}/exit-status ]; then cat {REMOTE}/exit-status; exit 0; fi
if [ -f {REMOTE}/job.pid ] && kill -0 "$(cat {REMOTE}/job.pid)" 2>/dev/null; then cat {REMOTE}/job.pid; exit 0; fi
nohup bash -c 'CUDA_VISIBLE_DEVICES=2 USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 /home/ws/ActiveRank-m3doc-20261116/.venv/bin/python -u {REMOTE}/runner.py {REMOTE} > {REMOTE}/run.log 2>&1; code=$?; echo "$code" > {REMOTE}/exit-status' </dev/null >{REMOTE}/launcher.log 2>&1 &
echo $! > {REMOTE}/job.pid
cat {REMOTE}/job.pid
''')
 status('encoder_running',remote_job=output)
 failures=0
 while True:
  try:state=ssh(f'if [ -f {REMOTE}/exit-status ]; then echo DONE; cat {REMOTE}/exit-status; else echo RUNNING; fi; tail -n 1 {REMOTE}/run.log')
  except subprocess.CalledProcessError as exc:
   failures+=1;status('monitor_connection_retry',failures=failures,error=str(exc))
   if failures>=3:raise
   time.sleep(15);continue
  failures=0
  if state.startswith('DONE\n'):
   lines=state.splitlines();assert lines[1]=='0',state;break
  status('encoder_running',latest=state);time.sleep(20)
 status('collecting_results')
 ssh(f'tar -czf {REMOTE}/results.tar.gz -C {REMOTE} terminal encoder-summary.json length-audit.json')
 dest=OUT/'results.tar.gz';run(['rsync','-a','--partial','-e','ssh -x -o BatchMode=yes',f'{HOST}:{REMOTE}/results.tar.gz',str(dest)])
 target=OUT/'remote-results';target.mkdir(exist_ok=True)
 with tarfile.open(dest) as tar:
  for m in tar.getmembers():
   assert m.name in ['terminal','encoder-summary.json','length-audit.json'] or (m.name.startswith('terminal/') and '..' not in m.name)
  tar.extractall(target,filter='data')
 summary=json.loads((target/'encoder-summary.json').read_text());assert summary['questions']==400 and summary['protocol_sha256']==sha(OUT/'payload/protocol.json')
 for n,h in summary['terminal_hashes'].items():assert sha(target/'terminal'/n)==h
 status('complete',questions=400,new_generation_calls=0)
if __name__=='__main__':
 try:main()
 except Exception as exc:status('blocked',error=repr(exc));raise
