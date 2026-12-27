"""Transfer only public frozen candidates to the existing isolated GPU job."""
import json,subprocess,tarfile,time
from pathlib import Path
import prepare_musique_gme100_20261205 as prep
OUT=prep.OUT;REMOTE='/home/ws/ActiveRank-musique-gme100-20261205';HOST='dbpruner-remote'
def command(args,**kw):return subprocess.run(args,check=True,**kw)
def ssh(script):return command(['ssh','-x','-o','BatchMode=yes','-o','ConnectTimeout=15',HOST,'bash','-s'],input=script,text=True,capture_output=True).stdout.strip()
def status(stage,**kw):
    d=dict(stage=stage,updated_unix=time.time(),**kw);t=OUT/'dispatch-status.next.json';t.write_text(json.dumps(d,indent=2)+'\n');t.replace(OUT/'dispatch-status.json');print(json.dumps(d),flush=True)
def main():
    p=prep.load(OUT/'preparation.json');archive=Path(p['archive']);assert prep.sha(archive)==p['archive_sha256']
    dest='/tmp/'+archive.name
    status('transferring_public_inputs')
    command(['rsync','-a','--partial','-e','ssh -x -o BatchMode=yes',str(archive),f'{HOST}:{dest}'])
    result=ssh(f'''set -eu
test "$(sha256sum {dest} | cut -d ' ' -f1)" = {p['archive_sha256']}
if [ ! -f {REMOTE}/prepared ]; then
 mkdir -p {REMOTE}
 tar -xzf {dest} -C {REMOTE}
 touch {REMOTE}/prepared
fi
test "$(sha256sum {REMOTE}/protocol.json | cut -d ' ' -f1)" = {p['protocol_sha256']}
if [ -f {REMOTE}/exit-status ]; then cat {REMOTE}/exit-status; exit 0; fi
if [ -f {REMOTE}/job.pid ] && kill -0 "$(cat {REMOTE}/job.pid)" 2>/dev/null; then cat {REMOTE}/job.pid; exit 0; fi
free=$(nvidia-smi --id=2 --query-gpu=memory.free --format=csv,noheader,nounits)
test "$free" -gt 15000
nohup bash -c 'CUDA_VISIBLE_DEVICES=2 USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 /home/ws/ActiveRank-m3doc-20261116/.venv/bin/python -u {REMOTE}/runner.py {REMOTE} > {REMOTE}/run.log 2>&1; code=$?; echo "$code" > {REMOTE}/exit-status' </dev/null >{REMOTE}/launcher.log 2>&1 &
echo $! > {REMOTE}/job.pid
cat {REMOTE}/job.pid
''')
    status('encoder_running',remote_job=result,gpu=2)
    while True:
        state=ssh(f'if [ -f {REMOTE}/exit-status ]; then echo DONE; cat {REMOTE}/exit-status; else echo RUNNING; fi; tail -n 1 {REMOTE}/run.log')
        if state.startswith('DONE\n'):
            assert state.splitlines()[1]=='0',state;break
        status('encoder_running',latest=state);time.sleep(20)
    ssh(f'tar -czf {REMOTE}/results.tar.gz -C {REMOTE} terminal encoder-summary.json length-audit.json')
    target=OUT/'results.tar.gz'
    command(['rsync','-a','--partial','-e','ssh -x -o BatchMode=yes',f'{HOST}:{REMOTE}/results.tar.gz',str(target)])
    local=OUT/'remote-results';local.mkdir(exist_ok=True)
    with tarfile.open(target) as tar:
        for m in tar.getmembers():assert m.name in ('terminal','encoder-summary.json','length-audit.json') or (m.name.startswith('terminal/') and '..' not in m.name)
        tar.extractall(local,filter='data')
    summary=prep.load(local/'encoder-summary.json');assert summary['questions']==100 and summary['protocol_sha256']==p['protocol_sha256']
    for n,h in summary['terminal_hashes'].items():assert prep.sha(local/'terminal'/n)==h
    status('complete',questions=100,new_generation_calls=0)
if __name__=='__main__':
    try:main()
    except Exception as e:status('blocked',error=repr(e));raise
