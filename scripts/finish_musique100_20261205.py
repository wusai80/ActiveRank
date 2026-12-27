"""Finish the current jobs once their immutable selections are ready."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/musique-full-ease100-20261205'
GME=ROOT/'outputs/musique-gme100-20261205'
def status(stage,**kw):
    d=dict(stage=stage,updated_unix=time.time(),**kw)
    t=OUT/'completion-status.next.json';t.write_text(json.dumps(d,indent=2)+'\n');t.replace(OUT/'completion-status.json');print(json.dumps(d),flush=True)
def run(script,*args):subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,check=True)
def main():
    status('waiting_for_active_runs')
    while True:
        for path in (OUT/'new70/status.json',GME/'dispatch-status.json'):
            if path.exists():
                s=json.loads(path.read_text())
                if s['stage']=='blocked':raise RuntimeError(f'{path}: {s.get("error")}')
        if (GME/'remote-results/encoder-summary.json').exists() and not (OUT/'baseline-lock.json').exists():
            status('sealing_baselines');run('evaluate_musique100_20261205.py','baselines')
        if (OUT/'new70/selection-lock.json').exists() and (OUT/'baseline-lock.json').exists():break
        time.sleep(10)
    if not (OUT/'new70/verification.json').exists():
        status('verifying_full_ease');run('verify_musique_full_ease100_20261205.py')
    status('scoring_sealed_selections');run('evaluate_musique100_20261205.py','evaluate')
    status('complete',report=str(OUT/'REPORT.md'))
if __name__=='__main__':
    try:main()
    except Exception as e:status('blocked',error=repr(e));raise
