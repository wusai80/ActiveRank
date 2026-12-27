"""Prepare independent-question quota confirmation; reuse frozen corpus procedure."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import prepare_mmqa_fresh30_20261203 as sample
import prepare_mmqa_fresh30_pool as pool
from mmqa_gpt_native_transport import write,sha
SAMPLE=ROOT/'outputs/ease-quota-fresh30-sample-20261204'
POOL=ROOT/'outputs/ease-quota-fresh30-pool-20261204'

def main():
 sample.OUT=SAMPLE;sample.SEED='ease-explicit-quota-confirmation30-20261204-v1';sample.main()
 # The shared corpus assembly adds native candidate IDs, never gold supports.
 # Replace only the stale descriptive pool protocol in this new artifact.
 pool.SAMPLE=SAMPLE;pool.OUT=POOL;pool.main()
 p=POOL/'protocol.json'
 p.write_text(json.dumps(dict(questions=30,budget=30,executor_horizon=800,mapper_metadata_horizon=36,
  max_model_calls=90,reader_calls=0,model='gpt-6-astra',effort='high',
  initialization='Unchanged two-call initial semantic planner; one added frozen explicit numeric-quota call. All arms share initial state and identical needs-conditioned stream selector.',
  arms=['equal15_15','development_fixed18_12','local_mapper','explicit_llm'],
  fixed_prior='18/12 selected on disjoint earlier400 development questions before new outcomes; report equally alongside15/15.',
  explicit_prompt_sha256=sha(ROOT/'prompts/explicit-source-quota-v1.txt'),
  failure='Retain every sampled question. Shared equal fallback on initial failure; mapper fallback on invalid explicit response. No semantic retries; transport errors pause.',
  authorization='User accepted proceeding to unexposed-question quota validation; bounded30-case confirmation announced before calls.',
  training=False,parameter_tuning=False,new_support_labels_read=False),indent=2)+'\n')
 # Refresh preparation hash after replacing only the new protocol description.
 lock=POOL/'preparation-lock.json';x=json.loads(lock.read_text());x['hashes']['protocol.json']=sha(p);x['driver_sha256']=sha(__file__)
 lock.write_text(json.dumps(x,indent=2)+'\n')
if __name__=='__main__':main()
