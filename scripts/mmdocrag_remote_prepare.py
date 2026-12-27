from pathlib import Path
import json,zipfile,hashlib
R=Path('/home/ws/ActiveRank-mmdocrag-check-20261129')
p=R/'verified-images.zip';h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(8388608),b''):h.update(b)
assert h.hexdigest()=='1485c3de5bf6b6ecf21d747db700a3e5f290215f7b70ffe8557e01bd71d883d6',h.hexdigest()
c=json.loads((R/'image-inputs.json').read_text());(R/'images').mkdir(exist_ok=True)
with zipfile.ZipFile(p) as z:
 lookup={Path(n).name:n for n in z.namelist() if not n.endswith('/')}
 for rows in c.values():
  for r in rows:
   b=z.read(lookup[r['file']]);assert hashlib.sha256(b).hexdigest()==r['sha256'];(R/'images'/r['file']).write_bytes(b)
print('Verified and extracted',sum(map(len,c.values())),'identical native images',flush=True)
