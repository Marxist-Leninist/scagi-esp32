"""Fetch exact existing public artifacts for local validation, not redistribution."""
import pathlib,urllib.request,hashlib,json,concurrent.futures
P=pathlib.Path(__file__).resolve().parent;sha='8860c2ef4d6252831dfc1b8261877c62a31fe433';raw='https://raw.githubusercontent.com/Marxist-Leninist/scagi-esp32/'+sha+'/esp32-pro/'
pins=json.loads((P/'weights-receipt.json').read_text());spec=[(r['file'],raw+'weights/'+r['file'],r['sha256'],r['size']) for r in pins]
# Source hashes are computed from immutable original MIT files, verified in public repo.
spec += [('scagi_esp32_pro.c',raw+'firmware/scagi_esp32_pro.c','a73ead8cce07a699d4a4af2c7e10121ff38120a6c9c0bf8bc9e24f5de7b419f7',25007),('scagi_esp32_pro.h',raw+'firmware/scagi_esp32_pro.h','fcd63d8c5cc9151cccf78a23341e9e0d32c319354eda892ec2b5ec400550be1e',3979),('stories-fresh-1000.json','https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories&config=default&split=validation&offset=1000&length=100','0c471f9b452727e426ff59df3fcca32dd72b1535bb717829f4429a0b61ae2e6b',83826)]
def fetch(a):
 n,u,s,z=a;p=P/n
 if p.exists():b=p.read_bytes()
 else:
  with urllib.request.urlopen(u,timeout=60) as f:b=f.read()
  assert len(b)==z and (s is None or hashlib.sha256(b).hexdigest()==s);p.write_bytes(b)
 assert len(b)==z and (s is None or hashlib.sha256(b).hexdigest()==s),n
 print(n,len(b),hashlib.sha256(b).hexdigest())
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as e:list(e.map(fetch,spec))
