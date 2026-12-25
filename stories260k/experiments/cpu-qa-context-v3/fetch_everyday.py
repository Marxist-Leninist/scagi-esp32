import pathlib,json,hashlib,urllib.request,urllib.parse
P=pathlib.Path(__file__).resolve().parent; data=P/'everyday-data';data.mkdir(exist_ok=True)
manifest=json.loads((P/'generation-manifest.json').read_text());repo='HuggingFaceTB/everyday-conversations-llama3.1-2k';revision='14f543216b9ba42b6b951dc5bd199460d193b162'
# Exact source identity and page bytes, not merely current upstream names.
def meta():
 with urllib.request.urlopen('https://huggingface.co/api/datasets/'+repo,timeout=60) as f:return json.load(f)['sha']
assert meta()==revision
for name,sha,n in manifest['pins']:
 if not name.startswith('train_sft-'):continue
 off=int(name.split('-')[-1].split('.')[0]);url='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode(dict(dataset=repo,config='default',split='train_sft',offset=off,length=100));p=data/name
 if p.exists():b=p.read_bytes()
 else:
  with urllib.request.urlopen(url,timeout=60) as f:b=f.read()
  assert hashlib.sha256(b).hexdigest()==sha and len(json.loads(b)['rows'])==n; p.write_bytes(b)
 assert hashlib.sha256(b).hexdigest()==sha
assert meta()==revision
