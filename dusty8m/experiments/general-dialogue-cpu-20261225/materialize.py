"""Create a new workspace from public exact-hash inputs; never overwrite existing files."""
import argparse,pathlib,json,hashlib,urllib.request,shutil
P=pathlib.Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('workspace');x=a.parse_args()
root=pathlib.Path(x.workspace).resolve();root.mkdir(parents=True,exist_ok=False)
m=json.load(open(P/'source-manifest.json'))
base=root/'dusty-mit-esp32-20261225/base';base.mkdir(parents=True)
q=root/'esp32-context-qa-20261225';q.mkdir()
multi=root/'counts-esp32-20261225/phrase-v3';multi.mkdir(parents=True)
fresh=base/'fresh-source';fresh.mkdir()
def write(path,blob):
 with path.open('xb') as f:f.write(blob)
def get(url,path,digest,limit):
 with urllib.request.urlopen(url,timeout=60) as s:b=s.read(limit+1)
 if len(b)>limit or hashlib.sha256(b).hexdigest()!=digest:raise ValueError('Exact public asset changed; refusing '+url)
 write(path,b);print(path.name,len(b),digest,flush=True)
for f in ('dusty_scratch.py','UPSTREAM_LICENSE','prepare.py','train.py','prepare_balanced.py','prepare-balanced-one-per-train-group.py','train_balanced.py','fetch_fresh.py'):
 shutil.copyfile(P/f,base/f)
for file in m['qa_data']:get(file['url'],q/file['path'],file['sha256'],3_000_000)
write(q/'data-pins.json',(json.dumps(m['qa_data'],indent=2)+'\n').encode())
for file in m['multi_data']:get(file['url'],multi/file['file'],file['sha256'],3_000_000)
write(multi/'DATA_PINS.json',(json.dumps(m['multi_data'],indent=2)+'\n').encode())
for file in m['fresh_source']:get(file['url'],fresh/file['path'],file['sha256'],3_000_000)
write(fresh/'manifest.json',(json.dumps(m['fresh_source'],indent=2)+'\n').encode())
b=m['base'];f=b['file'];get('https://huggingface.co/mkhordoo/dusty-8m-base/resolve/'+b['revision']+'/model.pt',base/'model.pt',f['lfs']['sha256'],f['size'])
t=m['tokenizer'];get(t['url'],base.parent/'tokenizer.json',t['sha256'],t['bytes'])
write(base/'checkpoint-meta.json',(json.dumps(b,indent=2)+'\n').encode())
print('Prepared exact source assets. Run from',base)
