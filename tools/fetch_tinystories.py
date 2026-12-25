"""Download exact public TinyStories shard and validation; no raw corpus in Git."""
import hashlib,json,pathlib,urllib.request,time
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'data'/'tinystories';OUT.mkdir(parents=True,exist_ok=True)
REV='f54c09fd23315a6f9c86f9dc80f725de7d8f9c64';REPO='roneneldan/TinyStories'
files={'train-00000-of-00004-2d5a1467fff1081b.parquet':(248731111,'77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b'),'validation-00000-of-00001-869c898b519ad725.parquet':(9989127,'33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab')}
for name,(size,sha) in files.items():
 p=OUT/name
 if not p.exists():
  tmp=p.with_suffix('.partial');h=hashlib.sha256();n=0
  with urllib.request.urlopen(f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/{name}',timeout=60) as r,tmp.open('wb') as f:
   while b:=r.read(256*1024):
    f.write(b);h.update(b);n+=len(b)
    if n>size:raise ValueError('size overflow')
  assert n==size and h.hexdigest()==sha
  tmp.rename(p)
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(1024*1024):h.update(b)
 assert p.stat().st_size==size and h.hexdigest()==sha
 print(name,size,sha,flush=True)
