"""Fetch pinned public WikiText-2 raw parquet; keep corpus out of Git."""
import pathlib,urllib.request,hashlib,json,re
import pyarrow.parquet as pq
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'data';OUT.mkdir(exist_ok=True)
REV='b08601e04326c79dfdd32d625aee71d232d685c3'
BASE=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-2-raw-v1'
EXPECTED={'train':'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7','validation':'204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c','test':'5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'}
VOCAB=" abcdefghijklmnopqrstuvwxyz0123456789.,!?\n:-"
def normalize(s):return ''.join(c if c in VOCAB else ' ' for c in s.lower())
manifest={'repo':'Salesforce/wikitext','revision':REV,'config':'wikitext-2-raw-v1','licenses':['CC-BY-SA-3.0','GFDL'],'splits':{}}
allsets={}
for split in ('train','validation','test'):
 fn=f'{split}-00000-of-00001.parquet';p=OUT/fn
 if not p.exists():
  with urllib.request.urlopen(f'{BASE}/{fn}',timeout=40) as r, open(p.with_suffix('.partial'),'wb') as f:
   while b:=r.read(65536):f.write(b)
  p.with_suffix('.partial').rename(p)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED[split],f'bad {split} parquet hash'
 rows=pq.read_table(p,columns=['text'])['text'].to_pylist()
 docs=[];doc=[]
 # Full article boundaries: WikiText top-level headings have one = each.
 for row in rows:
  if re.fullmatch(r'\s*=\s+[^=]+?\s+=\s*',row or '') and doc:
   docs.append(''.join(doc));doc=[]
  doc.append(row or '')
 if doc:docs.append(''.join(doc))
 docs=[d for d in docs if len(d.strip())>64]
 rawhash=[hashlib.sha256(d.encode()).hexdigest() for d in docs]
 assert len(set(rawhash))==len(rawhash)
 allsets[split]=set(rawhash)
 chars=sum(len(d) for d in docs);norm=[normalize(d) for d in docs];oov=sum(sum(c not in VOCAB for c in d.lower()) for d in docs)
 (OUT/f'{split}.json').write_text(json.dumps(norm))
 manifest['splits'][split]={'parquet_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size,'documents':len(docs),'raw_characters':chars,'normalized_characters':sum(map(len,norm)),'oov_normalized_to_space':oov,'document_manifest_sha256':hashlib.sha256('\n'.join(rawhash).encode()).hexdigest()}
assert not (allsets['train']&allsets['validation'] or allsets['train']&allsets['test'] or allsets['validation']&allsets['test'])
(ROOT/'tests'/'wikitext_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
