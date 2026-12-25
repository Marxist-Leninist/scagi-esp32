import pathlib,struct,json,hashlib,numpy as np
R=pathlib.Path(__file__).resolve().parent;V=512;T=64
tok=(R/'tok512.bin').read_bytes();assert hashlib.sha256(tok).hexdigest()=='037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312';o=4;pieces=[];scores=[]
for i in range(V):
 score,n=struct.unpack_from('<fi',tok,o);o+=8;pieces.append(tok[o:o+n]);scores.append(score);o+=n
assert o==len(tok);lookup={x:i for i,x in enumerate(pieces)}
def encode(text):
 ids=[1];
 if text:ids.append(lookup[b' '])
 for c in text:
  b=c.encode();ids.extend([lookup[b]] if b in lookup else [x+3 for x in b])
 while True:
  best=-1e10;bi=bid=-1
  for j in range(len(ids)-1):
   id=lookup.get(pieces[ids[j]]+pieces[ids[j+1]])
   if id is not None and scores[id]>best:best=scores[id];bi=j;bid=id
  if bi<0:break
  ids[bi:bi+2]=[bid]
 return ids
DATA=R.parent/'counts-esp32-20261225'/'phrase-v3'; pins={q['file']:q for q in json.load(open(DATA/'DATA_PINS.json'))}
assert len(pins)==11
used=[]
def rows(name):
 b=(DATA/name).read_bytes();assert hashlib.sha256(b).hexdigest()==pins[name]['sha256'];used.append(pins[name]);return [r['row']['messages'] for r in json.loads(b)['rows']]
train=[m for i in range(0,1000,100) for m in rows(f'train_sft-{i}.json')];test=rows('test_sft-0.json')
sets={'train':train,'dev':test[:50],'test':test[50:]};hs=[{hashlib.sha256(json.dumps(d,ensure_ascii=False).encode()).hexdigest() for d in s} for s in sets.values()];assert not any(hs[i]&hs[j] for i in range(3) for j in range(i))
out={};stats={};rng=np.random.default_rng(20261225)
for name,docs in sets.items():
 X=[];Y=[];M=[]
 for msgs in docs:
  for j in range(len(msgs)-1):
   if j==0 or msgs[j]['role']!='user' or msgs[j+1]['role']!='assistant':continue
   u=msgs[j]['content'][:72];a=msgs[j+1]['content'][:160];speaker=('User','Assistant')
   # Optional generic names on TRAIN only; heldout instruct format fixed.
   if name=='train' and rng.random()<.25:speaker=('Alice','Ben')
   prefix=speaker[0]+': '+u+'\n'+speaker[1]+':';pi=encode(prefix);ids=encode(prefix+' '+a)[:T+1]
   # Common prefix avoids assuming merges are stable across appended text.
   n=min(len(ids)-1,len(pi)-1)
   if n>=T or len(ids)<=n+1:continue
   valid=len(ids)-1;X.append(ids[:-1]+[2]*(T-valid));Y.append(ids[1:]+[2]*(T-valid));M.append([0]*n+[1]*(valid-n)+[0]*(T-valid))
 x=np.array(X,dtype='<u2');y=np.array(Y,dtype='<u2');m=np.array(M,dtype=np.uint8);out[name+'_x']=x;out[name+'_y']=y;out[name+'_m']=m
 stats[name]={'docs':len(docs),'turns':len(x),'assistant_targets':int(m.sum()),'sample_sha256':hashlib.sha256(x.tobytes()+y.tobytes()+m.tobytes()).hexdigest()}
np.savez_compressed(R/'gpu_everyday_turns.npz',**out)
manifest={'dataset':'HuggingFaceTB/everyday-conversations-llama3.1-2k','revision':'14f543216b9ba42b6b951dc5bd199460d193b162','license':'Apache-2.0','source_pins':used,'scope':'substantive user/assistant pairs; 25% train generic Alice/Ben role names, no target prompt names','splits':stats,'file_sha256':hashlib.sha256((R/'gpu_everyday_turns.npz').read_bytes()).hexdigest()}
(R/'gpu_everyday_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(stats));print(manifest['file_sha256'])
