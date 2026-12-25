"""Actual pretrained Stories260K frozen core, train rank8 output adapter on CPU."""
import pathlib,struct,json,hashlib,numpy as np, time, re
R=pathlib.Path(__file__).resolve().parent; DATA=R.parent/'counts-esp32-20261225'; D=64;I=172;L=5;H=8;KV=4;V=512;T=64;SEED=20261225
p=R/'stories260K.bin'; b=p.read_bytes();assert hashlib.sha256(b).hexdigest()=='b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696';assert struct.unpack('<7i',b[:28])==(64,172,5,8,4,512,512)
w={};raw=np.frombuffer(b,dtype='<f4',offset=28);o=0
for name,shape in [('emb',(V,D)),('rmsa',(L,D)),('q',(L,D,D)),('k',(L,D//2,D)),('v',(L,D//2,D)),('o',(L,D,D)),('rmsf',(L,D)),('w1',(L,I,D)),('w2',(L,D,I)),('w3',(L,I,D)),('rms',(D,))]:
 n=int(np.prod(shape));w[name]=raw[o:o+n].reshape(shape);o+=n
assert o+512*8==len(raw)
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
def decode(ids):
 out=b'';prev=1
 for t in ids:
  if t in (1,2):break
  x=pieces[t];m=re.fullmatch(b'<0x([A-Fa-f0-9]{2})>',x)
  if m:x=bytes([int(m[1],16)])
  if prev==1 and x.startswith(b' '):x=x[1:]
  out+=x;prev=t
 return out.decode(errors='replace')
def hidden(ids):
 B,K=ids.shape;x=w['emb'][ids].copy(); pos=np.arange(K,dtype=np.float32);freq=1/(10000**(np.arange(0,8,2,dtype=np.float32)/8));c=np.cos(pos[:,None]*freq)[None,:,None,:];s=np.sin(pos[:,None]*freq)[None,:,None,:];mask=np.triu(np.ones((K,K),bool),1)
 def rms(a,b):return a/np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+1e-5)*b
 def rot(z):
  a=z[...,::2];b=z[...,1::2];return np.stack((a*c-b*s,a*s+b*c),axis=-1).reshape(z.shape)
 for l in range(L):
  a=rms(x,w['rmsa'][l]);q=rot((a@w['q'][l].T).reshape(B,K,H,8)).transpose(0,2,1,3);k=rot((a@w['k'][l].T).reshape(B,K,KV,8)).transpose(0,2,1,3).repeat(2,axis=1);v=(a@w['v'][l].T).reshape(B,K,KV,8).transpose(0,2,1,3).repeat(2,axis=1)
  att=(q@k.transpose(0,1,3,2))/np.float32(np.sqrt(8));att[:,:,mask]=-np.inf;att-=att.max(-1,keepdims=True);att=np.exp(att);att/=att.sum(-1,keepdims=True)
  x+=(att@v).transpose(0,2,1,3).reshape(B,K,D)@w['o'][l].T;a=rms(x,w['rmsf'][l]);h1=a@w['w1'][l].T;h2=a@w['w3'][l].T;x+=((h1/(1+np.exp(-h1)))*h2)@w['w2'][l].T
 return rms(x,w['rms'])
# Frozen public HF rows copied from authorized shared CPU Counts work; verify exact sources.
pins=json.loads((DATA/'DATA_PINS.json').read_text());meta={x['file']:x for x in pins};used=[]
def rows(name):
 b=(DATA/name).read_bytes();assert hashlib.sha256(b).hexdigest()==meta[name]['sha256'];used.append(meta[name]);return json.loads(b)['rows']
def story_doc(row):return row['row']['text']
def dialog_doc(row):
 msgs=row['row']['messages'];u=next((m['content'] for m in msgs if m['role']=='user'),'');a=next((m['content'] for m in msgs if m['role']=='assistant'),'')
 return (u,a)
# Keep all 500 source stories and 500 source chats; separate frozen test rows split dev/test by row.
story_train=[story_doc(r) for n in range(0,500,100) for r in rows(f'stories-{n}.json')];story_val=[story_doc(r) for r in rows('stories_test-400.json')]
chat_train=[dialog_doc(r) for n in range(0,500,100) for r in rows(f'chat-{n}.json')];chat_val=[dialog_doc(r) for r in rows('chat_test-200.json')]
# Prefix masks, never cross document boundaries. Dialogue short user prefix and assistant text; task-specific corpus transformation explicit.
def story_example(s):
 ids=encode(s[:200])[:T+1];return ids,[1]*(len(ids)-1)
def chat_example(row):
 u,a=row;prefix='User: '+u[:70]+'\nAssistant:';full=prefix+' '+a[:150];ids=encode(full)[:T+1];n=min(len(encode(prefix))-1,len(ids)-1)
 return ids,[0]*n+[1]*(len(ids)-1-n)
sets={'story_train':[(s,story_example(s)) for s in story_train],'story_dev':[(s,story_example(s)) for s in story_val[:50]],'story_test':[(s,story_example(s)) for s in story_val[50:]],'chat_train':[(s,chat_example(s)) for s in chat_train],'chat_dev':[(s,chat_example(s)) for s in chat_val[:25]],'chat_test':[(s,chat_example(s)) for s in chat_val[25:]]}
manifest={'base_sha256':hashlib.sha256(b).hexdigest(),'source_pins':used,'sets':{},'context':T,'rank':8,'seed':SEED}
# Assert document-level separation within dataset. No pretraining decontamination claim.
for kind in ('story','chat'):
 hashes=[{hashlib.sha256(json.dumps(s,ensure_ascii=False).encode()).hexdigest() for s,_ in sets[kind+'_'+split]} for split in ('train','dev','test')];assert not any(hashes[i]&hashes[j] for i in range(3) for j in range(i))
features={}
for label,docs in sets.items():
 arr=[];targets=[];masks=[]
 for raw,(ids,mask) in docs:
  if len(ids)<2 or not any(mask):continue
  n=len(ids)-1;arr.append(ids[:-1]+[2]*(T-n));targets.append(ids[1:]+[2]*(T-n));masks.append(mask+[0]*(T-n))
 ids=np.array(arr);ys=np.array(targets);mask=np.array(masks,bool);xs=[]
 for j in range(0,len(ids),8):xs.append(hidden(ids[j:j+8]))
 x=np.concatenate(xs)[mask];y=ys[mask]
 features[label]=(x,y);manifest['sets'][label]={'documents':len(docs),'positions':len(y),'doc_hash':hashlib.sha256('\n'.join(hashlib.sha256(json.dumps(s,ensure_ascii=False).encode()).hexdigest() for s,_ in docs).encode()).hexdigest(),'targets_sha256':hashlib.sha256(y.astype('<i4').tobytes()).hexdigest()};print('prepared',label,len(y),flush=True)
(R/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
# Train actual rank8 linear residual. Base decoder remains frozen; only A/B train.
rng=np.random.default_rng(SEED);A=rng.normal(0,.02,(D,8)).astype(np.float32);B=np.zeros((8,V),np.float32);p=[A,B];m=[np.zeros_like(x) for x in p];v=[np.zeros_like(x) for x in p]
def evalset(label,A,B):
 x,y=features[label];loss=acc=0
 for j in range(0,len(y),256):
  h=x[j:j+256];t=y[j:j+256];z=h@w['emb'].T+h@A@B;acc+=int((z.argmax(1)==t).sum());z-=z.max(1,keepdims=True);loss+=float(np.log(np.exp(z).sum(1)).sum()-z[np.arange(len(t)),t].sum())
 return {'n':len(y),'nll':loss/len(y),'accuracy':acc/len(y)}
def score(A,B):return {k:evalset(k,A,B) for k in ('story_dev','chat_dev')}
base={k:evalset(k,A,B) for k in ('story_dev','chat_dev','story_test','chat_test')};best=(base['story_dev']['nll']+base['chat_dev']['nll'])/2;chosen=0;bestAB=[x.copy() for x in p];print('baseline',json.dumps(base),flush=True)
curves=[];t0=time.monotonic();steps=800
for step in range(1,steps+1):
 x,y=features['story_train' if step%2 else 'chat_train'];ix=rng.integers(len(y),size=128);h=x[ix];t=y[ix];u=h@A;z=h@w['emb'].T+u@B;z-=z.max(1,keepdims=True);z=np.exp(z);z/=z.sum(1,keepdims=True);z[np.arange(len(t)),t]-=1;z/=len(t)
 g=[h.T@(z@B.T)+1e-4*A,u.T@z+1e-4*B]
 for x,gg,mm,vv in zip(p,g,m,v):
  mm*=.9;mm+=.1*gg;vv*=.999;vv+=.001*gg*gg;x-=.001*(mm/(1-.9**step))/(np.sqrt(vv/(1-.999**step))+1e-8)
 if step%100==0:
  cur=score(A,B);s=(cur['story_dev']['nll']+cur['chat_dev']['nll'])/2;curves.append({'step':step,**cur});print('dev',step,json.dumps(cur),flush=True)
  if s<best:best=s;chosen=step;bestAB=[x.copy() for x in p];np.savez(R/'selected.npz',A=bestAB[0],B=bestAB[1])
A,B=bestAB;np.savez(R/'selected.npz',A=A,B=B)
with np.load(R/'selected.npz',allow_pickle=False) as f:assert np.array_equal(f['A'],A) and np.array_equal(f['B'],B)
# Small row-symmetric int8 adapter export; independently evaluate dequantized values against same frozen FP32 base.
def quant(x):
 s=np.maximum(np.max(abs(x),axis=1,keepdims=True)/127,1e-12).astype(np.float32);return np.round(x/s).clip(-127,127).astype(np.int8),s
qa,sa=quant(A.T);qb,sb=quant(B.T);np.savez(R/'selected_int8.npz',Aq=qa,As=sa,Bq=qb,Bs=sb);Aq=(qa*sa).T;Bq=(qb*sb).T
fin={k:evalset(k,A,B) for k in base};qfin={k:evalset(k,Aq,Bq) for k in base}
# Match seeded samples; no tuning or subjective selection from these.
pr=['Once upon a time, there was a little boy named Tim.','Santa: Merry Christmas, Snowy!\nSnowy:','User: What is one thing a dog needs every day?\nAssistant:']
def sample(prompt,A,B):
 ids=encode(prompt);out=[];rng=np.random.default_rng(SEED)
 for j in range(min(48,96-len(ids))):
  h=hidden(np.array([ids]))[0,-1];l=h@w['emb'].T+h@A@B;l=(l-l.max())/.8;p=np.exp(l);p/=p.sum();t=int(rng.choice(V,p=p));ids.append(t)
  if t in (1,2):break
  out.append(t)
 return decode(out)
samples=[{'prompt':s,'base':sample(s,np.zeros_like(A),np.zeros_like(B)),'adapter_int8':sample(s,Aq,Bq)} for s in pr]
report={'scope':'frozen FP32 pretrained core plus trained rank8 output residual, CPU NumPy; quantized adapter evaluated with FP32 base, not deployed','base':base,'curve':curves,'selected_step':chosen,'selected':fin,'selected_int8':qfin,'training_steps':steps,'actual_sampled_targets':steps*128,'adapter_parameters':A.size+B.size,'adapter_int8_payload_bytes':qa.nbytes+sa.nbytes+qb.nbytes+sb.nbytes,'elapsed_s':time.monotonic()-t0,'selected_sha256':hashlib.sha256((R/'selected.npz').read_bytes()).hexdigest(),'quantized_sha256':hashlib.sha256((R/'selected_int8.npz').read_bytes()).hexdigest(),'samples':samples}
(R/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print('RESULT',json.dumps(report),flush=True)
