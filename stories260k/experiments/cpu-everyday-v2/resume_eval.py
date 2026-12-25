"""Actual pretrained Stories260K frozen core, train rank8 output adapter on CPU."""
import pathlib,struct,json,hashlib,numpy as np, time, re
R=pathlib.Path(__file__).resolve().parent.parent; OUT=R/"pass2"; DATA=R.parent/'counts-esp32-20261225'; D=64;I=172;L=5;H=8;KV=4;V=512;T=64;SEED=20261225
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
def hidden(ids,tail=False,params=None):
 B,K=ids.shape;x=w['emb'][ids].copy(); pos=np.arange(K,dtype=np.float32);freq=1/(10000**(np.arange(0,8,2,dtype=np.float32)/8));c=np.cos(pos[:,None]*freq)[None,:,None,:];s=np.sin(pos[:,None]*freq)[None,:,None,:];mask=np.triu(np.ones((K,K),bool),1)
 def rms(a,b):return a/np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+1e-5)*b
 def rot(z):
  a=z[...,::2];b=z[...,1::2];return np.stack((a*c-b*s,a*s+b*c),axis=-1).reshape(z.shape)
 for l in range(L):
  a=rms(x,w['rmsa'][l]);q=rot((a@w['q'][l].T).reshape(B,K,H,8)).transpose(0,2,1,3);k=rot((a@w['k'][l].T).reshape(B,K,KV,8)).transpose(0,2,1,3).repeat(2,axis=1);v=(a@w['v'][l].T).reshape(B,K,KV,8).transpose(0,2,1,3).repeat(2,axis=1)
  att=(q@k.transpose(0,1,3,2))/np.float32(np.sqrt(8));att[:,:,mask]=-np.inf;att-=att.max(-1,keepdims=True);att=np.exp(att);att/=att.sum(-1,keepdims=True)
  x+=(att@v).transpose(0,2,1,3).reshape(B,K,D)@w['o'][l].T
  if l==L-1 and tail:return x
  if l==L-1 and params is not None:return tail_forward(x,params)[0]
  a=rms(x,w['rmsf'][l]);h1=a@w['w1'][l].T;h2=a@w['w3'][l].T;x+=((h1/(1+np.exp(-h1)))*h2)@w['w2'][l].T
 return rms(x,w['rms'])
# Fresh held-out short dialogue and story rows, plus predeclared 12 independent prompts.
EVERY=DATA/'phrase-v3';pins={q['file']:q for q in json.load(open(EVERY/'DATA_PINS.json'))};oldpins={q['file']:q for q in json.load(open(DATA/'DATA_PINS.json'))};used=[]
def rows(root,name,pin):
 b=(root/name).read_bytes();assert hashlib.sha256(b).hexdigest()==pin['sha256'];used.append(pin);return json.loads(b)['rows']
trainstory=[r['row']['text'] for i in range(0,500,100) for r in rows(DATA,f'stories-{i}.json',oldpins[f'stories-{i}.json'])]
valfile=OUT/'stories_val_500.json';vraw=valfile.read_bytes();assert hashlib.sha256(vraw).hexdigest()=='37677f78f4f49501e3dd2f527112f25dcc7df7313f6da6f87688308615d733f5';valstory=[r['row']['text'] for r in json.loads(vraw)['rows']]
trainchat=[r['row']['messages'] for i in range(0,1000,100) for r in rows(EVERY,f'train_sft-{i}.json',pins[f'train_sft-{i}.json'])];valchat=[r['row']['messages'] for r in rows(EVERY,'test_sft-0.json',pins['test_sft-0.json'])]
# First two substantive pairs, excluding boilerplate initial greeting. Keep role markers and complete prefixes.
def chat_examples(msgs):
 pairs=[]
 for i in range(len(msgs)-1):
  if msgs[i]['role']=='user' and msgs[i+1]['role']=='assistant' and i>0:pairs.append((msgs[i]['content'],msgs[i+1]['content']))
 for u,a in pairs[:2]:
  u=u[:56];a=a[:112];prefix='User: '+u+'\nAssistant:';ids=encode(prefix+' '+a)[:T+1];n=min(len(encode(prefix))-1,len(ids)-1)
  if len(ids)>n+1:yield ids,[0]*n+[1]*(len(ids)-1-n)
def story_examples(s):
 ids=encode(s[:200])[:T+1];yield ids,[1]*(len(ids)-1)
sets={'story_train':trainstory,'story_dev':valstory[:50],'story_test':valstory[50:],'chat_train':trainchat,'chat_dev':valchat[:50],'chat_test':valchat[50:]}
for kind in ('story','chat'):
 hs=[{hashlib.sha256(json.dumps(s,ensure_ascii=False).encode()).hexdigest() for s in sets[kind+'_'+split]} for split in ('train','dev','test')];assert not any(hs[i]&hs[j] for i in range(3) for j in range(i))
features={}
manifest={'source_pins':used,'new_story_val_sha256':hashlib.sha256(vraw).hexdigest(),'new_story_val_url':'https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories&config=default&split=validation&offset=500&length=100','sets':{},'selection_gate':'minimum chat-dev NLL with story-dev NLL no more than base+0.10; no test tuning','rank':16,'steps_each':1200,'batch_positions':128}
for label,docs in sets.items():
 if label.endswith('_train'):continue
 arr=[];ys=[];masks=[]
 for doc in docs:
  for ids,mask in (story_examples(doc) if label.startswith('story') else chat_examples(doc)):
   if len(ids)<2 or not any(mask):continue
   n=len(ids)-1;arr.append(ids[:-1]+[2]*(T-n));ys.append(ids[1:]+[2]*(T-n));masks.append(mask+[0]*(T-n))
 ids=np.array(arr);ys=np.array(ys);mask=np.array(masks,bool);tail=[]
 for j in range(0,len(ids),8):tail.append(hidden(ids[j:j+8],tail=True))
 x=np.concatenate(tail)[mask];y=ys[mask];features[label]=(x,y)
 manifest['sets'][label]={'documents':len(docs),'turns_or_examples':len(arr),'positions':len(y),'documents_sha256':hashlib.sha256('\n'.join(hashlib.sha256(json.dumps(s,ensure_ascii=False).encode()).hexdigest() for s in docs).encode()).hexdigest(),'targets_sha256':hashlib.sha256(y.astype('<i4').tobytes()).hexdigest()};print('prepared',label,len(y),flush=True)
# Tail starts after frozen last-layer attention residual. Train actual last-layer W1,W2,W3 and both RMSNorms.
def rms(a,w):
 r=1/np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+1e-5);return a*r*w,r
def rms_back(g,x,w,r):
 z=g*w;dx=z*r-x*r*r*r*np.mean(z*x,axis=-1,keepdims=True);axes=tuple(range(g.ndim-1));return dx,np.sum(g*x*r,axis=axes)
def tail_forward(x,p):
 W1,W2,W3,r1w,r2w=p;a,r1=rms(x,r1w);u=a@W1.T;v=a@W3.T;sig=1/(1+np.exp(-u));sw=u*sig;z=sw*v;x2=x+z@W2.T;h,r2=rms(x2,r2w)
 return h,(x,a,u,v,sig,sw,z,x2,r1,r2)
basep=[w['w1'][-1].copy(),w['w2'][-1].copy(),w['w3'][-1].copy(),w['rmsf'][-1].copy(),w['rms'].copy()]
basefeatures={k:(tail_forward(x,basep)[0],y) for k,(x,y) in features.items()}
# Frozen prompt rubric from independent Counts path; no training or candidate choice based on prompts.
prompts=json.load(open(DATA/'PROMPTS.json'));manifest['prompt_sha256']=hashlib.sha256((DATA/'PROMPTS.json').read_bytes()).hexdigest();manifest['prompt_rubric']='12 independent asks; direct relevant answer, role consistency, coherent completion, factual elementary answers where applicable; diagnostic only, no training selection'
(OUT/'resume_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def metrics(tag,p,mode):
 x,y=(basefeatures[tag] if mode=='rank16' else features[tag]);n=len(y);loss=acc=0
 for j in range(0,n,256):
  h=x[j:j+256];t=y[j:j+256]
  if mode=='rank16':z=h@w['emb'].T+h@p[0]@p[1]
  else:z=tail_forward(h,p)[0]@w['emb'].T
  acc+=int((z.argmax(1)==t).sum());z-=z.max(1,keepdims=True);loss+=float(np.log(np.exp(z).sum(1)).sum()-z[np.arange(len(t)),t].sum())
 return {'n':n,'nll':loss/n,'accuracy':acc/n}
base={k:metrics(k,basep,'last_ffn') for k in ('story_dev','chat_dev','story_test','chat_test')};print('BASE',json.dumps(base),flush=True)
train_indices=[] # exact resume, do not train
def train(mode):
 rng=np.random.default_rng(SEED+15);p=[rng.normal(0,.02,(D,16)).astype(np.float32),np.zeros((16,V),np.float32)] if mode=='rank16' else [x.copy() for x in basep]
 m=[np.zeros_like(x) for x in p];v=[np.zeros_like(x) for x in p];best=base['chat_dev']['nll'];chosen=0;selected=[x.copy() for x in p];curves=[];t0=time.monotonic()
 for step,ix in enumerate(train_indices,1):
  tag='story_train' if step%2 else 'chat_train';x,y=(basefeatures[tag] if mode=='rank16' else features[tag]);x=x[ix];y=y[ix]
  if mode=='rank16':h=x;u=h@p[0];z=h@w['emb'].T+u@p[1]
  else:h,cache=tail_forward(x,p);z=h@w['emb'].T
  z-=z.max(1,keepdims=True);z=np.exp(z);z/=z.sum(1,keepdims=True);z[np.arange(len(y)),y]-=1;z/=len(y)
  if mode=='rank16':g=[h.T@(z@p[1].T)+1e-4*p[0],u.T@z+1e-4*p[1]]
  else:
   W1,W2,W3,r1w,r2w=p;x0,a,u,vv,sig,sw,zff,x2,r1,r2=cache
   dx2,gr2=rms_back(z@w['emb'],x2,r2w,r2);dff=dx2@W2;du=dff*vv*(sig+u*sig*(1-sig));dv=dff*sw;da=du@W1+dv@W3;_,gr1=rms_back(da,x0,r1w,r1)
   g=[du.T@a,dx2.T@zff,dv.T@a,gr1,gr2]
  gn=np.sqrt(sum(float((gg*gg).sum()) for gg in g));scale=min(1,1/max(gn,1e-12));lr=.001 if mode=='rank16' else .00035
  for x,gg,mm,vv in zip(p,g,m,v):
   gg*=scale;mm*=.9;mm+=.1*gg;vv*=.999;vv+=.001*gg*gg;x-=lr*(mm/(1-.9**step))/(np.sqrt(vv/(1-.999**step))+1e-8)
  if step%200==0:
   sd=metrics('story_dev',p,mode);cd=metrics('chat_dev',p,mode);curves.append({'step':step,'story_dev':sd,'chat_dev':cd});print(mode,step,json.dumps(curves[-1]),flush=True)
   if cd['nll']<best and sd['nll']<=base['story_dev']['nll']+.10:best=cd['nll'];chosen=step;selected=[x.copy() for x in p];np.savez(OUT/(mode+'-selected.npz'),*selected)
 np.savez(OUT/(mode+'-selected.npz'),*selected)
 with np.load(OUT/(mode+'-selected.npz'),allow_pickle=False) as z:assert all(np.array_equal(z[f'arr_{j}'],x) for j,x in enumerate(selected))
 result={'mode':mode,'selected_step':chosen,'trainable_parameters':sum(x.size for x in selected),'curve':curves,'elapsed_s':time.monotonic()-t0,'selected_sha256':hashlib.sha256((OUT/(mode+'-selected.npz')).read_bytes()).hexdigest(),'selected_metrics':{k:metrics(k,selected,mode) for k in base}}
 return selected,result
def recover(mode):
 path=OUT/(mode+'-selected.npz')
 with np.load(path,allow_pickle=False) as z:selected=[z[f'arr_{j}'].copy() for j in range(len(z.files))]
 curves=[json.loads(line.split(' ',2)[2]) for line in (OUT/'train.log').read_text().splitlines() if line.startswith(mode+' ')]
 assert len(curves)==6
 accepted=[r for r in curves if r['chat_dev']['nll']<base['chat_dev']['nll'] and r['story_dev']['nll']<=base['story_dev']['nll']+.10]
 best=min(accepted,key=lambda r:r['chat_dev']['nll']) if accepted else None
 actual={k:metrics(k,selected,mode) for k in base}
 if best:
  for k in ('story_dev','chat_dev'):assert abs(actual[k]['nll']-best[k]['nll'])<1e-7,(k,actual[k],best[k])
 result={'mode':mode,'selected_step':best['step'] if best else 0,'trainable_parameters':sum(x.size for x in selected),'curve':curves,'selected_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'selected_metrics':actual,'scope':'recovered original exact saved checkpoint, no training rerun'}
 return selected,result
A,ra=recover('rank16');F,rf=recover('last_ffn')
# Compare independent rubric outputs of baseline and both candidates on predeclared prompts (no selection based on output).
def question(q):
 if isinstance(q,str):return q
 for key in ('user','prompt','text','question','input'):
  if key in q:return q[key]
 raise ValueError('unrecognized prompt format')
if isinstance(prompts,dict):prompts=prompts.get('prompts',prompts.get('cases',[]))
pr=[question(q) for q in prompts];assert len(pr)==12

def generate(prompt,mode,p):
 ids=encode('User: '+prompt+'\nAssistant:');out=[];r=np.random.default_rng(SEED)
 for j in range(min(24,96-len(ids))):
  h=hidden(np.array([ids]),params=p if mode=='last_ffn' else None)[0,-1];l=h@w['emb'].T
  if mode=='rank16':l+=h@p[0]@p[1]
  l=(l-l.max())/.7;prob=np.exp(l);prob/=prob.sum();t=int(r.choice(V,p=prob));ids.append(t)
  if t in (1,2):break
  out.append(t)
 return decode(out)
# To bound CPU time probe 12 prompts, decode <=28 tokens each in all three arms.
# These are fixed diagnostic prompts, generated samples not used for model selection.
samples=[]
for s in pr:
 row={'prompt':s,'base':generate(s,'base',None),'rank16':generate(s,'rank16',A),'last_ffn':generate(s,'last_ffn',F)};samples.append(row);print('sample',json.dumps(row),flush=True)
report={'scope':'actual NumPy CPU training, pretrained core frozen except last FFN+RMSNorm arm; no Rattle/GPU claim','base':base,'rank16':ra,'last_ffn':rf,'actual_targets_each':1200*128,'samples':samples};(OUT/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print('RESULT',json.dumps(report),flush=True)
