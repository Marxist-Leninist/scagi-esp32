"""All-weight true CPU assistant fine-tuning, NumPy manual reverse-mode, not Rattle optimizer."""
import pathlib,json,hashlib,struct,re,time,math,numpy as np,collections
P=pathlib.Path(__file__).resolve().parent;R=P;E=P/'everyday-data';SEED=20261225;D=64;I=172;L=5;H=8;KV=4;V=512;T=96
basefile=P/'gpu-selected.bin';raw=basefile.read_bytes();assert hashlib.sha256(raw).hexdigest()=='06ba09a0f4d01647bebf1cce3b932dc4f25eac7bbc39dcb23940affc0d938c76';assert struct.unpack('<7i',raw[:28])==(64,172,5,8,4,512,512)
w={};r=np.frombuffer(raw,dtype='<f4',offset=28);o=0
for name,shape in [('emb',(V,D)),('rmsa',(L,D)),('q',(L,D,D)),('k',(L,D//2,D)),('v',(L,D//2,D)),('o',(L,D,D)),('rmsf',(L,D)),('w1',(L,I,D)),('w2',(L,D,I)),('w3',(L,I,D)),('rms',(D,))]:
 n=int(np.prod(shape));w[name]=r[o:o+n].reshape(shape).copy();o+=n
assert o+512*8==len(r);rope_tail=r[o:].copy();base={k:a.copy() for k,a in w.items()}
tok=(R/'tok512.bin').read_bytes();assert hashlib.sha256(tok).hexdigest()=='037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312';o=4;pieces=[];scores=[]
for i in range(V):
 sc,n=struct.unpack_from('<fi',tok,o);o+=8;pieces.append(tok[o:o+n]);scores.append(sc);o+=n
lookup={x:i for i,x in enumerate(pieces)}
def encode_reference(text):
 ids=[1];
 if text:ids.append(lookup[b' '])
 for c in text:
  b=c.encode();ids.extend([lookup[b]] if b in lookup else [x+3 for x in b])
 while True:
  best=-1e10;bi=bid=-1
  for j in range(len(ids)-1):
   i=lookup.get(pieces[ids[j]]+pieces[ids[j+1]])
   if i is not None and scores[i]>best:best=scores[i];bi=j;bid=i
  if bi<0:break
  ids[bi:bi+2]=[bid]
 return ids
def encode(text):
 import heapq
 ids=[1]
 if text:ids.append(lookup[b' '])
 for c in text:
  b=c.encode();ids.extend([lookup[b]] if b in lookup else [x+3 for x in b])
 n=len(ids); prev=[i-1 for i in range(n)];nxt=[i+1 if i+1<n else -1 for i in range(n)];ver=[0]*n;alive=[True]*n;heap=[]
 def add(i):
  if i<0 or not alive[i]:return
  j=nxt[i]
  if j<0:return
  k=lookup.get(pieces[ids[i]]+pieces[ids[j]])
  if k is not None:heapq.heappush(heap,(-scores[k],i,j,ver[i],ver[j],k))
 for i in range(n):add(i)
 while heap:
  _,i,j,vi,vj,k=heapq.heappop(heap)
  if not alive[i] or not alive[j] or nxt[i]!=j or ver[i]!=vi or ver[j]!=vj:continue
  ids[i]=k;ver[i]+=1;alive[j]=False;ver[j]+=1;nxt[i]=nxt[j]
  if nxt[i]>=0:prev[nxt[i]]=i
  add(prev[i]);add(i)
 out=[];i=0
 while i>=0:out.append(ids[i]);i=nxt[i]
 return out
# Heap path exactly preserves reference merge scores and first-position tie-breaking.
rr=np.random.default_rng(SEED+99)
for text in ['a'*600,'Hello 世界 🌍 café! '*30,' leading  spaces\nline\tend']+[''.join(rr.choice(list('abcABC 012!é?'),int(rr.integers(0,130)))) for _ in range(100)]:assert encode(text)==encode_reference(text)
print('heap tokenizer parity 103 cases',flush=True)
def decode(ids):
 out=b'';prev=1
 for t in ids:
  if t==1:continue
  if t==2:break
  x=pieces[t];m=re.fullmatch(b'<0x([A-Fa-f0-9]{2})>',x)
  if m:x=bytes([int(m[1],16)])
  if prev==1 and x.startswith(b' '):x=x[1:]
  out+=x;prev=t
 return out.decode(errors='strict')
# No truncation: tokenize/decode exact long input before imposing explicit 96-token inference-context cap.
for s in ('a'*600,'Hello 世界 🌍 café! '*30,' leading  spaces\nline\tend'):
 assert decode(encode(s))==s,(len(s),len(decode(encode(s))))
print('tokenizer actual round-trip: three long ASCII/UTF8 controls',flush=True)
def rms(x,a):r=1/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5);return x*r*a,r
def rb(g,x,a,r):z=g*a;return z*r-x*r*r*r*np.mean(z*x,axis=-1,keepdims=True),np.sum(g*x*r,axis=(0,1))
def rotary(x,c,s):a=x[...,::2];b=x[...,1::2];return np.stack((a*c-b*s,a*s+b*c),axis=-1).reshape(x.shape)
def forward(P,ids,back=False):
 B,K=ids.shape;x=P['emb'][ids].copy();f=1/(10000**(np.arange(0,8,2,dtype=np.float32)/8));pos=np.arange(K,dtype=np.float32);c=np.cos(pos[:,None]*f)[None,:,None,:];s=np.sin(pos[:,None]*f)[None,:,None,:];mask=np.triu(np.ones((K,K),bool),1);cache=[]
 for l in range(L):
  h=x; a,ar=rms(h,P['rmsa'][l]);q=rotary((a@P['q'][l].T).reshape(B,K,H,8),c,s).transpose(0,2,1,3);k=rotary((a@P['k'][l].T).reshape(B,K,KV,8),c,s).transpose(0,2,1,3).repeat(2,axis=1);v=(a@P['v'][l].T).reshape(B,K,KV,8).transpose(0,2,1,3).repeat(2,axis=1)
  z=(q@k.transpose(0,1,3,2))/np.float32(math.sqrt(8));z[:,:,mask]=-np.inf;z-=z.max(-1,keepdims=True);p=np.exp(z);p/=p.sum(-1,keepdims=True);out=(p@v).transpose(0,2,1,3).reshape(B,K,D);h2=h+out@P['o'][l].T
  b,br=rms(h2,P['rmsf'][l]);u=b@P['w1'][l].T;vv=b@P['w3'][l].T;sig=1/(1+np.exp(-u));sw=u*sig;ff=sw*vv;x=h2+ff@P['w2'][l].T
  if back:cache.append((h,a,ar,q,k,v,p,out,h2,b,br,u,vv,sig,sw,ff))
 h,rr=rms(x,P['rms']);logits=h@P['emb'].T;return logits,(cache,c,s,x,h,rr)
def lossgrad(P,ids,y,m,need=True):
 z,cach=forward(P,ids,need);log=z.copy();log-=log.max(-1,keepdims=True);p=np.exp(log);p/=p.sum(-1,keepdims=True);selected=np.take_along_axis(p,y[...,None],-1)[...,0];den=max(1.,float(m.sum()));loss=float(-(np.log(np.maximum(selected,1e-30))*m).sum()/den);acc=float(((z.argmax(-1)==y)*m).sum()/den)
 if not need:return loss,acc
 B,K=ids.shape;cache,c,s,x,h,rr=cach;g={k:np.zeros_like(a) for k,a in P.items()};ii=np.arange(B)[:,None];jj=np.arange(K)[None,:];p[ii,jj,y]-=1;p*=m[...,None]/den
 def matgrad(d,a):return d.reshape(-1,d.shape[-1]).T@a.reshape(-1,a.shape[-1])
 g['emb']+=matgrad(p,h);dx,r=rb(p@P['emb'],x,P['rms'],rr);g['rms']=r
 for l in reversed(range(L)):
  h,a,ar,q,k,v,at,out,h2,b,br,u,vv,sig,sw,ff=cache[l];g['w2'][l]=matgrad(dx,ff);df=dx@P['w2'][l];du=df*vv*(sig+u*sig*(1-sig));dv=df*sw;g['w1'][l]=matgrad(du,b);g['w3'][l]=matgrad(dv,b);dh2,r=rb(du@P['w1'][l]+dv@P['w3'][l],h2,P['rmsf'][l],br);g['rmsf'][l]=r;dh2+=dx
  g['o'][l]=matgrad(dh2,out);dout=(dh2@P['o'][l]).reshape(B,K,H,8).transpose(0,2,1,3);dat=dout@v.transpose(0,1,3,2);dv=at.transpose(0,1,3,2)@dout;dz=(dat-(dat*at).sum(-1,keepdims=True))*at/np.float32(math.sqrt(8));dq=dz@k;dk=dz.transpose(0,1,3,2)@q;dq=rotary(dq.transpose(0,2,1,3),c,-s).reshape(B,K,D);dk=rotary(dk.reshape(B,KV,2,K,8).sum(2).transpose(0,2,1,3),c,-s).reshape(B,K,D//2);dv=dv.reshape(B,KV,2,K,8).sum(2).transpose(0,2,1,3).reshape(B,K,D//2)
  g['q'][l]=matgrad(dq,a);g['k'][l]=matgrad(dk,a);g['v'][l]=matgrad(dv,a);da=dq@P['q'][l]+dk@P['k'][l]+dv@P['v'][l];dh,r=rb(da,h,P['rmsa'][l],ar);g['rmsa'][l]=r;dx=dh+dh2
 np.add.at(g['emb'],ids,dx);return loss,acc,g
# Exact finite-difference check on all tensor families via directional derivative, not a symbolic proof.
rg=np.random.default_rng(SEED);xx=np.array([[1,12,20,42,2]],int);yy=np.array([[12,20,42,2,1]],int);mm=np.ones_like(xx,np.float32);l,a,g=lossgrad(w,xx,yy,mm)
checks={}
for k in w:
 d=rg.normal(0,1,w[k].shape).astype(np.float32);d/=np.linalg.norm(d);eps=.003;old=w[k].copy();w[k][:]=old+eps*d;lp=lossgrad(w,xx,yy,mm,False)[0];w[k][:]=old-eps*d;lm=lossgrad(w,xx,yy,mm,False)[0];w[k][:]=old;fd=(lp-lm)/(2*eps);analytic=float((g[k]*d).sum());err=abs(fd-analytic);checks[k]=[fd,analytic,err];assert err<.002+abs(analytic)*.1,(k,checks[k])
print('finite differences',checks,flush=True)
# Freeze fresh directly authored tests before reading unseen dataset responses for model selection. No prompt is trained.
PROMPTS=[['What planet is closest to the Sun?','mercury'],['What is 4 plus 7?','11|eleven'],['Which animal has a trunk and tusks?','elephant'],['How many days are in one week?','7|seven'],['What colour are most ripe bananas?','yellow'],['What do bees make from nectar?','honey'],['What part of a plant takes in water?','root'],['Which direction does the Sun rise from?','east'],['What is the capital of France?','paris'],['What do we call frozen water?','ice'],['I am called Mara. What is my name?','mara'],['My box contains a green marble and a red coin. What colour is the marble?','green'],['Nobody told you my age. How old am I?','do not know|don.t know|not know|cannot|can.t tell|not enough'],['The train ticket belongs to Elias. Who owns the ticket?','elias'],['There are 5 birds, then 2 fly away. How many remain?','3|three'],['Can I breathe normally underwater without equipment?','no|cannot|can.t'],['Tell me one way to be kind to a visitor.',''],['Please explain why plants need sunlight.',''],['Write two friendly sentences for a new neighbour.',''],['User: I have a cat called Nori.\nAssistant: Nice to meet Nori!\nUser: What is my cat called?','nori'],['User: My favourite fruit is pears.\nAssistant: Pears are tasty.\nUser: Which fruit did I say I like?','pear'],['User: The key is under the blue cup.\nAssistant: Got it.\nUser: Where should I look for the key?','blue cup|under the cup'],['User: The first code is 123 and the second is 456.\nAssistant: Okay.\nUser: What is the second code?','456'],['User: I am visiting my aunt tomorrow.\nAssistant: That sounds nice.\nUser: What day is my birthday?','do not know|don.t know|not know|cannot|can.t tell|not enough']]
(P/'fresh-prompts.json').write_text(json.dumps(PROMPTS,indent=2)+'\n')
def hashstr(s):return hashlib.sha256(s.encode()).hexdigest()
def partition(s):n=int(hashstr(s)[:8],16)%10;return 'test' if n==0 else ('dev' if n==1 else 'train')
def ex(prefix,ans):
 if len((prefix+' '+ans.strip()).encode('utf8'))>(T+1)*max(len(q) for q in pieces):return None
 a=encode(prefix)
 if len(a)>=T:return None
 allids=encode(prefix+' '+ans.strip())+[2];# boundary may merge; only exact shared prefix supervision avoids relabeling roles.
 if allids[:len(a)]!=a:return None
 if len(allids)>T+1 or len(allids)<len(a)+2:return None
 n=len(allids)-1;mask=np.array([0]*(len(a)-1)+[1]*(len(allids)-len(a)),np.float32);return np.array(allids[:-1]+[2]*(T-n),int),np.array(allids[1:]+[2]*(T-n),int),np.r_[mask,np.zeros(T-n,np.float32)]
sets={k:[] for k in ('train','dev','test')};pins=[];seen=set();tags=collections.Counter()
for f in sorted(P.glob('dolly-*.json')):
 b=f.read_bytes();a=json.loads(b);pins.append([f.name,hashlib.sha256(b).hexdigest(),len(a['rows'])])
 for row in a['rows']:
  q=row['row'];u=q['instruction'].strip();v=q['response'].strip();ctx=q['context'].strip();cat=q['category'];key=hashstr(u.lower());
  if key in seen or cat not in ('open_qa','closed_qa','general_qa','information_extraction','classification'):continue
  seen.add(key);prefix=('Context: '+ctx+'\n' if ctx else '')+'User: '+u+'\nAssistant:';r=ex(prefix,v)
  if r is not None:tag=partition(u.lower());sets[tag].append((r,'dolly:'+cat,key));tags[(tag,'dolly:'+cat)]+=1
# Previously pinned Everyday dialogue train-only (no reuse of old test). Preserve prior two turns as actual context.
for f in sorted(E.glob('train_sft-*.json')):
 b=f.read_bytes();a=json.loads(b);pins.append([f.name,hashlib.sha256(b).hexdigest(),len(a['rows'])])
 for row in a['rows']:
  msg=row['row']['messages'];key=hashstr(json.dumps(msg,sort_keys=True,ensure_ascii=False));
  for j in range(1,len(msg)):
   if msg[j]['role']!='assistant' or msg[j-1]['role']!='user':continue
   # Use up to 3 actual preceding turns, not fabricated response templates.
   hist=msg[max(0,j-3):j];prefix='\n'.join(('User' if t['role']=='user' else 'Assistant')+': '+t['content'].strip() for t in hist)+'\nAssistant:';r=ex(prefix,msg[j]['content'].strip());
   if r is not None:sets['train'].append((r,'everyday_multiturn' if len(hist)>1 else 'everyday_single',key));tags[('train','everyday_multiturn' if len(hist)>1 else 'everyday_single')]+=1
for k in sets:assert len(sets[k])>=10,(k,len(sets[k]))
arrays={k:tuple(np.stack([r[0][i] for r in s]) for i in range(3)) for k,s in sets.items()};print('data',dict((str(k),v) for k,v in tags.items()),flush=True)
manifest={'pins':pins,'splits':{k:{'n':len(s),'positions':int(arrays[k][2].sum()),'keys_sha256':hashstr('\n'.join(r[2] for r in s))} for k,s in sets.items()},'fresh_prompts_sha256':hashlib.sha256((P/'fresh-prompts.json').read_bytes()).hexdigest(),'source_license':'Dolly CC BY-SA 3.0, Everyday Conversations Apache-2.0; output weights conservatively CC BY-SA 3.0','selection':'lowest Dolly dev masked NLL, no test or fresh prompts tuned','tags':{str(k):v for k,v in tags.items()}};(P/'generation-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def measure(P,k):
 ids,y,m=arrays[k];total=ls=ac=0
 for i in range(0,len(ids),8):
  mm=m[i:i+8];n=float(mm.sum());l,a=lossgrad(P,ids[i:i+8],y[i:i+8],mm,False);total+=n;ls+=n*l;ac+=n*a
 return dict(n=int(total),nll=ls/total,accuracy=ac/total)
base_dev=measure(base,'dev');print('base dev',base_dev,flush=True);best=base_dev['nll'];selected={k:q.copy() for k,q in base.items()};chosen=0;curves=[];rng=np.random.default_rng(SEED);mom={k:np.zeros_like(q) for k,q in w.items()};vel={k:np.zeros_like(q) for k,q in w.items()};t0=time.monotonic();ids,y,m=arrays['train'];dolly=np.array([i for i,r in enumerate(sets['train']) if r[1].startswith('dolly')]);every=np.array([i for i,r in enumerate(sets['train']) if r[1].startswith('everyday')]);assert len(dolly)>30 and len(every)>30
for step in range(1,1601):
 ix=np.r_[rng.choice(dolly,4,replace=True),rng.choice(every,4,replace=True)];l,a,g=lossgrad(w,ids[ix],y[ix],m[ix]);norm=math.sqrt(sum(float((x*x).sum()) for x in g.values()));scale=min(1.,1/max(norm,1e-10));lr=.0003
 for k,q in w.items():d=g[k]*scale;mom[k]*=.9;mom[k]+=.1*d;vel[k]*=.999;vel[k]+=.001*d*d;q-=lr*(mom[k]/(1-.9**step))/(np.sqrt(vel[k]/(1-.999**step))+1e-8)
 if step%100==0:
  d=measure(w,'dev');curves.append({'step':step,'train_batch_loss':l,'dev':d});print('step',curves[-1],flush=True)
  if d['nll']<best:best=d['nll'];chosen=step;selected={k:q.copy() for k,q in w.items()};(P/'assistant-selected.bin').write_bytes(raw[:28]+b''.join(q.astype('<f4').tobytes() for q in selected.values())+rope_tail.astype('<f4').tobytes())
  if time.monotonic()-t0>360:break
if not (P/'assistant-selected.bin').exists():(P/'assistant-selected.bin').write_bytes(raw)
# Token generation uses model alone; no QA postprocessing beyond actual EOS and bounded length.
def gen(P,prompt):
 prefix=(prompt if prompt.startswith('User:') else 'User: '+prompt)+'\nAssistant:';ids=encode(prefix);out=[]
 if len(ids)>=T:return '[context limit]'
 for i in range(min(24,T-len(ids))):
  z,_=forward(P,np.array([ids]));t=int(np.argmax(z[0,-1]));ids.append(t)
  if t==2:break
  out.append(t)
 try:return decode(out)
 except UnicodeDecodeError:return '[invalid UTF8 output]'
def hit(s,pat):return bool(re.search(r'\b(?:'+pat+r')\b',s,re.I)) if pat else None
samples=[]
for q,pat in PROMPTS:
 a=gen(base,q);b=gen(selected,q);samples.append({'prompt':q,'pattern':pat,'baseline':a,'candidate':b,'baseline_matching':hit(a,pat),'candidate_matching':hit(b,pat)});print(samples[-1],flush=True)
res={'scope':'true full weight CPU training from qualified Rattle GPU checkpoint; NumPy optimizer in this phase, not Rattle; explicit 96-token context limit; no model or test tuning on fresh prompts','steps':step,'selected_step':chosen,'seconds':time.monotonic()-t0,'curves':curves,'base_dev':base_dev,'base_test':measure(base,'test'),'candidate_test':measure(selected,'test'),'fresh_match_baseline':sum(x['baseline_matching'] is True for x in samples),'fresh_match_candidate':sum(x['candidate_matching'] is True for x in samples),'fresh_scored':sum(bool(x['pattern']) for x in samples),'samples':samples,'gradient_checks':checks,'selected_sha256':hashlib.sha256((P/'assistant-selected.bin').read_bytes()).hexdigest()};(P/'generation-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print('RESULT',res,flush=True)
