"""Learned contextual span selection; no external retrieval or scripted answers."""
import pathlib,json,re,hashlib,math,time,collections,numpy as np
P=pathlib.Path(__file__).resolve().parent;SEED=20261225;MAX_WORDS=256;MAX_SPAN=8;H=24
Q_TYPES=('who','what','where','when','why','how','which','name','whose')
WORD=re.compile(r"\w+(?:['’-]\w+)*|[^\w\s]",re.UNICODE)
def words(s):return [(m.group(),m.start(),m.end()) for m in WORD.finditer(s)]
def normalized(s):return ' '.join(re.sub(r'[^\w\s]',' ',s.lower()).split())
def row_sha(r):return hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def bucket(s):return int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%2
raw=[];pins=[]
for path in sorted(P.glob('squad-*.json')):
 b=path.read_bytes();a=json.loads(b);pins.append({'path':path.name,'sha256':hashlib.sha256(b).hexdigest(),'rows':len(a['rows'])})
 for q in a['rows']:
  r=q['row'];r['split']='train' if 'train' in path.name else ('dev' if bucket(r['title'])==0 else 'test');raw.append(r)
seen=set();sets={k:[] for k in ('train','dev','test')}
for r in raw:
 if r['id'] in seen:continue
 seen.add(r['id']);sets[r['split']].append(r)
assert all(sets[k] for k in sets);titles={k:{r['title'] for r in v} for k,v in sets.items()};assert not any(titles[a]&titles[b] for a,b in (('train','dev'),('train','test'),('dev','test')))
train_df=collections.Counter();docs={r['context'] for r in sets['train']};
for s in docs:train_df.update(set(x[0].lower() for x in words(s)))
# Fixed hashed IDF storage, tiny memory; collisions conservative via maximum DF.
NID=2048;df=np.zeros(NID,np.float32)
def hashword(s):
 h=2166136261
 for b in s.encode('utf8'):h=((h^b)*16777619)&0xffffffff
 return h%NID
for w,n in train_df.items():i=hashword(w);df[i]=max(df[i],n)
idf=np.log((len(docs)+1)/(df+1))+1
# 47 input features computed without labels, all candidate span positions supported.
def features(context,question):
 ws=words(context);n=len(ws);q=[x[0].lower() for x in words(question)];qset=set(q);qtype=np.array([float(t in q[:4]) for t in Q_TYPES],np.float32)
 if not n or n>MAX_WORDS:return None
 lower=[x[0].lower() for x in ws];over=np.array([(idf[hashword(w)] if w in qset else 0) for w in lower],np.float32);den=max(1.,float(sum(idf[hashword(w)] for w in qset)))
 pref=np.r_[0,np.cumsum(over)]
 s=np.repeat(np.arange(n),MAX_SPAN);e=s+np.tile(np.arange(1,MAX_SPAN+1),n);valid=e<=n;s=s[valid];e=e[valid];l=e-s
 def ov(a,b):return (pref[np.clip(b,0,n)]-pref[np.clip(a,0,n)])/den
 punct=np.array([w in '.!?;' for w in lower]);sentlo=np.zeros(n,int);senthi=np.zeros(n,int);beg=0
 for i,end in enumerate(punct):
  if end:sentlo[beg:i+1]=beg;senthi[beg:i+1]=i+1;beg=i+1
 sentlo[beg:]=beg;senthi[beg:]=n
 cap=np.array([x[0][0].isupper() for x in ws],np.float32);num=np.array([any(c.isdigit() for c in x[0]) for x in ws],np.float32);punc=np.array([not any(c.isalnum() for c in w) for w in lower],np.float32);freq=collections.Counter(lower);fr=np.array([freq[w]/n for w in lower],np.float32)
 yi=np.array([w in {'a','an','the','of','in','and','for','to','is','are','was','were','by','on'} for w in lower],np.float32)
 pp=[np.r_[0,np.cumsum(a)] for a in (cap,num,punc,yi)]
 cols=[s/n,e/n,l/MAX_SPAN,ov(s,e),ov(s-4,s),ov(e,e+4),ov(s-12,s),ov(e,e+12),ov(sentlo[s],senthi[e-1]),ov(s-24,e+24),cap[s],cap[e-1],num[s],num[e-1],punc[s],punc[e-1],yi[s],yi[e-1],fr[s],fr[e-1]]
 cols.extend((a[e]-a[s])/l for a in pp);cols.extend([np.full(len(s),t,np.float32) for t in qtype]);cols.extend([np.full(len(s),float(np.max(over)/den)),np.full(len(s),float(over.sum()/den)),np.full(len(s),len(q)/32),np.full(len(s),n/MAX_WORDS),np.zeros(len(s)), np.array([len(ws[i][0]) for i in s],np.float32)/20, np.array([len(ws[i][0]) for i in e-1],np.float32)/20, (s==sentlo[s]).astype(np.float32),(e==senthi[e-1]).astype(np.float32)])
 X=np.column_stack(cols).astype(np.float32);null=np.zeros(X.shape[1],np.float32);null[24:33]=qtype;null[33:37]=[np.max(over)/den,over.sum()/den,len(q)/32,n/MAX_WORDS];null[37]=1
 return np.vstack([X,null]),s,e,ws

def samples(rows):
 out=[];unsupported=0;missing=0
 for r in rows:
  f=features(r['context'],r['question']);answers=r['answers']['text'];
  if f is None:unsupported+=1;out.append((r,None,None));continue
  x,s,e,ws=f;y=np.zeros(len(x),bool)
  if not answers:y[-1]=True
  else:
   want={normalized(a) for a in answers};want.discard('')
   # Use actual char-index annotation, allowing punctuation-normalized same answer candidates.
   for start,a in zip(r['answers']['answer_start'],answers):
    stop=start+len(a);inds=np.where(np.array([w[1] for w in ws])[s]<=start)[0];inds=inds[np.array([w[2] for w in ws])[e[inds]-1]>=stop];
    for i in inds:
     if normalized(r['context'][ws[s[i]][1]:ws[e[i]-1][2]]) in want:y[i]=True
   if not y.any():missing+=1
  out.append((r,f,y))
 print('prepared',len(rows),'over-limit',unsupported,'unrepresentable',missing,flush=True);return out
S={k:samples(v) for k,v in sets.items()};rng=np.random.default_rng(SEED);D=next(f[0].shape[1] for _,f,_ in S['train'] if f is not None)
W=rng.normal(0,.12,(D,H)).astype(np.float32);b=np.zeros(H,np.float32);v=rng.normal(0,.12,H).astype(np.float32);p=[W,b,v];m=[np.zeros_like(a) for a in p];vv=[np.zeros_like(a) for a in p]
def score(x,p):return np.tanh(x@p[0]+p[1])@p[2]
def baseline(x):return x[:,8]+.5*x[:,5]+.5*x[:,4]-.2*x[:,3]-.05*x[:,2]-.1*x[:,14]-.1*x[:,15]
def outputs(data,p,threshold=0,base=False):
 ans=[]
 for r,f,y in data:
  if f is None:ans.append((r,'',0.));continue
  x,s,e,ws=f;z=baseline(x) if base else score(x,p);i=int(np.argmax(z[:-1]));gap=float(z[i]-z[-1]);prediction='' if gap<threshold else r['context'][ws[s[i]][1]:ws[e[i]-1][2]];ans.append((r,prediction,gap))
 return ans
def metric(a):
 em=f1=ab=an=correctab=0
 for r,p,g in a:
  y=r['answers']['text'];ys=y or [''];pn=normalized(p).split();em+=any(normalized(x)==normalized(p) for x in ys);best=0
  for x in ys:
   yn=normalized(x).split();common=sum((collections.Counter(pn)&collections.Counter(yn)).values());best=max(best,(2*common/(len(pn)+len(yn))) if pn or yn else 1)
  f1+=best;ab+=not y;an+=not p;correctab+=not y and not p
 return dict(n=len(a),em=em/len(a),f1=f1/len(a),unanswerable=ab,abstain=an,correct_abstain=correctab)
def choose(data,p,base=False):
 raw=outputs(data,p,-1e9,base);thresholds=np.quantile([x[2] for x in raw],np.linspace(0,1,31));best=None
 for t in thresholds:
  a=[(r,x if g>=t else '',g) for r,x,g in raw];q=metric(a)
  if best is None or (q['f1'],q['em'])>(best[1]['f1'],best[1]['em']):best=(float(t),q)
 return best
train=[(r,f,y) for r,f,y in S['train'] if f is not None and y.any()];assert len(train)>50
best=None;curves=[];steps=0;start=time.monotonic()
for epoch in range(35):
 for j in rng.permutation(len(train)):
  r,f,y=train[j];x=f[0];pos=np.flatnonzero(y);neg=np.flatnonzero(~y);n=min(len(neg),96);ix=np.r_[pos,rng.choice(neg,n,replace=False)];X=x[ix];Y=y[ix];u=np.tanh(X@W+b);z=u@v;z-=z.max();a=np.exp(z);a/=a.sum();d=a.copy();d[Y]-=a[Y]/max(a[Y].sum(),1e-12);du=d[:,None]*v*(1-u*u);g=[X.T@du,du.sum(0),u.T@d];steps+=1
  for q,dq,mq,vq in zip(p,g,m,vv):mq*=.9;mq+=.1*dq;vq*=.999;vq+=.001*dq*dq;q-=.001*(mq/(1-.9**steps))/(np.sqrt(vq/(1-.999**steps))+1e-8)
 if epoch%5==4:
  t,d=choose(S['dev'],p);curves.append({'epoch':epoch+1,'threshold':t,'dev':d});print('epoch',curves[-1],flush=True)
  if best is None or d['f1']>best[0]:best=(d['f1'],epoch+1,t,[q.copy() for q in p])
  if time.monotonic()-start>180:break
assert best;_,epoch,t,p=best;bt,bd=choose(S['dev'],p,True);test=outputs(S['test'],p,t);base=outputs(S['test'],p,bt,True)
# Quantized learned params, independent test with same dev threshold requalified on dev only.
quant=[];scales=[];qp=[]
for q in p:
 scale=max(float(np.max(abs(q)))/127,1e-8);a=np.rint(q/scale).clip(-127,127).astype(np.int8);quant.append(a);scales.append(scale);qp.append(a.astype(np.float32)*scale)
qt,qd=choose(S['dev'],qp);qtest=outputs(S['test'],qp,qt)
# Weight-only 2 KiB hashed IDF, approximate format. No context strings or training examples in artifact.
ids=np.rint(idf*16).clip(1,255).astype(np.uint8);np.savez(P/'qa-model.npz',W=quant[0],b=quant[1],v=quant[2],scales=np.array(scales,np.float32),idf16=ids,threshold=np.float32(qt))
report={'scope':'learned contextual span QA, not open-domain generation; bounded 256 words, spans max8; no external retrieval; model weights quantized, IDF table publication is approximation unless full parity rechecked','source_revision':'3ffb306f725f7d2ce8394bc1873b24868140c412','pins':pins,'splits':{k:{'rows':len(sets[k]),'titles':len(titles[k]),'sha256':hashlib.sha256('\n'.join(row_sha(r) for r in sets[k]).encode()).hexdigest()} for k in sets},'feature_dim':D,'hidden':H,'steps':steps,'selected_epoch':epoch,'train_used':len(train),'seconds':time.monotonic()-start,'curves':curves,'baseline_dev':bd,'baseline_test':metric(base),'float_test':metric(test),'float_threshold':t,'quantized_dev':qd,'quantized_test':metric(qtest),'quantized_threshold':qt,'model_sha256':hashlib.sha256((P/'qa-model.npz').read_bytes()).hexdigest(),'raw_weight_bytes':sum(q.nbytes for q in quant)+len(ids)+16}
(P/'qa-receipt.json').write_text(json.dumps(report,indent=2)+'\n');print('RESULT',report,flush=True)
