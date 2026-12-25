"""Genuine internal-context 192-token all-weight continuation. New split and blind prompt rubric."""
import pathlib,json,hashlib,collections,numpy as np,time,re,math
P=pathlib.Path(__file__).resolve().parent;Q=P.parent/"cpu-qa-context-v3";T=192;SEED=20261225+192
# Reuse exact earlier gradient-checked implementation, no training side effects.
s=(Q/'train_full.py').read_text();env={'__file__':str(Q/'train_full.py')};exec(s.split('# Exact finite-difference')[0],env)
encode=env['encode'];decode=env['decode'];pieces=env['pieces'];lossgrad=env['lossgrad'];forward=env['forward'];base=env['base'];rope_tail=env['rope_tail'];raw=env['raw'];w={k:v.copy() for k,v in base.items()};E=env['E']
# New evaluation prompts frozen before any new model generation; never included as training text.
PROMPTS=[['What is the largest planet in our solar system?','jupiter'],['If I have 9 pencils and lose 4, how many remain?','5|five'],['Which instrument has black and white keys?','piano'],['At sea level, what temperature does water freeze at in Celsius?','0|zero'],['Which organ pumps blood around the body?','heart'],['What is the opposite of north?','south'],['What do silkworms produce?','silk'],['How many legs does a spider have?','8|eight'],['Name the capital city of Italy.','rome'],['What is a baby dog called?','puppy'],['I put a purple scarf inside a wooden chest. What colour is the scarf?','purple'],['The package is addressed to Imani. Who is the recipient?','imani'],['You have not been told the package weight. How heavy is it?','unknown|not know|not told|cannot|can.t'],['My favourite number is 83. What number did I say?','83'],['User: My neighbour goes by Zuri.\nAssistant: Thanks for telling me.\nUser: What name does my neighbour use?','zuri'],['User: The meeting is on Thursday.\nAssistant: I have noted that.\nUser: Which day is the meeting?','thursday'],['User: Here is a red mug and a yellow plate.\nAssistant: I see.\nUser: What colour is the plate?','yellow'],['User: I have named my puppy Orion.\nAssistant: Orion is a lovely name.\nUser: What is my puppy called?','orion'],['User: I placed the spare key behind the clock.\nAssistant: Understood.\nUser: Where did I put the spare key?','behind the clock'],['User: I am putting the blue notebook under the chair.\nAssistant: Okay.\nUser: Where is the blue notebook?','under the chair'],['User: I am putting the blue notebook on the shelf.\nAssistant: Okay.\nUser: Where is the blue notebook?','on the shelf'],['User: My coworker brought an umbrella today.\nAssistant: That is useful.\nUser: What is the coworker’s favourite song?','unknown|not know|not told|cannot|can.t'],['Explain one simple way to stay organised.',''],['Please answer in two sentences: how can I welcome a new classmate?','']];(P/'fresh-prompts-192.json').write_text(json.dumps(PROMPTS,indent=2)+'\n')
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def dj(r):return sha(json.dumps(r,sort_keys=True,ensure_ascii=False))
def partition(key):n=int(key[:8],16)%10;return 'dev' if n==0 else ('test' if n==1 else 'train')
def ex(prefix,ans):
 if len((prefix+' '+ans.strip()).encode())>(T+1)*max(len(q) for q in pieces):return None
 a=encode(prefix)
 if len(a)>=T:return None
 ids=encode(prefix+' '+ans.strip())+[2]
 if len(ids)>T+1 or ids[:len(a)]!=a or len(ids)<len(a)+2:return None
 n=len(ids)-1;m=np.array([0]*(len(a)-1)+[1]*(len(ids)-len(a)),np.float32);return np.array(ids[:-1],np.int64),np.array(ids[1:],np.int64),m
# Exact source pins and disjoint previously seen documents. The previous train/test rows themselves never re-enter new sets.
pins=json.loads((P/'fresh-data-pins.json').read_text());assert pins and not any('error' in x for x in pins)
old_e={dj(r['row']['messages']) for f in E.glob('*.json') if f.name.startswith(('train_sft-','test_sft-')) for r in json.loads(f.read_bytes())['rows']};old_d={sha(r['row']['instruction'].strip().lower()) for f in Q.glob('dolly-*.json') for r in json.loads(f.read_bytes())['rows']}
sets={a:{b:[] for b in ('multi','direct','single')} for a in ('train','dev','test')};seen=set();skip=collections.Counter();docs={a:set() for a in sets}
for pin in pins:
 f=P/pin['file'];b=f.read_bytes();assert hashlib.sha256(b).hexdigest()==pin['sha256'];rows=json.loads(b)['rows'];assert len(rows)==pin['n']
 for item in rows:
  r=item['row']
  if 'messages' in r:
   msg=r['messages'];key=dj(msg);kind='every';
   if key in old_e or key in seen:skip['duplicate_every']+=1;continue
   seen.add(key);sp='test' if f.name.startswith('fresh-every-test') else partition(key);docs[sp].add(key)
   for j in range(1,len(msg)):
    if msg[j]['role']!='assistant' or msg[j-1]['role']!='user':continue
    hist=msg[max(0,j-3):j];prefix='\n'.join(('User' if t['role']=='user' else 'Assistant')+': '+t['content'].strip() for t in hist)+'\nAssistant:';a=ex(prefix,msg[j]['content']);tag='multi' if len(hist)>1 else 'single'
    if a is not None:sets[sp][tag].append((a,key))
    else:skip[tag+'_length_or_boundary']+=1
  else:
   u=r['instruction'].strip();v=r['response'].strip();ctx=r['context'].strip();cat=r['category'];key=sha(u.lower());
   if key in old_d or key in seen:skip['duplicate_dolly']+=1;continue
   seen.add(key);sp=partition(key);docs[sp].add(key)
   if cat not in ('open_qa','closed_qa','general_qa','information_extraction','classification'):continue
   # Direct-answer training preserves exact public response. Context only if actually provided.
   prefix=('Context: '+ctx+'\n' if ctx else '')+'User: '+u+'\nAssistant:';a=ex(prefix,v)
   if a is not None:sets[sp]['direct'].append((a,key))
   else:skip['direct_length_or_boundary']+=1
assert not (docs['train']&docs['dev'] or docs['train']&docs['test'] or docs['dev']&docs['test'])
for a in sets:
 for b in ('multi','direct'):assert len(sets[a][b])>=10,(a,b,len(sets[a][b]))
manifest={'pins':pins,'disjoint_document_sha256':{a:sha('\n'.join(sorted(v))) for a,v in docs.items()},'split_doc_counts':{a:len(v) for a,v in docs.items()},'counts':{a:{b:dict(examples=len(v),positions=int(sum(x[0][2].sum() for x in v)),doc_count=len({x[1] for x in v}),max_tokens=max((len(x[0][0]) for x in v),default=0)) for b,v in d.items()} for a,d in sets.items()},'skip':dict(skip),'prompt_sha256':hashlib.sha256((P/'fresh-prompts-192.json').read_bytes()).hexdigest(),'selection':'balanced mean of direct and multi dev unweighted answer NLL; no test selection; first 8 answer targets double training weight, all actual assistant text/EOS included','scope':'context192 true native model all float weights, one CPU; packed int8 KV separate qualified reference; no external memory or context answer insertion'}
(P/'manifest192.json').write_text(json.dumps(manifest,indent=2)+'\n');print('DATA',json.dumps(manifest['counts']),flush=True)
def batch(examples,weighted=False):
 K=max(len(x[0][0]) for x in examples);bs=len(examples);ids=np.full((bs,K),2,np.int64);y=np.full((bs,K),2,np.int64);m=np.zeros((bs,K),np.float32)
 for i,(x,k) in enumerate(examples):n=len(x[0]);ids[i,:n]=x[0];y[i,:n]=x[1];m[i,:n]=x[2];
 if weighted:
  for i in range(bs):ix=np.flatnonzero(m[i]);m[i,ix[:8]]*=2
 return ids,y,m
def evaltag(P,sp,tag):
 exs=sets[sp][tag];n=ls=ac=0
 # Sorted by length reduces pad cost; full held-out exact set evaluated.
 exs=sorted(exs,key=lambda x:len(x[0][0]))
 for i in range(0,len(exs),4):
  ids,y,m=batch(exs[i:i+4]);l,a=lossgrad(P,ids,y,m,False);nn=float(m.sum());n+=nn;ls+=l*nn;ac+=a*nn
 return {'n':int(n),'nll':ls/n,'accuracy':ac/n}
def dev(P):return {a:evaltag(P,'dev',a) for a in ('direct','multi')}
def objective(d):return (d['direct']['nll']+d['multi']['nll'])/2
D0=dev(w);best=objective(D0);selection={k:v.copy() for k,v in w.items()};selected=0;curves=[];print('BASE',D0,flush=True)
rng=np.random.default_rng(SEED);m={k:np.zeros_like(a) for k,a in w.items()};v={k:np.zeros_like(a) for k,a in w.items()};t0=time.monotonic();targets=0;no_improve=0
for step in range(1,401):
 exs=[]
 for tag,n in (('multi',2),('direct',2)):
  a=sets['train'][tag];exs.extend(a[int(i)] for i in rng.integers(len(a),size=n))
 ids,y,mask=batch(exs,True);targets+=sum(int(x[0][2].sum()) for x in exs);l,a,g=lossgrad(w,ids,y,mask);norm=math.sqrt(sum(float((x*x).sum()) for x in g.values()));scale=min(1.,1/max(norm,1e-12));lr=.00015
 for k,q in w.items():d=g[k]*scale;m[k]*=.9;m[k]+=.1*d;v[k]*=.999;v[k]+=.001*d*d;q-=lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
 if step%50==0:
  d=dev(w);o=objective(d);curves.append(dict(step=step,targets=targets,dev=d,objective=o));print('STEP',curves[-1],flush=True)
  if o<best:best=o;selection={k:q.copy() for k,q in w.items()};selected=step;no_improve=0;(P/'selected192.bin').write_bytes(raw[:28]+b''.join(q.astype('<f4').tobytes() for q in selection.values())+rope_tail.astype('<f4').tobytes())
  else:no_improve+=1
  if no_improve>=4 or time.monotonic()-t0>360:break
if not (P/'selected192.bin').exists():(P/'selected192.bin').write_bytes(raw)
# Actual greedy generation, no ground-truth prefixes inserted except user-provided conversation. Also fixed sampling seed.
def gen(W,prompt,seed=None):
 prefix=(prompt if prompt.startswith('User:') else 'User: '+prompt)+'\nAssistant:';ids=encode(prefix);out=[];r=np.random.default_rng(seed) if seed is not None else None
 if len(ids)>=T:return '[context limit]'
 for j in range(min(32,T-len(ids))):
  z=forward(W,np.array([ids]),False)[0][0,-1];
  if r is None:t=int(z.argmax())
  else:
   top=np.argpartition(z,-6)[-6:];a=(z[top]-z[top].max())/.7;p=np.exp(a);p/=p.sum();t=int(r.choice(top,p=p))
  ids.append(t)
  if t==2:break
  out.append(t)
 try:return decode(out)
 except UnicodeDecodeError:return '[invalid UTF8 output]'
def hit(a,b):return bool(re.search(r'\b(?:'+b+r')\b',a,re.I)) if b else None
samples=[]
for p,pat in PROMPTS:
 a=gen(base,p);b=gen(selection,p);sa=gen(base,p,SEED);sb=gen(selection,p,SEED);row={'prompt':p,'expected_pattern_for_diagnostic_only':pat,'baseline_greedy':a,'candidate_greedy':b,'baseline_seeded':sa,'candidate_seeded':sb,'greedy_match_baseline':hit(a,pat),'greedy_match_candidate':hit(b,pat),'seeded_match_baseline':hit(sa,pat),'seeded_match_candidate':hit(sb,pat)};samples.append(row);print('SAMPLE',row,flush=True)
res={'steps':step,'selected_step':selected,'targets':targets,'elapsed_s':time.monotonic()-t0,'base_dev':D0,'curves':curves,'base_test':{a:evaltag(base,'test',a) for a in ('multi','direct')},'candidate_test':{a:evaltag(selection,'test',a) for a in ('multi','direct')},'samples':samples,'scope':'actual full weight CPU, context192, no external retrieval or scripted answer; test unchanged, reference patterns not semantic proof','checkpoint_sha256':hashlib.sha256((P/'selected192.bin').read_bytes()).hexdigest()};(P/'receipt192.json').write_text(json.dumps(res,indent=2)+'\n');print('RESULT',res,flush=True)
