import hashlib,json,pathlib,time,random,re,os,resource,math
import torch,torch.nn.functional as F
from tokenizers import Tokenizer
from dusty_scratch import DustyLM
P=pathlib.Path(__file__).resolve().parent;torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(7309);random.seed(7309)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
data=json.loads((P/'balanced-frozen-data.json').read_text());assert sha(P.parent/'tokenizer.json')==data['tokenizer_sha']
for s,h in data['prompt_sha'].items():assert sha(P/('balanced-'+s+'-prompts.json'))==h
old=json.loads((P/'base-training-receipt.json').read_text());stock=P/'model.pt';prior=P/old['selected_asset']['file']
assert sha(stock)=='c191fb3bfbde69c01a05b65d84f4b896eff3b2a11be67f5fe8ee566dfacceeed' and sha(prior)==old['selected_asset']['sha256']
tok=Tokenizer.from_file(str(P.parent/'tokenizer.json')).compile();model=DustyLM(8,4096,256,256,8,4,1024);assert sum(x.numel() for x in model.parameters())==7868672
def load(p):model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
def guard():
 mem=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 if mem<3*1024**2 or rss>1400000:raise RuntimeError(('guard',mem,rss))
def batch(rows):
 L=max(len(r['prefix'])+len(r['target'])-1 for r in rows); x=torch.zeros((len(rows),L),dtype=torch.long);y=torch.full_like(x,-100)
 for i,r in enumerate(rows):
  a=r['prefix'];b=r['target'];z=a+b;x[i,:len(z)-1]=torch.tensor(z[:-1]);y[i,len(a)-1:len(z)-1]=torch.tensor(b)
 return x,y
def fmt(msg):return ''.join('<|im_start|>'+r+'\n'+c+'<|im_end|>\n' for r,c in msg)+'<|im_start|>assistant\n'
def match(a,ans,out):
 low=ans.casefold().strip();pattern=a['expected'];unknown=a['kind']=='unknown'
 if not low:return False
 if unknown:return bool(re.fullmatch(r"(?:unknown|i (?:do not|don't) know(?: from the passage)?|not stated(?: in the passage)?)[.! ]*",low))
 if len(ans)>100 or len(out)>16:return False
 if re.search(r"don't know|do not know|not sure|unknown|cannot|is not",low):return False
 if len(out)>4 and len(set(out))*2<len(out):return False
 return bool(re.search(r'(?<!\w)(?:'+pattern+r')(?!\w)',low))
@torch.no_grad()
def gen(cases):
 model.eval();ret=[]
 for a in cases:
  ids=tok.encode(fmt(a['messages'])).ids;kv=model.empty_kv_cache();prev=torch.tensor([ids]);out=[]
  for t in range(min(20,256-len(ids))):
   z,kv=model(prev,kv_cache=kv);k=int(z[0,-1].argmax())
   if k in (0,2):break
   out.append(k);prev=torch.tensor([[k]])
  ans=tok.decode(out).strip();ret.append({**a,'completion':ans,'match':match(a,ans,out),'generated_tokens':len(out)})
 return ret
@torch.no_grad()
def metrics(split):
 model.eval();out={};actual={}
 for k,rows in data['rows'][split].items():
  n=correct=0;loss=0
  for i in range(0,len(rows),4):
   x,y=batch(rows[i:i+4]);z=model(x);keep=y!=-100;loss+=float(F.cross_entropy(z[keep],y[keep],reduction='sum'));n+=int(keep.sum());correct+=int((z.argmax(-1)[keep]==y[keep]).sum())
  if n:out[k]={'n':n,'nll':loss/n,'top1':correct/n,'docs':len(rows)}
  # Source context actual generation on a bounded predeclared prefix of each balanced category,
  # scoring against exact annotated visible answer or Unknown. No teacher-forced target at inference.
  if k in ('context','unknown'):
   ans=[]
   for r in rows[:12]:
    ids=r['prefix'];outids=[];kv=model.empty_kv_cache();prev=torch.tensor([ids])
    for t in range(min(20,256-len(ids))):
     z,kv=model(prev,kv_cache=kv);v=int(z[0,-1].argmax())
     if v in (0,2):break
     outids.append(v);prev=torch.tensor([[v]])
    pred=tok.decode(outids).strip();gold=tok.decode(r['target'][:-1]).strip()
    ans.append({'id':r['id'],'prediction':pred,'gold':gold,'exact':pred.casefold().strip(' .!?')==gold.casefold().strip(' .!?')})
   actual[k]=ans
 return {'teacher_forced':out,'generated':gen(json.loads((P/('balanced-'+split+'-prompts.json')).read_text())),'source_greedy':actual}
def score(r):
 # prevent all-abstain from winning; prioritize actual novel answerable/free generation
 a=sum(x['match'] for x in r['generated'] if x['kind']!='unknown')
 b=sum(x['exact'] for x in r['source_greedy']['context'])
 c=sum(x['match'] for x in r['generated'] if x['kind']=='unknown')+sum(x['exact'] for x in r['source_greedy']['unknown'])
 n=sum(v['nll'] for v in r['teacher_forced'].values())/len(r['teacher_forced'])
 return a,b,c,-n
def save(step):
 path=P/f'balanced-{step}.pt';tmp=path.with_suffix('.tmp');torch.save(model.state_dict(),tmp);os.replace(tmp,path);return {'file':path.name,'sha256':sha(path),'bytes':path.stat().st_size}
t0=time.monotonic();guard();load(stock);stockdev=metrics('dev');load(prior);priordev=metrics('dev')
# Resume prior if its DEV answerable/source quality is not worse; exact selection on DEV only.
if score(stockdev)>score(priordev):load(stock);base=stock;base_dev=stockdev
else:base=prior;base_dev=priordev
best=score(base_dev);best_asset={'file':base.name,'sha256':sha(base),'bytes':base.stat().st_size};best_step=0
print('BASES',score(stockdev),score(priordev),'chosen',base.name,flush=True)
history=[{'step':0,'metrics':base_dev}];opt=torch.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.01);targets=0;steps=0
for step in range(1,401):
 guard()
 if time.monotonic()-t0>800:print('TIME_CAP',step,flush=True);break
 model.train();rows=[random.choice(data['rows']['train'][k]) for k in ('context','unknown','direct','multi')]
 x,y=batch(rows);opt.zero_grad(set_to_none=True);z=model(x);flat=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='none');counts=(y!=-100).sum(-1)
 # One equal weight per actual example. No long unknown response domination.
 loss=(flat.sum(-1)/counts).mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();targets+=int(counts.sum());steps=step
 if step%25==0:print('TRAIN',step,'loss',float(loss),'targets',targets,'elapsed',round(time.monotonic()-t0,2),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
 if step in (100,200,300,400):
  r=metrics('dev');s=score(r);h={'step':step,'metrics':r}
  if s>best:best=s;best_step=step;best_asset=save(step);h['asset']=best_asset
  history.append(h);print('DEV',step,s,'best',best_step,flush=True)
  (P/'balanced-dev-progress.json').write_text(json.dumps({'stock_dev':stockdev,'prior_dev':priordev,'history':history,'best_step':best_step,'best_asset':best_asset},indent=2)+'\n')
# Test only after final selection. Both controls and selected frozen models.
results={}
for n,p in [('stock',stock),('prior',prior),('selected',P/best_asset['file'])]:
 load(p);results[n]=metrics('test')
r={'scope':'actual full Dusty8M pretrained state and balanced fresh public source QA/dialogue; exact source generation independent of labels at inference; no GPU/board claims','frozen_sha256':sha(P/'balanced-frozen-data.json'),'steps':steps,'targets':targets,'elapsed_s':time.monotonic()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'selected_step':best_step,'selected_asset':best_asset,'stock_dev':stockdev,'prior_dev':priordev,'history':history,'test':results}
(P/'balanced-training-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print('COMPLETE',best_step,{n:score(v) for n,v in results.items()},flush=True)
