import hashlib, json, pathlib, time, random, re, os, resource, math
import torch, torch.nn.functional as F
from tokenizers import Tokenizer
from dusty_scratch import DustyLM
P=pathlib.Path(__file__).resolve().parent; torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(7103);random.seed(7103)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/'model.pt')=='c191fb3bfbde69c01a05b65d84f4b896eff3b2a11be67f5fe8ee566dfacceeed'
data=json.loads((P/'frozen-data.json').read_text());assert sha(P.parent/'tokenizer.json')==data['tokenizer_sha']
for s,h in data['prompt_sha'].items():assert sha(P/(s+'-prompts.json'))==h
tok=Tokenizer.from_file(str(P.parent/'tokenizer.json')).compile();assert tok.get_vocab_size()==4096
model=DustyLM(num_layers=8,vocab_size=4096,max_seq_len=256,embed_dim=256,num_heads=8,num_kv_heads=4,hidden_dim=1024,rms_eps=1e-4)
state=torch.load(P/'model.pt',map_location='cpu',weights_only=True)
assert all(torch.is_tensor(x) and x.dtype==torch.float32 and torch.isfinite(x).all() for x in state.values())
model.load_state_dict(state,strict=True);del state
params=sum(x.numel() for x in model.parameters());assert params==7868672,params
def guard():
 mem=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 if mem<3*1024**2 or rss>1400000:raise RuntimeError(('guard',mem,rss))
def batch(rows):
 L=max(len(r['prefix'])+len(r['target'])-1 for r in rows)
 x=torch.zeros((len(rows),L),dtype=torch.long); y=torch.full_like(x,-100)
 for i,r in enumerate(rows):
  a=r['prefix'];b=r['target'];z=a+b; x[i,:len(z)-1]=torch.tensor(z[:-1]);y[i,len(a)-1:len(z)-1]=torch.tensor(b)
 return x,y
@torch.no_grad()
def loss_eval(split):
 model.eval();out={}
 for k,rows in data['rows'][split].items():
  n=correct=0;loss=0
  for i in range(0,len(rows),4):
   x,y=batch(rows[i:i+4]);z=model(x);keep=y!=-100;loss+=float(F.cross_entropy(z[keep],y[keep],reduction='sum'));n+=int(keep.sum());correct+=int((z.argmax(-1)[keep]==y[keep]).sum())
  out[k]={'n':n,'nll':loss/n,'top1':correct/n}
 return out
def format_msg(msg):return ''.join('<|im_start|>'+r+'\n'+c+'<|im_end|>\n' for r,c in msg)+'<|im_start|>assistant\n'
@torch.no_grad()
def generate(split):
 model.eval();cases=json.loads((P/(split+'-prompts.json')).read_text());out=[]
 for a in cases:
  ids=tok.encode(format_msg(a['messages'])).ids;cache=model.empty_kv_cache();prev=torch.tensor([ids]);result=[]
  for t in range(min(24,256-len(ids))):
   z,cache=model(prev,kv_cache=cache);k=int(z[0,-1].argmax())
   if k in (0,2):break
   result.append(k);prev=torch.tensor([[k]])
  ans=tok.decode(result).strip();pattern=a['expected'];low=ans.casefold();hit=bool(re.search(pattern,low,re.I));abst='not know|' in pattern
  # Conservative diagnostic, not semantic proof. Exclude vacuous matches in repeated questions,
  # uncertainty and excessively long responses to short factual/context queries.
  if not abst and re.search(r"don't know|do not know|not sure|cannot tell",low):hit=False
  if len(ans)>120 or not ans or len(result)>20:hit=False
  out.append({**a,'completion':ans,'strict_diagnostic_match':hit,'generated_tokens':len(result)})
 return out
def metrics(split):return {'teacher_forced':loss_eval(split),'generated':generate(split)}
def score(r):return (sum(x['strict_diagnostic_match'] for x in r['generated']),-sum(x['nll'] for x in r['teacher_forced'].values())/3)
def save(step):
 path=P/f'weights-{step}.pt';tmp=path.with_suffix('.tmp');torch.save(model.state_dict(),tmp);os.replace(tmp,path);return {'file':path.name,'sha256':sha(path),'bytes':path.stat().st_size}
t0=time.monotonic();guard()
# Frozen baseline and DEV only. TEST sealed until selection.
base=metrics('dev');base_test=None
assert all(math.isfinite(x['nll']) for x in base['teacher_forced'].values())
print('BASE DEV',score(base),base,flush=True)
history=[{'step':0,'metrics':base}];best=score(base);best_step=0;best_asset={'file':'model.pt','sha256':sha(P/'model.pt'),'bytes':(P/'model.pt').stat().st_size};counts=0;targets=0; 
opt=torch.optim.AdamW(model.parameters(),lr=0.00025,weight_decay=.01)
for step in range(1,301):
 guard()
 if time.monotonic()-t0>650:
  print('TIME CAP',step,flush=True);break
 model.train();rows=[random.choice(data['rows']['train'][k]) for k in ('context','direct','multi')]
 x,y=batch(rows);keep=y!=-100;opt.zero_grad(set_to_none=True)
 z=model(x);loss=F.cross_entropy(z[keep],y[keep]);assert torch.isfinite(loss)
 loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();counts+=int((x!=0).sum());targets+=int(keep.sum())
 if step%25==0:print('TRAIN',step,'loss',float(loss),'target_tokens',targets,'elapsed',round(time.monotonic()-t0,2),'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
 if step in (75,150,225,300):
  r=metrics('dev');s=score(r);h={'step':step,'metrics':r}
  # Selection has no test exposure. Prefer stricter generation; use NLL solely to break ties.
  if s>best:best=s;best_step=step;best_asset=save(step);h['asset']=best_asset
  history.append(h);print('DEV',step,s,'best',best_step,flush=True)
  (P/'dev-progress.json').write_text(json.dumps({'history':history,'best_step':best_step,'selected':best_asset},indent=2)+'\n')
# Independent stock vs selected TEST, exactly once each after selection.
model.load_state_dict(torch.load(P/'model.pt',weights_only=True,map_location='cpu'),strict=True);base_test=metrics('test')
if best_step!=0:model.load_state_dict(torch.load(P/best_asset['file'],weights_only=True,map_location='cpu'),strict=True)
selected_test=metrics('test')
report={'scope':'actual complete pinned Dusty8M model, CPU full-weight SFT; three public archived sources, no external recall or hardware board; diagnostic generation is not semantic proof','params':params,'frozen_sha256':sha(P/'frozen-data.json'),'selected_step':best_step,'selected_asset':best_asset,'training_targets':targets,'training_input_nonzero':counts,'elapsed_s':time.monotonic()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'history':history,'base_test':base_test,'selected_test':selected_test}
(P/'base-training-receipt.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',best_step,'base TEST',score(base_test),'selected TEST',score(selected_test),flush=True)
