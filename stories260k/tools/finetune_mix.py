"""TinyStories260K bounded GPU fine-tuning with actual Rattle AdamW optimizer."""
import argparse,json,hashlib,pathlib,time,numpy as np,torch
import torch.nn.functional as F
from model import StoryModel,read_legacy
from rattle_adam import RattleAdam
P=argparse.ArgumentParser();P.add_argument('--chat',type=pathlib.Path,required=True);P.add_argument('--data',type=pathlib.Path,required=True);P.add_argument('--checkpoint',type=pathlib.Path,required=True);P.add_argument('--ptx',type=pathlib.Path,required=True);P.add_argument('--out',type=pathlib.Path,required=True);P.add_argument('--phases',type=int,default=4);P.add_argument('--batch',type=int,default=12);P.add_argument('--context',type=int,default=64);a=P.parse_args()
assert 1<=a.phases<=4 and 4<=a.batch<=16 and 32<=a.context<=96
assert a.context==64
torch.set_num_threads(1);torch.manual_seed(20261225);torch.cuda.manual_seed_all(20261225)
assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,5)
a.out.mkdir(parents=True,exist_ok=False)
w,freq=read_legacy(a.checkpoint);model=StoryModel(w).cuda();T=a.context;B=a.batch
optim=RattleAdam(model.parameters(),a.ptx);validation=optim.validate();print('RATTLE_ADAM_PARITY',json.dumps(validation),flush=True)
def load(split):
 s=a.data/f'{split}_native';return np.load(str(s)+'_ids.npy'),np.load(str(s)+'_offsets.npy')
z,off=load('train');sizes=np.maximum(0,np.diff(off)-T);cum=np.cumsum(sizes);rng=np.random.default_rng(20261225)
positions=rng.integers(0,cum[-1],size=(a.phases*160,B))
chat=np.load(a.chat,allow_pickle=False);chatpos=rng.integers(0,len(chat['train_x']),size=(a.phases*160,B))
def batch(pos):
 d=np.searchsorted(cum,pos,side='right');o=pos-np.where(d>0,cum[np.maximum(d-1,0)],0)+off[d]
 return torch.from_numpy(np.stack([z[x:x+T+1] for x in o]).astype(np.int64)).cuda()
def evalset(split):
 z,off=load(split);arr=[]
 for j in range(len(off)-1):
  d=z[off[j]:off[j+1]]
  if len(d)>=T+1:
   # One fixed non-overlapping prefix window per story; same window in all arms.
   arr.append(d[:T+1])
 return np.stack(arr).astype(np.int64)
dev=evalset('dev');test=evalset('test')
chat_hash=hashlib.sha256(a.chat.read_bytes()).hexdigest()
@torch.no_grad()
def evaluate(x):
 sumloss=correct=n=0
 for i in range(0,len(x),B):
  t=torch.from_numpy(x[i:i+B]).cuda();l=model(t[:,:-1]);y=t[:,1:]
  sumloss+=float(F.cross_entropy(l.reshape(-1,512),y.reshape(-1),reduction='sum'));correct+=int((l.argmax(-1)==y).sum());n+=y.numel()
 return {'n':n,'nll':sumloss/n,'accuracy':correct/n}
@torch.no_grad()
def evaluate_chat(split):
 x,y,mask=[chat[split+'_'+k] for k in ('x','y','m')];loss=correct=n=0
 for i in range(0,len(x),B):
  X=torch.from_numpy(x[i:i+B].astype(np.int64)).cuda();Y=torch.from_numpy(y[i:i+B].astype(np.int64)).cuda();M=torch.from_numpy(mask[i:i+B].astype(bool)).cuda()
  l=model(X)[M];t=Y[M];loss+=float(F.cross_entropy(l,t,reduction='sum'));correct+=int((l.argmax(-1)==t).sum());n+=t.numel()
 return {'n':n,'nll':loss/n,'accuracy':correct/n}
base_dev=evaluate(dev);base_test=evaluate(test);base_chat_dev=evaluate_chat('dev');base_chat_test=evaluate_chat('test');best=base_chat_dev['nll'];bestphase=0
story_targets=chat_targets=0
model.save_legacy(a.out/'selected.bin',freq)
print('BASE',json.dumps({'dev':base_dev,'test':base_test,'chat_dev':base_chat_dev,'chat_test':base_chat_test}),flush=True)
phases=[];t0=time.monotonic();optimizer_calls0=optim.calls
for phase in range(a.phases):
 optim.reset_phase()
 for s in range(160):
  model.zero_grad(set_to_none=True);j=phase*160+s
  if j%2==0:
   t=batch(positions[j]);l=model(t[:,:-1]);loss=F.cross_entropy(l.reshape(-1,512),t[:,1:].reshape(-1));story_targets+=B*T
  else:
   ix=chatpos[j];X=torch.from_numpy(chat['train_x'][ix].astype(np.int64)).cuda();Y=torch.from_numpy(chat['train_y'][ix].astype(np.int64)).cuda();M=torch.from_numpy(chat['train_m'][ix].astype(bool)).cuda()
   l=model(X)[M];target=Y[M];loss=F.cross_entropy(l,target);chat_targets+=target.numel()
  loss.backward()
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
  optim.step(.00025*(1-phase*.12))
  if (s+1)%40==0:print('progress',phase+1,s+1,float(loss),flush=True)
 score=evaluate(dev);cs=evaluate_chat('dev');phases.append({'phase':phase+1,'dev':score,'chat_dev':cs})
 snapshot=a.out/f'phase{phase+1}.bin';model.save_legacy(snapshot,freq)
 # Exact reload qualification of actual saved weights/forward logits.
 with torch.no_grad():
  probe=torch.tensor([[1,291,400,428,286,393,426]],device='cuda');expected=model(probe)
  ww,ff=read_legacy(snapshot);recovered=StoryModel(ww).cuda();assert torch.equal(expected,recovered(probe));del recovered
 if cs['nll']<best and score['nll']<=base_dev['nll']+.10:
  best=cs['nll'];bestphase=phase+1;model.save_legacy(a.out/'selected.bin',freq)
 print('PHASE',phase+1,json.dumps({'story_dev':score,'chat_dev':cs,'story_targets':story_targets,'chat_targets':chat_targets,'checkpoint_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest(),'reload_exact':True}),flush=True)
model.save_legacy(a.out/'last.bin',freq)
w,_=read_legacy(a.out/'selected.bin');model=StoryModel(w).cuda();fin_dev=evaluate(dev);fin_test=evaluate(test);fin_chat_dev=evaluate_chat('dev');fin_chat_test=evaluate_chat('test')
stats={'base_dev':base_dev,'base_test':base_test,'base_chat_dev':base_chat_dev,'base_chat_test':base_chat_test,'phases':phases,'selected_phase':bestphase,'selected_dev':fin_dev,'selected_test':fin_test,'selected_chat_dev':fin_chat_dev,'selected_chat_test':fin_chat_test,'optimizer':'Rattle-generated sm75 PTX actual AdamW; 160-step independent moment reset phases; torch graph/autograd','parity':validation,'train_steps':optim.steps,'rattle_kernel_launches':optim.calls-optimizer_calls0,'trained_target_tokens':story_targets+chat_targets,'story_targets':story_targets,'chat_targets':chat_targets,'chat_sha256':chat_hash,'selection_gate':'chat-dev minimum, story-dev <= baseline+0.10','batch':B,'context':T,'elapsed_s':time.monotonic()-t0,'cuda_max_memory_bytes':torch.cuda.max_memory_allocated(),'selected_sha256':hashlib.sha256((a.out/'selected.bin').read_bytes()).hexdigest(),'train_positions_sha256':hashlib.sha256(positions.astype('<i8').tobytes()).hexdigest(),'dev_windows_sha256':hashlib.sha256(dev.astype('<i8').tobytes()).hexdigest(),'test_windows_sha256':hashlib.sha256(test.astype('<i8').tobytes()).hexdigest()}
(a.out/'receipt.json').write_text(json.dumps(stats,indent=2)+'\n');print('FINAL',json.dumps(stats),flush=True)
