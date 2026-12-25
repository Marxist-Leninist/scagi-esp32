import ctypes as C,pathlib,numpy as np,subprocess,json,hashlib
import argparse
P=argparse.ArgumentParser();P.add_argument('--root',type=pathlib.Path,required=True);P.add_argument('--run',type=pathlib.Path,required=True);a=P.parse_args();R=a.root;d=a.run
def load(path):
 f=C.CDLL(str(path));f.stories_new.restype=C.c_void_p;f.stories_reset.argtypes=[C.c_void_p];f.stories_free.argtypes=[C.c_void_p];f.stories_step.argtypes=[C.c_void_p,C.c_int];f.stories_step.restype=C.POINTER(C.c_float);return f
base=load(R/'data/pretrained/stories-int8.so');candidate=load(d/'portable/stories-int8.so')
z=np.load(R/'data/stories260k/test_native_ids.npy');off=np.load(R/'data/stories260k/test_native_offsets.npy')
story=[(z[off[j]:off[j+1]][:64].astype(int),z[off[j]+1:off[j+1]][:63].astype(int)) for j in range(32)]
# same shifted windows as full GPU, use 64 targets not 63 where available.
story=[]
for j in range(32):
 ids=z[off[j]:off[j+1]][:65].astype(int);story.append((ids[:-1],ids[1:],np.ones(len(ids)-1,bool)))
chat=np.load(R/'data/gpu-bundle/gpu_everyday_turns.npz',allow_pickle=False)
chatrows=[(chat['test_x'][j].astype(int),chat['test_y'][j].astype(int),chat['test_m'][j].astype(bool)) for j in range(32)]
check=R/'data/pretrained/upstream/check_logits';selected=d/'run/selected.bin'
out={}
for label,rows in [('story',story),('chat',chatrows)]:
 n=0;loss=[0.,0.,0.];acc=[0,0,0];err=0;cnt=0;arg=0
 for x,y,mask in rows:
  arrays=[]
  for f in (base,candidate):
   s=f.stories_new();assert s;v=[]
   for t in x:v.append(np.ctypeslib.as_array(f.stories_step(s,int(t)),shape=(512,)).copy())
   f.stories_free(s);arrays.append(np.stack(v)[mask])
  ref=np.array([[float(v) for v in line.split()] for line in subprocess.check_output([str(check),str(selected),*map(str,x)],text=True).splitlines()])[mask]
  arrays.append(ref);y=y[mask];n+=len(y);err+=float(abs(arrays[1]-ref).sum());cnt+=ref.size;arg+=int((arrays[1].argmax(1)==ref.argmax(1)).sum())
  for i,v in enumerate(arrays):
   assert np.isfinite(v).all();u=v-v.max(1,keepdims=True);loss[i]+=float(np.log(np.exp(u).sum(1)).sum()-u[np.arange(len(y)),y].sum());acc[i]+=int((v.argmax(1)==y).sum())
 out[label]={'positions':n,'base_int8':{'nll':loss[0]/n,'accuracy':acc[0]/n},'candidate_int8':{'nll':loss[1]/n,'accuracy':acc[1]/n},'candidate_fp32':{'nll':loss[2]/n,'accuracy':acc[2]/n},'candidate_quant_logit_mae':err/cnt,'candidate_argmax_equal':arg}
(d/'portable'/'quant_results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
