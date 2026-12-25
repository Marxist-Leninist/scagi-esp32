import pathlib,ctypes as C,numpy as np,time,json,hashlib
P=pathlib.Path(__file__).resolve().parent;s=(P/'train_full.py').read_text();env={'__file__':str(P/'train_full.py')};exec(s.split('# Exact finite-difference')[0],env);encode=env['encode'];w=env['base'];rms=env['rms'];rotary=env['rotary'];reference=env['forward'];D=64;T=192
lib=C.CDLL(str(P/'libkv8.so'));sz=C.c_size_t;ptr=C.c_void_p
class KV(C.Structure):_fields_=[('k',ptr),('v',ptr),('ks',ptr),('vs',ptr),('cap',sz)]
lib.kv8_values.argtypes=[sz];lib.kv8_values.restype=sz;lib.kv8_scales.argtypes=[sz];lib.kv8_scales.restype=sz;lib.kv8_store.argtypes=[C.POINTER(KV),sz,sz,ptr,ptr];lib.kv8_attend.argtypes=[C.POINTER(KV),sz,sz,ptr,ptr]
def cache():
 n=lib.kv8_values(T);m=lib.kv8_scales(T);k=np.zeros(n,np.int8);v=np.zeros(n,np.int8);ks=np.zeros(m,np.float32);vs=np.zeros(m,np.float32);return KV(k.ctypes.data,v.ctypes.data,ks.ctypes.data,vs.ctypes.data,T),(k,v,ks,vs)
def native(ids):
 K=len(ids);x=w['emb'][ids][None].copy();f=1/(10000**(np.arange(0,8,2,dtype=np.float32)/8));pos=np.arange(K,dtype=np.float32);c=np.cos(pos[:,None]*f)[None,:,None,:];s=np.sin(pos[:,None]*f)[None,:,None,:];kv,arr=cache();attn_s=0
 for l in range(5):
  a,_=rms(x,w['rmsa'][l]);q=rotary((a@w['q'][l].T).reshape(1,K,8,8),c,s)[0];k=rotary((a@w['k'][l].T).reshape(1,K,4,8),c,s)[0];v=(a@w['v'][l].T).reshape(1,K,4,8)[0];out=np.empty((K,8,8),np.float32);st=time.monotonic()
  for t in range(K):
   assert lib.kv8_store(C.byref(kv),l,t,k[t].ctypes.data,v[t].ctypes.data)==0
   assert lib.kv8_attend(C.byref(kv),l,t,q[t].ctypes.data,out[t].ctypes.data)==0
  attn_s+=time.monotonic()-st;x+=out.reshape(1,K,D)@w['o'][l].T;b,_=rms(x,w['rmsf'][l]);u=b@w['w1'][l].T;v=b@w['w3'][l].T;x+=((u/(1+np.exp(-u)))*v)@w['w2'][l].T
 h,_=rms(x,w['rms']);return h[0]@w['emb'].T,attn_s,sum(q.nbytes for q in arr)
# Frozen additional official TinyStories validation doc; source was prior known story validation but no test tuning.
rows=json.loads((P/'stories_val_500.json').read_bytes())['rows'];cases=[]
for row in rows[:16]:
 ids=encode(row['row']['text'])[:T+1]
 if len(ids)>=48:cases.append(ids)
assert cases;mae=mx=ag=total=0;loss0=loss1=0;t_native=0;nbytes=0
for ids in cases:
 x=np.array(ids[:-1]);y=np.array(ids[1:]);z0=reference(w,x[None],False)[0][0];z1,t,b=native(x);nbytes=b;t_native+=t;diff=np.abs(z0-z1);mae+=float(diff.sum());mx=max(mx,float(diff.max()));ag+=int((z0.argmax(1)==z1.argmax(1)).sum());total+=len(y)
 for z,i in [(z0,0),(z1,1)]:
  zz=z-z.max(-1,keepdims=True);nll=float((np.log(np.exp(zz).sum(1))-zz[np.arange(len(y)),y]).sum());
  if i==0:loss0+=nll
  else:loss1+=nll
# Bound and malformed tests, no native write on invalid arguments; verify true missing-prefix status.
kv,arr=cache();out=np.full(64,11.,np.float32);q=np.ones(64,np.float32);k=np.ones(32,np.float32);assert lib.kv8_attend(C.byref(kv),0,0,q.ctypes.data,out.ctypes.data)==-3 and np.all(out==11)
for l,p in ((5,0),(0,T),(100,T+1)):
 assert lib.kv8_store(C.byref(kv),l,p,k.ctypes.data,k.ctypes.data)==-1 and not any(np.any(a) for a in arr)
for val in [np.nan,np.inf,1e20]:
 k[0]=val;assert lib.kv8_store(C.byref(kv),0,0,k.ctypes.data,k.ctypes.data)==-2 and not any(np.any(a) for a in arr)
assert lib.kv8_values(0)==lib.kv8_values(513)==lib.kv8_scales(513)==0
# Subnormal activations cannot underflow scale to zero; bounded tiny values round to zero.
k[:]=np.nextafter(np.float32(0),np.float32(1));assert lib.kv8_store(C.byref(kv),0,0,k.ctypes.data,k.ctypes.data)==0
assert lib.kv8_attend(C.byref(kv),0,0,q.ctypes.data,out.ctypes.data)==0 and np.all(np.isfinite(out))
assert np.all(out==0)
res={'scope':'actual native C int8 KV storage and streaming causal online softmax in all five layers of actual pretrained GPU-selected Transformer; remaining graph NumPy, no Rattle theorem or ESP32 board claim','contexts':len(cases),'max_context':max(len(x)-1 for x in cases),'actual_tokens':total,'actual_logits':total*512,'argmax_agreement':ag/total,'logit_mae':mae/(total*512),'max_logit_error':mx,'fp32_nll':loss0/total,'native_int8_kv_nll':loss1/total,'actual_allocated_kv_bytes':nbytes,'fp32_kv_bytes':5*T*4*8*2*4,'native_attention_seconds':t_native,'malformed_controls':10,'subnormal_control':'pass','source_sha256':hashlib.sha256((P/'kv8.c').read_bytes()).hexdigest()};(P/'kv8-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
