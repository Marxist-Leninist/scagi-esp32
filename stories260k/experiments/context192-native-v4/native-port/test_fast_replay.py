import pathlib,ctypes as C,numpy as np,json,time,hashlib
P=pathlib.Path(__file__).resolve().parent;Q=P.parent.parent/"cpu-qa-context-v3";s=(Q/'train_full.py').read_text();e={'__file__':str(Q/'train_full.py')};exec(s.split('# Exact finite-difference')[0],e);encode=e['encode'];V=512;T=192
libs=[]
for name in ('libkvmodel-v1.so','libkvmodel.so'):
 l=C.CDLL(str(P/name));l.stories_new.restype=C.c_void_p;l.stories_free.argtypes=[C.c_void_p];l.stories_reset.argtypes=[C.c_void_p];l.stories_step.argtypes=[C.c_void_p,C.c_int];l.stories_step.restype=C.POINTER(C.c_float);l.stories_state_bytes.restype=C.c_size_t;libs.append(l)
rows=json.loads((Q/'stories_val_500.json').read_bytes())['rows'];cases=[encode(r['row']['text'])[:T+1] for r in rows[:16]];cases=[x for x in cases if len(x)==T+1];assert cases
zs=[];times=[];states=[]
for l in libs:
 st=[];lat=[];p=l.stories_new();assert p;states.append(l.stories_state_bytes());
 for ids in cases:
  l.stories_reset(p);z=[]
  for t in ids[:-1]:
   now=time.perf_counter();q=l.stories_step(p,int(t));lat.append(time.perf_counter()-now);assert bool(q);z.append(np.ctypeslib.as_array(q,shape=(V,)).copy())
  assert not l.stories_step(p,1);l.stories_reset(p);q=l.stories_step(p,int(ids[0]));assert bool(q) and np.array_equal(np.ctypeslib.as_array(q,shape=(V,)),z[0]);st.append(np.array(z))
 l.stories_free(p);zs.append(np.concatenate(st));times.append(lat)
y=np.concatenate([np.array(ids[1:]) for ids in cases]);a,b=zs;diff=np.abs(a-b);acc=[];loss=[]
for z in zs:
 acc.append(float(np.mean(z.argmax(1)==y)));z=z-z.max(1,keepdims=True);loss.append(float(np.mean(np.log(np.exp(z).sum(1))-z[np.arange(len(y)),y])))
r={'scope':'actual full portable C int8-weight model with FP32 vs packed int8 internal K/V, same exact stock weight header and same 192-token input IDs, no board claim','contexts':len(cases),'tokens':len(y),'logits':int(diff.size),'argmax_agreement':float(np.mean(a.argmax(1)==b.argmax(1))),'mae':float(diff.mean()),'max_error':float(diff.max()),'nll':loss,'accuracy':acc,'actual_state_bytes':states,'tokenizer_native_state_x86_64':9224,'estimated_xtensa_tokenizer_state_32bit':7176,'input_buffers_750_utf8_bytes_plus_752_uint16_ids':2254,'model_state_plus_tokenizer_and_input_estimated_esp32_bytes':states[1]+7176+2254,'weight_flash_bytes':276192,'tokenizer_flash_bytes':6227,'host_p50_ms':[float(np.median(x)*1000) for x in times],'host_p95_ms':[float(np.quantile(x,.95)*1000) for x in times],'context_limit_and_reset_controls':len(cases)*len(libs)*2,'weights_header_sha256':hashlib.sha256((P/'stories_weights.h').read_bytes()).hexdigest()};(P/'fast-replay-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
