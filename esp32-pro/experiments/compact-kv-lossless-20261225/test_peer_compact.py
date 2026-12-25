import ctypes as C,pathlib,hashlib,json,numpy as np,time,re,struct,collections
P=pathlib.Path(__file__).resolve().parent;V=4096;lib=C.CDLL(str(P/'libpeercompact.so'));sz=C.c_size_t;ptr=C.c_void_p;u16=C.c_uint16;ip=C.POINTER(C.c_float)
for n in ['peer_model_bytes','peer_tok_struct_bytes']:
 f=getattr(lib,n);f.restype=sz
lib.peer_load.argtypes=[ptr,sz];lib.peer_load.restype=ptr;lib.peer_free.argtypes=[ptr];lib.peer_dense_kv_bytes.argtypes=[ptr];lib.peer_dense_kv_bytes.restype=sz
lib.peer_stock_step.argtypes=[ptr,u16,u16,ptr,ptr,ptr]
lib.peer_state_new.argtypes=[ptr,sz,C.c_uint];lib.peer_state_new.restype=ptr;lib.peer_state_free.argtypes=[ptr];lib.peer_state_bytes.argtypes=[ptr];lib.peer_state_bytes.restype=sz;lib.peer_cache_bytes.argtypes=[ptr];lib.peer_cache_bytes.restype=sz;lib.peer_pos.argtypes=[ptr];lib.peer_pos.restype=sz;lib.peer_reset.argtypes=[ptr];lib.peer_compact_step.argtypes=[ptr,u16];lib.peer_compact_step.restype=ip
lib.peer_tok_checked_init.argtypes=[ptr,ptr,sz];lib.peer_tok_encode_checked.argtypes=[ptr,ptr,sz,ptr,sz,C.POINTER(sz)];lib.peer_tok_decode_checked.argtypes=[ptr,ptr,sz,ptr,sz,C.POINTER(sz)];lib.scagi_tok_init.argtypes=[ptr,ptr,sz];lib.scagi_tok_encode.argtypes=[ptr,ptr,sz,ptr,sz];lib.scagi_tok_encode.restype=sz
pins={r['file']:r for r in json.loads((P/'weights-receipt.json').read_text())}
def verified(n):b=(P/n).read_bytes();assert len(b)==pins[n]['size'] and hashlib.sha256(b).hexdigest()==pins[n]['sha256'];return b
raw=verified('tok_r50k_4096.bin');buf=C.create_string_buffer(raw);tok=C.create_string_buffer(lib.peer_tok_struct_bytes());stocktok=C.create_string_buffer(lib.peer_tok_struct_bytes());assert lib.peer_tok_checked_init(tok,buf,len(raw))==0 and lib.scagi_tok_init(stocktok,buf,len(raw))==0
def encode(b):
 if isinstance(b,str):b=b.encode('utf8')
 out=(u16*max(1,len(b)))();used=sz();assert lib.peer_tok_encode_checked(tok,C.create_string_buffer(b),len(b),out,len(b),C.byref(used))==0;return list(out[:used.value])
def decode(ids):
 a=(u16*len(ids))(*ids);n=sz();rc=lib.peer_tok_decode_checked(tok,a,len(ids),None,0,C.byref(n));assert rc in (-2,0);y=C.create_string_buffer(n.value+1);assert lib.peer_tok_decode_checked(tok,a,len(ids),y,n.value,C.byref(n))==0;return y.raw[:n.value]
r=np.random.default_rng(20261225);samples=[b'',b'a'*200,b'a'*1000,b'hello world! '*90,'世界 🌍 café! '.encode()*75,b'a\x00b',bytes(range(256))];samples.extend(''.join(r.choice(list('abc ABC 012!é?世界🌍\n\t'),int(r.integers(0,160)))).encode() for _ in range(150));short_parity=0
for b in samples:
 ids=encode(b);assert decode(ids)==b,(b[:40],ids[:10]);a=(u16*2)(1234,5678);n=sz();
 if b:assert lib.peer_tok_encode_checked(tok,C.create_string_buffer(b),len(b),a,0,C.byref(n))==-2 and list(a)==[1234,5678]
 if b:
  out=C.create_string_buffer(b'ZZZZ');ii=(u16*len(ids))(*ids);assert lib.peer_tok_decode_checked(tok,ii,len(ids),out,0,C.byref(n))==-2 and out.raw[:4]==b'ZZZZ'
 if 0<len(b)<=128:
  out=(u16*len(b))();n=lib.scagi_tok_encode(stocktok,C.create_string_buffer(b),len(b),out,len(b));assert list(out[:n])==ids;short_parity+=1
for n in [0,10,272,1000,len(raw)-1]:assert lib.peer_tok_checked_init(C.create_string_buffer(lib.peer_tok_struct_bytes()),buf,n)!=0
# EOS id188 is real raw NUL. Checked decode includes it; generation may explicitly stop separately.
assert encode(b'\0')==[188] and decode([188])==b'\0'
print('TOKENIZER',len(samples),short_parity,flush=True)
# Frozen actual public story inputs selected by row order before any model outputs. Use same 8 full contexts.
rb=(P/'stories-fresh-1000.json').read_bytes();assert hashlib.sha256(rb).hexdigest()=='0c471f9b452727e426ff59df3fcca32dd72b1535bb717829f4429a0b61ae2e6b';rows=json.loads(rb)['rows'];cases=[]
for row in rows:
 ids=encode(row['row']['text']);
 if len(ids)>=129:cases.append(ids[:129])
 if len(cases)==8:break
assert len(cases)==8
# New task-authored prompts, never in previous 260K blind lists. Fixed patterns only diagnostic, no selection.
PROMPTS=[['Which planet is famous for its rings?','saturn'],['How many fingers are on a typical human hand?','five|5'],['What animal is known for black and white stripes?','zebra'],['What is 8 minus 3?','5|five'],['What is the capital of Spain?','madrid'],['What do we call the person who flies a plane?','pilot'],['What does a thermometer measure?','temperature'],['What is the opposite of empty?','full'],['The blue suitcase belongs to Neel. Who owns it?','neel'],['A jar holds a silver spoon and a golden coin. What colour is the spoon?','silver'],['No one told you the WiFi password. What is it?','not know|don.t know|unknown|cannot|can.t'],['User: I named my dog Taz.\nAssistant: What a nice name.\nUser: What is my dog called?','taz'],['User: The spare phone is in the top drawer.\nAssistant: Okay.\nUser: Where is the spare phone?','top drawer'],['User: I moved the spare phone to the kitchen shelf.\nAssistant: Okay.\nUser: Where is the spare phone?','kitchen shelf'],['User: The parcel arrived this morning.\nAssistant: Great.\nUser: How much does it weigh?','unknown|not know|not told|cannot|can.t'],['Tell me a kind way to introduce myself.','']]
(P/'fresh-peer-prompts.json').write_text(json.dumps(PROMPTS,indent=2)+'\n')
report={'scope':'exact privately validated user-owned derivative weights; code-only public candidate; no model redistribution, no Rattle theorem or board benchmark','tokenizer':{'lossless_native_roundtrips':len(samples),'matching_stock_short_cases':short_parity,'capacity_sentinel_controls':2*(len(samples)-1),'malformed_tables':5,'raw_NUL_EOS_control':True,'max_input_bytes':max(len(b) for b in samples),'tokenizer_state_x86_bytes':lib.peer_tok_struct_bytes(),'merge_index_readonly_bytes':7680,'scope':'preserves original ASCII chunk segmentation and exact peer merge table; lossless arbitrary bytes; not proof of full Unicode tiktoken regex equivalence'},'data_sha256':hashlib.sha256(rb).hexdigest(),'data_revision':'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64','data_offset':1000,'prompt_sha256':hashlib.sha256((P/'fresh-peer-prompts.json').read_bytes()).hexdigest(),'models':{}}
def ptrarr(p):assert bool(p);return np.ctypeslib.as_array(p,shape=(V,)).copy()
def rank(z,y):q=z-z.max();return float(np.log(np.exp(q).sum())-q[y]),int(z.argmax()==y)
for name in ('scagi_ts2m_q4.bin','scagi_ts7m_q3.bin'):
 data=verified(name);modelbuf=C.create_string_buffer(data);p=lib.peer_load(modelbuf,len(data));assert p;is7='7m' in name;cap=64 if is7 else 128;ctx=128
 n=lib.peer_dense_kv_bytes(p)//8;k=np.zeros(n,np.float32);v=np.zeros(n,np.float32);out=np.empty(V,np.float32)
 st={b:lib.peer_state_new(p,ctx,b) for b in (4,8)};assert all(st.values());limits={}
 for b in (4,8):
  small=lib.peer_state_new(p,cap,b);assert small;limits[str(b)]={'state128_bytes':lib.peer_state_bytes(st[b]),'cache128_bytes':lib.peer_cache_bytes(st[b]),'state_configured_context_bytes':lib.peer_state_bytes(small),'cache_configured_context_bytes':lib.peer_cache_bytes(small)};lib.peer_state_free(small)
 stats={b:{'loss':0.,'correct':0,'agree':0,'mae':0.,'max_error':0.,'times':[]} for b in (0,4,8)}
 total=0
 for ids in cases:
  k.fill(0);v.fill(0)
  for z in st.values():lib.peer_reset(z)
  for i,(tokid,y) in enumerate(zip(ids,ids[1:])):
   t=time.perf_counter();assert lib.peer_stock_step(p,tokid,i,k.ctypes.data,v.ctypes.data,out.ctypes.data)==0;stats[0]['times'].append(time.perf_counter()-t);l,c=rank(out,y);stats[0]['loss']+=l;stats[0]['correct']+=c;total+=1
   for b,z in st.items():
    t=time.perf_counter();a=ptrarr(lib.peer_compact_step(z,tokid));stats[b]['times'].append(time.perf_counter()-t);l,c=rank(a,y);d=np.abs(a-out);stats[b]['loss']+=l;stats[b]['correct']+=c;stats[b]['agree']+=int(a.argmax()==out.argmax());stats[b]['mae']+=float(d.sum());stats[b]['max_error']=max(stats[b]['max_error'],float(d.max()))
  for b,z in st.items():assert lib.peer_pos(z)==ctx and not lib.peer_compact_step(z,0);lib.peer_reset(z);assert lib.peer_pos(z)==0 and not lib.peer_compact_step(z,4096) and lib.peer_pos(z)==0
  print('case',name,total,flush=True)
 mm={};
 for b,q in stats.items():mm[str(b)]={'nll':q['loss']/total,'accuracy':q['correct']/total,'argmax_agreement':q['agree']/total if b else 1.,'logit_mae':q['mae']/(total*V),'max_error':q['max_error'],'host_p50_ms':float(np.median(q['times'])*1000),'host_p95_ms':float(np.quantile(q['times'],.95)*1000)}
 def gen(prompt,b):
  text=(prompt if prompt.startswith('User:') else 'User: '+prompt)+'\nAssistant:';ids=encode(text);outids=[];z=st.get(b);k.fill(0);v.fill(0)
  if z:lib.peer_reset(z)
  if len(ids)>=ctx:return '[context limit]'
  for i,t in enumerate(ids):
   if b:a=ptrarr(lib.peer_compact_step(z,t))
   else:assert lib.peer_stock_step(p,t,i,k.ctypes.data,v.ctypes.data,out.ctypes.data)==0;a=out
  for i in range(min(24,ctx-len(ids))):
   t=int(a.argmax());
   if t==188:break
   outids.append(t);pos=len(ids)+i
   if b:a=ptrarr(lib.peer_compact_step(z,t))
   else:assert lib.peer_stock_step(p,t,pos,k.ctypes.data,v.ctypes.data,out.ctypes.data)==0;a=out
  return decode(outids).decode('utf8',errors='replace')
 checks=[]
 for prompt,pattern in PROMPTS:
  samples={str(b):gen(prompt,b) for b in (0,4,8)};checks.append({'prompt':prompt,'expected_pattern':pattern,'outputs':samples,'matches':{b:bool(re.search(r'\b(?:'+pattern+r')\b',s,re.I)) if pattern else None for b,s in samples.items()}});print('PROMPT',name,checks[-1],flush=True)
 report['models'][name]={'source_sha256':pins[name]['sha256'],'actual_context':ctx,'device_candidate_context':cap,'dense_cache_bytes':lib.peer_dense_kv_bytes(p),'model_struct_bytes':lib.peer_model_bytes(),'actual_state_and_cache':limits,'tokens':total,'logits':total*V,'metrics':mm,'checks':checks,'reset_limit_controls':len(cases)*len(st)*3}
 for z in st.values():lib.peer_state_free(z)
 lib.peer_free(p);(P/'compact-peer-receipt.json').write_text(json.dumps(report,indent=2)+'\n');print('RESULT',name,mm,limits,flush=True)
