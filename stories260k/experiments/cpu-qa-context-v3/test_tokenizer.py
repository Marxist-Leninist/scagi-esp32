import ctypes as C,pathlib,struct,re,numpy as np,json,time,hashlib
P=pathlib.Path(__file__).resolve().parent; raw=(P/'tok512.bin').read_bytes();assert hashlib.sha256(raw).hexdigest()=='037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312'
class Tok(C.Structure):_fields_=[('piece',C.c_void_p*512),('len',C.c_uint16*512),('score',C.c_float*512),('space',C.c_uint16),('index',C.c_uint16*1024),('ready',C.c_uint32)]
lib=C.CDLL(str(P/'libbounded_tokenizer.so'));sz=C.c_size_t;ptr=C.c_void_p;lib.st_init.argtypes=[C.POINTER(Tok),ptr,sz];lib.st_encode.argtypes=[C.POINTER(Tok),ptr,sz,ptr,sz,C.POINTER(sz)];lib.st_decode.argtypes=[C.POINTER(Tok),ptr,sz,ptr,sz,C.POINTER(sz)]
buf=C.create_string_buffer(raw);t=Tok();assert lib.st_init(C.byref(t),buf,len(raw))==0
pieces=[];scores=[];pos=4
for i in range(512):
 s,n=struct.unpack_from('<fi',raw,pos);pos+=8;pieces.append(raw[pos:pos+n]);scores.append(s);pos+=n
lookup={q:i for i,q in enumerate(pieces)}
def ref(s):
 ids=[1]+([lookup[b' ']] if s else [])
 for c in s:
  b=c.encode();ids.extend([lookup[b]] if b in lookup else [x+3 for x in b])
 while True:
  best=-1e10;at=-1;tok=-1
  for i in range(len(ids)-1):
   x=lookup.get(pieces[ids[i]]+pieces[ids[i+1]])
   if x is not None and scores[x]>best:best=scores[x];at=i;tok=x
  if at<0:return ids
  ids[at:at+2]=[tok]
r=np.random.default_rng(20261225);samples=['','a'*600,'Hello 世界 🌍 café! '*30,' leading  spaces\nline\tend','NUL\x00 embedded'];samples.extend(''.join(r.choice(list('abcABC 012!é?世界🌍'),int(r.integers(0,130)))) for _ in range(150));times=[]
for s in samples:
 b=s.encode();x=C.create_string_buffer(b);n=sz();arr=(C.c_uint16*(len(b)+2))(*([65535]*(len(b)+2)));start=time.perf_counter();rc=lib.st_encode(C.byref(t),x,len(b),arr,len(arr),C.byref(n));times.append(time.perf_counter()-start);assert rc==0 and list(arr[:n.value])==ref(s),(repr(s),rc,n.value)
 y=C.create_string_buffer(len(b)+1);m=sz();assert lib.st_decode(C.byref(t),arr,n.value,y,len(b),C.byref(m))==0 and y.raw[:m.value]==b
 sentinel=(C.c_uint16*2)(12345,54321);assert lib.st_encode(C.byref(t),x,len(b),sentinel,0,C.byref(n))==-2 and list(sentinel)==[12345,54321]
 if b:
  yy=C.create_string_buffer(b'ZZZZ');assert lib.st_decode(C.byref(t),arr,len(ref(s)),yy,0,C.byref(m))==-2 and yy.raw[:4]==b'ZZZZ'
# Invalid UTF-8 and malformed token tables/IDs reject without output writes.
for b in [b'\xc0\x80',b'\xf4\x90\x80\x80',b'\xed\xa0\x80',b'\xe2\x82', b'\x80']:
 arr=(C.c_uint16*16)(*([12345]*16));n=sz();assert lib.st_encode(C.byref(t),C.create_string_buffer(b),len(b),arr,16,C.byref(n))==-4 and all(x==12345 for x in arr)
for i in [0,3,4,100,len(raw)-1]:
 invalid=Tok();assert lib.st_init(C.byref(invalid),buf,i)!=0 and invalid.ready==0; n=sz();assert lib.st_encode(C.byref(invalid),None,0,None,0,C.byref(n))==-1
for ids in ([512],[1,2,3],[1,1,3]):
 arr=(C.c_uint16*len(ids))(*ids);n=sz();assert lib.st_decode(C.byref(t),arr,len(ids),None,0,C.byref(n))<0
res={'actual_native_cases':len(samples),'exact_token_ids_and_bytes':len(samples),'capacity_no_partial_controls':len(samples)*2-1,'invalid_utf8_controls':5,'malformed_tables':5,'invalid_id_or_special_order_controls':3,'max_input_utf8_bytes':max(len(s.encode()) for s in samples),'native_state_bytes':C.sizeof(Tok),'host_median_encode_ms':float(np.median(times)*1000),'host_max_encode_ms':max(times)*1000,'scope':'portable C host only, no board timing or Rattle proof; explicit capacity rejection and lossless full tokenization, even if model context intentionally capped'};(P/'tokenizer-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
