import pathlib,ctypes as C,json,hashlib,numpy as np,time
P=pathlib.Path(__file__).resolve().parent
# Exact native setup and frozen tokenizer definition; stop before previous tokenizer test loop.
s=(P/'test_peer_compact.py').read_text();env={'__file__':str(P/'test_peer_compact.py')};exec(s.split('r=np.random.default_rng')[0],env)
lib=env['lib'];verified=env['verified'];encode=env['encode'];V=4096
raw=(P/'stories-fresh-1000.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='0c471f9b452727e426ff59df3fcca32dd72b1535bb717829f4429a0b61ae2e6b'
ids=None
for r in json.loads(raw)['rows']:
 a=encode(r['row']['text']);
 if len(a)>=65:ids=a[:64];break
assert ids is not None;buf=C.create_string_buffer(verified('scagi_ts7m_q3.bin'));model=lib.peer_load(buf,len(buf)-1);assert model
n=0;result={}
for b in (4,8):
 a=lib.peer_state_new(model,64,b);z=lib.peer_state_new(model,128,b);assert a and z
 for tok in ids:
  x=lib.peer_compact_step(a,tok);y=lib.peer_compact_step(z,tok);assert x and y;u=np.ctypeslib.as_array(x,shape=(V,));v=np.ctypeslib.as_array(y,shape=(V,));assert np.array_equal(u.view(np.uint32),v.view(np.uint32));n+=V
 assert lib.peer_pos(a)==64 and not lib.peer_compact_step(a,0);lib.peer_reset(a);assert lib.peer_pos(a)==0 and lib.peer_compact_step(a,ids[0]);result[str(b)]={'cap64_state_bytes':lib.peer_state_bytes(a),'cap64_cache_bytes':lib.peer_cache_bytes(a),'cap128_state_bytes':lib.peer_state_bytes(z),'bit_exact_positions':64}
 lib.peer_state_free(a);lib.peer_state_free(z)
lib.peer_free(model);r={'actual_bit_exact_native_logits':n,'scope':'cap64 versus cap128 same compact engine/weights at identical 64-token prefix, both INT4 and INT8; no float baseline or board claim','results':result};(P/'cap64-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
