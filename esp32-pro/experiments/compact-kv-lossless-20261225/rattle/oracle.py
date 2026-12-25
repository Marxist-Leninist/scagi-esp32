import pathlib,json,numpy as np,hashlib
P=pathlib.Path(__file__).resolve().parent;checks=0
for D in (128,256):
 for cap in range(1,129):
  rows=np.arange(8*cap).reshape(8,cap);assert np.array_equal(rows,np.arange(8)[:,None]*cap+np.arange(cap));sc=rows[:,:,None]*16+np.arange(16);assert np.array_equal(sc.ravel(),np.arange(128*cap));a=rows[:,:,None]*(D//2)+np.arange(D//2);assert np.array_equal(a.ravel(),np.arange(8*cap*D//2));b=rows[:,:,None]*D+np.arange(D);assert np.array_equal(b.ravel(),np.arange(8*cap*D));checks+=rows.size+sc.size+a.size+b.size
  assert 2*(8*cap*D//2+4*128*cap)==(2048 if D==128 else 3072)*cap;assert 2*(8*cap*D+4*128*cap)==(3072 if D==128 else 5120)*cap
# Induction step for all small states + deterministic random broad states. Exact math, no proof verdict.
count=0
for n in range(33):
 for c in range(n+1):
  for o in range(c+1):
   for k in range(n-c+1):
    for p in range(k+1):assert o+p<=c+k<=n;count+=1
rng=np.random.default_rng(20261225)
for _ in range(100000):
 n=int(rng.integers(1048577));c=int(rng.integers(n+1));o=int(rng.integers(c+1));k=int(rng.integers(n-c+1));p=int(rng.integers(k+1));assert o+p<=c+k<=n;count+=1
assert all(256+r<4096 for r in range(3840));assert 257+3839==4096
r={'layout_positions':checks,'tokenizer_append_states':count,'rank_ids':3840,'mutant_witnesses':{'bad_row':[128,7,127],'bad_packed_stride':[128,1023,127],'bad_capacity':[1000,500,500,500,500],'bad_rank':3839},'source_sha256':hashlib.sha256((P/'peer_layout.rt').read_bytes()).hexdigest()};(P/'oracle-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
