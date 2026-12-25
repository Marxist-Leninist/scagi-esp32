import random,json
def cross(a,b):
 pos=neg=0
 for x,y in zip(a,b):
  nx=x>=128;ny=y>=128
  u=256-x if nx else x;v=256-y if ny else y
  if nx==ny:pos+=u*v
  else:neg+=u*v
 return pos,neg
def signed(x):return x if x<128 else x-256
for a in range(256):
 for b in range(256):
  p,q=cross([a],[b]);assert p-q==signed(a)*signed(b) and p+q<=16384
r=random.Random(20261225);n=0
for k in range(173):
 for _ in range(8):
  a=[r.randrange(256) for _ in range(k)];b=[r.randrange(256) for _ in range(k)]
  p,q=cross(a,b);assert p-q==sum(signed(x)*signed(y) for x,y in zip(a,b)) and p+q<=2818048;n+=1
assert cross([128],[127])==(0,16256) # positive-only mutant false
assert cross([128]*172,[128]*172)==(2818048,0)
print(json.dumps({'scope':'independent_integer_reference_only','full_single_pair_checks':65536,'vector_checks':n,'negative_witness':True,'max_bound_witness':2818048}))
