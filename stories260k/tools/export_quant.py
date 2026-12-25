"""Export MIT Stories260K to portable per-row int8 weight arrays; FP32 RMSNorm."""
import pathlib,struct,hashlib,json,argparse,numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]
D=64;I=172;L=5;H=8;KV=4;V=512;MAXCTX=512
p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=pathlib.Path,default=ROOT/'data/pretrained/stories260K.bin');p.add_argument('--out',type=pathlib.Path,default=ROOT/'stories260k/main/stories_weights.h');p.add_argument('--receipt',type=pathlib.Path,default=ROOT/'stories260k/tests/export.json');a=p.parse_args()
b=a.checkpoint.read_bytes();assert struct.unpack('<7i',b[:28])==(D,I,L,H,KV,V,MAXCTX)
arr=np.frombuffer(b,dtype='<f4',offset=28);offset=0
lines=['/* MIT upstream Stories260K; generated int8 per-row weights, FP32 RMSNorm. */','#pragma once','#include <stdint.h>'];counts={}
for name,shape in [('emb',(V,D)),('rmsa',(L,D)),('q',(L,D,D)),('k',(L,D//2,D)),('v',(L,D//2,D)),('o',(L,D,D)),('rmsf',(L,D)),('w1',(L,I,D)),('w2',(L,D,I)),('w3',(L,I,D)),('rms',(D,))]:
 n=int(np.prod(shape));x=arr[offset:offset+n].reshape(shape);offset+=n
 if name.startswith('rms'):
  lines.append(f'static const float sw_{name}[{n}] = {{'+','.join(format(float(v),'.9g')+'f' if float(v)!=0 else '0.0f' for v in x.ravel())+'};');counts[name]=n*4
 else:
  y=x.reshape(-1,shape[-1]);s=np.maximum(np.max(np.abs(y),axis=1)/127,1e-12).astype(np.float32);q=np.round(y/s[:,None]).clip(-127,127).astype(np.int8)
  lines.append(f'static const int8_t sw_{name}[{q.size}] = {{'+','.join(map(str,q.ravel()))+'};')
  lines.append(f'static const float ss_{name}[{s.size}] = {{'+','.join(format(float(v),'.9g')+'f' for v in s)+'};');counts[name]=q.size+s.size*4
assert offset+MAXCTX*(D//H)==len(arr)
# Embedded tokenizer tables: original native 512-token scores and strings.
tok=(ROOT/'data/pretrained/tok512.bin').read_bytes();ptr=4;vs=[];scores=[]
for i in range(V):
 score,n=struct.unpack_from('<fi',tok,ptr);ptr+=8;vs.append(tok[ptr:ptr+n]);ptr+=n;scores.append(score)
assert ptr==len(tok)
flat=b''.join(s+b'\0' for s in vs);offs=np.cumsum([0]+[len(s)+1 for s in vs[:-1]])
lines.append(f'static const unsigned char st_bytes[{len(flat)}] = {{'+','.join(map(str,flat))+'};')
lines.append(f'static const uint16_t st_offsets[{V}] = {{'+','.join(map(str,offs))+'};')
def fl(v):
 x=format(float(v),'.9g');return x+('' if '.' in x or 'e' in x else '.0')+'f'
lines.append(f'static const float st_scores[{V}] = {{'+','.join(fl(v) for v in scores)+'};')
# fix integer float literals from RMS arrays
import re
text='\n'.join(lines)+'\n';text=re.sub(r'(?<![\w.])(-?\d+)f(?=[,}])',r'\1.0f',text)
a.out.write_text(text)
res={'source_sha256':hashlib.sha256(b).hexdigest(),'weight_payload_bytes':sum(counts.values()),'tokenizer_payload_bytes':len(flat)+2*V+4*V,'header_sha256':hashlib.sha256(a.out.read_bytes()).hexdigest(),'rows':counts}
a.receipt.write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res))
