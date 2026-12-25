"""Faithful Torch loader for MIT karpathy/tinyllamas Stories260K legacy bin."""
import struct,pathlib,numpy as np,torch
from torch import nn
import torch.nn.functional as F
D=64;I=172;L=5;H=8;KV=4;V=512;MAXCTX=512
def read_legacy(path):
 b=pathlib.Path(path).read_bytes();assert struct.unpack('<7i',b[:28])==(D,I,L,H,KV,V,MAXCTX)
 a=np.frombuffer(b,dtype='<f4',offset=28);offset=0;weights={}
 for name,shape in [('emb',(V,D)),('rmsa',(L,D)),('q',(L,D,D)),('k',(L,D//2,D)),('v',(L,D//2,D)),('o',(L,D,D)),('rmsf',(L,D)),('w1',(L,I,D)),('w2',(L,D,I)),('w3',(L,I,D)),('rms',(D,))]:
  n=np.prod(shape,dtype=int);weights[name]=a[offset:offset+n].reshape(shape).copy();offset+=n
 assert offset+MAXCTX*(D//H)==len(a)
 return weights,a[offset:].copy()
class StoryModel(nn.Module):
 def __init__(self,weights):
  super().__init__()
  self.p=nn.ParameterDict({k:nn.Parameter(torch.from_numpy(v)) for k,v in weights.items()})
 def forward(self,ids):
  p=self.p;B,T=ids.shape;assert T<=MAXCTX
  x=F.embedding(ids,p['emb']);pos=torch.arange(T,device=ids.device,dtype=x.dtype)
  freq=1/(10000**(torch.arange(0,D//H,2,device=ids.device,dtype=x.dtype)/(D//H)))
  ang=pos[:,None]*freq[None,:];c=ang.cos()[None,:,None,:];s=ang.sin()[None,:,None,:]
  def rot(z):
   a,b=z[...,::2],z[...,1::2];return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)
  def rms(z,w):return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)*w
  for l in range(L):
   a=rms(x,p['rmsa'][l]);q=rot(F.linear(a,p['q'][l]).view(B,T,H,D//H)).transpose(1,2)
   k=rot(F.linear(a,p['k'][l]).view(B,T,KV,D//H)).transpose(1,2).repeat_interleave(H//KV,dim=1)
   v=F.linear(a,p['v'][l]).view(B,T,KV,D//H).transpose(1,2).repeat_interleave(H//KV,dim=1)
   y=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,D)
   x=x+F.linear(y,p['o'][l]);a=rms(x,p['rmsf'][l])
   x=x+F.linear(F.silu(F.linear(a,p['w1'][l]))*F.linear(a,p['w3'][l]),p['w2'][l])
  return F.linear(rms(x,p['rms']),p['emb'])
 def save_legacy(self,path,frequencies):
  with open(path,'wb') as f:
   f.write(struct.pack('<7i',D,I,L,H,KV,V,MAXCTX))
   for k in ('emb','rmsa','q','k','v','o','rmsf','w1','w2','w3','rms'):
    f.write(self.p[k].detach().cpu().numpy().astype('<f4').tobytes())
   f.write(frequencies.astype('<f4').tobytes())
