"""Use actual prior Rattle-generated sm75 PTX AdamW kernel, bounded chunks.
PyTorch handles neural graph/autograd. Every actual optimizer update runs GPU
Rattle PTX guarded per 16,800 lanes, step <=160; phases intentionally reset
moments rather than misrepresenting large global steps to the kernel.
"""
import ctypes as C,hashlib,pathlib,math,torch
N=16800;SHA='6fc1f96afd130e5271170eee938217a85f9b570efe9a277455091e5cd933f800'
class RattleAdam:
 def __init__(self,params,ptx):
  self.params=list(params);assert self.params and all(p.is_cuda and p.dtype==torch.float32 for p in self.params)
  assert torch.cuda.get_device_capability()==(7,5)
  self.total=sum(p.numel() for p in self.params);self.pad=((self.total+N-1)//N)*N
  self.drv=C.CDLL('libcuda.so.1')
  for fn,types in [('cuInit',[C.c_uint]),('cuModuleLoadData',[C.POINTER(C.c_void_p),C.c_void_p]),('cuModuleGetFunction',[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]),('cuLaunchKernel',[C.c_void_p,*([C.c_uint]*7),C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p])]:
   f=getattr(self.drv,fn);f.argtypes=types;f.restype=C.c_int
  self.check(self.drv.cuInit(0),'cuInit')
  torch.cuda.synchronize()
  b=pathlib.Path(ptx).read_bytes();assert hashlib.sha256(b).hexdigest()==SHA
  self.ptx_bytes=C.create_string_buffer(b);self.mod=C.c_void_p();self.fun=C.c_void_p()
  self.check(self.drv.cuModuleLoadData(C.byref(self.mod),C.cast(self.ptx_bytes,C.c_void_p)),'cuModuleLoadData')
  self.check(self.drv.cuModuleGetFunction(C.byref(self.fun),self.mod,b'adamw_step_f32_n16800'),'cuModuleGetFunction')
  self.m=torch.zeros(self.pad,device='cuda');self.v=torch.zeros_like(self.m);self.calls=0;self.steps=0
 @staticmethod
 def check(code,name):assert code==0,(name,code)
 def reset_phase(self):self.m.zero_();self.v.zero_();self.phase_step=0
 def kernel(self,p,g,m,v,po,mo,vo,step,lr,wd=.01):
  assert all(x.numel()==self.pad and x.is_cuda and x.dtype==torch.float32 and x.is_contiguous() for x in [p,g,m,v,po,mo,vo])
  assert len({x.data_ptr() for x in [p,g,m,v,po,mo,vo]})==7
  scalar=[1-lr*wd,.999,.1,.001,lr/(1-.9**step),math.sqrt(1-.999**step),1e-8]
  stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
  for off in range(0,self.pad,N):
   vals=[C.c_uint64(x.data_ptr()+4*off) for x in (p,g,m,v,po,mo,vo)]+[C.c_uint32(N),C.c_uint32(step)]+[C.c_float(x) for x in scalar]
   args=(C.c_void_p*len(vals))(*[C.cast(C.byref(x),C.c_void_p) for x in vals])
   self.check(self.drv.cuLaunchKernel(self.fun,66,1,1,256,1,1,0,stream,args,None),'cuLaunchKernel')
   self.calls+=1
 @torch.no_grad()
 def validate(self):
  torch.manual_seed(120512);p=torch.randn(self.pad,device='cuda')*.02;g=torch.randn_like(p)*.01;m=torch.zeros_like(p);v=torch.zeros_like(p)
  po=torch.full_like(p,float('nan'));mo=po.clone();vo=po.clone()
  self.kernel(p,g,m,v,po,mo,vo,1,.001)
  assert torch.isfinite(po).all() and torch.isfinite(mo).all() and torch.isfinite(vo).all()
  mm=.1*g;vv=.001*g*g;pp=p*(1-.001*.01)-(.001/.1)*mm/(vv.sqrt()/math.sqrt(.001)+1e-8)
  result={'params':self.pad,'p_max_abs':float((po-pp).abs().max()),'m_max_abs':float((mo-mm).abs().max()),'v_max_abs':float((vo-vv).abs().max())}
  assert result['p_max_abs']<1e-6 and result['m_max_abs']<1e-7 and result['v_max_abs']<1e-7,result
  # Genuine rejected bound: existing proof explicitly refuses step 161.
  po.fill_(float('nan'));mo.fill_(float('nan'));vo.fill_(float('nan'))
  self.kernel(p,g,m,v,po,mo,vo,161,.001)
  assert torch.isnan(po).all() and torch.isnan(mo).all() and torch.isnan(vo).all()
  result['step161_rejected']=True
  return result
 @torch.no_grad()
 def step(self,lr):
  self.phase_step+=1;assert 1<=self.phase_step<=160
  p=torch.cat([x.detach().reshape(-1) for x in self.params]);g=torch.cat([x.grad.detach().reshape(-1) for x in self.params])
  if self.pad>self.total:
   p=torch.nn.functional.pad(p,(0,self.pad-self.total));g=torch.nn.functional.pad(g,(0,self.pad-self.total))
  po=torch.full_like(p,float('nan'));mo=po.clone();vo=po.clone()
  self.kernel(p,g,self.m,self.v,po,mo,vo,self.phase_step,lr)
  assert torch.isfinite(po).all() and torch.isfinite(mo).all() and torch.isfinite(vo).all()
  offset=0
  for x in self.params:x.copy_(po[offset:offset+x.numel()].view_as(x));offset+=x.numel()
  self.m=mo;self.v=vo;self.steps+=1
