import {weightData} from './weights.mjs';
const f=Math.fround,D=64,I=172,L=5,H=8,K=32,V=512,HS=8;
function arr(name){const q=weightData[name],s=atob(q.base64),b=new Uint8Array(s.length);for(let i=0;i<s.length;i++)b[i]=s.charCodeAt(i);return q.type==='int8_t'?new Int8Array(b.buffer):q.type==='float'?new Float32Array(b.buffer):q.type==='uint16_t'?new Uint16Array(b.buffer):b;}
const W={};for(const name of Object.keys(weightData))W[name]=arr(name);
const dec=new TextDecoder(),enc=new TextEncoder(),vocab=[];
for(let i=0;i<V;i++){let j=W.st_offsets[i],end=j;while(W.st_bytes[end]!==0)end++;vocab.push(dec.decode(W.st_bytes.subarray(j,end)));}
const lookup=new Map(vocab.map((s,i)=>[s,i]));
export function encode(text,cap=96){const ids=[1];if(text)ids.push(lookup.get(' '));for(const c of text){if(lookup.has(c))ids.push(lookup.get(c));else for(const b of enc.encode(c))ids.push(b+3);}
 // Same pre-merge capacity bound as direct portable C tokenizer.
 if(ids.length>cap)throw new Error('Prompt exceeds native tokenizer capacity');
 while(true){let best=-1e10,bi=-1,bid=-1;for(let i=0;i<ids.length-1;i++){const id=lookup.get(vocab[ids[i]]+vocab[ids[i+1]]);if(id!==undefined&&W.st_scores[id]>best){best=W.st_scores[id];bi=i;bid=id;}}if(bi<0)break;ids.splice(bi,2,bid);}
 return ids;}
function norm(out,x,w,off){let sum=0;for(let i=0;i<D;i++)sum=f(sum+f(x[i]*x[i]));sum=f(1/f(Math.sqrt(f(f(sum/D)+1e-5))));for(let i=0;i<D;i++)out[i]=f(f(x[i]*sum)*w[off+i]);}
function mat(y,x,name,layer,n,m){const w=W['sw_'+name],sc=W['ss_'+name],off=layer*n*m,so=layer*m;let mx=0;for(let i=0;i<n;i++)mx=Math.max(mx,Math.abs(x[i]));const xs=mx>0?f(mx/127):1;const q=new Int8Array(n);for(let i=0;i<n;i++){const z=f(x[i]/xs);q[i]=Math.max(-127,Math.min(127,z<0?-Math.round(-z):Math.round(z)));}for(let j=0;j<m;j++){let s=0;for(let i=0;i<n;i++)s+=w[off+j*n+i]*q[i];y[j]=f(f(s*sc[so+j])*xs);}}
function rot(v,n,pos){for(let i=0;i<n;i+=2){const a=f(pos/f(Math.pow(10000,(i%HS)/HS))),c=f(Math.cos(a)),s=f(Math.sin(a)),x=v[i],y=v[i+1];v[i]=f(f(x*c)-f(y*s));v[i+1]=f(f(x*s)+f(y*c));}}
export class Stories260K {
 constructor(ctx=96){if(ctx<8||ctx>512)throw new Error('Invalid context');this.ctx=ctx;this.pos=0;this.key=new Float32Array(L*ctx*K);this.value=new Float32Array(L*ctx*K);for(const [n,len] of Object.entries({x:D,a:D,b:D,q:D,k:K,v:K,h1:I,h2:I,att:ctx,logits:V}))this[n]=new Float32Array(len);}
 reset(){this.pos=0;}
 step(token){if(token<0||token>=V||this.pos>=this.ctx)throw new Error('Context/token out of range');const pos=this.pos++,{x,a,b,q,k,v,h1,h2,att,key,value,logits,ctx}=this;for(let i=0;i<D;i++)x[i]=f(W.sw_emb[token*D+i]*W.ss_emb[token]);
  for(let l=0;l<L;l++){norm(a,x,W.sw_rmsa,l*D);mat(q,a,'q',l,D,D);mat(k,a,'k',l,D,K);mat(v,a,'v',l,D,K);rot(q,D,pos);rot(k,K,pos);key.set(k,(l*ctx+pos)*K);value.set(v,(l*ctx+pos)*K);
   for(let h=0;h<H;h++){let mx=-Infinity,total=0,qo=h*HS,ko=(h>>1)*HS;for(let t=0;t<=pos;t++){let z=0,o=(l*ctx+t)*K+ko;for(let j=0;j<HS;j++)z=f(z+f(q[qo+j]*key[o+j]));z=f(z/f(Math.sqrt(HS)));att[t]=z;mx=Math.max(mx,z);}for(let t=0;t<=pos;t++){att[t]=f(Math.exp(f(att[t]-mx)));total=f(total+att[t]);}for(let j=0;j<HS;j++){let z=0;for(let t=0;t<=pos;t++)z=f(z+f(f(att[t]/total)*value[(l*ctx+t)*K+ko+j]));a[qo+j]=z;}}
   mat(b,a,'o',l,D,D);for(let j=0;j<D;j++)x[j]=f(x[j]+b[j]);norm(a,x,W.sw_rmsf,l*D);mat(h1,a,'w1',l,D,I);mat(h2,a,'w3',l,D,I);for(let j=0;j<I;j++)h1[j]=f(f(h1[j]/f(1+f(Math.exp(-h1[j]))))*h2[j]);mat(a,h1,'w2',l,I,D);for(let j=0;j<D;j++)x[j]=f(x[j]+a[j]);
  }
  norm(a,x,W.sw_rms,0);mat(logits,a,'emb',0,D,V);return logits;
 }
}
function sample(l,temp,state){let best=0;for(let i=1;i<V;i++)if(l[i]>l[best])best=i;if(temp<=0)return best;let sum=0;for(let i=0;i<V;i++)sum+=Math.exp((l[i]-l[best])/temp);let x=state.seed||1;x^=x<<13;x^=x>>>17;x^=x<<5;state.seed=x>>>0;let z=state.seed/4294967295*sum;for(let i=0;i<V;i++){z-=Math.exp((l[i]-l[best])/temp);if(z<=0)return i;}return best;}
function tokenBytes(prev,token){let p=vocab[token];if(prev===1&&p.startsWith(' '))p=p.slice(1);const m=/^<0x([A-Fa-f0-9]{2})>$/.exec(p);return m?Uint8Array.of(parseInt(m[1],16)):enc.encode(p);}
export function generate(prompt,{maxNew=64,temperature=.8,seed=20261225,context=96,onToken}={}){const model=new Stories260K(context),ids=encode(prompt,context),state={seed:seed>>>0};let logits;for(const i of ids)logits=model.step(i);const output=[],decoded=new TextDecoder();let text='',prev=ids[ids.length-1];const t0=performance.now();for(let i=0;i<maxNew&&model.pos<context;i++){const token=sample(logits,temperature,state);if(token===1||token===2)break;output.push(token);const chunk=decoded.decode(tokenBytes(prev,token),{stream:true});text+=chunk;if(onToken)onToken(chunk,token);prev=token;logits=model.step(token);}text+=decoded.decode();return {text,tokens:output,elapsedMs:performance.now()-t0,context,used:model.pos};}
