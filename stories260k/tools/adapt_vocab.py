"""Initialize compact OpenAI-remapped vocabulary from actual pretrained rows.
Not a trained compatible tokenizer swap: embeddings/output rows are changed,
then require fine-tuning. The Transformer core is byte-identical.
"""
import argparse,pathlib,json,struct,hashlib,numpy as np
from model import read_legacy,StoryModel,D,I,L,H,KV,V,MAXCTX
R=pathlib.Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['compact','byte'],default='compact');p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
w,f=read_legacy(R/'data/pretrained/stories260K.bin');old=w['emb'].copy()
tok=(R/'data/pretrained/tok512.bin').read_bytes();ptr=4;pieces=[]
for i in range(512):
 score,n=struct.unpack_from('<fi',tok,ptr); ptr+=8;pieces.append(tok[ptr:ptr+n]);ptr+=n
assert ptr==len(tok)
mapping={b:i for i,b in enumerate(pieces) if i>=259}
if a.mode=='compact':
 new=[bytes.fromhex(x) for x in json.loads((R/'data/stories260k/compact_vocab.json').read_text())['pieces_hex']]
else:
 new=[bytes([i]) for i in range(256)]+[b'',b'']+[b'']*254
assert len(new)==512
direct=average=padded=0
for i,b in enumerate(new):
 if i==256:w['emb'][i]=old[1]
 elif i==257:w['emb'][i]=old[2]
 elif i<256:
  w['emb'][i]=old[mapping.get(b,b[0]+3)];direct+=1
 elif b in mapping:w['emb'][i]=old[mapping[b]];direct+=1
 elif b:
  w['emb'][i]=np.mean([old[mapping.get(bytes([x]),x+3)] for x in b],axis=0);average+=1
 else:w['emb'][i]=0;padded+=1
# Preserve core and exact original binary layout. Byte model unused rows remain
# excluded from logits by explicit 258-way mask in any future training.
with a.out.open('wb') as h:
 h.write(struct.pack('<7i',D,I,L,H,KV,V,MAXCTX))
 for k in ('emb','rmsa','q','k','v','o','rmsf','w1','w2','w3','rms'):h.write(w[k].astype('<f4').tobytes())
 h.write(f.astype('<f4').tobytes())
print(json.dumps({'mode':a.mode,'direct_native_rows':direct,'averaged_rows':average,'unused_byte_rows':padded,'new_sha256':hashlib.sha256(a.out.read_bytes()).hexdigest(),'scope':'initialization only; no trained quality claim'}))
