"""Frozen TinyStories train/validation subsets; tokenizer experiments separate."""
import pathlib,hashlib,json,collections,numpy as np,pyarrow.parquet as pq,tiktoken, sentencepiece as sp
ROOT=pathlib.Path(__file__).resolve().parents[2];DATA=ROOT/'data';OUT=DATA/'stories260k';OUT.mkdir(exist_ok=True)
SEED=25012026
src=DATA/'tinystories';trainp=src/'train-00000-of-00004-2d5a1467fff1081b.parquet';valp=src/'validation-00000-of-00001-869c898b519ad725.parquet'
def choose(path,n,dialogue=False):
 seen=set();out=[]
 f=pq.ParquetFile(path)
 for batch in f.iter_batches(batch_size=1024,columns=['text']):
  for s in batch.column(0).to_pylist():
   if not isinstance(s,str) or not 100<=len(s)<=5000:continue
   if dialogue and (s.count('"')+s.count('“')+s.count('”'))<4:continue
   b=s.encode();h=hashlib.sha256(b).hexdigest()
   if h in seen:continue
   seen.add(h);out.append(s)
   if len(out)==n:return out
 raise ValueError('too few unique documents')
train=choose(trainp,8192,True);valid=choose(valp,1024,True)
rng=np.random.default_rng(SEED);order=rng.permutation(len(valid));dev=[valid[i] for i in order[:512]];test=[valid[i] for i in order[512:]]
splits={'train':train,'dev':dev,'test':test}
sets={k:{hashlib.sha256(s.encode()).hexdigest() for s in v} for k,v in splits.items()}
assert len(set.union(*sets.values()))==sum(map(len,sets.values()))
spm=sp.SentencePieceProcessor(model_file=str(DATA/'pretrained'/'tok512.model'))
enc=tiktoken.get_encoding('o200k_base')
rankhash=hashlib.sha256()
for b,k in sorted(enc._mergeable_ranks.items(),key=lambda p:p[1]):rankhash.update(k.to_bytes(4,'little'));rankhash.update(len(b).to_bytes(4,'little'));rankhash.update(b)
assert rankhash.hexdigest()=='bb5386e3399c28cc69b4bee4fa8bce4bfcabfd77b77eedfa5e0dec6a16f8568a'
freq=collections.Counter()
for s in train:freq.update(enc.encode_ordinary(s))
# Retain all 256 raw bytes (indices 0..255), reserve BOS/EOS, then 254
# frequent train-only o200k multi-byte tokens. Unretained pieces losslessly
# decompose into individual bytes. No full o200k tokenizer on MCU.
top=sorted((i for i in freq if len(enc.decode_single_token_bytes(i))>1),key=lambda i:(-freq[i],i))[:254]
ids=[enc._mergeable_ranks[bytes([i])] for i in range(256)]+[-1,-2]+top
mp={x:i for i,x in enumerate(ids) if x>=0}
pieces=[bytes([i]) for i in range(256)]+[b'',b'']+[enc.decode_single_token_bytes(i) for i in top]
def compact(s):
 result=[256]
 for i in enc.encode_ordinary(s):
  if i in mp:result.append(mp[i])
  else:result.extend(enc.decode_single_token_bytes(i))
 result.append(257)
 assert b''.join(pieces[i] for i in result)==s.encode()
 return result
def dump_sequences(name,rows):
 flat=np.concatenate([np.array(x,dtype='<u2') for x in rows]);offset=np.cumsum([0]+[len(x) for x in rows],dtype='<i8')
 np.save(OUT/f'{name}_ids.npy',flat);np.save(OUT/f'{name}_offsets.npy',offset)
 return int(flat.size),hashlib.sha256(flat.tobytes()).hexdigest()
manifest={'dataset_revision':'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64','dataset_license':'CDLA-Sharing-1.0','train_subset':'first 8192 qualifying dialogue-rich unique documents in pinned train shard 0; validation first 1024 qualifiers seeded split 512+512','o200k_fingerprint':rankhash.hexdigest(),'compact_vocab':len(ids),'splits':{}}
for split,docs in splits.items():
 raw=sum(len(s.encode()) for s in docs)
 native=[spm.encode(s,add_bos=True,add_eos=True) for s in docs]
 comp=[compact(s) for s in docs]
 byte=[[256,*s.encode(),257] for s in docs]
 stats={'documents':len(docs),'raw_utf8_bytes':raw,'documents_sha256':hashlib.sha256('\n'.join(hashlib.sha256(s.encode()).hexdigest() for s in docs).encode()).hexdigest()}
 for name,rows in [('native',native),('compact',comp),('byte',byte)]:
  n,h=dump_sequences(f'{split}_{name}',rows);stats[name]={'tokens_including_BOS_EOS':n,'token_sha256':h,'bytes_per_token':raw/n}
 manifest['splits'][split]=stats
 print(split,json.dumps(stats),flush=True)
(OUT/'compact_vocab.json').write_text(json.dumps({'map_o200k_ids':ids,'pieces_hex':[b.hex() for b in pieces]},indent=2))
# Safe public metadata only.
(ROOT/'stories260k'/'tests'/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('verified roundtrip compact and independent story hashes',flush=True)
