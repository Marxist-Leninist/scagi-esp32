from pathlib import Path
import hashlib
P=Path(__file__).resolve().parent
s=(P/'stories.c').read_text();assert hashlib.sha256(s.encode()).hexdigest()=='99c8e6547ad17c58bfd957849920620de91d415bb07e2edd02d05d1ed0f82208';h=(P/'stories.h').read_text();assert '#define STORIES_CTX 96' in h
(P/'stories.h').write_text(h.replace('#define STORIES_CTX 96','#define STORIES_CTX 192'))
# Exact existing native quantized matmul unchanged. Only internal KV representation, online softmax and scratch.
a=s.replace('#include "stories_weights.h"','#include "stories_weights.h"\n#include "kv8.h"').replace('float key[L][STORIES_CTX][K],value[L][STORIES_CTX][K];','int8_t key[L][STORIES_CTX][K],value[L][STORIES_CTX][K];\n float key_scale[L][STORIES_CTX][4],value_scale[L][STORIES_CTX][4];').replace(',att[STORIES_CTX],logits[V]',',logits[V]')
start=a.index('  memcpy(s->key[l][pos]');end=a.index('  mat(s->b,s->a',start);a=a[:start]+'''  kv8 cache={&s->key[0][0][0],&s->value[0][0][0],&s->key_scale[0][0][0],&s->value_scale[0][0][0],STORIES_CTX};
  if(kv8_store(&cache,l,pos,s->k,s->v)!=0||kv8_attend(&cache,l,pos,s->q,s->a)!=0){s->pos=STORIES_CTX;return NULL;}
'''+a[end:];(P/'stories_kv8.c').write_text(a)
