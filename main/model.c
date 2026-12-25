#include "model.h"
#include "weights.h"
#include <string.h>
_Static_assert(SCAGI_H == SCAGI_STATE, "state shape");
_Static_assert(SCAGI_V == SCAGI_VOCAB, "vocabulary shape");
void scagi_reset(scagi_model *m) { memset(m,0,sizeof *m); }
size_t scagi_vocab_size(void) {return SCAGI_V;}
static int tok(char c) { for(int i=0;i<SCAGI_V;i++) if(scagi_vocab[i]==c)return i;return 0; }
void scagi_step(scagi_model *m,char ch,int32_t *logits) {
 int x=tok(ch); int8_t next[SCAGI_H];
 for(int j=0;j<SCAGI_H;j++){
  int32_t a=(int32_t)scagi_E[x*SCAGI_H+j]*127;
  for(int i=0;i<SCAGI_H;i++) a+=(int32_t)scagi_W[j*SCAGI_H+i]*m->h[i];
  int32_t mag=a<0?-a:a;
  next[j]=(int8_t)((127*a)/(8128+mag));
 }
 memcpy(m->h,next,sizeof next);
 for(int t=0;t<SCAGI_V;t++){
  int32_t s=(int32_t)scagi_B[t]*127;
  for(int j=0;j<SCAGI_H;j++)s+=(int32_t)scagi_O[t*SCAGI_H+j]*m->h[j];
  logits[t]=s;
 }
}
char scagi_pick(const int32_t *l){int a=0;for(int i=1;i<SCAGI_V;i++)if(l[i]>l[a])a=i;return scagi_vocab[a];}
