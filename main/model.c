#include "model.h"
#include "weights.h"
#include <string.h>
_Static_assert(SCAGI_H == SCAGI_STATE, "state shape");
_Static_assert(SCAGI_V == SCAGI_VOCAB, "vocabulary shape");
void scagi_reset(scagi_model *m) { memset(m,0,sizeof *m); }
size_t scagi_vocab_size(void) {return SCAGI_V;}
static int tok(char c) { if(c>='A' && c<='Z')c=(char)(c-'A'+'a'); for(int i=0;i<SCAGI_V;i++) if(scagi_vocab[i]==c)return i;return 0; }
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


// Optional deterministic seeded top-6 sampler. Integer approximation to
// Boltzmann weights, no floating-point operations; not exact softmax.
char scagi_sample(const int32_t *l,uint32_t *state){
 int ids[6];uint32_t w[6],sum=0;
 for(int k=0;k<6;k++){
  int a=-1;
  for(int i=0;i<SCAGI_V;i++){
   int used=0;for(int j=0;j<k;j++)if(ids[j]==i)used=1;
   if(!used&&(a<0||l[i]>l[a]))a=i;
  }
  ids[k]=a;
  uint32_t diff=(uint32_t)((int64_t)l[ids[0]]-(int64_t)l[a]);
  uint32_t bucket=diff/5634, frac=diff%5634;
  w[k]=bucket<11?((2048-(frac*1024)/5634)>>bucket):1;
  if(!w[k])w[k]=1;
  sum+=w[k];
 }
 uint32_t x=*state?*state:1u;x^=x<<13;x^=x>>17;x^=x<<5;*state=x;
 uint32_t z=x%sum;
 for(int k=0;k<6;k++){if(z<w[k])return scagi_vocab[ids[k]];z-=w[k];}
 return scagi_vocab[ids[5]];
}
