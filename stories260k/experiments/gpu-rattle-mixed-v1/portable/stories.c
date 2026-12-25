#include "stories.h"
#include "stories_weights.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#define D 64
#define I 172
#define L 5
#define H 8
#define K 32
#define V 512
#define HS 8
struct stories_state {
 int pos;
 float key[L][STORIES_CTX][K],value[L][STORIES_CTX][K];
 float x[D],a[D],b[D],q[D],k[K],v[K],h1[I],h2[I],att[STORIES_CTX],logits[V];
};
stories_state *stories_new(void){return calloc(1,sizeof(stories_state));}
void stories_free(stories_state *s){free(s);}
void stories_reset(stories_state *s){if(s)s->pos=0;}
size_t stories_state_bytes(void){return sizeof(stories_state);}
static void norm(float *out,const float *x,const float *w){float sum=0;for(int i=0;i<D;i++)sum+=x[i]*x[i];sum=1.0f/sqrtf(sum/D+1e-5f);for(int i=0;i<D;i++)out[i]=x[i]*sum*w[i];}
static int32_t dot_i8(const int8_t *a,const int8_t *b,int n){int32_t s=0;for(int i=0;i<n;i++)s+=(int32_t)a[i]*b[i];return s;}
static void mat(float *y,const float *x,const int8_t *w,const float *scale,int n,int m){
 // Quantize activations once, then bounded int32 dot. All n<=172.
 int8_t q[I];float mx=0;for(int i=0;i<n;i++){float z=fabsf(x[i]);if(z>mx)mx=z;}
 float xs=mx>0?mx/127.f:1.f;
 for(int i=0;i<n;i++){int t=(int)roundf(x[i]/xs);if(t>127)t=127;if(t< -127)t=-127;q[i]=(int8_t)t;}
 for(int j=0;j<m;j++)y[j]=(float)dot_i8(w+j*n,q,n)*scale[j]*xs;
}
static void rot(float *v,int size,int pos){for(int i=0;i<size;i+=2){float angle=pos/powf(10000.f,(float)(i%HS)/HS);float c=cosf(angle),s=sinf(angle),x=v[i],y=v[i+1];v[i]=x*c-y*s;v[i+1]=x*s+y*c;}}
const float *stories_step(stories_state *s,int token){
 if(!s||token<0||token>=V||s->pos>=STORIES_CTX)return NULL;
 int pos=s->pos++;
 for(int i=0;i<D;i++)s->x[i]=sw_emb[token*D+i]*ss_emb[token];
 for(int l=0;l<L;l++){
  norm(s->a,s->x,sw_rmsa+l*D);
  mat(s->q,s->a,sw_q+l*D*D,ss_q+l*D,D,D);
  mat(s->k,s->a,sw_k+l*K*D,ss_k+l*K,D,K);
  mat(s->v,s->a,sw_v+l*K*D,ss_v+l*K,D,K);
  rot(s->q,D,pos);rot(s->k,K,pos);
  memcpy(s->key[l][pos],s->k,sizeof s->k);memcpy(s->value[l][pos],s->v,sizeof s->v);
  for(int h=0;h<H;h++){
   float mx=-INFINITY,total=0;int qoff=h*HS,koff=(h/2)*HS;
   for(int t=0;t<=pos;t++){float z=0;for(int j=0;j<HS;j++)z+=s->q[qoff+j]*s->key[l][t][koff+j];z/=sqrtf(HS);s->att[t]=z;if(z>mx)mx=z;}
   for(int t=0;t<=pos;t++){s->att[t]=expf(s->att[t]-mx);total+=s->att[t];}
   for(int j=0;j<HS;j++){float z=0;for(int t=0;t<=pos;t++)z+=(s->att[t]/total)*s->value[l][t][koff+j];s->a[qoff+j]=z;}
  }
  mat(s->b,s->a,sw_o+l*D*D,ss_o+l*D,D,D);for(int j=0;j<D;j++)s->x[j]+=s->b[j];
  norm(s->a,s->x,sw_rmsf+l*D);
  mat(s->h1,s->a,sw_w1+l*I*D,ss_w1+l*I,D,I);mat(s->h2,s->a,sw_w3+l*I*D,ss_w3+l*I,D,I);
  for(int j=0;j<I;j++)s->h1[j]=s->h1[j]/(1+expf(-s->h1[j]))*s->h2[j];
  mat(s->a,s->h1,sw_w2+l*D*I,ss_w2+l*D,I,D);for(int j=0;j<D;j++)s->x[j]+=s->a[j];
 }
 norm(s->a,s->x,sw_rms);mat(s->logits,s->a,sw_emb,ss_emb,D,V);return s->logits;
}
static const char* piece(int i){return (const char*)st_bytes+st_offsets[i];}
static int lookup(const char *str){for(int i=0;i<V;i++)if(!strcmp(str,piece(i)))return i;return -1;}
int stories_encode(const char *text,int *ids,int cap){
 if(!text||!ids||cap<1)return -1;
 int n=0;ids[n++]=1;
 if(*text){if(n>=cap)return -1;int x=lookup(" ");if(x<0)return -1;ids[n++]=x;}
 const unsigned char *p=(const unsigned char*)text;
 while(*p){
  char s[5];int k=0;s[k++]=(char)*p++;
  while(*p&&(*p&0xc0)==0x80&&k<4)s[k++]=(char)*p++;
  s[k]=0;int id=lookup(s);
  if(id>=0){if(n>=cap)return -1;ids[n++]=id;}
  else for(int j=0;j<k;j++){if(n>=cap)return -1;ids[n++]=(unsigned char)s[j]+3;}
 }
 while(1){float best=-1e10f;int bi=-1,bid=-1;char buf[256];
  for(int i=0;i<n-1;i++){const char *a=piece(ids[i]),*b=piece(ids[i+1]);size_t al=strlen(a),bl=strlen(b);if(al+bl>=sizeof buf)continue;memcpy(buf,a,al);memcpy(buf+al,b,bl+1);int id=lookup(buf);if(id>=0&&st_scores[id]>best){best=st_scores[id];bi=i;bid=id;}}
  if(bi<0)break;
  ids[bi]=bid;memmove(ids+bi+1,ids+bi+2,(n-bi-2)*sizeof(*ids));n--;
 }
 return n;
}
const char *stories_piece(int prev,int token){static char raw[2];if(token<0||token>=V)return "";const char *p=piece(token);if(prev==1&&*p==' ')p++;unsigned int b;if(sscanf(p,"<0x%02X>",&b)==1&&b<256){raw[0]=(char)b;raw[1]=0;return raw;}return p;}
int stories_sample(const float *l,float temp,uint32_t *seed){
 int best=0;for(int i=1;i<V;i++)if(l[i]>l[best])best=i;if(temp<=0)return best;
 float sum=0;for(int i=0;i<V;i++)sum+=expf((l[i]-l[best])/temp);
 uint32_t x=*seed?*seed:1;x^=x<<13;x^=x>>17;x^=x<<5;*seed=x;float z=(x/(float)UINT32_MAX)*sum;
 for(int i=0;i<V;i++){z-=expf((l[i]-l[best])/temp);if(z<=0)return i;}return best;
}
