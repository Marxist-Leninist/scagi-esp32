/* SPDX-License-Identifier: MIT. Isolated experimental adapter; stock peer source untouched. */
#include "scagi_esp32_pro.c"
#include <stdlib.h>
#include <float.h>
#include <limits.h>
/* Public weights are used only for validation; code is independent of their redistribution license. */
typedef struct { scagi_ts2m_t m; unsigned q3; } peer_model;
peer_model *peer_load(const uint8_t *buf,size_t len){
 if(!buf||len<22)return NULL;
 int q3=memcmp(buf,"SGM3",4)==0,q4=memcmp(buf,"SGM1",4)==0;
 if(!(q3||q4))return NULL;
 if(rd_u16(buf+4)!=1||rd_u16(buf+6)!=4096||rd_u16(buf+8)!=(q3?256:128)||rd_u16(buf+10)!=8||rd_u16(buf+12)!=16||rd_u16(buf+14)!=(q3?1024:512)||rd_u16(buf+16)!=128||rd_u16(buf+18)!=188||rd_u16(buf+20)!=(q3?64:32)||len!=(q3?3089430u:1233430u))return NULL;
 peer_model *p=calloc(1,sizeof *p);if(!p)return NULL;p->q3=q3;
 if((q3?scagi_ts7m_init(&p->m,buf,len):scagi_ts2m_init(&p->m,buf,len))!=0){free(p);return NULL;}return p;
}
void peer_free(peer_model *p){free(p);}
size_t peer_model_bytes(void){return sizeof(peer_model);}
size_t peer_dense_kv_bytes(const peer_model *p){return p?2u*p->m.n_layers*p->m.max_seq*p->m.d*sizeof(float):0;}
int peer_stock_step(const peer_model *p,uint16_t tok,uint16_t pos,float *k,float *v,float *logits){if(!p||!k||!v||!logits||tok>=p->m.vocab_size||pos>=p->m.max_seq)return -1;if(p->q3)scagi_ts7m_step(&p->m,tok,pos,k,v,logits);else scagi_ts2m_step(&p->m,tok,pos,k,v,logits);return 0;}
/* All activation scratch, logits and compact KV memory are heap-owned and counted. No large stack VLA. */
typedef struct { const peer_model *model; uint8_t *k,*v;float *ks,*vs,*scratch,*logits;size_t cap,pos,rb,rows,state_bytes;unsigned bits,failed; } peer_state;
void peer_state_free(peer_state *s){if(s){free(s->k);free(s->v);free(s->ks);free(s->vs);free(s->scratch);free(s->logits);free(s);}}
peer_state *peer_state_new(const peer_model *p,size_t cap,unsigned bits){
 if(!p||!cap||cap>p->m.max_seq||(bits!=4&&bits!=8))return NULL;
 size_t D=p->m.d,H=p->m.n_heads,L=p->m.n_layers,FF=p->m.ff;
 if(!D||!H||D%H||D%2||D>256||H>16||L>8||FF>1024)return NULL;
 peer_state *s=calloc(1,sizeof *s);if(!s)return NULL;s->model=p;s->cap=cap;s->bits=bits;s->rb=D*bits/8;s->rows=L*cap;
 size_t kb=s->rows*s->rb,ns=s->rows*H,scratch=7*D+FF+cap;
 s->k=calloc(1,kb);s->v=calloc(1,kb);s->ks=calloc(ns,sizeof(float));s->vs=calloc(ns,sizeof(float));s->scratch=calloc(scratch,sizeof(float));s->logits=calloc(p->m.vocab_size,sizeof(float));
 if(!s->k||!s->v||!s->ks||!s->vs||!s->scratch||!s->logits){peer_state_free(s);return NULL;}
 s->state_bytes=sizeof *s+2*kb+2*ns*sizeof(float)+(scratch+p->m.vocab_size)*sizeof(float);return s;
}
size_t peer_state_bytes(const peer_state *s){return s?s->state_bytes:0;}
size_t peer_cache_bytes(const peer_state *s){return s?2*s->rows*s->rb+2*s->rows*s->model->m.n_heads*sizeof(float):0;}
size_t peer_pos(const peer_state *s){return s?s->pos:0;}
void peer_reset(peer_state *s){if(s){s->pos=0;s->failed=0;}}
static float compact_get(const uint8_t *p,size_t i,unsigned bits){return bits==8?(float)((int)p[i]-128):(float)((int)((p[i>>1]>>((i&1)*4))&15)-8);}
static int save_row(uint8_t *dst,float *scale,const float *src,size_t D,size_t H,unsigned bits){
 size_t hd=D/H;float maxq=bits==8?127.f:7.f;
 for(size_t i=0;i<D;i++)if(!isfinite(src[i])||fabsf(src[i])>1e10f)return -1;
 if(bits==4)memset(dst,0,D/2);
 for(size_t h=0;h<H;h++){size_t off=h*hd;float a=0;for(size_t j=0;j<hd;j++){float x=fabsf(src[off+j]);if(x>a)a=x;}float sc=a>0?fmaxf(a/maxq,FLT_MIN):1.f;scale[h]=sc;
  for(size_t j=0;j<hd;j++){size_t i=off+j;float z=roundf(src[i]/sc);if(z>maxq)z=maxq;if(z< -maxq)z=-maxq;int q=(int)z;if(bits==8)dst[i]=(uint8_t)(q+128);else dst[i>>1]|=(uint8_t)((q+8)<<((i&1)*4));}}
 return 0;
}
static int compact_attend(const peer_state *s,size_t l,size_t pos,const float *q,float *y,float *scores){
 size_t D=s->model->m.d,H=s->model->m.n_heads,hd=D/H,rb=s->rb;unsigned bits=s->bits;
 for(size_t i=0;i<D;i++)if(!isfinite(q[i])||fabsf(q[i])>1e10f)return -1;
 for(size_t hi=0;hi<H;hi++){size_t off=hi*hd;float maxs=-FLT_MAX;
  for(size_t t=0;t<=pos;t++){size_t row=l*s->cap+t;const uint8_t *kp=s->k+row*rb;float sc=s->ks[row*H+hi],dot=0;if(!isfinite(sc)||sc<=0)return -1;for(size_t j=0;j<hd;j++)dot+=q[off+j]*(compact_get(kp,off+j,bits)*sc);scores[t]=dot;if(dot>maxs)maxs=dot;}
  float se=0;for(size_t t=0;t<=pos;t++){scores[t]=expf(scores[t]-maxs);se+=scores[t];}if(!(se>0)||!isfinite(se))return -1;float inv=1.f/se;
  for(size_t j=0;j<hd;j++)y[off+j]=0;
  for(size_t t=0;t<=pos;t++){size_t row=l*s->cap+t;const uint8_t *vp=s->v+row*rb;float sc=s->vs[row*H+hi],ww=scores[t]*inv;if(!isfinite(sc)||sc<=0)return -1;for(size_t j=0;j<hd;j++)y[off+j]+=ww*(compact_get(vp,off+j,bits)*sc);}
 }
 return 0;
}
const float *peer_compact_step(peer_state *s,uint16_t tok){
 if(!s||s->failed||s->pos>=s->cap||tok>=s->model->m.vocab_size)return NULL;
 const scagi_ts2m_t *m=&s->model->m;size_t pos=s->pos,D=m->d,H=m->n_heads,FF=m->ff;
 float *x=s->scratch,*h=x+D,*q=h+D,*k=q+D,*v=k+D,*y=v+D,*o=y+D,*mlp=o+D,*scores=mlp+FF;
 if(s->model->q3)q3_embed_row(x,m->wte_sc,m->wte_pk,tok,D);else q4_embed(x,m->wte_sc,m->wte_pk,tok,D);
 for(size_t i=0;i<D;i++)x[i]+=scagi_f16_to_f32(m->wpe_f16[pos*D+i]);
 #define MAT(dst,src,sc,pk,bias,nr,nc) do{if(s->model->q3)q3_matvec(dst,src,sc,pk,bias,nr,nc);else q4_matvec(dst,src,sc,pk,bias,nr,nc);}while(0)
 for(size_t l=0;l<m->n_layers;l++){
  layernorm(h,x,m->layers[l].ln1_w,m->layers[l].ln1_b,D);
  MAT(q,h,m->layers[l].q_sc,m->layers[l].q_pk,NULL,D,D);MAT(k,h,m->layers[l].k_sc,m->layers[l].k_pk,NULL,D,D);MAT(v,h,m->layers[l].v_sc,m->layers[l].v_pk,NULL,D,D);
  size_t row=l*s->cap+pos;if(save_row(s->k+row*s->rb,s->ks+row*H,k,D,H,s->bits)||save_row(s->v+row*s->rb,s->vs+row*H,v,D,H,s->bits)||compact_attend(s,l,pos,q,y,scores)){s->failed=1;return NULL;}
  MAT(o,y,m->layers[l].o_sc,m->layers[l].o_pk,m->layers[l].o_b,D,D);for(size_t i=0;i<D;i++)x[i]+=o[i];
  layernorm(h,x,m->layers[l].ln2_w,m->layers[l].ln2_b,D);MAT(mlp,h,m->layers[l].fc_sc,m->layers[l].fc_pk,m->layers[l].fc_b,FF,D);for(size_t i=0;i<FF;i++)mlp[i]=gelu_new(mlp[i]);MAT(o,mlp,m->layers[l].pr_sc,m->layers[l].pr_pk,m->layers[l].pr_b,D,FF);for(size_t i=0;i<D;i++)x[i]+=o[i];
 }
 layernorm(h,x,m->lnf_w,m->lnf_b,D);MAT(s->logits,h,m->wte_sc,m->wte_pk,NULL,m->vocab_size,D);
 #undef MAT
 for(size_t i=0;i<m->vocab_size;i++){if(!isfinite(s->logits[i])){s->failed=1;return NULL;}}
 s->pos++;return s->logits;
}
/* Exact tokenizer merge rank index, generated from public user-owned SGTK token table. */
#include "peer_merge_index.h"
typedef struct { uint16_t vocab_size,n_merges,eos_id; const uint8_t *byte_to_id,*tok_meta,*tok_blob,*merges; } peer_tok_t;
size_t peer_tok_struct_bytes(void){return sizeof(peer_tok_t);}
static uint32_t pairkey(uint16_t a,uint16_t b){return ((uint32_t)a<<16)|b;}
int peer_tok_checked_init(peer_tok_t *t,const uint8_t *buf,size_t len){
 if(!t)return -1;
 memset(t,0,sizeof *t);if(!buf||len!=46349||memcmp(buf,"SGTK",4)||rd_u16(buf+6)!=4096||rd_u16(buf+8)!=3840||rd_u16(buf+10)!=188)return -1;
 size_t nb=rd_u32(buf+268),meta=272,blob=meta+4096u*3,mer=blob+nb;if(mer>len||len-mer!=3840u*4)return -1;
 for(size_t i=0;i<4096;i++){size_t off=rd_u16(buf+meta+i*3),n=buf[meta+i*3+2];if(!n||off>nb||n>nb-off)return -1;}
 for(size_t b=0;b<256;b++){unsigned id=buf[12+b];size_t off=rd_u16(buf+meta+id*3);if(buf[meta+id*3+2]!=1||buf[blob+off]!=b)return -1;}
 for(size_t r=0;r<3840;r++){size_t i=mer+r*4;if(rd_u16(buf+i)>=256+r||rd_u16(buf+i+2)>=256+r)return -1;}
 uint32_t prev=0;for(size_t j=0;j<3840;j++){unsigned r=peer_merge_rank[j];uint32_t key=pairkey(rd_u16(buf+mer+r*4),rd_u16(buf+mer+r*4+2));if(j&&key<=prev)return -1;prev=key;}
 t->vocab_size=4096;t->n_merges=3840;t->eos_id=188;t->byte_to_id=buf+12;t->tok_meta=buf+meta;t->tok_blob=buf+blob;t->merges=buf+mer;return 0;
}
static uint16_t merge_checked(const peer_tok_t *t,uint16_t a,uint16_t b){uint32_t key=pairkey(a,b);size_t lo=0,hi=3840;while(lo<hi){size_t mid=lo+(hi-lo)/2;unsigned r=peer_merge_rank[mid];uint32_t k=pairkey(rd_u16(t->merges+4*r),rd_u16(t->merges+4*r+2));if(k<key)lo=mid+1;else hi=mid;}if(lo<3840){unsigned r=peer_merge_rank[lo];if(rd_u16(t->merges+4*r)==a&&rd_u16(t->merges+4*r+2)==b)return (uint16_t)(256+r);}return UINT16_MAX;}
static size_t chunk_checked(const peer_tok_t *t,const uint8_t *ch,size_t n,uint16_t *out){for(size_t i=0;i<n;i++)out[i]=t->byte_to_id[ch[i]];while(n>1){size_t bi=0;uint16_t best=UINT16_MAX;for(size_t j=0;j+1<n;j++){uint16_t id=merge_checked(t,out[j],out[j+1]);if(id<best){bi=j;best=id;}}if(best==UINT16_MAX)break;out[bi]=best;memmove(out+bi+1,out+bi+2,(n-bi-2)*sizeof *out);n--;}return n;}
int peer_tok_encode_checked(const peer_tok_t *t,const uint8_t *utf8,size_t n,uint16_t *out_ids,size_t cap,size_t *used){
 if(!t||!used||(!utf8&&n)||!t->merges||t->vocab_size!=4096)return -1;
 *used=n;if(cap<n||(!out_ids&&n))return -2;
 size_t i=0,out_n=0;while(i<n){size_t start=i,j;uint8_t c=utf8[i];
 if(c=='\''&&i+1<n){uint8_t c1=utf8[i+1];if(c1=='s'||c1=='t'||c1=='m'||c1=='d'){i+=2;goto emit;}if(i+2<n&&((c1=='r'&&utf8[i+2]=='e')||(c1=='v'&&utf8[i+2]=='e')||(c1=='l'&&utf8[i+2]=='l'))){i+=3;goto emit;}}
 if(c==' '&&i+1<n&&!is_space(utf8[i+1])){j=i+1;if(is_alpha(utf8[j])){while(j<n&&is_alpha(utf8[j]))j++;}else if(is_digit(utf8[j])){while(j<n&&is_digit(utf8[j]))j++;}else{while(j<n&&!is_alpha(utf8[j])&&!is_digit(utf8[j])&&!is_space(utf8[j]))j++;}i=j;goto emit;}
 if(is_alpha(c)){j=i+1;while(j<n&&is_alpha(utf8[j]))j++;i=j;goto emit;}if(is_digit(c)){j=i+1;while(j<n&&is_digit(utf8[j]))j++;i=j;goto emit;}
 if(is_space(c)){j=i+1;while(j<n&&is_space(utf8[j]))j++;if(j<n&&j-i>1&&utf8[j-1]==' ')j--;i=j;goto emit;}
 j=i+1;while(j<n&&!is_alpha(utf8[j])&&!is_digit(utf8[j])&&!is_space(utf8[j]))j++;i=j;
 emit:out_n+=chunk_checked(t,utf8+start,i-start,out_ids+out_n);
 }*used=out_n;return 0;
}
int peer_tok_decode_checked(const peer_tok_t *t,const uint16_t *ids,size_t n,uint8_t *out,size_t cap,size_t *used){
 if(!t||!used||(!ids&&n)||t->vocab_size!=4096)return -1;
 size_t need=0;for(size_t i=0;i<n;i++){if(ids[i]>=4096)return -1;size_t k=t->tok_meta[3u*ids[i]+2];if(SIZE_MAX-need<k)return -1;need+=k;}*used=need;if(cap<need||(!out&&need))return -2;
 size_t pos=0;for(size_t i=0;i<n;i++){size_t off=rd_u16(t->tok_meta+3u*ids[i]),k=t->tok_meta[3u*ids[i]+2];memcpy(out+pos,t->tok_blob+off,k);pos+=k;}return 0;
}
