#ifndef SCAGI_KV8_H
#define SCAGI_KV8_H
#include <stddef.h>
#include <stdint.h>
#define KV8_L 5u
#define KV8_H 8u
#define KV8_KVH 4u
#define KV8_D 8u
#define KV8_MAX 512u
typedef struct { int8_t *k,*v; float *ks,*vs; size_t cap; } kv8;
size_t kv8_values(size_t cap);
size_t kv8_scales(size_t cap);
/* Input vectors are true post-RoPE K and V, 4*8 float each. Only current layer/position written. */
int kv8_store(kv8 *,size_t layer,size_t pos,const float *k,const float *v);
/* True post-RoPE Q, 8*8, causal tokens 0..pos only. Caller initializes all earlier positions. */
int kv8_attend(const kv8 *,size_t layer,size_t pos,const float *q,float *out);
#endif
