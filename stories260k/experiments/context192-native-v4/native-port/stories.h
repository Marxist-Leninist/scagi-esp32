#pragma once
#include <stdint.h>
#include <stddef.h>
#ifndef STORIES_CTX
#define STORIES_CTX 192
#endif
typedef struct stories_state stories_state;
stories_state *stories_new(void);
void stories_free(stories_state *s);
void stories_reset(stories_state *s);
// Returns pointer to 512 logits, NULL on invalid token or full context.
const float *stories_step(stories_state *s,int token);
int stories_encode(const char *text,int *ids,int cap);
const char *stories_piece(int prev,int token);
int stories_sample(const float *logits,float temperature,uint32_t *seed);
size_t stories_state_bytes(void);
