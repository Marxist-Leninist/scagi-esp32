#pragma once
#include <stdint.h>
#include <stddef.h>
#define SCAGI_STATE 64
#define SCAGI_VOCAB 44
typedef struct { int8_t h[SCAGI_STATE]; } scagi_model;
void scagi_reset(scagi_model *m);
void scagi_step(scagi_model *m, char ch, int32_t *logits);
char scagi_pick(const int32_t *logits);
char scagi_sample(const int32_t *logits, uint32_t *state);
size_t scagi_vocab_size(void);
