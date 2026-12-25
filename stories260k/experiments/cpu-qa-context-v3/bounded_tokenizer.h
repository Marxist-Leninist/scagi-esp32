#ifndef SCAGI_BOUNDED_TOKENIZER_H
#define SCAGI_BOUNDED_TOKENIZER_H
#include <stddef.h>
#include <stdint.h>
#define SCAGI_VOCAB 512
/* Zero-copy, immutable existing tokenizer blob; caller owns blob lifetime. */
typedef struct { const uint8_t *piece[SCAGI_VOCAB]; uint16_t len[SCAGI_VOCAB]; float score[SCAGI_VOCAB]; uint16_t space; uint16_t index[1024]; uint32_t ready; } scagi_tok;
enum { ST_OK=0, ST_BAD_ARGUMENT=-1, ST_CAPACITY=-2, ST_BAD_TOKENIZER=-3, ST_INVALID_UTF8=-4, ST_SPECIAL=-5 };
int st_init(scagi_tok *,const uint8_t *,size_t);
/* A failed initialization invalidates the object; no large temporary stack. */
/* Capacity uses conservative len + 2, not truncated output. No partial writes on capacity failure. */
int st_encode(const scagi_tok *,const uint8_t *,size_t,uint16_t *,size_t,size_t *);
/* Decodes arbitrary bytes; output capacity checked before writing. Does not NUL terminate. */
int st_decode(const scagi_tok *,const uint16_t *,size_t,uint8_t *,size_t,size_t *);
#endif
