/* SPDX-License-Identifier: MIT
 * ScAGI ESP32-Pro: Portable C11 inference engine for:
 *  - OpenAI GPT-2 r50k_base exact closed BPE prefix (V=4096, 100% lossless UTF-8)
 *  - ScAGI-TinyStories-2.1M (SGM1 Q4_0 group-32, 1.18 MiB Flash)
 *  - ScAGI-Dyadic-O1-874K   (SGD1 Q4_0 group-32, O(1) 4 KB recurrent state)
 *  - ScAGI-Counts-Dialogue  (SGC1 FNV-1a Flash table, < 2 KB SRAM, 0 matmuls)
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint16_t vocab_size;
    uint16_t n_merges;
    uint16_t eos_id;
    const uint8_t *byte_to_id;    /* 256 bytes */
    const uint8_t *tok_meta;      /* vocab_size * 3 bytes: <u16 off, u8 len> */
    const uint8_t *tok_blob;
    const uint16_t *merges;       /* n_merges * 2 u16: (left, right) -> 256+rank */
} scagi_tok_t;

int scagi_tok_init(scagi_tok_t *t, const uint8_t *buf, size_t len);
size_t scagi_tok_encode(const scagi_tok_t *t, const uint8_t *utf8, size_t utf8_len, uint16_t *out_ids, size_t max_ids);
size_t scagi_tok_decode(const scagi_tok_t *t, const uint16_t *ids, size_t n_ids, uint8_t *out_utf8, size_t max_utf8);

/* Exact IEEE-754 binary16 -> binary32 */
float scagi_f16_to_f32(uint16_t h);

/* Model 1: SGM1 (GPT-Neo Q4_0) */
typedef struct {
    uint16_t vocab_size, d, n_layers, n_heads, ff, max_seq, eos_id, group_size;
    const uint8_t *raw;
    size_t raw_len;
    /* Pointers into raw flash buffer */
    const uint16_t *wte_sc; const uint8_t *wte_pk;
    const uint16_t *wpe_f16;
    struct {
        const uint16_t *ln1_w, *ln1_b;
        const uint16_t *q_sc; const uint8_t *q_pk;
        const uint16_t *k_sc; const uint8_t *k_pk;
        const uint16_t *v_sc; const uint8_t *v_pk;
        const uint16_t *o_sc; const uint8_t *o_pk; const uint16_t *o_b;
        const uint16_t *ln2_w, *ln2_b;
        const uint16_t *fc_sc; const uint8_t *fc_pk; const uint16_t *fc_b;
        const uint16_t *pr_sc; const uint8_t *pr_pk; const uint16_t *pr_b;
    } layers[12];
    const uint16_t *lnf_w, *lnf_b;
} scagi_ts2m_t;

int scagi_ts2m_init(scagi_ts2m_t *m, const uint8_t *buf, size_t len);
void scagi_ts2m_step(const scagi_ts2m_t *m, uint16_t tok, uint16_t pos,
                     float *k_cache, float *v_cache, float *logits_out);

/* Model 2: SGD1 (ScAGI Dual-Timescale Gated-Dyadic O(1) Q4_0) */
typedef struct {
    uint16_t vocab_size, d_emb, d, n_layers, ff, eos_id, group_size;
    const uint16_t *wte_sc; const uint8_t *wte_pk;
    const uint16_t *up_sc;  const uint8_t *up_pk;
    struct {
        const uint16_t *n1_w;
        const uint16_t *in_sc;  const uint8_t *in_pk;  const uint16_t *in_b;
        const uint16_t *out_sc; const uint8_t *out_pk; const uint16_t *out_b;
        const uint16_t *n2_w;
        const uint16_t *fu_sc;  const uint8_t *fu_pk;  const uint16_t *fu_b;
        const uint16_t *fd_sc;  const uint8_t *fd_pk;  const uint16_t *fd_b;
    } layers[8];
    const uint16_t *lnf_w;
    const uint16_t *dn_sc; const uint8_t *dn_pk;
} scagi_dyadic_t;

int scagi_dyadic_init(scagi_dyadic_t *m, const uint8_t *buf, size_t len);
void scagi_dyadic_step(const scagi_dyadic_t *m, uint16_t tok,
                       float *sf_state, float *ss_state, float *logits_out);

/* Model 3: SGC1 (Pure AGI Counts Variable-Order Flash Table) */
typedef struct {
    uint16_t vocab_size, top_k, eos_id;
    uint32_t table_size;
    const float *unigram;
    const uint8_t *slots; /* table_size * 20 bytes */
} scagi_counts_t;

int scagi_counts_init(scagi_counts_t *m, const uint8_t *buf, size_t len);
void scagi_counts_predict(const scagi_counts_t *m, const uint16_t *hist, size_t hist_len, float *probs_out);

/* Flagship Model 4: SGM3 (GPT-Neo 7.4M Q3_0 group-64, 2.95 MiB Flash) */
int scagi_ts7m_init(scagi_ts2m_t *m, const uint8_t *buf, size_t len);
void scagi_ts7m_step(const scagi_ts2m_t *m, uint16_t tok, uint16_t pos,
                     float *k_cache, float *v_cache, float *logits_out);

#ifdef __cplusplus
}
#endif
