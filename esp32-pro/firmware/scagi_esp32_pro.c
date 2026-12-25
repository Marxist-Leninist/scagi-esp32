/* SPDX-License-Identifier: MIT */
#include "scagi_esp32_pro.h"
#include <math.h>
#include <string.h>

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd_u64(const uint8_t *p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}

float scagi_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)h & 0x03ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; e--; }
            mant &= 0x03ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* ---------------- Tokenizer (exact OpenAI r50k_base V=4096 prefix) ---------------- */
int scagi_tok_init(scagi_tok_t *t, const uint8_t *buf, size_t len) {
    if (len < 12 + 256 + 4 || memcmp(buf, "SGTK", 4) != 0) return -1;
    t->vocab_size = rd_u16(buf + 6);
    t->n_merges = rd_u16(buf + 8);
    t->eos_id = rd_u16(buf + 10);
    t->byte_to_id = buf + 12;
    uint32_t blob_len = rd_u32(buf + 12 + 256);
    size_t off = 12 + 256 + 4;
    t->tok_meta = buf + off;
    off += (size_t)t->vocab_size * 3;
    t->tok_blob = buf + off;
    off += blob_len;
    t->merges = (const uint16_t *)(buf + off);
    if (off + (size_t)t->n_merges * 4 > len) return -2;
    return 0;
}

static int is_alpha(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_digit(uint8_t c) { return (c >= '0' && c <= '9'); }
static int is_space(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 11 || c == 12; }

static uint16_t find_merge(const scagi_tok_t *t, uint16_t a, uint16_t b) {
    for (uint16_t r = 0; r < t->n_merges; r++) {
        if (t->merges[r * 2] == a && t->merges[r * 2 + 1] == b) return (uint16_t)(256u + r);
    }
    return 0xFFFFu;
}

static size_t encode_chunk(const scagi_tok_t *t, const uint8_t *ch, size_t ch_len, uint16_t *out, size_t max_out) {
    uint16_t tmp[128];
    if (ch_len > 128) ch_len = 128;
    size_t n = ch_len;
    for (size_t i = 0; i < n; i++) tmp[i] = t->byte_to_id[ch[i]];
    while (n > 1) {
        uint16_t best_mid = 0xFFFFu;
        size_t best_i = 0;
        for (size_t k = 0; k + 1 < n; k++) {
            uint16_t mid = find_merge(t, tmp[k], tmp[k + 1]);
            if (mid < best_mid) { best_mid = mid; best_i = k; }
        }
        if (best_mid == 0xFFFFu) break;
        tmp[best_i] = best_mid;
        for (size_t k = best_i + 1; k + 1 < n; k++) tmp[k] = tmp[k + 1];
        n--;
    }
    if (n > max_out) n = max_out;
    for (size_t i = 0; i < n; i++) out[i] = tmp[i];
    return n;
}

size_t scagi_tok_encode(const scagi_tok_t *t, const uint8_t *utf8, size_t n, uint16_t *out_ids, size_t max_ids) {
    size_t i = 0, out_n = 0;
    while (i < n && out_n < max_ids) {
        size_t start = i, j;
        uint8_t c = utf8[i];
        if (c == '\'' && i + 1 < n) {
            uint8_t c1 = utf8[i + 1];
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { i += 2; goto emit; }
            if (i + 2 < n && ((c1 == 'r' && utf8[i+2] == 'e') || (c1 == 'v' && utf8[i+2] == 'e') || (c1 == 'l' && utf8[i+2] == 'l'))) {
                i += 3; goto emit;
            }
        }
        if (c == ' ' && i + 1 < n && !is_space(utf8[i + 1])) {
            j = i + 1;
            if (is_alpha(utf8[j])) { while (j < n && is_alpha(utf8[j])) j++; }
            else if (is_digit(utf8[j])) { while (j < n && is_digit(utf8[j])) j++; }
            else { while (j < n && !is_alpha(utf8[j]) && !is_digit(utf8[j]) && !is_space(utf8[j])) j++; }
            i = j; goto emit;
        }
        if (is_alpha(c)) { j = i + 1; while (j < n && is_alpha(utf8[j])) j++; i = j; goto emit; }
        if (is_digit(c)) { j = i + 1; while (j < n && is_digit(utf8[j])) j++; i = j; goto emit; }
        if (is_space(c)) {
            j = i + 1; while (j < n && is_space(utf8[j])) j++;
            if (j < n && (j - i) > 1 && utf8[j - 1] == ' ') j--;
            i = j; goto emit;
        }
        j = i + 1;
        while (j < n && !is_alpha(utf8[j]) && !is_digit(utf8[j]) && !is_space(utf8[j])) j++;
        i = j;
    emit:
        out_n += encode_chunk(t, utf8 + start, i - start, out_ids + out_n, max_ids - out_n);
    }
    return out_n;
}

size_t scagi_tok_decode(const scagi_tok_t *t, const uint16_t *ids, size_t n_ids, uint8_t *out, size_t max_out) {
    size_t pos = 0;
    for (size_t i = 0; i < n_ids; i++) {
        uint16_t id = ids[i];
        if (id >= t->vocab_size || id == t->eos_id) continue;
        uint16_t off = rd_u16(t->tok_meta + id * 3);
        uint8_t ln = t->tok_meta[id * 3 + 2];
        if (pos + ln >= max_out) break;
        memcpy(out + pos, t->tok_blob + off, ln);
        pos += ln;
    }
    if (max_out > 0) out[pos] = 0;
    return pos;
}

/* ---------------- Q4_0 Math Primitives (exact parity with Rattle & Python) ---------------- */
static void q4_matvec(float *out, const float *x, const uint16_t *sc, const uint8_t *pk,
                      const uint16_t *bias, size_t rows, size_t cols) {
    size_t gpr = cols >> 5;
    for (size_t r = 0; r < rows; r++) {
        float acc = bias ? scagi_f16_to_f32(bias[r]) : 0.0f;
        size_t gb = r * gpr;
        for (size_t g = 0; g < gpr; g++) {
            size_t gi = gb + g;
            float s = scagi_f16_to_f32(sc[gi]);
            const uint8_t *p = pk + gi * 16;
            const float *xp = x + g * 32;
            float gsum = 0.0f;
            for (size_t j = 0; j < 16; j++) {
                uint8_t b = p[j];
                float q0 = (float)((int)(b & 0x0Fu) - 8);
                float q1 = (float)((int)((b >> 4) & 0x0Fu) - 8);
                gsum += q0 * xp[j * 2] + q1 * xp[j * 2 + 1];
            }
            acc += s * gsum;
        }
        out[r] = acc;
    }
}

static void q4_embed(float *out, const uint16_t *sc, const uint8_t *pk, size_t row, size_t cols) {
    size_t gpr = cols >> 5;
    size_t gb = row * gpr;
    for (size_t g = 0; g < gpr; g++) {
        size_t gi = gb + g;
        float s = scagi_f16_to_f32(sc[gi]);
        const uint8_t *p = pk + gi * 16;
        float *op = out + g * 32;
        for (size_t j = 0; j < 16; j++) {
            uint8_t b = p[j];
            op[j * 2]     = (float)((int)(b & 0x0Fu) - 8) * s;
            op[j * 2 + 1] = (float)((int)((b >> 4) & 0x0Fu) - 8) * s;
        }
    }
}

static void layernorm(float *out, const float *x, const uint16_t *w, const uint16_t *b, size_t d) {
    float mean = 0.0f;
    for (size_t i = 0; i < d; i++) mean += x[i];
    mean /= (float)d;
    float var = 0.0f;
    for (size_t i = 0; i < d; i++) { float df = x[i] - mean; var += df * df; }
    float inv = 1.0f / sqrtf(var / (float)d + 1e-5f);
    for (size_t i = 0; i < d; i++) out[i] = ((x[i] - mean) * inv) * scagi_f16_to_f32(w[i]) + scagi_f16_to_f32(b[i]);
}

static void rmsnorm(float *out, const float *x, const uint16_t *w, size_t d) {
    float ss = 0.0f;
    for (size_t i = 0; i < d; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)d + 1e-5f);
    for (size_t i = 0; i < d; i++) out[i] = (x[i] * inv) * scagi_f16_to_f32(w[i]);
}

static float gelu_new(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}
static float sigmoidf_c(float x) { return 1.0f / (1.0f + expf(-x)); }

/* ---------------- Model 1: SGM1 (ScAGI-TinyStories-2.1M Q4_0) ---------------- */
#define ADV_Q4(sc, pk, elems) do { size_t _ng=(elems)/32; sc=(const uint16_t*)(buf+pos); pos+=_ng*2; pk=buf+pos; pos+=_ng*16; } while(0)
#define ADV_F16(ptr, elems)   do { ptr=(const uint16_t*)(buf+pos); pos+=(elems)*2; } while(0)

int scagi_ts2m_init(scagi_ts2m_t *m, const uint8_t *buf, size_t len) {
    if (len < 22 || memcmp(buf, "SGM1", 4) != 0) return -1;
    m->vocab_size = rd_u16(buf + 6);  m->d = rd_u16(buf + 8);
    m->n_layers   = rd_u16(buf + 10); m->n_heads = rd_u16(buf + 12);
    m->ff         = rd_u16(buf + 14); m->max_seq = rd_u16(buf + 16);
    m->eos_id     = rd_u16(buf + 18); m->group_size = rd_u16(buf + 20);
    if (m->n_layers > 12 || m->d > 256 || m->ff > 1024) return -2;
    size_t pos = 22;
    ADV_Q4(m->wte_sc, m->wte_pk, (size_t)m->vocab_size * m->d);
    ADV_F16(m->wpe_f16, (size_t)m->max_seq * m->d);
    for (uint16_t l = 0; l < m->n_layers; l++) {
        ADV_F16(m->layers[l].ln1_w, m->d); ADV_F16(m->layers[l].ln1_b, m->d);
        ADV_Q4(m->layers[l].q_sc, m->layers[l].q_pk, (size_t)m->d * m->d);
        ADV_Q4(m->layers[l].k_sc, m->layers[l].k_pk, (size_t)m->d * m->d);
        ADV_Q4(m->layers[l].v_sc, m->layers[l].v_pk, (size_t)m->d * m->d);
        ADV_Q4(m->layers[l].o_sc, m->layers[l].o_pk, (size_t)m->d * m->d);
        ADV_F16(m->layers[l].o_b, m->d);
        ADV_F16(m->layers[l].ln2_w, m->d); ADV_F16(m->layers[l].ln2_b, m->d);
        ADV_Q4(m->layers[l].fc_sc, m->layers[l].fc_pk, (size_t)m->ff * m->d);
        ADV_F16(m->layers[l].fc_b, m->ff);
        ADV_Q4(m->layers[l].pr_sc, m->layers[l].pr_pk, (size_t)m->d * m->ff);
        ADV_F16(m->layers[l].pr_b, m->d);
    }
    ADV_F16(m->lnf_w, m->d); ADV_F16(m->lnf_b, m->d);
    return (pos == len) ? 0 : -3;
}

void scagi_ts2m_step(const scagi_ts2m_t *m, uint16_t tok, uint16_t pos,
                     float *k_cache, float *v_cache, float *logits_out) {
    float x[256], h[256], q[256], att_out[256], proj[256], mlp[1024], scores[256];
    size_t D = m->d, H = m->n_heads, HD = D / H;
    q4_embed(x, m->wte_sc, m->wte_pk, tok, D);
    for (size_t i = 0; i < D; i++) x[i] += scagi_f16_to_f32(m->wpe_f16[(size_t)pos * D + i]);
    for (size_t l = 0; l < m->n_layers; l++) {
        layernorm(h, x, m->layers[l].ln1_w, m->layers[l].ln1_b, D);
        float *kl = k_cache + l * m->max_seq * D;
        float *vl = v_cache + l * m->max_seq * D;
        q4_matvec(q, h, m->layers[l].q_sc, m->layers[l].q_pk, NULL, D, D);
        q4_matvec(kl + pos * D, h, m->layers[l].k_sc, m->layers[l].k_pk, NULL, D, D);
        q4_matvec(vl + pos * D, h, m->layers[l].v_sc, m->layers[l].v_pk, NULL, D, D);
        for (size_t hd_i = 0; hd_i < H; hd_i++) {
            size_t off = hd_i * HD;
            float max_s = -1e30f;
            for (size_t t = 0; t <= pos; t++) {
                float dot = 0.0f;
                for (size_t j = 0; j < HD; j++) dot += q[off + j] * kl[t * D + off + j];
                scores[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (size_t t = 0; t <= pos; t++) { scores[t] = expf(scores[t] - max_s); sum_e += scores[t]; }
            float inv_s = 1.0f / sum_e;
            for (size_t j = 0; j < HD; j++) att_out[off + j] = 0.0f;
            for (size_t t = 0; t <= pos; t++) {
                float w = scores[t] * inv_s;
                for (size_t j = 0; j < HD; j++) att_out[off + j] += w * vl[t * D + off + j];
            }
        }
        q4_matvec(proj, att_out, m->layers[l].o_sc, m->layers[l].o_pk, m->layers[l].o_b, D, D);
        for (size_t i = 0; i < D; i++) x[i] += proj[i];
        layernorm(h, x, m->layers[l].ln2_w, m->layers[l].ln2_b, D);
        q4_matvec(mlp, h, m->layers[l].fc_sc, m->layers[l].fc_pk, m->layers[l].fc_b, m->ff, D);
        for (size_t i = 0; i < m->ff; i++) mlp[i] = gelu_new(mlp[i]);
        q4_matvec(proj, mlp, m->layers[l].pr_sc, m->layers[l].pr_pk, m->layers[l].pr_b, D, m->ff);
        for (size_t i = 0; i < D; i++) x[i] += proj[i];
    }
    layernorm(h, x, m->lnf_w, m->lnf_b, D);
    q4_matvec(logits_out, h, m->wte_sc, m->wte_pk, NULL, m->vocab_size, D);
}

/* ---------------- Model 2: SGD1 (ScAGI-Dyadic-O1 Q4_0) ---------------- */
int scagi_dyadic_init(scagi_dyadic_t *m, const uint8_t *buf, size_t len) {
    if (len < 20 || memcmp(buf, "SGD1", 4) != 0) return -1;
    m->vocab_size = rd_u16(buf + 6);  m->d_emb = rd_u16(buf + 8);
    m->d          = rd_u16(buf + 10); m->n_layers = rd_u16(buf + 12);
    m->ff         = rd_u16(buf + 14); m->eos_id = rd_u16(buf + 16);
    m->group_size = rd_u16(buf + 18);
    size_t pos = 20;
    ADV_Q4(m->wte_sc, m->wte_pk, (size_t)m->vocab_size * m->d_emb);
    ADV_Q4(m->up_sc, m->up_pk, (size_t)m->d * m->d_emb);
    for (uint16_t l = 0; l < m->n_layers; l++) {
        ADV_F16(m->layers[l].n1_w, m->d);
        ADV_Q4(m->layers[l].in_sc, m->layers[l].in_pk, (size_t)(4 * m->d) * m->d);
        ADV_F16(m->layers[l].in_b, 4 * m->d);
        ADV_Q4(m->layers[l].out_sc, m->layers[l].out_pk, (size_t)m->d * m->d);
        ADV_F16(m->layers[l].out_b, m->d);
        ADV_F16(m->layers[l].n2_w, m->d);
        ADV_Q4(m->layers[l].fu_sc, m->layers[l].fu_pk, (size_t)m->ff * m->d);
        ADV_F16(m->layers[l].fu_b, m->ff);
        ADV_Q4(m->layers[l].fd_sc, m->layers[l].fd_pk, (size_t)m->d * m->ff);
        ADV_F16(m->layers[l].fd_b, m->d);
    }
    ADV_F16(m->lnf_w, m->d);
    ADV_Q4(m->dn_sc, m->dn_pk, (size_t)m->d_emb * m->d);
    return (pos == len) ? 0 : -3;
}

void scagi_dyadic_step(const scagi_dyadic_t *m, uint16_t tok,
                       float *sf_state, float *ss_state, float *logits_out) {
    float emb[128], x[256], h[256], u[1024], mix[256], proj[256], mlp[512];
    size_t D = m->d, DE = m->d_emb;
    q4_embed(emb, m->wte_sc, m->wte_pk, tok, DE);
    q4_matvec(x, emb, m->up_sc, m->up_pk, NULL, D, DE);
    for (size_t l = 0; l < m->n_layers; l++) {
        rmsnorm(h, x, m->layers[l].n1_w, D);
        q4_matvec(u, h, m->layers[l].in_sc, m->layers[l].in_pk, m->layers[l].in_b, 4 * D, D);
        float *sf = sf_state + l * D;
        float *ss = ss_state + l * D;
        for (size_t i = 0; i < D; i++) {
            float v = u[i];
            float af = sigmoidf_c(u[D + i]);
            float as = sigmoidf_c(u[2 * D + i]);
            float go = u[3 * D + i];
            sf[i] = af * sf[i] + (1.0f - af) * v;
            ss[i] = as * ss[i] + (1.0f - as) * v;
            mix[i] = (go * sigmoidf_c(go)) * (0.5f * (sf[i] + ss[i]));
        }
        q4_matvec(proj, mix, m->layers[l].out_sc, m->layers[l].out_pk, m->layers[l].out_b, D, D);
        for (size_t i = 0; i < D; i++) x[i] += proj[i];
        rmsnorm(h, x, m->layers[l].n2_w, D);
        q4_matvec(mlp, h, m->layers[l].fu_sc, m->layers[l].fu_pk, m->layers[l].fu_b, m->ff, D);
        for (size_t i = 0; i < m->ff; i++) mlp[i] = mlp[i] * sigmoidf_c(mlp[i]);
        q4_matvec(proj, mlp, m->layers[l].fd_sc, m->layers[l].fd_pk, m->layers[l].fd_b, D, m->ff);
        for (size_t i = 0; i < D; i++) x[i] += proj[i];
    }
    rmsnorm(h, x, m->lnf_w, D);
    q4_matvec(emb, h, m->dn_sc, m->dn_pk, NULL, DE, D);
    q4_matvec(logits_out, emb, m->wte_sc, m->wte_pk, NULL, m->vocab_size, DE);
}

/* ---------------- Model 3: SGC1 (AGI Counts Flash Table) ---------------- */
int scagi_counts_init(scagi_counts_t *m, const uint8_t *buf, size_t len) {
    if (len < 16 || memcmp(buf, "SGC1", 4) != 0) return -1;
    m->vocab_size = rd_u16(buf + 6);
    m->top_k      = rd_u16(buf + 8);
    m->eos_id     = rd_u16(buf + 10);
    m->table_size = rd_u32(buf + 12);
    size_t uni_off = 16;
    size_t sl_off = uni_off + (size_t)m->vocab_size * 4;
    if (sl_off + (size_t)m->table_size * 20 > len) return -2;
    m->unigram = (const float *)(buf + uni_off);
    m->slots = buf + sl_off;
    return 0;
}

static void ctx_hash_lo_hi(uint32_t ord, const uint16_t *t, uint32_t *out_h1, uint64_t *out_k64) {
    uint32_t h1 = 2166136261u;
    uint32_t h2 = 33554467u;
    h1 = (h1 ^ ord) * 16777619u;
    h2 = (h2 ^ (ord * 131u)) * 2246822519u;
    for (uint32_t i = 0; i < ord; i++) {
        uint32_t lo_b = (uint32_t)(t[i] & 0xFFu);
        uint32_t hi_b = (uint32_t)((t[i] >> 8) & 0xFFu);
        h1 = (h1 ^ lo_b) * 16777619u;
        h1 = (h1 ^ hi_b) * 16777619u;
        h2 = (h2 ^ hi_b) * 2246822519u;
        h2 = (h2 ^ lo_b) * 2246822519u;
    }
    uint64_t k64 = ((uint64_t)h2 << 32) | (uint64_t)h1;
    if (k64 == 0) k64 = 1;
    *out_h1 = h1;
    *out_k64 = k64;
}

void scagi_counts_predict(const scagi_counts_t *m, const uint16_t *hist, size_t hl, float *probs) {
    for (size_t i = 0; i < m->vocab_size; i++) probs[i] = m->unigram[i] * 0.01f;
    static const uint32_t ORDERS[8] = {10, 8, 6, 5, 4, 3, 2, 1};
    static const float W[8] = {1.80f, 1.40f, 0.90f, 0.65f, 0.45f, 0.28f, 0.14f, 0.05f};
    uint32_t mask = m->table_size - 1u;
    for (int oi = 0; oi < 8; oi++) {
        uint32_t ord = ORDERS[oi];
        if (hl < ord) continue;
        const uint16_t *kt = hist + (hl - ord);
        int ok = 1;
        for (uint32_t i = 0; i < ord; i++) if (kt[i] == m->eos_id) ok = 0;
        if (!ok) continue;
        uint32_t h1 = 0;
        uint64_t k64 = 0;
        ctx_hash_lo_hi(ord, kt, &h1, &k64);
        uint32_t slot = h1 & mask;
        for (int p = 0; p < 64; p++) {
            const uint8_t *s = m->slots + (size_t)slot * 20;
            uint64_t kv = rd_u64(s);
            if (kv == 0) break;
            if (kv == k64) {
                for (int j = 0; j < 4; j++) {
                    uint8_t pq = s[16 + j];
                    if (pq > 0) {
                        uint16_t tid = rd_u16(s + 8 + j * 2);
                        if (tid < m->vocab_size) probs[tid] += W[oi] * ((float)pq / 255.0f);
                    }
                }
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
    float sum = 0.0f;
    for (size_t i = 0; i < m->vocab_size; i++) sum += probs[i];
    if (sum > 0.0f) { float inv = 1.0f / sum; for (size_t i = 0; i < m->vocab_size; i++) probs[i] *= inv; }
}

/* ---------------- Flagship Model 4: SGM3 (GPT-Neo Q3_0 group-64) ---------------- */
static void q3_embed_row(float *out, const uint16_t *sc, const uint8_t *pk, uint16_t row, size_t cols) {
    size_t gpr = cols >> 6;
    size_t g_base = (size_t)row * gpr;
    for (size_t g = 0; g < gpr; g++) {
        float s = scagi_f16_to_f32(sc[g_base + g]);
        const uint8_t *p = pk + (g_base + g) * 24;
        float *o = out + (g << 6);
        for (size_t c = 0; c < 8; c++) {
            uint32_t bits = (uint32_t)p[c*3] | ((uint32_t)p[c*3+1] << 8) | ((uint32_t)p[c*3+2] << 16);
            size_t wo = c << 3;
            o[wo]   = (float)((int)(bits & 7u) - 4) * s;
            o[wo+1] = (float)((int)((bits >> 3) & 7u) - 4) * s;
            o[wo+2] = (float)((int)((bits >> 6) & 7u) - 4) * s;
            o[wo+3] = (float)((int)((bits >> 9) & 7u) - 4) * s;
            o[wo+4] = (float)((int)((bits >> 12) & 7u) - 4) * s;
            o[wo+5] = (float)((int)((bits >> 15) & 7u) - 4) * s;
            o[wo+6] = (float)((int)((bits >> 18) & 7u) - 4) * s;
            o[wo+7] = (float)((int)((bits >> 21) & 7u) - 4) * s;
        }
    }
}

static void q3_matvec(float *out, const float *x, const uint16_t *sc, const uint8_t *pk,
                      const uint16_t *bias, size_t rows, size_t cols) {
    size_t gpr = cols >> 6;
    for (size_t r = 0; r < rows; r++) {
        float acc = bias ? scagi_f16_to_f32(bias[r]) : 0.0f;
        size_t g_base = r * gpr;
        for (size_t g = 0; g < gpr; g++) {
            float s = scagi_f16_to_f32(sc[g_base + g]);
            const uint8_t *p = pk + (g_base + g) * 24;
            const float *xg = x + (g << 6);
            float dot = 0.0f;
            for (size_t c = 0; c < 8; c++) {
                uint32_t bits = (uint32_t)p[c*3] | ((uint32_t)p[c*3+1] << 8) | ((uint32_t)p[c*3+2] << 16);
                const float *xw = xg + (c << 3);
                dot += (float)((int)(bits & 7u) - 4) * xw[0]
                     + (float)((int)((bits >> 3) & 7u) - 4) * xw[1]
                     + (float)((int)((bits >> 6) & 7u) - 4) * xw[2]
                     + (float)((int)((bits >> 9) & 7u) - 4) * xw[3]
                     + (float)((int)((bits >> 12) & 7u) - 4) * xw[4]
                     + (float)((int)((bits >> 15) & 7u) - 4) * xw[5]
                     + (float)((int)((bits >> 18) & 7u) - 4) * xw[6]
                     + (float)((int)((bits >> 21) & 7u) - 4) * xw[7];
            }
            acc += dot * s;
        }
        out[r] = acc;
    }
}

static void take_q3(const uint8_t *buf, size_t *pos, size_t n_elem, const uint16_t **sc, const uint8_t **pk) {
    size_t ng = n_elem >> 6;
    *sc = (const uint16_t *)(buf + *pos); *pos += ng * 2;
    *pk = buf + *pos; *pos += ng * 24;
}

int scagi_ts7m_init(scagi_ts2m_t *m, const uint8_t *buf, size_t len) {
    if (len < 22 || memcmp(buf, "SGM3", 4) != 0) return -1;
    m->vocab_size = rd_u16(buf + 6);
    m->d          = rd_u16(buf + 8);
    m->n_layers   = rd_u16(buf + 10);
    m->n_heads    = rd_u16(buf + 12);
    m->ff         = rd_u16(buf + 14);
    m->max_seq    = rd_u16(buf + 16);
    m->eos_id     = rd_u16(buf + 18);
    m->group_size = rd_u16(buf + 20);
    if (m->group_size != 64 || m->n_layers > 12) return -2;
    m->raw = buf; m->raw_len = len;
    size_t pos = 22;
    size_t D = m->d, FF = m->ff;
    take_q3(buf, &pos, (size_t)m->vocab_size * D, &m->wte_sc, &m->wte_pk);
    m->wpe_f16 = (const uint16_t *)(buf + pos); pos += (size_t)m->max_seq * D * 2;
    for (size_t l = 0; l < m->n_layers; l++) {
        m->layers[l].ln1_w = (const uint16_t *)(buf + pos); pos += D * 2;
        m->layers[l].ln1_b = (const uint16_t *)(buf + pos); pos += D * 2;
        take_q3(buf, &pos, D * D, &m->layers[l].q_sc, &m->layers[l].q_pk);
        take_q3(buf, &pos, D * D, &m->layers[l].k_sc, &m->layers[l].k_pk);
        take_q3(buf, &pos, D * D, &m->layers[l].v_sc, &m->layers[l].v_pk);
        take_q3(buf, &pos, D * D, &m->layers[l].o_sc, &m->layers[l].o_pk);
        m->layers[l].o_b = (const uint16_t *)(buf + pos); pos += D * 2;
        m->layers[l].ln2_w = (const uint16_t *)(buf + pos); pos += D * 2;
        m->layers[l].ln2_b = (const uint16_t *)(buf + pos); pos += D * 2;
        take_q3(buf, &pos, FF * D, &m->layers[l].fc_sc, &m->layers[l].fc_pk);
        m->layers[l].fc_b = (const uint16_t *)(buf + pos); pos += FF * 2;
        take_q3(buf, &pos, D * FF, &m->layers[l].pr_sc, &m->layers[l].pr_pk);
        m->layers[l].pr_b = (const uint16_t *)(buf + pos); pos += D * 2;
    }
    m->lnf_w = (const uint16_t *)(buf + pos); pos += D * 2;
    m->lnf_b = (const uint16_t *)(buf + pos); pos += D * 2;
    return (pos == len) ? 0 : -3;
}

void scagi_ts7m_step(const scagi_ts2m_t *m, uint16_t tok, uint16_t pos,
                     float *k_cache, float *v_cache, float *logits_out) {
    size_t D = m->d, H = m->n_heads, hd = D / H, FF = m->ff, MS = m->max_seq;
    float x[256], h[256], q[256], y[256], o[256], mlp[1024], att[256];
    q3_embed_row(x, m->wte_sc, m->wte_pk, tok, D);
    const uint16_t *wpe_r = m->wpe_f16 + (size_t)pos * D;
    for (size_t i = 0; i < D; i++) x[i] += scagi_f16_to_f32(wpe_r[i]);
    for (size_t l = 0; l < m->n_layers; l++) {
        layernorm(h, x, m->layers[l].ln1_w, m->layers[l].ln1_b, D);
        float *kl = k_cache + l * MS * D;
        float *vl = v_cache + l * MS * D;
        q3_matvec(q, h, m->layers[l].q_sc, m->layers[l].q_pk, NULL, D, D);
        q3_matvec(kl + (size_t)pos * D, h, m->layers[l].k_sc, m->layers[l].k_pk, NULL, D, D);
        q3_matvec(vl + (size_t)pos * D, h, m->layers[l].v_sc, m->layers[l].v_pk, NULL, D, D);
        for (size_t hi = 0; hi < H; hi++) {
            size_t ho = hi * hd;
            float maxs = -1e30f;
            for (size_t t = 0; t <= pos; t++) {
                float s = 0.0f;
                const float *kt = kl + t * D + ho;
                for (size_t j = 0; j < hd; j++) s += q[ho + j] * kt[j];
                att[t] = s;
                if (s > maxs) maxs = s;
            }
            float se = 0.0f;
            for (size_t t = 0; t <= pos; t++) { att[t] = expf(att[t] - maxs); se += att[t]; }
            float inv = 1.0f / se;
            for (size_t j = 0; j < hd; j++) {
                float acc = 0.0f;
                for (size_t t = 0; t <= pos; t++) acc += (att[t] * inv) * vl[t * D + ho + j];
                y[ho + j] = acc;
            }
        }
        q3_matvec(o, y, m->layers[l].o_sc, m->layers[l].o_pk, m->layers[l].o_b, D, D);
        for (size_t i = 0; i < D; i++) x[i] += o[i];
        layernorm(h, x, m->layers[l].ln2_w, m->layers[l].ln2_b, D);
        q3_matvec(mlp, h, m->layers[l].fc_sc, m->layers[l].fc_pk, m->layers[l].fc_b, FF, D);
        for (size_t i = 0; i < FF; i++) mlp[i] = gelu_new(mlp[i]);
        q3_matvec(o, mlp, m->layers[l].pr_sc, m->layers[l].pr_pk, m->layers[l].pr_b, D, FF);
        for (size_t i = 0; i < D; i++) x[i] += o[i];
    }
    layernorm(h, x, m->lnf_w, m->lnf_b, D);
    q3_matvec(logits_out, h, m->wte_sc, m->wte_pk, NULL, m->vocab_size, D);
}
