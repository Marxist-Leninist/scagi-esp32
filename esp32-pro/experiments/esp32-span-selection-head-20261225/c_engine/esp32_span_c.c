#include <stdint.h>

/* ScAGI ESP32-Pro Learned Span-Selection Head — C11 -O3 -Werror Reference Decoder. */

uint64_t sg_esp32_span_valid_c(
    uint64_t c_start, uint64_t c_end, uint64_t seq_len,
    uint64_t max_span, uint64_t s, uint64_t e
) {
    if (seq_len > 128u || c_end <= c_start || c_end > seq_len || max_span == 0u || max_span > 32u) {
        return 0u;
    }
    if (s < c_start || e < s || e >= c_end || (e - s + 1u) > max_span) {
        return 0u;
    }
    return 1u;
}

uint64_t sg_esp32_abstain_decide_c(
    uint64_t has_span, uint64_t best_span_off, uint64_t abstain_off, uint64_t tau_off
) {
    if (has_span != 1u) return 0u;
    return (best_span_off > abstain_off + tau_off) ? 1u : 0u;
}

uint64_t sg_esp32_span_budget_ok_c(
    uint64_t backbone_flash, uint64_t head_flash, uint64_t flash_cap,
    uint64_t dram_base, uint64_t span_scratch, uint64_t dram_cap
) {
    if (backbone_flash + head_flash > flash_cap) return 0u;
    if (dram_base + span_scratch > dram_cap) return 0u;
    return 1u;
}

/* Exact O(T * max_span) integer span argmax for ESP32 firmware (zero heap allocations). */
int32_t sg_esp32_select_span_c(
    const int32_t *start_q8,
    const int32_t *end_q8,
    uint32_t seq_len,
    uint32_t c_start,
    uint32_t c_end,
    uint32_t max_span,
    int32_t abstain_q8,
    int32_t tau_q8,
    uint32_t *out_s,
    uint32_t *out_e,
    int32_t *out_best_q8
) {
    if (seq_len > 128u || c_end <= c_start || c_end > seq_len || max_span == 0u || max_span > 32u) {
        *out_s = 0u; *out_e = 0u; *out_best_q8 = -32768;
        return 0; /* ABSTAIN */
    }
    int32_t best = -2147483647;
    uint32_t bs = c_start, be = c_start;
    int found = 0;
    for (uint32_t s = c_start; s < c_end; ++s) {
        uint32_t lim = s + max_span;
        if (lim > c_end) lim = c_end;
        for (uint32_t e = s; e < lim; ++e) {
            int32_t sc = start_q8[s] + end_q8[e];
            if (!found || sc > best) {
                best = sc; bs = s; be = e; found = 1;
            }
        }
    }
    *out_s = bs;
    *out_e = be;
    *out_best_q8 = best;
    /* Map into shifted non-negative Rattle domain [0..131072] */
    int64_t best_off = (int64_t)best + 65536;
    int64_t abs_off  = (int64_t)abstain_q8 + 32768;
    int64_t t_off    = (int64_t)tau_q8 + 32768;
    if (best_off < 0) best_off = 0;
    if (abs_off < 0) abs_off = 0;
    if (t_off < 0) t_off = 0;
    return (int32_t)sg_esp32_abstain_decide_c(
        (uint64_t)found, (uint64_t)best_off, (uint64_t)abs_off, (uint64_t)t_off
    );
}
