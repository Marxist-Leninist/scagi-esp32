# ScAGI-PocketQA-2.1M (ESP32-Pro v6) — Formal Rattle Proof Scope & Boundaries

This document states **exactly what is formally proved**, **what is empirically verified**, and **what remains outside the theorem checker** for `ScAGI-PocketQA-2.1M` (`esp32-pro/pocket_qa/`).

## 1. Formally Proved in Rattle + AnTT (ZERO `--unproved`)
All contracts in `esp32_pocket_qa_contracts.rt` and theorems in `Esp32PocketQaBounds.antt` / `Lib.antt` are verified through the full Rattle standalone pipeline (`rattle theorem RC=0`, `rattle typing RC=0`, unconditional `rattle verdict RC=0` producing executable `esp32_pocket_qa.elf` with `RC=0` and **zero `--unproved` flags**), plus **6/6 targeted adversarial negative mutants rejected (`RC=1`)**:

1. **4 MiB Winbond W25Q32 SPI Flash layout (`pocket_qa_flash_layout_check`, `pocket-qa-flash-budget-ok`):**
   `65,536 B (boot/NVS) + 921,600 B (ESP-IDF/TFT app) + 46,349 B (r50k_base tok) + 905,750 B (ScAGI-PocketQA-2.1M SGM3 Q3_0-g64) = 1,939,235 B <= 4,194,304 B`, proving **`2,255,069 B` (`2.15 MiB`) Flash slack**.
2. **320 KiB ESP32-WROOM-32 DRAM admission (`pocket_qa_dram_wifi_fullctx_check`, `pocket-qa-dram-wifi-ctx64-ok`, `pocket-qa-dram-wifioff-fullctx128-ok`):**
   - **Wi-Fi + TFT ON (`176,128 B`) + `16,384 B` frag reserve at `ctx=64` (INT4 KV):** `65,536 + 21,760 = 87,296 B` model DRAM → **`+47,872 B` (`+46.75 KiB`) free heap**.
   - **Wi-Fi OFF (`98,304 B`) + `16,384 B` frag reserve at FULL `ctx=128` (INT4 KV):** `131,072 + 22,016 = 153,088 B` model DRAM → **`+59,904 B` (`+58.50 KiB`) free heap**.
3. **Q3_0 group-64 integer dot-product overflow-freedom & exact stride (`pocket_qa_q3_block_bounds`, `pocket-qa-q3-i16-no-overflow`, `pocket-qa-q3-stride-eq`, `pocket-qa-q3-size-bound`):**
   Worst-case int16 dot magnitude `64 * 4 * 127 = 32,512 <= 32,767 (i16::MAX)`; exact `2 + 24 = 26 B` per 64-weight group; parametric monotonicity `ng <= 65,536 => ng * 26 <= 1,703,936 B`.
4. **Grounded Q&A prompt window partition (`pocket_qa_window_bounds`, `pocket-qa-window-fit`):**
   `ctx_toks + q_toks + ans_toks <= max_seq = 128` (`84 + 24 + 20 = 128`).
5. **Bi-directional Confidence-Abstention Gate (`pocket_qa_abstention_gate`, `pocket-qa-margin-sound`):**
   Proves full `iff` refusal/admission invariants over Q16 fixed-point probabilities `(p1_q16, p2_q16, tau_q16, min_margin_q16)`: native abstention (`native_abstain == 1`) can **never** be overridden, low top-1 probability (`p1_q16 < tau_q16`) or low top-1/top-2 margin (`p1_q16 - p2_q16 < min_margin_q16`) always abstains, and ungrounded (`grounded == 0`) queries with `p1_q16 < 58,982 (0.90)` always abstain.
6. **SPI Flash XIP partition bounds guard (`pocket_qa_xip_read_guard`):**
   Proves `rel_off + read_len <= part_size <=> result == 1` with zero unsigned wraparound.

## 2. Empirically Verified (Measured, Not Theorem-Proved)
- **Live GPU training finite-norm guard:** Rattle-compiled `sm_75` PTX kernel `db_gpu_finite_norm_sq` (`db_kernels_v2.ptx`, `sha256: 491f5bf1...`) executed directly via `libcuda.so.1` on every training step on physical GTX 1650 (`sm_75`) to check gradient finiteness before optimizer updates.
- **4-Way Exact Numerical Parity:** `PyTorch Q3_0 == Pure Rattle Native HW Emulator (libscagi_esp32_hw_emu.so) == Portable C11 Firmware (libscagi_esp32_c.so) == Browser JS (engine.js)` (`5/5` bit-exact argmax, `max_abs < 1e-4`).
- **Frozen Document-Disjoint Held-Out Evaluation:** 900-example `test_sub.json` (`sha256: 19c9f3f6...`) spanning real public `SQuAD v2`, `BoolQ`, `Dolly-15k`, `Everyday Conversations`, and ungrounded fact-traps, compared head-to-head against Dot's `TinyStories 260K GPU dialogue fine-tune` and `ScAGI-TS-7.4M v3`.

## 3. Explicit Scope Limits (Outside Formal Proof)
- **No physical ESP32-WROOM-32 board was flashed** in this run; SPI XIP cache hit rates, DRAM heap reservations, and 1-core / 2-core tok/s numbers come from our Pure Rattle hardware emulator (`libscagi_esp32_hw_emu.so`, compiled `-O3 --no-fallback`) rather than on-board silicon probes.
- **Runtime engines outside the theorem checker:** PyTorch/CUDA/cuBLAS, `libscagi_esp32_hw_emu.so` (which links without full end-to-end FP32 verification of every transcendental op), `scagi_esp32_pro.c`, and browser JS `engine.js` are verified by 4-way differential testing, not whole-program formal proofs.
- **Model capability boundary:** A 2.12M-parameter (`884.5 KiB` Q3_0) transformer is designed for **short-context grounded reading comprehension, binary verification (`BoolQ`), short chat, and honest abstention** within its 128-token window — **not** open-book world-encyclopedia recall or multi-paragraph reasoning.
