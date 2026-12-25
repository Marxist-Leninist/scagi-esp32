# ScAGI ESP32-Pro — OpenAI `r50k_base` + Rattle-Verified Offline LLMs for Stock $5 ESP32

**Live Interactive Offline Playground (runs directly on the exact ESP32 Flash `.bin` files in your browser):**
**[https://zqx.lat/scagi-esp32/](https://zqx.lat/scagi-esp32/)**

`esp32-pro/` delivers **three genuinely stock-ESP32-sized (4 MB Flash, 520 KB SRAM, zero PSRAM) language models** sharing a single **45.3 KiB lossless OpenAI GPT-2 `r50k_base` BPE tokenizer** (`V = 4096`, cross-verified 4,096/4,096 tokens byte-for-byte against official `tiktoken`), **formally proved Rattle Flash/SRAM/Q4_0 overflow contracts**, **pure Rattle `-O3 --no-fallback` native inference kernels**, **portable C11 + ESP32-2432S028R ("Cheap Yellow Display") ILI9341 firmware with passive Wi-Fi RF aurora telemetry**, and **4-way `< 1e-5` bit-level parity** across PyTorch, pure Rattle native, C11, and client-side browser JS.

## Model Suite & Frozen Pure TinyStories Held-Out Test Results

All three models were evaluated on the exact same strictly SHA-256-disjoint pure `TinyStoriesV2-GPT4` held-out test split (`cdla-sharing-1.0`, zero dialogue leakage into validation/test).

| Model | Architecture | Tokenizer | Flash Binary | ESP32 SRAM State | Frozen Test BPB | Frozen Test PPL | Top-1 Acc |
|---|---|---|---:|---|---:|---:|---:|
| **ScAGI-TinyStories-2.1M (Q4_0)** | 8L GPT-Neo `D=128 H=16 FF=512` (RTX 2060 fine-tuned + QAT from `roneneldan/TinyStories-3M`) | OpenAI `r50k_base` `V=4096` | **1,204.5 KiB** (`1.18 MiB`) | 128 KB INT4 KV (`ctx=128`) | **0.8278** | **6.479** | **56.37%** |
| **ScAGI-Dyadic-O1-874K (Q4_0)** | 4L Dual-Timescale Gated-Dyadic Recurrent (`D=128 d_emb=64 FF=256`, distilled + QAT on RTX 2060) | OpenAI `r50k_base` `V=4096` | **487.3 KiB** | **4 KB O(1)** (zero KV cache) | **0.9810** | **9.154** | **49.87%** |
| **ScAGI-Counts-Dialogue** | Variable-Order 1..10 Dual-FNV-1a-64 Open-Addressing Flash Table (`24,000` contexts, 0 matmuls) | OpenAI `r50k_base` `V=4096` | **656.0 KiB** | **< 2 KB O(1)** (0 matmuls) | **1.7500** | **54.058** | **37.67%** |
| **Shared Tokenizer (`SGTK`)** | Exact closed prefix of OpenAI `r50k_base` (256 raw bytes + first 3,840 official merges, 100% lossless UTF-8) | `tiktoken` verified 4096/4096 | **45.3 KiB** | Stack-only scratch | — | — | — |

> **Hardware Honesty Statement:** All weights, QAT quantization, held-out TinyStories evaluations, formal Rattle proofs, and 4-way host/browser parity checks (`max_abs < 1e-5`) are measured and reproducible. No physical ESP32-2432S028R board has been flashed yet, so physical ESP32 tok/s is not claimed until measured on hardware.

## Formal Rattle Verification & 4-Way Parity

- **Formal Theorems (`rattle/Esp32Bounds.antt` + `rattle/esp32_contracts.rt`)**: passed `rattle theorem` (`rc=0`) and `rattle typing` (`rc=0`):
  - Proves Transformer `O(L)` KV cache is not `O(1)`, whereas Dual-Timescale Dyadic & AGI Counts are strictly `O(1)`.
  - Proves Q4_0 group-32 dot-product MAC bound `32 × 7 × 127 = 28,448 < 32,767` (zero int16 overflow).
  - Proves exact 4 MB Flash & 520 KB SRAM budgets with slack, and lossless OpenAI `r50k_base` byte-fallback bounds.
  - **4/4 targeted negative mutants rejected** (`mutant_flash_overflow`, `mutant_q4_overflow`, `mutant_sram_breach`, `mutant_vocab_oob`).
- **Pure Rattle Native Inference (`rattle/scagi_esp32_rattle.rt`)**: compiled with `-O3 --no-fallback` (zero C/libm fallback).
- **4-Way Parity (`benchmarks/qual_receipt.json`)** across all 4 reference prompts (`M1`, `M2`, `M3`, tokenizer):
  - `tiktoken r50k_base`: **4,096/4,096** exact byte-level token match.
  - **C11 Portable**: `4/4` tokenizer, `4/4` argmax on M1 (`9.54e-6`, `268.5 tok/s` x86_64), M2 (`5.72e-6`, `874.4 tok/s`), M3 (`7.56e-6`, `73,678 tok/s`).
  - **Pure Rattle Native (`-O3 --no-fallback`)**: `4/4` argmax on M1 (`7.63e-6`, `190.3 tok/s` x86_64), M2 (`7.63e-6`, `747.0 tok/s`), M3 (`7.56e-6`, `48,796 tok/s`).
  - **Browser Client-Side JS (`web/engine.js`)**: `4/4` tokenizer, `4/4` argmax on M1 (`6.85e-6`, `129.4 tok/s` Node v22), M2 (`6.79e-6`, `331.7 tok/s`), M3 (`4.83e-7`, `15,248 tok/s`).

## Directory Layout
- `weights/` — Ready-to-flash ESP32 binaries (`tok_r50k_4096.bin`, `scagi_ts2m_q4.bin`, `scagi_dyadic_q4.bin`, `scagi_counts_r50k.bin`)
- `rattle/` — Formal Rattle proofs (`Esp32Bounds.antt`, `esp32_contracts.rt`) & pure native inference (`scagi_esp32_rattle.rt`)
- `firmware/` — Portable C11 inference engine (`scagi_esp32_pro.{h,c}`) & ESP32-2432S028R CYD ILI9341 + Wi-Fi RF aurora firmware (`scagi_cyd_firmware.c`)
- `web/` — Self-contained zero-dependency browser playground & CYD 320×240 simulator (live at `https://zqx.lat/scagi-esp32/`)
- `benchmarks/` — Frozen held-out metrics (`benchmark_report.json`), parity fixtures (`parity_fixtures.json`), and 4-way qualification receipt (`qual_receipt.json`)
- `tools/` — Reproducible GPU training, QAT quantization, AGI Counts builder, and 4-way qualification scripts
