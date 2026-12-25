# ScAGI ESP32-Pro — OpenAI `r50k_base` + Rattle-Verified Offline LLMs for Stock $5 ESP32

**Live Interactive Offline Playground (runs directly on all 4 exact ESP32 Flash `.bin` files in your browser):**
**[https://zqx.lat/scagi-esp32/](https://zqx.lat/scagi-esp32/)**

`esp32-pro/` delivers **four genuinely stock-ESP32-sized (4 MB Flash, 520 KB SRAM, zero PSRAM) language models** — headlined by a **7.39M-parameter Q3_0-g64 flagship (28.4× larger than Lukas's 260K!)** packed into **2.946 MiB Flash** (`133.7 KiB` slack inside 4.00 MiB Flash!) — all sharing a single **45.3 KiB lossless OpenAI GPT-2 `r50k_base` BPE tokenizer** (`V = 4096`, cross-verified 4,096/4,096 tokens byte-for-byte against official `tiktoken`), **formally proved Rattle Flash/SRAM/Q3_0/Q4_0 overflow contracts**, **pure Rattle `-O3 --no-fallback` native inference kernels**, **portable C11 (`-Werror`) + ESP32-2432S028R ("Cheap Yellow Display") ILI9341 firmware with passive Wi-Fi RF aurora telemetry**, and **4-way `< 1e-5` bit-level parity** across PyTorch, pure Rattle native, C11, and client-side browser JS.

## Model Suite & Frozen Pure TinyStories Held-Out Test Results

All four models were evaluated on the exact same strictly SHA-256-disjoint pure `TinyStoriesV2-GPT4` held-out test split (`cdla-sharing-1.0`, zero dialogue leakage into validation/test).

| Model | Architecture | Tokenizer | Flash Binary | ESP32 SRAM State | Frozen Test BPB | Frozen Test PPL | Top-1 Acc |
|---|---|---|---:|---|---:|---:|---:|
| **1. ScAGI-TinyStories-7.4M (Q3_0 Flagship)** | 8L GPT-Neo `D=256 H=16 FF=1024` (RTX 2060 fine-tuned + 800-step Q3_0 QAT from `roneneldan/TinyStories-8M`, **28.4× 260K**) | OpenAI `r50k_base` `V=4096` | **3,017.0 KiB** (`2.95 MiB`) | 128 KB INT4 KV (`ctx=64`) | **0.7515** | **5.453** | **59.34%** |
| **2. ScAGI-TinyStories-2.1M (Q4_0)** | 8L GPT-Neo `D=128 H=16 FF=512` (RTX 2060 fine-tuned + Q4_0 QAT from `roneneldan/TinyStories-3M`, **8.2× 260K**) | OpenAI `r50k_base` `V=4096` | **1,204.5 KiB** (`1.18 MiB`) | 128 KB INT4 KV (`ctx=128`) | **0.8278** | **6.479** | **56.37%** |
| **3. ScAGI-Dyadic-O1-874K (Q4_0)** | 4L Dual-Timescale Gated-Dyadic Recurrent (`D=128 d_emb=64 FF=256`, distilled + QAT on RTX 2060, zero attention) | OpenAI `r50k_base` `V=4096` | **487.3 KiB** | **4 KB O(1)** (zero KV cache) | **0.9810** | **9.154** | **49.87%** |
| **4. ScAGI-Counts-Dialogue (v2)** | Variable-Order 1..10 Dual-FNV-1a-64 Open-Addressing Flash Table (`24,000` contexts, 0 matmuls) | OpenAI `r50k_base` `V=4096` | **656.0 KiB** | **< 2 KB O(1)** (0 matmuls) | **1.7500** | **54.058** | **37.67%** |
| **Shared Tokenizer (`SGTK`)** | Exact closed prefix of OpenAI `r50k_base` (256 raw bytes + first 3,840 official merges, 100% lossless UTF-8) | `tiktoken` verified 4096/4096 | **45.3 KiB** | Stack-only scratch | — | — | — |

> **Hardware Honesty Statement:** All weights, QAT quantization, held-out TinyStories evaluations, formal Rattle proofs, and 4-way host/browser parity checks (`max_abs < 1e-5`) are measured and reproducible. No physical ESP32-2432S028R board has been flashed yet, so physical ESP32 tok/s is not claimed until measured on hardware.

## Formal Rattle Verification & 4-Way Parity (All 4 Models × All 4 Engines)

- **Formal Theorems (`rattle/Esp32Bounds.antt` + `rattle/esp32_contracts.rt`)**: passed `rattle theorem` (`rc=0`) and `rattle typing` (`rc=0`):
  - Proves Transformer `O(L)` KV cache is not `O(1)`, whereas Dual-Timescale Dyadic & AGI Counts are strictly `O(1)`.
  - Proves zero int16 overflow for BOTH **Q4_0 group-32** (`32 × 7 × 127 = 28,448 < 32,767`) AND **Q3_0 group-64** (`64 × 4 × 127 = 32,512 < 32,767`).
  - Proves exact 4 MB Flash (`4,057,379 B <= 4,194,304 B` for 7.39M Q3_0 + 45.3 KiB tokenizer + 900 KiB firmware = `136,925 B` slack!) & 520 KB SRAM budgets, plus lossless OpenAI `r50k_base` byte-fallback bounds.
  - **5/5 targeted negative mutants rejected** (`mutant_flash_overflow`, `mutant_q4_overflow`, `mutant_q3_overflow`, `mutant_sram_breach`, `mutant_vocab_oob`).
- **Pure Rattle Native Inference (`rattle/scagi_esp32_rattle.rt`)**: compiled with `-O3 --no-fallback` (zero C/libm fallback), matching C11 at **98.2% of GCC `-O3` speed on 7.4M Q3_0 (`88.0` vs `89.6 tok/s`)**!
- **4-Way Parity (`benchmarks/qual_receipt.json`)** across all 4 reference prompts:
  - `tiktoken r50k_base`: **4,096/4,096** exact byte-level token match.
  - **C11 Portable (`-O3 -Werror`)**: `4/4` tokenizer; M4 7.4M Q3 (`8.82e-6`, `89.6 tok/s`), M1 2.1M Q4 (`9.54e-6`, `296.3 tok/s`), M2 Dyadic (`5.72e-6`, `759.1 tok/s`), M3 Counts (`7.56e-6`, `57,352 tok/s`).
  - **Pure Rattle Native (`-O3 --no-fallback`)**: M4 7.4M Q3 (`7.75e-6`, `88.0 tok/s`), M1 2.1M Q4 (`7.63e-6`, `269.9 tok/s`), M2 Dyadic (`7.63e-6`, `683.2 tok/s`), M3 Counts (`7.56e-6`, `46,996 tok/s`).
  - **Browser Client-Side JS (`web/engine.js`)**: `4/4` tokenizer; M4 7.4M Q3 (`6.02e-6`, `43.2 tok/s`), M1 2.1M Q4 (`6.85e-6`, `112.8 tok/s`), M2 Dyadic (`6.79e-6`, `321.1 tok/s`), M3 Counts (`4.83e-7`, `18,436 tok/s`).
