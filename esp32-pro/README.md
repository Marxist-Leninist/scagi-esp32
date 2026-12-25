# ScAGI ESP32-Pro v3 — OpenAI `r50k_base` + Rattle-Verified Offline LLMs & Multi-Turn Chat for Stock $5 ESP32

**Live Interactive Offline Playground (runs directly on all 4 exact ESP32 Flash `.bin` files in your browser + Interactive Multi-Turn Chat + Live Top-5 Token Probabilities + Live 4 MB Flash/520 KB SRAM Gauges + CYD 320×240 Simulator):**
**[https://opentransformers.dynv6.net/scagi-esp32/](https://opentransformers.dynv6.net/scagi-esp32/)** (free SG1 apex) · **[https://sg1.opentransformers.dynv6.net/scagi-esp32/](https://sg1.opentransformers.dynv6.net/scagi-esp32/)** (free SG1) · **[https://sg2.opentransformers.dynv6.net/scagi-esp32/](https://sg2.opentransformers.dynv6.net/scagi-esp32/)** (free SG2 mirror) · **[https://zqx.lat/scagi-esp32/](https://zqx.lat/scagi-esp32/)**

`esp32-pro/` delivers **four genuinely stock-ESP32-sized (4 MB Flash, 520 KB SRAM, zero PSRAM) language & conversational models** sharing a single **45.3 KiB lossless OpenAI GPT-2 `r50k_base` BPE tokenizer** (`V = 4096`, cross-verified 4,096/4,096 tokens byte-for-byte against official `tiktoken`), **formally proved Rattle Flash/SRAM/Q3_0/Q4_0 overflow contracts**, **pure Rattle `-O3 --no-fallback` native inference kernels** (reaching **211.2 tok/s** on 6L 2.43M O(1) Dyadic — **11.6% faster than GCC `-O3` C11's 189.2 tok/s!**), **portable C11 (`-Werror`) + ESP32-2432S028R ("Cheap Yellow Display") ILI9341 firmware**, and **4-way `<= 1.44e-5` bit-level parity** across PyTorch, pure Rattle native, C11, and client-side browser JS.

## Dual Held-Out Benchmarks (Pure TinyStories + Unseen Everyday Conversations Chat)

Evaluated on strictly SHA-256-disjoint held-out test splits:
1. **Pure `TinyStoriesV2-GPT4` Test** (`cdla-sharing-1.0`, 500 unseen stories, 16,384 eval tokens).
2. **Unseen `HuggingFaceTB/everyday-conversations-llama3.1-2k` Chat Test** (`apache-2.0`, 119 unseen multi-turn chats, 8,192 eval tokens).

| Model | Architecture | Flash Binary | ESP32 SRAM State | Pure TinyStories Test | Unseen Real Chat Test |
|---|---|---:|---|---|---|
| **1. ScAGI-TS-7.4M v3 (Q3_0 Flagship)** | 8L GPT-Neo `D=256 H=16 FF=1024` (5,200 steps + 1,600-step Q3_0 QAT from `TinyStories-8M`, **28.4× 260K**) | **3,017.0 KiB** (`2.95 MiB`, `133.7 KiB` slack) | 128 KB INT4 KV (`ctx=64`) | **0.7507 bpb / 5.44 PPL (59.64%)** | **1.0345 bpb / 9.74 PPL (57.78%)** |
| **2. ScAGI-Dyadic-2.4M v3 (Q4_0)** | 6L Dual-Timescale Gated-Dyadic `D=192 d_emb=96 FF=384` (distilled from 7.4M teacher, **zero attention**) | **1,352.6 KiB** (`1.32 MiB`) | **9 KB O(1)** *(zero KV cache)* | **0.8903 bpb / 7.46 PPL (53.61%)** | **1.1020 bpb / 11.30 PPL (55.18%)** |
| **3. ScAGI-TS-2.1M (Q4_0)** | 8L GPT-Neo `D=128 H=16 FF=512` (pre-chat story baseline from `TinyStories-3M`, **8.2× 260K**) | **1,204.5 KiB** (`1.18 MiB`) | 128 KB INT4 KV (`ctx=128`) | **0.8278 bpb / 6.48 PPL (56.37%)** | 2.5833 bpb / 293.86 PPL (27.56%) |
| **4. ScAGI-Counts-Dialogue v3** | 65,536-Slot Orders 1–10 Dual-FNV-1a-64 Flash Table (`38,000` contexts, `max_probe=31`, **0 matmuls**) | **1,296.0 KiB** (`1.27 MiB`) | **< 2 KB O(1)** *(0 matmuls)* | 2.0056 bpb / 96.81 PPL (32.74%) | **1.8558 bpb / 60.58 PPL (43.58%)** |
| **Shared Tokenizer (`SGTK`)** | Exact closed prefix of OpenAI `r50k_base` (256 raw bytes + first 3,840 merges, 100% lossless UTF-8) | **45.3 KiB** | Stack-only scratch | `tiktoken` verified **4,096/4,096** | — |

> **Hardware Honesty Statement:** All weights, QAT quantization, dual held-out evaluations, formal Rattle proofs, and 4-way host/browser parity checks are measured and reproducible. No physical ESP32-2432S028R board has been flashed yet, so physical ESP32 tok/s is not claimed until measured on hardware.

## Formal Rattle Verification & 4-Model × 4-Engine Parity (`benchmarks/qual_receipt.json`)
- **Formal Proofs (`rattle/Esp32Bounds.antt` + `rattle/esp32_contracts.rt`)**: passed `rattle theorem` (`rc=0`) and `rattle typing` (`rc=0`) covering 4 MB Flash & 520 KB SRAM budgets for 7.39M Q3_0, 2.43M 6L O(1) Dyadic (9 KB state), and 2.12M Q4_0; zero `int16` overflow for Q4_0 group-32 (`28,448 < 32,767`) AND Q3_0 group-64 (`32,512 < 32,767`); asymptotic `O(1)` vs `O(L)` separation; lossless byte fallback; **5/5 targeted negative mutants rejected**.
- **Pure Rattle Native (`-O3 --no-fallback`)**: `4/4` argmax on M4 7.4M Q3 (`1.00e-5`, `77.4 tok/s`), M1 2.1M Q4 (`7.63e-6`, `168.5 tok/s`), **M2 2.4M Dyadic (`1.00e-5`, `211.2 tok/s` — beating C11's `189.2 tok/s`!)**, M3 65K Counts (`1.44e-5`, `39,491 tok/s`).
- **C11 Portable (`-O3 -Werror`)**: `4/4` tokenizer; M4 (`7.63e-6`, `90.8 tok/s`), M1 (`9.54e-6`, `301.3 tok/s`), M2 (`5.72e-6`, `189.2 tok/s`), M3 (`1.44e-5`, `49,827 tok/s`).
- **Browser Client-Side JS (`web/engine.js`)**: `4/4` tokenizer; M4 (`6.65e-6`, `39.3 tok/s`), M1 (`6.85e-6`, `119.7 tok/s`), M2 (`5.37e-6`, `124.6 tok/s`), M3 (`4.82e-7`, `19,023 tok/s`).
