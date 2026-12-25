# ScAGI ESP32-Pro v4 — Hardware-Aware Offline LLMs + Pure Rattle ESP32-2432S028R ("CYD") Hardware Emulator

**Live Interactive Offline 5-Model Playground + Pure Rattle Hardware Emulator Scorecard (bit-identical across all 4 HTTPS mirrors):**
- **[https://opentransformers.dynv6.net/scagi-esp32/](https://opentransformers.dynv6.net/scagi-esp32/)** *(free SG1 apex)*
- **[https://sg1.opentransformers.dynv6.net/scagi-esp32/](https://sg1.opentransformers.dynv6.net/scagi-esp32/)** *(free SG1 mirror)*
- **[https://sg2.opentransformers.dynv6.net/scagi-esp32/](https://sg2.opentransformers.dynv6.net/scagi-esp32/)** *(free SG2 mirror)*
- **[https://zqx.lat/scagi-esp32/](https://zqx.lat/scagi-esp32/)** *(primary)*

**Direct Checkpoint Downloads (all 5 quantized `.bin` models + 45.3 KiB OpenAI `r50k_base` tokenizer + SHA256SUMS):**
- **Hugging Face Hub:** **[https://huggingface.co/ScAGI/scagi-esp32](https://huggingface.co/ScAGI/scagi-esp32)**
- **GitHub Release (`v4.0-esp32-pro`):** **[https://github.com/Marxist-Leninist/scagi-esp32/releases/tag/v4.0-esp32-pro](https://github.com/Marxist-Leninist/scagi-esp32/releases/tag/v4.0-esp32-pro)**

`esp32-pro/` delivers **five genuinely stock-ESP32-sized (4 MiB Flash, 328 KiB real DRAM / 520 KiB SRAM, zero PSRAM) language & conversational models** sharing a single **45.3 KiB lossless OpenAI GPT-2 `r50k_base` BPE tokenizer** (`V = 4096`, cross-verified `4,096/4,096` byte-for-byte against official `tiktoken`), PLUS a **Pure Rattle (`-O3 --no-fallback`) cycle-accurate ESP32-2432S028R hardware emulator** (`emulator/scagi_cyd_hw_emu.rt`) that executes every real `.bin` Flash binary through an emulated **4 MiB Winbond W25Q32 QIO SPI Flash**, a **32 KiB (1,024×32 B) direct-mapped XIP cache**, and a **strict 328 KiB ESP32-WROOM-32 DRAM admission gate** (catching `ERR_DRAM_OOM` on naive 128 KiB KV caches when Wi-Fi Promiscuous is ON).

---

## Pure Rattle ESP32-2432S028R Hardware Emulator (`emulator/`)

Tuned/calibrated to Lukas Wesemann's reported ESP32-2432S028R ("CYD") Christmas demo throughput (`16.6–17.0 tok/s` for 260K INT8 with Wi-Fi promiscuous + ILI9341 TFT): this **`16.84 tok/s`** figure is a calibration anchor (not independent physical hardware validation), using shared I+D 80 MHz QIO SPI Flash (`400` Xtensa LX6 cycles / 32-byte XIP miss = `19.2 MB/s`), real LX6 single-precision FPU MAC cycle costs, `2.0 ms` ILI9341 40 MHz SPI bubble redraws, and `15%` Wi-Fi promiscuous IRQ jitter.

| Real Flash Binary | Real 328 KiB DRAM (Wi-Fi ON) | 32 KiB XIP Hit % | Flash Stall / tok | Emulated 1-Core | Emulated Dual-Core | English Speed (`r50k` 3.27 B/tok) | Parity Through XIP Cache |
|---|---|---:|---:|---:|---:|---:|---|
| *Calibration: Lukas 260K INT8* | *Reference (~64 KiB)* | *96.88%* | *13.87 ms* | ***16.84 tok/s*** *(tuned anchor)* | *22.92 tok/s* | *est. 41.3 (1c) / 56.1 (2c) ch/s (SP512)* | *Tuned Anchor* |
| **ScAGI-Turbo-O1-473K (NEW)** | **PASS (+105 KiB free, 3 KiB O(1))** | 96.87% | 14.17 ms | **11.01 tok/s** | **16.34 tok/s** | **est. 36.0 (1c) / 53.4 (2c) ch/s** *(matched 0.87×/0.95×)* | **4/4 (`8.82e-6`)** |
| **ScAGI-Dyadic-2.4M v3** | **PASS (+91 KiB free, 9 KiB O(1))** | 96.86% | 72.16 ms | 2.18 tok/s | **3.28 tok/s** | **10.7 ch/s** | **4/4 (`1.00e-5`)** |
| **ScAGI-TS-7.4M v3 (Q3_0)** | **PASS @ `ctx=32` (+28 KiB)** *(naive `ctx=64` OOMs `-36,864 B`!)* | 96.87% | 144.40 ms | 0.72 tok/s | **1.07 tok/s** | **3.5 ch/s** | **4/4 (`1.00e-5`)** |
| **ScAGI-TS-2.1M (Q4_0)** | **PASS @ `ctx=64` (+36 KiB)** *(naive `ctx=128` OOMs `-28,672 B`!)* | 96.86% | 59.35 ms | 2.53 tok/s | **3.78 tok/s** | **12.4 ch/s** | **4/4 (`7.63e-6`)** |
| **ScAGI-Counts v3 (0-Matmul)** | **PASS (+102 KiB free, <2 KiB)** | 99.66% | 0.90 ms | 369.5 tok/s | **385.0 tok/s** | **1,259 ch/s** | **4/4 (`1.44e-5`)** |

> **Hardware Honesty Statement:** All model weights, held-out Pure TinyStories & Everyday Conversations evaluations, 5-way parity checks (`PyTorch == Pure Rattle Native == Pure Rattle HW Emulator == C11 == Browser JS`), and formal Rattle proofs (`9/9` negative mutants rejected) are measured and reproducible. All ESP32-2432S028R speeds, XIP cache hit/miss stats, cross-tokenizer chars/s estimates, and LiPo runtimes above are **Pure Rattle hardware-emulator estimates** (`benchmarks/hw_emu_scorecard.json`) anchored to Lukas's reported `16.6–17.0 tok/s` — **NOT independent physical board measurements**. DRAM figures count raw KV/state payloads before per-group scale/allocator/IDF overhead (e.g. a full `ctx=64` INT4 state with runtime overhead can exceed 200 KiB, so physical ESP32 fit for `TS-7.4M` is not established until flashed on hardware, whereas `O(1)` 3 KiB/9 KiB Dyadic models retain large headroom).

---

## Dual Held-Out Accuracy Benchmarks (Pure TinyStories + Unseen Everyday Conversations Chat)

Evaluated on strictly SHA-256-disjoint held-out test splits (`TinyStoriesV2-GPT4` 500 stories / 16,384 tok; `HuggingFaceTB/everyday-conversations-llama3.1-2k` 119 chats / 8,192 tok):

| Model | Architecture | Flash Binary | Wi-Fi-ON DRAM State | Pure TinyStories Test | Unseen Real Chat Test |
|---|---|---:|---|---|---|
| **1. ScAGI-TS-7.4M v3 (Q3_0)** | 8L GPT-Neo `D=256 H=16 FF=1024` (**28.4× Lukas 260K**) | **3,017.0 KiB** (`2.95 MiB`) | 64 KiB INT4 KV (`ctx=32`; `ctx=64` Wi-Fi OFF) | **0.7507 bpb / 5.44 PPL (59.64%)** | **1.0345 bpb / 9.74 PPL (57.78%)** |
| **2. ScAGI-Turbo-O1-473K (NEW)** | 4L Dual-Timescale Dyadic `D=96 d_emb=32 FF=192` (**1.82× Lukas 260K**, distilled from 7.4M v3) | **265.3 KiB** (`271,700 B`, *smaller than Lukas 266 KiB!*) | **3.0 KiB O(1)** *(+105 KiB free, zero KV cache!)* | **1.0916 bpb / 11.75 PPL (46.67%)** | **1.3858 bpb / 21.09 PPL (47.78%)** |
| **3. ScAGI-Dyadic-2.4M v3 (Q4_0)** | 6L Dual-Timescale Gated-Dyadic `D=192 d_emb=96 FF=384` (**zero attention**) | **1,352.6 KiB** (`1.32 MiB`) | **9.0 KiB O(1)** *(+91 KiB free, zero KV cache!)* | **0.8903 bpb / 7.46 PPL (53.61%)** | **1.1020 bpb / 11.30 PPL (55.18%)** |
| **4. ScAGI-TS-2.1M (Q4_0)** | 8L GPT-Neo `D=128 H=16 FF=512` (pre-chat story baseline, **8.2× Lukas 260K**) | **1,204.5 KiB** (`1.18 MiB`) | 64 KiB INT4 KV (`ctx=64`; `ctx=128` Wi-Fi OFF) | **0.8278 bpb / 6.48 PPL (56.37%)** | 2.5833 bpb / 293.86 PPL (27.56%) |
| **5. ScAGI-Counts v3 (65K Slots)** | Orders 1–10 Dual-FNV-1a-64 Open-Addressing Flash Table (`38,000` ctx, `max_probe=31`) | **1,296.0 KiB** (`1.27 MiB`) | **< 2 KiB O(1)** *(0 matmuls)* | 2.0056 bpb / 96.81 PPL (32.74%) | **1.8558 bpb / 60.58 PPL (43.58%)** |
| **Shared Tokenizer (`SGTK`)** | Exact closed prefix of OpenAI `r50k_base` (`V=4096`, 100% lossless UTF-8) | **45.3 KiB** | Stack-only scratch | `tiktoken` verified **4,096/4,096** | — |

---

## Formal Rattle Verification & 5-Model × 5-Engine Parity (`benchmarks/qual_receipt.json`)
- **Formal Proofs (`rattle/` + `emulator/proof/`)**: `rattle theorem` (`rc=0`) and `rattle typing` (`rc=0`) across BOTH `Esp32Bounds.antt` + `esp32_contracts.rt` (5/5 mutants rejected) AND `Esp32CydHw.antt` + `cyd_hw_contracts.rt` (4/4 mutants rejected: `mut_wifi_dram_oom`, `mut_flash_4mb_oob`, `mut_q3_mac_overflow`, `mut_turbo_dram_breach`) -> **9/9 negative mutants rejected**.
- **Pure Rattle Native (`-O3 --no-fallback`)**: `4/4` argmax on all 5 models (`max_abs <= 1.44e-5`): M4 7.4M (`74.6 tok/s`, beating C11's `71.6 tok/s`), **M5 Turbo-O1-473K (`887.7 tok/s`, `8.82e-6`)**, M2 Dyadic-2.4M (`233.9 tok/s`), M1 TS-2.1M (`272.5 tok/s`, beating C11's `264.9 tok/s`), M3 Counts (`41,102 tok/s`).
- **C11 Portable (`-O3 -Werror`)**: `4/4` tokenizer + `4/4` argmax on all 5 models (`max_abs <= 1.44e-5`), Turbo-O1 `1,040.9 tok/s`.
- **Browser Client-Side JS (`web/engine.js`)**: `4/4` tokenizer + `4/4` argmax on all 5 models (`max_abs <= 8.10e-6`), Turbo-O1 `603.6 tok/s` in Node.js.

## Directory Layout
- `emulator/`: Pure Rattle ESP32-2432S028R Hardware Emulator (`scagi_cyd_hw_emu.rt`), formal hardware proofs (`proof/Esp32CydHw.antt`, `proof/cyd_hw_contracts.rt`), and qualification runner (`run_hw_emu_suite.py`).
- `rattle/`: Formal model proofs (`Esp32Bounds.antt`, `esp32_contracts.rt`) + Pure Rattle `-O3 --no-fallback` inference kernels (`scagi_esp32_rattle.rt`).
- `firmware/`: Portable C11 (`-Werror`) inference engine + ESP32-2432S028R ILI9341 demo sketch.
- `weights/`: Exact 4 MiB-ready Flash binaries (`tok_r50k_4096.bin`, `scagi_ts7m_q3.bin`, `scagi_turbo_o1_q4.bin`, `scagi_dyadic_q4.bin`, `scagi_ts2m_q4.bin`, `scagi_counts_r50k.bin`).
- `benchmarks/`: `hw_emu_scorecard.json`, `benchmark_report.json`, `qual_receipt.json`, `parity_fixtures.json`.
- `web/`: Zero-dependency static offline playground (`index.html`, `style.css`, `engine.js`, `app.js`).
- `tools/`: Reproducible training & qualification scripts (`train_turbo_o1.py`, `train_v3_upgrade.py`, `qualify_v4_all5.py`, etc.).
