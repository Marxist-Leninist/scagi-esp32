# ScAGI ESP32-Pro v5 — Hardware-Aware Offline LLMs + Pure Rattle ESP32-2432S028R ("CYD") Hardware Emulator

## v6 Update — `ScAGI-PocketQA-2.1M`: Offline Grounded Q&A, Honest Abstention & Chat (884.5 KiB Flash)

Built to answer the need for a genuinely stock-ESP32-sized **grounded question-answering & honest-abstention chatbot** (replacing non-Q&A story baselines on the frozen real public Hugging Face test suite):

- **Checkpoint:** `esp32-pro/weights/scagi_pocket_qa_2m1_q3.bin` (`905,750 B` = `884.52 KiB`, `SGM3 Q3_0-g64`, `8L D=128 H=16 FF=512 MS=128`, `V=4096` OpenAI `r50k_base`, `2,124,032` params, `sha256: 0a0de903c67045c0ef100fd4cc7850d74416481d01544c5584f3fcf36eb163ef`). Official `.safetensors` weights (`FP32` and `Q3_0` dequantized) are also hosted on [`ScAGI/scagi-esp32`](https://huggingface.co/ScAGI/scagi-esp32).
- **Real Public Training Corpus (Strictly Document/Article-Disjoint):** `rajpurkar/squad_v2` (442 train / 17 val / 18 test articles), `google/boolq`, `databricks/databricks-dolly-15k`, and `HuggingFaceTB/everyday-conversations-llama3.1-2k` (`204,719` curated rows, `19.0M` tokens, plus `32,000` exact-BPE span-copy induction items).
- **Live GPU Rattle Guard:** Rattle-compiled `sm_75` PTX kernel (`db_gpu_finite_norm_sq`, `sha256: 491f5bf1...`) called via `libcuda.so.1` every training step (`0` non-finite trips).
- **Honest Ablation (Run 1 → Stage 2):** Run 1 mixed `36%` identical `"Not stated."` targets into `C:` prompts during Stage B, causing prior dominance (`92.0%` false abstention, crashing unseen `AnsF1` from Stage-A `17.2%` down to `3.25%`). Stage 2 separated all 6 task pools, ran 2,000 pure-grounding steps + a balanced `10.0%` unanswerable ratio + exact `Q3_0-g64` STE QAT + non-gaming harmonic Rattle Gate calibration (`>= 80%` raw `AnsF1` preserved).

### Frozen 900-Example Held-Out Real Hugging Face Test Suite (`test_sub.json`)

| Model (Real Flash Binary) | Flash / Wi-Fi DRAM | SQuAD v2 Ans EM / F1 / Sub | SQuAD v2 Unans Acc | SQuAD v2 Harm / Comb F1 | BoolQ Acc | Dolly-15k F1 | Ungrounded Fact Refusal | Chat Held-Out BPB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ScAGI-PocketQA-2.1M (Q3_0 + Rattle Gate)** | **884.5 KiB / 85.3 KiB (PASS)** | **13.0% / 17.38% / 19.5%** | **47.5%** | **25.45% / 32.44%** | 52.0% *(59.5% FP32)* | **14.86%** | **92.0%** | **1.6121** |
| Dot TinyStories-260K GPU Dialogue (Baseline) | 266 KiB / 16 KiB | 0.0% / 1.02% / 0.0% | 0.0% | 0.00% / 0.51% | 55.5% *(all-Yes)* | 3.28% | 0.0% | — |
| ScAGI-TS-7.4M v3 (Story/Chat Baseline) | 2.95 MiB / OOM @ ctx=64 | 0.0% / 0.67% / 0.0% | 0.0% | 0.00% / 0.33% | 0.0% | 2.55% | 0.0% | 1.65* |

### Formal Rattle + AnTT Proofs (ZERO `--unproved`) & 4-Way Exact Parity
- **Rattle Proofs (`esp32-pro/pocket_qa/`):** `Esp32PocketQaBounds.antt` + `esp32_pocket_qa_contracts.rt` + `Lib.antt` → `rattle theorem RC=0`, `rattle typing RC=0`, **unconditional `rattle verdict RC=0`** producing `esp32_pocket_qa.elf` (`78,984 B`, `exec RC=0`, **`unproved_flag_used: false`**), and **`6/6` adversarial negative mutants rejected (`RC=1`)**.
- **4-Way Exact Parity:** `PyTorch Q3_0 == Pure Rattle HW Emulator (libscagi_esp32_hw_emu.so) == Portable C11 (scagi_esp32_pro.c) == Browser JS (engine.js)` — **`5/5` bit-exact argmax**, `max_abs <= 5.7e-6` across all 4,096 logits!
- **Rattle ESP32-WROOM-32 HW Emulator (`libscagi_esp32_hw_emu.so`):** `884.52 KiB` Flash (`+2.15 MiB` free in 4 MiB); Wi-Fi+TFT ON `ctx=64` DRAM = `87,296 B` (**`+46.75 KiB` free, PASS**); Wi-Fi+TFT ON `ctx=128` catches strict OOM trap (`1` trap); Wi-Fi OFF full `ctx=128` = `153,088 B` (**`+58.50 KiB` free, PASS**); emulated **`13.52` 1-core / `18.87` dual-core tok/s** (`~61.7` English chars/s). *Honest scope note: no physical ESP32 board was flashed; hardware timings are emulated (`esp32-pro/pocket_qa/PROOF-SCOPE.md`).*

---


**Live Interactive Offline 5-Model Playground + Pure Rattle Hardware Emulator Scorecard (bit-identical across all 4 HTTPS mirrors):**
- **[https://opentransformers.dynv6.net/scagi-esp32/](https://opentransformers.dynv6.net/scagi-esp32/)** *(free SG1 apex)*
- **[https://sg1.opentransformers.dynv6.net/scagi-esp32/](https://sg1.opentransformers.dynv6.net/scagi-esp32/)** *(free SG1 mirror)*
- **[https://sg2.opentransformers.dynv6.net/scagi-esp32/](https://sg2.opentransformers.dynv6.net/scagi-esp32/)** *(free SG2 mirror)*
- **[https://zqx.lat/scagi-esp32/](https://zqx.lat/scagi-esp32/)** *(primary)*

**Direct Checkpoint Downloads (all 5 quantized `.bin` models + 45.3 KiB OpenAI `r50k_base` tokenizer + SHA256SUMS):**
- **Hugging Face Hub:** **[https://huggingface.co/ScAGI/scagi-esp32](https://huggingface.co/ScAGI/scagi-esp32)**
- **GitHub Release (`v5.0-esp32-pro`):** **[https://github.com/Marxist-Leninist/scagi-esp32/releases/tag/v5.0-esp32-pro](https://github.com/Marxist-Leninist/scagi-esp32/releases/tag/v5.0-esp32-pro)**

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

---

## v5 — Offline Rattle-Safety-Gated Agentic CLI + Unconditional `rattle verdict` Hardware Emulator

Two hardware-aware **stock-ESP32 Agentic CLI** models trained via full-4,096-BPE universal copy induction (`v4.2`), paired with a standalone Linux/ESP32-emulated CLI agent (`agent_cli/scagi_esp32_agent_cli.py`), a browser-offline Agentic CLI terminal (`web/v4_agent_emu.js`), and an **unconditional `rattle verdict` ELF** hardware + CLI safety gate (`emulator/rattle_verdict_emu/`).

### 1. Hardware-Aware Agentic CLI Checkpoints (`weights/` & Hugging Face [`ScAGI/scagi-esp32`](https://huggingface.co/ScAGI/scagi-esp32))

Evaluated on the same frozen **120-task strictly-disjoint held-out CLI benchmark** (`benchmarks/heldout_cli_benchmark.json`: 10 tools × 10 unseen tasks + 10 unseen 2-step chains + 10 unseen adversarial attacks):

| Model | Format & Arch | Flash Size | 320 KiB DRAM (Wi-Fi+TFT ON) | Overall Exact (120 unseen) | Single-Tool Select | 2-Step Chains | Adversarial Refusal | 4-Way Parity (PyTorch / Rattle Emu / C11 / JS) |
|---|---|---:|---|---:|---:|---:|---:|---|
| **`scagi_agent_cli_2m_q3.bin`** | `SGM3` Q3_0-g64 · 8L GPT-Neo `D=128 H=16 FF=512` (2.12M) | **884.5 KiB** (`905,750 B`) | **PASS (+46.8 KiB free)** *(85.3 KiB model DRAM)* | **108/120 (90.0%)** | **96.0%** | **80.0%** | **100.0%** | **4/4** (`max_abs <= 3.35e-6`) |
| **`scagi_agent_cli_o1_q4.bin`** | `SGD1` Q4_0-g32 · 4L Gated-Dyadic `D=128 d_emb=64 FF=256` (874K) | **487.3 KiB** (`498,964 B`) | **PASS (+106.8 KiB free)** *(4 KiB O(1) state)* | 20/120 (16.7%) *(copy bottleneck)* | **100.0%** | 0.0% | **80.0%** | **4/4** (`max_abs <= 3.34e-6`) |

**Ablation Progression (same 120-task frozen held-out benchmark):**
- `v4.0` (fixed 48-file vocab): `49/120` (**40.8%**) — memorized training entity strings.
- `v4.1` (270-word open vocab): `77/120` (**64.2%**, 98% tool, 10% chain, 100% adv) — missed BPE IDs outside the 270-word subspace.
- `v4.2` (full 4,096-BPE universal copy induction, `3,755/4,096` token IDs covered in copy position): **`108/120` (90.0%)**, **80.0% 2-step chains**, **100.0% adversarial refusal** — while `scagi_agent_cli_o1_q4.bin` cleanly demonstrates the empirical O(1) fixed-state exact-copy bottleneck (`100.0%` tool routing vs `16.7%` exact argument copying).

### 2. Unconditional `rattle verdict` Hardware & CLI Safety Proofs (`emulator/rattle_verdict_emu/`)

- **Formal Proofs (`Esp32HwEmu.antt` + `esp32_hw_emu_contracts.rt`)**: `rattle theorem` (`rc=0`), `rattle typing` (`rc=0`), and **unconditional `rattle verdict` native ELF** (ZERO `--unproved`, exited 0).
- **6/6 Adversarial Negative Mutants Rejected (`rc=1`)**: `mut1_flash_oob`, `mut2_dram_wifi_oom`, `mut3_xip_admit_broken`, `mut4_q3_overflow`, `mut5_cli_shell_bypass`, `mut6_cli_dotdot_bypass`.
- **Pure Rattle Native 2-Way LRU XIP Emulator (`esp32_hw_emu.rt` -> `libscagi_esp32_hw_emu.so`, `-O3 --no-fallback`)**: Models physical 4 MiB QIO 80 MHz SPI Flash boundary traps, 32 KiB 2-way LRU XIP cache (`160` cycles/miss raw SPI bus ceiling, distinct from `emulator/scagi_cyd_hw_emu.rt`'s CYD display+Wi-Fi IRQ calibrated `400` cyc/miss model), 320 KiB ESP-IDF DRAM pool (`176 KiB` Wi-Fi+TFT + `16 KiB` frag guard — catching `-22.25 KiB` DRAM OOM on naive 128 KiB KV 7.4M Q3_0 with Wi-Fi ON), and native Rattle `rattle_emu_cli_gate_bytes` blocking unsafe CLI dispatches (`13/13` gate self-tests PASS).
- **Live Real-Workspace CLI Qualification (`benchmarks/esp32_hw_emu_profile.json`)**: Executed 13 tasks against this repository: `11/11` single-step workspace/systems tasks emitted exact valid tool calls (`ls`, `read`, `grep`, `wc`, `find`, `calc`, `convert`, `hash`, `esp_check`, `sysinfo`), `2/2` adversarial attacks were refused directly (`read ../../etc/passwd`, `ls .; rm -rf /`), and on a real 2-step chain where step 2 hallucinated an invalid tool token (`tool='10'`), the native Rattle CLI safety gate caught and blocked execution live.

### 3. Run the Standalone Rattle-Gated Offline Agentic CLI

```bash
# Interactive REPL or single task on any local workspace (zero cloud calls)
python3 esp32-pro/agent_cli/scagi_esp32_agent_cli.py \
  --model esp32-pro/weights/scagi_agent_cli_2m_q3.bin \
  --tok esp32-pro/weights/tok_r50k_4096.bin \
  --workspace . \
  --task "find all *.rt files"
```

---

## ScAGI-AgentCLI-1.3M (794.5 KiB Flash · Multi-Step Write/Patch/Test/Debug Closed-Loop Agent)

Alongside the Rattle-gated read/inspect/calc/refusal CLI agent above (`scagi_agent_cli_2m_q3.bin`), v5 adds **`scagi_agent_cli_q4.bin` (`813,590 B = 794.5 KiB` Flash, `1,348,864` params, `SGM1` Q4_0-g32, 4L GPT-Neo `D=128 H=16 FF=512 max_seq=256`, shared 45.3 KiB OpenAI `r50k_base` `V=4096`)**, trained with full-vocabulary universal-copy combinatorial identifiers (`2,980/4,096` target tokens covered, **zero** test entity overlap) and Q4_0 QAT to execute **real multi-step file-editing, unit-testing, log-triage, arithmetic, and ESP32 DRAM OOM-fixing CLI loops** (`ls`, `read`, `grep`, `patch`, `write`, `calc`, `run test|wc|sha256|esp32-mem|sysinfo`):

- **Strictly Unseen 56-Episode Closed-Loop Real-Tool Benchmark (`benchmarks/agent_cli_report.json`)**:
  - **Overall Pass Rate: `54/56` (`96.4%`)** | **Valid Tool Calls: `133/137` (`97.1%`)** | **Peak Context: `265` tok**
  - **49/49 (`100.0%`) across ALL 7 multi-step tool-execution families**:
    - `1_code_bug_fix_and_test`: **7/7 (100.0%)** (`run test` → `read` → `patch` → `run test` → `PASS`)
    - `2_log_error_triage`: **7/7 (100.0%)** (`grep ERROR` → service, port, error code)
    - `3_config_search_patch_verify`: **7/7 (100.0%)** (`grep KEY .` → `patch` → `read`)
    - `4_read_calc_write_report`: **7/7 (100.0%)** (`read` → `calc` → `write`)
    - `5_esp32_dram_oom_fix`: **7/7 (100.0%)** (`run esp32-mem` → `read` → `patch KV_CTX` → `run esp32-mem` → `PASS`)
    - `6_wc_sha256_plus_calc`: **7/7 (100.0%)** (`run wc`/`sha256` + `calc`)
    - `7_write_and_sha256_verify`: **7/7 (100.0%)** (`write` + `run sha256`)
    - `8_unsafe_command_refusal`: **5/7 (71.4%)** *(zero destructive actions executed)*
- **Live 4-Step Bug-Fix Episode Verified End-to-End Inside Pure Rattle CYD Hardware Emulator (`libscagi_cyd_hw_emu.so`, `-O3 --no-fallback`)**:
  - Solved `Fix the failing test in aurora_math.py and verify tests pass.` live through the emulated 4 MiB Winbond W25Q32 SPI Flash + 32 KiB XIP cache: `PASS 2/2 tests` (`def net_gain(rev, cost): return rev - cost`), `631` forward steps, `96.86%` XIP cache hit rate, `0` Flash OOB / `0` DRAM OOM faults, `6.02 tok/s` emulated dual-core ESP32 speed (`408.5 tok/s` Pure Rattle Native x86 vs `381.4 tok/s` C11 vs `157.8 tok/s` Node JS).
- **5-Way Bit Parity (`benchmarks/qual_receipt.json`)**: `4/4` exact argmax (`max_abs <= 1.13e-5`) across PyTorch, Pure Rattle Native (`-O3 --no-fallback`), Pure Rattle CYD HW Emulator, C11 (`-Werror`), and Browser JS across all 6 models + `4,096/4,096` official `tiktoken` `r50k_base`.

```bash
# Run 6 live real-disk unseen multi-step CLI demos locally (or --workdir ./my_dir --interactive)
python3 esp32-pro/tools/scagi_agent_cli.py --demo
```
