# ScAGI ESP32 — tiny offline neural language model
A real int8 recurrent character language model intended for ESP32 and ESP32-S3. It runs locally without Wi-Fi, cloud inference, retrieval, or scripted answer tables. The default model is now trained on the actual public [Salesforce WikiText-2 raw-v1 dataset](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1), not the synthetic prototype corpus.

## Try it on a computer (no dependencies beyond C compiler and Python 3)
```sh
python3 tests/test_host.py
python3 tests/test_integer.py
cc -std=c11 -O2 main/model.c main/host.c -o scagi
./scagi "the history of"
./scagi "the history of" --sample 123
```
The tests compare actual C hidden states and logits against independent integer references: six training-generated fixtures and 132 additional stdlib cases. Seeded top-6 integer sampling is optional; it is an approximation to a Boltzmann distribution, not exact softmax.

## ESP32 / ESP32-S3
With the official ESP-IDF installed and activated:
```sh
idf.py set-target esp32      # or esp32s3
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```
On Windows use the correct COM port. On boot the serial console shows an 80-character seeded completion; enter a short prompt and press Enter for another. Ctrl+] closes the monitor. No PSRAM, filesystem, external model download, microphone or cloud account is required.

**Qualification:** actual portable C inference has been compiled and tested. Firmware entry host syntax was checked against minimal FreeRTOS declarations. A physical board and ESP-IDF toolchain were not available; no firmware build, flash, ESP32 timing or memory measurement is claimed.

## Real-data improvement pass
All numbers below are for the same frozen 7,936 held-out **normalized character** prediction positions, four 32-character windows per test article. Train/validation/test article hashes are disjoint (613/60/62 docs). The two WikiText models use the exact same seeded 409,600 training positions and 800 updates; selection uses validation NLL only.

| Model | Int8 parameters | Test NLL (nat/char) | Test next-char accuracy |
|---|---:|---:|---:|
| Original synthetic 24 hidden | 2,732 | 7.4324 | 9.75% |
| WikiText 24 hidden | 2,732 | 2.2514 | 34.63% |
| WikiText 64 hidden (default) | 9,772 | 2.1271 | 38.34% |

The wider model's float NLL was 2.1269; int8 2.1271. Its quantized validation NLL was 2.1037 (versus 2.2302 for real-data H24). The raw generated samples remain fragmentary; greedy output frequently repeats, and seeded sampling yields more varied but often misspelled text. This is a small embedded language-model research demo, not a general chatbot or full-WikiText benchmark. Exact results, greedy sample outputs and frozen evaluation hashes are in `tests/wikitext_training.json`. The old synthetic baseline remains available at commit `2b0584502ad8b6ba732c58876359f585c72addc6` and under `baselines/synthetic-v1/`; matched WikiText H24 weights are included separately.

## Model and memory
- 44-character vocabulary; lowercase ASCII, unsupported characters map to space. The corpus normalization lowercases Unicode and maps unrepresented characters to space. These metrics are not lossless raw-byte metrics.
- 64 recurrent hidden units, learned embedding, recurrent matrix, output head and bias: 9,772 int8 parameters (~9.54 KiB read-only weight payload). State 64 bytes, logits 176 bytes, temporary hidden 64 bytes; sampler scratch arrays 48 bytes. Actual RTOS, stack, model code and I/O add overhead.
- Integer softsign activation, int32 accumulation, deterministic lowest-index argmax. Worst-case accumulation bounded by 65×127×127 = 1,048,385; numerator 133,144,895, safely within int32.
- Rattle: `rattle/integer_kernel.rt` is a source-only host contract candidate for integer softsign magnitude. It has not been machine-checked or compiled to ESP32. Firmware uses portable C, not an unverified Xtensa/RISC-V backend.

## Reproduce real-data training
Python 3, NumPy 2.2.6 and PyArrow (the fetch script verifies pinned parquet SHA-256 hashes):
```sh
python3 tools/fetch_wikitext.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 tools/train_wikitext.py
python3 tests/test_host.py
python3 tests/test_integer.py
```
The downloaded corpus stays in ignored `data/`, not in the Git repository. Source manifests in `tests/wikitext_manifest.json` include revision, SHA-256, article counts and OOV counts. Original synthetic training is separately reproducible via `python3 baselines/synthetic-v1/train.py`.

Code is MIT; WikiText-trained weights are distributed with CC BY-SA 3.0 attribution and share-alike terms as described in [DATA_LICENSE.md](DATA_LICENSE.md). No original WikiText articles are redistributed in this repository.

## Higher-quality pretrained TinyStories variant
The separate [Stories260K project](stories260k/README.md) now includes a genuine pretrained, quantized 5-layer Transformer with coherent story completion, 276 KiB-class weight payload and a host-verified native tokenizer. It is intended as a larger ESP32 model; physical board qualification and GPU fine-tuning are separate tasks.

## ScAGI ESP32-Pro v3 (GPU-Trained OpenAI `r50k_base` 4-Model + Real Chat Suite + Formal Rattle Kernels + Live CYD Playground)
Live client-side playground (runs directly on all 4 exact ESP32 Flash `.bin` files offline in your browser, with Multi-Turn Chat, Live Top-5 Token Probabilities & 4 MB Flash/520 KB SRAM Gauges): **[https://opentransformers.dynv6.net/scagi-esp32/](https://opentransformers.dynv6.net/scagi-esp32/)** (free SG1 apex) · **[https://sg1.opentransformers.dynv6.net/scagi-esp32/](https://sg1.opentransformers.dynv6.net/scagi-esp32/)** (free SG1) · **[https://sg2.opentransformers.dynv6.net/scagi-esp32/](https://sg2.opentransformers.dynv6.net/scagi-esp32/)** (free SG2 mirror) · **[https://zqx.lat/scagi-esp32/](https://zqx.lat/scagi-esp32/)**

See [`esp32-pro/README.md`](esp32-pro/README.md) for the full v3 suite trained on an RTX 2060 with an exact lossless **OpenAI `r50k_base` (`V=4096`, 45.3 KiB)** tokenizer (`4096/4096` matched against `tiktoken`), formally verified **Rattle** Flash/SRAM/Q3_0/Q4_0 overflow proofs (`5/5` mutants rejected), pure Rattle `-O3 --no-fallback` native kernels (**211.2 tok/s** on 6L 2.43M O(1) Dyadic — faster than GCC `-O3` C11!), portable C11 + ESP32-2432S028R ("Cheap Yellow Display") firmware, and 4-way `<= 1.44e-5` parity (`PyTorch = Rattle = C11 = Browser JS`):
- **ScAGI-TS-7.4M v3 (`Q3_0` Flagship)** — `2.95 MiB` Flash (**28.4× 260K**, 133.7 KiB slack in 4 MB ESP32), **0.7507 bpb / 5.44 PPL / 59.64% acc** on pure TinyStories & **1.0345 bpb / 9.74 PPL / 57.78% acc** on unseen Everyday Conversations chat (**30× PPL drop** vs pre-chat baseline).
- **ScAGI-Dyadic-2.4M v3 (`Q4_0`)** — `1.32 MiB` Flash, **6L `D=192`, 9 KB O(1) SRAM** (zero KV cache!), **0.8903 bpb / 7.46 PPL / 53.61% acc** on TinyStories & **1.1020 bpb / 11.30 PPL / 55.18% acc** on unseen chat.
- **ScAGI-TS-2.1M (`Q4_0`)** — `1.18 MiB` Flash (8.2× 260K), **0.8278 bpb / 6.48 PPL / 56.37% acc** on TinyStories.
- **ScAGI-Counts-Dialogue v3** — `1.27 MiB` Flash, **< 2 KB O(1) SRAM** (`0` matmuls, 65K-slot orders 1–10 FNV-1a-64 table), **43.58% top-1 acc** on unseen chat.

## ScAGI ESP32-Pro v4/v5 — Hardware-Aware Turbo-O1, Offline Agentic CLI & Unconditional Rattle Hardware Emulator
Direct checkpoint downloads on Hugging Face: **[https://huggingface.co/ScAGI/scagi-esp32](https://huggingface.co/ScAGI/scagi-esp32)** · GitHub Releases: [`v5.0-esp32-agent-cli`](https://github.com/Marxist-Leninist/scagi-esp32/releases/tag/v5.0-esp32-agent-cli) · [`v4.0-esp32-pro`](https://github.com/Marxist-Leninist/scagi-esp32/releases/tag/v4.0-esp32-pro)

See [`esp32-pro/README.md`](esp32-pro/README.md) for:
- **ScAGI-AgentCLI-2.1M (`SGM3` Q3_0-g64)** — **884.5 KiB Flash**, **+46.8 KiB Wi-Fi-ON DRAM margin**, **108/120 (90.0%)** exact match on strictly-disjoint unseen CLI tasks (10 tools, **96.0%** tool selection, **80.0%** 2-step chains, **100.0%** adversarial attack refusal), 4-way parity (`max_abs <= 3.35e-6`).
- **ScAGI-AgentCLI-O1-874K (`SGD1` Q4_0)** — **487.3 KiB Flash**, **4 KiB O(1) SRAM** (+106.8 KiB Wi-Fi DRAM margin), **100.0%** tool routing (`100/100`), cleanly measuring the O(1) fixed-state exact-copy bottleneck (`16.7%` exact arg copy).
- **ScAGI-Turbo-O1-473K (`SGD1` Q4_0)** — **265.3 KiB Flash**, **3 KiB O(1) SRAM** (+105 KiB Wi-Fi DRAM free), hardware-aware CYD speed leader.
- **Unconditional `rattle verdict` Hardware Emulator & CLI Safety Gate** (`esp32-pro/emulator/rattle_verdict_emu/`) + standalone CLI runner (`esp32-pro/agent_cli/scagi_esp32_agent_cli.py`) and live offline browser Agentic CLI terminal.
