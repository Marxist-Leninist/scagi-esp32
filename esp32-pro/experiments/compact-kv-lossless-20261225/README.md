# Real compact internal KV and lossless tokenization for the existing ESP32-Pro GPT-Neo engines

Source-only independent experiment, 25 December 2026. **Not a physical board benchmark or a qualified chatbot.** No original peer code, main branch, firmware, browser or weights changed. No model weights included here: the two already-public user-owned peer binaries were independently validated privately; upstream `roneneldan/TinyStories-3M` and `TinyStories-8M` model cards do not declare a model license. Code from the existing ScAGI MIT repository; preserve its copyright notice. This source experiment is not a redistribution grant for third-party model weights.

## Actual native memory and quality

Exact peer commit [8860c2ef](https://github.com/Marxist-Leninist/scagi-esp32/tree/8860c2ef4d6252831dfc1b8261877c62a31fe433/esp32-pro). Both binary headers actual `V4096, 8 layers, 16 heads, max_seq128`; D128 / FF512 Q4_0 and D256 / FF1024 Q3_0. The previous C inference actually used FP32 K/V, despite advertised INT4 budgets. This isolated version stores real per-head packed 4-bit or 8-bit values and FP32 scales. Fully native C11 host inference, exact same quantized model weights/projection/normalization math as stock, only cache representation and dot/attention layout changed. All scratch and output logits are allocated and counted; no large temporary stack array, no full dequantized float KV cache. Model struct separate; tokenizer/index intended read-only flash.

| Model | Native state at context128 | Actual KV bytes | 1,024 held-out token NLL | Argmax vs float-KV stock |
|---|---:|---:|---:|---:|
| 2.1M stock | ≥1,048,576 KV alone | 1,048,576 | 2.781548 | reference |
| 2.1M int4 | 284,776 | 262,144 | 2.806952 | 93.26% |
| 2.1M int8 | 415,848 | 393,216 | 2.781599 | 100.00% |
| 7.39M stock | ≥2,097,152 KV alone | 2,097,152 | 2.601754 | reference |
| 7.39M int4 | 421,480 | 393,216 | 2.611928 | 93.85% |
| 7.39M int8 | 683,624 | 655,360 | 2.601729 | 99.61% |

Both actual models used the same eight new public TinyStories validation contexts (offset1000, exact pinned data/hash), 128 input tokens each, exact source blob hashes. This is 1,024 positions and 4,194,304 logits per model, not the peer's separate larger test suite. At allocated context64, 7.39M int4 state 224,616 B and int8 state 355,688 B; actual cap64 versus cap128 matched all 524,288 compact-native logit bit patterns on the same 64-token prefix (both INT4 and INT8), with explicit cap/reset controls. Quality table above measured at 128, not a physical board test. 7.39M int8 128 is over nominal 520KiB SRAM before other firmware costs. Even other configurations need physical allocator/RTOS/driver/Wi-Fi/stack/flash-partition measurements. Compact host p50 is slower than stock, so memory win only, no speed claim. `compact-peer-receipt.json` includes complete raw metrics. All 16 newly authored direct/context/role prompts were independently generated using actual stock and both compact variants, greedy with native EOS and context bounds: mostly irrelevant boilerplate or story continuation. Regex matches were false/partial answers, no reliable chatbot claim.

## SGTK tokenizer correctness

The previous native tokenizer limited each chunk to 128 bytes and silently truncated output; its decoder dropped EOS ID188, which actually represents raw NUL in the existing byte vocabulary. New checked API rejects insufficient capacity before touching output, and keeps all raw token bytes including NUL in input decode. Generation may explicitly stop at ID188, distinct from decoding input. Uses an exact 7,680-byte read-only merge-rank index, unaligned-safe byte reads, same existing ASCII chunk segmentation. 157/157 exact byte roundtrips including 1,000-byte run, Unicode, embedded NUL and all 256 byte values; 84/84 stock short-token-ID matches; 312 insufficient-capacity sentinel controls, five malformed tables. Exact peer 4,096 token-piece table, not a claim of full Unicode GPT-2 regex equivalence. Caller input/output buffers remain outside the counted tokenizer struct.

## Rattle arithmetic: qualified, narrow scope

`rattle/peer_layout.rt`: actual theorem and typing/MIR rc0, native arithmetic verdict executable rc0 with no `--unproved`. Four deliberate source mutants rejected the named goals `append_chunk`, `packed_wide`, `merge_rank_id`, `row_index`. Independent oracle 40,289,280 actual row/scale/packed/lane positions across every cap1–128, 535,897 bounded append induction states, all 3,840 merge ranks. Contracts cover 8L/16-head shape/index/packed bytes and exact tokenizer append/merge-count bounds; not C pointer lifetimes, complete Unicode tokenization semantics, floating-point rounding, softmax, entire firmware, compiler correctness or ESP32 board execution. Exact source/theorem/typing/native and logic identity SHA receipts. Native verdict checks scoped source compilation/execution; independent native C model results above are separate experiments, not a machine proof.

## Reproduce on owned hardware only

```sh
python fetch_inputs.py
cc -O2 -std=c11 -Wall -Wextra -Werror -shared -fPIC peer_compact.c -lm -o libpeercompact.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_peer_compact.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python cap64_replay.py
python rattle/oracle.py
RATTLE_COMPILER=/path/to/exact/rattle RATTLE_LOGIC_BUNDLE=/path/to/verified/logic RATTLE_LOGIC_ARGS=/path/to/logic.args python rattle/verify.py
```

The third-party models are not included. The raw source data is not included. Exact fetched asset bytes, source commit and tested data SHA are pinned; mismatch stops reproduction. No data redistribution or claim about upstream model licensing. Keep this as an independent experimental branch until board and dialogue qualification.
