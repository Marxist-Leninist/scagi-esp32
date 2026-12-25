# Actual context-192 multi-turn continuation and native compact KV

**Not a qualified chatbot.** This independent experiment increases internal neural context to 192 tokens and tests real multi-turn dialogue and direct QA on newly sampled, document-disjoint data. The original recommended story-completion baseline remains unchanged.

## Generative model: negative quality gate despite improved prediction

- Exact starting model: previously published GPU-selected TinyStories 260K Transformer checkpoint, SHA256 `06ba09a0f4d01647bebf1cce3b932dc4f25eac7bbc39dcb23940affc0d938c76`. No external retrieval, prompt-matching answers, external calls or injected target responses. Genuine all-weight CPU Adam training, same previously gradient-checked NumPy reverse graph, internal context cap 192.
- 28 fresh verified public dataset pages (Everyday Conversations train rows 1000–2199, remaining 19 untouched official test rows, nonoverlapping 1,500 Dolly row positions); exact prior-doc/instruction hashes excluded across old train/test. New document split by hashes. 576 full genuine multi-turn train examples (42,501 answer positions), 326 direct QA (19,390), separate 64/42 dev and 95/46 test. Full original text and speaker context only; no answer truncation, extra labels or fabricated turns. First 8 actual answer targets weighted 2x during optimization, all original assistant targets and EOS remain; dev/test weights uniform.
- 400 true model updates, 106,866 answer-target draws, 201.49 s including generation/evaluation. Dev-only balanced mean direct/multi NLL selected step 400. Test genuine mult-turn 6,776 answer positions: NLL 3.01910 → 2.38797, accuracy 37.03% → 42.68%. Direct QA 2,816 positions: NLL 3.73161 → 3.12439, accuracy 28.34% → 31.53%.
- All 22 scoreable unseen direct/context/counterfactual/multi-turn prompts failed in both greedy and fixed-seed sampling; the two open-ended responses were incoherent. No usable answer, no claim of chatbot competence. Actual outputs in `receipt192.json`. Exact selected binary SHA256 `41d39fb4baad180863b1e9ab40d5b25263a1bf472c7bc1d7d1226cbe1c3b2d88`.

This dataset and model capacity regime is insufficient. A substantially more capable pretrained embedded model or better factual distillation is warranted, not repeated 260K training based solely on NLL.

## Fully native C compact KV integration

Starting from the exact public native 260K int8-weight source and original pretrained header (SHA256 `be9f04f663088ea73422ffdaf7cd52bf9f7ca55f5560781636a2e9faf45b25ff`), the actual full portable C inference graph now has an independent compact internal KV variant. The existing published int8-weight model and all non-KV arithmetic are identical; only the internal layout and streaming softmax changed. On 16 real 192-token validation contexts, 3,072 positions and 1,572,864 logits:

| Measurement | FP32 KV | int8 KV |
|---|---:|---:|
| Actual full model state, including logits/scratch | 251,236 B | 96,868 B |
| NLL | 1.6994697 | 1.7029897 |
| Held-out token accuracy | 57.2266% | 57.2591% |

96.8099% argmax agreement, mean/max logit absolute error 0.14960/3.33466. 64 native context limit/reset controls passed. KV memory is 92,160 B and remaining state 4,708 B (including logits and projections); unlike previous proof-of-execution this is a completely native C inference graph. The conservative 32-bit tokenizer state estimate is 7,176 B, plus 750-byte input and 752 uint16 token indices 2,254 B, estimated combined 106,298 B excluding allocator, firmware, RTOS, task stack and driver overhead. Original weight data 276,192 B and tokenizer blob 6,227 B are intended read-only flash. No physical target board build, latency or SRAM headroom claim. Host timing is not reliable ESP32 performance.

A separate shortcut replacing exp(0) by exactly 1 passed actual 1,572,864/1,572,864 bit-identical printed float values (zero logit error) and 64 reset/limit controls compared with previous packed implementation. Matched host medians 0.38437 → 0.38987 ms (no win); p95 3.05457 → 3.05719 ms. Both retained; no speed claim. `kv8-before-fast.c` is the original compact implementation, `kv8.c` the exact shortcut alternative. The memory benefit holds for either.

## Rattle source-only staged proof

`rattle-kv8/layout.rt` contains total arithmetic contracts for layout rows, lane indices, GQA head mapping, packed byte allocation and bounded tokenizer capacity/merge count. Independent exhaustive oracle 21,012,480 lane positions, 512 off-by-one witnesses, 8 head mapping cases, 1,048,577 input length values; negative lane/head/capacity source mutants staged. **Rattle theorem/MIR/native output NOT executed yet**; no machine-proof verdict. This does not claim proof of floating-point arithmetic, C pointers, compiler, MCU or platform.

## Reproduction

In sibling `cpu-qa-context-v3` run `fetch_base.py`, `fetch_rows.py`, `fetch_everyday.py` first. Then in this experiment:

```sh
python fetch_previous_test.py
python fetch_new.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python train192.py
python rattle-kv8/oracle.py
cd native-port
python fetch_weights.py
cc -O2 -std=c99 -Wall -Wextra -Werror -shared -fPIC stories.c -lm -o libstock.so
cc -O2 -std=c99 -Wall -Wextra -Werror -shared -fPIC stories_kv8.c kv8-before-fast.c -lm -o libkvmodel-v1.so
cc -O2 -std=c99 -Wall -Wextra -Werror -shared -fPIC stories_kv8.c kv8.c -lm -o libkvmodel.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_port.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_fast_replay.py
```

Exact data manifest checked by SHA256, source revisions pinned in report; if changed upstream, reproduction refuses rather than silently substitutes. Public data raw text not included. Code MIT; original TinyStories model/tokenizer MIT. Derived assistant checkpoint conservatively CC BY-SA 3.0 from Dolly (Databricks Inc. and applicable Wikipedia contributors) and Everyday Conversations Apache-2.0. Sources [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a) and [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k/tree/14f543216b9ba42b6b951dc5bd199460d193b162).
