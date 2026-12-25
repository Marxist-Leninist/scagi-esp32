# Experimental QA and dialogue study (25 Dec 2026)

**Not a qualified assistant.** The recommended TinyStories 260K pretrained story-completion firmware and browser baseline remain unchanged. These are three independent research arms, including two negative evaluations and one useful native memory kernel. No physical ESP32 board, Rattle theorem, or end-to-end board performance claim is made for these new CPU arms.

## 1. Full neural assistant continuation — rejected

Exact previous Rattle-GPU checkpoint, commit [569ac0e](https://github.com/Marxist-Leninist/scagi-esp32/tree/569ac0e7da25f32c88e47aeb2091dd59f826debf/stories260k/experiments/gpu-rattle-mixed-v1). This continuation trains every actual weight of the 5-layer Transformer using NumPy reverse-mode and Adam (not Rattle in this CPU phase). All 11 tensor-family directional gradient checks passed (maximum absolute finite-difference discrepancy 0.000511). We preserve real assistant role text and exact EOS, reject unsupported length rather than truncating targets, and select only on Dolly dev NLL. 1,200 actual updates, DEV-only selected step 200, 381 s including evaluation. 3,000 public Dolly source rows sampled; actual fitting split counts in manifest. Everyday train has 1,000 single-turn and **only four fitting multi-turn examples** at context 96. The train/dev/test Dolly partition is deterministic instruction SHA, and duplicate instructions are filtered.

- Dolly held-out 1,123 assistant tokens: NLL 4.26766 → 3.45548; top-1 24.04% → 30.63%. Later training heavily overfit, so the released checkpoint is the dev-selected early checkpoint, not the final weights.
- Actual fresh 24 prompts: no coherent useful direct answer. One of 21 regex matches was a false positive, `There are seven seasonssics in the sun.`; all five multi-turn cases failed. No success claim. Inspect `generation-receipt.json` for every generated response. The model is a negative research artifact, not recommended firmware. Full selected binary SHA256 `62a435054da9991e11c1521d11472af07f1ff9920350a09d761529c85c19573f`.

## 2. Separate supplied-context span QA — rejected

SQuAD2 title-disjoint training/development/test: 2,000 / 407 / 693, 1,853 usable training rows, 64,855 actual gradient updates, 35 epochs. Bounded candidate spans (max 8 words, supplied context max 256 words), lexical and learned 24-hidden-unit MLP. Test FP32 F1 45.91%, but lexical baseline F1 45.31% mostly abstention, and learned span EM 44.88% below baseline 45.31%. Quantized neural weights test F1 45.75%; 626/693 abstentions. The packed IDF approximation was not independently requalified and this experiment is not a portable model claim. Do not deploy as general or contextual QA.

## 3. Practical internal neural KV and tokenizer

`kv8.c` is a native C candidate: per-position/per-KV-head int8 K and V with actual float scales, and streaming causal online softmax. Integrated in a genuine 5-layer previous GPU-selected model forward, all 16 actual 192-token contexts, 3,072 positions, 1,572,864 logits compared against FP32 cache on the same model. 97.949% argmax agreement and NLL 1.660017 → 1.663752; max logit error 2.30744 (not bit identical). Actual internal cache input arrays 245,760 → 92,160 bytes (62.5% reduction; 2.667x compression). No external retrieval. The remaining graph in this qualification is NumPy, not a complete native board inference; preserve actual FP32 arithmetic and device-specific checks before deployment. Subnormal inputs and invalid rows/indices rejected or handled as documented.

`bounded_tokenizer.c` is an independent capacity-safe, lossless C tokenizer using the exact native 512-token vocabulary. No partial output on insufficient capacity/invalid UTF8. 155/155 actual native/reference token-ID and byte parity tests, 309 insufficient-capacity sentinels, five malformed UTF8 and five malformed tables, three invalid special/ID controls. Tested inputs up to 750 UTF-8 bytes, including embedded NUL. Indexed candidate median host time ~0.009 ms vs linear ~0.072 ms (uncontrolled host timing, not physical ESP32), 9,224-byte x86-64 state plus caller-owned buffers. GCC x86-64 static stack usage init80/encode160/decode80 bytes; not a target compiler measurement. Input capacity is distinct from model context: the model must still explicitly reject or handle a prompt exceeding its supported context.

Why 192 matters: full retained real Everyday dialogue examples (no truncation or fabricated text) were 4 at 96 context, 43 at 128, 216 at 160, 643 at 192 and 1,324 at 256. Next experiment is a fresh genuine multi-turn training and QA split at context 192 using the native compact cache after qualification, not merely further fitting the failed 96-context arm.

## Reproduction

Python 3.12, NumPy; C99 compiler. No private data, prompts, or raw corpora included. Public source rows pinned by exact raw SHA256; remote viewer changes should stop rather than silently alter the experiment. Run in a new directory with adequate CPU/RAM and network:

```sh
python fetch_base.py
python fetch_rows.py
python fetch_everyday.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python span_qa.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python train_full.py
cc -std=c99 -O2 -Wall -Wextra -Werror -shared -fPIC bounded_tokenizer.c -o libbounded_tokenizer.so
python test_tokenizer.py
cc -std=c99 -O2 -Wall -Wextra -Werror -shared -fPIC kv8.c -lm -o libkv8.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_kv8_native.py
```

The recorded training run used a wall-time guard; CPU speed may change completed training steps. The selected checkpoint and original receipt are provided independently. Training code and native C are MIT. TinyStories model/tokenizer original MIT, Karpathy tinyllamas. Dolly dataset Copyright 2023 Databricks, Inc. and applicable Wikipedia contributors, CC BY-SA 3.0; conservatively license derived assistant checkpoint CC BY-SA 3.0. Everyday Conversations Apache-2.0. SQuAD2 dataset CC BY-SA 4.0; conservatively license derived QA model CC BY-SA 4.0. Source datasets and revisions:
- [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a)
- [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k/tree/14f543216b9ba42b6b951dc5bd199460d193b162)
- [SQuAD2](https://huggingface.co/datasets/rajpurkar/squad_v2/tree/3ffb306f725f7d2ce8394bc1873b24868140c412)
