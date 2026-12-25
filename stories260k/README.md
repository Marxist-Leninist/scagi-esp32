# Stories260K — pretrained TinyStories Transformer for ESP32 (host-qualified)

A substantial separate upgrade to the original 9.77 KiB WikiText RNN. We use the actual open MIT [karpathy/tinyllamas Stories260K](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) checkpoint, trained on TinyStories. The checkpoint is a 5-layer Llama-style 64-wide Transformer, 8 query heads/4 KV heads, vocabulary 512, tied embeddings and SwiGLU. The included weights are derived by per-row symmetric int8 quantization; activations are quantized once per matmul, integer dots accumulate in int32, RMSNorm/attention/KV remain FP32. No network requirement or external inference.

## Try the real pretrained model on host
From repository root:
```sh
cc -O2 -std=c11 stories260k/main/stories.c stories260k/main/host.c -lm -o stories
./stories "Once upon a time, there was a little boy named Tim."
./stories "Santa: Merry Christmas, Snowy!
Snowy:"
```
The included static weights need no download. C library API in `main/stories.h`: `stories_new`, `stories_reset`, `stories_encode`, `stories_step`, `stories_piece`, `stories_sample`. `stories_step` returns actual 512 logits, not an externally scripted response. Default context 96, finite; stops on BOS/EOS/context full. Seeded generation may lose the requested dialogue roles; this is not yet an instruction model.

## ESP-IDF target
```sh
cd stories260k
idf.py set-target esp32   # or esp32s3
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```
Static read-only weight payload is **276,192 bytes**, tokenizer tables **5,711 bytes**. Actual C state size **127,972 bytes** at 96 context, heap allocated. Lower context builds can set `-DSTORIES_CTX=64` in compiler flags if RAM is tight. RTOS, serial, stack, code and allocator add overhead. No physical board, ESP-IDF compiler or on-device benchmark has yet been available. Flash, memory availability, and tok/s on classic ESP32/S3 remain unverified.

## Host evidence
Official exact checkpoint SHA-256 b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696. Reference original C code pinned [karpathy/llama2.c 350e04f](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb). Faithful Torch FP32 loader checked 27,648 logits vs that C reference, max abs 1.86e-5 (54/54 argmax). Actual quantized portable C compiled with warnings as errors; original native tokenizer IDs matched on 5 prompt streams; 91 positions/46,592 logits, 86/91 argmax. On 2,048 frozen held-out native token positions, FP32 loss 1.208678 nats/token and accuracy 66.21%, int8 C loss 1.207145 and accuracy 66.41%. This small test is not a new unseen evaluation of upstream pretraining: original TinyStories validation contamination is unknown, and samples were chosen before fine-tuning.

Reproduce the data and host comparator:
```sh
pip install numpy pyarrow sentencepiece tiktoken torch
python3 tools/fetch_stories260k.py
python3 tools/fetch_tinystories.py
python3 stories260k/tools/prepare_data.py
python3 stories260k/tools/export_quant.py
python3 stories260k/tests/test_host.py
```
All downloads use pinned revisions and exact SHA-256. Raw data stays in ignored `data/`; no raw story corpus is redistributed.

## OpenAI tokenizer experiment (separate, not swapped into pretrained weights)
The native 512-token SentencePiece vocabulary **cannot** be replaced by OpenAI token IDs without relearning embeddings and output mapping. A separate, lossless compact remap uses actual `tiktoken` `o200k_base` encoder, fingerprint bb5386e…, 256 byte tokens, BOS/EOS, and top 254 multi-byte IDs selected strictly from the training split; unretained tokens fall back to exact bytes. All 9,216 selected story documents round-tripped byte-exact. Test average bytes/token including BOS/EOS: byte baseline 0.998, compact 1.874, native SentencePiece 1.961. No full OpenAI tokenizer on MCU and no trained compact model quality claim yet.

## Rattle scope
Actual prior Rattle-generated sm75 AdamW PTX and scoped Rattle guard sources staged in `rattle/`; GPU fine-tuning wrapper uses that exact kernel for bounded 16,800-lane chunks and phase-local steps 1..160; actual new GPU run pending exclusive device access. PyTorch graph/autograd remains separate. The ESP32 inference uses portable C; the candidate signed integer dot Rattle source is not yet checked or deployed as native ESP32 code.

## Browser inference (local only)
`browser/engine.mjs` and `browser/weights.mjs` are a self-contained ES-module implementation of the same quantized Transformer. No prompts leave the browser. Import `generate` from `engine.mjs`; `generate(prompt,{maxNew:64,temperature:0.8,seed:20261225,context:96})` returns `{text,tokens,elapsedMs,context,used}`. `Stories260K` and `encode` are also exported for stepwise UI. Browser tokenizer and all 46,592 logits across 91 prompt positions matched the host C implementation within 5e-8 (printed C decimal representation), 91/91 argmax. Test with `node stories260k/browser/test.mjs ./stories`. This Node test is not a physical ESP32 benchmark.

The compact OpenAI vocabulary initializer `tools/adapt_vocab.py --mode compact --out data/stories260k/compact-initial.bin` maps 307 rows directly from the native pretrained vocabulary and initializes 203 unmatched rows using averaged native byte embeddings; BOS/EOS map to the native special rows. Transformer core is unchanged, classifier tied. This is an initialization only, not a trained compact tokenizer model or compatible native firmware export. See `tests/compact_initial.json`.

An additional staged Rattle integer-dot cross-sum candidate in `rattle/dot_cross/` has 65,536 exhaustive pair and 1,384 independent vector oracle checks, without new theorem/MIR/native execution. It is not substituted into actual C inference.
