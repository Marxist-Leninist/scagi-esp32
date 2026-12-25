# Actual Rattle GPU full-model fine-tune (experimental)
A real 640-step full-model fine-tune of the MIT Stories260K checkpoint on existing GTX1650 sm75. No new rental. All model parameters trained using PyTorch neural graph/autograd with the actual Rattle-generated GPU AdamW PTX optimizer, padded 16,800-lane chunks. Four explicit 160-step phases reset optimizer moments; 10,240 actual optimizer kernel launches. 298,061 prediction targets (245,760 TinyStories and 52,301 masked Everyday Conversations answer tokens), 40.69s measured run, Torch CUDA allocated peak48,913,920B. Actual GPU smoke parity on 268,800 padded lanes: parameter max abs7.45e-9, m exact, v max2.27e-13; invalid step161 rejected. One-step checkpoint and every phase checkpoint reloaded exactly; all six checkpoint names plus three receipts recovered off-device by exact SHA before further work. No whole Transformer/optimizer machine correctness proof, only prior scoped Rattle guard/offset proof and actual GPU evidence.
 
Data: pinned public roneneldan/TinyStories revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64, CDLA-Sharing-1.0; short public HuggingFaceTB/everyday-conversations-llama3.1-2k revision 14f543216b9ba42b6b951dc5bd199460d193b162, Apache-2.0. Exact train/dev/test document hashes, source row pins and answer masks recorded in the preparation manifests. 8,192 story train and 512+512 dev/test docs; 1,000 short-chat train and 50+50 heldout conversations. Native SentencePiece tokenizer retained, compact OpenAI vocabulary experiment remains separate. Neither raw datasets nor user prompts are sent over browser inference.

| Full-model heldout | Baseline FP32 | GPU candidate FP32 |
|---|---:|---:|
| Dialogue NLL (1,933 answer tokens) | 2.93482 | 2.11824 |
| Dialogue accuracy | 35.70% | 50.18% |
| Story NLL (32,768 positions) | 1.26582 | 1.31652 |
| Story accuracy | 66.73% | 64.06% |

Selected phase4 solely by minimum chat-dev NLL subject to story-dev NLL ≤ baseline +0.10. Full exact `receipt.json` records all phases. Selected checkpoint SHA-256 `06ba09a0f4d01647bebf1cce3b932dc4f25eac7bbc39dcb23940affc0d938c76`. All raw phase snapshots retained privately, selected full model is here.

Actual portable int8 candidate host compiled (warnings as errors), unchanged 276,192-byte weight payload, 5,711-byte tokenizer and 127,972-byte heap state at ctx96. Additional 414 heldout dialogue targets: original int8 NLL3.17169 /31.16% accuracy, GPU candidate int8 NLL2.44226 /44.20%, candidate FP32 2.43419 /44.69%. On 2,048 story targets: original int8 NLL1.20714 /66.41%, candidate int8 1.25962 /65.19%. Browser ES module exact tokenizer parity and all 46,592 logits within 5e-8 printed-reference rounding, 91/91 argmax vs actual candidate C. No ESP-IDF physical build, device speed or flashed claim.

**Qualitative gate failed:** all 12 independently predeclared direct-question prompts still had irrelevant/incoherent answers; Santa/Snowy speaker-role example did not maintain dialogue. The GPU training substantially improved heldout predictive loss, not established chatbot intelligence. Default pretrained firmware/browser/story model unchanged. This separate candidate is available for honest experiments.

## Reproduce candidate inference
```sh
cc -O2 -std=c11 portable/stories.c portable/host.c -lm -o candidate
./candidate "User: Hello! How are you today?
Assistant:"
node browser/test.mjs ./candidate
```
For ESP-IDF, run `idf.py set-target esp32` or `esp32s3`, then `idf.py build`, from this directory. Not physically tested. Browser import `generate` from `browser/engine.mjs`; no remote prompts. The code is MIT, Rattle kernel source Apache-2.0, inherited MIT model weights and tokenizer from Karpathy. Data attribution as above; no raw data redistributed.
