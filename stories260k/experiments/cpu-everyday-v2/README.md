# Fresh short-dialogue CPU fine-tuning, rank-16 vs actual last FFN (experimental)
Actual pretrained Stories260K, comparison on public HuggingFaceTB/everyday-conversations-llama3.1-2k Apache-2.0 revision 14f543216b9ba42b6b951dc5bd199460d193b162, 1,000 train and 100 heldout dialogues split 50 dev/50 test, plus TinyStories training rows and fresh validation rows500–599 (50/50 dev/test). All exact row source hashes and split document hashes in manifest.json, no raw corpus distributed. Train on first two substantive role-marked pairs per dialogue; identical mixed story/dialogue target draws per arm. Both CPU NumPy arms 1,200×128=153,600 target draws and dev-only selection; guard story dev loss no worse than baseline+0.10 and chat-dev improvement. Actual last FFN arm modifies W1/W2/W3 and the two RMSNorm vectors; base embeddings and preceding model frozen. Rank16 learns output residual only. No Rattle/GPU claim for this CPU fallback.

| Model | Story test NLL | Story accuracy | Dialogue test NLL | Dialogue accuracy |
|---|---:|---:|---:|---:|
| Base pretrained | 1.43142 | 63.03% | 3.12641 | 33.31% |
| Rank16 output | 1.37739 | 63.31% | 2.74469 | 37.94% |
| Last FFN + RMSNorm | 1.37110 | 63.25% | 2.49172 | 40.91% |

Story test 3,200 native-token targets; chat test 1,816 answer-token targets. Both adapters selected step1,200 from dev, exact checkpoints saved and reloaded. The initial training process completed both arms but the final independent prompt parser expected the wrong field; raw failure retained privately and public log path redacted. Resume script evaluated exact saved checkpoints without training rerun, checked dev metrics against original log. Actual 12 independent prompt completions are incoherent/irrelevant for direct questions across all models. Fine-tuning improved predictive loss, not demonstrated assistant intelligence. No candidate replaces actual pretrained firmware/browser. See receipt.json and both source files for all outcomes.
