# Dusty8M general-assistant SFT: negative result, not a product release

This isolated experiment uses the MIT-licensed [Dusty8M base](https://huggingface.co/mkhordoo/dusty-8m-base/tree/193c3f0845038d2d801c00885c8bcec33e383e18), exact 7,868,672 parameters, official architecture source (MIT notice retained), and real public SQuAD v2, Dolly 15K and Everyday Conversations. The model's declared MIT license does not change the licenses of its data sources. No raw data, source-token arrays, private prompts or derivative model weights are distributed here.

| Experiment | Full-weight updates | Supervised answer tokens | Actual held-out answerable generation |
|---|---:|---:|---:|
| First multi-domain SFT | 300 | 21,608 | 0/14 |
| New balanced answerability SFT | 400 | 30,627 | 0/11 novel, 0/12 actual source |

The first context teacher-forced accuracy of 91.64% is misleading: 28/32 test context items were unknown. The second stage intentionally balances answerability and selects on generated answerable matches first, then actual source exact answers, then abstention, then loss. It learns to say "Unknown." (11/12 actual source unknown versus 0/12 previous; 2/2 novel unknown). It still fails every meaningful test answerable. No general chat upgrade is promoted.

Exact metrics, model/receipt hashes, data counts and caveats are in negative-report.json. The final checkpoints are offline evidence, not release assets. We do not claim this architecture cannot learn with substantially longer and better training. The current model is not a competent assistant. Both pilots are actual CPU PyTorch training, not a Rattle-native GPU or ESP32 claim. Prior separate Rattle tokenizer/KV proof is documented in the parent repository; it does not prove these neural models.

## Reproduce from exact public inputs

Use an isolated machine with CPU PyTorch 2.6.0+cpu and tokenizers 1.0.1 (the tested tokenizer exposes Tokenizer.compile()), one thread, at least 3 GiB available, and a new workspace. Source manifests include exact SHA-256; current dataset-server bytes can change, in which case materialization fails closed. The Dolly fresh revision mismatch was rejected. No replacement data is silently used. Do not reuse an existing workspace.

    python materialize.py NEW_WORKSPACE
    cd NEW_WORKSPACE/dusty-mit-esp32-20261225/base
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python prepare.py
    nice -n 19 python -u train.py
    python prepare-balanced-one-per-train-group.py
    cp balanced-frozen-data.json balanced-frozen-initial.json
    python prepare_balanced.py
    nice -n 19 python -u train_balanced.py

Training selects exclusively using DEV; final stock/prior/selected TEST is evaluated only after selection. Original and new source groups are separated, fresh diagnostic prompts are self-authored and frozen before generation. Pattern scoring is diagnostic rather than semantic proof; reported meaningful results were manually inspected. The first regex missed one correct contraction-based abstention, noted in the report. New fresh source holdouts include balanced source context; the new source-level direct control is only four documents, and no new multi-turn teacher-forced rows fit the disjoint split. Novel direct and multi-turn prompt tests remain independent.

## Next scientifically distinct path (not run)

Do not spend more on another loss-only repetition of this pilot. A model-native learned span/copy auxiliary can train exact source start/end and no-answer labels from genuinely held-out public passages. For causally generated answers, use a differentiable copy/vocabulary mixture and a sequence-level exact-match/abstention evaluation. Keep source-span QA distinct from general open-domain dialogue; no external retrieval or hard-coded answers. Use genuine generation and uncertainty gates before integration. Alternatively choose a larger explicitly licensed instruction base for an explicitly PSRAM-capable board; quantify flash, SRAM, KV/cache and actual board speed separately. No physical board run or weight/firmware fit claim appears here.
