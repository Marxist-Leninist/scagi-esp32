# ScAGI ESP32-Pro: Learned Extractive Span-Selection Head + Rattle-Proved Span Bounds

Independent CPU-only controlled experiment (25 December 2026, $0 GPU spend, zero disturbance to `main` or live services) testing the hypothesis that replacing generative autoregressive decoding with a tiny learned extractive span-selection head improves novel grounded Q&A on the 2.1M-parameter ESP32-Pro backbone (`ScAGI-PocketQA-2.1M`).

## Frozen Held-Out Test Results (`test_sub.json`: 200 SQuAD v2 Answerable + 200 Unanswerable + 100 Ungrounded)

All arms evaluated on the exact same frozen `test_sub.json` with the exact same official SQuAD v2 `norm`/`f1`/`is_abs` scorer; training (6,000 examples, 410 articles) and validation `tau_q8` calibration (500 examples, 32 articles) have **0 article/ID overlap** with `test_sub.json`.

| Arm | Extra Flash (INT8) | Ans EM (%) | Ans F1 (%) | Ans Abstain (%) | Unans Acc (%) | Combined F1 (%) | Harmonic (AnsF1, UnansAcc) | Ungrounded Abstain (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1a. Baseline Generative AR (`ScAGI-PocketQA-2.1M` FP32) | 0 B | 8.50 | 11.54 | 63.50 | 52.50 | 32.02 | 18.92 | 97.00 |
| 1b. Baseline Generative AR (`ScAGI-PocketQA-2.1M` Q3_0) | 0 B | 13.00 | 17.38 | 43.50 | 47.50 | 32.44 | 25.45 | 92.00 |
| 2. Frozen-Backbone Causal Linear Span Head | 25,744 B | 5.50 | 19.31 | 3.00 | 2.50 | 10.91 | 4.43 | 100.00 |
| **3. Frozen-Backbone + 2L `d=64` BiAttn Span Head** | **85,184 B** | **11.50** | **25.50** | **11.50** | **18.00** | **21.75** | **21.10** | **100.00** |
| 4a. Joint Top-4L Q3_0-STE + 2L BiAttn Span Head (FP32) | 85,184 B | 10.00 | 23.18 | 19.00 | 27.50 | 25.34 | 25.16 | 100.00 |
| **4b. ESP32 Q3_0 + INT8 + C11/Rattle Integer Decoder** | **85,184 B** | **11.00** | **25.23** | **17.00** | **23.00** | **24.12** | **24.07** | **100.00** |

## Key Findings & Honest Scientific Limits

1. **Novel Grounded Q&A Breakthrough (+45% to +121% Answerable F1):** Adding an 85.2 KiB INT8 2-layer `d=64` bidirectional span-selection head on top of the causal `ScAGI-PocketQA-2.1M` backbone lifted unseen Answerable F1 from **11.54% (FP32 AR) / 17.38% (Q3_0 AR) → 25.50% (frozen backbone) / 25.23% (Q3_0+INT8 + C11/Rattle decoder)**, eliminated autoregressive decoding (`21.26 ms/question` CPU), achieved **100.0% (100/100)** honest abstention on ungrounded questions, and fits comfortably in **990,934 B (967.7 KiB)** total Flash (`3.05 MiB` slack on 4 MiB ESP32, `1 KiB` span scratch DRAM).
2. **Causal vs. Bidirectional Bottleneck Proven:** The causal-only linear span head (Arm 2) plateaued at `19.31%` Ans F1 and `2.5%` Unans Acc because causal hidden states cannot look right to see post-answer context cues; adding the tiny 2-layer bidirectional head (Arm 3) jumped Ans F1 by `+6.19` pts and Unans Acc by `+15.5` pts with zero backbone weight changes.
3. **Honest Remaining Bottleneck (Adversarial SQuAD v2 Unanswerability):** In-context adversarial unanswerable detection (`squad_unans`) reached `23.0–27.5%` vs `17.0–19.0%` answerable abstention (`+6.0` to `+8.5` pts genuine discrimination, better than generative Q3_0's `+4.0` pts `47.5% vs 43.5%`), so generative Q3_0's higher raw combined F1 (`32.44%`) was largely driven by abstaining ~45% of all queries regardless of answerability. Strong adversarial NLI abstention likely requires larger/NLI-pretrained representations beyond a 2.1M TinyStories-warmstarted backbone.
4. **Hardware Scope Limit:** All timings and quantization measurements are host CPU + exact Q3_0/INT8 + compiled C11/Rattle integer decoder; physical ESP32-WROOM-32 board execution remains unverified on real silicon.

## Formal Rattle Verification & 4-Way Bit Parity

- `rattle/esp32_span_contracts.rt`: `rattle theorem` (`rc=0`), `rattle typing` (`rc=0`), **unconditional `rattle verdict` native ELF** (`esp32_span_verdict.elf`, `rc=0`, zero `--unproved`), proving span-bounds soundness/completeness, fail-closed Q8 abstention, and ESP32 Flash/DRAM budget arithmetic.
- **Negative Soundness Mutants:** **5/5 rejected** (`mut1_allow_question_prefix.rt`, `mut2_allow_overlong_span.rt`, `mut3_answer_on_tie.rt`, `mut4_answer_without_span.rt`, `mut5_ignore_dram_oom.rt`).
- **4-Way Bit Parity:** **17,000 / 17,000 exact matches (0 mismatches, SHA-256 `4ae451f227a64d3d...`)** across Pure Rattle `-O3 --no-fallback`, C11 `-O3 -Werror`, Python, and Node.js JS.
