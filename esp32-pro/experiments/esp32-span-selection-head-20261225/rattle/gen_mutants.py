#!/usr/bin/env python3
"""Generate 5 negative soundness mutants for `esp32_span_contracts.rt`."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = (ROOT / "esp32_span_contracts.rt").read_text(encoding="utf-8")
MUT = ROOT / "mutants"
MUT.mkdir(parents=True, exist_ok=True)

MUTANTS = {
    "mut1_allow_question_prefix.rt": (
        "if s < c_start { return 0; }",
        "// mutant: allow extracting tokens from question prefix\n  if s > 10000 { return 0; }",
    ),
    "mut2_allow_overlong_span.rt": (
        "if e - s + 1 > max_span { return 0; }",
        "if e - s > max_span { return 0; }",
    ),
    "mut3_answer_on_tie.rt": (
        "if best_span_off > threshold {\n    return 1;\n  }",
        "if best_span_off >= threshold {\n    return 1;\n  }",
    ),
    "mut4_answer_without_span.rt": (
        "if has_span != 1 { return 0; }",
        "if has_span > 1 { return 0; }",
    ),
    "mut5_ignore_dram_oom.rt": (
        "if dram_base + span_scratch > dram_cap { return 0; }",
        "// mutant: ignore DRAM OOM check\n  if dram_base > 9999999 { return 0; }",
    ),
}

for fn, (old, new) in MUTANTS.items():
    assert old in BASE, f"Missing target in {fn}"
    (MUT / fn).write_text(BASE.replace(old, new, 1), encoding="utf-8")
print(f"Generated {len(MUTANTS)} ESP32 span soundness mutants in {MUT}")
