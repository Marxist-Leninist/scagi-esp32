#!/usr/bin/env python3
"""4-Way Bit-Parity Verification for ScAGI ESP32-Pro Learned Span-Selection Head."""
from __future__ import annotations
import ctypes, hashlib, json, random, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def py_span_valid(c_start, c_end, seq_len, max_span, s, e):
    if seq_len > 128 or c_end <= c_start or c_end > seq_len or max_span == 0 or max_span > 32:
        return 0
    if s < c_start or e < s or e >= c_end or (e - s + 1) > max_span:
        return 0
    return 1


def py_abstain_decide(has_span, best_span_off, abstain_off, tau_off):
    if has_span != 1:
        return 0
    return 1 if best_span_off > (abstain_off + tau_off) else 0


def py_budget_ok(bf, hf, fc, db, ss, dc):
    if bf + hf > fc or db + ss > dc:
        return 0
    return 1


def main() -> int:
    lib_r = ctypes.CDLL(str(ROOT / "rattle" / "out" / "libscagi_esp32_span_rattle.so"))
    for fn, nargs in [
        ("sg_esp32_span_valid_rattle", 6),
        ("sg_esp32_abstain_decide_rattle", 4),
        ("sg_esp32_span_budget_ok_rattle", 6),
    ]:
        f = getattr(lib_r, fn)
        f.argtypes = [ctypes.c_uint64] * nargs
        f.restype = ctypes.c_uint64

    lib_c = ctypes.CDLL(str(ROOT / "c_engine" / "libscagi_esp32_span_c.so"))
    for fn, nargs in [
        ("sg_esp32_span_valid_c", 6),
        ("sg_esp32_abstain_decide_c", 4),
        ("sg_esp32_span_budget_ok_c", 6),
    ]:
        f = getattr(lib_c, fn)
        f.argtypes = [ctypes.c_uint64] * nargs
        f.restype = ctypes.c_uint64

    rng = random.Random(20261225)
    span_vecs = [
        (18, 120, 128, 16, 40, 44), (18, 120, 128, 16, 5, 10),
        (18, 18, 128, 16, 18, 18), (18, 120, 128, 16, 40, 56),
        (18, 120, 129, 16, 40, 44), (0, 128, 128, 32, 0, 31),
        (0, 128, 128, 32, 0, 32), (10, 50, 50, 0, 10, 10),
        (10, 50, 50, 33, 10, 10), (10, 50, 50, 16, 25, 24),
    ]
    while len(span_vecs) < 10000:
        seq = rng.choice([0, 32, 64, 128, 129])
        cs = rng.randint(0, max(0, min(seq, 40)))
        ce = rng.randint(0, min(seq + 2, 130))
        ms = rng.choice([0, 1, 8, 16, 32, 33])
        s = rng.randint(0, 130)
        e = rng.randint(0, 130)
        span_vecs.append((cs, ce, seq, ms, s, e))

    abs_vecs = [
        (0, 65000, 100, 0), (1, 33000, 32768, 232), (1, 33001, 32768, 232),
        (2, 65000, 0, 0), (1, 0, 0, 0), (1, 131072, 65535, 65535),
    ]
    while len(abs_vecs) < 5000:
        abs_vecs.append((rng.choice([0, 1, 1, 1, 2]), rng.randint(0, 131072), rng.randint(0, 65535), rng.randint(0, 65535)))

    bud_vecs = [
        (905750, 25600, 4194304, 153088, 1024, 212992),
        (905750, 25600, 4194304, 153088, 1024, 135168),
        (905750, 25600, 4194304, 87296, 1024, 135168),
        (4194304, 1, 4194304, 1000, 100, 2000),
    ]
    while len(bud_vecs) < 2000:
        bud_vecs.append((
            rng.randint(500000, 4500000), rng.randint(1024, 131072), 4194304,
            rng.randint(50000, 250000), rng.randint(256, 8192), rng.choice([135168, 212992]),
        ))

    js_path = ROOT / "js" / "esp32_span_js.js"
    node_code = (
        "const fs = require('fs');\n"
        f"const E = require({json.dumps(str(js_path))});\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "process.stdout.write(JSON.stringify({\n"
        "  span: d.span.map(v => E.sgEsp32SpanValid(...v)),\n"
        "  abs: d.abs.map(v => E.sgEsp32AbstainDecide(...v)),\n"
        "  bud: d.bud.map(v => E.sgEsp32SpanBudgetOk(...v)),\n"
        "}));\n"
    )
    js_out = json.loads(subprocess.run(
        ["node", "-e", node_code],
        input=json.dumps({"span": span_vecs, "abs": abs_vecs, "bud": bud_vecs}),
        capture_output=True, text=True, check=True,
    ).stdout)

    mm = 0
    h = hashlib.sha256()
    for i, v in enumerate(span_vecs):
        r, c, p, j = lib_r.sg_esp32_span_valid_rattle(*v), lib_c.sg_esp32_span_valid_c(*v), py_span_valid(*v), js_out["span"][i]
        if not (r == c == p == j): mm += 1
        h.update(f"s:{r}\n".encode())
    for i, v in enumerate(abs_vecs):
        r, c, p, j = lib_r.sg_esp32_abstain_decide_rattle(*v), lib_c.sg_esp32_abstain_decide_c(*v), py_abstain_decide(*v), js_out["abs"][i]
        if not (r == c == p == j): mm += 1
        h.update(f"a:{r}\n".encode())
    for i, v in enumerate(bud_vecs):
        r, c, p, j = lib_r.sg_esp32_span_budget_ok_rattle(*v), lib_c.sg_esp32_span_budget_ok_c(*v), py_budget_ok(*v), js_out["bud"][i]
        if not (r == c == p == j): mm += 1
        h.update(f"b:{r}\n".encode())

    summary = {
        "span_vectors": len(span_vecs),
        "abstain_vectors": len(abs_vecs),
        "budget_vectors": len(bud_vecs),
        "total_vectors_4way": len(span_vecs) + len(abs_vecs) + len(bud_vecs),
        "total_mismatches_4way": mm,
        "parity_sha256": h.hexdigest(),
    }
    print(json.dumps(summary, indent=2))
    (ROOT / "rattle" / "out" / "parity_result.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if mm == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
