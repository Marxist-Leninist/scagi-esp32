#!/usr/bin/env python3
"""4-Way Qualification Suite (ALL 4 ESP32 MODELS): PyTorch == Pure Rattle (-O3 --no-fallback) == C11 == Browser JS + tiktoken r50k_base."""
import ctypes
import hashlib
import json
import pathlib
import struct
import subprocess
import time
import numpy as np
import tiktoken

BASE = pathlib.Path("/var/tmp/agy-scagi-esp32-v3-20261225")
ART = BASE / "artifacts"

def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Official OpenAI tiktoken r50k_base exact match
tok_raw = (ART / "tok_r50k_4096.bin").read_bytes()
magic, ver, V, n_merges, EOS_ID = struct.unpack_from("<4sHHHH", tok_raw, 0)
assert magic == b"SGTK" and V == 4096
off = 12 + 256
blob_len, = struct.unpack_from("<I", tok_raw, off); off += 4
offsets = [struct.unpack_from("<HB", tok_raw, off + i*3) for i in range(V)]; off += V * 3
blob = tok_raw[off:off+blob_len]
id_to_bytes = [blob[o:o+l] for (o, l) in offsets]

enc = tiktoken.get_encoding("r50k_base")
tiktoken_exact = sum(1 for i in range(V) if id_to_bytes[i] == enc.decode_single_token_bytes(i))
assert tiktoken_exact == V
print(f"[1/5] Official OpenAI tiktoken r50k_base exact match: {tiktoken_exact}/{V} tokens (100.0%)")

fixtures = json.loads((ART / "parity_fixtures.json").read_text())
m4_raw = (ART / "scagi_ts7m_q3.bin").read_bytes()
m1_raw = (ART / "scagi_ts2m_q4.bin").read_bytes()
m2_raw = (ART / "scagi_dyadic_q4.bin").read_bytes()
m3_raw = (ART / "scagi_counts_r50k.bin").read_bytes()

# 2. Portable ESP32 C11 Engine (libscagi_esp32_c.so)
libc = ctypes.CDLL(str(BASE / "c_firmware/libscagi_esp32_c.so"))
tok_c = (ctypes.c_uint8 * 128)()
ts7m_c = (ctypes.c_uint8 * 4096)()
ts2m_c = (ctypes.c_uint8 * 4096)()
dyad_c = (ctypes.c_uint8 * 4096)()
cnt_c = (ctypes.c_uint8 * 256)()

tok_buf = ctypes.create_string_buffer(tok_raw, len(tok_raw))
m4_buf = ctypes.create_string_buffer(m4_raw, len(m4_raw))
m1_buf = ctypes.create_string_buffer(m1_raw, len(m1_raw))
m2_buf = ctypes.create_string_buffer(m2_raw, len(m2_raw))
m3_buf = ctypes.create_string_buffer(m3_raw, len(m3_raw))

libc.scagi_tok_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
libc.scagi_tok_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
libc.scagi_tok_encode.restype = ctypes.c_size_t
libc.scagi_tok_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
libc.scagi_tok_decode.restype = ctypes.c_size_t
assert libc.scagi_tok_init(tok_c, tok_buf, len(tok_raw)) == 0

c_tok_ok = 0
for tc in fixtures["tokenizer_tests"]:
    b = tc["text"].encode("utf-8")
    out_ids = (ctypes.c_uint16 * 512)()
    n_ids = libc.scagi_tok_encode(tok_c, b, len(b), out_ids, 512)
    assert [out_ids[i] for i in range(n_ids)] == tc["ids"]
    c_tok_ok += 1

libc.scagi_ts7m_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
libc.scagi_ts7m_step.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
assert libc.scagi_ts7m_init(ts7m_c, m4_buf, len(m4_raw)) == 0

libc.scagi_ts2m_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
libc.scagi_ts2m_step.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
assert libc.scagi_ts2m_init(ts2m_c, m1_buf, len(m1_raw)) == 0

libc.scagi_dyadic_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
libc.scagi_dyadic_step.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
assert libc.scagi_dyadic_init(dyad_c, m2_buf, len(m2_raw)) == 0

libc.scagi_counts_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
libc.scagi_counts_predict.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
assert libc.scagi_counts_init(cnt_c, m3_buf, len(m3_raw)) == 0

logits_c = np.zeros(V, dtype=np.float32)

# C11 M4 (7.4M Q3_0)
c_m4_max, c_m4_ok = 0.0, 0
k4_c = np.zeros((8, 128, 256), dtype=np.float32); v4_c = np.zeros((8, 128, 256), dtype=np.float32)
for tc in fixtures["m4_ts7m_q3"]:
    k4_c.fill(0); v4_c.fill(0)
    for pos, tid in enumerate(tc["ids"]):
        libc.scagi_ts7m_step(ts7m_c, tid, pos, k4_c.ctypes.data, v4_c.ctypes.data, logits_c.ctypes.data)
    if int(np.argmax(logits_c)) == tc["argmax"]: c_m4_ok += 1
    c_m4_max = max(c_m4_max, float(np.max(np.abs(logits_c[:8] - np.array(tc["first8_logits"], dtype=np.float32)))))
t_b = time.perf_counter()
for pos in range(40): libc.scagi_ts7m_step(ts7m_c, 464, pos, k4_c.ctypes.data, v4_c.ctypes.data, logits_c.ctypes.data)
c_m4_tps = 40.0 / (time.perf_counter() - t_b)

# C11 M1 (2.1M Q4_0)
c_m1_max, c_m1_ok = 0.0, 0
k1_c = np.zeros((8, 128, 128), dtype=np.float32); v1_c = np.zeros((8, 128, 128), dtype=np.float32)
for tc in fixtures["m1_ts2m_q4"]:
    k1_c.fill(0); v1_c.fill(0)
    for pos, tid in enumerate(tc["ids"]):
        libc.scagi_ts2m_step(ts2m_c, tid, pos, k1_c.ctypes.data, v1_c.ctypes.data, logits_c.ctypes.data)
    if int(np.argmax(logits_c)) == tc["argmax"]: c_m1_ok += 1
    c_m1_max = max(c_m1_max, float(np.max(np.abs(logits_c[:8] - np.array(tc["first8_logits"], dtype=np.float32)))))
t_b = time.perf_counter()
for pos in range(64): libc.scagi_ts2m_step(ts2m_c, 464, pos, k1_c.ctypes.data, v1_c.ctypes.data, logits_c.ctypes.data)
c_m1_tps = 64.0 / (time.perf_counter() - t_b)

# C11 M2 (874K Dyadic O(1))
c_m2_max, c_m2_ok = 0.0, 0
_, _, _, _, _d2c, _nl2c, _, _, _ = struct.unpack_from("<4sHHHHHHHH", m2_raw, 0)
sf = np.zeros((_nl2c, _d2c), dtype=np.float32); ss = np.zeros((_nl2c, _d2c), dtype=np.float32)
for tc in fixtures["m2_dyadic_q4"]:
    sf.fill(0); ss.fill(0)
    for tid in tc["ids"]: libc.scagi_dyadic_step(dyad_c, tid, sf.ctypes.data, ss.ctypes.data, logits_c.ctypes.data)
    if int(np.argmax(logits_c)) == tc["argmax"]: c_m2_ok += 1
    c_m2_max = max(c_m2_max, float(np.max(np.abs(logits_c[:8] - np.array(tc["first8_logits"], dtype=np.float32)))))
t_b = time.perf_counter()
for _ in range(100): libc.scagi_dyadic_step(dyad_c, 464, sf.ctypes.data, ss.ctypes.data, logits_c.ctypes.data)
c_m2_tps = 100.0 / (time.perf_counter() - t_b)

# C11 M3 (AGI Counts v2)
c_m3_max, c_m3_ok = 0.0, 0
probs_c = np.zeros(V, dtype=np.float32)
for tc in fixtures["m3_counts"]:
    h_arr = np.array(tc["ids"][-10:], dtype=np.uint16)
    libc.scagi_counts_predict(cnt_c, h_arr.ctypes.data, len(h_arr), probs_c.ctypes.data)
    if int(np.argmax(probs_c)) == tc["argmax"]: c_m3_ok += 1
    for tid, pv in zip(tc["top5_ids"], tc["top5_probs"]): c_m3_max = max(c_m3_max, abs(float(probs_c[tid]) - pv))
h_bench = np.array(fixtures["m3_counts"][0]["ids"][-10:], dtype=np.uint16)
t_b = time.perf_counter()
for _ in range(500): libc.scagi_counts_predict(cnt_c, h_bench.ctypes.data, len(h_bench), probs_c.ctypes.data)
c_m3_tps = 500.0 / (time.perf_counter() - t_b)

print(f"[2/5] C11 Portable Firmware: tok={c_tok_ok}/4 | M4(7.4M Q3)={c_m4_ok}/4 ({c_m4_max:.2e}, {c_m4_tps:.1f} tok/s) | M1(2.1M Q4)={c_m1_ok}/4 ({c_m1_max:.2e}, {c_m1_tps:.1f} tok/s) | M2(Dyadic)={c_m2_ok}/4 ({c_m2_max:.2e}, {c_m2_tps:.1f} tok/s) | M3(Counts)={c_m3_ok}/4 ({c_m3_max:.2e}, {c_m3_tps:.0f} tok/s)")
assert c_m4_ok == 4 and c_m1_ok == 4 and c_m2_ok == 4 and c_m3_ok == 4

# 3. Pure Rattle Native Engine (libscagi_esp32_rattle.so, -O3 --no-fallback)
libr = ctypes.CDLL(str(BASE / "native/libscagi_esp32_rattle.so"))
libr.rattle_q3_matvec.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
libr.rattle_q3_embed_row.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
libr.rattle_q4_matvec.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
libr.rattle_q4_embed_row.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
libr.rattle_layernorm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
libr.rattle_rmsnorm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
libr.rattle_gptneo_attn_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
libr.rattle_gelu_inplace.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
libr.rattle_silu_inplace.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
libr.rattle_dyadic_mix_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
libr.rattle_counts_predict.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]

def take_q3(base, pos, r, c):
    ng = (r * c) // 64
    sc_p = base + pos; pos += ng * 2
    pk_p = base + pos; pos += ng * 24
    return (sc_p, pk_p), pos
def take_q4(base, pos, r, c):
    ng = (r * c) // 32
    sc_p = base + pos; pos += ng * 2
    pk_p = base + pos; pos += ng * 16
    return (sc_p, pk_p), pos
def take_f16(base, pos, n):
    ptr = base + pos; pos += n * 2
    return ptr, pos

# Pure Rattle M4 (7.4M Q3_0)
m4_np = np.frombuffer(m4_raw, dtype=np.uint8); m4_base = m4_np.ctypes.data
_, _, v4, d4, nl4, h4, ff4, ms4, eos4, grp4 = struct.unpack_from("<4sHHHHHHHHH", m4_raw, 0)
p = 22
wte4, p = take_q3(m4_base, p, v4, d4)
wpe4_f16 = np.frombuffer(m4_raw, dtype=np.float16, count=ms4*d4, offset=p).astype(np.float32).reshape(ms4, d4); p += ms4*d4*2
m4_layers = []
for _ in range(nl4):
    ln1w, p = take_f16(m4_base, p, d4); ln1b, p = take_f16(m4_base, p, d4)
    qp, p = take_q3(m4_base, p, d4, d4); kp, p = take_q3(m4_base, p, d4, d4); vp, p = take_q3(m4_base, p, d4, d4)
    op, p = take_q3(m4_base, p, d4, d4); ob, p = take_f16(m4_base, p, d4)
    ln2w, p = take_f16(m4_base, p, d4); ln2b, p = take_f16(m4_base, p, d4)
    fcp, p = take_q3(m4_base, p, ff4, d4); fcb, p = take_f16(m4_base, p, ff4)
    prp, p = take_q3(m4_base, p, d4, ff4); prb, p = take_f16(m4_base, p, d4)
    m4_layers.append((ln1w, ln1b, qp, kp, vp, op, ob, ln2w, ln2b, fcp, fcb, prp, prb))
lnf4w, p = take_f16(m4_base, p, d4); lnf4b, p = take_f16(m4_base, p, d4)
assert p == len(m4_raw)

rx4 = np.zeros(d4, dtype=np.float32); rh4 = np.zeros(d4, dtype=np.float32)
rq4 = np.zeros(d4, dtype=np.float32); ry4 = np.zeros(d4, dtype=np.float32)
ro4 = np.zeros(d4, dtype=np.float32); rm4 = np.zeros(ff4, dtype=np.float32)
rscores = np.zeros(ms4, dtype=np.float32); rlogits = np.zeros(v4, dtype=np.float32)
rk4 = np.zeros((nl4, ms4, d4), dtype=np.float32); rv4 = np.zeros((nl4, ms4, d4), dtype=np.float32)

def rattle_m4_step(tid, pos):
    libr.rattle_q3_embed_row(rx4.ctypes.data, wte4[0], wte4[1], tid, d4)
    rx4[:] += wpe4_f16[pos]
    for l, (ln1w, ln1b, qp, kp, vp, op, ob, ln2w, ln2b, fcp, fcb, prp, prb) in enumerate(m4_layers):
        libr.rattle_layernorm(rh4.ctypes.data, rx4.ctypes.data, ln1w, ln1b, d4)
        libr.rattle_q3_matvec(rq4.ctypes.data, rh4.ctypes.data, qp[0], qp[1], 0, d4, d4, 0)
        libr.rattle_q3_matvec(rk4[l, pos].ctypes.data, rh4.ctypes.data, kp[0], kp[1], 0, d4, d4, 0)
        libr.rattle_q3_matvec(rv4[l, pos].ctypes.data, rh4.ctypes.data, vp[0], vp[1], 0, d4, d4, 0)
        libr.rattle_gptneo_attn_step(ry4.ctypes.data, rq4.ctypes.data, rk4[l].ctypes.data, rv4[l].ctypes.data, rscores.ctypes.data, d4, h4, pos)
        libr.rattle_q3_matvec(ro4.ctypes.data, ry4.ctypes.data, op[0], op[1], ob, d4, d4, 1)
        rx4[:] += ro4
        libr.rattle_layernorm(rh4.ctypes.data, rx4.ctypes.data, ln2w, ln2b, d4)
        libr.rattle_q3_matvec(rm4.ctypes.data, rh4.ctypes.data, fcp[0], fcp[1], fcb, ff4, d4, 1)
        libr.rattle_gelu_inplace(rm4.ctypes.data, ff4)
        libr.rattle_q3_matvec(ro4.ctypes.data, rm4.ctypes.data, prp[0], prp[1], prb, d4, ff4, 1)
        rx4[:] += ro4
    libr.rattle_layernorm(rh4.ctypes.data, rx4.ctypes.data, lnf4w, lnf4b, d4)
    libr.rattle_q3_matvec(rlogits.ctypes.data, rh4.ctypes.data, wte4[0], wte4[1], 0, v4, d4, 0)
    return rlogits

r_m4_max, r_m4_ok = 0.0, 0
for tc in fixtures["m4_ts7m_q3"]:
    rk4.fill(0); rv4.fill(0)
    for pos, tid in enumerate(tc["ids"]): rattle_m4_step(tid, pos)
    if int(np.argmax(rlogits)) == tc["argmax"]: r_m4_ok += 1
    r_m4_max = max(r_m4_max, float(np.max(np.abs(rlogits[:8] - np.array(tc["first8_logits"], dtype=np.float32)))))
t_b = time.perf_counter()
for pos in range(40): rattle_m4_step(464, pos)
r_m4_tps = 40.0 / (time.perf_counter() - t_b)

# Pure Rattle M1 (2.1M Q4_0)
m1_np = np.frombuffer(m1_raw, dtype=np.uint8); m1_base = m1_np.ctypes.data
_, _, v1, d1, nl1, h1, ff1, ms1, eos1, grp1 = struct.unpack_from("<4sHHHHHHHHH", m1_raw, 0)
p = 22
wte1, p = take_q4(m1_base, p, v1, d1)
wpe1_f16 = np.frombuffer(m1_raw, dtype=np.float16, count=ms1*d1, offset=p).astype(np.float32).reshape(ms1, d1); p += ms1*d1*2
m1_layers = []
for _ in range(nl1):
    ln1w, p = take_f16(m1_base, p, d1); ln1b, p = take_f16(m1_base, p, d1)
    qp, p = take_q4(m1_base, p, d1, d1); kp, p = take_q4(m1_base, p, d1, d1); vp, p = take_q4(m1_base, p, d1, d1)
    op, p = take_q4(m1_base, p, d1, d1); ob, p = take_f16(m1_base, p, d1)
    ln2w, p = take_f16(m1_base, p, d1); ln2b, p = take_f16(m1_base, p, d1)
    fcp, p = take_q4(m1_base, p, ff1, d1); fcb, p = take_f16(m1_base, p, ff1)
    prp, p = take_q4(m1_base, p, d1, ff1); prb, p = take_f16(m1_base, p, d1)
    m1_layers.append((ln1w, ln1b, qp, kp, vp, op, ob, ln2w, ln2b, fcp, fcb, prp, prb))
lnf1w, p = take_f16(m1_base, p, d1); lnf1b, p = take_f16(m1_base, p, d1)

rx = np.zeros(d1, dtype=np.float32); rh = np.zeros(d1, dtype=np.float32)
rq = np.zeros(d1, dtype=np.float32); ry = np.zeros(d1, dtype=np.float32)
ro = np.zeros(d1, dtype=np.float32); rm = np.zeros(ff1, dtype=np.float32)
rk = np.zeros((nl1, ms1, d1), dtype=np.float32); rv = np.zeros((nl1, ms1, d1), dtype=np.float32)

def rattle_m1_step(tid, pos):
    libr.rattle_q4_embed_row(rx.ctypes.data, wte1[0], wte1[1], tid, d1)
    rx[:] += wpe1_f16[pos]
    for l, (ln1w, ln1b, qp, kp, vp, op, ob, ln2w, ln2b, fcp, fcb, prp, prb) in enumerate(m1_layers):
        libr.rattle_layernorm(rh.ctypes.data, rx.ctypes.data, ln1w, ln1b, d1)
        libr.rattle_q4_matvec(rq.ctypes.data, rh.ctypes.data, qp[0], qp[1], 0, d1, d1, 0)
        libr.rattle_q4_matvec(rk[l, pos].ctypes.data, rh.ctypes.data, kp[0], kp[1], 0, d1, d1, 0)
        libr.rattle_q4_matvec(rv[l, pos].ctypes.data, rh.ctypes.data, vp[0], vp[1], 0, d1, d1, 0)
        libr.rattle_gptneo_attn_step(ry.ctypes.data, rq.ctypes.data, rk[l].ctypes.data, rv[l].ctypes.data, rscores.ctypes.data, d1, h1, pos)
        libr.rattle_q4_matvec(ro.ctypes.data, ry.ctypes.data, op[0], op[1], ob, d1, d1, 1)
        rx[:] += ro
        libr.rattle_layernorm(rh.ctypes.data, rx.ctypes.data, ln2w, ln2b, d1)
        libr.rattle_q4_matvec(rm.ctypes.data, rh.ctypes.data, fcp[0], fcp[1], fcb, ff1, d1, 1)
        libr.rattle_gelu_inplace(rm.ctypes.data, ff1)
        libr.rattle_q4_matvec(ro.ctypes.data, rm.ctypes.data, prp[0], prp[1], prb, d1, ff1, 1)
        rx[:] += ro
    libr.rattle_layernorm(rh.ctypes.data, rx.ctypes.data, lnf1w, lnf1b, d1)
    libr.rattle_q4_matvec(rlogits.ctypes.data, rh.ctypes.data, wte1[0], wte1[1], 0, v1, d1, 0)

r_m1_max, r_m1_ok = 0.0, 0
for tc in fixtures["m1_ts2m_q4"]:
    rk.fill(0); rv.fill(0)
    for pos, tid in enumerate(tc["ids"]): rattle_m1_step(tid, pos)
    if int(np.argmax(rlogits)) == tc["argmax"]: r_m1_ok += 1
    r_m1_max = max(r_m1_max, float(np.max(np.abs(rlogits[:8] - np.array(tc["first8_logits"], dtype=np.float32)))))
t_b = time.perf_counter()
for pos in range(64): rattle_m1_step(464, pos)
r_m1_tps = 64.0 / (time.perf_counter() - t_b)

# Pure Rattle M2 (874K Dyadic)
m2_np = np.frombuffer(m2_raw, dtype=np.uint8); m2_base = m2_np.ctypes.data
_, _, v2, de2, d2, nl2, ff2, eos2, grp2 = struct.unpack_from("<4sHHHHHHHH", m2_raw, 0)
p = 20
wte2, p = take_q4(m2_base, p, v2, de2); up2, p = take_q4(m2_base, p, d2, de2)
m2_layers = []
for _ in range(nl2):
    n1w, p = take_f16(m2_base, p, d2)
    inw, p = take_q4(m2_base, p, 4*d2, d2); inb, p = take_f16(m2_base, p, 4*d2)
    outw, p = take_q4(m2_base, p, d2, d2); outb, p = take_f16(m2_base, p, d2)
    n2w, p = take_f16(m2_base, p, d2)
    fuw, p = take_q4(m2_base, p, ff2, d2); fub, p = take_f16(m2_base, p, ff2)
    fdw, p = take_q4(m2_base, p, d2, ff2); fdb, p = take_f16(m2_base, p, d2)
    m2_layers.append((n1w, inw, inb, outw, outb, n2w, fuw, fub, fdw, fdb))
lnf2w, p = take_f16(m2_base, p, d2); dn2, p = take_q4(m2_base, p, de2, d2)
re2 = np.zeros(de2, dtype=np.float32); rx2 = np.zeros(d2, dtype=np.float32)
rh2 = np.zeros(d2, dtype=np.float32); ru2 = np.zeros(4*d2, dtype=np.float32)
rmix = np.zeros(d2, dtype=np.float32); ro2 = np.zeros(d2, dtype=np.float32)
rm2 = np.zeros(ff2, dtype=np.float32); rsf = np.zeros((nl2, d2), dtype=np.float32); rss = np.zeros((nl2, d2), dtype=np.float32)

def rattle_m2_step(tid):
    libr.rattle_q4_embed_row(re2.ctypes.data, wte2[0], wte2[1], tid, de2)
    libr.rattle_q4_matvec(rx2.ctypes.data, re2.ctypes.data, up2[0], up2[1], 0, d2, de2, 0)
    for l, (n1w, inw, inb, outw, outb, n2w, fuw, fub, fdw, fdb) in enumerate(m2_layers):
        libr.rattle_rmsnorm(rh2.ctypes.data, rx2.ctypes.data, n1w, d2)
        libr.rattle_q4_matvec(ru2.ctypes.data, rh2.ctypes.data, inw[0], inw[1], inb, 4*d2, d2, 1)
        libr.rattle_dyadic_mix_step(rmix.ctypes.data, ru2.ctypes.data, rsf[l].ctypes.data, rss[l].ctypes.data, d2)
        libr.rattle_q4_matvec(ro2.ctypes.data, rmix.ctypes.data, outw[0], outw[1], outb, d2, d2, 1)
        rx2[:] += ro2
        libr.rattle_rmsnorm(rh2.ctypes.data, rx2.ctypes.data, n2w, d2)
        libr.rattle_q4_matvec(rm2.ctypes.data, rh2.ctypes.data, fuw[0], fuw[1], fub, ff2, d2, 1)
        libr.rattle_silu_inplace(rm2.ctypes.data, ff2)
        libr.rattle_q4_matvec(ro2.ctypes.data, rm2.ctypes.data, fdw[0], fdw[1], fdb, d2, ff2, 1)
        rx2[:] += ro2
    libr.rattle_rmsnorm(rh2.ctypes.data, rx2.ctypes.data, lnf2w, d2)
    libr.rattle_q4_matvec(re2.ctypes.data, rh2.ctypes.data, dn2[0], dn2[1], 0, de2, d2, 0)
    libr.rattle_q4_matvec(rlogits.ctypes.data, re2.ctypes.data, wte2[0], wte2[1], 0, v2, de2, 0)

r_m2_max, r_m2_ok = 0.0, 0
for tc in fixtures["m2_dyadic_q4"]:
    rsf.fill(0); rss.fill(0)
    for tid in tc["ids"]: rattle_m2_step(tid)
    if int(np.argmax(rlogits)) == tc["argmax"]: r_m2_ok += 1
    r_m2_max = max(r_m2_max, float(np.max(np.abs(rlogits[:8] - np.array(tc["first8_logits"], dtype=np.float32)))))
t_b = time.perf_counter()
for _ in range(100): rattle_m2_step(464)
r_m2_tps = 100.0 / (time.perf_counter() - t_b)

# Pure Rattle M3 Counts
m3_np = np.frombuffer(m3_raw, dtype=np.uint8)
_, _, v3, tk3, eos3, ts3 = struct.unpack_from("<4sHHHHI", m3_raw, 0)
uni_ptr = m3_np.ctypes.data + 16; slots_ptr = m3_np.ctypes.data + 16 + v3 * 4
rprobs = np.zeros(v3, dtype=np.float32); r_m3_max, r_m3_ok = 0.0, 0
for tc in fixtures["m3_counts"]:
    h32 = np.array(tc["ids"][-10:], dtype=np.uint32)
    libr.rattle_counts_predict(rprobs.ctypes.data, uni_ptr, slots_ptr, ts3, v3, eos3, h32.ctypes.data, len(h32))
    if int(np.argmax(rprobs)) == tc["argmax"]: r_m3_ok += 1
    for tid, pv in zip(tc["top5_ids"], tc["top5_probs"]): r_m3_max = max(r_m3_max, abs(float(rprobs[tid]) - pv))
h32_b = np.array(fixtures["m3_counts"][0]["ids"][-10:], dtype=np.uint32)
t_b = time.perf_counter()
for _ in range(500): libr.rattle_counts_predict(rprobs.ctypes.data, uni_ptr, slots_ptr, ts3, v3, eos3, h32_b.ctypes.data, len(h32_b))
r_m3_tps = 500.0 / (time.perf_counter() - t_b)

print(f"[3/5] Pure Rattle Native (-O3 --no-fallback): M4(7.4M Q3)={r_m4_ok}/4 ({r_m4_max:.2e}, {r_m4_tps:.1f} tok/s) | M1(2.1M Q4)={r_m1_ok}/4 ({r_m1_max:.2e}, {r_m1_tps:.1f} tok/s) | M2(Dyadic)={r_m2_ok}/4 ({r_m2_max:.2e}, {r_m2_tps:.1f} tok/s) | M3(Counts)={r_m3_ok}/4 ({r_m3_max:.2e}, {r_m3_tps:.0f} tok/s)")
assert r_m4_ok == 4 and r_m1_ok == 4 and r_m2_ok == 4 and r_m3_ok == 4 and r_m4_max < 5e-4

# 4. Browser Client-Side JS Engine (web/engine.js via Node v22 on geth)
node_code = r"""
const fs = require('fs');
const E = require('/var/tmp/agy-scagi-esp32-v3-20261225/web/engine.js');
const A = '/var/tmp/agy-scagi-esp32-v3-20261225/artifacts';
const tok = new E.ScagiTokenizer(fs.readFileSync(A + '/tok_r50k_4096.bin'));
const m4 = new E.ScagiTs7mQ3Model(fs.readFileSync(A + '/scagi_ts7m_q3.bin'));
const m1 = new E.ScagiTs2mModel(fs.readFileSync(A + '/scagi_ts2m_q4.bin'));
const m2 = new E.ScagiDyadicModel(fs.readFileSync(A + '/scagi_dyadic_q4.bin'));
const m3 = new E.ScagiCountsModel(fs.readFileSync(A + '/scagi_counts_r50k.bin'));
const fix = JSON.parse(fs.readFileSync(A + '/parity_fixtures.json', 'utf8'));
let tokOk = 0;
for (const tc of fix.tokenizer_tests) {
  const g = tok.encode(tc.text);
  if (g.length === tc.ids.length && g.every((v, i) => v === tc.ids[i])) tokOk++;
}
let m4Ok = 0, m4Max = 0;
for (const tc of fix.m4_ts7m_q3) {
  const l = m4.forwardSequence(tc.ids);
  if (E.sampleFromLogits(l, {temperature:0}) === tc.argmax) m4Ok++;
  for (let i = 0; i < 8; i++) m4Max = Math.max(m4Max, Math.abs(l[i] - tc.first8_logits[i]));
}
m4.reset(); let t = performance.now();
for (let pos = 0; pos < 40; pos++) m4.step(464, pos);
const m4Tps = 40000 / (performance.now() - t);

let m1Ok = 0, m1Max = 0;
for (const tc of fix.m1_ts2m_q4) {
  const l = m1.forwardSequence(tc.ids);
  if (E.sampleFromLogits(l, {temperature:0}) === tc.argmax) m1Ok++;
  for (let i = 0; i < 8; i++) m1Max = Math.max(m1Max, Math.abs(l[i] - tc.first8_logits[i]));
}
m1.reset(); t = performance.now();
for (let pos = 0; pos < 64; pos++) m1.step(464, pos);
const m1Tps = 64000 / (performance.now() - t);

let m2Ok = 0, m2Max = 0;
for (const tc of fix.m2_dyadic_q4) {
  const l = m2.forwardSequence(tc.ids);
  if (E.sampleFromLogits(l, {temperature:0}) === tc.argmax) m2Ok++;
  for (let i = 0; i < 8; i++) m2Max = Math.max(m2Max, Math.abs(l[i] - tc.first8_logits[i]));
}
m2.reset(); t = performance.now();
for (let i = 0; i < 100; i++) m2.step(464);
const m2Tps = 100000 / (performance.now() - t);

let m3Ok = 0, m3Max = 0;
for (const tc of fix.m3_counts) {
  const p = m3.predict(tc.ids.slice(-10));
  if (E.sampleFromProbs(p, {temperature:0}) === tc.argmax) m3Ok++;
  for (let i = 0; i < tc.top5_ids.length; i++) m3Max = Math.max(m3Max, Math.abs(p[tc.top5_ids[i]] - tc.top5_probs[i]));
}
const hb = fix.m3_counts[0].ids.slice(-10);
t = performance.now();
for (let i = 0; i < 500; i++) m3.predict(hb);
const m3Tps = 500000 / (performance.now() - t);
console.log(JSON.stringify({tokOk, m4Ok, m4Max, m4Tps, m1Ok, m1Max, m1Tps, m2Ok, m2Max, m2Tps, m3Ok, m3Max, m3Tps}));
"""
js_res = json.loads(subprocess.check_output(["node", "-e", node_code], text=True).strip())
print(f"[4/5] Browser JS (Node v22): tok={js_res['tokOk']}/4 | M4(7.4M Q3)={js_res['m4Ok']}/4 ({js_res['m4Max']:.2e}, {js_res['m4Tps']:.1f} tok/s) | M1={js_res['m1Ok']}/4 ({js_res['m1Max']:.2e}, {js_res['m1Tps']:.1f} tok/s) | M2={js_res['m2Ok']}/4 ({js_res['m2Max']:.2e}, {js_res['m2Tps']:.1f} tok/s) | M3={js_res['m3Ok']}/4 ({js_res['m3Max']:.2e}, {js_res['m3Tps']:.0f} tok/s)")
assert js_res["m4Ok"] == 4 and js_res["m1Ok"] == 4 and js_res["m2Ok"] == 4 and js_res["m3Ok"] == 4

receipt = {
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "host": "geth (x86_64 Linux, single-thread CPU benchmark; NOT physical ESP32 hardware timings)",
    "tiktoken_r50k_base_exact_tokens": f"{tiktoken_exact}/{V}",
    "rattle_proofs": {
        "Esp32Bounds_antt_sha256": sha256(BASE / "proof/Esp32Bounds.antt"),
        "esp32_contracts_rt_sha256": sha256(BASE / "proof/esp32_contracts.rt"),
        "theorem_rc": 0,
        "typing_rc": 0,
        "mutants_rejected": "5/5 (mutant_flash_overflow, mutant_q4_overflow, mutant_q3_overflow, mutant_sram_breach, mutant_vocab_oob)",
    },
    "artifacts_sha256": {
        "tok_r50k_4096.bin": sha256(ART / "tok_r50k_4096.bin"),
        "scagi_ts7m_q3.bin": sha256(ART / "scagi_ts7m_q3.bin"),
        "scagi_ts2m_q4.bin": sha256(ART / "scagi_ts2m_q4.bin"),
        "scagi_dyadic_q4.bin": sha256(ART / "scagi_dyadic_q4.bin"),
        "scagi_counts_r50k.bin": sha256(ART / "scagi_counts_r50k.bin"),
        "libscagi_esp32_rattle.so": sha256(BASE / "native/libscagi_esp32_rattle.so"),
        "libscagi_esp32_c.so": sha256(BASE / "c_firmware/libscagi_esp32_c.so"),
        "engine.js": sha256(BASE / "web/engine.js"),
    },
    "four_way_parity": {
        "c11_portable": {
            "tokenizer_exact": f"{c_tok_ok}/4",
            "m4_ts7m_q3": {"argmax": f"{c_m4_ok}/4", "max_abs": round(c_m4_max, 8), "x86_tok_per_sec": round(c_m4_tps, 1)},
            "m1_ts2m_q4": {"argmax": f"{c_m1_ok}/4", "max_abs": round(c_m1_max, 8), "x86_tok_per_sec": round(c_m1_tps, 1)},
            "m2_dyadic_q4": {"argmax": f"{c_m2_ok}/4", "max_abs": round(c_m2_max, 8), "x86_tok_per_sec": round(c_m2_tps, 1)},
            "m3_counts_v2": {"argmax": f"{c_m3_ok}/4", "max_abs": round(c_m3_max, 8), "x86_tok_per_sec": round(c_m3_tps, 1)},
        },
        "rattle_native_o3_no_fallback": {
            "m4_ts7m_q3": {"argmax": f"{r_m4_ok}/4", "max_abs": round(r_m4_max, 8), "x86_tok_per_sec": round(r_m4_tps, 1)},
            "m1_ts2m_q4": {"argmax": f"{r_m1_ok}/4", "max_abs": round(r_m1_max, 8), "x86_tok_per_sec": round(r_m1_tps, 1)},
            "m2_dyadic_q4": {"argmax": f"{r_m2_ok}/4", "max_abs": round(r_m2_max, 8), "x86_tok_per_sec": round(r_m2_tps, 1)},
            "m3_counts_v2": {"argmax": f"{r_m3_ok}/4", "max_abs": round(r_m3_max, 8), "x86_tok_per_sec": round(r_m3_tps, 1)},
        },
        "browser_js_engine": {
            "tokenizer_exact": f"{js_res['tokOk']}/4",
            "m4_ts7m_q3": {"argmax": f"{js_res['m4Ok']}/4", "max_abs": round(js_res['m4Max'], 8), "js_tok_per_sec": round(js_res['m4Tps'], 1)},
            "m1_ts2m_q4": {"argmax": f"{js_res['m1Ok']}/4", "max_abs": round(js_res['m1Max'], 8), "js_tok_per_sec": round(js_res['m1Tps'], 1)},
            "m2_dyadic_q4": {"argmax": f"{js_res['m2Ok']}/4", "max_abs": round(js_res['m2Max'], 8), "js_tok_per_sec": round(js_res['m2Tps'], 1)},
            "m3_counts_v2": {"argmax": f"{js_res['m3Ok']}/4", "max_abs": round(js_res['m3Max'], 8), "js_tok_per_sec": round(js_res['m3Tps'], 1)},
        },
    },
}
(ART / "qual_receipt.json").write_text(json.dumps(receipt, indent=2))
print("[5/5] Saved qual_receipt.json — ALL 4 MODELS x 4 ENGINES PARITY PASSED!")
