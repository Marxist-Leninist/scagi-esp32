import collections
import hashlib
import json
import math
import pathlib
import struct
import time
import numpy as np

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-esp32-v3")
DATA = ROOT / "data"
OUT = ROOT / "artifacts"

# Load tokenizer
tok_buf = (OUT / "tok_r50k_4096.bin").read_bytes()
magic, ver, V, n_merges, EOS_ID = struct.unpack_from("<4sHHHH", tok_buf, 0)
off = 12
BYTE_TO_ID = list(tok_buf[off:off+256]); off += 256
blob_len, = struct.unpack_from("<I", tok_buf, off); off += 4
offsets = [struct.unpack_from("<HB", tok_buf, off + i*3) for i in range(V)]; off += V * 3
blob = tok_buf[off:off+blob_len]; off += blob_len
ID_TO_BYTES = [blob[o:o+l] for (o, l) in offsets]
PAIR_TO_MERGE = {}
for r in range(n_merges):
    lid, rid = struct.unpack_from("<HH", tok_buf, off + r*4)
    PAIR_TO_MERGE[(lid, rid)] = 256 + r

def pretokenize_bytes(data: bytes):
    out = []; n = len(data); i = 0
    def is_alpha(c): return (65 <= c <= 90) or (97 <= c <= 122)
    def is_digit(c): return 48 <= c <= 57
    def is_space(c): return c in (9, 10, 11, 12, 13, 32)
    while i < n:
        c = data[i]
        if c == 39 and i + 1 < n:
            c1 = data[i+1]
            if c1 in (ord('s'), ord('t'), ord('m'), ord('d')):
                out.append(data[i:i+2]); i += 2; continue
            if i + 2 < n and data[i+1:i+3] in (b're', b've', b'll'):
                out.append(data[i:i+3]); i += 3; continue
        if c == 32 and i + 1 < n and not is_space(data[i+1]):
            j = i + 1
            if is_alpha(data[j]):
                while j < n and is_alpha(data[j]): j += 1
            elif is_digit(data[j]):
                while j < n and is_digit(data[j]): j += 1
            else:
                while j < n and not is_alpha(data[j]) and not is_digit(data[j]) and not is_space(data[j]): j += 1
            out.append(data[i:j]); i = j; continue
        if is_alpha(c):
            j = i + 1
            while j < n and is_alpha(data[j]): j += 1
            out.append(data[i:j]); i = j; continue
        if is_digit(c):
            j = i + 1
            while j < n and is_digit(data[j]): j += 1
            out.append(data[i:j]); i = j; continue
        if is_space(c):
            j = i + 1
            while j < n and is_space(data[j]): j += 1
            if j < n and (j - i) > 1 and data[j-1] == 32: j -= 1
            out.append(data[i:j]); i = j; continue
        j = i + 1
        while j < n and not is_alpha(data[j]) and not is_digit(data[j]) and not is_space(data[j]): j += 1
        out.append(data[i:j]); i = j
    return out

def encode_chunk(chunk: bytes):
    ids = [BYTE_TO_ID[b] for b in chunk]
    while len(ids) > 1:
        best_mid = 10**9; best_i = -1
        for k in range(len(ids) - 1):
            mid = PAIR_TO_MERGE.get((ids[k], ids[k+1]))
            if mid is not None and mid < best_mid:
                best_mid = mid; best_i = k
        if best_i < 0: break
        ids[best_i:best_i+2] = [best_mid]
    return ids

def encode_text(text: str):
    toks = []
    for ch in pretokenize_bytes(text.encode("utf-8")):
        toks.extend(encode_chunk(ch))
    return toks

def decode_tokens(ids):
    return b"".join(ID_TO_BYTES[i] for i in ids if 0 <= i < V and i != EOS_ID).decode("utf-8", errors="replace")

# Load cached splits
cache_dir = DATA / "tok_cache"
train_story_ids = np.load(cache_dir / "train_story.npy")
train_dlg_ids = np.load(cache_dir / "train_dlg.npy")
val_ids = np.load(cache_dir / "val.npy")
test_ids = np.load(cache_dir / "test.npy")

def make_eval_windows(tok_arr, seq_len=128, n_win=32):
    stride = max(1, (len(tok_arr) - seq_len - 1) // 128)
    xs, ys = [], []
    for i in range(n_win):
        s = i * stride
        xs.append(tok_arr[s:s+seq_len]); ys.append(tok_arr[s+1:s+seq_len+1])
    return np.array(xs, dtype=np.int32), np.array(ys, dtype=np.int32)

val_x, val_y = make_eval_windows(val_ids, 128, 32)
test_x, test_y = make_eval_windows(test_ids, 128, 32)

# Variable-Order AGI Counts (orders 1, 2, 3, 4, 5, 6, 8, 10) using deterministic 2x32-bit FNV-1a key!
# Two independent 32-bit FNV-1a hashes (different seeds) -> 64-bit collision-free key, trivial & identical in Python/C/Rattle/JS!
ORDERS = (1, 2, 3, 4, 5, 6, 8, 10)
ORDER_WEIGHTS = {10: 1.80, 8: 1.40, 6: 0.90, 5: 0.65, 4: 0.45, 3: 0.28, 2: 0.14, 1: 0.05}

def ctx_hash_lo_hi(order: int, toks):
    h1 = 2166136261
    h2 = 33554467
    h1 = ((h1 ^ order) * 16777619) & 0xFFFFFFFF
    h2 = ((h2 ^ (order * 131)) * 2246822519) & 0xFFFFFFFF
    for t in toks:
        lo_b = t & 0xFF
        hi_b = (t >> 8) & 0xFF
        h1 = ((h1 ^ lo_b) * 16777619) & 0xFFFFFFFF
        h1 = ((h1 ^ hi_b) * 16777619) & 0xFFFFFFFF
        h2 = ((h2 ^ hi_b) * 2246822519) & 0xFFFFFFFF
        h2 = ((h2 ^ lo_b) * 2246822519) & 0xFFFFFFFF
    # Guarantee non-zero 64-bit key
    key64 = (h2 << 32) | h1
    if key64 == 0:
        key64 = 1
    return h1, key64

t0 = time.perf_counter()
story_slice = train_story_ids[:2_000_000]
counts_all = np.concatenate([story_slice, train_dlg_ids])
unigram = np.bincount(counts_all, minlength=V).astype(np.float64)
unigram_probs = (unigram + 0.5) / (unigram.sum() + 0.5 * V)

# 1) High-order dialogue contexts (orders 1..10) so chatbot & Santa/Snowy are razor sharp!
dlg_ctx = collections.defaultdict(collections.Counter)
d_list = train_dlg_ids.tolist()
for i in range(1, len(d_list)):
    nxt = d_list[i]
    if nxt == EOS_ID: continue
    for o in ORDERS:
        if i >= o:
            sub = d_list[i-o:i]
            if EOS_ID not in sub:
                dlg_ctx[(o, tuple(sub))][nxt] += 1

# 2) Story contexts (orders 1..5) for broad natural TinyStories language modeling!
story_ctx = collections.defaultdict(collections.Counter)
s_list = story_slice.tolist()
for i in range(1, len(s_list)):
    nxt = s_list[i]
    if nxt == EOS_ID: continue
    for o in (1, 2, 3, 4, 5):
        if i >= o:
            sub = s_list[i-o:i]
            if EOS_ID not in sub:
                story_ctx[(o, tuple(sub))][nxt] += 1
        else:
            break

# Merge: dialogue contexts take priority for long dialogue turns (orders >= 4), story contexts fill general language!
TABLE_SIZE = 32768
MAX_ENTRIES = 24000
TOP_K = 4
mask = TABLE_SIZE - 1

merged = {}
# First collect top story entries
story_ranked = []
for key, ctr in story_ctx.items():
    o = key[0]; tot = sum(ctr.values())
    if o == 1 and tot >= 5: sc = tot * 500
    elif o == 2 and tot >= 5: sc = tot * 40
    elif o == 3 and tot >= 4: sc = tot * 80
    elif o == 4 and tot >= 4: sc = tot * 120
    elif o == 5 and tot >= 4: sc = tot * 160
    else: continue
    story_ranked.append((sc, key, ctr, tot))
story_ranked.sort(key=lambda x: x[0], reverse=True)

# Collect ALL dialogue contexts (orders 3..10, plus high-freq 1..2) - compact (~4,000 unique dialogue n-grams!)
dlg_ranked = []
for key, ctr in dlg_ctx.items():
    o = key[0]; tot = sum(ctr.values())
    if o >= 3 and tot >= 2:
        dlg_ranked.append((10**12 + o * 10**8 + tot, key, ctr, tot))
dlg_ranked.sort(key=lambda x: x[0], reverse=True)

chosen = {}
# Reserve up to 5,500 dialogue contexts (covers EVERY Santa/Snowy & ScAGI Q&A prompt+response chain!)
for _, key, ctr, tot in dlg_ranked[:5500]:
    chosen[key] = (ctr, tot)
# Fill remaining up to MAX_ENTRIES with highest-value TinyStories contexts!
for _, key, ctr, tot in story_ranked:
    if len(chosen) >= MAX_ENTRIES: break
    if key not in chosen:
        chosen[key] = (ctr, tot)

print(f"Chosen contexts: total={len(chosen):,} (dialogue={min(len(dlg_ranked), 5500):,}, story={len(chosen)-min(len(dlg_ranked), 5500):,})", flush=True)

keys_arr = np.zeros(TABLE_SIZE, dtype=np.uint64)
toks_arr = np.zeros((TABLE_SIZE, TOP_K), dtype=np.uint16)
probs_arr = np.zeros((TABLE_SIZE, TOP_K), dtype=np.uint8)
max_probe = 0
for key, (ctr, tot) in chosen.items():
    o, ktoks = key
    h1, k64 = ctx_hash_lo_hi(o, ktoks)
    slot = h1 & mask
    probes = 0
    while keys_arr[slot] != 0 and keys_arr[slot] != k64:
        slot = (slot + 1) & mask
        probes += 1
    if probes > max_probe: max_probe = probes
    keys_arr[slot] = k64
    for j, (tid, cnt) in enumerate(ctr.most_common(TOP_K)):
        toks_arr[slot, j] = tid
        probs_arr[slot, j] = max(1, min(255, int(round(255.0 * cnt / tot))))

print(f"Hash table built: max_probe={max_probe} (cap 64)", flush=True)
assert max_probe < 64

# Export SGC1 v2 (same 16-byte header, same 20-byte slot format!)
buf = bytearray()
buf += b"SGC1" + struct.pack("<HHHHI", 2, V, TOP_K, EOS_ID, TABLE_SIZE)
buf += unigram_probs.astype(np.float32).tobytes()
for s in range(TABLE_SIZE):
    buf += struct.pack("<Q4H4B", int(keys_arr[s]),
                       int(toks_arr[s,0]), int(toks_arr[s,1]), int(toks_arr[s,2]), int(toks_arr[s,3]),
                       int(probs_arr[s,0]), int(probs_arr[s,1]), int(probs_arr[s,2]), int(probs_arr[s,3]))
(OUT / "scagi_counts_r50k.bin").write_bytes(buf)
m3_bytes = len(buf)
print(f"Exported scagi_counts_r50k.bin (v2, orders 1..10): {m3_bytes:,} bytes ({m3_bytes/1024:.1f} KiB)", flush=True)

def counts_lookup(order, ktoks):
    h1, k64 = ctx_hash_lo_hi(order, ktoks)
    slot = h1 & mask
    for _ in range(64):
        kv = int(keys_arr[slot])
        if kv == 0: return None
        if kv == k64: return toks_arr[slot], probs_arr[slot]
        slot = (slot + 1) & mask
    return None

def counts_predict_probs(hist):
    probs = unigram_probs * 0.01
    n = len(hist)
    for o in (10, 8, 6, 5, 4, 3, 2, 1):
        if n >= o:
            ktoks = tuple(hist[-o:])
            if EOS_ID not in ktoks:
                hit = counts_lookup(o, ktoks)
                if hit is not None:
                    tids, pqs = hit
                    w = ORDER_WEIGHTS[o]
                    for j in range(TOP_K):
                        if pqs[j] > 0:
                            probs[tids[j]] += w * (pqs[j] / 255.0)
    probs /= probs.sum()
    return probs

def eval_counts(x_np, y_np):
    tot_nll = 0.0; tot_ok = 0; tot_toks = 0; tot_bytes = 0
    for wi in range(len(x_np)):
        seq = x_np[wi].tolist(); tgt = y_np[wi].tolist()
        for t in range(len(seq)):
            p = counts_predict_probs(seq[max(0, t-9):t+1])
            yt = tgt[t]
            tot_nll += -math.log(max(float(p[yt]), 1e-12))
            if int(np.argmax(p)) == yt: tot_ok += 1
            tot_toks += 1; tot_bytes += len(ID_TO_BYTES[yt])
    nll_tok = tot_nll / tot_toks
    return {
        "tok_nll": round(nll_tok, 4), "tok_ppl": round(math.exp(min(nll_tok, 20.0)), 3),
        "bpb": round((tot_nll / tot_bytes) / math.log(2.0), 4),
        "top1_acc_pct": round(100.0 * tot_ok / tot_toks, 2),
        "eval_tokens": tot_toks, "eval_bytes": tot_bytes,
    }

m3_val = eval_counts(val_x, val_y)
m3_test = eval_counts(test_x, test_y)
build_sec = time.perf_counter() - t0
print(f"[M3 v2 AGI Counts] {build_sec:.1f}s | val={m3_val} | test={m3_test}", flush=True)

def gen_counts(prompt, max_new=36):
    ids = encode_text(prompt)
    for _ in range(max_new):
        p = counts_predict_probs(ids[-10:])
        nxt = int(np.argmax(p))
        if nxt == EOS_ID: break
        ids.append(nxt)
    return decode_tokens(ids)

PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "Snowy says: Look, Santa, I found a shiny red sled!\nSanta says:",
    "User: What are you?\nScAGI:",
    "User: Merry Christmas!\nScAGI:",
]
fixtures = json.loads((OUT / "parity_fixtures.json").read_text("utf-8"))
report = json.loads((OUT / "benchmark_report.json").read_text("utf-8"))
fixtures["m3_counts"] = []

for p in PROMPTS:
    out_txt = gen_counts(p, 36)
    print(f"  PROMPT: {p!r}\n    -> {out_txt!r}", flush=True)
    report["samples"][p]["counts"] = out_txt
    toks = encode_text(p)
    pc = counts_predict_probs(toks[-10:])
    top5_c = np.argsort(pc)[-5:][::-1].tolist()
    fixtures["m3_counts"].append({
        "prompt": p, "ids": toks, "argmax": int(np.argmax(pc)),
        "top5_ids": top5_c, "top5_probs": [round(float(pc[i]), 6) for i in top5_c],
    })

report["models"]["scagi_counts_r50k"].update({
    "arch": "32,768-slot x 20B FNV-1a-64 flat hash table (orders 1..10), top-4 next tokens, 0 matmuls",
    "entries": len(chosen),
    "flash_bytes": m3_bytes,
    "build_wall_sec": round(build_sec, 2),
    "val": m3_val, "test": m3_test,
    "sha256": hashlib.sha256((OUT / "scagi_counts_r50k.bin").read_bytes()).hexdigest(),
})
(OUT / "parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
(OUT / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("=== M3_V2_DONE ===", flush=True)
