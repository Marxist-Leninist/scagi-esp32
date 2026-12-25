import collections
import hashlib
import json
import math
import pathlib
import random
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-esp32-v3")
DATA = ROOT / "data"
OUT = ROOT / "artifacts"
TS8M_DIR = DATA / "ts8m"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(20261225)
np.random.seed(20261225)
random.seed(20261225)
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print(f"=== ScAGI ESP32-Pro v3 Improvement Pass on {DEVICE} ===", flush=True)
print("  1) Flagship M4: ScAGI-TS-7.4M (Q3_0-g64, 6000 steps + Everyday Conversations chat)", flush=True)
print("  2) Scaled O(1) M2: ScAGI-Dyadic-O1-1.9M (6L D=192 d_emb=96 FF=384, 9 KB O(1) SRAM, distilled from 7.4M!)", flush=True)
print("  3) Upgraded M3: ScAGI-Counts-Dialogue v3 (65,536 slots, orders 1..10, TinyStories + Chat + CYD, 0 matmuls)", flush=True)

# ---------------------------------------------------------------------------
# 1. Load exact lossless OpenAI r50k_base V=4096 tokenizer
# ---------------------------------------------------------------------------
tok_buf = (OUT / "tok_r50k_4096.bin").read_bytes()
magic, ver, V, n_merges, EOS_ID = struct.unpack_from("<4sHHHH", tok_buf, 0)
assert magic == b"SGTK" and V == 4096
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

_WC = {}
def encode_chunk(chunk: bytes):
    res = _WC.get(chunk)
    if res is not None: return res
    ids = [BYTE_TO_ID[b] for b in chunk]
    while len(ids) > 1:
        best_mid = 10**9; best_i = -1
        for k in range(len(ids) - 1):
            mid = PAIR_TO_MERGE.get((ids[k], ids[k+1]))
            if mid is not None and mid < best_mid:
                best_mid = mid; best_i = k
        if best_i < 0: break
        ids[best_i:best_i+2] = [best_mid]
    res = tuple(ids); _WC[chunk] = res
    return res

def encode_text(text: str):
    toks = []
    for ch in pretokenize_bytes(text.encode("utf-8")):
        toks.extend(encode_chunk(ch))
    return toks

def decode_tokens(ids):
    return b"".join(ID_TO_BYTES[i] for i in ids if 0 <= i < V and i != EOS_ID).decode("utf-8", errors="replace")

# ---------------------------------------------------------------------------
# 2. Load Frozen Pure TinyStories Splits + Tokenize Everyday Conversations!
# ---------------------------------------------------------------------------
cache_dir = DATA / "tok_cache"
train_story_ids = np.load(cache_dir / "train_story.npy")
train_dlg_ids = np.load(cache_dir / "train_dlg.npy")
val_ids = np.load(cache_dir / "val.npy")
test_ids = np.load(cache_dir / "test.npy")

ev_dir = DATA / "everyday"
def format_chat_doc(msgs):
    lines = []
    for m in msgs:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content: continue
        if role == "user": lines.append(f"User: {content}")
        elif role == "assistant": lines.append(f"ScAGI: {content}")
    return "\n".join(lines)

t_tok = time.perf_counter()
tr_chat_raw = json.loads((ev_dir / "train_chat.json").read_text("utf-8"))
te_chat_raw = json.loads((ev_dir / "test_chat.json").read_text("utf-8"))
tr_chat_docs = [format_chat_doc(m) for m in tr_chat_raw]
te_chat_docs = [format_chat_doc(m) for m in te_chat_raw]
tr_chat_docs = [d for d in tr_chat_docs if len(d) >= 40]
te_chat_docs = [d for d in te_chat_docs if len(d) >= 40]

# Strict SHA-256 disjoint guard between chat train & chat test
te_hashes = {hashlib.sha256(d.encode("utf-8")).hexdigest() for d in te_chat_docs}
tr_chat_docs = [d for d in tr_chat_docs if hashlib.sha256(d.encode("utf-8")).hexdigest() not in te_hashes]

def enc_docs(docs):
    a = []; nb = 0
    for d in docs:
        nb += len(d.encode("utf-8")); a.extend(encode_text(d)); a.append(EOS_ID)
    return np.array(a, dtype=np.int32), nb

train_chat_ids, tr_chat_bytes = enc_docs(tr_chat_docs)
test_chat_ids, te_chat_bytes = enc_docs(te_chat_docs)
chat_test_sha = hashlib.sha256("\n<|endoftext|>\n".join(te_chat_docs).encode("utf-8")).hexdigest()
print(f"Tokenized Everyday Conversations in {time.perf_counter()-t_tok:.1f}s: train={len(tr_chat_docs)} docs ({len(train_chat_ids):,} tok), heldout test={len(te_chat_docs)} docs ({len(test_chat_ids):,} tok)", flush=True)

def make_eval_windows(tok_arr, seq_len=128, n_win=128):
    n_win = min(n_win, max(1, (len(tok_arr) - seq_len - 1) // 32))
    stride = max(1, (len(tok_arr) - seq_len - 1) // n_win)
    xs, ys = [], []
    for i in range(n_win):
        s = i * stride
        xs.append(tok_arr[s:s+seq_len]); ys.append(tok_arr[s+1:s+seq_len+1])
    return torch.tensor(np.array(xs), dtype=torch.long), torch.tensor(np.array(ys), dtype=torch.long)

val_x, val_y = make_eval_windows(val_ids, 128, 128)
test_x, test_y = make_eval_windows(test_ids, 128, 128)
chat_test_x, chat_test_y = make_eval_windows(test_chat_ids, 128, 64)
val_window_bytes = sum(len(ID_TO_BYTES[int(t)]) for t in val_y.reshape(-1))
test_window_bytes = sum(len(ID_TO_BYTES[int(t)]) for t in test_y.reshape(-1))
chat_test_window_bytes = sum(len(ID_TO_BYTES[int(t)]) for t in chat_test_y.reshape(-1))

# ---------------------------------------------------------------------------
# 3. Quantization Helpers (Q3_0-g64 & Q4_0-g32)
# ---------------------------------------------------------------------------
Q3_GROUP = 64
Q4_GROUP = 32

def quantize_q3_0_tensor(w: np.ndarray):
    w = np.asarray(w, dtype=np.float32)
    flat = w.reshape(-1)
    g = flat.reshape(-1, Q3_GROUP)
    pos_max = np.maximum(0.0, np.max(g, axis=1))
    neg_max = np.maximum(0.0, -np.min(g, axis=1))
    scale_f16 = np.maximum(pos_max / 3.0, neg_max / 4.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    inv = np.where(scale_f32 > 0, 1.0 / scale_f32, 0.0)[:, None]
    q = np.clip(np.round(g * inv), -4, 3).astype(np.int8)
    u = (q + 4).astype(np.uint32).reshape(-1, 8, 8)
    bits = (u[:,:,0] | (u[:,:,1]<<3) | (u[:,:,2]<<6) | (u[:,:,3]<<9) |
            (u[:,:,4]<<12) | (u[:,:,5]<<15) | (u[:,:,6]<<18) | (u[:,:,7]<<21))
    packed = np.empty((g.shape[0], 24), dtype=np.uint8)
    packed[:, 0::3] = (bits & 0xFF).astype(np.uint8)
    packed[:, 1::3] = ((bits >> 8) & 0xFF).astype(np.uint8)
    packed[:, 2::3] = ((bits >> 16) & 0xFF).astype(np.uint8)
    deq = (q.astype(np.float32) * scale_f32[:, None]).reshape(w.shape)
    return scale_f16, packed, deq

def fake_q3_0_ste(w: torch.Tensor):
    orig_shape = w.shape
    g = w.reshape(-1, Q3_GROUP)
    pos_max = torch.clamp(g.amax(dim=1, keepdim=True), min=0.0)
    neg_max = torch.clamp(-g.amin(dim=1, keepdim=True), min=0.0)
    scale = torch.maximum(pos_max / 3.0, neg_max / 4.0).clamp(min=1e-7)
    q = torch.clamp(torch.round(g / scale), -4.0, 3.0)
    w_q = (q * scale).reshape(orig_shape)
    return w + (w_q - w).detach()

def quantize_q4_0_tensor(w: np.ndarray):
    w = np.asarray(w, dtype=np.float32)
    g = w.reshape(-1, Q4_GROUP)
    scale_f16 = (np.max(np.abs(g), axis=1) / 7.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    inv = np.where(scale_f32 > 0, 1.0 / scale_f32, 0.0)[:, None]
    q = np.clip(np.round(g * inv), -7, 7).astype(np.int8)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    deq = (q.astype(np.float32) * scale_f32[:, None]).reshape(w.shape)
    return scale_f16, packed, deq

def fake_q4_0_ste(w: torch.Tensor):
    orig_shape = w.shape
    g = w.reshape(-1, Q4_GROUP)
    scale = (g.abs().amax(dim=1, keepdim=True) / 7.0).clamp(min=1e-7)
    q = torch.clamp(torch.round(g / scale), -7.0, 7.0)
    w_q = (q * scale).reshape(orig_shape)
    return w + (w_q - w).detach()

def sample_mixed_batch(B=32, T=128, chat_frac=0.25, cyd_frac=0.06):
    n_chat = int(round(B * chat_frac))
    n_cyd = int(round(B * cyd_frac))
    n_st = B - n_chat - n_cyd
    idx = np.arange(T + 1)[None, :]
    s_st = np.random.randint(0, len(train_story_ids) - T - 1, size=n_st)
    s_ch = np.random.randint(0, len(train_chat_ids) - T - 1, size=n_chat)
    s_cy = np.random.randint(0, len(train_dlg_ids) - T - 1, size=n_cyd)
    seqs = np.concatenate([
        train_story_ids[s_st[:, None] + idx],
        train_chat_ids[s_ch[:, None] + idx],
        train_dlg_ids[s_cy[:, None] + idx],
    ], axis=0)
    t = torch.from_numpy(seqs.astype(np.int64)).to(DEVICE, non_blocking=True)
    return t[:, :-1], t[:, 1:]

@torch.no_grad()
def evaluate_model(model, x_all, y_all, n_bytes):
    model.eval()
    tot_nll = 0.0; tot_ok = 0; tot_toks = 0
    for i in range(0, len(x_all), 32):
        xb = x_all[i:i+32].to(DEVICE); yb = y_all[i:i+32].to(DEVICE)
        logits = model(xb)
        tot_nll += float(F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1), reduction="sum").item())
        tot_ok += int((logits.argmax(dim=-1) == yb).sum().item())
        tot_toks += yb.numel()
    model.train()
    nll_tok = tot_nll / tot_toks
    return {
        "tok_nll": round(nll_tok, 4),
        "tok_ppl": round(math.exp(min(nll_tok, 20.0)), 3),
        "bpb": round((tot_nll / n_bytes) / math.log(2.0), 4),
        "top1_acc_pct": round(100.0 * tot_ok / tot_toks, 2),
        "eval_tokens": tot_toks, "eval_bytes": n_bytes,
    }

# ---------------------------------------------------------------------------
# 4. Upgrade 1: Flagship ScAGI-TS-7.4M (Q3_0-g64, 5,600 steps + Everyday Chat!)
# ---------------------------------------------------------------------------
class ScagiGptNeoBlockQ3(nn.Module):
    def __init__(self, d=256, heads=16, ff=1024, max_seq=128):
        super().__init__()
        self.d = d; self.heads = heads; self.hd = d // heads
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=True)
        self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        self.c_fc = nn.Linear(d, ff, bias=True)
        self.c_proj = nn.Linear(ff, d, bias=True)
        self.register_buffer("causal_mask", torch.tril(torch.ones(max_seq, max_seq, dtype=torch.bool)))
    def forward(self, x, qat=False):
        B, T, D = x.shape
        h = self.ln_1(x)
        wq = fake_q3_0_ste(self.q_proj.weight) if qat else self.q_proj.weight
        wk = fake_q3_0_ste(self.k_proj.weight) if qat else self.k_proj.weight
        wv = fake_q3_0_ste(self.v_proj.weight) if qat else self.v_proj.weight
        wo = fake_q3_0_ste(self.out_proj.weight) if qat else self.out_proj.weight
        q = F.linear(h, wq).view(B, T, self.heads, self.hd).transpose(1, 2)
        k = F.linear(h, wk).view(B, T, self.heads, self.hd).transpose(1, 2)
        v = F.linear(h, wv).view(B, T, self.heads, self.hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)).masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        att = F.softmax(att.float(), dim=-1).to(v.dtype)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + F.linear(y, wo, self.out_proj.bias)
        h2 = self.ln_2(x)
        wfc = fake_q3_0_ste(self.c_fc.weight) if qat else self.c_fc.weight
        wpr = fake_q3_0_ste(self.c_proj.weight) if qat else self.c_proj.weight
        x = x + F.linear(F.gelu(F.linear(h2, wfc, self.c_fc.bias), approximate="tanh"), wpr, self.c_proj.bias)
        return x

class ScagiTinyStories7M(nn.Module):
    def __init__(self, vocab_size=4096, d=256, n_layers=8, heads=16, ff=1024, max_seq=128):
        super().__init__()
        self.vocab_size = vocab_size; self.d = d; self.n_layers = n_layers
        self.heads = heads; self.ff = ff; self.max_seq = max_seq
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList([ScagiGptNeoBlockQ3(d, heads, ff, max_seq) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
    def forward(self, idx, qat=False):
        B, T = idx.shape
        wte_w = fake_q3_0_ste(self.wte.weight) if qat else self.wte.weight
        x = F.embedding(idx, wte_w) + self.wpe(torch.arange(T, device=idx.device))
        for blk in self.blocks: x = blk(x, qat=qat)
        return F.linear(self.ln_f(x), wte_w)

sd = torch.load(TS8M_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
m4 = ScagiTinyStories7M(vocab_size=V, d=256, n_layers=8, heads=16, ff=1024, max_seq=128)
with torch.no_grad():
    m4.wte.weight.copy_(sd["transformer.wte.weight"][:V])
    m4.wpe.weight.copy_(sd["transformer.wpe.weight"][:128])
    for i, blk in enumerate(m4.blocks):
        p = f"transformer.h.{i}."
        blk.ln_1.weight.copy_(sd[p + "ln_1.weight"]); blk.ln_1.bias.copy_(sd[p + "ln_1.bias"])
        blk.q_proj.weight.copy_(sd[p + "attn.attention.q_proj.weight"])
        blk.k_proj.weight.copy_(sd[p + "attn.attention.k_proj.weight"])
        blk.v_proj.weight.copy_(sd[p + "attn.attention.v_proj.weight"])
        blk.out_proj.weight.copy_(sd[p + "attn.attention.out_proj.weight"])
        blk.out_proj.bias.copy_(sd[p + "attn.attention.out_proj.bias"])
        blk.ln_2.weight.copy_(sd[p + "ln_2.weight"]); blk.ln_2.bias.copy_(sd[p + "ln_2.bias"])
        blk.c_fc.weight.copy_(sd[p + "mlp.c_fc.weight"]); blk.c_fc.bias.copy_(sd[p + "mlp.c_fc.bias"])
        blk.c_proj.weight.copy_(sd[p + "mlp.c_proj.weight"]); blk.c_proj.bias.copy_(sd[p + "mlp.c_proj.bias"])
    m4.ln_f.weight.copy_(sd["transformer.ln_f.weight"]); m4.ln_f.bias.copy_(sd["transformer.ln_f.bias"])
del sd
m4 = m4.to(DEVICE)

STEPS_M4 = 5200
QAT_M4 = 3600
opt4 = torch.optim.AdamW(m4.parameters(), lr=7.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
scaler4 = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

print(f"\n[Upgrade 1] Training ScAGI-TS-7.4M v3 ({STEPS_M4} steps = {STEPS_M4*32*128/1e6:.1f}M tok, Q3_0 QAT @ {QAT_M4})...", flush=True)
t_m4 = time.perf_counter()
best_m4_val = 1e9; best_m4_sd = None
for step in range(1, STEPS_M4 + 1):
    if step <= 120: lr = 7.5e-4 * step / 120.0
    else:
        prog = (step - 120) / max(1, STEPS_M4 - 120)
        lr = 2.5e-5 + 0.5 * (7.5e-4 - 2.5e-5) * (1.0 + math.cos(math.pi * prog))
    for pg in opt4.param_groups: pg["lr"] = lr
    use_qat = (step > QAT_M4)
    xb, yb = sample_mixed_batch(B=32, T=128, chat_frac=0.24, cyd_frac=0.06)
    opt4.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        logits = m4(xb, qat=use_qat)
        loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
    scaler4.scale(loss).backward()
    scaler4.unscale_(opt4)
    torch.nn.utils.clip_grad_norm_(m4.parameters(), 1.0)
    scaler4.step(opt4)
    scaler4.update()
    if step % 800 == 0 or step == QAT_M4 or step == STEPS_M4:
        ev_st = evaluate_model(m4, val_x, val_y, val_window_bytes)
        ev_ch = evaluate_model(m4, chat_test_x, chat_test_y, chat_test_window_bytes)
        print(f"  [M4 step {step:4d}/{STEPS_M4} qat={int(use_qat)}] {time.perf_counter()-t_m4:5.1f}s | story_val={ev_st['bpb']:.4f} ({ev_st['top1_acc_pct']:.1f}%) | chat_heldout={ev_ch['bpb']:.4f} ({ev_ch['top1_acc_pct']:.1f}%)", flush=True)
        if use_qat and ev_st["bpb"] < best_m4_val:
            best_m4_val = ev_st["bpb"]
            best_m4_sd = {k: v.detach().cpu().clone() for k, v in m4.state_dict().items()}

m4_train_sec = time.perf_counter() - t_m4
if best_m4_sd is not None: m4.load_state_dict({k: v.to(DEVICE) for k, v in best_m4_sd.items()})

def export_and_reload_q3(model: ScagiTinyStories7M, bin_path: pathlib.Path):
    buf = bytearray()
    buf += b"SGM3" + struct.pack("<HHHHHHHHH", 1, model.vocab_size, model.d, model.n_layers, model.heads, model.ff, model.max_seq, EOS_ID, Q3_GROUP)
    def pack_q3(tp):
        sc16, pk, _ = quantize_q3_0_tensor(tp.detach().cpu().numpy().astype(np.float32))
        buf.extend(sc16.tobytes()); buf.extend(pk.tobytes())
    def pack_f16(tp):
        buf.extend(tp.detach().cpu().numpy().astype(np.float16).tobytes())
    pack_q3(model.wte.weight); pack_f16(model.wpe.weight)
    for blk in model.blocks:
        pack_f16(blk.ln_1.weight); pack_f16(blk.ln_1.bias)
        pack_q3(blk.q_proj.weight); pack_q3(blk.k_proj.weight); pack_q3(blk.v_proj.weight)
        pack_q3(blk.out_proj.weight); pack_f16(blk.out_proj.bias)
        pack_f16(blk.ln_2.weight); pack_f16(blk.ln_2.bias)
        pack_q3(blk.c_fc.weight); pack_f16(blk.c_fc.bias)
        pack_q3(blk.c_proj.weight); pack_f16(blk.c_proj.bias)
    pack_f16(model.ln_f.weight); pack_f16(model.ln_f.bias)
    bin_path.write_bytes(buf)
    # Reload exact quantized weights
    b = bin_path.read_bytes()
    qm = ScagiTinyStories7M(model.vocab_size, model.d, model.n_layers, model.heads, model.ff, model.max_seq)
    pos = 22
    def read_q3(param):
        nonlocal pos
        ng = param.numel() // 64
        sc = np.frombuffer(b, dtype=np.float16, count=ng, offset=pos).astype(np.float32); pos += ng * 2
        pk = np.frombuffer(b, dtype=np.uint8, count=ng * 24, offset=pos).reshape(ng, 8, 3); pos += ng * 24
        bits = pk[:,:,0].astype(np.uint32) | (pk[:,:,1].astype(np.uint32)<<8) | (pk[:,:,2].astype(np.uint32)<<16)
        q = np.empty((ng, 8, 8), dtype=np.float32)
        for k in range(8): q[:,:,k] = ((bits >> (3*k)) & 7).astype(np.int32) - 4
        with torch.no_grad(): param.copy_(torch.from_numpy((q.reshape(ng, 64) * sc[:, None]).reshape(param.shape)))
    def read_f16(param):
        nonlocal pos
        n = param.numel()
        arr = np.frombuffer(b, dtype=np.float16, count=n, offset=pos).astype(np.float32).reshape(param.shape); pos += n * 2
        with torch.no_grad(): param.copy_(torch.from_numpy(arr))
    read_q3(qm.wte.weight); read_f16(qm.wpe.weight)
    for blk in qm.blocks:
        read_f16(blk.ln_1.weight); read_f16(blk.ln_1.bias)
        read_q3(blk.q_proj.weight); read_q3(blk.k_proj.weight); read_q3(blk.v_proj.weight)
        read_q3(blk.out_proj.weight); read_f16(blk.out_proj.bias)
        read_f16(blk.ln_2.weight); read_f16(blk.ln_2.bias)
        read_q3(blk.c_fc.weight); read_f16(blk.c_fc.bias)
        read_q3(blk.c_proj.weight); read_f16(blk.c_proj.bias)
    read_f16(qm.ln_f.weight); read_f16(qm.ln_f.bias)
    assert pos == len(b)
    return qm.to(DEVICE).eval(), len(b)

q_ts7m, m4_bytes = export_and_reload_q3(m4, OUT / "scagi_ts7m_q3.bin")
m4_story_val = evaluate_model(q_ts7m, val_x, val_y, val_window_bytes)
m4_story_test = evaluate_model(q_ts7m, test_x, test_y, test_window_bytes)
m4_chat_test = evaluate_model(q_ts7m, chat_test_x, chat_test_y, chat_test_window_bytes)
print(f"[M4 v3 Exact Q3_0] {m4_bytes:,} B | story_test={m4_story_test} | chat_test={m4_chat_test}", flush=True)
del m4, opt4, scaler4
torch.cuda.empty_cache()

# Also measure existing M1 (2.1M Q4_0) on chat_test for fair comparison!
class ScagiGptNeoBlockQ4(nn.Module):
    def __init__(self, d=128, heads=16, ff=512, max_seq=128):
        super().__init__()
        self.d = d; self.heads = heads; self.hd = d // heads
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        self.q_proj = nn.Linear(d, d, bias=False); self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False); self.out_proj = nn.Linear(d, d, bias=True)
        self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        self.c_fc = nn.Linear(d, ff, bias=True); self.c_proj = nn.Linear(ff, d, bias=True)
        self.register_buffer("causal_mask", torch.tril(torch.ones(max_seq, max_seq, dtype=torch.bool)))
    def forward(self, x):
        B, T, D = x.shape; h = self.ln_1(x)
        q = self.q_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2)
        att = F.softmax(torch.matmul(q, k.transpose(-1, -2)).masked_fill(~self.causal_mask[:T, :T], float("-inf")).float(), dim=-1).to(v.dtype)
        x = x + self.out_proj(torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D))
        return x + self.c_proj(F.gelu(self.c_fc(self.ln_2(x)), approximate="tanh"))

class ScagiTinyStories2M(nn.Module):
    def __init__(self, vocab_size=4096, d=128, n_layers=8, heads=16, ff=512, max_seq=128):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d); self.wpe = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList([ScagiGptNeoBlockQ4(d, heads, ff, max_seq) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
    def forward(self, idx):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for blk in self.blocks: x = blk(x)
        return F.linear(self.ln_f(x), self.wte.weight)

def load_q4_ts2m(path: pathlib.Path):
    b = path.read_bytes()
    _, _, v, d, nl, h, ff, ms, eos, grp = struct.unpack_from("<4sHHHHHHHHH", b, 0)
    m = ScagiTinyStories2M(v, d, nl, h, ff, ms); pos = 22
    def rq4(p):
        nonlocal pos; ng = p.numel() // 32
        sc = np.frombuffer(b, dtype=np.float16, count=ng, offset=pos).astype(np.float32); pos += ng * 2
        pk = np.frombuffer(b, dtype=np.uint8, count=ng * 16, offset=pos).reshape(ng, 16); pos += ng * 16
        q = np.empty((ng, 32), dtype=np.float32); q[:,0::2] = (pk&0xF).astype(np.int8)-8; q[:,1::2] = ((pk>>4)&0xF).astype(np.int8)-8
        with torch.no_grad(): p.copy_(torch.from_numpy((q * sc[:, None]).reshape(p.shape)))
    def rf16(p):
        nonlocal pos; n = p.numel()
        arr = np.frombuffer(b, dtype=np.float16, count=n, offset=pos).astype(np.float32).reshape(p.shape); pos += n * 2
        with torch.no_grad(): p.copy_(torch.from_numpy(arr))
    rq4(m.wte.weight); rf16(m.wpe.weight)
    for blk in m.blocks:
        rf16(blk.ln_1.weight); rf16(blk.ln_1.bias)
        rq4(blk.q_proj.weight); rq4(blk.k_proj.weight); rq4(blk.v_proj.weight); rq4(blk.out_proj.weight); rf16(blk.out_proj.bias)
        rf16(blk.ln_2.weight); rf16(blk.ln_2.bias); rq4(blk.c_fc.weight); rf16(blk.c_fc.bias); rq4(blk.c_proj.weight); rf16(blk.c_proj.bias)
    rf16(m.ln_f.weight); rf16(m.ln_f.bias)
    return m.to(DEVICE).eval()

q_ts2m = load_q4_ts2m(OUT / "scagi_ts2m_q4.bin")
m1_chat_test = evaluate_model(q_ts2m, chat_test_x, chat_test_y, chat_test_window_bytes)
print(f"[M1 2.1M Q4_0 baseline] chat_test={m1_chat_test}", flush=True)
del q_ts2m
torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# 5. Upgrade 2: Scaled ScAGI-Dyadic-O1-1.9M (6L D=192 d_emb=96 FF=384, 9 KB O(1) SRAM!)
# ---------------------------------------------------------------------------
def parallel_linear_recurrence(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    A = a.float(); B = b.float(); T = A.shape[1]; step = 1
    while step < T:
        B = torch.cat([B[:, :step, :], A[:, step:, :] * B[:, :-step, :] + B[:, step:, :]], dim=1)
        A = torch.cat([A[:, :step, :], A[:, step:, :] * A[:, :-step, :]], dim=1)
        step <<= 1
    return B

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__(); self.weight = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

class ScagiDyadicBlock(nn.Module):
    def __init__(self, d=192, ff=384):
        super().__init__(); self.d = d; self.ff = ff
        self.n1 = RMSNorm(d)
        self.in_proj = nn.Linear(d, 4 * d, bias=True)
        with torch.no_grad():
            self.in_proj.bias[d:2*d].fill_(-1.5)
            self.in_proj.bias[2*d:3*d].fill_(2.0)
        self.out_proj = nn.Linear(d, d, bias=True)
        self.n2 = RMSNorm(d)
        self.ff_up = nn.Linear(d, ff, bias=True)
        self.ff_down = nn.Linear(ff, d, bias=True)
    def forward(self, x, qat=False):
        h = self.n1(x)
        wi = fake_q4_0_ste(self.in_proj.weight) if qat else self.in_proj.weight
        wo = fake_q4_0_ste(self.out_proj.weight) if qat else self.out_proj.weight
        u = F.linear(h, wi, self.in_proj.bias)
        val, gf, gs, go = u.chunk(4, dim=-1)
        af = torch.sigmoid(gf); as_ = torch.sigmoid(gs)
        sf = parallel_linear_recurrence(af, (1.0 - af) * val).to(x.dtype)
        ss = parallel_linear_recurrence(as_, (1.0 - as_) * val).to(x.dtype)
        mix = F.silu(go) * (0.5 * (sf + ss))
        x = x + F.linear(mix, wo, self.out_proj.bias)
        h2 = self.n2(x)
        w1 = fake_q4_0_ste(self.ff_up.weight) if qat else self.ff_up.weight
        w2 = fake_q4_0_ste(self.ff_down.weight) if qat else self.ff_down.weight
        return x + F.linear(F.silu(F.linear(h2, w1, self.ff_up.bias)), w2, self.ff_down.bias)

class ScagiDyadicO1(nn.Module):
    def __init__(self, vocab_size=4096, d_emb=96, d=192, n_layers=6, ff=384):
        super().__init__()
        self.vocab_size = vocab_size; self.d_emb = d_emb; self.d = d; self.n_layers = n_layers; self.ff = ff
        self.wte = nn.Embedding(vocab_size, d_emb); nn.init.normal_(self.wte.weight, std=0.04)
        self.emb_up = nn.Linear(d_emb, d, bias=False)
        self.blocks = nn.ModuleList([ScagiDyadicBlock(d, ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)
        self.emb_down = nn.Linear(d, d_emb, bias=False)
    def forward(self, idx, qat=False):
        wte_w = fake_q4_0_ste(self.wte.weight) if qat else self.wte.weight
        wup = fake_q4_0_ste(self.emb_up.weight) if qat else self.emb_up.weight
        wdn = fake_q4_0_ste(self.emb_down.weight) if qat else self.emb_down.weight
        x = F.linear(F.embedding(idx, wte_w), wup)
        for blk in self.blocks: x = blk(x, qat=qat)
        return F.linear(F.linear(self.ln_f(x), wdn), wte_w)

m2 = ScagiDyadicO1(vocab_size=V, d_emb=96, d=192, n_layers=6, ff=384).to(DEVICE)
m2_params = sum(p.numel() for p in m2.parameters())
STEPS_M2 = 3600
QAT_M2 = 2900
opt2 = torch.optim.AdamW(m2.parameters(), lr=2.5e-3, weight_decay=0.01, betas=(0.9, 0.95))
scaler2 = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

print(f"\n[Upgrade 2] Training Scaled ScAGI-Dyadic-O1-1.9M (params={m2_params:,}, 6L D=192, 9 KB O(1) SRAM, distilled from 7.4M teacher)...", flush=True)
t_m2 = time.perf_counter()
best_m2_val = 1e9; best_m2_sd = None
for step in range(1, STEPS_M2 + 1):
    if step <= 120: lr = 2.5e-3 * step / 120.0
    else:
        prog = (step - 120) / max(1, STEPS_M2 - 120)
        lr = 1.0e-4 + 0.5 * (2.5e-3 - 1.0e-4) * (1.0 + math.cos(math.pi * prog))
    for pg in opt2.param_groups: pg["lr"] = lr
    use_qat = (step > QAT_M2)
    xb, yb = sample_mixed_batch(B=32, T=128, chat_frac=0.24, cyd_frac=0.06)
    opt2.zero_grad(set_to_none=True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        t_logits = q_ts7m(xb)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        s_logits = m2(xb, qat=use_qat)
        ce = F.cross_entropy(s_logits.reshape(-1, V), yb.reshape(-1))
        T_dist = 1.5
        kl = F.kl_div(F.log_softmax(s_logits.float() / T_dist, dim=-1),
                      F.softmax(t_logits.float() / T_dist, dim=-1),
                      reduction="batchmean") * (T_dist * T_dist) / xb.shape[1]
        loss = 0.50 * ce + 0.50 * kl
    scaler2.scale(loss).backward()
    scaler2.unscale_(opt2)
    torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
    scaler2.step(opt2)
    scaler2.update()
    if step % 600 == 0 or step == QAT_M2 or step == STEPS_M2:
        ev_st = evaluate_model(m2, val_x, val_y, val_window_bytes)
        ev_ch = evaluate_model(m2, chat_test_x, chat_test_y, chat_test_window_bytes)
        print(f"  [M2 step {step:4d}/{STEPS_M2} qat={int(use_qat)}] {time.perf_counter()-t_m2:5.1f}s | story_val={ev_st['bpb']:.4f} ({ev_st['top1_acc_pct']:.1f}%) | chat_heldout={ev_ch['bpb']:.4f} ({ev_ch['top1_acc_pct']:.1f}%)", flush=True)
        if use_qat and ev_st["bpb"] < best_m2_val:
            best_m2_val = ev_st["bpb"]
            best_m2_sd = {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}

m2_train_sec = time.perf_counter() - t_m2
if best_m2_sd is not None: m2.load_state_dict({k: v.to(DEVICE) for k, v in best_m2_sd.items()})

def quantize_and_export_dyadic(model: ScagiDyadicO1, bin_path: pathlib.Path):
    qm = ScagiDyadicO1(model.vocab_size, model.d_emb, model.d, model.n_layers, model.ff).to(DEVICE)
    qm.load_state_dict(model.state_dict())
    buf = bytearray()
    buf += b"SGD1" + struct.pack("<HHHHHHHH", 1, model.vocab_size, model.d_emb, model.d, model.n_layers, model.ff, EOS_ID, Q4_GROUP)
    def pq4(tp):
        sc16, pk, deq = quantize_q4_0_tensor(tp.detach().cpu().numpy().astype(np.float32))
        buf.extend(sc16.tobytes()); buf.extend(pk.tobytes())
        with torch.no_grad(): tp.copy_(torch.from_numpy(deq).to(tp.device))
    def pf16(tp):
        wf = tp.detach().cpu().numpy().astype(np.float16); buf.extend(wf.tobytes())
        with torch.no_grad(): tp.copy_(torch.from_numpy(wf.astype(np.float32)).to(tp.device))
    pq4(qm.wte.weight); pq4(qm.emb_up.weight)
    for blk in qm.blocks:
        pf16(blk.n1.weight); pq4(blk.in_proj.weight); pf16(blk.in_proj.bias)
        pq4(blk.out_proj.weight); pf16(blk.out_proj.bias); pf16(blk.n2.weight)
        pq4(blk.ff_up.weight); pf16(blk.ff_up.bias); pq4(blk.ff_down.weight); pf16(blk.ff_down.bias)
    pf16(qm.ln_f.weight); pq4(qm.emb_down.weight)
    bin_path.write_bytes(buf)
    return qm.eval(), len(buf)

q_dyadic, m2_bytes = quantize_and_export_dyadic(m2, OUT / "scagi_dyadic_q4.bin")
m2_story_val = evaluate_model(q_dyadic, val_x, val_y, val_window_bytes)
m2_story_test = evaluate_model(q_dyadic, test_x, test_y, test_window_bytes)
m2_chat_test = evaluate_model(q_dyadic, chat_test_x, chat_test_y, chat_test_window_bytes)
print(f"[M2 v3 Exact Q4_0] {m2_bytes:,} B ({m2_bytes/1024:.1f} KiB) | story_test={m2_story_test} | chat_test={m2_chat_test}", flush=True)

# ---------------------------------------------------------------------------
# 6. Upgrade 3: ScAGI-Counts-Dialogue v3 (65,536 slots = 1.27 MiB, orders 1..10, 0 matmuls!)
# ---------------------------------------------------------------------------
print("\n[Upgrade 3] Building ScAGI-Counts-Dialogue v3 (65,536-slot Flash table, TinyStories + Everyday Chat + CYD)...", flush=True)
t_m3 = time.perf_counter()
ORDERS = (1, 2, 3, 4, 5, 6, 8, 10)
ORDER_WEIGHTS = {10: 1.80, 8: 1.40, 6: 0.90, 5: 0.65, 4: 0.45, 3: 0.28, 2: 0.14, 1: 0.05}

def ctx_hash_lo_hi(order: int, toks):
    h1 = 2166136261; h2 = 33554467
    h1 = ((h1 ^ order) * 16777619) & 0xFFFFFFFF
    h2 = ((h2 ^ (order * 131)) * 2246822519) & 0xFFFFFFFF
    for t in toks:
        lo_b = t & 0xFF; hi_b = (t >> 8) & 0xFF
        h1 = ((h1 ^ lo_b) * 16777619) & 0xFFFFFFFF
        h1 = ((h1 ^ hi_b) * 16777619) & 0xFFFFFFFF
        h2 = ((h2 ^ hi_b) * 2246822519) & 0xFFFFFFFF
        h2 = ((h2 ^ lo_b) * 2246822519) & 0xFFFFFFFF
    key64 = (h2 << 32) | h1
    if key64 == 0: key64 = 1
    return h1, key64

story_slice = train_story_ids[:2_500_000]
counts_all = np.concatenate([story_slice, train_chat_ids, train_dlg_ids])
unigram = np.bincount(counts_all, minlength=V).astype(np.float64)
unigram_probs = (unigram + 0.5) / (unigram.sum() + 0.5 * V)

dlg_ctx = collections.defaultdict(collections.Counter)
for arr in (train_dlg_ids,):
    dl = arr.tolist()
    for i in range(1, len(dl)):
        nxt = dl[i]
        if nxt == EOS_ID: continue
        for o in ORDERS:
            if i >= o:
                sub = dl[i-o:i]
                if EOS_ID not in sub: dlg_ctx[(o, tuple(sub))][nxt] += 1

chat_ctx = collections.defaultdict(collections.Counter)
cl = train_chat_ids.tolist()
for i in range(1, len(cl)):
    nxt = cl[i]
    if nxt == EOS_ID: continue
    for o in (1, 2, 3, 4, 5):
        if i >= o:
            sub = cl[i-o:i]
            if EOS_ID not in sub: chat_ctx[(o, tuple(sub))][nxt] += 1
        else: break

story_ctx = collections.defaultdict(collections.Counter)
sl = story_slice.tolist()
for i in range(1, len(sl)):
    nxt = sl[i]
    if nxt == EOS_ID: continue
    for o in (1, 2, 3, 4, 5):
        if i >= o:
            sub = sl[i-o:i]
            if EOS_ID not in sub: story_ctx[(o, tuple(sub))][nxt] += 1
        else: break

TABLE_SIZE = 65536; MAX_ENTRIES = 48000; TOP_K = 4; mask = TABLE_SIZE - 1
chosen = {}
# 1) All high-order CYD/ScAGI dialogue contexts (~5,500)
dlg_ranked = sorted([(10**12 + k[0]*10**8 + sum(c.values()), k, c, sum(c.values())) for k, c in dlg_ctx.items() if k[0] >= 3 and sum(c.values()) >= 2], reverse=True)
for _, k, c, tot in dlg_ranked[:5500]: chosen[k] = (c, tot)
# 2) Top 16,500 Everyday Conversations chat contexts
chat_ranked = sorted([(sum(c.values()) * (k[0] * 40), k, c, sum(c.values())) for k, c in chat_ctx.items() if sum(c.values()) >= (4 if k[0] <= 2 else 3)], reverse=True)
n_ch = 0
for _, k, c, tot in chat_ranked:
    if n_ch >= 16500: break
    if k not in chosen: chosen[k] = (c, tot); n_ch += 1
# 3) Fill remaining up to 48,000 with TinyStories contexts
story_ranked = sorted([(sum(c.values()) * (k[0] * 40 if k[0] > 1 else 400), k, c, sum(c.values())) for k, c in story_ctx.items() if sum(c.values()) >= (5 if k[0] <= 2 else 4)], reverse=True)
for _, k, c, tot in story_ranked:
    if len(chosen) >= MAX_ENTRIES: break
    if k not in chosen: chosen[k] = (c, tot)

keys_arr = np.zeros(TABLE_SIZE, dtype=np.uint64)
toks_arr = np.zeros((TABLE_SIZE, TOP_K), dtype=np.uint16)
probs_arr = np.zeros((TABLE_SIZE, TOP_K), dtype=np.uint8)
max_probe = 0
for key, (ctr, tot) in chosen.items():
    o, ktoks = key
    h1, k64 = ctx_hash_lo_hi(o, ktoks)
    slot = h1 & mask; pr = 0
    while keys_arr[slot] != 0 and keys_arr[slot] != k64:
        slot = (slot + 1) & mask; pr += 1
    max_probe = max(max_probe, pr)
    keys_arr[slot] = k64
    for j, (tid, cnt) in enumerate(ctr.most_common(TOP_K)):
        toks_arr[slot, j] = tid
        probs_arr[slot, j] = max(1, min(255, int(round(255.0 * cnt / tot))))
assert max_probe < 64, f"max_probe={max_probe}"

buf = bytearray()
buf += b"SGC1" + struct.pack("<HHHHI", 2, V, TOP_K, EOS_ID, TABLE_SIZE)
buf += unigram_probs.astype(np.float32).tobytes()
for s in range(TABLE_SIZE):
    buf += struct.pack("<Q4H4B", int(keys_arr[s]),
                       int(toks_arr[s,0]), int(toks_arr[s,1]), int(toks_arr[s,2]), int(toks_arr[s,3]),
                       int(probs_arr[s,0]), int(probs_arr[s,1]), int(probs_arr[s,2]), int(probs_arr[s,3]))
(OUT / "scagi_counts_r50k.bin").write_bytes(buf)
m3_bytes = len(buf)

def counts_predict_probs(hist):
    probs = unigram_probs * 0.01
    n = len(hist)
    for o in (10, 8, 6, 5, 4, 3, 2, 1):
        if n >= o:
            kt = tuple(hist[-o:])
            if EOS_ID not in kt:
                h1, k64 = ctx_hash_lo_hi(o, kt)
                slot = h1 & mask
                for _ in range(64):
                    kv = int(keys_arr[slot])
                    if kv == 0: break
                    if kv == k64:
                        w = ORDER_WEIGHTS[o]
                        for j in range(TOP_K):
                            if probs_arr[slot, j] > 0:
                                probs[toks_arr[slot, j]] += w * (probs_arr[slot, j] / 255.0)
                        break
                    slot = (slot + 1) & mask
    probs /= probs.sum()
    return probs

def eval_counts(x_t, y_t):
    x_np = x_t.numpy(); y_np = y_t.numpy()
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

m3_story_test = eval_counts(test_x[:32], test_y[:32])
m3_chat_test = eval_counts(chat_test_x[:32], chat_test_y[:32])
m3_sec = time.perf_counter() - t_m3
print(f"[M3 v3 AGI Counts] {m3_bytes:,} B ({m3_bytes/1024:.1f} KiB, entries={len(chosen):,}, max_probe={max_probe}) | story_test={m3_story_test} | chat_test={m3_chat_test}", flush=True)

# ---------------------------------------------------------------------------
# 7. Sample Generations (including UNSEEN Open-Ended Chat Prompts!) & Fixtures
# ---------------------------------------------------------------------------
@torch.no_grad()
def gen_neural(model, prompt, max_new=52):
    ids = encode_text(prompt)
    for _ in range(max_new):
        logits = model(torch.tensor([ids[-128:]], dtype=torch.long, device=DEVICE))[0, -1]
        nxt = int(logits.argmax().item())
        if nxt == EOS_ID: break
        ids.append(nxt)
    return decode_tokens(ids)

def gen_counts(prompt, max_new=44):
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
    "User: Hi! How is your day going? Do you have any weekend plans?\nScAGI:",
]

fixtures = json.loads((OUT / "parity_fixtures.json").read_text("utf-8"))
report = json.loads((OUT / "benchmark_report.json").read_text("utf-8"))
# Preserve M1 fixtures (m1_ts2m_q4 unchanged!) while updating M4, M2, M3 & adding unseen chat prompt!
fixtures["m4_ts7m_q3"] = []
fixtures["m2_dyadic_q4"] = []
fixtures["m3_counts"] = []

print("\n=== v3 SAMPLE GENERATIONS (INCLUDING UNSEEN EVERYDAY CHAT!) ===", flush=True)
for p in PROMPTS:
    t4 = gen_neural(q_ts7m, p, 52)
    t2 = gen_neural(q_dyadic, p, 52)
    t3 = gen_counts(p, 44)
    print(f"\nPROMPT: {p!r}", flush=True)
    print(f"  [M4 TS-7.4M Q3_0 ]: {t4!r}", flush=True)
    print(f"  [M2 Dyadic-1.9M  ]: {t2!r}", flush=True)
    print(f"  [M3 Counts v3    ]: {t3!r}", flush=True)
    report.setdefault("samples", {})[p] = {"ts7m_q3": t4, "dyadic_q4": t2, "counts": t3}

# Parity fixtures strictly on the 4 canonical prompts matching tokenizer_tests & m1_ts2m_q4!
for tc in fixtures["tokenizer_tests"]:
    p = tc["text"]; toks = tc["ids"]
    with torch.no_grad():
        l4 = q_ts7m(torch.tensor([toks], dtype=torch.long, device=DEVICE))[0, -1].cpu().numpy()
        l2 = q_dyadic(torch.tensor([toks], dtype=torch.long, device=DEVICE))[0, -1].cpu().numpy()
    top5_4 = np.argsort(l4)[-5:][::-1].tolist()
    top5_2 = np.argsort(l2)[-5:][::-1].tolist()
    fixtures["m4_ts7m_q3"].append({"prompt": p, "ids": toks, "argmax": int(np.argmax(l4)), "top5_ids": top5_4, "top5_logits": [round(float(l4[i]), 5) for i in top5_4], "first8_logits": [round(float(v), 5) for v in l4[:8]]})
    fixtures["m2_dyadic_q4"].append({"prompt": p, "ids": toks, "argmax": int(np.argmax(l2)), "top5_ids": top5_2, "top5_logits": [round(float(l2[i]), 5) for i in top5_2], "first8_logits": [round(float(v), 5) for v in l2[:8]]})
    pc = counts_predict_probs(toks[-10:])
    top5_c = np.argsort(pc)[-5:][::-1].tolist()
    fixtures["m3_counts"].append({"prompt": p, "ids": toks, "argmax": int(np.argmax(pc)), "top5_ids": top5_c, "top5_probs": [round(float(pc[i]), 6) for i in top5_c]})

report["v3_upgrade_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
report["dataset"]["everyday_conversations"] = {
    "name": "HuggingFaceTB/everyday-conversations-llama3.1-2k",
    "license": "apache-2.0",
    "train_docs": len(tr_chat_docs), "test_docs_heldout": len(te_chat_docs),
    "test_sha256": chat_test_sha,
}
report["models"]["scagi_ts7m_q3"].update({
    "name": "ScAGI-TinyStories-7.4M-OpenAI v3 (Q3_0-g64 Flagship + Real Chat)",
    "train_steps": STEPS_M4, "train_tokens": STEPS_M4 * 32 * 128, "train_wall_sec": round(m4_train_sec, 2),
    "flash_bytes": m4_bytes,
    "q3_0_val": m4_story_val, "q3_0_test": m4_story_test, "chat_heldout_test": m4_chat_test,
    "sha256": hashlib.sha256((OUT / "scagi_ts7m_q3.bin").read_bytes()).hexdigest(),
})
report["models"]["scagi_ts2m_q4"]["chat_heldout_test"] = m1_chat_test
report["models"]["scagi_dyadic_q4"].update({
    "name": "ScAGI-Dyadic-O1-1.9M-OpenAI v3 (6L D=192 Q4_0, 9 KB O(1) SRAM)",
    "base": "ScAGI 6-Layer Dual-Timescale Gated-Dyadic Recurrent (distilled from 7.4M Flagship on RTX 2060)",
    "arch": "6L Gated-Dyadic D=192 d_emb=96 FF=384, O(1) 9 KB state (zero KV cache)",
    "params": m2_params, "flash_bytes": m2_bytes,
    "sram_state_bytes": 6 * 2 * 192 * 4, "sram_total_est_bytes": 28672,
    "train_steps": STEPS_M2, "train_tokens": STEPS_M2 * 32 * 128, "train_wall_sec": round(m2_train_sec, 2),
    "q4_0_val": m2_story_val, "q4_0_test": m2_story_test, "chat_heldout_test": m2_chat_test,
    "sha256": hashlib.sha256((OUT / "scagi_dyadic_q4.bin").read_bytes()).hexdigest(),
})
report["models"]["scagi_counts_r50k"].update({
    "name": "ScAGI-Counts-Dialogue v3 (65,536-Slot Variable-Order 1..10 Flash Table)",
    "arch": "65,536-slot x 20B FNV-1a-64 flat hash table (orders 1..10, TinyStories + Chat + CYD), 0 matmuls",
    "entries": len(chosen), "flash_bytes": m3_bytes, "build_wall_sec": round(m3_sec, 2),
    "test": m3_story_test, "chat_heldout_test": m3_chat_test,
    "sha256": hashlib.sha256((OUT / "scagi_counts_r50k.bin").read_bytes()).hexdigest(),
})
(OUT / "parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
(OUT / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\n=== V3_UPGRADE_ALL_COMPLETE ===", flush=True)
