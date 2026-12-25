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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(20261225)
np.random.seed(20261225)
random.seed(20261225)
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print(f"=== Model 5 (Hardware-Aware Real-Time Champion): ScAGI-Turbo-O1-473K (265 KiB Flash, 3 KB O(1) DRAM) on {DEVICE} ===", flush=True)

# 1. Load exact lossless OpenAI r50k_base V=4096 tokenizer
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
            if mid is not None and mid < best_mid: best_mid = mid; best_i = k
        if best_i < 0: break
        ids[best_i:best_i+2] = [best_mid]
    res = tuple(ids); _WC[chunk] = res; return res

def encode_text(text: str):
    toks = []
    for ch in pretokenize_bytes(text.encode("utf-8")): toks.extend(encode_chunk(ch))
    return toks

def decode_tokens(ids):
    return b"".join(ID_TO_BYTES[i] for i in ids if 0 <= i < V and i != EOS_ID).decode("utf-8", errors="replace")

# 2. Load exact frozen splits (TinyStories + Everyday Conversations)
cache_dir = DATA / "tok_cache"
train_story_ids = np.load(cache_dir / "train_story.npy")
train_dlg_ids = np.load(cache_dir / "train_dlg.npy")
val_ids = np.load(cache_dir / "val.npy")
test_ids = np.load(cache_dir / "test.npy")

ev_dir = DATA / "everyday"
def fmt_chat(msgs):
    out = []
    for m in msgs:
        r = m.get("role", ""); c = (m.get("content") or "").strip()
        if not c: continue
        if r == "user": out.append(f"User: {c}")
        elif r == "assistant": out.append(f"ScAGI: {c}")
    return "\n".join(out)

tr_chat_docs = [fmt_chat(m) for m in json.loads((ev_dir / "train_chat.json").read_text("utf-8"))]
te_chat_docs = [fmt_chat(m) for m in json.loads((ev_dir / "test_chat.json").read_text("utf-8"))]
tr_chat_docs = [d for d in tr_chat_docs if len(d) >= 40]
te_chat_docs = [d for d in te_chat_docs if len(d) >= 40]
te_hashes = {hashlib.sha256(d.encode("utf-8")).hexdigest() for d in te_chat_docs}
tr_chat_docs = [d for d in tr_chat_docs if hashlib.sha256(d.encode("utf-8")).hexdigest() not in te_hashes]
def enc_docs(docs):
    a = []
    for d in docs: a.extend(encode_text(d)); a.append(EOS_ID)
    return np.array(a, dtype=np.int32)
train_chat_ids = enc_docs(tr_chat_docs)
test_chat_ids = enc_docs(te_chat_docs)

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

# 3. Reload v3 7.4M Q3_0 Teacher for high-signal distillation!
class ScagiGptNeoBlock(nn.Module):
    def __init__(self, d, heads, ff, max_seq):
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

class ScagiGptNeo(nn.Module):
    def __init__(self, v, d, nl, h, ff, ms):
        super().__init__()
        self.wte = nn.Embedding(v, d); self.wpe = nn.Embedding(ms, d)
        self.blocks = nn.ModuleList([ScagiGptNeoBlock(d, h, ff, ms) for _ in range(nl)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
    def forward(self, idx):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for blk in self.blocks: x = blk(x)
        return F.linear(self.ln_f(x), self.wte.weight)

def load_q3_teacher(path: pathlib.Path):
    b = path.read_bytes()
    _, _, v, d, nl, h, ff, ms, eos, grp = struct.unpack_from("<4sHHHHHHHHH", b, 0)
    m = ScagiGptNeo(v, d, nl, h, ff, ms); pos = 22
    def rq3(p):
        nonlocal pos; ng = p.numel() // 64
        sc = np.frombuffer(b, dtype=np.float16, count=ng, offset=pos).astype(np.float32); pos += ng * 2
        pk = np.frombuffer(b, dtype=np.uint8, count=ng * 24, offset=pos).reshape(ng, 8, 3); pos += ng * 24
        bits = pk[:,:,0].astype(np.uint32) | (pk[:,:,1].astype(np.uint32)<<8) | (pk[:,:,2].astype(np.uint32)<<16)
        q = np.empty((ng, 8, 8), dtype=np.float32)
        for k in range(8): q[:,:,k] = ((bits >> (3*k)) & 7).astype(np.int32) - 4
        with torch.no_grad(): p.copy_(torch.from_numpy((q.reshape(ng, 64) * sc[:, None]).reshape(p.shape)))
    def rf16(p):
        nonlocal pos; n = p.numel()
        arr = np.frombuffer(b, dtype=np.float16, count=n, offset=pos).astype(np.float32).reshape(p.shape); pos += n * 2
        with torch.no_grad(): p.copy_(torch.from_numpy(arr))
    rq3(m.wte.weight); rf16(m.wpe.weight)
    for blk in m.blocks:
        rf16(blk.ln_1.weight); rf16(blk.ln_1.bias)
        rq3(blk.q_proj.weight); rq3(blk.k_proj.weight); rq3(blk.v_proj.weight); rq3(blk.out_proj.weight); rf16(blk.out_proj.bias)
        rf16(blk.ln_2.weight); rf16(blk.ln_2.bias); rq3(blk.c_fc.weight); rf16(blk.c_fc.bias); rq3(blk.c_proj.weight); rf16(blk.c_proj.bias)
    rf16(m.ln_f.weight); rf16(m.ln_f.bias)
    return m.to(DEVICE).eval()

teacher = load_q3_teacher(OUT / "scagi_ts7m_q3.bin")

# 4. Hardware-Optimized ScAGI-Turbo-O1-473K (4L D=96 d_emb=32 FF=192 -> 265.3 KiB Flash, 3.0 KiB O(1) DRAM!)
Q4_GROUP = 32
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
    orig_shape = w.shape; g = w.reshape(-1, Q4_GROUP)
    scale = (g.abs().amax(dim=1, keepdim=True) / 7.0).clamp(min=1e-7)
    w_q = (torch.clamp(torch.round(g / scale), -7.0, 7.0) * scale).reshape(orig_shape)
    return w + (w_q - w).detach()

def parallel_lin(a, b):
    A = a.float(); B = b.float(); T = A.shape[1]; step = 1
    while step < T:
        B = torch.cat([B[:, :step, :], A[:, step:, :] * B[:, :-step, :] + B[:, step:, :]], dim=1)
        A = torch.cat([A[:, :step, :], A[:, step:, :] * A[:, :-step, :]], dim=1)
        step <<= 1
    return B

class RMSNorm(nn.Module):
    def __init__(self, d): super().__init__(); self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x): return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.weight

class ScagiDyadicBlock(nn.Module):
    def __init__(self, d=96, ff=192):
        super().__init__(); self.d = d; self.ff = ff
        self.n1 = RMSNorm(d); self.in_proj = nn.Linear(d, 4*d, bias=True)
        with torch.no_grad():
            self.in_proj.bias[d:2*d].fill_(-1.5); self.in_proj.bias[2*d:3*d].fill_(2.0)
        self.out_proj = nn.Linear(d, d, bias=True); self.n2 = RMSNorm(d)
        self.ff_up = nn.Linear(d, ff, bias=True); self.ff_down = nn.Linear(ff, d, bias=True)
    def forward(self, x, qat=False):
        h = self.n1(x)
        wi = fake_q4_0_ste(self.in_proj.weight) if qat else self.in_proj.weight
        wo = fake_q4_0_ste(self.out_proj.weight) if qat else self.out_proj.weight
        u = F.linear(h, wi, self.in_proj.bias); val, gf, gs, go = u.chunk(4, dim=-1)
        af = torch.sigmoid(gf); as_ = torch.sigmoid(gs)
        sf = parallel_lin(af, (1.0 - af) * val).to(x.dtype)
        ss = parallel_lin(as_, (1.0 - as_) * val).to(x.dtype)
        x = x + F.linear(F.silu(go) * (0.5 * (sf + ss)), wo, self.out_proj.bias)
        h2 = self.n2(x)
        w1 = fake_q4_0_ste(self.ff_up.weight) if qat else self.ff_up.weight
        w2 = fake_q4_0_ste(self.ff_down.weight) if qat else self.ff_down.weight
        return x + F.linear(F.silu(F.linear(h2, w1, self.ff_up.bias)), w2, self.ff_down.bias)

class ScagiDyadicO1(nn.Module):
    def __init__(self, vocab_size=4096, d_emb=32, d=96, n_layers=4, ff=192):
        super().__init__()
        self.vocab_size = vocab_size; self.d_emb = d_emb; self.d = d; self.n_layers = n_layers; self.ff = ff
        self.wte = nn.Embedding(vocab_size, d_emb); nn.init.normal_(self.wte.weight, std=0.05)
        self.emb_up = nn.Linear(d_emb, d, bias=False)
        self.blocks = nn.ModuleList([ScagiDyadicBlock(d, ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d); self.emb_down = nn.Linear(d, d_emb, bias=False)
    def forward(self, idx, qat=False):
        wte_w = fake_q4_0_ste(self.wte.weight) if qat else self.wte.weight
        wup = fake_q4_0_ste(self.emb_up.weight) if qat else self.emb_up.weight
        wdn = fake_q4_0_ste(self.emb_down.weight) if qat else self.emb_down.weight
        x = F.linear(F.embedding(idx, wte_w), wup)
        for blk in self.blocks: x = blk(x, qat=qat)
        return F.linear(F.linear(self.ln_f(x), wdn), wte_w)

@torch.no_grad()
def evaluate_model(model, x_all, y_all, n_bytes):
    model.eval(); tot_nll = 0.0; tot_ok = 0; tot_toks = 0
    for i in range(0, len(x_all), 32):
        xb = x_all[i:i+32].to(DEVICE); yb = y_all[i:i+32].to(DEVICE)
        logits = model(xb)
        tot_nll += float(F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1), reduction="sum").item())
        tot_ok += int((logits.argmax(dim=-1) == yb).sum().item())
        tot_toks += yb.numel()
    model.train()
    nll_tok = tot_nll / tot_toks
    return {"tok_nll": round(nll_tok, 4), "tok_ppl": round(math.exp(min(nll_tok, 20.0)), 3),
            "bpb": round((tot_nll / n_bytes) / math.log(2.0), 4), "top1_acc_pct": round(100.0 * tot_ok / tot_toks, 2),
            "eval_tokens": tot_toks, "eval_bytes": n_bytes}

def sample_mixed_batch(B=32, T=128, chat_frac=0.22, cyd_frac=0.08):
    n_ch = int(round(B * chat_frac)); n_cy = int(round(B * cyd_frac)); n_st = B - n_ch - n_cy
    idx = np.arange(T + 1)[None, :]
    seqs = np.concatenate([
        train_story_ids[np.random.randint(0, len(train_story_ids) - T - 1, size=n_st)[:, None] + idx],
        train_chat_ids[np.random.randint(0, len(train_chat_ids) - T - 1, size=n_ch)[:, None] + idx],
        train_dlg_ids[np.random.randint(0, len(train_dlg_ids) - T - 1, size=n_cy)[:, None] + idx],
    ], axis=0)
    t = torch.from_numpy(seqs.astype(np.int64)).to(DEVICE, non_blocking=True)
    return t[:, :-1], t[:, 1:]

model = ScagiDyadicO1(vocab_size=V, d_emb=32, d=96, n_layers=4, ff=192).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
STEPS = 4200; QAT_START = 3400
opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=0.01, betas=(0.9, 0.95))
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

print(f"Training ScAGI-Turbo-O1-473K (params={n_params:,}, 4L D=96 d_emb=32 FF=192, 3.0 KiB O(1) DRAM, {STEPS} steps)...", flush=True)
t0 = time.perf_counter(); best_val = 1e9; best_sd = None
for step in range(1, STEPS + 1):
    if step <= 120: lr = 3.5e-3 * step / 120.0
    else:
        prog = (step - 120) / max(1, STEPS - 120)
        lr = 1.5e-4 + 0.5 * (3.5e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
    for pg in opt.param_groups: pg["lr"] = lr
    use_qat = (step > QAT_START)
    xb, yb = sample_mixed_batch(B=32, T=128)
    opt.zero_grad(set_to_none=True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        t_logits = teacher(xb)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        s_logits = model(xb, qat=use_qat)
        ce = F.cross_entropy(s_logits.reshape(-1, V), yb.reshape(-1))
        T_dist = 1.5
        kl = F.kl_div(F.log_softmax(s_logits.float() / T_dist, dim=-1),
                      F.softmax(t_logits.float() / T_dist, dim=-1),
                      reduction="batchmean") * (T_dist * T_dist) / xb.shape[1]
        loss = 0.45 * ce + 0.55 * kl
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    if step % 700 == 0 or step == QAT_START or step == STEPS:
        ev_st = evaluate_model(model, val_x, val_y, val_window_bytes)
        ev_ch = evaluate_model(model, chat_test_x, chat_test_y, chat_test_window_bytes)
        print(f"  [Turbo step {step:4d}/{STEPS} qat={int(use_qat)}] {time.perf_counter()-t0:5.1f}s | story_val={ev_st['bpb']:.4f} ({ev_st['top1_acc_pct']:.1f}%) | chat_heldout={ev_ch['bpb']:.4f} ({ev_ch['top1_acc_pct']:.1f}%)", flush=True)
        if use_qat and ev_st["bpb"] < best_val:
            best_val = ev_st["bpb"]
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

train_sec = time.perf_counter() - t0
if best_sd is not None: model.load_state_dict({k: v.to(DEVICE) for k, v in best_sd.items()})

# Export exact SGD1 Q4_0 binary
bin_path = OUT / "scagi_turbo_o1_q4.bin"
qm = ScagiDyadicO1(V, 32, 96, 4, 192).to(DEVICE)
qm.load_state_dict(model.state_dict())
buf = bytearray()
buf += b"SGD1" + struct.pack("<HHHHHHHH", 1, V, 32, 96, 4, 192, EOS_ID, Q4_GROUP)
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
m5_bytes = len(buf)
qm.eval()
st_val = evaluate_model(qm, val_x, val_y, val_window_bytes)
st_test = evaluate_model(qm, test_x, test_y, test_window_bytes)
ch_test = evaluate_model(qm, chat_test_x, chat_test_y, chat_test_window_bytes)
print(f"\n[M5 ScAGI-Turbo-O1-473K Q4_0] {m5_bytes:,} B ({m5_bytes/1024:.1f} KiB) | story_test={st_test} | chat_test={ch_test}", flush=True)

@torch.no_grad()
def gen_m5(prompt, max_new=48):
    ids = encode_text(prompt)
    for _ in range(max_new):
        nxt = int(qm(torch.tensor([ids[-128:]], dtype=torch.long, device=DEVICE))[0, -1].argmax().item())
        if nxt == EOS_ID: break
        ids.append(nxt)
    return decode_tokens(ids)

fixtures = json.loads((OUT / "parity_fixtures.json").read_text("utf-8"))
report = json.loads((OUT / "benchmark_report.json").read_text("utf-8"))
fixtures["m5_turbo_o1_q4"] = []
for tc in fixtures["tokenizer_tests"]:
    p = tc["text"]; toks = tc["ids"]
    out_txt = gen_m5(p, 48)
    print(f"  PROMPT: {p!r}\n    -> {out_txt!r}", flush=True)
    report.setdefault("samples", {}).setdefault(p, {})["turbo_o1_q4"] = out_txt
    with torch.no_grad():
        l5 = qm(torch.tensor([toks], dtype=torch.long, device=DEVICE))[0, -1].cpu().numpy()
    top5 = np.argsort(l5)[-5:][::-1].tolist()
    fixtures["m5_turbo_o1_q4"].append({
        "prompt": p, "ids": toks, "argmax": int(np.argmax(l5)),
        "top5_ids": top5, "top5_logits": [round(float(l5[i]), 5) for i in top5],
        "first8_logits": [round(float(v), 5) for v in l5[:8]],
    })

report["models"]["scagi_turbo_o1_q4"] = {
    "name": "ScAGI-Turbo-O1-473K (ESP32 Hardware Speed Champion, Q4_0)",
    "base": "Hardware-native 4L Dual-Timescale Gated-Dyadic (distilled from 7.4M v3 on RTX 2060 for 80 MHz QIO Flash + Wi-Fi-ON DRAM)",
    "arch": "4L Gated-Dyadic D=96 d_emb=32 FF=192, O(1) 3.0 KiB DRAM state (zero KV cache)",
    "params": n_params, "flash_bytes": m5_bytes,
    "sram_state_bytes": 4 * 2 * 96 * 4, "sram_total_est_bytes": 15360,
    "train_steps": STEPS, "train_tokens": STEPS * 32 * 128, "train_wall_sec": round(train_sec, 2),
    "q4_0_val": st_val, "q4_0_test": st_test, "chat_heldout_test": ch_test,
    "sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
}
(OUT / "parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
(OUT / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("=== M5_TURBO_O1_COMPLETE ===", flush=True)
