import hashlib
import json
import math
import pathlib
import random
import struct
import time
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(r"C:\Users\Home\.gemini\antigravity\scratch\scagi-esp32-v3")
DATA = ROOT / "data"
OUT = ROOT / "artifacts"
TS8M_DIR = DATA / "ts8m"
TS8M_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(20261225)
np.random.seed(20261225)
random.seed(20261225)
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print(f"=== Flagship Model 4: ScAGI-TinyStories-7.4M-OpenAI (Q3_0-g64, 2.95 MiB Flash) on {DEVICE} ===", flush=True)

# 1. Download roneneldan/TinyStories-8M if not cached
for fname in ("config.json", "pytorch_model.bin"):
    dest = TS8M_DIR / fname
    if not dest.exists() or dest.stat().st_size < 100:
        url = f"https://huggingface.co/roneneldan/TinyStories-8M/resolve/main/{fname}"
        print(f"Downloading {url}...", flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f"  Saved {dest.name}: {dest.stat().st_size:,} bytes", flush=True)

# 2. Load exact OpenAI r50k_base V=4096 tokenizer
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

# 3. Load frozen splits (EXACT SAME val & test as Models 1, 2, 3!)
cache_dir = DATA / "tok_cache"
train_story_ids = np.load(cache_dir / "train_story.npy")
train_dlg_ids = np.load(cache_dir / "train_dlg.npy")
val_ids = np.load(cache_dir / "val.npy")
test_ids = np.load(cache_dir / "test.npy")

def make_eval_windows(tok_arr, seq_len=128, n_win=128):
    stride = max(1, (len(tok_arr) - seq_len - 1) // n_win)
    xs, ys = [], []
    for i in range(n_win):
        s = i * stride
        xs.append(tok_arr[s:s+seq_len]); ys.append(tok_arr[s+1:s+seq_len+1])
    return torch.tensor(np.array(xs), dtype=torch.long), torch.tensor(np.array(ys), dtype=torch.long)

val_x, val_y = make_eval_windows(val_ids, 128, 128)
test_x, test_y = make_eval_windows(test_ids, 128, 128)
val_window_bytes = sum(len(ID_TO_BYTES[int(t)]) for t in val_y.reshape(-1))
test_window_bytes = sum(len(ID_TO_BYTES[int(t)]) for t in test_y.reshape(-1))

# 4. Exact Q3_0 Group-64 Quantization: q in [-4..+3], u = q+4 in [0..7], 8 weights -> 3 bytes, 26 B / 64 wts
# Zero clipping on both signs: scale = max(max(0, max_g)/3.0, max(0, -min_g)/4.0)
# Rattle int16 overflow safety: 64 * 4 * 127 = 32,512 < 32,767!
Q3_GROUP = 64

def quantize_q3_0_tensor(w: np.ndarray):
    w = np.asarray(w, dtype=np.float32)
    flat = w.reshape(-1)
    assert flat.size % Q3_GROUP == 0
    g = flat.reshape(-1, Q3_GROUP)
    pos_max = np.maximum(0.0, np.max(g, axis=1))
    neg_max = np.maximum(0.0, -np.min(g, axis=1))
    scale_f16 = np.maximum(pos_max / 3.0, neg_max / 4.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    inv = np.where(scale_f32 > 0, 1.0 / scale_f32, 0.0)[:, None]
    q = np.clip(np.round(g * inv), -4, 3).astype(np.int8)
    u = (q + 4).astype(np.uint32).reshape(-1, 8, 8) # (ng, 8 chunks of 8 weights)
    bits = (
        u[:, :, 0]
        | (u[:, :, 1] << 3)
        | (u[:, :, 2] << 6)
        | (u[:, :, 3] << 9)
        | (u[:, :, 4] << 12)
        | (u[:, :, 5] << 15)
        | (u[:, :, 6] << 18)
        | (u[:, :, 7] << 21)
    ) # (ng, 8) uint32, 24 bits each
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

# 5. Model Definition (GPT-Neo 8L D=256 H=16 FF=1024, exact TinyStories-8M architecture)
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
        for blk in self.blocks:
            x = blk(x, qat=qat)
        return F.linear(self.ln_f(x), wte_w)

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

# Load pretrained roneneldan/TinyStories-8M weights cleanly
sd = torch.load(TS8M_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
model = ScagiTinyStories7M(vocab_size=V, d=256, n_layers=8, heads=16, ff=1024, max_seq=128)
with torch.no_grad():
    model.wte.weight.copy_(sd["transformer.wte.weight"][:V])
    model.wpe.weight.copy_(sd["transformer.wpe.weight"][:128])
    for i, blk in enumerate(model.blocks):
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
    model.ln_f.weight.copy_(sd["transformer.ln_f.weight"]); model.ln_f.bias.copy_(sd["transformer.ln_f.bias"])
del sd
model = model.to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
z_test = evaluate_model(model, test_x, test_y, test_window_bytes)
print(f"Loaded TinyStories-8M -> pruned V=4096 params={n_params:,} (28.4x Lukas 260K) | zero-shot test={z_test}", flush=True)

def sample_train_batch(story_arr, dlg_arr, B=32, T=128, dlg_frac=0.12):
    n_dlg = int(round(B * dlg_frac)); n_st = B - n_dlg
    s_st = np.random.randint(0, len(story_arr) - T - 1, size=n_st)
    s_dl = np.random.randint(0, len(dlg_arr) - T - 1, size=n_dlg)
    idx = np.arange(T + 1)[None, :]
    seqs = np.concatenate([story_arr[s_st[:, None] + idx], dlg_arr[s_dl[:, None] + idx]], axis=0)
    t = torch.from_numpy(seqs.astype(np.int64)).to(DEVICE, non_blocking=True)
    return t[:, :-1], t[:, 1:]

# 6. Fine-tune + Q3_0-g64 QAT on RTX 2060 (2,600 steps = 10.65M tokens)
STEPS = 2600
QAT_START = 1800  # 800 dedicated Q3_0 STE QAT steps so 3-bit quantization loss is tiny!
opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.01, betas=(0.9, 0.95))
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

t_train = time.perf_counter()
best_qat_val = 1e9; best_qat_sd = None
for step in range(1, STEPS + 1):
    if step <= 100:
        lr = 8e-4 * step / 100.0
    else:
        prog = (step - 100) / max(1, STEPS - 100)
        lr = 4e-5 + 0.5 * (8e-4 - 4e-5) * (1.0 + math.cos(math.pi * prog))
    for pg in opt.param_groups: pg["lr"] = lr
    use_qat = (step > QAT_START)
    xb, yb = sample_train_batch(train_story_ids, train_dlg_ids, B=32, T=128, dlg_frac=0.12)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        logits = model(xb, qat=use_qat)
        loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()

    if step % 400 == 0 or step == QAT_START or step == STEPS:
        ev = evaluate_model(model, val_x, val_y, val_window_bytes)
        print(f"  [M4 step {step:4d}/{STEPS} qat={int(use_qat)}] {time.perf_counter()-t_train:5.1f}s | loss={loss.item():.4f} | val_bpb={ev['bpb']:.4f} val_ppl={ev['tok_ppl']:.3f} acc={ev['top1_acc_pct']:.2f}%", flush=True)
        if use_qat and ev["bpb"] < best_qat_val:
            best_qat_val = ev["bpb"]
            best_qat_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

train_sec = time.perf_counter() - t_train
if best_qat_sd is not None:
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_qat_sd.items()})
fp32_val = evaluate_model(model, val_x, val_y, val_window_bytes)
fp32_test = evaluate_model(model, test_x, test_y, test_window_bytes)
print(f"[M4 FP32 post-QAT] val={fp32_val} | test={fp32_test}", flush=True)

# 7. Export Exact SGM3 (Q3_0 group-64) ESP32 Flash Binary & Reload-Verify!
def export_q3_0(model: ScagiTinyStories7M, bin_path: pathlib.Path):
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
    print(f"Exported {bin_path.name}: {len(buf):,} bytes ({len(buf)/1024:.1f} KiB / {len(buf)/(1024*1024):.3f} MiB)", flush=True)
    return len(buf)

def load_q3_0(bin_path: pathlib.Path):
    b = bin_path.read_bytes()
    magic, ver, v, d, nl, h, ff, ms, eos, grp = struct.unpack_from("<4sHHHHHHHHH", b, 0)
    assert magic == b"SGM3" and grp == 64
    m = ScagiTinyStories7M(v, d, nl, h, ff, ms)
    pos = 22
    def read_q3(param):
        nonlocal pos
        n = param.numel(); ng = n // 64
        sc = np.frombuffer(b, dtype=np.float16, count=ng, offset=pos).astype(np.float32); pos += ng * 2
        pk = np.frombuffer(b, dtype=np.uint8, count=ng * 24, offset=pos).reshape(ng, 8, 3); pos += ng * 24
        bits = (
            pk[:, :, 0].astype(np.uint32)
            | (pk[:, :, 1].astype(np.uint32) << 8)
            | (pk[:, :, 2].astype(np.uint32) << 16)
        ) # (ng, 8)
        q = np.empty((ng, 8, 8), dtype=np.float32)
        for k in range(8):
            q[:, :, k] = ((bits >> (3 * k)) & 7).astype(np.int32) - 4
        deq = (q.reshape(ng, 64) * sc[:, None]).reshape(param.shape)
        with torch.no_grad(): param.copy_(torch.from_numpy(deq))
    def read_f16(param):
        nonlocal pos
        n = param.numel()
        arr = np.frombuffer(b, dtype=np.float16, count=n, offset=pos).astype(np.float32).reshape(param.shape); pos += n * 2
        with torch.no_grad(): param.copy_(torch.from_numpy(arr))
    read_q3(m.wte.weight); read_f16(m.wpe.weight)
    for blk in m.blocks:
        read_f16(blk.ln_1.weight); read_f16(blk.ln_1.bias)
        read_q3(blk.q_proj.weight); read_q3(blk.k_proj.weight); read_q3(blk.v_proj.weight)
        read_q3(blk.out_proj.weight); read_f16(blk.out_proj.bias)
        read_f16(blk.ln_2.weight); read_f16(blk.ln_2.bias)
        read_q3(blk.c_fc.weight); read_f16(blk.c_fc.bias)
        read_q3(blk.c_proj.weight); read_f16(blk.c_proj.bias)
    read_f16(m.ln_f.weight); read_f16(m.ln_f.bias)
    assert pos == len(b), f"Leftover bytes {pos} vs {len(b)}"
    return m.to(DEVICE), len(b)

m4_bin_path = OUT / "scagi_ts7m_q3.bin"
export_q3_0(model, m4_bin_path)
q_ts7m, m4_bytes = load_q3_0(m4_bin_path)
q_ts7m.eval()
q3_val = evaluate_model(q_ts7m, val_x, val_y, val_window_bytes)
q3_test = evaluate_model(q_ts7m, test_x, test_y, test_window_bytes)
print(f"[M4 Reloaded Exact Q3_0-g64] bytes={m4_bytes:,} | val={q3_val} | test={q3_test}", flush=True)

# 8. Sample Generations & Append Exact Parity Fixtures + Benchmark Report
@torch.no_grad()
def gen_m4(prompt, max_new=48):
    ids = encode_text(prompt)
    for _ in range(max_new):
        logits = q_ts7m(torch.tensor([ids[-128:]], dtype=torch.long, device=DEVICE))[0, -1]
        nxt = int(logits.argmax().item())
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
fixtures["m4_ts7m_q3"] = []

print("\n=== M4 (ScAGI-TinyStories-7.4M Q3_0) SAMPLE GENERATIONS ===", flush=True)
for p in PROMPTS:
    out_txt = gen_m4(p, 48)
    print(f"PROMPT: {p!r}\n  -> {out_txt!r}", flush=True)
    report["samples"][p]["ts7m_q3"] = out_txt
    toks = encode_text(p)
    with torch.no_grad():
        l4 = q_ts7m(torch.tensor([toks], dtype=torch.long, device=DEVICE))[0, -1].cpu().numpy()
    top5 = np.argsort(l4)[-5:][::-1].tolist()
    fixtures["m4_ts7m_q3"].append({
        "prompt": p, "ids": toks, "argmax": int(np.argmax(l4)),
        "top5_ids": top5, "top5_logits": [round(float(l4[i]), 5) for i in top5],
        "first8_logits": [round(float(v), 5) for v in l4[:8]],
    })

report["models"]["scagi_ts7m_q3"] = {
    "name": "ScAGI-TinyStories-7.4M-OpenAI (Q3_0-g64 Flagship)",
    "base": "roneneldan/TinyStories-8M (all 8 layers pruned to OpenAI r50k_base V=4096 + RTX 2060 fine-tuned + 800-step Q3_0 QAT)",
    "arch": "GPT-Neo 8L D=256 H=16 FF=1024, Q3_0 group-64 (3.25 bpw), ctx=128 (ESP32 INT4 KV ctx=64 = 128 KB)",
    "params": n_params,
    "flash_bytes": m4_bytes,
    "sram_kv_int4_ctx64_bytes": 8 * 64 * 256,
    "train_steps": STEPS, "train_tokens": STEPS * 32 * 128, "train_wall_sec": round(train_sec, 2),
    "zero_shot_pruned_test": z_test,
    "fp32_post_qat_val": fp32_val, "fp32_post_qat_test": fp32_test,
    "q3_0_val": q3_val, "q3_0_test": q3_test,
    "sha256": hashlib.sha256(m4_bin_path.read_bytes()).hexdigest(),
}
(OUT / "parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")
(OUT / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\n=== M4_TS7M_Q3_COMPLETE ===", flush=True)
