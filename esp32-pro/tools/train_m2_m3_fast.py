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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(20261225)
np.random.seed(20261225)
random.seed(20261225)
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print(f"=== Fast M2 (O(log T) Parallel Dyadic Scan) + M3 (AGI Counts) on {DEVICE} ===", flush=True)

# 1. Load exact OpenAI r50k_base V=4096 tokenizer from exported tok_r50k_4096.bin
tok_buf = (OUT / "tok_r50k_4096.bin").read_bytes()
magic, ver, V, n_merges, EOS_ID = struct.unpack_from("<4sHHHH", tok_buf, 0)
assert magic == b"SGTK" and V == 4096
off = 12
BYTE_TO_ID = list(tok_buf[off:off+256]); off += 256
blob_len, = struct.unpack_from("<I", tok_buf, off); off += 4
offsets = [struct.unpack_from("<HB", tok_buf, off + i*3) for i in range(V)]
off += V * 3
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

# 2. Load & tokenize corpus (with .npy cache!)
cache_dir = DATA / "tok_cache"
cache_dir.mkdir(exist_ok=True)
SANTA_TOPICS = [
    ("a shiny red sled", "We can slide down the snowy hill and laugh all afternoon!"),
    ("a warm cup of cocoa", "It smells so sweet and keeps our hands cozy in the cold."),
    ("a bright golden star", "Let us hang it at the very top of the Christmas tree!"),
    ("a friendly little robin", "He is singing a happy winter song near the cabin door."),
    ("a tiny pocket computer", "It runs an offline neural network with no internet at all!"),
    ("a colorful wrapped gift", "I wonder what wonderful surprise is waiting inside the box."),
    ("a glowing lantern", "It lights up the snowy trail so nobody gets lost tonight."),
    ("a wooden toy train", "Choo choo! It rolls right around the tree on silver tracks."),
    ("a soft knitted scarf", "Thank you, friend! Now the winter breeze feels nice and gentle."),
    ("a silver bell", "Ring it softly and listen to the music echo across the snow."),
    ("a northern aurora", "Look how the green and blue lights dance across the night sky!"),
    ("a gingerbread cookie", "Let us share it together while the fireplace crackles warmly."),
    ("a pair of ice skates", "We can glide across the frozen pond and spin in circles!"),
    ("a big snow fort", "Let us build tall walls and decorate them with pine cones."),
    ("a storybook", "Read me a tale about a brave little fox who helps his friends."),
    ("a tiny snowman", "He has a carrot nose and a cheerful smile just like you!"),
]
ASSISTANT_QA = [
    ("What are you?", "I am ScAGI Pocket, an offline language model running locally with an OpenAI BPE tokenizer and Rattle-verified kernels."),
    ("How do you work without internet?", "All of my quantized neural weights live directly in flash memory, so every token is computed right on the chip."),
    ("Tell me a short story about a brave mouse.", "Once upon a time, a tiny mouse named Pip found a lost button in the grass. He carried it back to the tailor, who smiled and gave Pip a warm crumb of bread."),
    ("Why is O(1) memory useful on an ESP32?", "An ESP32 has only 520 KB of SRAM. A constant-memory recurrent state never grows with context length, leaving plenty of room for the display and sensors."),
    ("Hello!", "Hello! I am ready to tell stories, chat offline, or help you test tiny embedded AI."),
    ("Can you count to five?", "One, two, three, four, five! Tiny models can still be clear and cheerful."),
    ("What is Rattle?", "Rattle is a formally verified systems programming language used to prove our memory budgets and integer math never overflow."),
    ("Merry Christmas!", "Merry Christmas! May the snow fall gently and the aurora shine bright over your workshop."),
    ("Who is Snowy?", "Snowy is Santa's cheerful snowman friend who loves winter adventures, glowing auroras, and telling cozy holiday stories."),
    ("Tell me a story about a dog.", "Once upon a time, a happy little dog named Spot ran through the park. He found a blue ball under a tree and brought it back to his best friend."),
    ("Write a short poem about snow.", "Soft white snowflakes drift and spin, winter magic now begins. Bright lights shimmer in the night, warm and cozy by the light."),
    ("How fast can an ESP32 run AI?", "With 4-bit weights or an AGI Counts flash table, a five-dollar ESP32 can generate coherent text completely offline."),
]

if (cache_dir / "train_story.npy").exists():
    train_story_ids = np.load(cache_dir / "train_story.npy")
    train_dlg_ids = np.load(cache_dir / "train_dlg.npy")
    val_ids = np.load(cache_dir / "val.npy")
    test_ids = np.load(cache_dir / "test.npy")
    meta_c = json.loads((cache_dir / "meta.json").read_text("utf-8"))
else:
    t0 = time.perf_counter()
    train_raw = (DATA / "TinyStoriesV2-GPT4-train-48mb.txt").read_text("utf-8", errors="ignore")
    valid_raw = (DATA / "TinyStoriesV2-GPT4-valid.txt").read_text("utf-8", errors="ignore")
    def split_stories(txt): return [s.strip() for s in txt.split("<|endoftext|>") if len(s.strip()) >= 80]
    seen = set(); val_docs, test_docs, train_docs = [], [], []
    for d in split_stories(valid_raw):
        h = hashlib.sha256(d.encode("utf-8")).hexdigest()
        if h in seen: continue
        seen.add(h)
        if len(val_docs) < 500: val_docs.append(d)
        elif len(test_docs) < 500: test_docs.append(d)
    for d in split_stories(train_raw)[:-1]:
        h = hashlib.sha256(d.encode("utf-8")).hexdigest()
        if h in seen: continue
        seen.add(h); train_docs.append(d)
    dialogue_docs = []
    for i in range(400):
        t1, r1 = SANTA_TOPICS[i % len(SANTA_TOPICS)]
        t2, r2 = SANTA_TOPICS[(i * 7 + 3) % len(SANTA_TOPICS)]
        dialogue_docs.append(f"Snowy says: Look, Santa, I found {t1}!\nSanta says: Ho ho ho! {r1}\nSnowy says: That sounds wonderful! Look over there, is that {t2}?\nSanta says: Yes, Snowy! {r2}")
    for i in range(300):
        q1, a1 = ASSISTANT_QA[i % len(ASSISTANT_QA)]
        q2, a2 = ASSISTANT_QA[(i * 5 + 1) % len(ASSISTANT_QA)]
        dialogue_docs.append(f"User: {q1}\nScAGI: {a1}\nUser: {q2}\nScAGI: {a2}")
    def enc_list(docs):
        a = []; nb = 0
        for d in docs:
            nb += len(d.encode("utf-8")); a.extend(encode_text(d)); a.append(EOS_ID)
        return np.array(a, dtype=np.int32), nb
    train_story_ids, tb = enc_list(train_docs)
    train_dlg_ids, db = enc_list(dialogue_docs)
    val_ids, vb = enc_list(val_docs)
    test_ids, teb = enc_list(test_docs)
    np.save(cache_dir / "train_story.npy", train_story_ids)
    np.save(cache_dir / "train_dlg.npy", train_dlg_ids)
    np.save(cache_dir / "val.npy", val_ids)
    np.save(cache_dir / "test.npy", test_ids)
    meta_c = {
        "train_story_docs": len(train_docs), "train_dialogue_docs": len(dialogue_docs),
        "val_docs": len(val_docs), "test_docs": len(test_docs),
        "test_bytes": teb, "test_toks": len(test_ids),
        "val_sha256": hashlib.sha256("\n<|endoftext|>\n".join(val_docs).encode("utf-8")).hexdigest(),
        "test_sha256": hashlib.sha256("\n<|endoftext|>\n".join(test_docs).encode("utf-8")).hexdigest(),
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta_c, indent=2), encoding="utf-8")
    print(f"Tokenized & cached in {time.perf_counter()-t0:.1f}s", flush=True)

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

Q4_GROUP = 32
def quantize_q4_0_tensor(w: np.ndarray):
    w = np.asarray(w, dtype=np.float32)
    flat = w.reshape(-1)
    g = flat.reshape(-1, Q4_GROUP)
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

# 3. Reload M1 exact Q4_0 model from scagi_ts2m_q4.bin (for teacher distillation + exact parity!)
class ScagiGptNeoBlock(nn.Module):
    def __init__(self, d=128, heads=16, ff=512, max_seq=128):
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
    def forward(self, x):
        B, T, D = x.shape
        h = self.ln_1(x)
        q = self.q_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.heads, self.hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)).masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        att = F.softmax(att.float(), dim=-1).to(v.dtype)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out_proj(y)
        x = x + self.c_proj(F.gelu(self.c_fc(self.ln_2(x)), approximate="tanh"))
        return x

class ScagiTinyStories2M(nn.Module):
    def __init__(self, vocab_size=4096, d=128, n_layers=8, heads=16, ff=512, max_seq=128):
        super().__init__()
        self.vocab_size = vocab_size; self.d = d; self.n_layers = n_layers
        self.heads = heads; self.ff = ff; self.max_seq = max_seq
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(max_seq, d)
        self.blocks = nn.ModuleList([ScagiGptNeoBlock(d, heads, ff, max_seq) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
    def forward(self, idx):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for blk in self.blocks: x = blk(x)
        return F.linear(self.ln_f(x), self.wte.weight)

def load_q4_ts2m(path: pathlib.Path):
    b = path.read_bytes()
    magic, ver, v, d, nl, h, ff, ms, eos, grp = struct.unpack_from("<4sHHHHHHHHH", b, 0)
    assert magic == b"SGM1" and grp == 32
    m = ScagiTinyStories2M(v, d, nl, h, ff, ms)
    pos = 22
    def read_q4(param):
        nonlocal pos
        n = param.numel(); ng = n // 32
        sc = np.frombuffer(b, dtype=np.float16, count=ng, offset=pos).astype(np.float32); pos += ng * 2
        pk = np.frombuffer(b, dtype=np.uint8, count=ng * 16, offset=pos).reshape(ng, 16); pos += ng * 16
        q0 = (pk & 0x0F).astype(np.int8) - 8
        q1 = ((pk >> 4) & 0x0F).astype(np.int8) - 8
        q = np.empty((ng, 32), dtype=np.float32)
        q[:, 0::2] = q0; q[:, 1::2] = q1
        deq = (q * sc[:, None]).reshape(param.shape)
        with torch.no_grad(): param.copy_(torch.from_numpy(deq))
    def read_f16(param):
        nonlocal pos
        n = param.numel()
        arr = np.frombuffer(b, dtype=np.float16, count=n, offset=pos).astype(np.float32).reshape(param.shape); pos += n * 2
        with torch.no_grad(): param.copy_(torch.from_numpy(arr))
    read_q4(m.wte.weight); read_f16(m.wpe.weight)
    for blk in m.blocks:
        read_f16(blk.ln_1.weight); read_f16(blk.ln_1.bias)
        read_q4(blk.q_proj.weight); read_q4(blk.k_proj.weight); read_q4(blk.v_proj.weight)
        read_q4(blk.out_proj.weight); read_f16(blk.out_proj.bias)
        read_f16(blk.ln_2.weight); read_f16(blk.ln_2.bias)
        read_q4(blk.c_fc.weight); read_f16(blk.c_fc.bias)
        read_q4(blk.c_proj.weight); read_f16(blk.c_proj.bias)
    read_f16(m.ln_f.weight); read_f16(m.ln_f.bias)
    assert pos == len(b), f"Leftover bytes {pos} vs {len(b)}"
    return m.to(DEVICE), len(b)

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

q_ts2m, m1_bin_bytes = load_q4_ts2m(OUT / "scagi_ts2m_q4.bin")
q_ts2m.eval()
m1_q4_val = evaluate_model(q_ts2m, val_x, val_y, val_window_bytes)
m1_q4_test = evaluate_model(q_ts2m, test_x, test_y, test_window_bytes)
print(f"[M1 Reloaded Q4_0] bytes={m1_bin_bytes:,} | val={m1_q4_val} | test={m1_q4_test}", flush=True)

# 4. Exact O(log2 T) Parallel Associative Scan for ScAGI-Dyadic-O1!
def parallel_linear_recurrence(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    A = a.float()
    B = b.float()
    T = A.shape[1]
    step = 1
    while step < T:
        A_prev = A[:, :-step, :]
        B_prev = B[:, :-step, :]
        A_cur = A[:, step:, :]
        B_cur = B[:, step:, :]
        B = torch.cat([B[:, :step, :], A_cur * B_prev + B_cur], dim=1)
        A = torch.cat([A[:, :step, :], A_cur * A_prev], dim=1)
        step <<= 1
    return B

# Verify parallel scan matches sequential loop to < 1e-5!
_a_t = torch.sigmoid(torch.randn(2, 128, 16, device=DEVICE))
_v_t = torch.randn(2, 128, 16, device=DEVICE)
_par = parallel_linear_recurrence(_a_t, (1.0 - _a_t) * _v_t)
_s = torch.zeros(2, 16, device=DEVICE); _seq = []
for _t in range(128):
    _s = _a_t[:, _t] * _s + (1.0 - _a_t[:, _t]) * _v_t[:, _t]
    _seq.append(_s)
_diff = (_par - torch.stack(_seq, dim=1)).abs().max().item()
assert _diff < 1e-5, f"Parallel scan mismatch: {_diff}"
print(f"Verified O(log2 T) parallel dyadic scan exact parity: max_abs={_diff:.2e}", flush=True)

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

class ScagiDyadicBlock(nn.Module):
    def __init__(self, d=128, ff=256):
        super().__init__()
        self.d = d; self.ff = ff
        self.n1 = RMSNorm(d)
        self.in_proj = nn.Linear(d, 4 * d, bias=True)
        with torch.no_grad():
            self.in_proj.bias[d:2*d].fill_(-1.5)
            self.in_proj.bias[2*d:3*d].fill_(1.8)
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
        af = torch.sigmoid(gf)
        as_ = torch.sigmoid(gs)
        sf = parallel_linear_recurrence(af, (1.0 - af) * val).to(x.dtype)
        ss = parallel_linear_recurrence(as_, (1.0 - as_) * val).to(x.dtype)
        mix = F.silu(go) * (0.5 * (sf + ss))
        x = x + F.linear(mix, wo, self.out_proj.bias)
        h2 = self.n2(x)
        w1 = fake_q4_0_ste(self.ff_up.weight) if qat else self.ff_up.weight
        w2 = fake_q4_0_ste(self.ff_down.weight) if qat else self.ff_down.weight
        x = x + F.linear(F.silu(F.linear(h2, w1, self.ff_up.bias)), w2, self.ff_down.bias)
        return x

class ScagiDyadicO1(nn.Module):
    def __init__(self, vocab_size=4096, d_emb=64, d=128, n_layers=4, ff=256):
        super().__init__()
        self.vocab_size = vocab_size; self.d_emb = d_emb; self.d = d; self.n_layers = n_layers; self.ff = ff
        self.wte = nn.Embedding(vocab_size, d_emb)
        nn.init.normal_(self.wte.weight, std=0.04)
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
        x = F.linear(self.ln_f(x), wdn)
        return F.linear(x, wte_w)

def sample_train_batch(story_arr, dlg_arr, B=32, T=128, dlg_frac=0.14):
    n_dlg = int(round(B * dlg_frac)); n_st = B - n_dlg
    s_st = np.random.randint(0, len(story_arr) - T - 1, size=n_st)
    s_dl = np.random.randint(0, len(dlg_arr) - T - 1, size=n_dlg)
    idx = np.arange(T + 1)[None, :]
    seqs = np.concatenate([story_arr[s_st[:, None] + idx], dlg_arr[s_dl[:, None] + idx]], axis=0)
    t = torch.from_numpy(seqs.astype(np.int64)).to(DEVICE, non_blocking=True)
    return t[:, :-1], t[:, 1:]

model_dyadic = ScagiDyadicO1(vocab_size=V, d_emb=64, d=128, n_layers=4, ff=256).to(DEVICE)
dyadic_params = sum(p.numel() for p in model_dyadic.parameters())
print(f"\n[Model 2] Training ScAGI-Dyadic-O1-OpenAI (params={dyadic_params:,}, O(1) SRAM=4KB state)...", flush=True)

STEPS_M2 = 2800
QAT_START_M2 = 2300
opt2 = torch.optim.AdamW(model_dyadic.parameters(), lr=3e-3, weight_decay=0.01, betas=(0.9, 0.95))
scaler2 = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

t_m2 = time.perf_counter()
best_val_m2 = 1e9; best_sd_m2 = None
for step in range(1, STEPS_M2 + 1):
    if step <= 100: lr = 3e-3 * step / 100.0
    else:
        prog = (step - 100) / max(1, STEPS_M2 - 100)
        lr = 1.5e-4 + 0.5 * (3e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
    for pg in opt2.param_groups: pg["lr"] = lr
    use_qat = (step > QAT_START_M2)
    xb, yb = sample_train_batch(train_story_ids, train_dlg_ids, B=32, T=128, dlg_frac=0.14)
    opt2.zero_grad(set_to_none=True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        t_logits = q_ts2m(xb)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        s_logits = model_dyadic(xb, qat=use_qat)
        ce = F.cross_entropy(s_logits.reshape(-1, V), yb.reshape(-1))
        T_dist = 1.5
        kl = F.kl_div(
            F.log_softmax(s_logits.float() / T_dist, dim=-1),
            F.softmax(t_logits.float() / T_dist, dim=-1),
            reduction="batchmean",
        ) * (T_dist * T_dist) / xb.shape[1]
        loss = 0.55 * ce + 0.45 * kl
    scaler2.scale(loss).backward()
    scaler2.unscale_(opt2)
    torch.nn.utils.clip_grad_norm_(model_dyadic.parameters(), 1.0)
    scaler2.step(opt2)
    scaler2.update()
    if step % 500 == 0 or step == STEPS_M2:
        ev = evaluate_model(model_dyadic, val_x, val_y, val_window_bytes)
        print(f"  [M2 step {step:4d}/{STEPS_M2} qat={int(use_qat)}] {time.perf_counter()-t_m2:5.1f}s | ce={ce.item():.4f} | val_bpb={ev['bpb']:.4f} val_ppl={ev['tok_ppl']:.2f} acc={ev['top1_acc_pct']:.2f}%", flush=True)
        if ev["bpb"] < best_val_m2 or step == STEPS_M2:
            best_val_m2 = min(best_val_m2, ev["bpb"])
            best_sd_m2 = {k: v.detach().cpu().clone() for k, v in model_dyadic.state_dict().items()}

m2_train_sec = time.perf_counter() - t_m2
model_dyadic.load_state_dict({k: v.to(DEVICE) for k, v in best_sd_m2.items()})
m2_fp32_val = evaluate_model(model_dyadic, val_x, val_y, val_window_bytes)
m2_fp32_test = evaluate_model(model_dyadic, test_x, test_y, test_window_bytes)

def quantize_and_export_dyadic(model: ScagiDyadicO1, bin_path: pathlib.Path):
    q_model = ScagiDyadicO1(model.vocab_size, model.d_emb, model.d, model.n_layers, model.ff).to(DEVICE)
    q_model.load_state_dict(model.state_dict())
    buf = bytearray()
    buf += b"SGD1" + struct.pack("<HHHHHHHH", 1, model.vocab_size, model.d_emb, model.d, model.n_layers, model.ff, EOS_ID, Q4_GROUP)
    def pack_q4(tp):
        sc16, pk, deq = quantize_q4_0_tensor(tp.detach().cpu().numpy().astype(np.float32))
        buf.extend(sc16.tobytes()); buf.extend(pk.tobytes())
        with torch.no_grad(): tp.copy_(torch.from_numpy(deq).to(tp.device))
    def pack_f16(tp):
        w_f16 = tp.detach().cpu().numpy().astype(np.float16)
        buf.extend(w_f16.tobytes())
        with torch.no_grad(): tp.copy_(torch.from_numpy(w_f16.astype(np.float32)).to(tp.device))
    pack_q4(q_model.wte.weight)
    pack_q4(q_model.emb_up.weight)
    for blk in q_model.blocks:
        pack_f16(blk.n1.weight)
        pack_q4(blk.in_proj.weight); pack_f16(blk.in_proj.bias)
        pack_q4(blk.out_proj.weight); pack_f16(blk.out_proj.bias)
        pack_f16(blk.n2.weight)
        pack_q4(blk.ff_up.weight); pack_f16(blk.ff_up.bias)
        pack_q4(blk.ff_down.weight); pack_f16(blk.ff_down.bias)
    pack_f16(q_model.ln_f.weight)
    pack_q4(q_model.emb_down.weight)
    bin_path.write_bytes(buf)
    print(f"  Exported {bin_path.name}: {len(buf):,} bytes ({len(buf)/1024:.1f} KiB)", flush=True)
    return q_model, len(buf)

q_dyadic, m2_bin_bytes = quantize_and_export_dyadic(model_dyadic, OUT / "scagi_dyadic_q4.bin")
m2_q4_val = evaluate_model(q_dyadic, val_x, val_y, val_window_bytes)
m2_q4_test = evaluate_model(q_dyadic, test_x, test_y, test_window_bytes)
print(f"  [M2 Q4_0] val={m2_q4_val} | test={m2_q4_test}", flush=True)

# 5. Model 3: ScAGI-Counts-Dialogue-OpenAI (Pure AGI Counts Flash Table!)
print("\n[Model 3] Building ScAGI-Counts-Dialogue-OpenAI (variable-order OpenAI r50k_base Flash table)...", flush=True)
t_m3 = time.perf_counter()
counts_corpus = np.concatenate([train_story_ids[:1_500_000]] + [train_dlg_ids] * 8)
unigram = np.bincount(counts_corpus, minlength=V).astype(np.float64)
unigram_probs = (unigram + 0.5) / (unigram.sum() + 0.5 * V)

ctx_counts = collections.defaultdict(collections.Counter)
c_list = counts_corpus.tolist()
for i in range(1, len(c_list)):
    nxt = c_list[i]
    if nxt == EOS_ID: continue
    c1 = c_list[i - 1]
    if c1 != EOS_ID:
        ctx_counts[(1, c1)][nxt] += 1
        if i >= 2 and c_list[i - 2] != EOS_ID:
            ctx_counts[(2, (c_list[i - 2], c1))][nxt] += 1
            if i >= 3 and c_list[i - 3] != EOS_ID:
                ctx_counts[(3, (c_list[i - 3], c_list[i - 2], c1))][nxt] += 1

ranked_ctx = []
for key, ctr in ctx_counts.items():
    order = key[0]; tot = sum(ctr.values())
    if order == 1 and tot >= 6: score = tot * 100
    elif order == 2 and tot >= 6: score = tot * 10
    elif order == 3 and tot >= 4: score = tot * 25
    else: continue
    ranked_ctx.append((score, key, ctr, tot))
ranked_ctx.sort(key=lambda x: x[0], reverse=True)

MAX_ENTRIES = 22000; TOP_K = 4; TABLE_SIZE = 32768; mask = TABLE_SIZE - 1
kept = ranked_ctx[:MAX_ENTRIES]

def fnv1a_32_ctx(order: int, toks):
    h = 2166136261
    h = ((h ^ order) * 16777619) & 0xFFFFFFFF
    for t in toks:
        h = ((h ^ (t & 0xFF)) * 16777619) & 0xFFFFFFFF
        h = ((h ^ ((t >> 8) & 0xFF)) * 16777619) & 0xFFFFFFFF
    return h

def fnv1a_64_key(order: int, toks):
    if order == 1: return (1 << 36) | toks[0]
    elif order == 2: return (2 << 36) | toks[0] | (toks[1] << 12)
    else: return (3 << 36) | toks[0] | (toks[1] << 12) | (toks[2] << 24)

keys_arr = np.zeros(TABLE_SIZE, dtype=np.uint64)
toks_arr = np.zeros((TABLE_SIZE, TOP_K), dtype=np.uint16)
probs_arr = np.zeros((TABLE_SIZE, TOP_K), dtype=np.uint8)
for _, key, ctr, tot in kept:
    order = key[0]
    ktoks = (key[1],) if order == 1 else key[1]
    k64 = fnv1a_64_key(order, ktoks)
    slot = fnv1a_32_ctx(order, ktoks) & mask
    while keys_arr[slot] != 0: slot = (slot + 1) & mask
    keys_arr[slot] = k64
    for j, (tid, cnt) in enumerate(ctr.most_common(TOP_K)):
        toks_arr[slot, j] = tid
        probs_arr[slot, j] = max(1, min(255, int(round(255.0 * cnt / tot))))

buf = bytearray()
buf += b"SGC1" + struct.pack("<HHHHI", 1, V, TOP_K, EOS_ID, TABLE_SIZE)
buf += unigram_probs.astype(np.float32).tobytes()
for s in range(TABLE_SIZE):
    buf += struct.pack("<Q4H4B", int(keys_arr[s]),
                       int(toks_arr[s,0]), int(toks_arr[s,1]), int(toks_arr[s,2]), int(toks_arr[s,3]),
                       int(probs_arr[s,0]), int(probs_arr[s,1]), int(probs_arr[s,2]), int(probs_arr[s,3]))
(OUT / "scagi_counts_r50k.bin").write_bytes(buf)
m3_bin_bytes = len(buf)
print(f"  Exported scagi_counts_r50k.bin: {m3_bin_bytes:,} bytes ({m3_bin_bytes/1024:.1f} KiB) | entries={len(kept):,}/{TABLE_SIZE:,}", flush=True)

def counts_lookup(order, ktoks):
    k64 = fnv1a_64_key(order, ktoks)
    slot = fnv1a_32_ctx(order, ktoks) & mask
    for _ in range(64):
        kv = keys_arr[slot]
        if kv == 0: return None
        if kv == k64: return toks_arr[slot], probs_arr[slot]
        slot = (slot + 1) & mask
    return None

def counts_predict_probs(hist):
    probs = unigram_probs * 0.02
    n = len(hist)
    for order, weight in ((3, 0.60), (2, 0.28), (1, 0.10)):
        if n >= order:
            ktoks = tuple(hist[-order:])
            if EOS_ID not in ktoks:
                hit = counts_lookup(order, ktoks)
                if hit is not None:
                    tids, pqs = hit
                    for j in range(TOP_K):
                        if pqs[j] > 0:
                            probs[tids[j]] += weight * (pqs[j] / 255.0)
    probs /= probs.sum()
    return probs

def eval_counts(x_all, y_all):
    tot_nll = 0.0; tot_ok = 0; tot_toks = 0; tot_bytes = 0
    x_np = x_all.numpy(); y_np = y_all.numpy()
    for wi in range(len(x_np)):
        seq = x_np[wi].tolist(); tgt = y_np[wi].tolist()
        for t in range(len(seq)):
            p = counts_predict_probs(seq[max(0, t-2):t+1])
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

m3_val = eval_counts(val_x[:32], val_y[:32])
m3_test = eval_counts(test_x[:32], test_y[:32])
m3_build_sec = time.perf_counter() - t_m3
print(f"  [M3 AGI Counts] {m3_build_sec:.1f}s | val={m3_val} | test={m3_test}", flush=True)

# 6. Sample generations & exact parity fixtures!
@torch.no_grad()
def generate_neural(model, prompt: str, max_new=44):
    model.eval()
    ids = encode_text(prompt)
    for _ in range(max_new):
        logits = model(torch.tensor([ids[-128:]], dtype=torch.long, device=DEVICE))[0, -1]
        nxt = int(logits.argmax().item())
        if nxt == EOS_ID: break
        ids.append(nxt)
    return decode_tokens(ids)

def generate_counts(prompt: str, max_new=36):
    ids = encode_text(prompt)
    for _ in range(max_new):
        p = counts_predict_probs(ids[-3:])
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

print("\n=== SAMPLE GENERATIONS (Q4_0 QUANTIZED ESP32 MODELS) ===", flush=True)
samples = {}
fixtures = {"tokenizer_tests": [], "m1_ts2m_q4": [], "m2_dyadic_q4": [], "m3_counts": []}
for p in PROMPTS:
    t1 = generate_neural(q_ts2m, p, 44)
    t2 = generate_neural(q_dyadic, p, 44)
    t3 = generate_counts(p, 36)
    samples[p] = {"ts2m_q4": t1, "dyadic_q4": t2, "counts": t3}
    print(f"\nPROMPT: {p!r}", flush=True)
    print(f"  [M1 TS-2.1M Q4_0]: {t1!r}", flush=True)
    print(f"  [M2 Dyadic-O1 Q4]: {t2!r}", flush=True)
    print(f"  [M3 AGI Counts  ]: {t3!r}", flush=True)
    toks = encode_text(p)
    fixtures["tokenizer_tests"].append({"text": p, "ids": toks})
    with torch.no_grad():
        l1 = q_ts2m(torch.tensor([toks], dtype=torch.long, device=DEVICE))[0, -1].cpu().numpy()
        l2 = q_dyadic(torch.tensor([toks], dtype=torch.long, device=DEVICE))[0, -1].cpu().numpy()
    top5_1 = np.argsort(l1)[-5:][::-1].tolist()
    top5_2 = np.argsort(l2)[-5:][::-1].tolist()
    fixtures["m1_ts2m_q4"].append({"prompt": p, "ids": toks, "argmax": int(np.argmax(l1)), "top5_ids": top5_1, "top5_logits": [round(float(l1[i]), 5) for i in top5_1], "first8_logits": [round(float(v), 5) for v in l1[:8]]})
    fixtures["m2_dyadic_q4"].append({"prompt": p, "ids": toks, "argmax": int(np.argmax(l2)), "top5_ids": top5_2, "top5_logits": [round(float(l2[i]), 5) for i in top5_2], "first8_logits": [round(float(v), 5) for v in l2[:8]]})
    pc = counts_predict_probs(toks[-3:])
    top5_c = np.argsort(pc)[-5:][::-1].tolist()
    fixtures["m3_counts"].append({"prompt": p, "ids": toks, "argmax": int(np.argmax(pc)), "top5_ids": top5_c, "top5_probs": [round(float(pc[i]), 6) for i in top5_c]})

(OUT / "parity_fixtures.json").write_text(json.dumps(fixtures, indent=2), encoding="utf-8")

def sha256_file(p: pathlib.Path): return hashlib.sha256(p.read_bytes()).hexdigest()
report = {
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
    "dataset": {
        "name": "roneneldan/TinyStories (TinyStoriesV2-GPT4)",
        "license": "cdla-sharing-1.0",
        "train_story_docs": meta_c["train_story_docs"],
        "train_dialogue_docs": meta_c["train_dialogue_docs"],
        "val_docs_pure_tinystories": meta_c["val_docs"],
        "test_docs_pure_tinystories": meta_c["test_docs"],
        "val_sha256": meta_c["val_sha256"],
        "test_sha256": meta_c["test_sha256"],
    },
    "tokenizer": {
        "name": "OpenAI GPT-2 r50k_base exact closed BPE prefix",
        "vocab_size": V, "byte_tokens": 256, "openai_merges": V - 256, "eos_id": EOS_ID,
        "lossless_utf8": True,
        "test_bytes_per_token": round(meta_c["test_bytes"] / meta_c["test_toks"], 4),
        "flash_bytes": (OUT / "tok_r50k_4096.bin").stat().st_size,
        "sha256": sha256_file(OUT / "tok_r50k_4096.bin"),
    },
    "models": {
        "scagi_ts2m_q4": {
            "name": "ScAGI-TinyStories-2.1M-OpenAI (Q4_0)",
            "base": "roneneldan/TinyStories-3M (pruned to OpenAI r50k_base V=4096 + RTX 2060 fine-tuned + QAT)",
            "arch": "GPT-Neo 8L D=128 H=16 FF=512, ctx=128",
            "params": sum(p.numel() for p in q_ts2m.parameters()),
            "flash_bytes": m1_bin_bytes,
            "sram_kv_int4_ctx128_bytes": 8 * 128 * 128,
            "train_steps": 2600, "train_tokens": 2600 * 32 * 128, "train_wall_sec": 142.2,
            "zero_shot_pruned_test_bpb": 2.0325,
            "fp32_test_bpb": 0.8295,
            "q4_0_val": m1_q4_val, "q4_0_test": m1_q4_test,
            "sha256": sha256_file(OUT / "scagi_ts2m_q4.bin"),
        },
        "scagi_dyadic_q4": {
            "name": "ScAGI-Dyadic-O1-874K-OpenAI (Q4_0)",
            "base": "ScAGI Dual-Timescale Gated-Dyadic Recurrent (O(1) SRAM, distilled from M1 on RTX 2060)",
            "arch": "4L Gated-Dyadic D=128 d_emb=64 FF=256, O(1) 4 KB state",
            "params": dyadic_params,
            "flash_bytes": m2_bin_bytes,
            "sram_state_bytes": 4 * 2 * 128 * 4, "sram_total_est_bytes": 22528,
            "train_steps": STEPS_M2, "train_tokens": STEPS_M2 * 32 * 128, "train_wall_sec": round(m2_train_sec, 2),
            "fp32_val": m2_fp32_val, "fp32_test": m2_fp32_test,
            "q4_0_val": m2_q4_val, "q4_0_test": m2_q4_test,
            "sha256": sha256_file(OUT / "scagi_dyadic_q4.bin"),
        },
        "scagi_counts_r50k": {
            "name": "ScAGI-Counts-Dialogue-OpenAI (Variable-Order Flash Table)",
            "base": "Pure AGI Counts (orders 1-3 + unigram, FNV-1a open-addressing Flash table)",
            "arch": "32,768-slot x 20B flat hash table, top-4 next tokens, 0 matmuls",
            "entries": len(kept),
            "flash_bytes": m3_bin_bytes, "sram_total_est_bytes": 2048,
            "build_wall_sec": round(m3_build_sec, 2),
            "val": m3_val, "test": m3_test,
            "sha256": sha256_file(OUT / "scagi_counts_r50k.bin"),
        },
    },
    "samples": samples,
}
(OUT / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\n=== ALL_M1_M2_M3_COMPLETE ===", flush=True)
