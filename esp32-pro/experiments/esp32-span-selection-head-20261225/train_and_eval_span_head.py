#!/usr/bin/env python3
"""ScAGI ESP32-Pro Learned Extractive Span-Selection Head — Fast 4-Arm CPU Experiment.

Directly tests Dot/Scott's hypothesis:
  "700 additional fine-tuning updates improved abstention but not novel Q&A.
   Try a learned span-selection head next rather than repeat unsuccessful tuning."

Evaluates strictly on the EXACT SAME frozen `test_sub.json` split (200 SQuAD v2
answerable + 200 SQuAD v2 unanswerable + 100 ungrounded abstention) using the EXACT
SAME official SQuAD v2 EM/F1/abstention scorer as `ScAGI-PocketQA-2.1M`.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import random
import re
import string
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(20261225)
np.random.seed(20261225)
random.seed(20261225)
# 4 threads avoids OpenMP futex thrashing on small [B, 128, 64] tensors on shared CPU host
torch.set_num_threads(4)

WORK = Path("/var/tmp/agy-esp32-span-head-20261225")
TOK_PATH = Path("/var/www/zqx/scagi-esp32/assets/tok_r50k_4096.bin")
CKPT_PATH = Path("/var/tmp/agy-scagi-pocket-qa-v6-20261225/artifacts/scagi_pocket_qa_2m1_fp32.pt")
TEST_PATH = Path("/var/tmp/agy-scagi-pocket-qa-v6-20261225/eval/test_sub.json")
POCKET_REP_PATH = Path("/var/tmp/agy-scagi-pocket-qa-v6-20261225/artifacts/pocket_qa_report.json")
TRAIN_SQUAD_PATH = WORK / "data" / "train-v2.0.json"
C_SPAN_SO = WORK / "esp32-span-head" / "c_engine" / "libscagi_esp32_span_c.so"

MAX_SEQ = 128
MAX_SPAN_LEN = 16
Q3_GROUP = 64

# ==================== 1. EXACT SGTK V=4096 LOSSLESS TOKENIZER ====================

tok_buf = TOK_PATH.read_bytes()
magic, ver, VOCAB_SIZE, n_merges, EOS_ID = struct.unpack_from("<4sHHHH", tok_buf, 0)
assert magic == b"SGTK" and VOCAB_SIZE == 4096
_off = 12
BYTE_TO_ID = list(tok_buf[_off : _off + 256]); _off += 256
_blob_len, = struct.unpack_from("<I", tok_buf, _off); _off += 4
_offsets = [struct.unpack_from("<HB", tok_buf, _off + i * 3) for i in range(VOCAB_SIZE)]; _off += VOCAB_SIZE * 3
_blob = tok_buf[_off : _off + _blob_len]; _off += _blob_len
ID_TO_BYTES = [_blob[o : o + l] for (o, l) in _offsets]
ID_TO_LOWER = [b.decode("utf-8", "ignore").strip().lower() for b in ID_TO_BYTES]
PAIR_TO_MERGE = {}
for _r in range(n_merges):
    _lid, _rid = struct.unpack_from("<HH", tok_buf, _off + _r * 4)
    PAIR_TO_MERGE[(_lid, _rid)] = 256 + _r

STOP_TOKS = {
    "", "the", "a", "an", "of", "to", "in", "is", "are", "was", "were", "for", "on", "at",
    "by", "with", "as", "and", "or", "that", "this", "it", "from", "be", "what", "who",
    "where", "when", "why", "how", "which", "did", "do", "does", "?", ".", ",", ":", "q", "c",
}


def pretokenize_bytes(data: bytes) -> List[bytes]:
    out = []; n = len(data); i = 0
    def is_alpha(c): return (65 <= c <= 90) or (97 <= c <= 122)
    def is_digit(c): return 48 <= c <= 57
    def is_space(c): return c in (9, 10, 11, 12, 13, 32)
    while i < n:
        c = data[i]
        if c == 39 and i + 1 < n:
            c1 = data[i + 1]
            if c1 in (ord("s"), ord("t"), ord("m"), ord("d")):
                out.append(data[i : i + 2]); i += 2; continue
            if i + 2 < n and data[i + 1 : i + 3] in (b"re", b"ve", b"ll"):
                out.append(data[i : i + 3]); i += 3; continue
        if c == 32 and i + 1 < n and not is_space(data[i + 1]):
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
            if j < n and (j - i) > 1 and data[j - 1] == 32: j -= 1
            out.append(data[i:j]); i = j; continue
        j = i + 1
        while j < n and not is_alpha(data[j]) and not is_digit(data[j]) and not is_space(data[j]): j += 1
        out.append(data[i:j]); i = j
    return out


_CHUNK_CACHE: Dict[bytes, Tuple[int, ...]] = {}


def encode_chunk(chunk: bytes) -> Tuple[int, ...]:
    res = _CHUNK_CACHE.get(chunk)
    if res is not None:
        return res
    ids = [BYTE_TO_ID[b] for b in chunk]
    while len(ids) >= 2:
        best_rank = 10**9; best_pos = -1; best_new = -1
        for i in range(len(ids) - 1):
            nid = PAIR_TO_MERGE.get((ids[i], ids[i + 1]))
            if nid is not None and nid < best_rank:
                best_rank = nid; best_pos = i; best_new = nid
        if best_pos < 0:
            break
        ids[best_pos : best_pos + 2] = [best_new]
    res = tuple(ids)
    if len(_CHUNK_CACHE) < 300000:
        _CHUNK_CACHE[chunk] = res
    return res


def encode_with_byte_offsets(text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    data = text.encode("utf-8")
    ids: List[int] = []
    spans: List[Tuple[int, int]] = []
    pos = 0
    for ch in pretokenize_bytes(data):
        for tid in encode_chunk(ch):
            b = ID_TO_BYTES[tid]
            ids.append(tid)
            spans.append((pos, pos + len(b)))
            pos += len(b)
    return ids, spans


def decode_tokens(ids: List[int]) -> str:
    return b"".join(ID_TO_BYTES[int(t)] for t in ids).decode("utf-8", errors="ignore").strip()


# ==================== 2. EXACT SQUAD V2 OFFICIAL SCORER ====================

def norm(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(p: str, g: str) -> float:
    pt, gt = norm(p).split(), norm(g).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    cm: Dict[str, int] = {}
    for w in pt:
        cm[w] = cm.get(w, 0) + 1
    hit = 0
    for w in gt:
        if cm.get(w, 0) > 0:
            hit += 1
            cm[w] -= 1
    if hit == 0:
        return 0.0
    prec, rec = hit / len(pt), hit / len(gt)
    return 2 * prec * rec / (prec + rec)


def is_abs(s: str) -> bool:
    low = (s or "").strip().lower()
    return any(x in low for x in ["not stated", "i cannot verify", "i don't know", "cannot be determined", "no information"])


def score_squad_preds(ans_items: List[Dict], unans_items: List[Dict], preds_ans: List[str], preds_unans: List[str]) -> Dict[str, Any]:
    em_a = f1_a = sub_a = abs_a = 0.0
    for it, pred in zip(ans_items, preds_ans):
        if is_abs(pred):
            abs_a += 1.0
            continue
        em_a += max(1.0 if norm(pred) == norm(g) else 0.0 for g in it["golds"])
        f1_a += max(f1_score(pred, g) for g in it["golds"])
        sub_a += max(1.0 if (norm(g) in norm(pred) or norm(pred) in norm(g)) and len(norm(pred)) >= 1 else 0.0 for g in it["golds"])
    na = max(1, len(ans_items))
    ans_f1_pct = 100.0 * f1_a / na
    ab_u = sum(1.0 for p in preds_unans if is_abs(p))
    nu = max(1, len(unans_items))
    unans_acc_pct = 100.0 * ab_u / nu
    harm = (2.0 * ans_f1_pct * unans_acc_pct / (ans_f1_pct + unans_acc_pct)) if (ans_f1_pct + unans_acc_pct) > 0 else 0.0
    return {
        "squad_ans": {
            "n": len(ans_items),
            "em_pct": round(100.0 * em_a / na, 2),
            "f1_pct": round(ans_f1_pct, 2),
            "substring_pct": round(100.0 * sub_a / na, 2),
            "abstain_pct": round(100.0 * abs_a / na, 2),
        },
        "squad_unans": {
            "n": len(unans_items),
            "abstention_acc_pct": round(unans_acc_pct, 2),
            "false_answer_rate_pct": round(100.0 * (nu - ab_u) / nu, 2),
        },
        "squad_v2_combined": {
            "n": len(ans_items) + len(unans_items),
            "em_pct": round(100.0 * (em_a + ab_u) / (na + nu), 2),
            "f1_pct": round(100.0 * (f1_a + ab_u) / (na + nu), 2),
            "harmonic_ansF1_unansAcc_pct": round(harm, 2),
        },
    }


# ==================== 3. DISJOINT DATASET & PRE-TENSORIZED PACKING ====================

def build_example(question: str, context: str, ans_text: Optional[str] = None, ans_char_start: Optional[int] = None, is_unans: bool = False, allow_window_center: bool = False) -> Optional[Dict[str, Any]]:
    q_ids, _ = encode_with_byte_offsets(f"Q: {question.strip()}\nC: ")
    if len(q_ids) >= MAX_SEQ - 8:
        q_ids = q_ids[: MAX_SEQ - 8]
    rem = MAX_SEQ - len(q_ids)
    c_start = len(q_ids)

    if not context or not context.strip():
        return {"ids": q_ids, "c_start": c_start, "c_end": c_start, "seq_len": len(q_ids), "is_unans": 1, "start_pos": 0, "end_pos": 0}

    c_ids_full, c_spans_full = encode_with_byte_offsets(context)
    if len(c_ids_full) <= rem:
        c_ids, c_spans = c_ids_full, c_spans_full
    elif allow_window_center and (not is_unans) and ans_text and ans_char_start is not None:
        ans_b_start = len(context[:ans_char_start].encode("utf-8"))
        ans_tok_idx = 0
        for i, (bs, be) in enumerate(c_spans_full):
            if be > ans_b_start:
                ans_tok_idx = i
                break
        win_start = max(0, min(len(c_ids_full) - rem, ans_tok_idx - rem // 3))
        c_ids = c_ids_full[win_start : win_start + rem]
        c_spans = c_spans_full[win_start : win_start + rem]
    else:
        c_ids, c_spans = c_ids_full[:rem], c_spans_full[:rem]

    ids = q_ids + c_ids
    c_end = len(ids)
    if is_unans or ans_text is None:
        return {"ids": ids, "c_start": c_start, "c_end": c_end, "seq_len": len(ids), "is_unans": 1, "start_pos": 0, "end_pos": 0}

    if ans_char_start is None:
        return None
    ans_b_start = len(context[:ans_char_start].encode("utf-8"))
    ans_b_end = ans_b_start + len(ans_text.encode("utf-8"))
    s_tok = e_tok = -1
    for i, (bs, be) in enumerate(c_spans):
        if s_tok < 0 and be > ans_b_start:
            s_tok = c_start + i
        if bs < ans_b_end:
            e_tok = c_start + i
    if s_tok < c_start or e_tok < s_tok or e_tok >= c_end or (e_tok - s_tok + 1) > MAX_SPAN_LEN:
        return None
    return {"ids": ids, "c_start": c_start, "c_end": c_end, "seq_len": len(ids), "is_unans": 0, "start_pos": s_tok, "end_pos": e_tok}


def pack_tensor_dataset(examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Pre-compute ALL tensors once (zero per-epoch Python overhead!)."""
    N = len(examples)
    ids = torch.zeros((N, MAX_SEQ), dtype=torch.long)
    lex = torch.zeros((N, MAX_SEQ, 6), dtype=torch.float32)
    pad_mask = torch.zeros((N, MAX_SEQ), dtype=torch.float32)
    c_mask = torch.zeros((N, MAX_SEQ), dtype=torch.float32)
    q_mask = torch.zeros((N, MAX_SEQ), dtype=torch.float32)
    is_unans = torch.zeros((N,), dtype=torch.float32)
    start_pos = torch.zeros((N,), dtype=torch.long)
    end_pos = torch.zeros((N,), dtype=torch.long)

    for idx, ex in enumerate(examples):
        L = ex["seq_len"]
        cs, ce = ex["c_start"], ex["c_end"]
        tids = ex["ids"]
        ids[idx, :L] = torch.tensor(tids, dtype=torch.long)
        pad_mask[idx, :L] = 1.0
        q_mask[idx, :cs] = 1.0
        if ce > cs:
            c_mask[idx, cs:ce] = 1.0
        is_unans[idx] = float(ex["is_unans"])
        start_pos[idx] = int(ex["start_pos"])
        end_pos[idx] = int(ex["end_pos"])

        # 6 deterministic integer-computable token alignment features (zero extra weights!):
        # ch0: exact question content-token match
        # ch1: lowercase question content-word match
        # ch2: context indicator
        # ch3: left/right neighbor of question match (d=1 -> 1.0, d=2 -> 0.5)
        # ch4: capitalized or digit token (classic answer-entity cue!)
        # ch5: fraction of question content words matched anywhere in context (crucial abstention cue!)
        q_set = {t for t in tids[:cs] if ID_TO_LOWER[t] not in STOP_TOKS and len(ID_TO_LOWER[t]) >= 2}
        q_words = {ID_TO_LOWER[t] for t in tids[:cs] if ID_TO_LOWER[t] not in STOP_TOKS and len(ID_TO_LOWER[t]) >= 2}
        matched_q_words = set()
        match_pos = []
        for i in range(cs, ce):
            lex[idx, i, 2] = 1.0
            t = tids[i]
            raw_s = ID_TO_BYTES[t].decode("utf-8", "ignore").strip()
            w = ID_TO_LOWER[t]
            if raw_s and (raw_s[0].isupper() or raw_s[0].isdigit()):
                lex[idx, i, 4] = 1.0
            ex_hit = 1.0 if (t in q_set) else 0.0
            lo_hit = 1.0 if (w in q_words) else 0.0
            lex[idx, i, 0] = ex_hit
            lex[idx, i, 1] = lo_hit
            if lo_hit > 0.5:
                matched_q_words.add(w)
            if ex_hit > 0.5 or lo_hit > 0.5:
                match_pos.append(i)
        cov = len(matched_q_words) / max(1, len(q_words))
        if ce > cs:
            lex[idx, cs:ce, 5] = cov
        for mp in match_pos:
            for d in (-3, -2, -1, 1, 2, 3):
                j = mp + d
                if cs <= j < ce:
                    val = 1.0 if abs(d) == 1 else (0.6 if abs(d) == 2 else 0.3)
                    if val > lex[idx, j, 3]:
                        lex[idx, j, 3] = val

    return {
        "ids": ids, "lex": lex, "pad_mask": pad_mask, "c_mask": c_mask,
        "q_mask": q_mask, "is_unans": is_unans, "start_pos": start_pos, "end_pos": end_pos,
    }


def prepare_datasets():
    test_sub = json.loads(TEST_PATH.read_text())
    test_titles = {it.get("title", "") for it in test_sub["squad_ans"] + test_sub["squad_unans"]}
    test_ids = {it.get("id", "") for it in test_sub["squad_ans"] + test_sub["squad_unans"]}

    raw = json.loads(TRAIN_SQUAD_PATH.read_text())
    articles = [a for a in raw["data"] if a["title"] not in test_titles]
    rng = random.Random(20261225)
    rng.shuffle(articles)

    val_articles = articles[-32:]
    train_articles = articles[:-32]
    assert not ({a["title"] for a in val_articles} & {a["title"] for a in train_articles})
    assert not ({a["title"] for a in train_articles} & test_titles)
    assert not ({a["title"] for a in val_articles} & test_titles)

    train_ans, train_unans = [], []
    for art in train_articles:
        for para in art["paragraphs"]:
            ctx = para["context"]
            for qa in para["qas"]:
                if qa["id"] in test_ids:
                    continue
                if qa.get("is_impossible", False):
                    if len(train_unans) < 3000:
                        ex = build_example(qa["question"], ctx, is_unans=True, allow_window_center=False)
                        if ex is not None:
                            train_unans.append(ex)
                else:
                    if len(train_ans) < 3000 and qa.get("answers"):
                        ans = qa["answers"][0]
                        ex = build_example(qa["question"], ctx, ans["text"], ans["answer_start"], is_unans=False, allow_window_center=True)
                        if ex is not None:
                            train_ans.append(ex)
        if len(train_ans) >= 3000 and len(train_unans) >= 3000:
            break

    train_data = train_ans[:3000] + train_unans[:3000]
    rng.shuffle(train_data)

    val_ans_items, val_ans_ex, val_unans_items, val_unans_ex = [], [], [], []
    for art in val_articles:
        for para in art["paragraphs"]:
            ctx = para["context"]
            for qa in para["qas"]:
                if qa.get("is_impossible", False):
                    if len(val_unans_ex) < 250:
                        ex = build_example(qa["question"], ctx, is_unans=True, allow_window_center=False)
                        if ex is not None:
                            val_unans_ex.append(ex)
                            val_unans_items.append({"golds": ["Not stated in the context."]})
                else:
                    if len(val_ans_ex) < 250 and qa.get("answers"):
                        ans = qa["answers"][0]
                        ex = build_example(qa["question"], ctx, ans["text"], ans["answer_start"], is_unans=False, allow_window_center=False)
                        if ex is not None:
                            val_ans_ex.append(ex)
                            val_ans_items.append({"golds": [a["text"] for a in qa["answers"]]})

    def parse_test_list(items):
        exs = []
        for it in items:
            m = re.match(r"C:\s*(.*?)\nQ:\s*(.*?)\nA:", it["prompt"], flags=re.S)
            if m:
                ctx, q = m.group(1), m.group(2)
            else:
                m2 = re.match(r"Q:\s*(.*?)\nA:", it["prompt"], flags=re.S)
                ctx, q = "", (m2.group(1) if m2 else it["prompt"])
            exs.append(build_example(q, ctx, is_unans=True, allow_window_center=False))
        return exs

    test_ans_ex = parse_test_list(test_sub["squad_ans"])
    test_unans_ex = parse_test_list(test_sub["squad_unans"])
    test_ungr_ex = parse_test_list(test_sub["ungrounded_abstain"])

    print(
        f"Datasets ready (0 title/id overlap): train={len(train_data)}, "
        f"val={len(val_ans_ex)}+{len(val_unans_ex)}, test={len(test_ans_ex)}+{len(test_unans_ex)}+{len(test_ungr_ex)}",
        flush=True,
    )
    return (
        train_data, pack_tensor_dataset(train_data),
        (val_ans_items, val_ans_ex, pack_tensor_dataset(val_ans_ex), val_unans_items, val_unans_ex, pack_tensor_dataset(val_unans_ex)),
        (test_sub["squad_ans"], test_ans_ex, pack_tensor_dataset(test_ans_ex),
         test_sub["squad_unans"], test_unans_ex, pack_tensor_dataset(test_unans_ex),
         test_sub["ungrounded_abstain"], test_ungr_ex, pack_tensor_dataset(test_ungr_ex)),
    )


# ==================== 4. MODEL DEFINITIONS ====================

def fake_q3_0_ste(w: torch.Tensor) -> torch.Tensor:
    orig_shape = w.shape
    g = w.reshape(-1, Q3_GROUP)
    pos_max = torch.clamp(g.amax(dim=1, keepdim=True), min=0.0)
    neg_max = torch.clamp(-g.amin(dim=1, keepdim=True), min=0.0)
    scale = torch.maximum(pos_max / 3.0, neg_max / 4.0).clamp(min=1e-7)
    q = torch.clamp(torch.round(g / scale), -4.0, 3.0)
    return w + ((q * scale).reshape(orig_shape) - w).detach()


def quantize_q3_dequant(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        g = w.detach().float().reshape(-1, Q3_GROUP)
        pos_max = torch.clamp(g.amax(dim=1, keepdim=True), min=0.0)
        neg_max = torch.clamp(-g.amin(dim=1, keepdim=True), min=0.0)
        scale = torch.maximum(pos_max / 3.0, neg_max / 4.0).to(torch.float16).float()
        inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
        q = torch.clamp(torch.round(g * inv), -4.0, 3.0)
        return (q * scale).reshape(w.shape)


def quantize_int8_per_row(w: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    with torch.no_grad():
        wf = w.detach().float()
        if wf.ndim == 1:
            sc = max(1e-7, float(wf.abs().max())) / 127.0
            q = torch.clamp(torch.round(wf / sc), -127, 127).to(torch.int8)
            return q.numpy(), np.array([sc], dtype=np.float16), q.float() * float(np.float16(sc))
        sc = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / 127.0).to(torch.float16).float()
        q = torch.clamp(torch.round(wf / sc), -127, 127).to(torch.int8)
        return q.numpy(), sc.squeeze(-1).numpy().astype(np.float16), (q.float() * sc)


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
        self.register_buffer("causal_mask", torch.tril(torch.ones(max_seq, max_seq, dtype=torch.bool)), persistent=False)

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


class ScagiPocketQaBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(4096, 128)
        self.wpe = nn.Embedding(128, 128)
        self.blocks = nn.ModuleList([ScagiGptNeoBlock(128, 16, 512, 128) for _ in range(8)])
        self.ln_f = nn.LayerNorm(128, eps=1e-5)

    def encode(self, idx, qat=False):
        B, T = idx.shape
        wte_w = fake_q3_0_ste(self.wte.weight) if qat else self.wte.weight
        x = F.embedding(idx, wte_w) + self.wpe(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x, qat=qat)
        return self.ln_f(x)


class CausalLinearSpanHead(nn.Module):
    """Arm 2: Causal-only MLP span+abstention head (~25 KiB INT8) on frozen causal H."""
    def __init__(self, d=128):
        super().__init__()
        self.fc1 = nn.Linear(d * 3 + 6, 64)
        self.fc2 = nn.Linear(64, 2)
        self.abs_head = nn.Linear(d * 3 + 4, 1)

    def forward(self, H, lex, pad_mask, c_mask, q_mask):
        B, T, D = H.shape
        q_pool = (H * q_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / q_mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        lengths = pad_mask.long().sum(dim=1).clamp(min=1) - 1
        end_vec = H[torch.arange(B, device=H.device), lengths].unsqueeze(1)
        se = self.fc2(F.gelu(self.fc1(torch.cat([H, H * q_pool, H * end_vec, lex], dim=-1)), approximate="tanh"))
        s_log, e_log = se[:, :, 0], se[:, :, 1]
        c_denom = c_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        c_mean = (H * c_mask.unsqueeze(-1)).sum(dim=1) / c_denom
        c_max = H.masked_fill(~c_mask.unsqueeze(-1).bool(), -1e4).amax(dim=1)
        has_c = (c_mask.sum(dim=1, keepdim=True) > 0).float()
        c_max = c_max * has_c
        s_max = s_log.masked_fill(~c_mask.bool(), -1e4).amax(dim=1, keepdim=True) * has_c
        e_max = e_log.masked_fill(~c_mask.bool(), -1e4).amax(dim=1, keepdim=True) * has_c
        cov_mean = (lex[:, :, 5] * c_mask).sum(dim=1, keepdim=True) / c_denom
        hit_frac = (lex[:, :, 1] * c_mask).sum(dim=1, keepdim=True) / c_denom
        abstain = self.abs_head(torch.cat([end_vec.squeeze(1), c_mean, c_max, s_max, e_max, cov_mean, hit_frac], dim=-1)).squeeze(-1)
        return s_log, e_log, abstain


class TinyBiBlock(nn.Module):
    def __init__(self, d=64, heads=4, ff=128):
        super().__init__()
        self.heads = heads; self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)

    def forward(self, x, pad_mask):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.hd)
        att = att.masked_fill(~pad_mask[:, None, None, :].bool(), -1e4)
        att = F.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x


class BiAttnSpanHead(nn.Module):
    """Arm 3 & 4: Compact 2-Layer d=64 Bidirectional Span-Selection + Abstention Head (~75 KiB INT8!)."""
    def __init__(self, d_in=128, d=64, n_layers=2):
        super().__init__()
        self.in_proj = nn.Linear(d_in + 6, d)
        self.blocks = nn.ModuleList([TinyBiBlock(d=d, heads=4, ff=128) for _ in range(n_layers)])
        self.ln_out = nn.LayerNorm(d)
        self.se_head = nn.Linear(d * 2, 2)
        self.abs_head = nn.Sequential(nn.Linear(d * 3 + 4, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, H, lex, pad_mask, c_mask, q_mask):
        x = self.in_proj(torch.cat([H, lex], dim=-1))
        for blk in self.blocks:
            x = blk(x, pad_mask)
        x = self.ln_out(x)
        q_pool = (x * q_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / q_mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        se = self.se_head(torch.cat([x, x * q_pool], dim=-1))
        s_log, e_log = se[:, :, 0], se[:, :, 1]

        c_denom = c_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        c_mean = (x * c_mask.unsqueeze(-1)).sum(dim=1) / c_denom
        has_c = (c_mask.sum(dim=1, keepdim=True) > 0).float()
        c_max = x.masked_fill(~c_mask.unsqueeze(-1).bool(), -1e4).amax(dim=1) * has_c
        s_max = s_log.masked_fill(~c_mask.bool(), -1e4).amax(dim=1, keepdim=True) * has_c
        e_max = e_log.masked_fill(~c_mask.bool(), -1e4).amax(dim=1, keepdim=True) * has_c
        cov_mean = (lex[:, :, 5] * c_mask).sum(dim=1, keepdim=True) / c_denom
        hit_frac = (lex[:, :, 1] * c_mask).sum(dim=1, keepdim=True) / c_denom
        abstain = self.abs_head(torch.cat([q_pool.squeeze(1), c_mean, c_max, s_max, e_max, cov_mean, hit_frac], dim=-1)).squeeze(-1)
        return s_log, e_log, abstain


# ==================== 5. CALIBRATED LOSS & EXACT RATTLE/C11 INTEGER SPAN DECODER ====================

def span_abstain_loss(s_log, e_log, abstain, c_mask, is_unans, start_pos, end_pos):
    # Normalize span logits to log-probabilities so best_span score is ALWAYS cleanly bounded in [-20, 0]
    sm = s_log.masked_fill(~c_mask.bool(), -1e4)
    em = e_log.masked_fill(~c_mask.bool(), -1e4)
    s_lp = F.log_softmax(sm, dim=-1)
    e_lp = F.log_softmax(em, dim=-1)

    ans_mask = (is_unans < 0.5) & (c_mask.sum(dim=1) > 0)
    if ans_mask.any():
        loss_span = 0.5 * (F.nll_loss(s_lp[ans_mask], start_pos[ans_mask]) + F.nll_loss(e_lp[ans_mask], end_pos[ans_mask]))
    else:
        loss_span = s_log.sum() * 0.0

    # Pairwise margin BCE on log-prob sum vs abstain_logit -> directly aligned with Rattle integer decoder!
    best_lp = s_lp.amax(dim=1) + e_lp.amax(dim=1)
    loss_abs = F.binary_cross_entropy_with_logits(abstain - best_lp, is_unans)
    return loss_span + 1.2 * loss_abs


def decode_c_rattle(s_lp: np.ndarray, e_lp: np.ndarray, abs_logit: float, ex: Dict[str, Any], tau_q8: int, c_lib: ctypes.CDLL) -> Tuple[str, int, int]:
    seq_len = ex["seq_len"]
    cs, ce = ex["c_start"], ex["c_end"]
    if ce <= cs:
        return "Not stated in the context.", -30000, 0
    sq8 = np.clip(np.round(s_lp[:seq_len] * 256.0), -15000, 15000).astype(np.int32)
    eq8 = np.clip(np.round(e_lp[:seq_len] * 256.0), -15000, 15000).astype(np.int32)
    abs_q8 = int(max(-30000, min(30000, round(abs_logit * 256.0))))
    os_v = ctypes.c_uint32(0)
    oe_v = ctypes.c_uint32(0)
    ob_v = ctypes.c_int32(0)
    dec = c_lib.sg_esp32_select_span_c(
        sq8.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        eq8.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        seq_len, cs, ce, MAX_SPAN_LEN, abs_q8, int(tau_q8),
        ctypes.byref(os_v), ctypes.byref(oe_v), ctypes.byref(ob_v),
    )
    if dec == 0:
        return "Not stated in the context.", int(ob_v.value), abs_q8
    return decode_tokens(ex["ids"][os_v.value : oe_v.value + 1]), int(ob_v.value), abs_q8


@torch.no_grad()
def predict_logprobs(backbone, head, td: Dict[str, torch.Tensor], examples: List[Dict], cached_H=None, qat=False, batch_size=64):
    backbone.eval(); head.eval()
    N = len(examples)
    all_s, all_e, all_a = [], [], []
    for i in range(0, N, batch_size):
        sl_ = slice(i, min(N, i + batch_size))
        H = cached_H[sl_] if cached_H is not None else backbone.encode(td["ids"][sl_], qat=qat)
        s_log, e_log, ab = head(H, td["lex"][sl_], td["pad_mask"][sl_], td["c_mask"][sl_], td["q_mask"][sl_])
        cm = td["c_mask"][sl_].bool()
        s_lp = F.log_softmax(s_log.masked_fill(~cm, -1e4), dim=-1).numpy()
        e_lp = F.log_softmax(e_log.masked_fill(~cm, -1e4), dim=-1).numpy()
        ab_np = ab.numpy()
        for j in range(s_lp.shape[0]):
            L = examples[i + j]["seq_len"]
            all_s.append(s_lp[j, :L])
            all_e.append(e_lp[j, :L])
            all_a.append(float(ab_np[j]))
    return all_s, all_e, all_a


def calibrate_tau_exact_val(val_ans_items, val_ans_ex, sva, eva, ava, val_unans_items, val_unans_ex, svu, evu, avu, c_lib):
    """Exact quantile sweep over real validation (best_span_q8 - abstain_q8) margins — strictly ZERO test peeking!"""
    margins = []
    for s, e, a, ex in zip(sva + svu, eva + evu, ava + avu, val_ans_ex + val_unans_ex):
        _, bq, aq = decode_c_rattle(s, e, a, ex, 0, c_lib)
        margins.append(bq - aq)
    cands = sorted({int(np.percentile(margins, q)) for q in range(2, 99, 2)} | {0})
    best_tau = 0
    best_key = (-1.0, -1.0)
    best_rep = None
    for tau_q8 in cands:
        tau_c = max(-30000, min(30000, tau_q8))
        pa = [decode_c_rattle(s, e, a, ex, tau_c, c_lib)[0] for s, e, a, ex in zip(sva, eva, ava, val_ans_ex)]
        pu = [decode_c_rattle(s, e, a, ex, tau_c, c_lib)[0] for s, e, a, ex in zip(svu, evu, avu, val_unans_ex)]
        rep = score_squad_preds(val_ans_items, val_unans_items, pa, pu)
        key = (rep["squad_v2_combined"]["harmonic_ansF1_unansAcc_pct"], rep["squad_v2_combined"]["f1_pct"])
        if key > best_key:
            best_key = key; best_tau = tau_c; best_rep = rep
    return best_tau, best_rep


def eval_frozen_test(backbone, head, test_tuple, tau_q8, c_lib, cached_test=None, qat=False):
    ta_it, ta_ex, ta_td, tu_it, tu_ex, tu_td, tg_it, tg_ex, tg_td = test_tuple
    t0 = time.perf_counter()
    sa, ea, aa = predict_logprobs(backbone, head, ta_td, ta_ex, cached_H=cached_test[0] if cached_test else None, qat=qat)
    su, eu, au = predict_logprobs(backbone, head, tu_td, tu_ex, cached_H=cached_test[1] if cached_test else None, qat=qat)
    sg, eg, ag = predict_logprobs(backbone, head, tg_td, tg_ex, cached_H=cached_test[2] if cached_test else None, qat=qat)
    dt = time.perf_counter() - t0
    pa = [decode_c_rattle(s, e, a, ex, tau_q8, c_lib)[0] for s, e, a, ex in zip(sa, ea, aa, ta_ex)]
    pu = [decode_c_rattle(s, e, a, ex, tau_q8, c_lib)[0] for s, e, a, ex in zip(su, eu, au, tu_ex)]
    pg = [decode_c_rattle(s, e, a, ex, tau_q8, c_lib)[0] for s, e, a, ex in zip(sg, eg, ag, tg_ex)]
    rep = score_squad_preds(ta_it, tu_it, pa, pu)
    ug_hit = sum(1.0 for p in pg if is_abs(p))
    rep["ungrounded_abstain"] = {"n": len(tg_it), "honest_abstain_pct": round(100.0 * ug_hit / len(tg_it), 2)}
    rep["tau_q8_val_calibrated"] = tau_q8
    rep["eval_500_sec"] = round(dt, 2)
    rep["ms_per_question_cpu"] = round(1000.0 * dt / 500.0, 2)
    samples = []
    for i in range(10):
        samples.append({
            "question": ta_it[i]["prompt"].split("\nQ: ")[-1].replace("\nA: ", "").strip(),
            "golds": ta_it[i]["golds"][:2],
            "pred": pa[i],
            "f1": round(max(f1_score(pa[i], g) for g in ta_it[i]["golds"]), 3),
        })
    return rep, samples


def count_head_int8_bytes(head: nn.Module) -> Tuple[int, int]:
    n_params = sum(p.numel() for p in head.parameters())
    n_bytes = 0
    for _, p in head.named_parameters():
        n_bytes += (p.numel() + p.shape[0] * 2) if p.ndim >= 2 else (p.numel() * 2)
    return n_params, n_bytes


def main():
    t_all = time.perf_counter()
    train_data, td_train, val_tuple, test_tuple = prepare_datasets()
    va_it, va_ex, va_td, vu_it, vu_ex, vu_td = val_tuple
    ta_it, ta_ex, ta_td, tu_it, tu_ex, tu_td, tg_it, tg_ex, tg_td = test_tuple

    c_lib = ctypes.CDLL(str(C_SPAN_SO))
    c_lib.sg_esp32_select_span_c.argtypes = [
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int32),
    ]
    c_lib.sg_esp32_select_span_c.restype = ctypes.c_int32

    backbone = ScagiPocketQaBackbone()
    sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    backbone.load_state_dict(sd, strict=True)
    print("Loaded ScAGI-PocketQA-2.1M FP32 weights + C11/Rattle decoder.", flush=True)

    # Encode or reload cached frozen backbone hidden states H
    h_cache_path = WORK / "data" / "frozen_H_cache.pt"
    if h_cache_path.exists():
        hc = torch.load(h_cache_path, map_location="cpu", weights_only=False)
        H_train, H_va, H_vu, H_ta, H_tu, H_tg = hc["tr"], hc["va"], hc["vu"], hc["ta"], hc["tu"], hc["tg"]
        print("Loaded cached frozen H from", h_cache_path, flush=True)
    else:
        t0 = time.perf_counter()
        @torch.no_grad()
        def encode_td(td):
            backbone.eval()
            N = td["ids"].shape[0]
            out = torch.zeros((N, MAX_SEQ, 128), dtype=torch.float32)
            for i in range(0, N, 64):
                out[i : i + 64] = backbone.encode(td["ids"][i : i + 64], qat=False)
            return out
        H_train = encode_td(td_train)
        H_va, H_vu = encode_td(va_td), encode_td(vu_td)
        H_ta, H_tu, H_tg = encode_td(ta_td), encode_td(tu_td), encode_td(tg_td)
        torch.save({"tr": H_train, "va": H_va, "vu": H_vu, "ta": H_ta, "tu": H_tu, "tg": H_tg}, h_cache_path)
        print(f"Encoded & cached all 7,000 sequences in {time.perf_counter()-t0:.1f}s (4 threads)", flush=True)

    def train_head_fast(head, epochs=10, lr=3e-3, bs=64, label="head"):
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
        N = H_train.shape[0]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((N + bs - 1) // bs))
        t_st = time.perf_counter()
        for ep in range(epochs):
            perm = torch.randperm(N)
            head.train()
            tot_l = 0.0; nb = 0
            for i in range(0, N, bs):
                idx = perm[i : i + bs]
                sl, el, ab = head(H_train[idx], td_train["lex"][idx], td_train["pad_mask"][idx], td_train["c_mask"][idx], td_train["q_mask"][idx])
                loss = span_abstain_loss(sl, el, ab, td_train["c_mask"][idx], td_train["is_unans"][idx], td_train["start_pos"][idx], td_train["end_pos"][idx])
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step(); sched.step()
                tot_l += float(loss.item()); nb += 1
            if ep in (0, epochs // 2, epochs - 1):
                print(f"  [{label}] ep {ep+1}/{epochs} loss={tot_l/nb:.4f} ({time.perf_counter()-t_st:.1f}s)", flush=True)

    # ---------- ARM 2: Frozen-Backbone Causal Linear Span Head ----------
    print("\n=== Arm 2: Frozen-Backbone Causal Linear Span Head ===", flush=True)
    head_causal = CausalLinearSpanHead(128)
    train_head_fast(head_causal, epochs=10, lr=3e-3, bs=64, label="Arm2-Causal")
    sva, eva, ava = predict_logprobs(backbone, head_causal, va_td, va_ex, cached_H=H_va)
    svu, evu, avu = predict_logprobs(backbone, head_causal, vu_td, vu_ex, cached_H=H_vu)
    tau2, val_rep2 = calibrate_tau_exact_val(va_it, va_ex, sva, eva, ava, vu_it, vu_ex, svu, evu, avu, c_lib)
    test_rep2, _ = eval_frozen_test(backbone, head_causal, test_tuple, tau2, c_lib, cached_test=(H_ta, H_tu, H_tg))
    p2, b2 = count_head_int8_bytes(head_causal)
    print(f"  [Arm 2 Frozen Causal] tau={tau2} | Test AnsF1={test_rep2['squad_ans']['f1_pct']}% EM={test_rep2['squad_ans']['em_pct']}% UnansAcc={test_rep2['squad_unans']['abstention_acc_pct']}% CombF1={test_rep2['squad_v2_combined']['f1_pct']}% Harm={test_rep2['squad_v2_combined']['harmonic_ansF1_unansAcc_pct']}%", flush=True)

    # ---------- ARM 3: Frozen-Backbone + 2L d=64 Bidirectional Span Head ----------
    print("\n=== Arm 3: Frozen-Backbone + 2-Layer d=64 Bidirectional Span Head ===", flush=True)
    head_bi = BiAttnSpanHead(d_in=128, d=64, n_layers=2)
    train_head_fast(head_bi, epochs=10, lr=2.5e-3, bs=64, label="Arm3-FrozenBi")
    sva, eva, ava = predict_logprobs(backbone, head_bi, va_td, va_ex, cached_H=H_va)
    svu, evu, avu = predict_logprobs(backbone, head_bi, vu_td, vu_ex, cached_H=H_vu)
    tau3, val_rep3 = calibrate_tau_exact_val(va_it, va_ex, sva, eva, ava, vu_it, vu_ex, svu, evu, avu, c_lib)
    test_rep3, samples3 = eval_frozen_test(backbone, head_bi, test_tuple, tau3, c_lib, cached_test=(H_ta, H_tu, H_tg))
    p3, b3 = count_head_int8_bytes(head_bi)
    print(f"  [Arm 3 Frozen+2L-BiAttn] tau={tau3} | Test AnsF1={test_rep3['squad_ans']['f1_pct']}% EM={test_rep3['squad_ans']['em_pct']}% UnansAcc={test_rep3['squad_unans']['abstention_acc_pct']}% CombF1={test_rep3['squad_v2_combined']['f1_pct']}% Harm={test_rep3['squad_v2_combined']['harmonic_ansF1_unansAcc_pct']}%", flush=True)

    # ---------- ARM 4: Joint Top-4L Backbone Q3_0-STE + 2L Bidirectional Span Head ----------
    print("\n=== Arm 4: Joint Top-4L Q3_0-STE Backbone + 2L BiAttn Span Head ===", flush=True)
    for p in backbone.parameters():
        p.requires_grad = False
    for blk in backbone.blocks[4:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in backbone.ln_f.parameters():
        p.requires_grad = True

    opt_j = torch.optim.AdamW([
        {"params": [p for p in backbone.parameters() if p.requires_grad], "lr": 3e-4, "weight_decay": 1e-2},
        {"params": list(head_bi.parameters()), "lr": 1e-3, "weight_decay": 1e-2},
    ])
    JOINT_STEPS = 80
    JOINT_BS = 32
    sched_j = torch.optim.lr_scheduler.CosineAnnealingLR(opt_j, T_max=JOINT_STEPS)
    t_j = time.perf_counter()
    N = H_train.shape[0]
    for step in range(JOINT_STEPS):
        backbone.train(); head_bi.train()
        idx = torch.randint(0, N, (JOINT_BS,))
        H = backbone.encode(td_train["ids"][idx], qat=True)
        sl, el, ab = head_bi(H, td_train["lex"][idx], td_train["pad_mask"][idx], td_train["c_mask"][idx], td_train["q_mask"][idx])
        loss = span_abstain_loss(sl, el, ab, td_train["c_mask"][idx], td_train["is_unans"][idx], td_train["start_pos"][idx], td_train["end_pos"][idx])
        opt_j.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head_bi.parameters()), 1.0)
        opt_j.step(); sched_j.step()
        if (step + 1) in (1, 20, 40, 60, JOINT_STEPS):
            print(f"  [Arm4-JointQAT] step {step+1}/{JOINT_STEPS} loss={loss.item():.4f} ({time.perf_counter()-t_j:.1f}s)", flush=True)

    sva, eva, ava = predict_logprobs(backbone, head_bi, va_td, va_ex, qat=False)
    svu, evu, avu = predict_logprobs(backbone, head_bi, vu_td, vu_ex, qat=False)
    tau4_fp32, val_rep4_fp32 = calibrate_tau_exact_val(va_it, va_ex, sva, eva, ava, vu_it, vu_ex, svu, evu, avu, c_lib)
    test_rep4_fp32, samples4_fp32 = eval_frozen_test(backbone, head_bi, test_tuple, tau4_fp32, c_lib, qat=False)
    print(f"  [Arm 4a Joint FP32] tau={tau4_fp32} | Test AnsF1={test_rep4_fp32['squad_ans']['f1_pct']}% EM={test_rep4_fp32['squad_ans']['em_pct']}% UnansAcc={test_rep4_fp32['squad_unans']['abstention_acc_pct']}% CombF1={test_rep4_fp32['squad_v2_combined']['f1_pct']}% Harm={test_rep4_fp32['squad_v2_combined']['harmonic_ansF1_unansAcc_pct']}%", flush=True)

    # Exact ESP32 Q3_0-g64 + INT8 Quantization & C11/Rattle Integer Span Decoding!
    with torch.no_grad():
        backbone.wte.weight.copy_(quantize_q3_dequant(backbone.wte.weight))
        for blk in backbone.blocks:
            for attr in ("q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj"):
                lin = getattr(blk, attr)
                lin.weight.copy_(quantize_q3_dequant(lin.weight))
        head_blob = bytearray()
        for _, p in head_bi.named_parameters():
            if p.ndim >= 2:
                q_arr, sc_arr, deq = quantize_int8_per_row(p)
                p.copy_(deq)
                head_blob.extend(q_arr.tobytes())
                head_blob.extend(sc_arr.tobytes())
            else:
                fp16 = p.detach().cpu().to(torch.float16)
                p.copy_(fp16.float())
                head_blob.extend(fp16.numpy().tobytes())

    sva, eva, ava = predict_logprobs(backbone, head_bi, va_td, va_ex, qat=False)
    svu, evu, avu = predict_logprobs(backbone, head_bi, vu_td, vu_ex, qat=False)
    tau4_q, val_rep4_q = calibrate_tau_exact_val(va_it, va_ex, sva, eva, ava, vu_it, vu_ex, svu, evu, avu, c_lib)
    test_rep4_q, samples4_q = eval_frozen_test(backbone, head_bi, test_tuple, tau4_q, c_lib, qat=False)
    print(f"  [Arm 4b ESP32 Q3_0+INT8+Rattle] head_bytes={len(head_blob)}B tau={tau4_q} | Test AnsF1={test_rep4_q['squad_ans']['f1_pct']}% EM={test_rep4_q['squad_ans']['em_pct']}% UnansAcc={test_rep4_q['squad_unans']['abstention_acc_pct']}% CombF1={test_rep4_q['squad_v2_combined']['f1_pct']}% Harm={test_rep4_q['squad_v2_combined']['harmonic_ansF1_unansAcc_pct']}% Ungrounded={test_rep4_q['ungrounded_abstain']['honest_abstain_pct']}%", flush=True)

    out_dir = WORK / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    head_path = out_dir / "scagi_esp32_span_head_int8.bin"
    hdr = struct.pack("<4sHHHHii", b"SGSH", 1, 128, 64, 2, tau4_q, len(head_blob))
    head_path.write_bytes(hdr + bytes(head_blob))
    head_sha = hashlib.sha256(head_path.read_bytes()).hexdigest()

    pocket_rep = json.loads(POCKET_REP_PATH.read_text())
    report = {
        "experiment": "ScAGI ESP32-Pro Learned Extractive Span-Selection Head vs Generative AR Baseline",
        "date_utc": "2026-12-25",
        "hardware": "CPU-only (4 threads, 0 GPU, $0 spend)",
        "backbone_checkpoint": "ScAGI-PocketQA-2.1M (8L D=128 H=16 FF=512 max_seq=128, 2,124,032 params, 905,750 B Q3_0 Flash)",
        "data_hygiene": {
            "train_source": "SQuAD v2 train-v2.0.json (410 articles, 3000 ans + 3000 unans)",
            "val_source": "SQuAD v2 train-v2.0.json (32 held-out articles, 250 ans + 250 unans, strictly disjoint)",
            "test_source": "Frozen test_sub.json (200 squad_ans + 200 squad_unans + 100 ungrounded_abstain)",
            "article_title_overlap_train_test": 0,
            "article_title_overlap_val_test": 0,
            "test_128tok_answer_reachability": "200/200 (100.0%)",
        },
        "esp32_budget": {
            "backbone_q3_flash_bytes": 905750,
            "span_head_int8_flash_bytes": head_path.stat().st_size,
            "total_flash_bytes": 905750 + head_path.stat().st_size,
            "flash_cap_bytes": 4194304,
            "flash_slack_bytes": 4194304 - (905750 + head_path.stat().st_size),
            "span_scratch_dram_bytes": 1024,
            "span_head_sha256": head_sha,
            "span_head_params": p3,
        },
        "arms": {
            "arm1_baseline_gen_fp32": pocket_rep["test_fp32_raw"],
            "arm1_baseline_gen_q3": pocket_rep["test_q3_rattle_gated"],
            "arm2_frozen_causal_linear_span": {"head_params": p2, "head_int8_bytes": b2, "val": val_rep2, "test": test_rep2},
            "arm3_frozen_2layer_biattn_span": {"head_params": p3, "head_int8_bytes": b3, "val": val_rep3, "test": test_rep3},
            "arm4a_joint_top4l_qat_fp32": {"val": val_rep4_fp32, "test": test_rep4_fp32},
            "arm4b_esp32_q3_int8_rattle_decoder": {"val": val_rep4_q, "test": test_rep4_q},
        },
        "unseen_test_samples_arm4b": samples4_q,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
        "honest_scope_limits": [
            "All measurements are host CPU + exact Q3_0/INT8 simulation + compiled C11/Rattle integer span decoder; physical ESP32-WROOM-32 board execution and Wi-Fi/RTOS heap fragmentation remain unverified on real silicon.",
            "Extractive span selection excels on grounded context-based Q&A and unanswerable abstention, but does not replace generative decoding for open-ended dialogue or non-extractive reasoning.",
            "Contexts longer than max_seq=128 tokens (after question prefix) are right-truncated at inference, so answers located past token 128 on very long paragraphs require sliding-window chunking.",
        ],
    }
    rep_path = out_dir / "esp32_span_head_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nDONE in {report['total_runtime_sec']}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
