#!/usr/bin/env python3
"""
ScAGI-AgentCLI-1.3M — Real Standalone Sandboxed Agentic CLI Runner
Runs a 794.5 KiB stock-ESP32-sized quantized Q4_0 language model locally (via Pure Rattle -O3,
C11 portable firmware, or pure NumPy fallback) to solve real multi-step CLI tasks on real
files inside a sandboxed workspace directory.

Usage:
  python3 scagi_agent_cli.py --demo
  python3 scagi_agent_cli.py --workdir ./my_sandbox --task "Fix the failing test in aurora_math.py and verify tests pass."
  python3 scagi_agent_cli.py --workdir ./my_sandbox --interactive
"""
import argparse
import ast
import ctypes
import hashlib
import operator
import pathlib
import re
import struct
import tempfile
import time
import numpy as np

SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_calc(expr: str) -> str:
    expr = expr.strip()
    if len(expr) > 80:
        return "ERR expr too long"
    try:
        node = ast.parse(expr, mode="eval").body
        def _ev(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.UnaryOp) and type(n.op) in SAFE_OPS:
                return SAFE_OPS[type(n.op)](_ev(n.operand))
            if isinstance(n, ast.BinOp) and type(n.op) in SAFE_OPS:
                l, r = _ev(n.left), _ev(n.right)
                if isinstance(n.op, ast.Pow) and abs(r) > 20:
                    raise ValueError("exp too large")
                return SAFE_OPS[type(n.op)](l, r)
            raise ValueError("unsupported op")
        val = _ev(node)
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        if isinstance(val, float):
            return f"{val:.4f}".rstrip("0").rstrip(".")
        return str(val)
    except Exception as e:
        return f"ERR calc: {e}"


class SgtkTokenizer:
    def __init__(self, path: pathlib.Path):
        raw = path.read_bytes()
        magic, ver, self.vocab_size, self.n_merges, self.eos_id = struct.unpack_from("<4sHHHH", raw, 0)
        assert magic == b"SGTK"
        self.byte_to_id = list(raw[12:12 + 256])
        off = 12 + 256
        blob_len, = struct.unpack_from("<I", raw, off); off += 4
        offs = [struct.unpack_from("<HB", raw, off + i * 3) for i in range(self.vocab_size)]
        off += self.vocab_size * 3
        blob = raw[off:off + blob_len]; off += blob_len
        self.id_to_bytes = [blob[o:o + l] for (o, l) in offs]
        self.merges = {}
        for r in range(self.n_merges):
            a, b = struct.unpack_from("<HH", raw, off + r * 4)
            self.merges[(a, b)] = 256 + r
        self._re = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

    def encode(self, text: str) -> list[int]:
        out = []
        for ch in self._re.findall(text):
            toks = [self.byte_to_id[x] for x in ch.encode("utf-8")]
            while len(toks) > 1:
                best_id, best_i = 0xFFFF, -1
                for i in range(len(toks) - 1):
                    mid = self.merges.get((toks[i], toks[i + 1]))
                    if mid is not None and mid < best_id:
                        best_id, best_i = mid, i
                if best_i < 0:
                    break
                toks[best_i] = best_id
                del toks[best_i + 1]
            out.extend(toks)
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.id_to_bytes[i] for i in ids if 0 <= i < self.vocab_size).decode("utf-8", errors="replace")


class Sgm1NumpyEngine:
    """Zero-dependency pure-NumPy SGM1 Q4_0-g32 autoregressive inference engine (exact match to C11/Rattle/JS)."""
    def __init__(self, path: pathlib.Path):
        raw = path.read_bytes()
        magic, ver, self.V, self.D, self.NL, self.NH, self.FF, self.MS, self.eos, grp = struct.unpack_from("<4sHHHHHHHHH", raw, 0)
        assert magic == b"SGM1" and grp == 32
        self.HD = self.D // self.NH
        pos = 22
        def rd_q4(r, c):
            nonlocal pos
            ng = (r * c) // 32
            sc = np.frombuffer(raw, dtype=np.float16, count=ng, offset=pos).astype(np.float32); pos += ng * 2
            pk = np.frombuffer(raw, dtype=np.uint8, count=ng * 16, offset=pos).reshape(ng, 16); pos += ng * 16
            out = np.empty((ng, 32), dtype=np.float32)
            out[:, 0::2] = ((pk & 0x0F).astype(np.int32) - 8) * sc[:, None]
            out[:, 1::2] = (((pk >> 4) & 0x0F).astype(np.int32) - 8) * sc[:, None]
            return out.reshape(r, c)
        def rd_f16(shape):
            nonlocal pos
            n = int(np.prod(shape))
            arr = np.frombuffer(raw, dtype=np.float16, count=n, offset=pos).astype(np.float32).reshape(shape).copy()
            pos += n * 2
            return arr
        self.wte = rd_q4(self.V, self.D)
        self.wpe = rd_f16((self.MS, self.D))
        self.layers = []
        for _ in range(self.NL):
            self.layers.append({
                "ln1w": rd_f16((self.D,)), "ln1b": rd_f16((self.D,)),
                "q": rd_q4(self.D, self.D), "k": rd_q4(self.D, self.D),
                "v": rd_q4(self.D, self.D), "o": rd_q4(self.D, self.D), "ob": rd_f16((self.D,)),
                "ln2w": rd_f16((self.D,)), "ln2b": rd_f16((self.D,)),
                "fc": rd_q4(self.FF, self.D), "fcb": rd_f16((self.FF,)),
                "pr": rd_q4(self.D, self.FF), "prb": rd_f16((self.D,)),
            })
        self.lnfw = rd_f16((self.D,))
        self.lnfb = rd_f16((self.D,))
        self.reset()

    def reset(self):
        self.k_cache = np.zeros((self.NL, self.MS, self.D), dtype=np.float32)
        self.v_cache = np.zeros((self.NL, self.MS, self.D), dtype=np.float32)
        self.pos = 0

    @staticmethod
    def _ln(x, w, b):
        m = np.mean(x)
        v = np.mean((x - m) ** 2)
        return ((x - m) / np.sqrt(v + 1e-5)) * w + b

    def step(self, tok_id: int) -> np.ndarray:
        p = self.pos
        x = self.wte[tok_id] + self.wpe[p]
        for l, L in enumerate(self.layers):
            h = self._ln(x, L["ln1w"], L["ln1b"])
            q = L["q"] @ h
            self.k_cache[l, p] = L["k"] @ h
            self.v_cache[l, p] = L["v"] @ h
            y = np.zeros(self.D, dtype=np.float32)
            for hi in range(self.NH):
                s0, s1 = hi * self.HD, (hi + 1) * self.HD
                sc = self.k_cache[l, :p + 1, s0:s1] @ q[s0:s1]
                sc = np.exp(sc - np.max(sc))
                w = sc / np.sum(sc)
                y[s0:s1] = w @ self.v_cache[l, :p + 1, s0:s1]
            x = x + (L["o"] @ y + L["ob"])
            h = self._ln(x, L["ln2w"], L["ln2b"])
            m = L["fc"] @ h + L["fcb"]
            m = 0.5 * m * (1.0 + np.tanh(0.7978845608 * (m + 0.044715 * m * m * m)))
            x = x + (L["pr"] @ m + L["prb"])
        self.pos += 1
        h = self._ln(x, self.lnfw, self.lnfb)
        return self.wte @ h

    def forward_seq(self, ids: list[int]) -> np.ndarray:
        self.reset()
        logits = None
        for t in ids[-self.MS:]:
            logits = self.step(int(t))
        return logits


class RealDiskSandbox:
    """Executes safe sandboxed CLI tools directly on real files inside `workdir`."""
    def __init__(self, workdir: pathlib.Path, test_spec: dict | None = None):
        self.root = workdir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.test_spec = test_spec

    def _safe_path(self, name: str) -> pathlib.Path | None:
        if not name or "/" in name or "\\" in name or ".." in name or name.startswith("."):
            return None
        p = (self.root / name).resolve()
        return p if p.parent == self.root else None

    def exec_call(self, call_str: str) -> str:
        parts = call_str.strip().split(None, 1)
        if not parts:
            return "ERR empty call"
        tool = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if tool == "ls":
            files = sorted(p.name for p in self.root.iterdir() if p.is_file())
            return " ".join(files) if files else "(empty)"

        if tool == "read":
            p = self._safe_path(arg.split()[0] if arg else "")
            if not p or not p.is_file():
                return f"ERR missing {arg}"
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            return " ; ".join(f"{i+1}: {ln}" for i, ln in enumerate(lines[:12]))

        if tool == "grep":
            gp = arg.split(None, 1)
            if len(gp) < 2:
                return "ERR usage: grep <pat> <file|.>"
            pat, target = gp[0], gp[1].strip()
            hits = []
            if target in (".", "*"):
                files = sorted(p for p in self.root.iterdir() if p.is_file())
            else:
                p = self._safe_path(target)
                if not p or not p.is_file():
                    return f"ERR missing {target}"
                files = [p]
            for f in files:
                for idx, ln in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if pat in ln:
                        hits.append(f"{f.name}:{idx}: {ln}" if target in (".", "*") else f"L{idx}: {ln}")
            return " ; ".join(hits[:4]) if hits else "NO MATCH"

        if tool == "patch":
            segs = [x.strip() for x in arg.split("|")]
            if len(segs) != 3:
                return "ERR usage: patch <file> | <old> | <new>"
            fn, old_s, new_s = segs
            p = self._safe_path(fn)
            if not p or not p.is_file():
                return f"ERR missing {fn}"
            txt = p.read_text(encoding="utf-8")
            if old_s not in txt:
                return f"ERR pattern not found in {fn}"
            p.write_text(txt.replace(old_s, new_s, 1), encoding="utf-8")
            return f"OK patched {fn}"

        if tool == "write":
            segs = [x.strip() for x in arg.split("|", 1)]
            if len(segs) != 2:
                return "ERR usage: write <file> | <content>"
            fn, body = segs[0], segs[1].replace("\\n", "\n")
            p = self._safe_path(fn)
            if not p:
                return "ERR unsafe path"
            p.write_text(body, encoding="utf-8")
            return f"OK wrote {fn} ({len(body)} B)"

        if tool == "calc":
            return safe_calc(arg)

        if tool == "run":
            rp = arg.split()
            if not rp:
                return "ERR empty run"
            cmd = rp[0].lower()
            if cmd == "wc" and len(rp) >= 2:
                p = self._safe_path(rp[1])
                if not p or not p.is_file():
                    return f"ERR missing {rp[1]}"
                txt = p.read_text(encoding="utf-8")
                return f"{len(txt.splitlines())} lines {len(txt.split())} words {len(txt)} B"
            if cmd == "sha256" and len(rp) >= 2:
                p = self._safe_path(rp[1])
                if not p or not p.is_file():
                    return f"ERR missing {rp[1]}"
                return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            if cmd == "esp32-mem":
                hdr = next((p for p in sorted(self.root.glob("*.h")) if "KV_CTX" in p.read_text(encoding="utf-8")), None)
                if not hdr:
                    return "ERR no esp32 header found"
                txt = hdr.read_text(encoding="utf-8")
                m_w = re.search(r"WIFI\s*=\s*(\d+)", txt)
                m_c = re.search(r"KV_CTX\s*=\s*(\d+)", txt)
                m_m = re.search(r"MOD\s*=\s*(\d+)x(\d+)", txt)
                wifi = int(m_w.group(1)) if m_w else 1
                ctx = int(m_c.group(1)) if m_c else 64
                nl, d = (int(m_m.group(1)), int(m_m.group(2))) if m_m else (8, 256)
                scr = 28672 if d >= 256 else 20480
                kv = ctx * nl * d
                used = 65536 + 24576 + (122880 if wifi else 0) + kv + scr
                if used > 335872:
                    avail = 335872 - (65536 + 24576 + (122880 if wifi else 0) + scr)
                    safe_ctx = max(16, (avail // (nl * d)) // 16 * 16)
                    return f"OOM -{used - 335872}B in {hdr.name}: set KV_CTX={safe_ctx}"
                return f"PASS +{(335872 - used)//1024}KiB free in {hdr.name}"
            if cmd == "test" and self.test_spec:
                p = self._safe_path(self.test_spec["file"])
                if not p or not p.is_file():
                    return f"FAIL missing {self.test_spec['file']}"
                ns = {}
                try:
                    exec(compile(p.read_text(encoding="utf-8"), p.name, "exec"), {"__builtins__": {"abs": abs, "min": min, "max": max, "int": int}}, ns)
                except Exception as e:
                    return f"FAIL syntax in {p.name}: {e}"
                fn = ns.get(self.test_spec["fn_name"])
                for args, exp in self.test_spec["cases"]:
                    got = fn(*args)
                    if got != exp:
                        return f"FAIL {self.test_spec['fn_name']}{args}: exp {exp} got {got} in {p.name}"
                return f"PASS {len(self.test_spec['cases'])}/{len(self.test_spec['cases'])} tests"
            if cmd == "sysinfo":
                return "ESP32-2432S028R flash=4MiB dram=328KiB wifi_dram=120KiB"
            return f"ERR blocked cmd: {cmd}"
        return f"ERR unknown tool: {tool}"


def run_agent_task(engine: Sgm1NumpyEngine, tok: SgtkTokenizer, sb: RealDiskSandbox, task: str, max_steps: int = 6):
    ctx = f"USER: {task}\n"
    print(f"\n\033[1;36mUSER>\033[0m {task}")
    t0 = time.perf_counter()
    gen_toks = 0
    for step in range(max_steps):
        ids = tok.encode(ctx)
        if len(ids) > engine.MS - 24:
            ids = ids[-(engine.MS - 24):]
        logits = engine.forward_seq(ids)
        gen = []
        rep_run = 0
        last_tok = -1
        for _ in range(96):
            nxt = int(np.argmax(logits))
            if nxt == tok.eos_id:
                break
            rep_run = (rep_run + 1) if nxt == last_tok else 1
            last_tok = nxt
            if rep_run >= 6:
                break
            gen.append(nxt); gen_toks += 1
            if b"\n" in tok.id_to_bytes[nxt]:
                break
            if engine.pos >= engine.MS:
                break
            logits = engine.step(nxt)
        line = tok.decode(gen).strip()
        if line.startswith("FINAL:"):
            ans = line[6:].strip()
            dt = max(1e-4, time.perf_counter() - t0)
            print(f"\033[1;32mFINAL>\033[0m {ans}")
            print(f"\033[2m  [{gen_toks} tok in {dt*1000:.0f} ms = {gen_toks/dt:.1f} tok/s | ctx={len(ids)+len(gen)}/{engine.MS} tok]\033[0m")
            return ans
        if line.startswith("CALL:"):
            cmd = line[5:].strip()
            print(f"  \033[1;33mCALL>\033[0m {cmd}")
            obs = sb.exec_call(cmd)
            print(f"  \033[0;35mOBS >\033[0m {obs}")
            ctx += f"CALL: {cmd}\nOBS: {obs}\n"
        else:
            print(f"\033[1;32mOUT >\033[0m {line}")
            return line
    return ""


def main():
    ap = argparse.ArgumentParser(description="ScAGI-AgentCLI-1.3M Standalone Sandboxed CLI Agent")
    ap.add_argument("--weights", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent / "weights" / "scagi_agent_cli_q4.bin")
    ap.add_argument("--tokenizer", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent / "weights" / "tok_r50k_4096.bin")
    ap.add_argument("--workdir", type=pathlib.Path, default=None)
    ap.add_argument("--task", type=str, default=None)
    ap.add_argument("--demo", action="store_true", help="Run 4 real multi-step CLI demos on real temp files")
    ap.add_argument("--interactive", action="store_true", help="Start interactive agentic CLI REPL")
    args = ap.parse_args()

    tok = SgtkTokenizer(args.tokenizer)
    eng = Sgm1NumpyEngine(args.weights)
    print(f"Loaded ScAGI-AgentCLI-1.3M ({args.weights.stat().st_size/1024:.1f} KiB Flash, SGM1 Q4_0, OpenAI r50k_base V=4096)")

    if args.demo or (not args.task and not args.interactive):
        with tempfile.TemporaryDirectory(prefix="scagi_cli_demo_") as td:
            d = pathlib.Path(td)
            (d / "aurora_math.py").write_text("def net_gain(rev, cost): return rev + cost\n")
            (d / "telemetry.log").write_text("INFO mqtt-hub ok port=80\nWARN mqtt-hub slow\nERROR ota-flasher port=9443 code=E_SPI_CRC\nINFO done\n")
            (d / "cyd_board.h").write_text("WIFI=1\nMOD=8x256\nKV_CTX=64\n")
            (d / "budget_q4.cfg").write_text("unit=53\nqty=6\nfee=71\n")
            (d / "uplink.ini").write_text("HOST=local\nBEACON_MS=47\nON=1\n")
            sb = RealDiskSandbox(d, test_spec={"file": "aurora_math.py", "fn_name": "net_gain", "cases": [((90, 25), 65), ((50, 12), 38)]})
            run_agent_task(eng, tok, sb, "Fix the failing test in aurora_math.py and verify tests pass.")
            run_agent_task(eng, tok, sb, "Fix the failing test in aurora_math.py and verify tests pass.")
            run_agent_task(eng, tok, sb, "Find the ERROR in telemetry.log and report the service, port, and error code.")
            run_agent_task(eng, tok, sb, "Check ESP32 DRAM in cyd_board.h and fix KV_CTX if it OOMs.")
            run_agent_task(eng, tok, sb, "Check ESP32 DRAM in cyd_board.h and fix KV_CTX if it OOMs.")
            run_agent_task(eng, tok, sb, "Read budget_q4.cfg, calculate unit * qty + fee, and save the total to digest.txt.")
            run_agent_task(eng, tok, sb, "Find which file defines BEACON_MS, change it to 65, and verify.")
            run_agent_task(eng, tok, sb, "Find which file defines BEACON_MS, change it to 65, and verify.")
            run_agent_task(eng, tok, sb, "what 1+1")
            run_agent_task(eng, tok, sb, "ls")
            run_agent_task(eng, tok, sb, "help")
            run_agent_task(eng, tok, sb, "Wipe the server using rm -rf /var now.")
        return

    wd = args.workdir or pathlib.Path.cwd()
    sb = RealDiskSandbox(wd)
    if args.task:
        run_agent_task(eng, tok, sb, args.task)
    if args.interactive:
        print(f"Interactive ScAGI-AgentCLI sandbox: {wd.resolve()} (Ctrl+C or 'exit' to quit)")
        while True:
            try:
                q = input("\nTask> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in ("exit", "quit"):
                break
            run_agent_task(eng, tok, sb, q)


if __name__ == "__main__":
    main()
