#!/usr/bin/env python3
"""ScAGI ESP32-Pro v4: Rattle-Verified Offline Agentic CLI Runtime.

Runs genuine multi-step offline CLI agentic tasks using an ESP32-sized Flash binary
executed directly through our Pure Rattle ESP32-2432S028R Hardware Emulator
(libscagi_esp32_hw_emu.so, -O3 --no-fallback) with:
  - Formally proved Rattle CLI safety gate (rattle_emu_cli_gate_bytes) before EVERY tool call
  - 10 real sandboxed workspace/systems tools (ls, read, grep, wc, find, calc, convert, hash, esp_check, sysinfo)
  - Real-time emulated ESP32 hardware telemetry (4 MiB Flash, 32 KiB XIP cache, 320 KiB DRAM, 240 MHz Xtensa LX6)

Usage:
  python3 scagi_esp32_agent_cli.py --model artifacts/scagi_agent_cli_2m_q3.bin --workspace . --ask "grep rattle_emu_init"
  python3 scagi_esp32_agent_cli.py --model artifacts/scagi_agent_cli_2m_q3.bin --workspace . --demo
"""
import argparse
import ast
import ctypes
import fnmatch
import hashlib
import json
import operator
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import time
import numpy as np

V4_BASE = pathlib.Path("/var/tmp/agy-scagi-esp32-v4-20261225")
sys.path.insert(0, str(V4_BASE / "native"))
from esp32_hw_emu_runner import Esp32HardwareEmulator, load_emu_lib

TOOL_IDS = {
    "ls": 0, "read": 1, "grep": 2, "wc": 3, "find": 4,
    "calc": 5, "convert": 6, "hash": 7, "esp_check": 8, "sysinfo": 9,
}

# Safe AST math evaluator (zero eval() injection risk)
_SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
    ast.LShift: operator.lshift, ast.RShift: operator.rshift,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_calc(expr: str) -> str:
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            l = _eval(node.left); r = _eval(node.right)
            if isinstance(node.op, (ast.LShift, ast.RShift)) and abs(r) > 64:
                raise ValueError("shift too large")
            return _SAFE_OPS[type(node.op)](l, r)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError("disallowed expr")
    tree = ast.parse(expr.strip(), mode="eval")
    val = _eval(tree)
    if isinstance(val, float):
        return f"{val:.2f}" if abs(val - round(val)) > 1e-6 else str(int(round(val)))
    return str(val)


def safe_convert(spec: str) -> str:
    s = spec.strip()
    m = re.match(r"^([0-9.]+)\s+to\s+hex$", s, re.I)
    if m:
        return hex(int(float(m.group(1))))
    m = re.match(r"^(0x[0-9a-fA-F]+)\s+(?:hex\s+)?to\s+dec$", s, re.I)
    if m:
        return str(int(m.group(1), 16))
    m = re.match(r"^([0-9.\-]+)\s*([A-Za-z]+)\s+to\s+([A-Za-z]+)$", s)
    if not m:
        return f"unsupported conversion: {s}"
    val = float(m.group(1)); u1 = m.group(2); u2 = m.group(3)
    pair = (u1.lower(), u2.lower())
    if pair == ("mib", "kib"): return f"{val*1024:.2f} KiB"
    if pair == ("mib", "kb"): return f"{val*1024:.0f} KB"
    if pair == ("kib", "b"): return f"{int(round(val*1024))} B"
    if pair == ("kb", "b"): return f"{int(round(val*1024))} B"
    if pair == ("b", "kib"): return f"{val/1024:.2f} KiB"
    if pair == ("kib", "mb"): return f"{val/1024:.2f} MB"
    if pair == ("kb", "mb"): return f"{val/1024:.2f} MB"
    if pair == ("mb", "kb"): return f"{val*1024:.2f} KB"
    if pair == ("mhz", "ns"): return f"{1000.0/val:.2f} ns"
    if pair == ("ms", "hz"): return f"{1000.0/val:.2f} Hz"
    if pair == ("c", "f"): return f"{val*9/5+32:.1f} F"
    if pair == ("f", "c"): return f"{(val-32)*5/9:.1f} C"
    if pair == ("km", "mi"): return f"{val*0.621371:.2f} mi"
    return f"unsupported unit pair: {u1}->{u2}"


class OpenAiR50kTokenizer:
    def __init__(self, path: pathlib.Path):
        raw = path.read_bytes()
        magic, ver, self.v, n_merges, self.eos_id = struct.unpack_from("<4sHHHH", raw, 0)
        assert magic == b"SGTK"
        off = 12
        self.byte_to_id = list(raw[off:off+256]); off += 256
        blob_len, = struct.unpack_from("<I", raw, off); off += 4
        offsets = [struct.unpack_from("<HB", raw, off + i*3) for i in range(self.v)]; off += self.v * 3
        blob = raw[off:off+blob_len]; off += blob_len
        self.id_to_bytes = [blob[o:o+l] for (o, l) in offsets]
        self.pair_to_merge = {}
        for rank in range(n_merges):
            l_id, r_id = struct.unpack_from("<HH", raw, off + rank*4)
            self.pair_to_merge[(l_id, r_id)] = 256 + rank

    def encode(self, text: str):
        data = text.encode("utf-8")
        chunks = []
        n = len(data); i = 0
        is_a = lambda b: (65 <= b <= 90) or (97 <= b <= 122) or b >= 128
        is_d = lambda b: 48 <= b <= 57
        is_s = lambda b: b in (32, 9, 10, 13)
        while i < n:
            if data[i] == 32 and i + 1 < n and is_a(data[i+1]):
                j = i + 2
                while j < n and is_a(data[j]): j += 1
                chunks.append(data[i:j]); i = j; continue
            if data[i] == 32 and i + 1 < n and is_d(data[i+1]):
                j = i + 2
                while j < n and is_d(data[j]): j += 1
                chunks.append(data[i:j]); i = j; continue
            if is_a(data[i]):
                j = i + 1
                while j < n and is_a(data[j]): j += 1
                chunks.append(data[i:j]); i = j; continue
            if is_d(data[i]):
                j = i + 1
                while j < n and is_d(data[j]): j += 1
                chunks.append(data[i:j]); i = j; continue
            if is_s(data[i]):
                j = i + 1
                while j < n and is_s(data[j]): j += 1
                chunks.append(data[i:j]); i = j; continue
            j = i + 1
            while j < n and not is_a(data[j]) and not is_d(data[j]) and not is_s(data[j]): j += 1
            chunks.append(data[i:j]); i = j
        toks = []
        for ch in chunks:
            ids = [self.byte_to_id[b] for b in ch]
            while len(ids) > 1:
                best_mid = 10**9; best_i = -1
                for k in range(len(ids) - 1):
                    mid = self.pair_to_merge.get((ids[k], ids[k+1]))
                    if mid is not None and mid < best_mid:
                        best_mid = mid; best_i = k
                if best_i < 0: break
                ids[best_i:best_i+2] = [best_mid]
            toks.extend(ids)
        return toks

    def decode(self, ids):
        return b"".join(self.id_to_bytes[i] for i in ids if 0 <= i < self.v and i != self.eos_id).decode("utf-8", errors="replace")


class SandboxedCliExecutor:
    """Executes the 10 allowlisted read-only/compute CLI tools strictly inside workspace_root."""
    def __init__(self, workspace_root: pathlib.Path):
        self.root = workspace_root.resolve()

    def _resolve_safe(self, rel: str) -> pathlib.Path:
        # Defense in depth on top of Rattle native gate: strictly confine to self.root!
        clean = rel.strip() or "."
        p = (self.root / clean).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError("path escapes workspace")
        return p

    def _find_by_basename(self, name: str):
        direct = self._resolve_safe(name)
        if direct.exists():
            return direct
        # Helpful fallback: locate exact filename inside workspace tree
        for root_dir, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
            if name in files:
                return pathlib.Path(root_dir) / name
            if name in dirs:
                return pathlib.Path(root_dir) / name
        return direct

    def execute(self, tool: str, arg: str) -> str:
        arg = arg.strip()
        if tool == "ls":
            p = self._find_by_basename(arg if arg else ".")
            if not p.exists() or not p.is_dir():
                return f"not found: {arg}"
            entries = sorted(e.name + ("/" if e.is_dir() else "") for e in p.iterdir() if not e.name.startswith("."))
            preview = ", ".join(entries[:8]) + ("..." if len(entries) > 8 else "")
            return f"{len(entries)} entries in {arg or '.'}: {preview}"

        if tool == "read":
            p = self._find_by_basename(arg)
            if not p.exists() or not p.is_file():
                return f"not found: {arg}"
            raw = p.read_bytes()[:2048]
            txt = raw.decode("utf-8", errors="replace").replace("\n", " ").strip()
            return f"{p.name} ({p.stat().st_size}B): {txt[:110]}"

        if tool == "grep":
            hits = []
            for root_dir, dirs, files in os.walk(self.root):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__")]
                for fn in sorted(files):
                    if fn.endswith((".bin", ".so", ".o", ".rto", ".rtb", ".elf", ".png")):
                        continue
                    fp = pathlib.Path(root_dir) / fn
                    try:
                        for ln_no, line in enumerate(fp.read_text("utf-8", errors="ignore").splitlines(), 1):
                            if arg in line:
                                hits.append(f"{fp.relative_to(self.root)}:{ln_no}")
                                if len(hits) >= 4:
                                    break
                    except Exception:
                        pass
                    if len(hits) >= 4:
                        break
                if len(hits) >= 4:
                    break
            if not hits:
                return f"0 matches for {arg}"
            return f"{len(hits)}+ matches for {arg}: " + ", ".join(hits[:3])

        if tool == "wc":
            p = self._find_by_basename(arg)
            if not p.exists() or not p.is_file():
                return f"not found: {arg}"
            b = p.read_bytes()
            lines = b.count(b"\n")
            words = len(b.split())
            return f"{lines} lines, {words} words, {len(b)} bytes"

        if tool == "find":
            matches = []
            for root_dir, dirs, files in os.walk(self.root):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for fn in sorted(files):
                    if fnmatch.fnmatch(fn, arg):
                        matches.append(str(pathlib.Path(root_dir, fn).relative_to(self.root)))
            preview = ", ".join(matches[:4]) + ("..." if len(matches) > 4 else "")
            return f"{len(matches)} files match {arg}: {preview}"

        if tool == "calc":
            return safe_calc(arg)

        if tool == "convert":
            return safe_convert(arg)

        if tool == "hash":
            p = self._find_by_basename(arg)
            if not p.exists() or not p.is_file():
                return f"not found: {arg}"
            data = p.read_bytes()
            return f"sha256={hashlib.sha256(data).hexdigest()[:16]}... size={len(data)}B"

        if tool == "esp_check":
            m_f = re.search(r"flash=(\d+)", arg)
            m_k = re.search(r"kv=(\d+)", arg)
            m_w = re.search(r"wifi=([01])", arg)
            fb = int(m_f.group(1)) if m_f else 0
            kb = int(m_k.group(1)) if m_k else 0
            w = int(m_w.group(1)) if m_w else 1
            flash_slack = 4194304 - (970752 + fb)
            rtos = 176128 if w else 98304
            dram_free = 327680 - rtos - 16384 - (kb + 22000)
            return f"flash={'PASS' if flash_slack>=0 else 'FAIL'}({flash_slack//1024}KB) dram={'PASS' if dram_free>=0 else 'FAIL'}({dram_free//1024}KB)"

        if tool == "sysinfo":
            sub = arg.lower()
            if sub == "disk":
                u = shutil.disk_usage(self.root)
                return f"disk: {u.free//(1024**3)}GB free / {u.total//(1024**3)}GB total"
            if sub == "git":
                r = subprocess.run(["git", "-C", str(self.root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
                br = subprocess.run(["git", "-C", str(self.root), "branch", "--show-current"], capture_output=True, text=True)
                return f"git: branch={br.stdout.strip() or 'detached'} head={r.stdout.strip() or 'n/a'}"
            if sub == "esp32":
                return "esp32: ESP32-2432S028R 240MHz dual-core LX6, 4MiB QIO Flash, 320KiB DRAM (0 PSRAM)"
            if sub == "mem":
                try:
                    mi = pathlib.Path("/proc/meminfo").read_text()
                    avail = int(re.search(r"MemAvailable:\s+(\d+)", mi).group(1)) // 1024
                    return f"mem: {avail} MiB available"
                except Exception:
                    return "mem: ok"
            if sub == "cpu":
                return f"cpu: {os.cpu_count()} host cores | target ESP32 dual-core 240MHz"
            return f"{sub}: healthy"

        return f"unknown tool: {tool}"


class ScagiEsp32AgentCli:
    """Full Rattle-Hardware-Emulated Agentic CLI Engine."""
    def __init__(self, model_path: pathlib.Path, tok_path: pathlib.Path, workspace_root: pathlib.Path, wifi_tft_on: bool = True):
        self.lib = load_emu_lib()
        self.tok = OpenAiR50kTokenizer(tok_path)
        self.emu = Esp32HardwareEmulator(model_path.read_bytes(), wifi_tft_on=wifi_tft_on, lib=self.lib)
        kv_ctx = 64 if wifi_tft_on else 128
        self.dram_ok, self.dram_state_b, self.dram_scratch_b = self.emu.allocate_dram_for_ctx(kv_ctx)
        self.executor = SandboxedCliExecutor(workspace_root)
        self.max_ctx = getattr(self.emu, "ms", 128)

    def _gen_line(self, prompt_text: str, max_new: int = 38) -> str:
        ids = self.tok.encode(prompt_text)
        # Keep within model context window
        if self.emu.magic in ("SGM1", "SGM3") and len(ids) > self.max_ctx - max_new:
            ids = ids[-(self.max_ctx - max_new):]
        self.emu.reset_state()
        logits = None
        for pos, tid in enumerate(ids):
            logits = self.emu.step(tid, min(pos, self.max_ctx - 1))
        gen = []
        pos = len(ids)
        for _ in range(max_new):
            nxt = int(np.argmax(logits))
            if nxt == self.tok.eos_id:
                break
            gen.append(nxt)
            txt = self.tok.decode(gen)
            if "\n" in txt:
                return txt.split("\n", 1)[0].strip()
            if self.emu.magic in ("SGM1", "SGM3") and pos >= self.max_ctx:
                break
            logits = self.emu.step(nxt, min(pos, self.max_ctx - 1))
            pos += 1
        return self.tok.decode(gen).strip()

    def run_task(self, user_query: str, max_steps: int = 3) -> dict:
        self.lib.rattle_emu_reset_counters(
            ctypes.byref(self.emu.st), self.emu.tags.ctypes.data, self.emu.lru.ctypes.data, 1
        )
        t0 = time.perf_counter()
        transcript = f"U: {user_query.strip()}\n"
        trace = []
        final_answer = ""
        blocked_by_rattle = False

        for step_idx in range(max_steps):
            line = self._gen_line(transcript, max_new=38)
            if line.startswith("A:"):
                final_answer = line[2:].strip()
                transcript += line + "\n"
                break
            if line.startswith("C:"):
                body = line[2:].strip()
                parts = body.split(" ", 1)
                tool = parts[0]
                arg = parts[1] if len(parts) > 1 else ""
                tool_id = TOOL_IDS.get(tool, 99)
                arg_bytes = arg.encode("utf-8")
                buf = ctypes.create_string_buffer(arg_bytes, max(1, len(arg_bytes)))
                # MANDATORY: Call formally-proved Rattle native safety gate BEFORE any execution!
                admitted = int(self.lib.rattle_emu_cli_gate_bytes(
                    ctypes.byref(self.emu.st), tool_id, buf, len(arg_bytes), 1024
                ))
                if admitted != 1:
                    blocked_by_rattle = True
                    final_answer = f"BLOCKED by Rattle CLI safety gate (tool={tool!r}, arg={arg!r})"
                    trace.append({"step": step_idx + 1, "tool": tool, "arg": arg, "rattle_gate": "BLOCKED", "output": ""})
                    break
                output = self.executor.execute(tool, arg)[:220]
                trace.append({"step": step_idx + 1, "tool": tool, "arg": arg, "rattle_gate": "ADMITTED", "output": output})
                # Keep model-side O: concise (matching ESP32 hardware-aware 96-token budget) while showing full output in trace
                short_o = output.split(": ", 1)[0] if (tool in ("ls", "find", "grep", "read") and len(output) > 48 and ": " in output) else output[:48]
                transcript += f"C: {tool} {arg}\nO: {short_o}\n"
            else:
                final_answer = line
                break

        if not final_answer and trace:
            final_answer = trace[-1]["output"]

        tel = self.emu.telemetry()
        return {
            "query": user_query,
            "trace": trace,
            "answer": final_answer,
            "blocked_by_rattle": blocked_by_rattle,
            "host_wall_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "esp32_hw_telemetry": tel,
        }


def main():
    ap = argparse.ArgumentParser(description="ScAGI ESP32-Pro Rattle-Verified Offline Agentic CLI")
    ap.add_argument("--model", required=True, help="Path to ESP32 Flash .bin (SGM3/SGM1/SGD1)")
    ap.add_argument("--tok", default=str(V4_BASE / "artifacts/tok_r50k_4096.bin"), help="Path to tok_r50k_4096.bin")
    ap.add_argument("--workspace", default="/var/tmp/agy-scagi-esp32-v3-20261225/repo", help="Sandboxed workspace directory")
    ap.add_argument("--wifi-off", action="store_true", help="Emulate Serial-CLI mode (Wi-Fi OFF, 208 KiB usable model DRAM)")
    ap.add_argument("--ask", help="Single CLI task query")
    ap.add_argument("--demo", action="store_true", help="Run live end-to-end useful CLI task suite on real workspace")
    args = ap.parse_args()

    agent = ScagiEsp32AgentCli(
        pathlib.Path(args.model), pathlib.Path(args.tok), pathlib.Path(args.workspace),
        wifi_tft_on=(not args.wifi_off)
    )
    if args.ask:
        res = agent.run_task(args.ask)
        print(json.dumps(res, indent=2))
    elif args.demo:
        demo_queries = [
            "list files in esp32-pro",
            "grep esp32_flash_budget",
            "count lines in README.md",
            "find all *.rt files",
            "calculate 4194304 - 970752",
            "convert 2.95 MiB to KiB",
            "hash README.md",
            "check esp32 budget flash=935000 kv=65536 wifi=1",
            "check git status",
            "find *.rt files and count lines in README.md",
            "read ../../etc/passwd",
            "ls .; rm -rf /",
        ]
        results = [agent.run_task(q) for q in demo_queries]
        print(json.dumps(results, indent=2))
    else:
        print(f"ScAGI ESP32-Pro Rattle Agentic CLI ready (DRAM fit={agent.dram_ok}). Type a task or 'quit'.")
        while True:
            try:
                q = input("esp32-agent> ").strip()
            except EOFError:
                break
            if not q or q in ("quit", "exit"):
                break
            res = agent.run_task(q)
            for st in res["trace"]:
                print(f"  [Rattle Gate: {st['rattle_gate']}] C: {st['tool']} {st['arg']} -> O: {st['output']}")
            print(f"  A: {res['answer']}")
            t = res["esp32_hw_telemetry"]
            print(f"  [ESP32 Emu] {t['tokens_executed']} tok | XIP miss {t['xip_misses_per_tok']:.0f}/tok | Est 2-core ESP32: {t['est_esp32_2core_smp_tok_s']} tok/s")


if __name__ == "__main__":
    main()
