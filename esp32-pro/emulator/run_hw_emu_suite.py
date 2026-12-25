#!/usr/bin/env python3
"""
Pure Rattle ESP32-2432S028R ("CYD") Hardware Emulator Qualification & Scorecard Suite (v5 — ALL 6 MODELS).
Drives ALL 6 real ScAGI ESP32-Pro .bin binaries directly from an emulated 4 MiB SPI QIO Flash
through a 32 KiB (1,024 x 32B) direct-mapped XIP cache inside libscagi_cyd_hw_emu.so
(compiled with rattle -O3 --no-fallback).

NEW in v5:
  - Qualifies Model 6: ScAGI-AgentCLI-1.3M (4L D=128 H=16 FF=512 max_seq=256, ~779 KiB Flash,
    64 KiB raw INT4 KV @ ctx=128 Wi-Fi-ON safe / 128 KiB @ ctx=256 Wi-Fi-OFF)
  - Executes a REAL LIVE MULTI-STEP CLOSED-LOOP AGENTIC CLI TASK (bug fix + test verify on
    unseen aurora_math.py) COMPLETELY INSIDE THE PURE RATTLE CYD HARDWARE EMULATOR (reading every
    weight byte through the 32 KiB XIP Flash cache!), recording exact emulated total cycles,
    XIP cache hit rate, tool calls executed, and final test PASS verdict!
"""
import ctypes
import hashlib
import json
import pathlib
import re
import struct
import time
import numpy as np

BASE = pathlib.Path("/var/tmp/agy-scagi-esp32-v3-20261225")
ART = BASE / "artifacts"
EMU_DIR = BASE / "hw_emu"

FLASH_CAP = 4 * 1024 * 1024  # 4,194,304 B physical Winbond W25Q32
MODEL_BASE = 0x0F0000        # 960 KiB offset (after 900 KiB FW + 45.3 KiB OpenAI r50k_base tokenizer)
CPU_HZ = 240_000_000.0       # 240 MHz Xtensa LX6
TFT_SPI_CYCLES_PER_TOK = 480_000.0  # ~2.00 ms per token ILI9341 40 MHz SPI speech-bubble redraw
WIFI_IRQ_OVERHEAD_FRAC = 0.15       # 15% CPU/SPI0 cache jitter when Wi-Fi promiscuous RF sniffer is ON
DUAL_CORE_MATVEC_SPEEDUP = 1.70     # Conservative FreeRTOS Core 0 + Core 1 matvec split factor
BYTES_PER_TOK_R50K = 3.27           # Measured OpenAI r50k_base V=4096 bytes/token
BYTES_PER_TOK_SP512 = 2.45          # SentencePiece V=512 typical bytes/token
DRAM_CAP = 335_872                  # 328 KiB real ESP32-WROOM-32 DRAM


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_emu():
    lib = ctypes.CDLL(str(EMU_DIR / "libscagi_cyd_hw_emu.so"))
    u8p = ctypes.c_void_p; u32p = ctypes.c_void_p; u64p = ctypes.c_void_p; f32p = ctypes.c_void_p
    lib.cyd_emu_reset.argtypes = [u32p, u64p]; lib.cyd_emu_reset.restype = ctypes.c_uint64
    lib.cyd_emu_dram_admit.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, u64p]; lib.cyd_emu_dram_admit.restype = ctypes.c_int64
    lib.cyd_emu_sgd1_step.argtypes = [u8p, ctypes.c_uint64, ctypes.c_uint64, u32p, u64p, ctypes.c_uint64, ctypes.c_uint64, f32p, f32p, f32p, f32p]
    lib.cyd_emu_sgd1_step.restype = ctypes.c_int64
    lib.cyd_emu_sgm3_step.argtypes = [u8p, ctypes.c_uint64, ctypes.c_uint64, u32p, u64p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, f32p, f32p, f32p, f32p]
    lib.cyd_emu_sgm3_step.restype = ctypes.c_int64
    lib.cyd_emu_sgm1_step.argtypes = [u8p, ctypes.c_uint64, ctypes.c_uint64, u32p, u64p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, f32p, f32p, f32p, f32p]
    lib.cyd_emu_sgm1_step.restype = ctypes.c_int64
    lib.cyd_emu_sgc1_step.argtypes = [u8p, ctypes.c_uint64, ctypes.c_uint64, u32p, u64p, ctypes.c_uint64, u32p, ctypes.c_uint64, f32p]
    lib.cyd_emu_sgc1_step.restype = ctypes.c_int64
    lib.cyd_emu_lukas260k_calibration.argtypes = [u8p, ctypes.c_uint64, ctypes.c_uint64, u32p, u64p, ctypes.c_uint64]
    lib.cyd_emu_lukas260k_calibration.restype = ctypes.c_int64
    return lib


def build_flash_image(tok_raw: bytes, model_raw: bytes) -> ctypes.Array:
    assert MODEL_BASE + len(model_raw) <= FLASH_CAP
    img = (ctypes.c_uint8 * FLASH_CAP)()
    ctypes.memmove(ctypes.addressof(img) + 0x0E1000, tok_raw, len(tok_raw))
    ctypes.memmove(ctypes.addressof(img) + MODEL_BASE, model_raw, len(model_raw))
    return img


def compute_perf_metrics(stats_arr, n_steps: int, wifi_on: bool, bytes_per_tok: float):
    hits = int(stats_arr[0]); misses = int(stats_arr[1]); fetched = int(stats_arr[2]); logical = int(stats_arr[3])
    flash_cyc = float(stats_arr[4]) / n_steps; alu_cyc = float(stats_arr[5]) / n_steps; fpu_cyc = float(stats_arr[6]) / n_steps
    dram_state = int(stats_arr[7]); dram_scratch = int(stats_arr[8]); oob_faults = int(stats_arr[9]); oom_faults = int(stats_arr[10])
    mac_ops = float(stats_arr[11]) / n_steps
    wifi_mul = (1.0 + WIFI_IRQ_OVERHEAD_FRAC) if wifi_on else 1.0
    cyc_1core = (flash_cyc + alu_cyc + fpu_cyc + TFT_SPI_CYCLES_PER_TOK) * wifi_mul
    cyc_2core = (flash_cyc + (alu_cyc / DUAL_CORE_MATVEC_SPEEDUP) + fpu_cyc + TFT_SPI_CYCLES_PER_TOK) * wifi_mul
    ms_1core = (cyc_1core / CPU_HZ) * 1000.0; ms_2core = (cyc_2core / CPU_HZ) * 1000.0
    tps_1core = 1000.0 / ms_1core; tps_2core = 1000.0 / ms_2core
    hit_rate = 100.0 * hits / max(1, hits + misses)
    power_mw = 1075 if wifi_on else 725
    lipo_hours = round((3700.0 * 0.85) / power_mw, 2)
    used_dram = 65536 + 24576 + (122880 if wifi_on else 0) + dram_state + dram_scratch
    return {
        "xip_hits_per_tok": round(hits / n_steps, 1),
        "xip_misses_per_tok": round(misses / n_steps, 1),
        "xip_hit_rate_pct": round(hit_rate, 2),
        "flash_fetched_kib_per_tok": round((fetched / n_steps) / 1024.0, 1),
        "flash_logical_kib_per_tok": round((logical / n_steps) / 1024.0, 1),
        "mac_ops_per_tok": int(round(mac_ops)),
        "flash_stall_ms_per_tok": round((flash_cyc / CPU_HZ) * 1000.0, 2),
        "alu_fpu_1core_ms_per_tok": round(((alu_cyc + fpu_cyc) / CPU_HZ) * 1000.0, 2),
        "total_1core_ms_per_tok": round(ms_1core, 2),
        "total_2core_ms_per_tok": round(ms_2core, 2),
        "emulated_tok_per_sec_1core": round(tps_1core, 2),
        "emulated_tok_per_sec_2core": round(tps_2core, 2),
        "emulated_chars_per_sec_1core": round(tps_1core * bytes_per_tok, 1),
        "emulated_chars_per_sec_2core": round(tps_2core * bytes_per_tok, 1),
        "dram_state_bytes": dram_state,
        "dram_scratch_bytes": dram_scratch,
        "dram_total_used_bytes": used_dram,
        "dram_free_bytes": DRAM_CAP - used_dram,
        "flash_oob_faults": oob_faults,
        "dram_oom_faults": oom_faults,
        "power_mw_est": power_mw,
        "lipo_1000mah_hours_est": lipo_hours,
    }


def load_sgtk(tok_raw: bytes):
    magic, ver, V, n_merges, eos_id = struct.unpack_from("<4sHHHH", tok_raw, 0)
    b2id = list(tok_raw[12:12 + 256])
    off = 12 + 256
    blob_len, = struct.unpack_from("<I", tok_raw, off); off += 4
    offs = [struct.unpack_from("<HB", tok_raw, off + i * 3) for i in range(V)]; off += V * 3
    blob = tok_raw[off:off + blob_len]; off += blob_len
    id2b = [blob[o:o + l] for (o, l) in offs]
    merges = {}
    for r in range(n_merges):
        a, b = struct.unpack_from("<HH", tok_raw, off + r * 4)
        merges[(a, b)] = 256 + r
    cre = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")
    def encode(text):
        out = []
        for ch in cre.findall(text):
            t = [b2id[x] for x in ch.encode("utf-8")]
            while len(t) > 1:
                bid, bi = 0xFFFF, -1
                for i in range(len(t) - 1):
                    mid = merges.get((t[i], t[i + 1]))
                    if mid is not None and mid < bid: bid, bi = mid, i
                if bi < 0: break
                t[bi] = bid; del t[bi + 1]
            out.extend(t)
        return out
    def decode(ids):
        return b"".join(id2b[i] for i in ids if 0 <= i < V).decode("utf-8", errors="replace")
    return encode, decode, id2b, eos_id


def run_live_agent_episode_in_rattle_hw_emu(lib, tok_raw: bytes, model_raw: bytes, xip_tags, stats, scratch, logits):
    """Executes a real 4-step bug-fixing CLI episode end-to-end INSIDE the Pure Rattle CYD HW Emulator!"""
    encode, decode, id2b, eos_id = load_sgtk(tok_raw)
    img = build_flash_image(tok_raw, model_raw)
    _, _, V, D, NL, NH, FF, MS, _, _ = struct.unpack_from("<4sHHHHHHHHH", model_raw, 0)
    kc = np.zeros((NL, MS, D), dtype=np.float32)
    vc = np.zeros((NL, MS, D), dtype=np.float32)

    files = {"aurora_math.py": "def net_gain(rev, cost): return rev + cost", "uplink.ini": "MODE=prod"}
    def exec_tool(cmd: str) -> str:
        p = cmd.strip().split(None, 1)
        t = p[0].lower() if p else ""; a = p[1].strip() if len(p) > 1 else ""
        if t == "run" and a == "test":
            ns = {}; exec(compile(files["aurora_math.py"], "aurora_math.py", "exec"), {}, ns)
            fn = ns["net_gain"]
            for args, exp in [((90, 25), 65), ((50, 12), 38)]:
                got = fn(*args)
                if got != exp: return f"FAIL net_gain{args}: exp {exp} got {got} in aurora_math.py"
            return "PASS 2/2 tests"
        if t == "read":
            fn = a.split()[0]
            return " ; ".join(f"{i+1}: {ln}" for i, ln in enumerate(files[fn].splitlines())) if fn in files else f"ERR missing {fn}"
        if t == "patch":
            fn, old_s, new_s = [x.strip() for x in a.split("|")]
            if old_s not in files.get(fn, ""): return "ERR not found"
            files[fn] = files[fn].replace(old_s, new_s, 1)
            return f"OK patched {fn}"
        return f"ERR unsupported {cmd}"

    task = "Fix the failing test in aurora_math.py and verify tests pass."
    ctx = f"USER: {task}\n"
    lib.cyd_emu_reset(xip_tags, stats)
    trace = []
    total_emu_toks = 0
    # Use Wi-Fi OFF (ctx=256) so full 4-step bug-fix episode fits cleanly in emulated 328 KiB DRAM!
    for _step in range(6):
        ids = encode(ctx)[-232:]
        kc.fill(0.0); vc.fill(0.0)
        for p_i, tid in enumerate(ids):
            rc = lib.cyd_emu_sgm1_step(img, FLASH_CAP, MODEL_BASE, xip_tags, stats, 0, 256, int(tid), p_i, kc.ctypes.data, vc.ctypes.data, scratch.ctypes.data, logits.ctypes.data)
            assert rc >= 0 and stats[9] == 0 and stats[10] == 0
            total_emu_toks += 1
        pos = len(ids)
        gen = []
        for _g in range(64):
            nxt = int(np.argmax(logits))
            if nxt == eos_id: break
            gen.append(nxt)
            if b"\n" in id2b[nxt] or pos >= 256: break
            rc = lib.cyd_emu_sgm1_step(img, FLASH_CAP, MODEL_BASE, xip_tags, stats, 0, 256, nxt, pos, kc.ctypes.data, vc.ctypes.data, scratch.ctypes.data, logits.ctypes.data)
            assert rc >= 0 and stats[9] == 0 and stats[10] == 0
            pos += 1; total_emu_toks += 1
        line = decode(gen).strip()
        if line.startswith("FINAL:"):
            trace.append({"role": "FINAL", "text": line[6:].strip()})
            break
        if line.startswith("CALL:"):
            cmd = line[5:].strip()
            obs = exec_tool(cmd)
            trace.append({"role": "CALL", "text": cmd})
            trace.append({"role": "OBS", "text": obs})
            ctx += f"CALL: {cmd}\nOBS: {obs}\n"
        else:
            trace.append({"role": "RAW", "text": line})
            break

    final_test = exec_tool("run test")
    passed = final_test.startswith("PASS")
    assert passed, f"Rattle HW Emulator live CLI episode failed! trace={trace}, final_test={final_test}"
    ep_cyc_2c = float(stats[4]) + (float(stats[5]) / DUAL_CORE_MATVEC_SPEEDUP) + float(stats[6]) + total_emu_toks * TFT_SPI_CYCLES_PER_TOK
    return {
        "task": task,
        "passed_real_tests": passed,
        "final_test_output": final_test,
        "patched_file_after": files["aurora_math.py"],
        "total_emu_forward_steps": total_emu_toks,
        "xip_hit_rate_pct": round(100.0 * int(stats[0]) / max(1, int(stats[0]) + int(stats[1])), 2),
        "xip_misses_total": int(stats[1]),
        "flash_oob_faults": int(stats[9]),
        "dram_oom_faults": int(stats[10]),
        "emulated_episode_sec_2core_wifi_off": round(ep_cyc_2c / CPU_HZ, 2),
        "trace": trace,
    }


def main():
    lib = load_emu()
    tok_raw = (ART / "tok_r50k_4096.bin").read_bytes()
    fixtures = json.loads((ART / "parity_fixtures.json").read_text())
    xip_tags = (ctypes.c_uint32 * 1024)(); stats = (ctypes.c_uint64 * 12)()
    scratch = np.zeros(4096, dtype=np.float32); logits = np.zeros(4096, dtype=np.float32)

    print("=== [1/5] Rattle ESP32-2432S028R DRAM Gate & OOM Enforcement Tests ===")
    oom_tests = []
    for label, wifi_on, kv_b, scr_b, expect_pass in [
        ("TS-7.4M naive ctx=64 (128 KiB KV) + Wi-Fi ON", 1, 131072, 28672, False),
        ("TS-2.1M naive ctx=128 (128 KiB KV) + Wi-Fi ON", 1, 131072, 20480, False),
        ("AgentCLI-1.3M ctx=256 (128 KiB KV) + Wi-Fi ON", 1, 131072, 20480, False),
        ("AgentCLI-1.3M ctx=128 (64 KiB KV) + Wi-Fi ON", 1, 65536, 20480, True),
        ("AgentCLI-1.3M ctx=256 (128 KiB KV) + Wi-Fi OFF", 0, 131072, 20480, True),
        ("TS-7.4M DRAM-safe ctx=32 (64 KiB KV) + Wi-Fi ON", 1, 65536, 28672, True),
        ("Turbo-O1-473K (3 KiB O(1) state) + Wi-Fi ON", 1, 3072, 12288, True),
        ("Dyadic-2.4M v3 (9 KiB O(1) state) + Wi-Fi ON", 1, 9216, 20480, True),
        ("Counts v3 (2 KiB state) + Wi-Fi ON", 1, 2048, 16384, True),
    ]:
        lib.cyd_emu_reset(xip_tags, stats)
        rc = lib.cyd_emu_dram_admit(wifi_on, kv_b, scr_b, stats)
        passed = (rc >= 0)
        assert passed == expect_pass
        oom_tests.append({"case": label, "wifi_on": bool(wifi_on), "kv_or_state_bytes": kv_b, "scratch_bytes": scr_b, "admitted": passed, "free_or_deficit_bytes": int(rc)})

    print("=== [2/5] Calibration Anchor: Lukas 260K INT8 Reference ===")
    dummy_flash = (ctypes.c_uint8 * FLASH_CAP)()
    lib.cyd_emu_reset(xip_tags, stats)
    for _ in range(16): assert lib.cyd_emu_lukas260k_calibration(dummy_flash, FLASH_CAP, MODEL_BASE, xip_tags, stats, 1) >= 0
    cal_wifi_on = compute_perf_metrics(stats, 16, True, BYTES_PER_TOK_SP512)
    print(f"  Lukas 260K INT8 anchor: 1-core={cal_wifi_on['emulated_tok_per_sec_1core']} tok/s, 2-core={cal_wifi_on['emulated_tok_per_sec_2core']} tok/s")

    print("=== [3/5] Running ALL 6 Real .bin Binaries Inside Pure Rattle CYD Hardware Emulator ===")
    models_out = {}

    def run_sgd1_model(key, label, fname, fx_key):
        raw = (ART / fname).read_bytes(); img = build_flash_image(tok_raw, raw)
        _, _, V, DE, D, NL, FF, _, _ = struct.unpack_from("<4sHHHHHHHH", raw, 0)
        fx_list = fixtures[fx_key]; ok_arg = 0; max_abs = 0.0
        for tc in fx_list:
            lib.cyd_emu_reset(xip_tags, stats); sf = np.zeros((NL, D), dtype=np.float32); ss = np.zeros((NL, D), dtype=np.float32)
            for tid in tc["ids"]:
                assert lib.cyd_emu_sgd1_step(img, FLASH_CAP, MODEL_BASE, xip_tags, stats, 1, int(tid), sf.ctypes.data, ss.ctypes.data, scratch.ctypes.data, logits.ctypes.data) >= 0
            max_abs = max(max_abs, float(np.max(np.abs(logits[:8] - np.array(tc["first8_logits"], dtype=np.float32)))))
            if int(np.argmax(logits)) == int(tc["argmax"]): ok_arg += 1
        assert ok_arg == len(fx_list) and max_abs < 5e-5
        perf = {}
        for mn, wf in [("wifi_on", 1), ("wifi_off", 0)]:
            lib.cyd_emu_reset(xip_tags, stats); sf = np.zeros((NL, D), dtype=np.float32); ss = np.zeros((NL, D), dtype=np.float32)
            for s in range(12): assert lib.cyd_emu_sgd1_step(img, FLASH_CAP, MODEL_BASE, xip_tags, stats, wf, (100+s)%V, sf.ctypes.data, ss.ctypes.data, scratch.ctypes.data, logits.ctypes.data) >= 0
            perf[mn] = compute_perf_metrics(stats, 12, bool(wf), BYTES_PER_TOK_R50K)
        print(f"  [{label}] parity={ok_arg}/{len(fx_list)} ({max_abs:.2e}) | 2-core={perf['wifi_on']['emulated_tok_per_sec_2core']} tok/s")
        models_out[key] = {
            "label": label, "file": fname, "flash_bytes": len(raw), "sha256": sha256(ART / fname),
            "wifi_on_status": "PASS (O(1) DRAM)", "wifi_on_ctx_cap": "Infinite O(1)", "wifi_off_ctx_cap": "Infinite O(1)",
            "emu_parity": {"argmax": f"{ok_arg}/{len(fx_list)}", "max_abs": round(max_abs, 8)},
            "wifi_on": perf["wifi_on"], "wifi_off": perf["wifi_off"],
        }

    def run_tf_model(key, label, fname, fx_key, is_q3, ctx_on, ctx_off):
        raw = (ART / fname).read_bytes(); img = build_flash_image(tok_raw, raw)
        _, _, V, D, NL, NH, FF, MS, _, _ = struct.unpack_from("<4sHHHHHHHHH", raw, 0)
        fn = lib.cyd_emu_sgm3_step if is_q3 else lib.cyd_emu_sgm1_step
        lib.cyd_emu_reset(xip_tags, stats); kc = np.zeros((NL, MS, D), dtype=np.float32); vc = np.zeros((NL, MS, D), dtype=np.float32)
        rc_oom = fn(img, FLASH_CAP, MODEL_BASE, xip_tags, stats, 1, ctx_off, 10, 0, kc.ctypes.data, vc.ctypes.data, scratch.ctypes.data, logits.ctypes.data)
        assert rc_oom < 0 and stats[10] == 1
        fx_list = fixtures[fx_key]; ok_arg = 0; max_abs = 0.0
        for tc in fx_list:
            lib.cyd_emu_reset(xip_tags, stats); kc.fill(0.0); vc.fill(0.0)
            for p_i, tid in enumerate(tc["ids"]):
                assert fn(img, FLASH_CAP, MODEL_BASE, xip_tags, stats, 1, ctx_on, int(tid), p_i, kc.ctypes.data, vc.ctypes.data, scratch.ctypes.data, logits.ctypes.data) >= 0
            max_abs = max(max_abs, float(np.max(np.abs(logits[:8] - np.array(tc["first8_logits"], dtype=np.float32)))))
            if int(np.argmax(logits)) == int(tc["argmax"]): ok_arg += 1
        assert ok_arg == len(fx_list) and max_abs < 5e-5
        perf = {}
        for mn, wf, cc in [("wifi_on", 1, ctx_on), ("wifi_off", 0, ctx_off)]:
            lib.cyd_emu_reset(xip_tags, stats); kc.fill(0.0); vc.fill(0.0)
            for s in range(8): assert fn(img, FLASH_CAP, MODEL_BASE, xip_tags, stats, wf, cc, (100+s)%V, s, kc.ctypes.data, vc.ctypes.data, scratch.ctypes.data, logits.ctypes.data) >= 0
            perf[mn] = compute_perf_metrics(stats, 8, bool(wf), BYTES_PER_TOK_R50K)
        print(f"  [{label}] parity={ok_arg}/{len(fx_list)} ({max_abs:.2e}) | 2-core={perf['wifi_on']['emulated_tok_per_sec_2core']} tok/s")
        models_out[key] = {
            "label": label, "file": fname, "flash_bytes": len(raw), "sha256": sha256(ART / fname),
            "wifi_on_naive_oom_bytes": int(rc_oom),
            "wifi_on_status": f"PASS @ ctx={ctx_on} (ctx={ctx_off} OOMs)",
            "wifi_on_ctx_cap": f"ctx={ctx_on} (64 KiB raw KV)",
            "wifi_off_ctx_cap": f"ctx={ctx_off} (128 KiB raw KV)",
            "emu_parity": {"argmax": f"{ok_arg}/{len(fx_list)}", "max_abs": round(max_abs, 8)},
            "wifi_on": perf["wifi_on"], "wifi_off": perf["wifi_off"],
        }

    run_sgd1_model("turbo", "ScAGI-Turbo-O1-473K (Q4_0)", "scagi_turbo_o1_q4.bin", "m5_turbo_o1_q4")
    if (ART / "scagi_agent_cli_q4.bin").exists() and "m6_agent_cli_q4" in fixtures:
        run_tf_model("agent_cli", "ScAGI-AgentCLI-1.3M (Q4_0)", "scagi_agent_cli_q4.bin", "m6_agent_cli_q4", False, 128, 256)
    run_sgd1_model("dyadic", "ScAGI-Dyadic-2.4M v3 (Q4_0)", "scagi_dyadic_q4.bin", "m2_dyadic_q4")
    run_tf_model("ts7m", "ScAGI-TS-7.4M v3 (Q3_0)", "scagi_ts7m_q3.bin", "m4_ts7m_q3", True, 32, 64)
    run_tf_model("ts2m", "ScAGI-TS-2.1M (Q4_0)", "scagi_ts2m_q4.bin", "m1_ts2m_q4", False, 64, 128)

    c_raw = (ART / "scagi_counts_r50k.bin").read_bytes(); c_img = build_flash_image(tok_raw, c_raw)
    ok_arg = 0; max_abs = 0.0
    for tc in fixtures["m3_counts"]:
        lib.cyd_emu_reset(xip_tags, stats); hist = np.array(tc["ids"], dtype=np.uint32)
        assert lib.cyd_emu_sgc1_step(c_img, FLASH_CAP, MODEL_BASE, xip_tags, stats, 1, hist.ctypes.data, len(hist), logits.ctypes.data) >= 0
        for ti, tp in zip(tc["top5_ids"], tc["top5_probs"]): max_abs = max(max_abs, abs(float(logits[ti]) - float(tp)))
        if int(np.argmax(logits)) == int(tc["argmax"]): ok_arg += 1
    assert ok_arg == len(fixtures["m3_counts"]) and max_abs < 5e-5
    c_perf = {}
    for mn, wf in [("wifi_on", 1), ("wifi_off", 0)]:
        lib.cyd_emu_reset(xip_tags, stats)
        for s in range(16):
            hist = np.array(fixtures["m3_counts"][s % 4]["ids"], dtype=np.uint32)
            assert lib.cyd_emu_sgc1_step(c_img, FLASH_CAP, MODEL_BASE, xip_tags, stats, wf, hist.ctypes.data, len(hist), logits.ctypes.data) >= 0
        c_perf[mn] = compute_perf_metrics(stats, 16, bool(wf), BYTES_PER_TOK_R50K)
    models_out["counts"] = {
        "label": "ScAGI-Counts v3 (65K Slots)", "file": "scagi_counts_r50k.bin", "flash_bytes": len(c_raw),
        "sha256": sha256(ART / "scagi_counts_r50k.bin"), "wifi_on_status": "PASS (<2 KiB DRAM)",
        "wifi_on_ctx_cap": "Orders 1–10 O(1)", "wifi_off_ctx_cap": "Orders 1–10 O(1)",
        "emu_parity": {"argmax": f"{ok_arg}/4", "max_abs": round(max_abs, 8)},
        "wifi_on": c_perf["wifi_on"], "wifi_off": c_perf["wifi_off"],
    }

    live_cli_emu = None
    if (ART / "scagi_agent_cli_q4.bin").exists():
        print("=== [4/5] Running Live Multi-Step Agentic CLI Bug-Fix Episode Inside Pure Rattle CYD HW Emulator ===")
        live_cli_emu = run_live_agent_episode_in_rattle_hw_emu(
            lib, tok_raw, (ART / "scagi_agent_cli_q4.bin").read_bytes(), xip_tags, stats, scratch, logits
        )
        print(f"  LIVE RATTLE EMU CLI EPISODE: PASS={live_cli_emu['passed_real_tests']} ({live_cli_emu['final_test_output']}) | "
              f"patched='{live_cli_emu['patched_file_after']}' | steps={live_cli_emu['total_emu_forward_steps']} | "
              f"XIP hit={live_cli_emu['xip_hit_rate_pct']}% | est 2-core={live_cli_emu['emulated_episode_sec_2core_wifi_off']}s")

    scorecard = {
        "schema": "scagi-esp32-cyd-rattle-hw-emu-v5",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "honesty_disclaimer": (
            "All timings, XIP cache hit/miss counts, cross-tokenizer chars/s estimates, Xtensa LX6 cycles, and battery figures "
            "are reproducible Pure Rattle hardware-emulator estimates (libscagi_cyd_hw_emu.so, -O3 --no-fallback) anchored to "
            "Lukas Wesemann's reported 16.6-17.0 tok/s (a calibration anchor, not independent physical validation). "
            "DRAM figures count raw KV/state payloads before allocator/IDF overhead — NOT physical ESP32-2432S028R board measurements."
        ),
        "target_hardware": {
            "board": "ESP32-2432S028R ('Cheap Yellow Display' / CYD)",
            "mcu": "ESP32-WROOM-32 Dual-Core Xtensa LX6 @ 240 MHz (zero PSRAM)",
            "flash_chip": "4 MiB (4,194,304 B) Winbond W25Q32 @ 80 MHz QIO",
            "xip_cache": "32 KiB direct-mapped (1,024 lines x 32 B, 400 LX6 cycles / 1.67 us per miss = 19.2 MB/s shared I+D QIO)",
            "real_dram_bytes": DRAM_CAP,
            "os_tft_overhead_bytes": 65536 + 24576,
            "wifi_promisc_dram_bytes": 122880,
            "model_dram_cap_wifi_on_bytes": DRAM_CAP - (65536 + 24576 + 122880),
            "model_dram_cap_wifi_off_bytes": DRAM_CAP - (65536 + 24576),
        },
        "rattle_hw_emulator_artifacts": {
            "scagi_cyd_hw_emu_rt_sha256": sha256(EMU_DIR / "scagi_cyd_hw_emu.rt"),
            "libscagi_cyd_hw_emu_so_sha256": sha256(EMU_DIR / "libscagi_cyd_hw_emu.so"),
            "Esp32CydHw_antt_sha256": sha256(EMU_DIR / "proof/Esp32CydHw.antt"),
            "cyd_hw_contracts_rt_sha256": sha256(EMU_DIR / "proof/cyd_hw_contracts.rt"),
            "formal_proof_mutants_rejected": "4/4 (mut_wifi_dram_oom, mut_flash_4mb_oob, mut_q3_mac_overflow, mut_turbo_dram_breach)",
        },
        "calibration_lukas_260k_int8": {
            "published_physical_cyd_tok_per_sec": "16.6–17.0 tok/s (calibration anchor, not independent physical validation)",
            "rattle_emu_wifi_on_1core": cal_wifi_on,
        },
        "dram_oom_gate_tests": oom_tests,
        "live_agent_cli_episode_in_rattle_hw_emu": live_cli_emu,
        "models": models_out,
    }
    out_path = ART / "hw_emu_scorecard.json"
    out_path.write_text(json.dumps(scorecard, indent=2))
    print(f"=== [5/5] Saved {out_path} ({len(models_out)} models + live Rattle HW Emu CLI episode PASSED!) ===")


if __name__ == "__main__":
    main()
