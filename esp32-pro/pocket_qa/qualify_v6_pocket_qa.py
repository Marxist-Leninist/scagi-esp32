#!/usr/bin/env python3
"""
4-Way Hardware & Numerical Qualification Suite for ScAGI-PocketQA-2.1M (ESP32-Pro v6):
  1. PyTorch Q3_0 exact reference (from pocket_qa_parity_fixtures.json)
  2. Pure Rattle Native HW Emulator (libscagi_esp32_hw_emu.so, -O3 --no-fallback):
       - Virtual 4 MiB SPI Flash boundary check (0 OOB traps)
       - 32 KiB 2-way LRU XIP cache simulation + rattle_emu_cycle_report telemetry
       - Strict 320 KiB ESP32-WROOM-32 DRAM admission:
           * Wi-Fi + TFT ON at ctx=64  (INT4 KV): 87,296 B total (+47,872 B = +46.75 KiB free -> PASS)
           * Wi-Fi + TFT ON at ctx=128 (INT4 KV): 153,088 B total (exceeds 135,168 B cap -> OOM guard trap!)
           * Wi-Fi OFF at FULL ctx=128 (INT4 KV): 153,088 B total (+59,904 B = +58.50 KiB free -> PASS)
  3. Portable C11 ESP-IDF Firmware (libscagi_esp32_c.so, scagi_ts7m_init/step)
  4. Browser JS Engine (engine.js ScagiTs7mQ3Model via Node.js)
"""
import ctypes
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import numpy as np

V3_BASE = pathlib.Path("/var/tmp/agy-scagi-esp32-v3-20261225")
V6_BASE = pathlib.Path("/var/tmp/agy-scagi-pocket-qa-v6-20261225")
sys.path.insert(0, str(V6_BASE / "repo/esp32-pro/emulator/rattle_verdict_emu"))
from esp32_hw_emu_runner import Esp32HardwareEmulator

MODEL_PATH = V6_BASE / "artifacts/scagi_pocket_qa_2m1_q3.bin"
TOK_PATH = V6_BASE / "repo/esp32-pro/weights/tok_r50k_4096.bin"
FIXTURES_PATH = V6_BASE / "artifacts/pocket_qa_parity_fixtures.json"
OUT_JSON = V6_BASE / "artifacts/pocket_qa_qual_receipt.json"


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    raw = MODEL_PATH.read_bytes()
    magic, ver, V, D, NL, NH, FF, MS, EOS, GRP = struct.unpack_from("<4sHHHHHHHHH", raw, 0)
    assert magic == b"SGM3" and V == 4096 and D == 128 and NL == 8 and NH == 16 and FF == 512 and MS == 128 and GRP == 64
    fixtures = json.loads(FIXTURES_PATH.read_text())
    print(f"Loaded {MODEL_PATH.name}: {len(raw):,} B ({len(raw)/1024:.2f} KiB, sha256={sha256(MODEL_PATH)[:16]})", flush=True)

    # 1. Pure Rattle Native HW Emulator (libscagi_esp32_hw_emu.so) — strict 320 KiB DRAM admission checks
    dram_checks = {}
    for ctx_label, kv_ctx, wifi_on, expect_ok in [
        ("wifi_tft_on_ctx64", 64, True, True),
        ("wifi_tft_on_ctx128_oom_guard", 128, True, False),
        ("wifi_off_full_ctx128", 128, False, True),
    ]:
        emu = Esp32HardwareEmulator(raw, wifi_tft_on=wifi_on)
        assert emu.init_ok
        ok_dram, kv_b, scr_b = emu.allocate_dram_for_ctx(kv_ctx=kv_ctx)
        free_b = int(emu.st.dram_cap_bytes - emu.st.rtos_wifi_tft_bytes - emu.st.heap_frag_reserve - (kv_b + scr_b))
        print(
            f"  [Rattle HW Emu DRAM {ctx_label}] pass={ok_dram} (expect={expect_ok}) "
            f"kv={kv_b}B scr={scr_b}B total={kv_b+scr_b}B free={free_b}B oom_traps={emu.st.dram_oom_traps}",
            flush=True,
        )
        assert ok_dram == expect_ok and emu.st.flash_oob_traps == 0
        dram_checks[ctx_label] = {
            "wifi_tft_on": wifi_on, "kv_ctx": kv_ctx, "admitted": ok_dram,
            "kv_bytes": int(kv_b), "scratch_bytes": int(scr_b),
            "model_dram_bytes": int(kv_b + scr_b), "free_heap_after_frag_bytes": free_b,
            "dram_oom_traps": int(emu.st.dram_oom_traps), "flash_oob_traps": int(emu.st.flash_oob_traps),
        }

    # Run Rattle HW Emulator parity & hardware profiling across all 5 fixtures (full ctx=128 Wi-Fi OFF; ctx=64 Wi-Fi ON verified above)
    emu = Esp32HardwareEmulator(raw, wifi_tft_on=False)
    ok_d, _, _ = emu.allocate_dram_for_ctx(kv_ctx=128)
    assert ok_d
    rattle_logits = []
    emu.lib.rattle_emu_reset_counters(ctypes.byref(emu.st), emu.tags.ctypes.data, emu.lru.ctypes.data, 1)
    for fx in fixtures:
        emu.reset_state()
        lg = None
        for pos, tid in enumerate(fx["input_ids"]):
            lg = emu.step(int(tid), pos)
        rattle_logits.append(lg.copy())

    hw_profile = emu.telemetry()
    hw_profile["est_esp32_2core_chars_s"] = round(hw_profile["est_esp32_2core_smp_tok_s"] * 3.27, 1)
    hw_profile["dram_oob_or_oom_traps"] = int(emu.st.dram_oom_traps + emu.st.flash_oob_traps)
    hw_profile["dram_checks"] = dram_checks
    print(
        f"  [Rattle HW Emu Profile] 1c={hw_profile['est_esp32_1core_tok_s']} tok/s, "
        f"2c={hw_profile['est_esp32_2core_smp_tok_s']} tok/s (~{hw_profile['est_esp32_2core_chars_s']} ch/s), "
        f"xip_hit={hw_profile['xip_hit_rate_pct']}%, traps={hw_profile['dram_oob_or_oom_traps']}",
        flush=True,
    )

    # 2. Portable C11 ESP-IDF Engine (libscagi_esp32_c.so)
    libc = ctypes.CDLL(str(V3_BASE / "c_firmware/libscagi_esp32_c.so"))
    libc.scagi_ts7m_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    libc.scagi_ts7m_step.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    m_c = (ctypes.c_uint8 * 4096)()
    m_buf = ctypes.create_string_buffer(raw, len(raw))
    assert libc.scagi_ts7m_init(m_c, m_buf, len(raw)) == 0
    c11_logits = []
    for fx in fixtures:
        kc = np.zeros(NL * MS * D, dtype=np.float32)
        vc = np.zeros(NL * MS * D, dtype=np.float32)
        lg = np.zeros(V, dtype=np.float32)
        for pos, tid in enumerate(fx["input_ids"]):
            libc.scagi_ts7m_step(m_c, int(tid), int(pos), kc.ctypes.data, vc.ctypes.data, lg.ctypes.data)
        c11_logits.append(lg.copy())

    # 3. Browser JS Engine (engine.js via Node.js)
    js_probe = r"""
const fs = require('fs');
const Scagi = require('/var/www/zqx/scagi-esp32/engine.js');
const buf = fs.readFileSync(process.argv[2]);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const model = new Scagi.ScagiTs7mQ3Model(ab);
const fixtures = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = [];
for (const fx of fixtures) {
  const lg = model.forwardSequence(fx.input_ids);
  const top8 = fx.top8_ids.map(id => lg[id]);
  let best = 0;
  for (let i = 1; i < lg.length; i++) if (lg[i] > lg[best]) best = i;
  out.push({ argmax: best, top8_logits: top8 });
}
console.log(JSON.stringify(out));
"""
    js_path = V6_BASE / "artifacts/js_parity_probe.cjs"
    js_path.write_text(js_probe)
    p = subprocess.run(["node", str(js_path), str(MODEL_PATH), str(FIXTURES_PATH)], capture_output=True, text=True, check=True)
    js_out = json.loads(p.stdout)

    # Compare all 4 engines!
    max_pt_rt = max_pt_c11 = max_pt_js = max_rt_c11 = 0.0
    argmax_match = 0
    per_fixture = []
    for i, fx in enumerate(fixtures):
        t8_ids = fx["top8_ids"]
        pt_t8 = np.array(fx["top8_logits"], dtype=np.float32)
        rt_lg = rattle_logits[i]
        c11_lg = c11_logits[i]
        rt_t8 = np.array([rt_lg[k] for k in t8_ids], dtype=np.float32)
        c11_t8 = np.array([c11_lg[k] for k in t8_ids], dtype=np.float32)
        js_t8 = np.array(js_out[i]["top8_logits"], dtype=np.float32)

        e_pt_rt = float(np.max(np.abs(pt_t8 - rt_t8)))
        e_pt_c11 = float(np.max(np.abs(pt_t8 - c11_t8)))
        e_pt_js = float(np.max(np.abs(pt_t8 - js_t8)))
        e_rt_c11 = float(np.max(np.abs(rt_lg - c11_lg)))

        max_pt_rt = max(max_pt_rt, e_pt_rt)
        max_pt_c11 = max(max_pt_c11, e_pt_c11)
        max_pt_js = max(max_pt_js, e_pt_js)
        max_rt_c11 = max(max_rt_c11, e_rt_c11)

        a_pt = int(fx["next_argmax"])
        a_rt = int(np.argmax(rt_lg))
        a_c11 = int(np.argmax(c11_lg))
        a_js = int(js_out[i]["argmax"])
        ok_a = (a_pt == a_rt == a_c11 == a_js)
        if ok_a:
            argmax_match += 1
        per_fixture.append({
            "idx": i, "argmax_pt": a_pt, "argmax_rt": a_rt, "argmax_c11": a_c11, "argmax_js": a_js,
            "all_4_argmax_match": ok_a,
            "err_pt_rattle": round(e_pt_rt, 7), "err_pt_c11": round(e_pt_c11, 7),
            "err_pt_js": round(e_pt_js, 7), "err_rattle_c11_full4096": round(e_rt_c11, 7),
        })

    assert argmax_match == len(fixtures), f"Argmax mismatch! {per_fixture}"
    assert max(max_pt_rt, max_pt_c11, max_pt_js, max_rt_c11) < 1e-4

    receipt = {
        "model": "ScAGI-PocketQA-2.1M",
        "format": "SGM3",
        "model_sha256": sha256(MODEL_PATH),
        "tokenizer_sha256": sha256(TOK_PATH),
        "four_way_parity": {
            "engines": ["PyTorch_Q3_0", "Rattle_Native_HW_Emu", "C11_ESP_IDF", "Browser_JS_engine_js"],
            "argmax_exact_match": f"{argmax_match}/{len(fixtures)}",
            "max_abs_err_pt_vs_rattle": round(max_pt_rt, 7),
            "max_abs_err_pt_vs_c11": round(max_pt_c11, 7),
            "max_abs_err_pt_vs_js": round(max_pt_js, 7),
            "max_abs_err_rattle_vs_c11_all4096": round(max_rt_c11, 7),
            "pass": True,
            "per_fixture": per_fixture,
        },
        "hw_emu_profile": hw_profile,
    }
    OUT_JSON.write_text(json.dumps(receipt, indent=2))
    print("FOUR_WAY_PARITY_AND_HW_EMU_PASSED:", json.dumps(receipt["four_way_parity"], indent=2), flush=True)


if __name__ == "__main__":
    main()
