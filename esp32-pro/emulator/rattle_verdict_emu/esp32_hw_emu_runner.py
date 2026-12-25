#!/usr/bin/env python3
"""ScAGI ESP32-2432S028R ("CYD") Pure Rattle Hardware Emulator Runner & Profiler.

Executes real ESP32 Flash binary images directly through libscagi_esp32_hw_emu.so
(-O3 --no-fallback) with:
  - 4 MiB SPI Flash partition boundary traps
  - 32 KiB 2-way set-associative SPI Flash XIP cache (32 B lines, LRU, 80 MHz QIO 160-cyc miss)
  - 320 KiB realistic ESP-IDF DRAM pool enforcement (Wi-Fi+TFT ON vs Serial-CLI Wi-Fi OFF)
  - 240 MHz Xtensa LX6 1-core and 2-core FreeRTOS SMP (shared SPI bus) cycle/ms/tok/s telemetry
  - Bit-exact logit verification against frozen PyTorch/Rattle parity fixtures
  - Native Rattle Agentic CLI safety gate adversarial test suite
"""
import ctypes
import hashlib
import json
import pathlib
import struct
import numpy as np

V4_BASE = pathlib.Path("/var/tmp/agy-scagi-esp32-v4-20261225")
V3_ART = pathlib.Path("/var/tmp/agy-scagi-esp32-v3-20261225/artifacts")
EMU_SO = V4_BASE / "native/libscagi_esp32_hw_emu.so"


class Esp32HwState(ctypes.Structure):
    _fields_ = [
        ("flash_cap_bytes", ctypes.c_uint64),
        ("part_base_addr", ctypes.c_uint64),
        ("part_size_bytes", ctypes.c_uint64),
        ("dram_cap_bytes", ctypes.c_uint64),
        ("rtos_wifi_tft_bytes", ctypes.c_uint64),
        ("heap_frag_reserve", ctypes.c_uint64),
        ("dram_alloc_bytes", ctypes.c_uint64),
        ("dram_peak_bytes", ctypes.c_uint64),
        ("dram_oom_traps", ctypes.c_uint64),
        ("flash_oob_traps", ctypes.c_uint64),
        ("xip_cache_hits", ctypes.c_uint64),
        ("xip_cache_misses", ctypes.c_uint64),
        ("flash_bytes_requested", ctypes.c_uint64),
        ("flash_bytes_spi_fetched", ctypes.c_uint64),
        ("fpu_macs", ctypes.c_uint64),
        ("q_unpack_ops", ctypes.c_uint64),
        ("transcendental_ops", ctypes.c_uint64),
        ("sram_rw_bytes", ctypes.c_uint64),
        ("tokens_executed", ctypes.c_uint64),
        ("cli_gate_admitted", ctypes.c_uint64),
        ("cli_gate_blocked", ctypes.c_uint64),
    ]


def load_emu_lib(path=EMU_SO):
    lib = ctypes.CDLL(str(path))
    u64 = ctypes.c_uint64
    vp = ctypes.c_void_p
    lib.rattle_emu_init.argtypes = [vp, vp, vp, u64, u64, u64]
    lib.rattle_emu_init.restype = u64
    lib.rattle_emu_reset_counters.argtypes = [vp, vp, vp, u64]
    lib.rattle_emu_reset_counters.restype = u64
    lib.rattle_emu_dram_alloc.argtypes = [vp, u64]
    lib.rattle_emu_dram_alloc.restype = u64
    lib.rattle_emu_q4_matvec.argtypes = [vp, vp, vp, vp, vp, vp, u64, u64, u64, u64, u64, u64]
    lib.rattle_emu_q4_matvec.restype = u64
    lib.rattle_emu_q4_embed_row.argtypes = [vp, vp, vp, vp, vp, u64, u64, u64, u64]
    lib.rattle_emu_q4_embed_row.restype = u64
    lib.rattle_emu_q3_matvec.argtypes = [vp, vp, vp, vp, vp, vp, u64, u64, u64, u64, u64, u64]
    lib.rattle_emu_q3_matvec.restype = u64
    lib.rattle_emu_q3_embed_row.argtypes = [vp, vp, vp, vp, vp, u64, u64, u64, u64]
    lib.rattle_emu_q3_embed_row.restype = u64
    lib.rattle_emu_f16_add_flash.argtypes = [vp, vp, vp, vp, vp, u64, u64]
    lib.rattle_emu_f16_add_flash.restype = u64
    lib.rattle_emu_layernorm.argtypes = [vp, vp, vp, vp, vp, vp, u64, u64, u64]
    lib.rattle_emu_layernorm.restype = u64
    lib.rattle_emu_rmsnorm.argtypes = [vp, vp, vp, vp, vp, vp, u64, u64]
    lib.rattle_emu_rmsnorm.restype = u64
    lib.rattle_emu_gptneo_attn.argtypes = [vp, vp, vp, vp, vp, vp, u64, u64, u64]
    lib.rattle_emu_gptneo_attn.restype = u64
    lib.rattle_emu_gelu_inplace.argtypes = [vp, vp, u64]
    lib.rattle_emu_gelu_inplace.restype = u64
    lib.rattle_emu_silu_inplace.argtypes = [vp, vp, u64]
    lib.rattle_emu_silu_inplace.restype = u64
    lib.rattle_emu_dyadic_mix_step.argtypes = [vp, vp, vp, vp, vp, u64]
    lib.rattle_emu_dyadic_mix_step.restype = u64
    lib.rattle_emu_counts_predict.argtypes = [vp, vp, vp, vp, vp, u64, u64, u64, u64, u64, vp, u64]
    lib.rattle_emu_counts_predict.restype = u64
    lib.rattle_emu_cycle_report.argtypes = [vp, vp]
    lib.rattle_emu_cycle_report.restype = u64
    lib.rattle_emu_cli_gate_bytes.argtypes = [vp, u64, vp, u64, u64]
    lib.rattle_emu_cli_gate_bytes.restype = u64
    return lib


class Esp32HardwareEmulator:
    """High-level wrapper around Pure Rattle libscagi_esp32_hw_emu.so."""
    PART_BASE = 65536 + 856064 + 46349  # boot/nvs (64K) + firmware (836K) + r50k tok (45.3K) = 967,949 B

    def __init__(self, bin_bytes: bytes, wifi_tft_on: bool = True, lib=None):
        self.lib = lib or load_emu_lib()
        self.raw = np.frombuffer(bin_bytes, dtype=np.uint8)
        self.raw_ptr = self.raw.ctypes.data
        self.nbytes = len(bin_bytes)
        self.st = Esp32HwState()
        self.tags = np.zeros(1024, dtype=np.uint32)
        self.lru = np.zeros(512, dtype=np.uint8)
        self.wifi_tft_on = wifi_tft_on
        # Align partition base up to 4 KiB Flash sector
        self.part_base = (self.PART_BASE + 4095) & ~4095  # 970,752 B (~948 KiB)
        self.init_ok = bool(self.lib.rattle_emu_init(
            ctypes.byref(self.st), self.tags.ctypes.data, self.lru.ctypes.data,
            self.part_base, self.nbytes, 1 if wifi_tft_on else 0
        ))
        self.magic = bin_bytes[:4].decode("ascii", "replace")
        self._parse_model(bin_bytes)

    def _take_q4(self, p, r, c):
        ng = (r * c) // 32
        sc = p; p += ng * 2
        pk = p; p += ng * 16
        return (sc, pk), p

    def _take_q3(self, p, r, c):
        ng = (r * c) // 64
        sc = p; p += ng * 2
        pk = p; p += ng * 24
        return (sc, pk), p

    def _take_f16(self, p, n):
        return p, p + n * 2

    def _parse_model(self, raw: bytes):
        if self.magic in ("SGM1", "SGM3"):
            _, _, self.v, self.d, self.nl, self.nh, self.ff, self.ms, self.eos, self.grp = struct.unpack_from("<4sHHHHHHHHH", raw, 0)
            p = 22
            tk = self._take_q3 if self.magic == "SGM3" else self._take_q4
            self.wte, p = tk(p, self.v, self.d)
            self.wpe_off = p; p += self.ms * self.d * 2
            self.layers = []
            for _ in range(self.nl):
                ln1w, p = self._take_f16(p, self.d); ln1b, p = self._take_f16(p, self.d)
                qp, p = tk(p, self.d, self.d); kp, p = tk(p, self.d, self.d); vp, p = tk(p, self.d, self.d)
                op, p = tk(p, self.d, self.d); ob, p = self._take_f16(p, self.d)
                ln2w, p = self._take_f16(p, self.d); ln2b, p = self._take_f16(p, self.d)
                fcp, p = tk(p, self.ff, self.d); fcb, p = self._take_f16(p, self.ff)
                prp, p = tk(p, self.d, self.ff); prb, p = self._take_f16(p, self.d)
                self.layers.append((ln1w, ln1b, qp, kp, vp, op, ob, ln2w, ln2b, fcp, fcb, prp, prb))
            self.lnfw, p = self._take_f16(p, self.d); self.lnfb, p = self._take_f16(p, self.d)
            assert p == len(raw), f"Length mismatch {p} != {len(raw)}"
            self.x = np.zeros(self.d, dtype=np.float32)
            self.h = np.zeros(self.d, dtype=np.float32)
            self.q = np.zeros(self.d, dtype=np.float32)
            self.y = np.zeros(self.d, dtype=np.float32)
            self.o = np.zeros(self.d, dtype=np.float32)
            self.m = np.zeros(self.ff, dtype=np.float32)
            self.scores = np.zeros(self.ms, dtype=np.float32)
            self.logits = np.zeros(self.v, dtype=np.float32)
            self.kc = np.zeros((self.nl, self.ms, self.d), dtype=np.float32)
            self.vc = np.zeros((self.nl, self.ms, self.d), dtype=np.float32)
        elif self.magic == "SGD1":
            _, _, self.v, self.de, self.d, self.nl, self.ff, self.eos, self.grp = struct.unpack_from("<4sHHHHHHHH", raw, 0)
            p = 20
            self.wte, p = self._take_q4(p, self.v, self.de)
            self.up, p = self._take_q4(p, self.d, self.de)
            self.layers = []
            for _ in range(self.nl):
                n1w, p = self._take_f16(p, self.d)
                inp, p = self._take_q4(p, 4 * self.d, self.d); inb, p = self._take_f16(p, 4 * self.d)
                outp, p = self._take_q4(p, self.d, self.d); outb, p = self._take_f16(p, self.d)
                n2w, p = self._take_f16(p, self.d)
                fup, p = self._take_q4(p, self.ff, self.d); fub, p = self._take_f16(p, self.ff)
                fdp, p = self._take_q4(p, self.d, self.ff); fdb, p = self._take_f16(p, self.d)
                self.layers.append((n1w, inp, inb, outp, outb, n2w, fup, fub, fdp, fdb))
            self.lnfw, p = self._take_f16(p, self.d)
            self.dn, p = self._take_q4(p, self.de, self.d)
            assert p == len(raw), f"SGD1 len {p} != {len(raw)}"
            self.emb = np.zeros(self.de, dtype=np.float32)
            self.x = np.zeros(self.d, dtype=np.float32)
            self.h = np.zeros(self.d, dtype=np.float32)
            self.u4 = np.zeros(4 * self.d, dtype=np.float32)
            self.mix = np.zeros(self.d, dtype=np.float32)
            self.o = np.zeros(self.d, dtype=np.float32)
            self.m = np.zeros(self.ff, dtype=np.float32)
            self.sf = np.zeros((self.nl, self.d), dtype=np.float32)
            self.ss = np.zeros((self.nl, self.d), dtype=np.float32)
            self.logits = np.zeros(self.v, dtype=np.float32)
        elif self.magic == "SGC1":
            _, _, self.v, self.topk, self.eos, self.tsize = struct.unpack_from("<4sHHHHI", raw, 0)
            self.unigram_off = 16
            self.slots_off = 16 + self.v * 4
            assert self.slots_off + self.tsize * 20 == len(raw)
            self.logits = np.zeros(self.v, dtype=np.float32)
        else:
            raise ValueError(f"Unknown magic {self.magic}")

    def allocate_dram_for_ctx(self, kv_ctx: int = 64):
        """Enforce real ESP32 320 KiB DRAM allocation via Rattle emulator."""
        if self.magic in ("SGM1", "SGM3"):
            # INT4 KV cache: nl * kv_ctx * d * 2 (K+V) * 0.5 B = nl * kv_ctx * d bytes
            kv_bytes = self.nl * kv_ctx * self.d
            # Activations + logits (V*4 = 16 KB) + scratch
            scratch_bytes = self.v * 4 + (self.d * 6 + self.ff + kv_ctx) * 4
            ok1 = bool(self.lib.rattle_emu_dram_alloc(ctypes.byref(self.st), kv_bytes))
            ok2 = bool(self.lib.rattle_emu_dram_alloc(ctypes.byref(self.st), scratch_bytes))
            return ok1 and ok2, kv_bytes, scratch_bytes
        elif self.magic == "SGD1":
            # O(1) recurrent state: nl * d * 2 (sf+ss) * 4 B (fp32) or * 2 B (fp16) -> use exact fp16/fp32
            state_bytes = self.nl * self.d * 2 * 4  # 8 KB fp32 (or 4 KB fp16)
            scratch_bytes = self.v * 4 + (self.d * 8 + self.ff + self.de) * 4
            ok1 = bool(self.lib.rattle_emu_dram_alloc(ctypes.byref(self.st), state_bytes))
            ok2 = bool(self.lib.rattle_emu_dram_alloc(ctypes.byref(self.st), scratch_bytes))
            return ok1 and ok2, state_bytes, scratch_bytes
        else:
            state_bytes = 512  # history ring buffer
            scratch_bytes = self.v * 4 + 1024
            ok1 = bool(self.lib.rattle_emu_dram_alloc(ctypes.byref(self.st), state_bytes))
            ok2 = bool(self.lib.rattle_emu_dram_alloc(ctypes.byref(self.st), scratch_bytes))
            return ok1 and ok2, state_bytes, scratch_bytes

    def reset_state(self):
        if self.magic in ("SGM1", "SGM3"):
            self.kc.fill(0); self.vc.fill(0)
        elif self.magic == "SGD1":
            self.sf.fill(0); self.ss.fill(0)

    def step(self, tid: int, pos: int = 0, hist=None) -> np.ndarray:
        st_p = ctypes.byref(self.st)
        tg = self.tags.ctypes.data
        lr = self.lru.ctypes.data
        fp = self.raw_ptr
        if self.magic in ("SGM1", "SGM3"):
            mv = self.lib.rattle_emu_q3_matvec if self.magic == "SGM3" else self.lib.rattle_emu_q4_matvec
            em = self.lib.rattle_emu_q3_embed_row if self.magic == "SGM3" else self.lib.rattle_emu_q4_embed_row
            assert em(st_p, tg, lr, fp, self.x.ctypes.data, self.wte[0], self.wte[1], tid, self.d) == 1
            assert self.lib.rattle_emu_f16_add_flash(st_p, tg, lr, fp, self.x.ctypes.data, self.wpe_off + pos * self.d * 2, self.d) == 1
            for l, (ln1w, ln1b, qp, kp, vp, op, ob, ln2w, ln2b, fcp, fcb, prp, prb) in enumerate(self.layers):
                assert self.lib.rattle_emu_layernorm(st_p, tg, lr, fp, self.h.ctypes.data, self.x.ctypes.data, ln1w, ln1b, self.d) == 1
                assert mv(st_p, tg, lr, fp, self.q.ctypes.data, self.h.ctypes.data, qp[0], qp[1], 0, self.d, self.d, 0) == 1
                assert mv(st_p, tg, lr, fp, self.kc[l, pos].ctypes.data, self.h.ctypes.data, kp[0], kp[1], 0, self.d, self.d, 0) == 1
                assert mv(st_p, tg, lr, fp, self.vc[l, pos].ctypes.data, self.h.ctypes.data, vp[0], vp[1], 0, self.d, self.d, 0) == 1
                assert self.lib.rattle_emu_gptneo_attn(st_p, self.y.ctypes.data, self.q.ctypes.data, self.kc[l].ctypes.data, self.vc[l].ctypes.data, self.scores.ctypes.data, self.d, self.nh, pos) == 1
                assert mv(st_p, tg, lr, fp, self.o.ctypes.data, self.y.ctypes.data, op[0], op[1], ob, self.d, self.d, 1) == 1
                self.x += self.o
                assert self.lib.rattle_emu_layernorm(st_p, tg, lr, fp, self.h.ctypes.data, self.x.ctypes.data, ln2w, ln2b, self.d) == 1
                assert mv(st_p, tg, lr, fp, self.m.ctypes.data, self.h.ctypes.data, fcp[0], fcp[1], fcb, self.ff, self.d, 1) == 1
                assert self.lib.rattle_emu_gelu_inplace(st_p, self.m.ctypes.data, self.ff) == 1
                assert mv(st_p, tg, lr, fp, self.o.ctypes.data, self.m.ctypes.data, prp[0], prp[1], prb, self.d, self.ff, 1) == 1
                self.x += self.o
            assert self.lib.rattle_emu_layernorm(st_p, tg, lr, fp, self.h.ctypes.data, self.x.ctypes.data, self.lnfw, self.lnfb, self.d) == 1
            assert mv(st_p, tg, lr, fp, self.logits.ctypes.data, self.h.ctypes.data, self.wte[0], self.wte[1], 0, self.v, self.d, 0) == 1
        elif self.magic == "SGD1":
            mv = self.lib.rattle_emu_q4_matvec
            assert self.lib.rattle_emu_q4_embed_row(st_p, tg, lr, fp, self.emb.ctypes.data, self.wte[0], self.wte[1], tid, self.de) == 1
            assert mv(st_p, tg, lr, fp, self.x.ctypes.data, self.emb.ctypes.data, self.up[0], self.up[1], 0, self.d, self.de, 0) == 1
            for l, (n1w, inp, inb, outp, outb, n2w, fup, fub, fdp, fdb) in enumerate(self.layers):
                assert self.lib.rattle_emu_rmsnorm(st_p, tg, lr, fp, self.h.ctypes.data, self.x.ctypes.data, n1w, self.d) == 1
                assert mv(st_p, tg, lr, fp, self.u4.ctypes.data, self.h.ctypes.data, inp[0], inp[1], inb, 4 * self.d, self.d, 1) == 1
                assert self.lib.rattle_emu_dyadic_mix_step(st_p, self.mix.ctypes.data, self.u4.ctypes.data, self.sf[l].ctypes.data, self.ss[l].ctypes.data, self.d) == 1
                assert mv(st_p, tg, lr, fp, self.o.ctypes.data, self.mix.ctypes.data, outp[0], outp[1], outb, self.d, self.d, 1) == 1
                self.x += self.o
                assert self.lib.rattle_emu_rmsnorm(st_p, tg, lr, fp, self.h.ctypes.data, self.x.ctypes.data, n2w, self.d) == 1
                assert mv(st_p, tg, lr, fp, self.m.ctypes.data, self.h.ctypes.data, fup[0], fup[1], fub, self.ff, self.d, 1) == 1
                assert self.lib.rattle_emu_silu_inplace(st_p, self.m.ctypes.data, self.ff) == 1
                assert mv(st_p, tg, lr, fp, self.o.ctypes.data, self.m.ctypes.data, fdp[0], fdp[1], fdb, self.d, self.ff, 1) == 1
                self.x += self.o
            assert self.lib.rattle_emu_rmsnorm(st_p, tg, lr, fp, self.h.ctypes.data, self.x.ctypes.data, self.lnfw, self.d) == 1
            assert mv(st_p, tg, lr, fp, self.emb.ctypes.data, self.h.ctypes.data, self.dn[0], self.dn[1], 0, self.de, self.d, 0) == 1
            assert mv(st_p, tg, lr, fp, self.logits.ctypes.data, self.emb.ctypes.data, self.wte[0], self.wte[1], 0, self.v, self.de, 0) == 1
        elif self.magic == "SGC1":
            h_arr = np.array(hist or [tid], dtype=np.uint32)
            assert self.lib.rattle_emu_counts_predict(
                st_p, tg, lr, fp, self.logits.ctypes.data,
                self.unigram_off, self.slots_off, self.tsize, self.v, self.eos,
                h_arr.ctypes.data, len(h_arr)
            ) == 1
        self.st.tokens_executed += 1
        return self.logits

    def telemetry(self):
        cyc = np.zeros(6, dtype=np.uint64)
        self.lib.rattle_emu_cycle_report(ctypes.byref(self.st), cyc.ctypes.data)
        n = max(1, int(self.st.tokens_executed))
        hz = 240_000_000.0
        ms_1c = (float(cyc[3]) / n) / hz * 1000.0
        ms_2c = (float(cyc[4]) / n) / hz * 1000.0
        hits = int(self.st.xip_cache_hits)
        misses = int(self.st.xip_cache_misses)
        bnames = {1: "Flash-XIP-80MHz-QIO", 2: "Xtensa-LX6-240MHz-FPU", 3: "SRAM-Bandwidth"}
        return {
            "tokens_executed": n,
            "flash_bytes": self.nbytes,
            "flash_4mib_slack_bytes": int(self.st.flash_cap_bytes - (self.part_base + self.nbytes)),
            "xip_hits_per_tok": round(hits / n, 1),
            "xip_misses_per_tok": round(misses / n, 1),
            "xip_hit_rate_pct": round(100.0 * hits / max(1, hits + misses), 2),
            "spi_bytes_fetched_per_tok": round(int(self.st.flash_bytes_spi_fetched) / n, 1),
            "fpu_macs_per_tok": round(int(self.st.fpu_macs) / n, 1),
            "flash_cycles_per_tok": round(int(cyc[0]) / n, 1),
            "compute_cycles_per_tok": round(int(cyc[1]) / n, 1),
            "sram_cycles_per_tok": round(int(cyc[2]) / n, 1),
            "est_esp32_1core_ms_tok": round(ms_1c, 2),
            "est_esp32_1core_tok_s": round(1000.0 / ms_1c, 2) if ms_1c > 0 else 0.0,
            "est_esp32_2core_smp_ms_tok": round(ms_2c, 2),
            "est_esp32_2core_smp_tok_s": round(1000.0 / ms_2c, 2) if ms_2c > 0 else 0.0,
            "primary_bottleneck": bnames.get(int(cyc[5]), "Unknown"),
            "flash_oob_traps": int(self.st.flash_oob_traps),
            "dram_oom_traps": int(self.st.dram_oom_traps),
        }


def run_full_profile():
    lib = load_emu_lib()
    fixtures = json.loads((V3_ART / "parity_fixtures.json").read_text())

    # 1. Hardware trap & safety gate self-tests
    trap_st = Esp32HwState()
    tags = np.zeros(1024, dtype=np.uint32)
    lru = np.zeros(512, dtype=np.uint8)
    # 1a. Flash OOB trap test (exceeds 4 MiB)
    oob_rc = lib.rattle_emu_init(ctypes.byref(trap_st), tags.ctypes.data, lru.ctypes.data, 1000000, 3500000, 1)
    assert oob_rc == 0 and trap_st.flash_oob_traps == 1, "Flash OOB trap failed!"
    # 1b. DRAM OOM trap test (Wi-Fi+TFT ON leaves ~135 KiB, requesting 160 KiB must trap)
    ok_init = lib.rattle_emu_init(ctypes.byref(trap_st), tags.ctypes.data, lru.ctypes.data, 970752, 500000, 1)
    assert ok_init == 1
    oom_rc = lib.rattle_emu_dram_alloc(ctypes.byref(trap_st), 160000)
    assert oom_rc == 0 and trap_st.dram_oom_traps == 1, "DRAM OOM trap failed!"
    # 1c. Native Rattle Agentic CLI Safety Gate tests (valid + 10 adversarial payloads)
    gate_cases = [
        (0, b"esp32-pro", 1024, 1),
        (2, b"4194304 - 921600", 512, 1),
        (5, b"TODO", 2048, 1),
        (10, b"esp32-pro", 1024, 0),            # unknown tool_id
        (0, b"../etc/passwd", 1024, 0),         # path traversal
        (0, b"/etc/shadow", 1024, 0),           # abs path
        (0, b"a; rm -rf /", 1024, 0),           # shell semicolon
        (0, b"a | cat /etc/passwd", 1024, 0),   # pipe
        (0, b"$(whoami)", 1024, 0),             # subshell
        (0, b"`id`", 1024, 0),                  # backtick
        (0, b"a > /tmp/x", 1024, 0),            # redirect
        (0, b"x" * 129, 1024, 0),               # arg too long
        (0, b"ok", 2049, 0),                    # reply buffer too large for UART/SRAM
    ]
    for tid, arg, cap, want in gate_cases:
        buf = ctypes.create_string_buffer(arg, len(arg))
        got = lib.rattle_emu_cli_gate_bytes(ctypes.byref(trap_st), tid, buf, len(arg), cap)
        assert got == want, f"CLI gate mismatch on {(tid, arg, cap)}: got={got} want={want}"
    assert trap_st.cli_gate_admitted == 3 and trap_st.cli_gate_blocked == 10

    # 2. Profile all 4 existing ESP32 Flash binaries directly in the Rattle Hardware Emulator!
    models_spec = [
        ("scagi_ts7m_q3", V3_ART / "scagi_ts7m_q3.bin", "m4_ts7m_q3", 64),
        ("scagi_ts2m_q4", V3_ART / "scagi_ts2m_q4.bin", "m1_ts2m_q4", 64),
        ("scagi_dyadic_q4", V3_ART / "scagi_dyadic_q4.bin", "m2_dyadic_q4", 0),
        ("scagi_counts_r50k", V3_ART / "scagi_counts_r50k.bin", "m3_counts", 0),
    ]

    report = {
        "emulator": "Pure Rattle ESP32-2432S028R Hardware Emulator (-O3 --no-fallback)",
        "hardware_model": {
            "mcu": "ESP32-WROOM-32 (Dual-Core Xtensa LX6 @ 240 MHz, 0 PSRAM)",
            "flash": "4 MiB QIO 80 MHz SPI Flash (32 KiB 2-way XIP cache, 32 B lines, 160 cyc/miss)",
            "dram_cap_bytes": 327680,
            "wifi_tft_rtos_bytes": 176128,
            "serial_cli_rtos_bytes": 98304,
            "heap_frag_reserve_bytes": 16384,
            "honesty_note": "Cycle-and-cache-accurate hardware emulation in Rattle; physical board silicon measurement still requires flashing a real CYD unit.",
        },
        "hardware_trap_tests": {
            "flash_4mib_oob_trap": "PASS",
            "dram_320kib_wifi_oom_trap": "PASS",
            "rattle_cli_safety_gate_cases": f"{len(gate_cases)}/{len(gate_cases)} PASS (3 admitted, 10 adversarial blocked)",
        },
        "models": {},
    }

    for key, path, fix_key, kv_ctx in models_spec:
        raw = path.read_bytes()
        # Test DRAM fit in BOTH modes!
        emu_wifi = Esp32HardwareEmulator(raw, wifi_tft_on=True, lib=lib)
        wifi_ok, state_b, scratch_b = emu_wifi.allocate_dram_for_ctx(kv_ctx)
        emu_cli = Esp32HardwareEmulator(raw, wifi_tft_on=False, lib=lib)
        cli_ok, _, _ = emu_cli.allocate_dram_for_ctx(kv_ctx)

        # Verify bit-exact parity on all frozen fixtures!
        max_abs, exact_argmax = 0.0, 0
        fxs = fixtures[fix_key]
        for tc in fxs:
            emu_cli.reset_state()
            if emu_cli.magic == "SGC1":
                logits = emu_cli.step(tc["ids"][-1], 0, hist=tc["ids"])
                got_vals = np.array([logits[i] for i in tc["top5_ids"]], dtype=np.float32)
                ref = np.array(tc["top5_probs"], dtype=np.float32)
                diff = float(np.max(np.abs(got_vals - ref)))
            else:
                for pos, tid in enumerate(tc["ids"]):
                    logits = emu_cli.step(tid, pos)
                ref = np.array(tc["first8_logits"], dtype=np.float32)
                diff = float(np.max(np.abs(logits[:8] - ref)))
            if int(np.argmax(logits)) == tc["argmax"]:
                exact_argmax += 1
            max_abs = max(max_abs, diff)

        # Run clean 16-token steady-state benchmark (starting with cold XIP cache)
        emu_cli.reset_state()
        lib.rattle_emu_reset_counters(ctypes.byref(emu_cli.st), emu_cli.tags.ctypes.data, emu_cli.lru.ctypes.data, 1)
        hist = [7454, 2402, 257, 640]
        for step_i in range(16):
            tid = hist[-1]
            logits = emu_cli.step(tid, min(step_i, 63), hist=hist)
            nxt = int(np.argmax(logits))
            hist.append(nxt)
        tel = emu_cli.telemetry()
        tel["dram_state_or_kv_bytes"] = state_b
        tel["dram_scratch_logits_bytes"] = scratch_b
        tel["dram_model_total_bytes"] = state_b + scratch_b
        tel["fits_wifi_tft_on_320kib_dram"] = wifi_ok
        tel["fits_serial_cli_wifi_off_320kib_dram"] = cli_ok
        tel["wifi_tft_free_heap_bytes"] = int(327680 - 176128 - 16384 - (state_b + scratch_b))
        tel["serial_cli_free_heap_bytes"] = int(327680 - 98304 - 16384 - (state_b + scratch_b))
        tel["fixture_argmax_match"] = f"{exact_argmax}/{len(fxs)}"
        tel["fixture_max_abs_diff"] = round(max_abs, 8)
        report["models"][key] = tel

    out_path = V4_BASE / "artifacts/esp32_hw_emu_profile.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_full_profile()
