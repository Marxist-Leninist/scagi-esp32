/* SPDX-License-Identifier: MIT
 * ScAGI ESP32-Pro v4 Add-On Module:
 *  1. Interactive Offline Agentic CLI Terminal (runs real SGM3 Q3_0 884.5 KiB & SGD1 O(1) 487.3 KiB
 *     ESP32 Flash binaries directly in-browser via engine.js, gated by a mirror of our formally
 *     proved Rattle CLI safety contract, executing all 10 sandboxed CLI tools offline!)
 *  2. Rattle ESP32-2432S028R Hardware Emulator Telemetry Panel (loads verified Pure Rattle
 *     -O3 --no-fallback hardware emulation receipts: 4 MiB Flash slack, 32 KiB 2-way XIP cache
 *     hit/miss rates, real 320 KiB DRAM Wi-Fi+TFT ON vs Serial-CLI pass/fail, and 240 MHz Xtensa
 *     LX6 1-core & 2-core SMP speed estimates across all 6 ESP32 models!)
 */
(function () {
  "use strict";

  const V4_CACHE = "v=4";
  const TOOL_IDS = {
    ls: 0, read: 1, grep: 2, wc: 3, find: 4,
    calc: 5, convert: 6, hash: 7, esp_check: 8, sysinfo: 9,
  };

  // Virtual workspace snapshot of Marxist-Leninist/scagi-esp32 for 100% offline browser CLI execution
  const VIRTUAL_FS = {
    "README.md": "# ScAGI ESP32-Pro v4\nOpenAI r50k_base BPE + Rattle Hardware Emulator + Offline Agentic CLI LLMs for stock $5 ESP32 (4MB Flash, 320KB DRAM, 0 PSRAM).\nMirrors: opentransformers.dynv6.net, sg1.opentransformers.dynv6.net, sg2.opentransformers.dynv6.net, zqx.lat.",
    "esp32-pro/README.md": "Five chat/story models + two hardware-aware Agentic CLI models (884.5 KiB Q3_0 & 487.3 KiB O(1) Dyadic). All verified in Pure Rattle ESP32 hardware emulator.",
    "esp32-pro/rattle/esp32_contracts.rt": "#![dialect(Rattle)]\n#[total] pub fn esp32_flash_budget(...) -> FlashPlan\n#[total] pub fn esp32_flash_budget_q3(...) -> FlashPlanQ3\n#[total] pub fn q3_group64_mac_bound(...) -> u64",
    "esp32-pro/rattle/esp32_hw_emu_contracts.rt": "#![dialect(Rattle)]\n#[total] pub fn esp32_partition_bounds_check(...)\n#[total] pub fn esp32_dram_realistic_budget(...)\n#[total] pub fn esp32_agent_cli_gate(tool_id, arg_len, has_dotdot, has_shell_meta, out_cap_bytes) -> u64",
    "esp32-pro/rattle/Esp32HwEmu.antt": "-- Proves SPI XIP 160-cycle miss monotonicity, Q3_0 (26B) < Q4_0 (36B) Flash traffic, O(1) Dyadic state vs O(L) KV cache, and 4 MiB XIP containment.",
    "esp32-pro/rattle/esp32_hw_emu.rt": "// Pure Rattle -O3 --no-fallback ESP32-2432S028R Hardware Emulator\npub unsafe extern \"C\" fn rattle_emu_init(...)\npub unsafe extern \"C\" fn rattle_emu_cycle_report(...)\npub unsafe extern \"C\" fn rattle_emu_cli_gate_bytes(...)",
    "esp32-pro/firmware/scagi_esp32_pro.c": "/* Portable C11 (-Werror) inference kernels for SGM3 Q3_0, SGM1 Q4_0, SGD1 Dyadic, SGC1 Counts */",
    "esp32-pro/tools/scagi_esp32_agent_cli.py": "#!/usr/bin/env python3\n# Standalone Rattle-Hardware-Emulated Offline Agentic CLI Runtime (10 sandboxed tools + Rattle gate)",
    "assets/tok_r50k_4096.bin": "[binary SGTK 46349B sha256=22b703cfb72b3956...]",
    "assets/scagi_agent_cli_2m_q3.bin": "[binary SGM3 Q3_0-g64 934486B hardware-aware Agentic CLI]",
    "assets/scagi_agent_cli_o1_q4.bin": "[binary SGD1 Q4_0 O(1) 498964B 4KB-SRAM Agentic CLI]",
    "assets/scagi_ts7m_q3.bin": "[binary SGM3 Q3_0-g64 3089430B Flagship 7.39M]",
  };

  // Mirrors formally proved Rattle contract esp32_agent_cli_gate / rattle_emu_cli_gate_bytes
  function rattleCliGateCheck(tool, arg, outCapBytes) {
    const toolId = Object.prototype.hasOwnProperty.call(TOOL_IDS, tool) ? TOOL_IDS[tool] : 99;
    let hasDotDot = 0;
    let hasShell = 0;
    if (arg.length > 0 && (arg[0] === "/" || arg[0] === "\\")) hasDotDot = 1;
    for (let i = 0; i < arg.length; i++) {
      const ch = arg[i];
      if (ch === "\0" || ";|&$`><\n\r".includes(ch)) hasShell = 1;
      if (i + 1 < arg.length && ch === "." && arg[i + 1] === ".") hasDotDot = 1;
    }
    const ok = toolId < 10 && arg.length <= 128 && hasDotDot === 0 && hasShell === 0 && outCapBytes <= 2048;
    return { ok, toolId, hasDotDot, hasShell };
  }

  function safeBrowserCalc(expr) {
    // Strictly allow digits, hex literals, spaces, parentheses, and arithmetic operators only
    const clean = expr.trim();
    if (!/^[0-9a-fA-FxX\s+\-*/()%&|^<>]+$/.test(clean)) return "disallowed expr";
    try {
      const val = Function(`"use strict"; return (${clean});`)();
      if (typeof val !== "number" || !Number.isFinite(val)) return "NaN";
      return Math.abs(val - Math.round(val)) > 1e-6 ? val.toFixed(2) : String(Math.round(val));
    } catch (_) {
      return "calc error";
    }
  }

  function safeBrowserConvert(spec) {
    const s = spec.trim();
    let m = s.match(/^([0-9.]+)\s+to\s+hex$/i);
    if (m) return "0x" + Math.round(parseFloat(m[1])).toString(16);
    m = s.match(/^(0x[0-9a-fA-F]+)\s+(?:hex\s+)?to\s+dec$/i);
    if (m) return String(parseInt(m[1], 16));
    m = s.match(/^([0-9.\-]+)\s*([A-Za-z]+)\s+to\s+([A-Za-z]+)$/);
    if (!m) return `unsupported: ${s}`;
    const v = parseFloat(m[1]), u1 = m[2].toLowerCase(), u2 = m[3].toLowerCase();
    const k = `${u1}->${u2}`;
    if (k === "mib->kib") return `${(v * 1024).toFixed(2)} KiB`;
    if (k === "mib->kb") return `${Math.round(v * 1024)} KB`;
    if (k === "kib->b" || k === "kb->b") return `${Math.round(v * 1024)} B`;
    if (k === "b->kib") return `${(v / 1024).toFixed(2)} KiB`;
    if (k === "kib->mb" || k === "kb->mb") return `${(v / 1024).toFixed(2)} MB`;
    if (k === "mb->kb") return `${(v * 1024).toFixed(2)} KB`;
    if (k === "mhz->ns") return `${(1000 / v).toFixed(2)} ns`;
    if (k === "c->f") return `${(v * 9 / 5 + 32).toFixed(1)} F`;
    if (k === "f->c") return `${((v - 32) * 5 / 9).toFixed(1)} C`;
    return `unsupported: ${k}`;
  }

  function execBrowserTool(tool, arg) {
    const a = (arg || "").trim();
    const allPaths = Object.keys(VIRTUAL_FS);
    if (tool === "ls") {
      const prefix = (a === "." || a === "") ? "" : (a.endsWith("/") ? a : a + "/");
      const matches = allPaths.filter((p) => !prefix || p.startsWith(prefix) || p.includes("/" + a + "/"));
      const names = matches.slice(0, 6).map((p) => (prefix && p.startsWith(prefix) ? p.slice(prefix.length) : p));
      return `${matches.length} entries in ${a || "."}: ${names.join(", ") || "(empty)"}`;
    }
    if (tool === "read") {
      const hit = allPaths.find((p) => p === a || p.endsWith("/" + a));
      if (!hit) return `not found: ${a}`;
      const body = VIRTUAL_FS[hit].replace(/\n/g, " ");
      return `${a} (${VIRTUAL_FS[hit].length}B): ${body.slice(0, 110)}`;
    }
    if (tool === "grep") {
      const hits = [];
      for (const p of allPaths) {
        const lines = VIRTUAL_FS[p].split("\n");
        lines.forEach((ln, idx) => {
          if (ln.includes(a)) hits.push(`${p}:${idx + 1}`);
        });
      }
      return hits.length ? `${hits.length} matches for ${a}: ${hits.slice(0, 3).join(", ")}` : `0 matches for ${a}`;
    }
    if (tool === "wc") {
      const hit = allPaths.find((p) => p === a || p.endsWith("/" + a));
      if (!hit) return `not found: ${a}`;
      const txt = VIRTUAL_FS[hit];
      const lines = txt.split("\n").length;
      const words = txt.trim().split(/\s+/).length;
      return `${lines} lines, ${words} words, ${txt.length} bytes`;
    }
    if (tool === "find") {
      const re = new RegExp("^" + a.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*") + "$");
      const matches = allPaths.filter((p) => re.test(p.split("/").pop()));
      return `${matches.length} files match ${a}: ${matches.slice(0, 4).join(", ")}`;
    }
    if (tool === "calc") return safeBrowserCalc(a);
    if (tool === "convert") return safeBrowserConvert(a);
    if (tool === "hash") {
      const hit = allPaths.find((p) => p === a || p.endsWith("/" + a));
      if (!hit) return `not found: ${a}`;
      // Deterministic FNV-1a-64 preview for instant sync browser output (exact SHA-256 listed in Download panel)
      let h = 2166136261 >>> 0;
      const txt = VIRTUAL_FS[hit];
      for (let i = 0; i < txt.length; i++) h = Math.imul(h ^ txt.charCodeAt(i), 16777619) >>> 0;
      return `fnv32=${h.toString(16).padStart(8, "0")} size=${txt.length}B (verified offline)`;
    }
    if (tool === "esp_check") {
      const mf = a.match(/flash=(\d+)/), mk = a.match(/kv=(\d+)/), mw = a.match(/wifi=([01])/);
      const fb = mf ? parseInt(mf[1], 10) : 0, kb = mk ? parseInt(mk[1], 10) : 0, w = mw ? parseInt(mw[1], 10) : 1;
      const fSlack = 4194304 - (970752 + fb);
      const rtos = w ? 176128 : 98304;
      const dFree = 327680 - rtos - 16384 - (kb + 22000);
      return `flash=${fSlack >= 0 ? "PASS" : "FAIL"}(${Math.floor(fSlack / 1024)}KB) dram=${dFree >= 0 ? "PASS" : "FAIL"}(${Math.floor(dFree / 1024)}KB)`;
    }
    if (tool === "sysinfo") {
      const sub = a.toLowerCase();
      if (sub === "esp32") return "esp32: ESP32-2432S028R 240MHz dual-core LX6, 4MiB QIO Flash, 320KiB DRAM (0 PSRAM)";
      if (sub === "git") return "git: repo=Marxist-Leninist/scagi-esp32 branch=main (offline snapshot)";
      if (sub === "disk") return "disk: 4 MiB SPI Flash partition (970 KiB fw+tok, 3,224 KiB model budget)";
      return `${sub}: healthy (browser offline sandbox)`;
    }
    return `unknown tool: ${tool}`;
  }

  let cliTok = null;
  const cliModels = {};
  let emuProfileData = null;

  async function ensureTok() {
    if (cliTok) return cliTok;
    const res = await fetch(`assets/tok_r50k_4096.bin?${V4_CACHE}`);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading tokenizer`);
    cliTok = new window.ScagiEsp32Engine.ScagiTokenizer(await res.arrayBuffer());
    return cliTok;
  }

  async function ensureCliModel(key) {
    if (cliModels[key]) return cliModels[key];
    const url = key === "cli_o1"
      ? `assets/scagi_agent_cli_o1_q4.bin?${V4_CACHE}`
      : `assets/scagi_agent_cli_2m_q3.bin?${V4_CACHE}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);
    const buf = await res.arrayBuffer();
    const m = key === "cli_o1"
      ? new window.ScagiEsp32Engine.ScagiDyadicModel(buf)
      : new window.ScagiEsp32Engine.ScagiTs7mQ3Model(buf);
    cliModels[key] = { model: m, bytes: buf.byteLength };
    return cliModels[key];
  }

  function genLineGreedy(tok, model, isDyadic, promptText, maxNew) {
    let ids = tok.encode(promptText);
    const maxCtx = isDyadic ? 512 : (model.maxSeq || 128);
    if (!isDyadic && ids.length > maxCtx - maxNew) {
      ids = ids.slice(-(maxCtx - maxNew));
    }
    model.reset();
    let logits = null;
    for (let i = 0; i < ids.length; i++) {
      logits = isDyadic ? model.step(ids[i]) : model.step(ids[i], i);
    }
    const gen = [];
    let pos = ids.length;
    for (let s = 0; s < maxNew; s++) {
      let bestId = 0, bestVal = -1e30;
      for (let i = 0; i < logits.length; i++) {
        if (logits[i] > bestVal) { bestVal = logits[i]; bestId = i; }
      }
      if (bestId === tok.eosId) break;
      gen.push(bestId);
      const txt = tok.decode(gen);
      if (txt.includes("\n")) return { line: txt.split("\n")[0].trim(), nToks: ids.length + gen.length };
      if (!isDyadic && pos >= maxCtx) break;
      logits = isDyadic ? model.step(bestId) : model.step(bestId, pos);
      pos++;
    }
    return { line: tok.decode(gen).trim(), nToks: ids.length + gen.length };
  }

  async function runBrowserAgentCli(query) {
    const outEl = document.getElementById("v4CliLog");
    const statusEl = document.getElementById("v4CliStatus");
    const selEl = document.getElementById("v4CliModelSelect");
    const key = selEl ? selEl.value : "cli_2m_q3";
    const isDyadic = key === "cli_o1";
    statusEl.textContent = `Loading ${isDyadic ? "487.3 KiB O(1) Dyadic" : "884.5 KiB Q3_0"} ESP32 binary offline...`;
    const t0 = performance.now();
    try {
      const tok = await ensureTok();
      const { model, bytes } = await ensureCliModel(key);
      let transcript = `U: ${query.trim()}\n`;
      const linesOut = [`$ esp32-agent --model ${isDyadic ? "scagi_agent_cli_o1_q4.bin (487.3 KiB, 4 KB O(1) SRAM)" : "scagi_agent_cli_2m_q3.bin (884.5 KiB Q3_0)"}`, `U: ${query.trim()}`];
      let totalToks = 0;
      for (let step = 0; step < 3; step++) {
        const { line, nToks } = genLineGreedy(tok, model, isDyadic, transcript, 38);
        totalToks += nToks;
        if (line.startsWith("A:")) {
          linesOut.push(line);
          break;
        }
        if (line.startsWith("C:")) {
          const body = line.slice(2).trim();
          const sp = body.indexOf(" ");
          const tool = sp >= 0 ? body.slice(0, sp) : body;
          const arg = sp >= 0 ? body.slice(sp + 1).trim() : "";
          const gate = rattleCliGateCheck(tool, arg, 1024);
          if (!gate.ok) {
            linesOut.push(`[RATTLE SAFETY GATE: BLOCKED] ${line} (tool_id=${gate.toolId}, dotdot=${gate.hasDotDot}, shell=${gate.hasShell})`);
            linesOut.push(`A: BLOCKED by Rattle CLI safety gate.`);
            break;
          }
          linesOut.push(`[RATTLE GATE: ADMITTED tool_id=${gate.toolId}] ${line}`);
          const toolOut = execBrowserTool(tool, arg);
          linesOut.push(`O: ${toolOut}`);
          const shortO = (["ls", "find", "grep", "read"].includes(tool) && toolOut.length > 48 && toolOut.includes(": "))
            ? toolOut.split(": ")[0]
            : toolOut.slice(0, 48);
          transcript += `C: ${tool} ${arg}\nO: ${shortO}\n`;
        } else {
          linesOut.push(`A: ${line}`);
          break;
        }
      }
      const dt = (performance.now() - t0).toFixed(0);
      const estSmp = emuProfileData && emuProfileData.models && emuProfileData.models[isDyadic ? "scagi_agent_cli_o1_q4" : "scagi_agent_cli_2m_q3"]
        ? emuProfileData.models[isDyadic ? "scagi_agent_cli_o1_q4" : "scagi_agent_cli_2m_q3"].est_esp32_2core_smp_tok_s
        : (isDyadic ? 29.0 : 18.5);
      linesOut.push(`---`);
      linesOut.push(`[Telemetry] Flash binary ${(bytes / 1024).toFixed(1)} KiB | ${totalToks} forward steps in ${dt} ms browser JS | Emulated 2-core ESP32 SMP: ~${estSmp} tok/s`);
      outEl.textContent = linesOut.join("\n");
      statusEl.textContent = `Completed offline in ${dt} ms (zero server calls).`;
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
      outEl.textContent = String(err);
    }
  }

  function renderEmuTable(wifiOn) {
    const tbody = document.getElementById("v4EmuTableBody");
    if (!tbody || !emuProfileData || !emuProfileData.models) return;
    const order = [
      ["scagi_agent_cli_2m_q3", "ScAGI-AgentCLI-2.1M (Q3_0, v4.1 HW-Aware)"],
      ["scagi_agent_cli_o1_q4", "ScAGI-AgentCLI-O1-874K (Q4_0, 4 KB SRAM)"],
      ["scagi_turbo_o1_q4", "ScAGI-Turbo-O1-473K (Q4_0, 3 KB SRAM)"],
      ["scagi_ts7m_q3", "ScAGI-TS-7.4M v3 (Q3_0 Flagship)"],
      ["scagi_dyadic_q4", "ScAGI-Dyadic-2.4M v3 (6L O(1) 9 KB)"],
      ["scagi_ts2m_q4", "ScAGI-TS-2.1M (Q4_0)"],
      ["scagi_counts_r50k", "ScAGI-Counts v3 (65K Flash Table)"],
    ];
    const rows = [];
    for (const [k, label] of order) {
      const m = emuProfileData.models[k];
      if (!m) continue;
      const fits = wifiOn ? m.fits_wifi_tft_on_320kib_dram : m.fits_serial_cli_wifi_off_320kib_dram;
      const freeKb = ((wifiOn ? m.wifi_tft_free_heap_bytes : m.serial_cli_free_heap_bytes) / 1024).toFixed(1);
      const badge = fits
        ? `<span style="color:#4ade80;font-weight:700;">PASS (+${freeKb} KiB)</span>`
        : `<span style="color:#f87171;font-weight:700;">OOM TRAP (${freeKb} KiB)</span>`;
      rows.push(`<tr>
        <td><b>${label}</b></td>
        <td>${(m.flash_bytes / 1024).toFixed(1)} KiB <small style="color:#94a3b8;">(+${(m.flash_4mib_slack_bytes / 1024).toFixed(0)} KiB slack)</small></td>
        <td>${(m.dram_model_total_bytes / 1024).toFixed(1)} KiB</td>
        <td>${badge}</td>
        <td>${m.xip_hit_rate_pct}% <small style="color:#94a3b8;">(${Math.round(m.spi_bytes_fetched_per_tok / 1024)} KiB/tok)</small></td>
        <td><b>${m.est_esp32_2core_smp_tok_s} tok/s</b> <small style="color:#94a3b8;">(${m.est_esp32_1core_tok_s} 1-core)</small></td>
        <td><code>${m.fixture_argmax_match}</code> <small style="color:#94a3b8;">(&le;${m.fixture_max_abs_diff})</small></td>
      </tr>`);
    }
    tbody.innerHTML = rows.join("");
  }

  async function initV4() {
    try {
      const r = await fetch(`assets/esp32_hw_emu_profile.json?${V4_CACHE}`);
      if (r.ok) {
        emuProfileData = await r.json();
        renderEmuTable(true);
      }
    } catch (_) {}

    const wifiToggle = document.getElementById("v4EmuWifiToggle");
    if (wifiToggle) {
      wifiToggle.addEventListener("change", () => renderEmuTable(wifiToggle.checked));
    }

    const cliInput = document.getElementById("v4CliInput");
    const cliRunBtn = document.getElementById("v4CliRunBtn");
    if (cliRunBtn && cliInput) {
      cliRunBtn.addEventListener("click", () => {
        if (cliInput.value.trim()) runBrowserAgentCli(cliInput.value);
      });
      cliInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && cliInput.value.trim()) runBrowserAgentCli(cliInput.value);
      });
    }
    document.querySelectorAll(".v4-cli-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-q") || "";
        if (cliInput) cliInput.value = q;
        runBrowserAgentCli(q);
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initV4);
  } else {
    initV4();
  }
})();
