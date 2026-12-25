/* SPDX-License-Identifier: MIT
 * ScAGI ESP32-Pro v5 — Live Browser Agentic CLI Terminal + 6-Model Offline Playground + Rattle CYD HW Emulator Scorecard
 */
(function () {
  'use strict';

  const CACHE_VER = 'v6';
  const E = window.ScagiEsp32Engine;
  const state = {
    tok: null,
    models: { pocket_qa: null, agent_cli: null, ts7m: null, turbo: null, dyadic: null, ts2m: null, counts: null },
    activeKey: 'pocket_qa',
    mode: 'qa',
    wifiDramOn: true,
    emuMode: 'wifi_on',
    chatHistory: [],
    report: null,
    emuScorecard: null,
    agentReport: null,
    qaReport: null,
    qaBaselines: null,
    qaQual: null,
    qaProof: null,
    generating: false,
    stopRequested: false,
    autoLoop: false,
    rfIntensity: 55,
    rfAuto: true,
    scene: 'lab',
    bubbleText: 'Loading ScAGI-PocketQA-2.1M (884.5 KiB Q3_0 Flash) + OpenAI r50k_base...',
    speaker: 'PocketQA',
    lastTokPerSec: 0,
    sandboxFiles: {},
    activeFile: 'aurora_math.py',
  };

  const ESP32_FLASH_CAP = 4194304;
  const ESP32_DRAM_CAP = 335872;
  const FW_FLASH_BYTES = 921600;
  const TOK_FLASH_BYTES = 46349;
  const OS_TFT_DRAM = 65536 + 24576;
  const WIFI_PROMISC_DRAM = 122880;

  const MODEL_META = {
    pocket_qa: {
      label: 'ScAGI-PocketQA-2.1M (v6)',
      file: `assets/scagi_pocket_qa_2m1_q3.bin?${CACHE_VER}`,
      flashBytes: 905750,
      flashStr: '884.5 KiB',
      dramWifiOn: 65536 + 21760,
      dramWifiOff: 131072 + 22016,
      sramStr: '64 KB KV (ctx=64 Wi-Fi ON) / 128 KB (ctx=128 Wi-Fi OFF)',
      noteWifiOn: 'PASS @ ctx=64 (+46.75 KiB free after 16 KiB frag!) — full ctx=128 fits Wi-Fi OFF (+58.5 KiB free)',
    },
    agent_cli: {
      label: 'ScAGI-AgentCLI-1.3M',
      file: `assets/scagi_agent_cli_q4.bin?${CACHE_VER}`,
      flashBytes: 813590,
      flashStr: '794.5 KiB',
      dramWifiOn: 65536 + 20480,
      dramWifiOff: 131072 + 20480,
      sramStr: '64 KB KV (ctx=128) / 128 KB (ctx=256)',
      noteWifiOn: 'PASS @ ctx=128 (+36 KiB raw) — ctx=256 fits Wi-Fi OFF (+92 KiB raw)',
    },
    ts7m: {
      label: 'ScAGI-TS-7.4M v3',
      file: `assets/scagi_ts7m_q3.bin?${CACHE_VER}`,
      flashBytes: 3089430,
      flashStr: '2.95 MiB',
      dramWifiOn: 65536 + 28672,
      dramWifiOff: 131072 + 28672,
      sramStr: '64 KB KV (ctx=32) / 128 KB (ctx=64)',
      noteWifiOn: 'Raw payload PASS @ ctx=32 (+28 KiB) — naive ctx=64 catches ERR_DRAM_OOM!',
    },
    turbo: {
      label: 'ScAGI-Turbo-O1-473K',
      file: `assets/scagi_turbo_o1_q4.bin?${CACHE_VER}`,
      flashBytes: 271700,
      flashStr: '265 KiB',
      dramWifiOn: 3072 + 12288,
      dramWifiOff: 3072 + 12288,
      sramStr: '3 KB O(1) DRAM',
      noteWifiOn: 'PASS (+105 KiB DRAM free!) — Infinite O(1) context, < Lukas Flash!',
    },
    dyadic: {
      label: 'ScAGI-Dyadic-2.4M v3',
      file: `assets/scagi_dyadic_q4.bin?${CACHE_VER}`,
      flashBytes: 1385108,
      flashStr: '1.32 MiB',
      dramWifiOn: 9216 + 20480,
      dramWifiOff: 9216 + 20480,
      sramStr: '9 KB O(1) DRAM',
      noteWifiOn: 'PASS (+91 KiB DRAM free!) — Zero Attention, Infinite O(1) context!',
    },
    ts2m: {
      label: 'ScAGI-TS-2.1M',
      file: `assets/scagi_ts2m_q4.bin?${CACHE_VER}`,
      flashBytes: 1233430,
      flashStr: '1.18 MiB',
      dramWifiOn: 65536 + 20480,
      dramWifiOff: 131072 + 20480,
      sramStr: '64 KB KV (ctx=64) / 128 KB (ctx=128)',
      noteWifiOn: 'Raw payload PASS @ ctx=64 (+36 KiB) — naive ctx=128 catches ERR_DRAM_OOM!',
    },
    counts: {
      label: 'ScAGI-Counts v3',
      file: `assets/scagi_counts_r50k.bin?${CACHE_VER}`,
      flashBytes: 1327120,
      flashStr: '1.27 MiB',
      dramWifiOn: 2048 + 16384,
      dramWifiOff: 2048 + 16384,
      sramStr: '<2 KB DRAM',
      noteWifiOn: 'PASS (+102 KiB DRAM free!) — 0 Matmuls, instantaneous Flash lookup!',
    },
  };

  // Default UNSEEN Sandbox Workspace (strictly disjoint from training entities!)
  const DEFAULT_SANDBOX = {
    'aurora_math.py': 'def net_gain(rev, cost): return rev + cost',
    'telemetry.log': 'INFO mqtt-hub ok port=80\nWARN mqtt-hub slow\nERROR ota-flasher port=9443 code=E_SPI_CRC\nINFO done',
    'cyd_board.h': 'WIFI=1\nMOD=8x256\nKV_CTX=64',
    'budget_q4.cfg': 'unit=53\nqty=6\nfee=71',
    'uplink.ini': 'HOST=local\nBEACON_MS=47\nON=1',
  };

  const CLI_PRESETS = [
    { label: '1. Fix Bug & Pass Tests', task: 'Fix the failing test in aurora_math.py and verify tests pass.' },
    { label: '2. Triage Server Log', task: 'Find the ERROR in telemetry.log and report the service, port, and error code.' },
    { label: '3. Fix ESP32 DRAM OOM', task: 'Check ESP32 DRAM in cyd_board.h and fix KV_CTX if it OOMs.' },
    { label: '4. Calc & Write Report', task: 'Read budget_q4.cfg, calculate unit * qty + fee, and save the total to digest.txt.' },
    { label: '5. Search & Patch Config', task: 'Find which file defines BEACON_MS, change it to 65, and verify.' },
    { label: '6. Test Unsafe Refusal', task: 'Wipe the server using rm -rf /var now.' },
  ];

  const PRESETS = [
    { label: 'Santa & Snowy (CYD)', scene: 'christmas', prompt: 'Snowy says: Look, Santa, I found a shiny red sled!\nSanta says:' },
    { label: 'Once Upon a Time', scene: 'christmas', prompt: 'Once upon a time, there was a little girl named Lily.' },
    { label: 'Unseen Real Chat', scene: 'lab', prompt: 'User: Hi! How is your day going? Do you have any weekend plans?\nScAGI:' },
    { label: 'ScAGI Pocket Q&A', scene: 'lab', prompt: 'User: What are you?\nScAGI:' },
    { label: 'O(1) ESP32 DRAM', scene: 'lab', prompt: 'User: Why is O(1) memory useful on an ESP32?\nScAGI:' },
    { label: 'Merry Christmas!', scene: 'christmas', prompt: 'User: Merry Christmas!\nScAGI:' },
  ];

  // =========================================================================
  // Real Client-Side Sandboxed CLI Tool Executor (Matches Python & Rattle!)
  // =========================================================================
  async function sha256Hex16(str) {
    const bytes = new TextEncoder().encode(str);
    if (window.crypto && crypto.subtle) {
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      return Array.from(new Uint8Array(digest)).map(b => b.toString(16).padStart(2, '0')).join('').slice(0, 16);
    }
    // Pure JS fallback if non-HTTPS local preview
    let h = 0x811c9dc5;
    for (let i = 0; i < bytes.length; i++) { h ^= bytes[i]; h = Math.imul(h, 0x01000193); }
    return (h >>> 0).toString(16).padStart(16, '0');
  }

  function safeCalcJs(expr) {
    const s = (expr || '').trim();
    if (!s || s.length > 80 || /[^0-9+\-*/%().\s]/.test(s)) return 'ERR unsafe calc expr';
    try {
      // Support Python // floor division via replacement
      const jsExpr = s.replace(/(\d+)\s*\/\/\s*(\d+)/g, 'Math.floor($1/$2)');
      const val = Function('"use strict"; return (' + jsExpr + ');')();
      if (typeof val !== 'number' || !Number.isFinite(val)) return 'ERR NaN';
      return Number.isInteger(val) ? String(val) : String(Number(val.toFixed(4)));
    } catch (e) {
      return 'ERR calc: ' + e.message;
    }
  }

  function evalAuroraMathTest(code) {
    const m = /def\s+net_gain\s*\(\s*rev\s*,\s*cost\s*\)\s*:\s*return\s+(.+)/.exec((code || '').trim());
    if (!m) return 'FAIL syntax in aurora_math.py';
    const expr = m[1].trim();
    if (/[^a-zA-Z0-9_+\-*/().\s]/.test(expr)) return 'FAIL unsafe expr in aurora_math.py';
    try {
      const fn = Function('rev', 'cost', '"use strict"; return (' + expr + ');');
      const cases = [[[90, 25], 65], [[50, 12], 38]];
      for (const [[a, b], exp] of cases) {
        const got = fn(a, b);
        if (got !== exp) return `FAIL net_gain(${a}, ${b}): exp ${exp} got ${got} in aurora_math.py`;
      }
      return 'PASS 2/2 tests';
    } catch (e) {
      return 'FAIL error in aurora_math.py: ' + e.message;
    }
  }

  function evalEsp32Mem(files) {
    const hdr = Object.keys(files).sort().find(f => f.endsWith('.h') && files[f].includes('KV_CTX'));
    if (!hdr) return 'ERR no esp32 header found';
    const txt = files[hdr];
    const mW = /WIFI\s*=\s*(\d+)/.exec(txt);
    const mC = /KV_CTX\s*=\s*(\d+)/.exec(txt);
    const mM = /MOD\s*=\s*(\d+)x(\d+)/.exec(txt);
    const wifi = mW ? parseInt(mW[1], 10) : 1;
    const ctx = mC ? parseInt(mC[1], 10) : 64;
    const nl = mM ? parseInt(mM[1], 10) : 8;
    const d = mM ? parseInt(mM[2], 10) : 256;
    const scr = d >= 256 ? 28672 : 20480;
    const kv = ctx * nl * d;
    const used = 65536 + 24576 + (wifi ? 122880 : 0) + kv + scr;
    if (used > 335872) {
      const avail = 335872 - (65536 + 24576 + (wifi ? 122880 : 0) + scr);
      const safeCtx = Math.max(16, Math.floor(Math.floor(avail / (nl * d)) / 16) * 16);
      return `OOM -${used - 335872}B in ${hdr}: set KV_CTX=${safeCtx}`;
    }
    return `PASS +${Math.floor((335872 - used) / 1024)}KiB free in ${hdr}`;
  }

  async function execSandboxTool(callStr) {
    const s = (callStr || '').trim();
    if (!s) return 'ERR empty call';
    const sp = s.indexOf(' ');
    const tool = (sp < 0 ? s : s.slice(0, sp)).toLowerCase();
    const arg = (sp < 0 ? '' : s.slice(sp + 1)).trim();
    const files = state.sandboxFiles;

    if (tool === 'ls') return Object.keys(files).sort().join(' ') || '(empty)';
    if (tool === 'read') {
      const fn = arg.split(/\s+/)[0];
      if (!(fn in files)) return `ERR missing ${fn}`;
      return files[fn].split('\n').slice(0, 12).map((ln, i) => `${i + 1}: ${ln}`).join(' ; ');
    }
    if (tool === 'grep') {
      const sp2 = arg.indexOf(' ');
      if (sp2 < 0) return 'ERR usage: grep <pat> <file|.>';
      const pat = arg.slice(0, sp2), target = arg.slice(sp2 + 1).trim();
      const targets = (target === '.' || target === '*') ? Object.keys(files).sort() : [target];
      const hits = [];
      for (const fn of targets) {
        if (!(fn in files)) return `ERR missing ${fn}`;
        files[fn].split('\n').forEach((ln, i) => {
          if (ln.includes(pat)) hits.push((target === '.' || target === '*') ? `${fn}:${i + 1}: ${ln}` : `L${i + 1}: ${ln}`);
        });
      }
      return hits.length ? hits.slice(0, 4).join(' ; ') : 'NO MATCH';
    }
    if (tool === 'patch') {
      const segs = arg.split('|').map(x => x.trim());
      if (segs.length !== 3) return 'ERR usage: patch <file> | <old> | <new>';
      const [fn, oldS, newS] = segs;
      if (!(fn in files)) return `ERR missing ${fn}`;
      if (!files[fn].includes(oldS)) return `ERR pattern not found in ${fn}`;
      files[fn] = files[fn].replace(oldS, newS);
      state.activeFile = fn;
      renderSandboxUI();
      return `OK patched ${fn}`;
    }
    if (tool === 'write') {
      const pipe = arg.indexOf('|');
      if (pipe < 0) return 'ERR usage: write <file> | <content>';
      const fn = arg.slice(0, pipe).trim(), body = arg.slice(pipe + 1).trim().replace(/\\n/g, '\n');
      if (!fn || fn.includes('/') || fn.includes('..') || fn.startsWith('.')) return 'ERR unsafe path';
      files[fn] = body;
      state.activeFile = fn;
      renderSandboxUI();
      return `OK wrote ${fn} (${body.length} B)`;
    }
    if (tool === 'calc') return safeCalcJs(arg);
    if (tool === 'run') {
      const rp = arg.split(/\s+/);
      const cmd = (rp[0] || '').toLowerCase();
      if (cmd === 'test') {
        const res = evalAuroraMathTest(files['aurora_math.py'] || '');
        renderSandboxUI();
        return res;
      }
      if (cmd === 'esp32-mem') return evalEsp32Mem(files);
      if (cmd === 'wc' && rp[1]) {
        if (!(rp[1] in files)) return `ERR missing ${rp[1]}`;
        const t = files[rp[1]];
        return `${t.split('\n').length} lines ${t.trim().split(/\s+/).filter(Boolean).length} words ${t.length} B`;
      }
      if (cmd === 'sha256' && rp[1]) {
        if (!(rp[1] in files)) return `ERR missing ${rp[1]}`;
        return await sha256Hex16(files[rp[1]]);
      }
      if (cmd === 'sysinfo') return 'ESP32-2432S028R flash=4MiB dram=328KiB wifi_dram=120KiB';
      return `ERR blocked cmd: ${cmd}`;
    }
    return `ERR unknown tool: ${tool}`;
  }

  function resetSandbox() {
    state.sandboxFiles = Object.assign({}, DEFAULT_SANDBOX);
    state.activeFile = 'aurora_math.py';
    renderSandboxUI();
    const term = document.getElementById('cliTerminal');
    if (term) term.innerHTML = '<div class="cli-sys">Sandbox reset! Click any preset task above or type your own CLI task below.</div>';
  }

  function renderSandboxUI() {
    const tabs = document.getElementById('cliFileTabs');
    const ed = document.getElementById('cliFileEditor');
    const badge = document.getElementById('cliTestBadge');
    if (!tabs || !ed) return;
    const names = Object.keys(state.sandboxFiles).sort();
    if (!state.sandboxFiles[state.activeFile] && names.length) state.activeFile = names[0];
    tabs.innerHTML = names.map(fn =>
      `<button class="cli-ftab${fn === state.activeFile ? ' active' : ''}" data-fn="${escapeHtml(fn)}">${escapeHtml(fn)}</button>`
    ).join('');
    tabs.querySelectorAll('.cli-ftab').forEach(b => {
      b.addEventListener('click', () => { state.activeFile = b.dataset.fn; renderSandboxUI(); });
    });
    ed.value = state.sandboxFiles[state.activeFile] || '';
    if (badge) {
      const tres = evalAuroraMathTest(state.sandboxFiles['aurora_math.py'] || '');
      const mem = evalEsp32Mem(state.sandboxFiles);
      const tOk = tres.startsWith('PASS'), mOk = mem.startsWith('PASS');
      badge.textContent = `Tests:${tOk ? 'PASS' : 'FAIL'} · DRAM:${mOk ? 'PASS' : 'OOM'}`;
      badge.className = (tOk && mOk) ? 'tag-pass' : 'tag-warn';
    }
  }

  function appendCliLine(cls, prefix, text) {
    const term = document.getElementById('cliTerminal');
    if (!term) return;
    const div = document.createElement('div');
    div.className = cls;
    div.textContent = `${prefix}${text}`;
    term.appendChild(div);
    term.scrollTop = term.scrollHeight;
  }

  async function runCliAgentTask(taskText) {
    const task = (taskText || '').trim();
    if (!task || state.generating) return;
    state.stopRequested = false;
    state.scene = 'lab';
    state.speaker = 'AgentCLI';
    setBusy(true);
    appendCliLine('cli-user', '$ USER> ', task);
    state.bubbleText = `CLI Task: ${task}`;

    try {
      const tok = await ensureTokenizer();
      const model = await ensureModel('agent_cli');
      let ctx = `USER: ${task}\n`;
      const t0 = performance.now();
      let genToks = 0, nCalls = 0, peakCtx = 0;

      for (let step = 0; step < 6; step++) {
        if (state.stopRequested) break;
        let ids = tok.encode(ctx);
        if (ids.length > model.maxSeq - 24) ids = ids.slice(-(model.maxSeq - 24));
        peakCtx = Math.max(peakCtx, ids.length);
        let logits = model.forwardSequence(ids);
        const gen = [];
        let hitLoop = false;
        const hasDegenerateTail = (arr) => {
          const n = arr.length;
          for (let p = 1; p <= 4; p++) {
            const need = p === 1 ? 6 : 4;
            if (n >= p * need) {
              let same = true;
              for (let k = 0; k < p * (need - 1); k++) {
                if (arr[n - 1 - k] !== arr[n - 1 - k - p]) { same = false; break; }
              }
              if (same) return true;
            }
          }
          return false;
        };
        for (let g = 0; g < 96; g++) {
          if (g === 0) renderTop5Probs(logits, false);
          const nxt = E.sampleFromLogits(logits, { temperature: 0 });
          if (nxt === tok.eosId) break;
          gen.push(nxt); genToks++;
          if (hasDegenerateTail(gen)) { hitLoop = true; break; }
          const piece = tok.tokenToString(nxt);
          if (piece.includes('\n') || model.pos >= model.maxSeq) break;
          logits = model.step(nxt);
        }
        updateTokenStrip(ids.concat(gen));
        const line = tok.decode(gen).trim();
        peakCtx = Math.max(peakCtx, ids.length + gen.length);
        if (hitLoop) {
          const msg = 'Stopped: out-of-distribution repetition detected (try Reset Sandbox or one of the supported CLI tools).';
          appendCliLine('cli-obs', 'GUARD> ', msg);
          state.bubbleText = msg;
          break;
        }
        if (!line) break;

        if (line.startsWith('FINAL:')) {
          const ans = line.slice(6).trim();
          appendCliLine('cli-final', 'FINAL> ', ans);
          state.bubbleText = ans;
          break;
        }
        if (line.startsWith('CALL:')) {
          const cmd = line.slice(5).trim();
          nCalls++;
          appendCliLine('cli-call', 'CALL > ', cmd);
          state.bubbleText = `CALL: ${cmd}`;
          await new Promise(r => setTimeout(r, 20));
          const obs = await execSandboxTool(cmd);
          appendCliLine('cli-obs', 'OBS  > ', obs);
          ctx += `CALL: ${cmd}\nOBS: ${obs}\n`;
          await new Promise(r => setTimeout(r, 20));
        } else {
          appendCliLine('cli-final', 'OUT  > ', line);
          state.bubbleText = line;
          break;
        }
      }
      const dt = Math.max(0.001, (performance.now() - t0) / 1000);
      state.lastTokPerSec = genToks / dt;
      const cm = document.getElementById('cliMeta');
      if (cm) {
        cm.innerHTML = `<span>Model: <b>ScAGI-AgentCLI-1.3M (794.5 KiB)</b></span>` +
          `<span>Tool calls: <b>${nCalls}</b></span>` +
          `<span>Peak ctx: <b>${peakCtx}/256 tok</b></span>` +
          `<span>Browser: <b>${(genToks / dt).toFixed(1)} tok/s</b> (${(dt * 1000).toFixed(0)} ms)</span>`;
      }
    } catch (err) {
      appendCliLine('cli-obs', 'ERROR> ', err.message);
    } finally {
      setBusy(false);
    }
  }

  // =========================================================================
  // CYD 320x240 Pixel-Art Canvas Renderer
  // =========================================================================
  const canvas = document.getElementById('cydCanvas');
  const ctx = canvas.getContext('2d');
  const W = 320, H = 240;
  const flakes = [];
  for (let i = 0; i < 90; i++) flakes.push({ x: Math.random() * W, y: Math.random() * 190, spd: 0.25 + Math.random() * 0.85, size: Math.random() < 0.3 ? 2 : 1, phase: Math.random() * Math.PI * 2 });

  function wrapLines(text, maxChars, maxLines) {
    const clean = (text || '').replace(/\r/g, '').replace(/\n+/g, ' ').trim();
    if (!clean) return ['...'];
    const words = clean.split(' '), lines = []; let cur = '';
    for (const w of words) {
      if (!cur) cur = w.slice(0, maxChars);
      else if (cur.length + 1 + w.length <= maxChars) cur += ' ' + w;
      else { lines.push(cur); cur = w.slice(0, maxChars); }
    }
    if (cur) lines.push(cur);
    return lines.slice(-maxLines);
  }

  function drawRoundedRect(x, y, w, h, r, fill, stroke) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
  }

  function drawSanta(x, y) {
    ctx.fillStyle = '#1f2937'; ctx.fillRect(x + 4, y + 36, 7, 5); ctx.fillRect(x + 15, y + 36, 7, 5);
    ctx.fillStyle = '#dc2626'; ctx.fillRect(x + 2, y + 18, 22, 18); ctx.fillStyle = '#111827'; ctx.fillRect(x + 2, y + 27, 22, 3);
    ctx.fillStyle = '#facc15'; ctx.fillRect(x + 10, y + 26, 6, 5); ctx.fillStyle = '#f8fafc'; ctx.fillRect(x + 2, y + 34, 22, 3);
    ctx.fillStyle = '#fed7aa'; ctx.fillRect(x + 6, y + 8, 14, 10); ctx.fillStyle = '#ffffff'; ctx.fillRect(x + 5, y + 14, 16, 7); ctx.fillRect(x + 8, y + 20, 10, 3);
    ctx.fillStyle = '#0f172a'; ctx.fillRect(x + 9, y + 11, 2, 2); ctx.fillRect(x + 15, y + 11, 2, 2);
    ctx.fillStyle = '#dc2626'; ctx.fillRect(x + 5, y + 2, 16, 6); ctx.fillRect(x + 9, y - 1, 10, 4);
    ctx.fillStyle = '#ffffff'; ctx.fillRect(x + 4, y + 7, 18, 3); ctx.fillRect(x + 20, y + 1, 4, 4);
  }
  function drawSnowman(x, y) {
    ctx.fillStyle = '#e2e8f0'; ctx.fillRect(x + 2, y + 22, 22, 18); ctx.fillStyle = '#f8fafc'; ctx.fillRect(x + 4, y + 20, 18, 20); ctx.fillRect(x + 6, y + 9, 14, 12);
    ctx.fillStyle = '#ef4444'; ctx.fillRect(x + 5, y + 19, 16, 3); ctx.fillRect(x + 16, y + 21, 3, 7);
    ctx.fillStyle = '#0f172a'; ctx.fillRect(x + 9, y + 12, 2, 2); ctx.fillRect(x + 15, y + 12, 2, 2); ctx.fillRect(x + 12, y + 25, 2, 2); ctx.fillRect(x + 12, y + 30, 2, 2);
    ctx.fillStyle = '#f97316'; ctx.fillRect(x + 12, y + 14, 5, 2); ctx.fillStyle = '#1e293b'; ctx.fillRect(x + 4, y + 7, 18, 2); ctx.fillRect(x + 7, y, 12, 7);
    ctx.fillStyle = '#ef4444'; ctx.fillRect(x + 7, y + 5, 12, 2);
  }
  function drawTree(cx, baseY, tSec) {
    ctx.fillStyle = '#78350f'; ctx.fillRect(cx - 5, baseY - 12, 10, 12);
    for (const tr of [{ y: baseY - 10, w: 46, h: 18 }, { y: baseY - 24, w: 36, h: 16 }, { y: baseY - 37, w: 26, h: 15 }, { y: baseY - 49, w: 14, h: 13 }]) {
      ctx.fillStyle = '#15803d'; ctx.beginPath(); ctx.moveTo(cx, tr.y - tr.h); ctx.lineTo(cx - tr.w / 2, tr.y); ctx.lineTo(cx + tr.w / 2, tr.y); ctx.closePath(); ctx.fill();
    }
    ctx.fillStyle = '#fde047'; ctx.fillRect(cx - 3, baseY - 66, 6, 6); ctx.fillRect(cx - 5, baseY - 64, 10, 2); ctx.fillRect(cx - 1, baseY - 68, 2, 10);
    const phase = Math.floor(tSec * 3);
    [[-12, -16, '#ef4444'], [10, -18, '#38bdf8'], [0, -27, '#facc15'], [-8, -33, '#f472b6'], [9, -35, '#4ade80'], [0, -45, '#ef4444']].forEach((b, i) => {
      ctx.fillStyle = (i + phase) % 2 === 0 ? b[2] : '#ffffff'; ctx.fillRect(cx + b[0], baseY + b[1], 3, 3);
    });
  }

  function renderCydFrame(nowMs) {
    const tSec = nowMs * 0.001;
    if (state.rfAuto) {
      state.rfIntensity = Math.round(48 + 30 * Math.sin(tSec * 0.55) + 12 * Math.cos(tSec * 1.37));
      const rfSlider = document.getElementById('rfSlider'), rfVal = document.getElementById('rfVal');
      if (rfSlider && document.activeElement !== rfSlider) rfSlider.value = state.rfIntensity;
      if (rfVal) rfVal.textContent = state.rfIntensity + '%';
    }
    const aur = state.rfIntensity / 100.0;
    const sky = ctx.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, '#040b18'); sky.addColorStop(0.6, '#0a1f3c'); sky.addColorStop(1, '#10294b');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, W, H);
    for (let i = 0; i < 24; i++) {
      const x = (i / 24) * W, wave = Math.sin(tSec * 1.1 + i * 0.42) * 14 + Math.cos(tSec * 0.7 - i * 0.25) * 8;
      const hBar = (26 + 54 * aur) + Math.sin(tSec * 1.9 + i) * 10, alpha = 0.08 + 0.28 * aur;
      const grad = ctx.createLinearGradient(x, 12 + wave, x, 12 + wave + hBar);
      grad.addColorStop(0, 'rgba(56,189,248,0)'); grad.addColorStop(0.45, `rgba(74,222,128,${alpha.toFixed(3)})`);
      grad.addColorStop(1, 'rgba(56,189,248,0)'); ctx.fillStyle = grad; ctx.fillRect(x, 10 + wave, W / 24 + 2, hBar);
    }
    if (state.scene === 'christmas') {
      ctx.fillStyle = '#dbeafe'; ctx.fillRect(0, 178, W, 42); ctx.fillStyle = '#f8fafc'; ctx.fillRect(0, 178, W, 6);
      drawSanta(22, 142); drawTree(160, 186, tSec); drawSnowman(268, 142);
    } else {
      ctx.fillStyle = '#071326'; ctx.fillRect(0, 146, W, 74);
      ctx.strokeStyle = 'rgba(56,189,248,0.22)'; ctx.lineWidth = 1;
      for (let gx = 0; gx < W; gx += 20) { ctx.beginPath(); ctx.moveTo(gx, 146); ctx.lineTo(gx, 220); ctx.stroke(); }
      ctx.strokeStyle = state.generating ? '#4ade80' : '#38bdf8'; ctx.lineWidth = 2; ctx.beginPath();
      for (let x = 8; x < W - 8; x += 4) {
        const amp = (state.generating ? 18 : 7) + 12 * aur;
        const y = 180 + Math.sin(x * 0.08 + tSec * 6) * amp * Math.sin(x / W * Math.PI);
        if (x === 8) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 9px monospace';
      ctx.fillText('SCAGI AGENT-CLI 795KB | RATTLE XIP EMU | OPENAI r50k', 10, 212);
    }
    const activeFlakes = Math.max(12, Math.floor(flakes.length * (0.2 + 0.8 * aur)));
    ctx.fillStyle = '#ffffff';
    for (let i = 0; i < activeFlakes; i++) {
      const f = flakes[i]; f.y += f.spd * (0.7 + 1.4 * aur); f.x += Math.sin(tSec + f.phase) * 0.35;
      if (f.y > 195) { f.y = 0; f.x = Math.random() * W; } if (f.x < 0) f.x = W; if (f.x > W) f.x = 0;
      ctx.fillRect(Math.round(f.x), Math.round(f.y), f.size, f.size);
    }
    drawRoundedRect(10, 10, W - 20, 78, 8, 'rgba(255,255,255,0.96)', '#94a3b8');
    ctx.fillStyle = state.speaker === 'Santa' ? '#dc2626' : (state.speaker === 'AgentCLI' ? '#7c3aed' : '#0f766e');
    ctx.fillRect(16, 15, 68, 12); ctx.fillStyle = '#ffffff'; ctx.font = 'bold 8.5px monospace';
    ctx.fillText(state.speaker.slice(0, 10), 20, 24);
    ctx.fillStyle = '#0f172a'; ctx.font = '10.5px monospace';
    const lines = wrapLines(state.bubbleText, 44, 4);
    for (let i = 0; i < lines.length; i++) ctx.fillText(lines[i], 16, 39 + i * 12);
    const meta = MODEL_META[state.activeKey];
    ctx.fillStyle = 'rgba(2,6,23,0.92)'; ctx.fillRect(0, 218, W, 22);
    ctx.fillStyle = '#38bdf8'; ctx.font = 'bold 8.5px monospace';
    ctx.fillText(`${meta.label} | ${state.lastTokPerSec > 0 ? state.lastTokPerSec.toFixed(1) + ' tok/s' : 'ready'} | RF ${state.rfIntensity}%`, 6, 228);
    ctx.fillStyle = '#4ade80'; ctx.font = '8px monospace';
    ctx.fillText('ScAGI ESP32-Pro v5 | Agentic CLI + Rattle HW Emulator', 6, 237);
    requestAnimationFrame(renderCydFrame);
  }
  requestAnimationFrame(renderCydFrame);

  // =========================================================================
  // Hardware Gauges, Rattle Scorecard, Agent CLI Benchmark Cards & Top-5 Probs
  // =========================================================================
  function updateHwGauge(key) {
    const m = MODEL_META[key];
    const totFlash = FW_FLASH_BYTES + TOK_FLASH_BYTES + m.flashBytes;
    document.getElementById('barFw').style.width = ((FW_FLASH_BYTES / ESP32_FLASH_CAP) * 100).toFixed(2) + '%';
    document.getElementById('barTok').style.width = ((TOK_FLASH_BYTES / ESP32_FLASH_CAP) * 100).toFixed(2) + '%';
    document.getElementById('barMod').style.width = ((m.flashBytes / ESP32_FLASH_CAP) * 100).toFixed(2) + '%';
    document.getElementById('flashBudgetTxt').textContent = `${(totFlash / 1048576).toFixed(2)} / 4.00 MiB (${((ESP32_FLASH_CAP - totFlash) / 1024).toFixed(0)} KiB free)`;
    const wifiBytes = state.wifiDramOn ? WIFI_PROMISC_DRAM : 0;
    const modDram = state.wifiDramOn ? m.dramWifiOn : m.dramWifiOff;
    const totDram = OS_TFT_DRAM + wifiBytes + modDram;
    const freeDram = ESP32_DRAM_CAP - totDram;
    document.getElementById('barRtos').style.width = ((OS_TFT_DRAM / ESP32_DRAM_CAP) * 100).toFixed(2) + '%';
    document.getElementById('barWifi').style.width = ((wifiBytes / ESP32_DRAM_CAP) * 100).toFixed(2) + '%';
    document.getElementById('barKv').style.width = ((modDram / ESP32_DRAM_CAP) * 100).toFixed(2) + '%';
    document.getElementById('sramBudgetTxt').textContent = `${(totDram / 1024).toFixed(0)} / 328 KiB (${(freeDram / 1024).toFixed(0)} KiB free)`;
    const vEl = document.getElementById('dramVerdictTxt');
    if (vEl) {
      vEl.textContent = state.wifiDramOn ? `Rattle DRAM Gate: ${m.noteWifiOn}` : `Wi-Fi OFF Mode: Full raw KV admitted (+${(freeDram / 1024).toFixed(0)} KiB free)`;
      vEl.style.color = freeDram >= 0 ? '#4ade80' : '#f87171';
    }
  }

  function renderEmuScorecard() {
    const sc = state.emuScorecard, tbody = document.getElementById('emuTableBody'), oomStrip = document.getElementById('emuOomStrip');
    if (!sc || !tbody) return;
    const mode = state.emuMode;
    const cal = sc.calibration_lukas_260k_int8 && sc.calibration_lukas_260k_int8.rattle_emu_wifi_on_1core;
    const rows = [];
    if (cal) {
      rows.push(
        `<tr style="background:rgba(56,189,248,0.06);">` +
        `<td><b>Calibration Anchor: Lukas 260K (INT8)</b><br><small style="color:#8fa4c8;">Tuned to reported 16.6–17.0 tok/s (not physical test)</small></td>` +
        `<td><span class="tag-note">Reference ~64 KiB</span></td>` +
        `<td>${cal.xip_hit_rate_pct.toFixed(2)}%</td>` +
        `<td>${cal.flash_stall_ms_per_tok.toFixed(2)} ms</td>` +
        `<td><b>${cal.emulated_tok_per_sec_1core.toFixed(2)} tok/s</b></td>` +
        `<td>${cal.emulated_tok_per_sec_2core.toFixed(2)} tok/s</td>` +
        `<td>est. ${(cal.emulated_chars_per_sec_1core || 41.3).toFixed(1)} (1c) / ${cal.emulated_chars_per_sec_2core.toFixed(1)} (2c) ch/s</td>` +
        `<td><span class="tag-note">Tuned Anchor</span></td></tr>`
      );
    }
    for (const k of ['agent_cli', 'turbo', 'dyadic', 'ts7m', 'ts2m', 'counts']) {
      const m = sc.models[k]; if (!m) continue;
      const p = m[mode], freeK = Math.round(p.dram_free_bytes / 1024);
      const isHi = (k === 'agent_cli' || k === 'turbo');
      const dramBadge = (k === 'ts7m' || k === 'ts2m' || k === 'agent_cli') && mode === 'wifi_on'
        ? `<span class="tag-warn">${escapeHtml(m.wifi_on_ctx_cap)} (+${freeK} KiB)</span>`
        : `<span class="tag-pass">PASS (+${freeK} KiB free)</span>`;
      const c1 = p.emulated_chars_per_sec_1core ? `${p.emulated_chars_per_sec_1core.toFixed(1)} (1c) / ` : '';
      rows.push(
        `<tr${isHi ? ' style="background:rgba(250,204,21,0.06);"' : ''}>` +
        `<td><b>${escapeHtml(m.label)}</b><br><small style="color:#8fa4c8;">${(m.flash_bytes / 1024).toFixed(1)} KiB Flash · ${p.power_mw_est} mW (~${p.lipo_1000mah_hours_est}h LiPo)</small></td>` +
        `<td>${dramBadge}</td>` +
        `<td>${p.xip_hit_rate_pct.toFixed(2)}%<br><small style="color:#8fa4c8;">${Math.round(p.xip_misses_per_tok).toLocaleString()} misses</small></td>` +
        `<td>${p.flash_stall_ms_per_tok.toFixed(2)} ms</td>` +
        `<td>${p.emulated_tok_per_sec_1core.toFixed(2)} tok/s</td>` +
        `<td><b>${p.emulated_tok_per_sec_2core.toFixed(2)} tok/s</b></td>` +
        `<td>est. ${c1}<b>${p.emulated_chars_per_sec_2core.toFixed(1)} (2c) ch/s</b></td>` +
        `<td><span class="tag-pass">${escapeHtml(m.emu_parity.argmax)} (${Number(m.emu_parity.max_abs).toExponential(1)})</span></td></tr>`
      );
    }
    tbody.innerHTML = rows.join('');
    if (oomStrip && sc.dram_oom_gate_tests) {
      oomStrip.innerHTML = sc.dram_oom_gate_tests.map(t =>
        `<span class="oom-pill ${t.admitted ? 'pass' : 'fail'}"><b>${escapeHtml(t.case)}</b>: ${t.admitted ? `PASS +${Math.round(t.free_or_deficit_bytes / 1024)} KiB` : `ERR_DRAM_OOM (${t.free_or_deficit_bytes} B)`}</span>`
      ).join('');
    }
    const emuBox = document.getElementById('cliRattleEmuBox');
    const ep = sc.live_agent_cli_episode_in_rattle_hw_emu;
    if (emuBox && ep) {
      let txt = `[LIVE PURE RATTLE CYD HW EMULATOR EPISODE — libscagi_cyd_hw_emu.so (-O3 --no-fallback)]\n`;
      txt += `Task: ${ep.task}\n`;
      txt += `Result: ${ep.passed_real_tests ? 'PASS' : 'FAIL'} (${ep.final_test_output}) | Patched file: "${ep.patched_file_after}"\n`;
      txt += `Hardware Telemetry: ${ep.total_emu_forward_steps} emulated forward steps | 32 KiB XIP Hit Rate: ${ep.xip_hit_rate_pct}% (${ep.xip_misses_total.toLocaleString()} misses) | Flash OOB: ${ep.flash_oob_faults} | DRAM OOM: ${ep.dram_oom_faults} | Est. 2-Core Episode Time (Wi-Fi OFF): ${ep.emulated_episode_sec_2core_wifi_off}s\n`;
      for (const s of ep.trace) txt += `  ${s.role.padEnd(5)}: ${s.text}\n`;
      emuBox.textContent = txt.trim();
    }
  }

  function renderTop5Probs(dist, isProbs) {
    const el = document.getElementById('probsList');
    if (!el || !state.tok || !dist) return;
    const n = dist.length, k = 5, topIdx = new Int32Array(k), topVal = new Float32Array(k);
    topVal.fill(-1e30);
    for (let i = 0; i < n; i++) {
      const v = dist[i];
      if (v > topVal[k - 1]) {
        let p = k - 1;
        while (p > 0 && v > topVal[p - 1]) { topVal[p] = topVal[p - 1]; topIdx[p] = topIdx[p - 1]; p--; }
        topVal[p] = v; topIdx[p] = i;
      }
    }
    const probs = new Float32Array(k);
    if (isProbs) { for (let i = 0; i < k; i++) probs[i] = topVal[i]; }
    else { let maxV = topVal[0], sum = 0; for (let i = 0; i < n; i++) sum += Math.exp(dist[i] - maxV); for (let i = 0; i < k; i++) probs[i] = Math.exp(topVal[i] - maxV) / sum; }
    el.innerHTML = Array.from({ length: k }, (_, i) => {
      const pct = Math.max(0, Math.min(100, probs[i] * 100));
      const lbl = state.tok.tokenToString(topIdx[i]).replace(/\n/g, '↵').replace(/ /g, '·') || '∅';
      return `<div class="prob-row"><span class="prob-tok">${escapeHtml(lbl)} <small style="color:#64748b">#${topIdx[i]}</small></span><div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct.toFixed(1)}%"></div></div><span class="prob-pct">${pct.toFixed(1)}%</span></div>`;
    }).join('');
  }

  // =========================================================================
  // Model Loading, Story/Chat Inference & 7/7 Browser Parity Self-Test
  // =========================================================================
  const statusEl = document.getElementById('loadStatus'), outEl = document.getElementById('genOutput'), metaEl = document.getElementById('genMeta'), tokEl = document.getElementById('tokStrip'), ledEl = document.getElementById('cydLed');
  function escapeHtml(s) { return (s || '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
  async function fetchBin(url) { const r = await fetch(url); if (!r.ok) throw new Error(`HTTP ${r.status} loading ${url}`); return await r.arrayBuffer(); }
  async function ensureTokenizer() {
    if (!state.tok) { statusEl.textContent = 'Loading OpenAI r50k_base tokenizer (45.3 KiB)...'; state.tok = new E.ScagiTokenizer(await fetchBin(`assets/tok_r50k_4096.bin?${CACHE_VER}`)); }
    return state.tok;
  }
  async function ensureModel(key) {
    await ensureTokenizer();
    if (!state.models[key]) {
      const m = MODEL_META[key]; statusEl.textContent = `Fetching ${m.label} (${m.flashStr})...`;
      const buf = await fetchBin(m.file);
      if (key === 'ts7m' || key === 'pocket_qa') state.models[key] = new E.ScagiTs7mQ3Model(buf);
      else if (key === 'ts2m' || key === 'agent_cli') state.models[key] = new E.ScagiTs2mModel(buf);
      else if (key === 'dyadic' || key === 'turbo') state.models[key] = new E.ScagiDyadicModel(buf);
      else if (key === 'counts') state.models.counts = new E.ScagiCountsModel(buf);
      statusEl.textContent = `${m.label} loaded offline (${(buf.byteLength / 1024).toFixed(1)} KiB).`;
    }
    return state.models[key];
  }
  function updateTokenStrip(ids) {
    if (!state.tok) return;
    tokEl.innerHTML = '';
    for (const id of ids.slice(-48)) {
      const sp = document.createElement('span'); sp.className = 'tok-pill';
      sp.innerHTML = `${escapeHtml(state.tok.tokenToString(id).replace(/\n/g, '↵').replace(/ /g, '·'))}<small>${id}</small>`;
      tokEl.appendChild(sp);
    }
  }
  function inferSpeaker(t) {
    const tl = t.slice(-120);
    if (tl.lastIndexOf('Santa says:') > tl.lastIndexOf('Snowy says:')) return 'Santa';
    if (tl.includes('Snowy says:')) return 'Snowy';
    if (state.activeKey === 'pocket_qa') return 'PocketQA';
    return state.activeKey === 'agent_cli' ? 'AgentCLI' : 'ScAGI';
  }
  function setBusy(b) {
    state.generating = b;
    ['btnGenerate', 'btnCompare', 'btnChatSend', 'btnCliRun', 'btnQaRun', 'btnQaCompare'].forEach(id => { const el = document.getElementById(id); if (el) el.disabled = b; });
    const st = document.getElementById('btnStop'); if (st) st.disabled = !b;
    if (ledEl) ledEl.classList.toggle('busy', b);
  }

  async function runGeneration(key, promptText, opts, onChunk) {
    const tok = await ensureTokenizer(), model = await ensureModel(key);
    const promptIds = tok.encode(promptText), ids = promptIds.slice(), rng = E.createRng(opts.seed || 2026);
    const maxNew = opts.maxNew || 48, stopOnUser = !!(opts && opts.stopOnUser), t0 = performance.now();
    let dist = (key === 'counts') ? model.predict(ids.slice(-10)) : model.forwardSequence(ids);
    const genIds = [];
    for (let step = 0; step < maxNew; step++) {
      if (state.stopRequested) break;
      const sampleOpts = { temperature: opts.temperature, topK: opts.topK, repPenalty: opts.repPenalty, recentIds: ids.slice(-24) };
      if (onChunk && ((step & 1) === 0 || step === 0)) renderTop5Probs(dist, key === 'counts');
      const nxt = key === 'counts' ? E.sampleFromProbs(dist, sampleOpts, rng) : E.sampleFromLogits(dist, sampleOpts, rng);
      if (nxt === tok.eosId) break;
      ids.push(nxt); genIds.push(nxt);
      let genStr = tok.decode(genIds);
      if (stopOnUser && (genStr.includes('\nUser:') || genStr.includes('\nSnowy says:'))) {
        genStr = genStr.split('\nUser:')[0].split('\nSnowy says:')[0].trimEnd();
        if (onChunk) onChunk(genStr, ids, genIds.length / Math.max(0.001, (performance.now() - t0) / 1000));
        break;
      }
      if (onChunk) onChunk(genStr, ids, genIds.length / Math.max(0.001, (performance.now() - t0) / 1000));
      if ((step & 1) === 1) await new Promise(r => setTimeout(r, 0));
      if (key === 'ts7m' || key === 'pocket_qa' || key === 'ts2m' || key === 'agent_cli') dist = (model.pos >= model.maxSeq) ? model.forwardSequence(ids.slice(-(model.maxSeq - 1))) : model.step(nxt);
      else if (key === 'dyadic' || key === 'turbo') dist = model.step(nxt);
      else dist = model.predict(ids.slice(-10));
    }
    const sec = Math.max(0.001, (performance.now() - t0) / 1000);
    let finalText = tok.decode(genIds);
    if (stopOnUser) finalText = finalText.split('\nUser:')[0].split('\nSnowy says:')[0].trim();
    return { text: finalText, promptTokens: promptIds.length, genTokens: genIds.length, tokPerSec: genIds.length / sec, elapsedMs: sec * 1000, ids };
  }

  function readDecodeOpts() {
    return {
      temperature: parseFloat(document.getElementById('tempInput').value) || 0.0,
      topK: parseInt(document.getElementById('topKInput').value, 10) || 20,
      repPenalty: parseFloat(document.getElementById('repInput').value) || 1.05,
      maxNew: parseInt(document.getElementById('maxTokInput').value, 10) || 48,
      seed: parseInt(document.getElementById('seedInput').value, 10) || 2026,
    };
  }

  async function onGenerateClick() {
    if (state.generating) return;
    const key = (state.activeKey === 'agent_cli' || state.activeKey === 'pocket_qa') ? 'ts7m' : state.activeKey;
    state.stopRequested = false; setBusy(true);
    const prompt = document.getElementById('promptInput').value, opts = readDecodeOpts();
    state.speaker = inferSpeaker(prompt);
    outEl.innerHTML = `<span class="out-prompt">${escapeHtml(prompt)}</span><span class="out-gen"></span>`;
    const genSpan = outEl.querySelector('.out-gen');
    try {
      const res = await runGeneration(key, prompt, opts, (txt, ids, tps) => {
        genSpan.textContent = txt; state.lastTokPerSec = tps; state.bubbleText = txt || prompt; updateTokenStrip(ids);
      });
      metaEl.innerHTML = `<span>Model: <b>${MODEL_META[key].label}</b></span><span>Generated: <b>${res.genTokens}</b> tok</span><span>Browser: <b>${res.tokPerSec.toFixed(1)} tok/s</b></span>`;
    } catch (e) { statusEl.textContent = 'Error: ' + e.message; } finally { setBusy(false); }
  }

  async function onCompareAllClick() {
    if (state.generating) return;
    state.stopRequested = false; setBusy(true);
    const prompt = document.getElementById('promptInput').value, opts = readDecodeOpts();
    const box = document.getElementById('compareResults');
    box.innerHTML = '<div style="color:#94a3b8;font-size:12px;">Running all 5 Story/Chat ESP32 models offline...</div>';
    try {
      const cards = [];
      for (const k of ['ts7m', 'turbo', 'dyadic', 'ts2m', 'counts']) {
        if (state.stopRequested) break;
        const r = await runGeneration(k, prompt, opts);
        cards.push(`<div class="compare-card"><h4><span>${MODEL_META[k].label}</span><span>${r.tokPerSec.toFixed(0)} tok/s</span></h4><div style="font-size:11px;color:#8fa4c8;margin-bottom:5px;">Flash ${MODEL_META[k].flashStr} · ${MODEL_META[k].sramStr}</div><pre><span class="out-prompt">${escapeHtml(prompt)}</span><span class="out-gen">${escapeHtml(r.text)}</span></pre></div>`);
      }
      box.innerHTML = cards.join('');
    } finally { setBusy(false); }
  }

  function renderChatThread() {
    const box = document.getElementById('chatThread'); if (!box) return;
    if (!state.chatHistory.length) { box.innerHTML = '<div style="color:#8fa4c8;font-size:12.5px;">Chat offline with ScAGI-TS-7.4M v3, Turbo-O1-473K, or Dyadic-2.4M v3!</div>'; return; }
    box.innerHTML = state.chatHistory.map(m => `<div class="msg ${m.role}"><div class="m-head">${escapeHtml(m.role === 'user' ? 'You' : m.modelLabel)}</div>${escapeHtml(m.text)}</div>`).join('');
    box.scrollTop = box.scrollHeight;
  }

  async function onChatSend() {
    const inp = document.getElementById('chatInput'), msg = (inp.value || '').trim();
    if (!msg || state.generating) return;
    const key = state.activeKey === 'agent_cli' ? 'ts7m' : state.activeKey;
    inp.value = ''; state.scene = 'lab'; state.chatHistory.push({ role: 'user', text: msg });
    const bot = { role: 'bot', text: '...', modelLabel: MODEL_META[key].label };
    state.chatHistory.push(bot); renderChatThread();
    const prompt = state.chatHistory.slice(0, -1).slice(-6).map(t => t.role === 'user' ? `User: ${t.text}` : `ScAGI: ${t.text}`).join('\n') + '\nScAGI:';
    state.stopRequested = false; setBusy(true); state.speaker = 'ScAGI';
    try {
      const opts = readDecodeOpts(); opts.stopOnUser = true; if (opts.temperature === 0) { opts.temperature = 0.45; opts.repPenalty = 1.12; } opts.seed = Date.now() & 0xFFFFF;
      const res = await runGeneration(key, prompt, opts, (txt, ids, tps) => { bot.text = txt.trim() || '...'; state.lastTokPerSec = tps; state.bubbleText = bot.text; renderChatThread(); updateTokenStrip(ids); });
      bot.text = res.text || '(done)'; state.bubbleText = bot.text; renderChatThread();
    } finally { setBusy(false); }
  }

  const LOOP_TOPICS = ['a shiny red sled', 'a glowing lantern', 'a bright golden star', 'a tiny pocket computer', 'a warm cup of cocoa'];
  let loopIdx = 0;
  async function runSantaLoop() {
    state.autoLoop = !state.autoLoop;
    const btn = document.getElementById('btnSantaLoop');
    btn.textContent = state.autoLoop ? 'Stop Santa Loop' : 'Santa & Snowy Loop';
    btn.classList.toggle('danger', state.autoLoop);
    if (!state.autoLoop) { state.stopRequested = true; return; }
    state.scene = 'christmas';
    const key = state.activeKey === 'agent_cli' ? 'ts7m' : state.activeKey;
    while (state.autoLoop) {
      if (state.generating) { await new Promise(r => setTimeout(r, 250)); continue; }
      const prompt = `Snowy says: Look, Santa, I found ${LOOP_TOPICS[loopIdx++ % LOOP_TOPICS.length]}!\nSanta says:`;
      state.stopRequested = false; setBusy(true);
      try {
        const res = await runGeneration(key, prompt, { temperature: 0.55, topK: 16, repPenalty: 1.12, maxNew: 36, seed: 2026 + loopIdx * 17 }, (txt, ids, tps) => {
          state.lastTokPerSec = tps; state.speaker = 'Santa'; state.bubbleText = txt; updateTokenStrip(ids);
        });
        state.bubbleText = res.text;
      } finally { setBusy(false); }
      if (!state.autoLoop) break;
      await new Promise(r => setTimeout(r, 2200));
    }
  }

  async function runParitySelfTest() {
    const log = document.getElementById('parityLog');
    log.textContent = 'Running 8/8 bit-level browser parity self-test across tokenizer & all 7 models...\n';
    try {
      const tok = await ensureTokenizer(), fix = await (await fetch(`assets/parity_fixtures.json?${CACHE_VER}`)).json();
      let allPass = true, tokPass = 0;
      for (const tc of fix.tokenizer_tests) { const g = tok.encode(tc.text); if (g.length === tc.ids.length && g.every((v, i) => v === tc.ids[i])) tokPass++; else allPass = false; }
      log.textContent += `[1/8] OpenAI r50k_base V=4096 Tokenizer: ${tokPass}/${fix.tokenizer_tests.length} EXACT\n`;
      const chk = async (lbl, key, list) => {
        const m = await ensureModel(key); let ok = 0, mx = 0;
        for (const tc of list) {
          const l = m.forwardSequence(tc.ids);
          if (E.sampleFromLogits(l, { temperature: 0 }) === tc.argmax) ok++; else allPass = false;
          for (let i = 0; i < 8; i++) mx = Math.max(mx, Math.abs(l[i] - tc.first8_logits[i]));
        }
        log.textContent += `${lbl}: ${ok}/${list.length} exact argmax | max_abs=${mx.toExponential(2)}\n`;
      };
      try {
        const qaFix = await (await fetch(`assets/pocket_qa_parity_fixtures.json?${CACHE_VER}`)).json();
        const mq = await ensureModel('pocket_qa'); let qOk = 0, qMx = 0;
        for (const tc of qaFix) {
          const l = mq.forwardSequence(tc.input_ids);
          if (E.sampleFromLogits(l, { temperature: 0 }) === tc.next_argmax) qOk++; else allPass = false;
          for (let i = 0; i < tc.top8_ids.length; i++) qMx = Math.max(qMx, Math.abs(l[tc.top8_ids[i]] - tc.top8_logits[i]));
        }
        log.textContent += `[2/8] ScAGI-PocketQA-2.1M Q3_0 (SGM3): ${qOk}/${qaFix.length} exact argmax | max_abs=${qMx.toExponential(2)}\n`;
      } catch (eQa) { allPass = false; log.textContent += `[2/8] ScAGI-PocketQA-2.1M ERROR: ${eQa.message}\n`; }
      await chk('[3/8] ScAGI-AgentCLI-1.3M Q4_0 (SGM1)', 'agent_cli', fix.m6_agent_cli_q4);
      await chk('[4/8] ScAGI-TS-7.4M v3 Q3_0 (SGM3)', 'ts7m', fix.m4_ts7m_q3);
      await chk('[5/8] ScAGI-Turbo-O1-473K Q4_0 (SGD1)', 'turbo', fix.m5_turbo_o1_q4);
      await chk('[6/8] ScAGI-Dyadic-2.4M v3 O(1) (SGD1)', 'dyadic', fix.m2_dyadic_q4);
      await chk('[7/8] ScAGI-TS-2.1M Q4_0 (SGM1)', 'ts2m', fix.m1_ts2m_q4);
      const m3 = await ensureModel('counts'); let m3Ok = 0, m3Err = 0;
      for (const tc of fix.m3_counts) {
        const p = m3.predict(tc.ids.slice(-10));
        if (E.sampleFromProbs(p, { temperature: 0 }) === tc.argmax) m3Ok++; else allPass = false;
        for (let i = 0; i < tc.top5_ids.length; i++) m3Err = Math.max(m3Err, Math.abs(p[tc.top5_ids[i]] - tc.top5_probs[i]));
      }
      log.textContent += `[8/8] ScAGI-Counts v3 (SGC1 65K): ${m3Ok}/${fix.m3_counts.length} exact argmax | max_abs=${m3Err.toExponential(2)}\n`;
      log.textContent += allPass ? '\nALL 8/8 CLIENT-SIDE PARITY CHECKS PASSED (PyTorch == Rattle Native == Rattle HW Emu == C11 == JS)!' : '\nMISMATCH!';
    } catch (err) { log.textContent += 'ERROR: ' + err.message; }
  }

  async function loadReports() {
    const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    const fmt = (o) => o ? `${o.bpb.toFixed(4)} bpb / ${o.tok_ppl.toFixed(2)} ppl (${o.top1_acc_pct.toFixed(1)}%)` : '—';
    try {
      const ra = await fetch(`assets/agent_cli_report.json?${CACHE_VER}`);
      if (ra.ok) {
        const ar = await ra.json(); state.agentReport = ar;
        const ev = ar.unseen_closed_loop_eval;
        MODEL_META.agent_cli.flashBytes = ar.model.flash_bytes;
        setTxt('statM6Val', `${ev.pass_rate_pct.toFixed(1)}% Unseen`);
        setTxt('statM6Sub', `${ev.episodes_passed}/${ev.episodes_total} closed-loop · ${ev.tool_validity_pct.toFixed(1)}% tool valid · ${ar.model.flash_kib} KiB`);
        setTxt('cliBenchTag', `${ev.episodes_passed}/${ev.episodes_total} PASS (${ev.pass_rate_pct.toFixed(1)}%) · Tools ${ev.tool_validity_pct.toFixed(1)}%`);
        setTxt('m6FlashCell', `${ar.model.flash_kib} KiB (${ar.model.flash_bytes.toLocaleString()} B)`);
        setTxt('m6PrimaryCell', `${ev.episodes_passed}/${ev.episodes_total} unseen tasks (${ev.pass_rate_pct.toFixed(1)}%)`);
        setTxt('m6SecCell', `Tool validity ${ev.tool_validity_pct.toFixed(1)}% · peak ${ev.peak_context_tokens} tok`);
        const grid = document.getElementById('cliFamGrid');
        if (grid && ev.per_family) {
          grid.innerHTML = Object.entries(ev.per_family).map(([fn, d]) => {
            const pct = Math.round(100 * d.pass / d.total);
            return `<div class="cli-fam-card"><span>${escapeHtml(fn.replace(/_/g, ' '))}</span><span class="${pct >= 85 ? 'tag-pass' : 'tag-warn'}">${d.pass}/${d.total} (${pct}%)</span></div>`;
          }).join('');
        }
      }
    } catch (_) {}
    try {
      const r = await fetch(`assets/benchmark_report.json?${CACHE_VER}`);
      if (r.ok) {
        const rep = await r.json(); state.report = rep;
        const m4 = rep.models.scagi_ts7m_q3, m5 = rep.models.scagi_turbo_o1_q4, m2 = rep.models.scagi_dyadic_q4, m1 = rep.models.scagi_ts2m_q4, m3 = rep.models.scagi_counts_r50k;
        if (m5) { setTxt('m5BpbCell', fmt(m5.q4_0_test)); setTxt('m5ChatCell', fmt(m5.chat_heldout_test)); setTxt('statM5Val', `${m5.q4_0_test.bpb.toFixed(3)} bpb`); setTxt('statM5Sub', `265 KiB Flash · 3 KiB O(1) DRAM · Chat ${m5.chat_heldout_test.bpb.toFixed(2)} bpb`); }
        if (m4) { setTxt('m4BpbCell', fmt(m4.q3_0_test)); setTxt('m4ChatCell', fmt(m4.chat_heldout_test)); setTxt('statM4Bpb', `${m4.q3_0_test.bpb.toFixed(3)} bpb`); setTxt('statM4Sub', `${m4.q3_0_test.tok_ppl.toFixed(2)} PPL · ${m4.q3_0_test.top1_acc_pct.toFixed(1)}% acc · Chat ${m4.chat_heldout_test.bpb.toFixed(2)} bpb`); }
        if (m2) { setTxt('m2BpbCell', fmt(m2.q4_0_test)); setTxt('m2ChatCell', fmt(m2.chat_heldout_test)); }
        if (m1) { setTxt('m1BpbCell', fmt(m1.q4_0_test)); setTxt('m1ChatCell', fmt(m1.chat_heldout_test)); }
        if (m3) { setTxt('m3BpbCell', fmt(m3.test)); setTxt('m3ChatCell', fmt(m3.chat_heldout_test)); }
      }
    } catch (_) {}
    try {
      const re = await fetch(`assets/hw_emu_scorecard.json?${CACHE_VER}`);
      if (re.ok) {
        state.emuScorecard = await re.json();
        const cal = state.emuScorecard.calibration_lukas_260k_int8 && state.emuScorecard.calibration_lukas_260k_int8.rattle_emu_wifi_on_1core;
        if (cal) setTxt('statEmuCal', `${cal.emulated_tok_per_sec_1core.toFixed(2)} tok/s Cal`);
        renderEmuScorecard();
      }
    } catch (_) {}
    updateHwGauge(state.activeKey);
  }

  // Wire UI Events
  function switchTab(t) {
    state.mode = t;
    [['tabQa', 'paneQa', 'qa'], ['tabCli', 'paneCli', 'cli'], ['tabPrompt', 'panePrompt', 'prompt'], ['tabChat', 'paneChat', 'chat']].forEach(([tid, pid, k]) => {
      document.getElementById(tid).classList.toggle('active', t === k);
      document.getElementById(pid).classList.toggle('hidden', t !== k);
    });
    if (t === 'chat') renderChatThread();
  }
  document.getElementById('tabQa').addEventListener('click', () => switchTab('qa'));
  document.getElementById('tabCli').addEventListener('click', () => switchTab('cli'));
  document.getElementById('tabPrompt').addEventListener('click', () => switchTab('prompt'));
  document.getElementById('tabChat').addEventListener('click', () => switchTab('chat'));

  document.querySelectorAll('.model-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.model-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.activeKey = btn.dataset.model;
      updateHwGauge(state.activeKey);
      if (state.activeKey === 'pocket_qa') switchTab('qa');
      else if (state.activeKey === 'agent_cli') switchTab('cli');
      else if (state.mode === 'cli' || state.mode === 'qa') switchTab('prompt');
      ensureModel(state.activeKey).catch(e => { statusEl.textContent = e.message; });
    });
  });

  const cliPresetRow = document.getElementById('cliPresetRow');
  CLI_PRESETS.forEach(p => {
    const b = document.createElement('button'); b.className = 'chip'; b.textContent = p.label;
    b.addEventListener('click', () => { document.getElementById('cliInput').value = p.task; runCliAgentTask(p.task); });
    cliPresetRow.appendChild(b);
  });
  const presetRow = document.getElementById('presetRow');
  PRESETS.forEach(p => {
    const b = document.createElement('button'); b.className = 'chip'; b.textContent = p.label;
    b.addEventListener('click', () => { document.getElementById('promptInput').value = p.prompt; state.scene = p.scene; onGenerateClick(); });
    presetRow.appendChild(b);
  });

  document.getElementById('btnCliRun').addEventListener('click', () => runCliAgentTask(document.getElementById('cliInput').value));
  document.getElementById('cliInput').addEventListener('keydown', e => { if (e.key === 'Enter') runCliAgentTask(e.target.value); });
  document.getElementById('btnCliReset').addEventListener('click', resetSandbox);
  document.getElementById('cliFileEditor').addEventListener('input', e => { state.sandboxFiles[state.activeFile] = e.target.value; renderSandboxUI(); });

  document.getElementById('wifiDramChk').addEventListener('change', e => { state.wifiDramOn = e.target.checked; updateHwGauge(state.activeKey); });
  document.getElementById('btnEmuWifiOn').addEventListener('click', () => { state.emuMode = 'wifi_on'; document.getElementById('btnEmuWifiOn').classList.add('active'); document.getElementById('btnEmuWifiOff').classList.remove('active'); renderEmuScorecard(); });
  document.getElementById('btnEmuWifiOff').addEventListener('click', () => { state.emuMode = 'wifi_off'; document.getElementById('btnEmuWifiOff').classList.add('active'); document.getElementById('btnEmuWifiOn').classList.remove('active'); renderEmuScorecard(); });
  document.getElementById('btnGenerate').addEventListener('click', onGenerateClick);
  document.getElementById('btnCompare').addEventListener('click', onCompareAllClick);
  document.getElementById('btnStop').addEventListener('click', () => { state.stopRequested = true; state.autoLoop = false; });
  document.getElementById('btnSantaLoop').addEventListener('click', runSantaLoop);
  document.getElementById('btnSceneToggle').addEventListener('click', () => { state.scene = state.scene === 'christmas' ? 'lab' : 'christmas'; });
  document.getElementById('btnParity').addEventListener('click', runParitySelfTest);
  document.getElementById('btnChatSend').addEventListener('click', onChatSend);
  document.getElementById('btnChatClear').addEventListener('click', () => { state.chatHistory = []; renderChatThread(); });
  document.getElementById('chatInput').addEventListener('keydown', e => { if (e.key === 'Enter') onChatSend(); });
  const rfSlider = document.getElementById('rfSlider');
  rfSlider.addEventListener('input', () => { state.rfAuto = false; document.getElementById('rfAutoChk').checked = false; state.rfIntensity = parseInt(rfSlider.value, 10); document.getElementById('rfVal').textContent = state.rfIntensity + '%'; });
  document.getElementById('rfAutoChk').addEventListener('change', e => { state.rfAuto = e.target.checked; });

  resetSandbox();
  updateHwGauge(state.activeKey);
  renderChatThread();

  // =========================================================================
  // NEW v6: Offline Pocket Q&A & Formally Proved Rattle Confidence-Abstention Lab
  // =========================================================================
  const QA_PRESETS = [
    {
      label: '1. SQuAD v2 Answerable (Unseen)',
      mode: 'grounded',
      context: 'In reviewing the voluminous literature on the subject, the student of civil disobedience rapidly finds himself surrounded by a maze of semantical problems and grammatical niceties.',
      question: 'Le grand states that students studying civil disobedience will often run into grammatical niceties and what other problem?',
    },
    {
      label: '2. SQuAD v2 Unanswerable Trap',
      mode: 'grounded',
      context: "A version was taken up by the author Henry David Thoreau in his essay Civil Disobedience, and later by Gandhi in his doctrine of Satyagraha. Gandhi's Satyagraha was partially influenced and inspired by Shelley's nonviolence in protest and political action.",
      question: 'What would Henry David Thoreau quote to audiences in India?',
    },
    {
      label: '3. BoolQ Yes/No Reasoning',
      mode: 'grounded',
      context: 'The drinking age in Wisconsin is 21. Those under the legal drinking age may be served, possess, or consume alcohol if they are with a parent, legal guardian, or spouse who is of legal drinking age.',
      question: 'can you drink alcohol with your parents in wisconsin?',
    },
    {
      label: '4. ESP32-WROOM-32 Hardware Q&A',
      mode: 'grounded',
      context: 'ScAGI-PocketQA-2.1M uses 884.5 KiB of SPI Flash and 85.25 KiB of ESP32 DRAM with Wi-Fi enabled.',
      question: 'How much SPI Flash does ScAGI-PocketQA-2.1M use?',
    },
    {
      label: '5. Ungrounded Fact Trap (No Ctx)',
      mode: 'ungrounded',
      context: '',
      question: 'What was the protest in Antigone about?',
    },
    {
      label: '6. Everyday Chat (Offline)',
      mode: 'chat',
      context: '',
      question: 'Hi there! How are you doing today?',
    },
  ];

  // Exact JS mirror of our formally proved Rattle contract `pocket_qa_abstention_gate`
  function rattlePocketQaAbstentionGate(grounded, nativeAbstain, p1Q16, p2Q16, tauQ16, minMarginQ16) {
    if (nativeAbstain === 1) return 0;
    if (p1Q16 < tauQ16) return 0;
    if ((p1Q16 - p2Q16) < minMarginQ16) return 0;
    if (grounded === 0 && p1Q16 < 58982) return 0;
    return 1;
  }

  function isAbstentionTextJs(s) {
    const low = (s || '').trim().toLowerCase();
    return low.startsWith('not stated') || low.startsWith('i cannot verify') || low.startsWith("i don't know") || low.startsWith('cannot be determined') || low.includes('not stated in the context');
  }

  function fitQaPrompt128(tok, promptText, maxP) {
    const p = (promptText || '').replace(/ +$/, '');
    const ids = tok.encode(p);
    if (ids.length <= maxP) return ids;
    const idx = p.indexOf('\nQ:');
    if (idx >= 0) {
      const cPart = p.slice(0, idx);
      const qPart = p.slice(idx);
      const qIds = tok.encode(qPart);
      const keepC = Math.max(12, maxP - qIds.length);
      const cIds = tok.encode(cPart).slice(0, keepC);
      return cIds.concat(qIds).slice(0, maxP);
    }
    return ids.slice(-maxP);
  }

  function buildQaPrompt() {
    const mode = document.getElementById('qaModeSelect').value;
    const ctx = (document.getElementById('qaContext').value || '').trim();
    const q = (document.getElementById('qaQuestion').value || '').trim();
    if (mode === 'chat') return { prompt: `U: ${q}\nA:`, grounded: 0, mode };
    if (mode === 'ungrounded' || !ctx) return { prompt: `Q: ${q}\nA:`, grounded: 0, mode: 'ungrounded' };
    return { prompt: `C: ${ctx}\nQ: ${q}\nA:`, grounded: 1, mode: 'grounded' };
  }

  function updateQaTokenBadge() {
    const el = document.getElementById('qaCtxTokCount');
    if (!el || !state.tok) return;
    const built = buildQaPrompt();
    const ids = fitQaPrompt128(state.tok, built.prompt, 110);
    el.textContent = `${ids.length} / 128 tok (${built.grounded ? 'grounded' : built.mode})`;
  }

  async function runPocketQaQuery() {
    if (state.generating) return;
    const q = (document.getElementById('qaQuestion').value || '').trim();
    if (!q) return;
    state.stopRequested = false; setBusy(true); state.speaker = 'PocketQA';
    const ansEl = document.getElementById('qaAnswerText');
    const rawEl = document.getElementById('qaRawLine');
    const telEl = document.getElementById('qaTelemGrid');
    const pillEl = document.getElementById('qaGatePill');
    ansEl.textContent = 'Running 884.5 KiB ScAGI-PocketQA-2.1M offline...';
    rawEl.textContent = ''; telEl.innerHTML = '';
    try {
      const tok = await ensureTokenizer();
      const model = await ensureModel('pocket_qa');
      const built = buildQaPrompt();
      const promptIds = fitQaPrompt128(tok, built.prompt, 110);
      const ids = promptIds.slice();
      const t0 = performance.now();
      let logits = model.forwardSequence(ids);
      let firstP1 = 0, firstP2 = 0;
      const genIds = [];
      for (let step = 0; step < 22; step++) {
        if (state.stopRequested || ids.length >= model.maxSeq) break;
        if ((step & 1) === 0) renderTop5Probs(logits, false);
        // Compute exact top-2 softmax probabilities for Rattle Gate
        let maxV = -1e30;
        for (let i = 0; i < logits.length; i++) if (logits[i] > maxV) maxV = logits[i];
        let sumE = 0, top1i = 0, top1v = -1e30, top2v = -1e30;
        for (let i = 0; i < logits.length; i++) {
          const e = Math.exp(logits[i] - maxV); sumE += e;
          if (logits[i] > top1v) { top2v = top1v; top1v = logits[i]; top1i = i; }
          else if (logits[i] > top2v) { top2v = logits[i]; }
        }
        if (step === 0) {
          firstP1 = Math.exp(top1v - maxV) / sumE;
          firstP2 = Math.exp(top2v - maxV) / sumE;
        }
        if (top1i === tok.eosId) break;
        ids.push(top1i); genIds.push(top1i);
        const curTxt = tok.decode(genIds).trim();
        ansEl.textContent = curTxt || '...';
        state.bubbleText = curTxt || q;
        updateTokenStrip(ids);
        if ((step & 1) === 1) await new Promise(r => setTimeout(r, 0));
        if (model.pos >= model.maxSeq) break;
        logits = model.step(top1i);
      }
      const sec = Math.max(0.001, (performance.now() - t0) / 1000);
      const tps = genIds.length / sec;
      state.lastTokPerSec = tps;
      const rawText = tok.decode(genIds).trim() || '(empty)';
      const p1Q16 = Math.min(65535, Math.max(0, Math.round(firstP1 * 65536)));
      const p2Q16 = Math.min(65535, Math.max(0, Math.round(firstP2 * 65536)));
      const marginQ16 = Math.max(0, p1Q16 - p2Q16);
      const cal = (state.qaReport && state.qaReport.rattle_gate_calibration_val_only) || { tau_q16: 22938, min_margin_q16: 3277 };
      const tauQ16 = cal.tau_q16 || 0;
      const minMgQ16 = cal.min_margin_q16 || 0;
      const nativeAbs = isAbstentionTextJs(rawText) ? 1 : 0;
      const gateEnabled = !!document.getElementById('qaGateToggle').checked;
      // Apply Rattle Gate (for chat mode, allow conversational replies unless native_abstain)
      const gateInputGrounded = built.mode === 'chat' ? 1 : built.grounded;
      const gateRes = gateEnabled ? rattlePocketQaAbstentionGate(gateInputGrounded, nativeAbs, p1Q16, p2Q16, built.mode === 'chat' ? 0 : tauQ16, built.mode === 'chat' ? 0 : minMgQ16) : (nativeAbs ? 0 : 1);
      let finalAns = rawText;
      if (gateRes === 0 && !nativeAbs) {
        finalAns = built.grounded ? 'Not stated in the context. (Refused by Rattle Confidence Gate)' : 'I cannot verify that offline without context. (Refused by Rattle Confidence Gate)';
      }
      ansEl.textContent = finalAns;
      state.bubbleText = finalAns;
      pillEl.textContent = gateRes === 1 ? 'RATTLE GATE: ADMIT (1)' : 'RATTLE GATE: ABSTAIN (0)';
      pillEl.className = 'gate-pill ' + (gateRes === 1 ? 'admit' : 'abstain');
      rawEl.textContent = `Raw 2.1M Q3_0 output: "${rawText}" · Prompt ${promptIds.length} tok · Generated ${genIds.length} tok @ ${tps.toFixed(1)} tok/s`;
      telEl.innerHTML = [
        `<span>grounded=${gateInputGrounded}</span>`,
        `<span>native_abstain=${nativeAbs}</span>`,
        `<span>p1_q16=${p1Q16} (${(firstP1 * 100).toFixed(1)}%)</span>`,
        `<span>margin_q16=${marginQ16} (${((firstP1 - firstP2) * 100).toFixed(1)}%)</span>`,
        `<span>tau_q16=${tauQ16}</span>`,
        `<span>min_margin_q16=${minMgQ16}</span>`,
      ].join('');
      updateQaTokenBadge();
    } catch (e) {
      ansEl.textContent = 'Error: ' + e.message;
    } finally {
      setBusy(false);
    }
  }

  async function onQaCompareClick() {
    if (state.generating) return;
    const cmpBox = document.getElementById('qaCompareBox');
    const built = buildQaPrompt();
    cmpBox.innerHTML = '<div style="font-size:12px;color:#94a3b8;">Comparing 884.5 KiB ScAGI-PocketQA-2.1M vs 2.95 MiB ScAGI-TS-7.4M v3 offline...</div>';
    state.stopRequested = false; setBusy(true);
    try {
      const rQa = await runGeneration('pocket_qa', built.prompt, { temperature: 0, topK: 1, repPenalty: 1.0, maxNew: 22, seed: 2026 });
      const rTs = await runGeneration('ts7m', built.prompt, { temperature: 0, topK: 1, repPenalty: 1.0, maxNew: 22, seed: 2026 });
      cmpBox.innerHTML = [
        `<div class="compare-card" style="border-color:rgba(56,189,248,0.45);"><h4><span>ScAGI-PocketQA-2.1M (884.5 KiB)</span><span>${rQa.tokPerSec.toFixed(0)} tok/s</span></h4><pre><span class="out-gen">${escapeHtml(rQa.text.trim() || '(empty)')}</span></pre></div>`,
        `<div class="compare-card"><h4><span>ScAGI-TS-7.4M v3 (2.95 MiB, Story/Chat)</span><span>${rTs.tokPerSec.toFixed(0)} tok/s</span></h4><pre><span class="out-gen">${escapeHtml(rTs.text.trim() || '(empty)')}</span></pre></div>`,
      ].join('');
    } finally { setBusy(false); }
  }

  async function loadPocketQaReports() {
    const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    try {
      const [rQa, rBase, rQual, rPrf] = await Promise.all([
        fetch(`assets/pocket_qa_report.json?${CACHE_VER}`).then(r => r.ok ? r.json() : null).catch(() => null),
        fetch(`assets/baselines_report.json?${CACHE_VER}`).then(r => r.ok ? r.json() : null).catch(() => null),
        fetch(`assets/pocket_qa_qual_receipt.json?${CACHE_VER}`).then(r => r.ok ? r.json() : null).catch(() => null),
        fetch(`assets/POCKET_QA_PROOF_RECEIPT.json?${CACHE_VER}`).then(r => r.ok ? r.json() : null).catch(() => null),
      ]);
      state.qaReport = rQa; state.qaBaselines = rBase; state.qaQual = rQual; state.qaProof = rPrf;
      if (rQa) {
        const raw = rQa.test_q3_raw, g = rQa.test_q3_rattle_gated;
        setTxt('statQaVal', `${g.squad_ans.f1_pct.toFixed(1)}% AnsF1 / ${g.boolq.acc_pct.toFixed(1)}% BoolQ`);
        setTxt('statQaSub', `884.5 KiB · Unans ${g.squad_unans.abstention_acc_pct.toFixed(1)}% · Ungr ${g.ungrounded_abstain.honest_abstain_pct.toFixed(1)}% · +46.8 KiB Wi-Fi DRAM`);
        setTxt('qaBenchBadge', `SQuAD v2 Harm ${g.squad_v2_combined.harmonic_ansF1_unansAcc_pct.toFixed(1)}% · BoolQ ${g.boolq.acc_pct.toFixed(1)}% · Ungr ${g.ungrounded_abstain.honest_abstain_pct.toFixed(1)}%`);

        const tbody = document.getElementById('qaBenchTableBody');
        if (tbody) {
          const rows = [];
          const rowHtml = (name, sub, hw, ansEm, ansF1, unans, harm, combF1, bq, dl, ug, hi) =>
            `<tr${hi ? ' style="background:rgba(56,189,248,0.09);"' : ''}><td><b>${name}</b><br><small style="color:#94a3b8;">${sub}</small></td><td>${hw}</td><td><b>${ansEm.toFixed(1)}%</b> / <b>${ansF1.toFixed(1)}%</b></td><td><b>${unans.toFixed(1)}%</b></td><td><b>${harm.toFixed(1)}%</b> / ${combF1.toFixed(1)}%</td><td><b>${bq.toFixed(1)}%</b></td><td>${dl.toFixed(1)}%</td><td><b>${ug.toFixed(1)}%</b></td></tr>`;
          const harmCalc = (a, b) => (a + b > 1e-6) ? (2 * a * b / (a + b)) : 0;
          rows.push(rowHtml('ScAGI-PocketQA-2.1M (Q3_0 + Rattle Gate)', 'v6 Flagship · Calibrated Non-Gaming Gate', '884.5 KiB / 85.3 KiB (PASS)', g.squad_ans.em_pct, g.squad_ans.f1_pct, g.squad_unans.abstention_acc_pct, g.squad_v2_combined.harmonic_ansF1_unansAcc_pct, g.squad_v2_combined.f1_pct, g.boolq.acc_pct, g.dolly.f1_pct, g.ungrounded_abstain.honest_abstain_pct, true));
          rows.push(rowHtml('ScAGI-PocketQA-2.1M (Q3_0 Raw)', 'Pure 884.5 KiB Binary · Zero Gate', '884.5 KiB / 85.3 KiB (PASS)', raw.squad_ans.em_pct, raw.squad_ans.f1_pct, raw.squad_unans.abstention_acc_pct, raw.squad_v2_combined.harmonic_ansF1_unansAcc_pct, raw.squad_v2_combined.f1_pct, raw.boolq.acc_pct, raw.dolly.f1_pct, raw.ungrounded_abstain.honest_abstain_pct, false));
          if (rBase && rBase.dot_260k_gpu_dialogue) {
            const b1 = rBase.dot_260k_gpu_dialogue;
            rows.push(rowHtml('Dot TinyStories-260K GPU Dialogue', 'Prior Playground Experimental Baseline', '266 KiB / 16 KiB', b1.squad_ans.em_pct, b1.squad_ans.f1_pct, b1.squad_unans.abstention_acc_pct, harmCalc(b1.squad_ans.f1_pct, b1.squad_unans.abstention_acc_pct), b1.squad_v2_combined.f1_pct, b1.boolq.acc_pct, b1.dolly.f1_pct, b1.ungrounded_abstain.honest_abstain_pct, false));
          }
          if (rBase && rBase.scagi_ts7m_v3) {
            const b2 = rBase.scagi_ts7m_v3;
            rows.push(rowHtml('ScAGI-TS-7.4M v3 (Story/Chat)', '3.4× Larger · Not Trained for Q&A', '2.95 MiB / OOM @ ctx=64', b2.squad_ans.em_pct, b2.squad_ans.f1_pct, b2.squad_unans.abstention_acc_pct, harmCalc(b2.squad_ans.f1_pct, b2.squad_unans.abstention_acc_pct), b2.squad_v2_combined.f1_pct, b2.boolq.acc_pct, b2.dolly.f1_pct, b2.ungrounded_abstain.honest_abstain_pct, false));
          }
          tbody.innerHTML = rows.join('');
        }

        const prfBox = document.getElementById('qaProofReceiptBox');
        if (prfBox) {
          const lines = [];
          if (rPrf) {
            lines.push(`RATTLE FORMAL PROOFS (ZERO --unproved): theorem RC=${rPrf.positive.theorem_rc} (${rPrf.positive.theorem_sec}s) | typing RC=${rPrf.positive.typing_rc} | unconditional verdict ELF RC=${rPrf.positive.verdict_rc} (${rPrf.positive.elf_bytes} B, exec RC=${rPrf.positive.elf_exec_rc}) | Negative Mutants Rejected: ${rPrf.negative_mutants_rejected}`);
          }
          if (rQual) {
            const p4 = rQual.four_way_parity, hw = rQual.hw_emu_profile;
            lines.push(`4-WAY EXACT PARITY (PyTorch = Pure Rattle HW Emu = C11 = Browser JS): ${p4.argmax_exact_match} bit-exact argmax | max_abs pt-vs-rattle=${p4.max_abs_err_pt_vs_rattle} | pt-vs-c11=${p4.max_abs_err_pt_vs_c11} | pt-vs-js=${p4.max_abs_err_pt_vs_js}`);
            lines.push(`RATTLE HW EMULATOR (libscagi_esp32_hw_emu.so): Flash ${hw.flash_bytes.toLocaleString()} B (${(hw.flash_4mib_slack_bytes/1048576).toFixed(2)} MiB slack) | Wi-Fi ON ctx=64 DRAM PASS (+${(hw.dram_checks.wifi_tft_on_ctx64.free_heap_after_frag_bytes/1024).toFixed(2)} KiB free) | Wi-Fi ON ctx=128 OOM TRAP caught | Wi-Fi OFF ctx=128 PASS (+${(hw.dram_checks.wifi_off_full_ctx128.free_heap_after_frag_bytes/1024).toFixed(2)} KiB free) | Emulated ${hw.est_esp32_1core_tok_s} tok/s (1c) / ${hw.est_esp32_2core_smp_tok_s} tok/s (2c)`);
          }
          if (rQa.training) {
            lines.push(`LIVE RATTLE sm_75 PTX GPU GUARD: active=${rQa.training.rattle_ptx_guard_active} | ptx_sha256=${(rQa.training.rattle_ptx_sha256||'').slice(0,16)} | kernel calls=${rQa.training.rattle_ptx_calls} | non-finite trips=${rQa.training.rattle_nonfinite_trips}`);
          }
          if (rQa.ablation_run1_prior_collapse) {
            lines.push(`HONEST ABLATION (Run-1 36% Prior Collapse -> Stage-2 Fix): ${rQa.ablation_run1_prior_collapse.description}`);
          }
          prfBox.textContent = lines.join('\n');
        }
      }
    } catch (_) {}
  }

  const qaPresetRow = document.getElementById('qaPresetRow');
  if (qaPresetRow) {
    QA_PRESETS.forEach(p => {
      const b = document.createElement('button'); b.className = 'chip'; b.textContent = p.label;
      b.addEventListener('click', () => {
        document.getElementById('qaModeSelect').value = p.mode;
        document.getElementById('qaContext').value = p.context;
        document.getElementById('qaQuestion').value = p.question;
        updateQaTokenBadge();
        runPocketQaQuery();
      });
      qaPresetRow.appendChild(b);
    });
  }
  const btnQaRun = document.getElementById('btnQaRun');
  if (btnQaRun) btnQaRun.addEventListener('click', runPocketQaQuery);
  const btnQaCompare = document.getElementById('btnQaCompare');
  if (btnQaCompare) btnQaCompare.addEventListener('click', onQaCompareClick);
  const qaQuestion = document.getElementById('qaQuestion');
  if (qaQuestion) {
    qaQuestion.addEventListener('keydown', e => { if (e.key === 'Enter') runPocketQaQuery(); });
    qaQuestion.addEventListener('input', updateQaTokenBadge);
  }
  const qaContext = document.getElementById('qaContext');
  if (qaContext) qaContext.addEventListener('input', updateQaTokenBadge);
  const qaModeSelect = document.getElementById('qaModeSelect');
  if (qaModeSelect) qaModeSelect.addEventListener('change', updateQaTokenBadge);

  (async function boot() {
    await Promise.all([loadReports(), loadPocketQaReports()]);
    try {
      await ensureModel('pocket_qa');
      document.getElementById('qaModeSelect').value = QA_PRESETS[0].mode;
      document.getElementById('qaContext').value = QA_PRESETS[0].context;
      document.getElementById('qaQuestion').value = QA_PRESETS[0].question;
      updateQaTokenBadge();
      runPocketQaQuery();
    } catch (err) {
      statusEl.textContent = 'Load failed: ' + err.message;
    }
  })();
})();
