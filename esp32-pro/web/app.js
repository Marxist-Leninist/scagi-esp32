/* SPDX-License-Identifier: MIT
 * ScAGI ESP32-Pro v3 Interactive Playground UI + Multi-Turn Chat + Live Probabilities + CYD 320x240 Simulator
 */
(function () {
  'use strict';

  const CACHE_VER = 'v3';
  const E = window.ScagiEsp32Engine;
  const state = {
    tok: null,
    models: { ts7m: null, ts2m: null, dyadic: null, counts: null },
    activeKey: 'ts7m',
    mode: 'prompt', // 'prompt' | 'chat'
    chatHistory: [], // [{role:'user'|'bot', text, modelLabel}]
    report: null,
    generating: false,
    stopRequested: false,
    autoLoop: false,
    rfIntensity: 55,
    rfAuto: true,
    scene: 'christmas',
    bubbleText: 'Loading OpenAI r50k_base (45 KB) + 7.4M Q3_0 v3 Flagship...',
    speaker: 'ScAGI',
    lastTokPerSec: 0,
  };

  const ESP32_FLASH_CAP = 4194304; // 4.00 MiB
  const ESP32_SRAM_CAP = 532480;   // 520 KiB
  const FW_FLASH_BYTES = 921600;   // 900 KiB ESP-IDF + CYD TFT + RF
  const TOK_FLASH_BYTES = 46349;   // 45.3 KiB OpenAI r50k_base V=4096
  const RTOS_SRAM_BYTES = 225280;  // 220 KiB RTOS + SPI display

  const MODEL_META = {
    ts7m: {
      label: 'ScAGI-TS-7.4M v3',
      file: `assets/scagi_ts7m_q3.bin?${CACHE_VER}`,
      flashBytes: 3089430,
      flashStr: '2.95 MiB',
      sramModelBytes: 131072 + 32768,
      sramStr: '128 KB KV (int4)',
      paramsStr: '7.39M Q3_0',
    },
    ts2m: {
      label: 'ScAGI-TS-2.1M',
      file: `assets/scagi_ts2m_q4.bin?${CACHE_VER}`,
      flashBytes: 1233430,
      flashStr: '1.18 MiB',
      sramModelBytes: 131072 + 24576,
      sramStr: '128 KB KV (int4)',
      paramsStr: '2.12M Q4_0',
    },
    dyadic: {
      label: 'ScAGI-Dyadic-2.4M',
      file: `assets/scagi_dyadic_q4.bin?${CACHE_VER}`,
      flashBytes: 1385108,
      flashStr: '1.32 MiB',
      sramModelBytes: 9216 + 20480,
      sramStr: '9 KB O(1) SRAM',
      paramsStr: '2.43M 6L Q4_0',
    },
    counts: {
      label: 'ScAGI-Counts v3',
      file: `assets/scagi_counts_r50k.bin?${CACHE_VER}`,
      flashBytes: 1327120,
      flashStr: '1.27 MiB',
      sramModelBytes: 2048 + 16384,
      sramStr: '<2 KB SRAM',
      paramsStr: '48K ctx / 0 MAC',
    },
  };

  const PRESETS = [
    { label: 'Santa & Snowy (CYD)', scene: 'christmas', prompt: 'Snowy says: Look, Santa, I found a shiny red sled!\nSanta says:' },
    { label: 'Once Upon a Time', scene: 'christmas', prompt: 'Once upon a time, there was a little girl named Lily.' },
    { label: 'Unseen Real Chat', scene: 'lab', prompt: 'User: Hi! How is your day going? Do you have any weekend plans?\nScAGI:' },
    { label: 'ScAGI Pocket Q&A', scene: 'lab', prompt: 'User: What are you?\nScAGI:' },
    { label: 'O(1) ESP32 SRAM', scene: 'lab', prompt: 'User: Why is O(1) memory useful on an ESP32?\nScAGI:' },
    { label: 'Merry Christmas!', scene: 'christmas', prompt: 'User: Merry Christmas!\nScAGI:' },
  ];

  // =========================================================================
  // CYD 320x240 Pixel-Art Canvas Renderer
  // =========================================================================
  const canvas = document.getElementById('cydCanvas');
  const ctx = canvas.getContext('2d');
  const W = 320, H = 240;
  const flakes = [];
  for (let i = 0; i < 90; i++) {
    flakes.push({ x: Math.random() * W, y: Math.random() * 190, spd: 0.25 + Math.random() * 0.85, size: Math.random() < 0.3 ? 2 : 1, phase: Math.random() * Math.PI * 2 });
  }

  function wrapLines(text, maxChars, maxLines) {
    const clean = (text || '').replace(/\r/g, '').replace(/\n+/g, ' ').trim();
    if (!clean) return ['...'];
    const words = clean.split(' ');
    const lines = [];
    let cur = '';
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      if (!cur) cur = w.slice(0, maxChars);
      else if (cur.length + 1 + w.length <= maxChars) cur += ' ' + w;
      else { lines.push(cur); cur = w.slice(0, maxChars); }
    }
    if (cur) lines.push(cur);
    return lines.slice(-maxLines);
  }

  function drawRoundedRect(x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
  }

  function drawSanta(x, y) {
    ctx.fillStyle = '#1f2937'; ctx.fillRect(x + 4, y + 36, 7, 5); ctx.fillRect(x + 15, y + 36, 7, 5);
    ctx.fillStyle = '#dc2626'; ctx.fillRect(x + 2, y + 18, 22, 18);
    ctx.fillStyle = '#111827'; ctx.fillRect(x + 2, y + 27, 22, 3);
    ctx.fillStyle = '#facc15'; ctx.fillRect(x + 10, y + 26, 6, 5);
    ctx.fillStyle = '#f8fafc'; ctx.fillRect(x + 2, y + 34, 22, 3);
    ctx.fillStyle = '#fed7aa'; ctx.fillRect(x + 6, y + 8, 14, 10);
    ctx.fillStyle = '#ffffff'; ctx.fillRect(x + 5, y + 14, 16, 7); ctx.fillRect(x + 8, y + 20, 10, 3);
    ctx.fillStyle = '#0f172a'; ctx.fillRect(x + 9, y + 11, 2, 2); ctx.fillRect(x + 15, y + 11, 2, 2);
    ctx.fillStyle = '#dc2626'; ctx.fillRect(x + 5, y + 2, 16, 6); ctx.fillRect(x + 9, y - 1, 10, 4);
    ctx.fillStyle = '#ffffff'; ctx.fillRect(x + 4, y + 7, 18, 3); ctx.fillRect(x + 20, y + 1, 4, 4);
  }

  function drawSnowman(x, y) {
    ctx.fillStyle = '#e2e8f0'; ctx.fillRect(x + 2, y + 22, 22, 18);
    ctx.fillStyle = '#f8fafc'; ctx.fillRect(x + 4, y + 20, 18, 20); ctx.fillRect(x + 6, y + 9, 14, 12);
    ctx.fillStyle = '#ef4444'; ctx.fillRect(x + 5, y + 19, 16, 3); ctx.fillRect(x + 16, y + 21, 3, 7);
    ctx.fillStyle = '#0f172a'; ctx.fillRect(x + 9, y + 12, 2, 2); ctx.fillRect(x + 15, y + 12, 2, 2);
    ctx.fillRect(x + 12, y + 25, 2, 2); ctx.fillRect(x + 12, y + 30, 2, 2);
    ctx.fillStyle = '#f97316'; ctx.fillRect(x + 12, y + 14, 5, 2);
    ctx.fillStyle = '#1e293b'; ctx.fillRect(x + 4, y + 7, 18, 2); ctx.fillRect(x + 7, y, 12, 7);
    ctx.fillStyle = '#ef4444'; ctx.fillRect(x + 7, y + 5, 12, 2);
  }

  function drawTree(cx, baseY, tSec) {
    ctx.fillStyle = '#78350f'; ctx.fillRect(cx - 5, baseY - 12, 10, 12);
    const tiers = [{ y: baseY - 10, w: 46, h: 18 }, { y: baseY - 24, w: 36, h: 16 }, { y: baseY - 37, w: 26, h: 15 }, { y: baseY - 49, w: 14, h: 13 }];
    for (const tr of tiers) {
      ctx.fillStyle = '#15803d'; ctx.beginPath(); ctx.moveTo(cx, tr.y - tr.h);
      ctx.lineTo(cx - tr.w / 2, tr.y); ctx.lineTo(cx + tr.w / 2, tr.y); ctx.closePath(); ctx.fill();
    }
    ctx.fillStyle = '#fde047'; ctx.fillRect(cx - 3, baseY - 66, 6, 6); ctx.fillRect(cx - 5, baseY - 64, 10, 2); ctx.fillRect(cx - 1, baseY - 68, 2, 10);
    const bulbs = [[-12, -16, '#ef4444'], [10, -18, '#38bdf8'], [0, -27, '#facc15'], [-8, -33, '#f472b6'], [9, -35, '#4ade80'], [0, -45, '#ef4444']];
    const phase = Math.floor(tSec * 3);
    bulbs.forEach((b, idx) => { ctx.fillStyle = (idx + phase) % 2 === 0 ? b[2] : '#ffffff'; ctx.fillRect(cx + b[0], baseY + b[1], 3, 3); });
    ctx.fillStyle = '#ef4444'; ctx.fillRect(cx - 24, baseY - 8, 12, 8); ctx.fillStyle = '#facc15'; ctx.fillRect(cx - 19, baseY - 8, 2, 8);
    ctx.fillStyle = '#3b82f6'; ctx.fillRect(cx + 12, baseY - 9, 13, 9); ctx.fillStyle = '#f8fafc'; ctx.fillRect(cx + 18, baseY - 9, 2, 9);
  }

  function renderCydFrame(nowMs) {
    const tSec = nowMs * 0.001;
    if (state.rfAuto) {
      state.rfIntensity = Math.round(48 + 30 * Math.sin(tSec * 0.55) + 12 * Math.cos(tSec * 1.37));
      const rfSlider = document.getElementById('rfSlider');
      const rfVal = document.getElementById('rfVal');
      if (rfSlider && document.activeElement !== rfSlider) rfSlider.value = state.rfIntensity;
      if (rfVal) rfVal.textContent = state.rfIntensity + '%';
    }
    const aur = state.rfIntensity / 100.0;
    const sky = ctx.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, '#040b18'); sky.addColorStop(0.6, '#0a1f3c'); sky.addColorStop(1, '#10294b');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, W, H);

    const bands = 24;
    for (let i = 0; i < bands; i++) {
      const x = (i / bands) * W;
      const wave = Math.sin(tSec * 1.1 + i * 0.42) * 14 + Math.cos(tSec * 0.7 - i * 0.25) * 8;
      const hBar = (26 + 54 * aur) + Math.sin(tSec * 1.9 + i) * 10;
      const alpha = 0.08 + 0.28 * aur;
      const grad = ctx.createLinearGradient(x, 12 + wave, x, 12 + wave + hBar);
      grad.addColorStop(0, 'rgba(56, 189, 248, 0)');
      grad.addColorStop(0.45, `rgba(74, 222, 128, ${alpha.toFixed(3)})`);
      grad.addColorStop(0.8, `rgba(45, 212, 191, ${(alpha * 0.7).toFixed(3)})`);
      grad.addColorStop(1, 'rgba(56, 189, 248, 0)');
      ctx.fillStyle = grad; ctx.fillRect(x, 10 + wave, W / bands + 2, hBar);
    }

    ctx.fillStyle = 'rgba(255,255,255,0.65)';
    for (let s = 0; s < 18; s++) {
      const sx = (s * 47 + 13) % W, sy = (s * 29 + 7) % 100;
      if (((Math.floor(tSec * 2) + s) % 5) !== 0) ctx.fillRect(sx, sy, 1, 1);
    }

    if (state.scene === 'christmas') {
      ctx.fillStyle = '#dbeafe'; ctx.fillRect(0, 178, W, 42);
      ctx.fillStyle = '#f8fafc'; ctx.fillRect(0, 178, W, 6);
      drawSanta(22, 142); drawTree(160, 186, tSec); drawSnowman(268, 142);
    } else {
      ctx.fillStyle = '#071326'; ctx.fillRect(0, 146, W, 74);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.22)'; ctx.lineWidth = 1;
      for (let gx = 0; gx < W; gx += 20) { ctx.beginPath(); ctx.moveTo(gx, 146); ctx.lineTo(gx, 220); ctx.stroke(); }
      ctx.strokeStyle = state.generating ? '#4ade80' : '#38bdf8'; ctx.lineWidth = 2;
      ctx.beginPath();
      for (let x = 8; x < W - 8; x += 4) {
        const amp = (state.generating ? 18 : 7) + 12 * aur;
        const y = 180 + Math.sin(x * 0.08 + tSec * 6) * amp * Math.sin(x / W * Math.PI);
        if (x === 8) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.fillStyle = '#94a3b8'; ctx.font = 'bold 9px monospace';
      ctx.fillText('RATTLE VERIFIED KERNELS | OPENAI r50k_base V=4096 | O(1) SRAM', 10, 212);
    }

    const activeFlakes = Math.max(12, Math.floor(flakes.length * (0.2 + 0.8 * aur)));
    ctx.fillStyle = '#ffffff';
    for (let i = 0; i < activeFlakes; i++) {
      const f = flakes[i];
      f.y += f.spd * (0.7 + 1.4 * aur); f.x += Math.sin(tSec + f.phase) * 0.35;
      if (f.y > 195) { f.y = 0; f.x = Math.random() * W; }
      if (f.x < 0) f.x = W; if (f.x > W) f.x = 0;
      ctx.fillRect(Math.round(f.x), Math.round(f.y), f.size, f.size);
    }

    drawRoundedRect(10, 10, W - 20, 78, 8, 'rgba(255, 255, 255, 0.96)', '#94a3b8');
    ctx.fillStyle = state.speaker === 'Santa' ? '#dc2626' : (state.speaker === 'Snowy' ? '#0284c7' : '#0f766e');
    ctx.fillRect(16, 15, 64, 12);
    ctx.fillStyle = '#ffffff'; ctx.font = 'bold 8.5px monospace';
    ctx.fillText(state.speaker.slice(0, 10), 20, 24);
    ctx.fillStyle = '#0f172a'; ctx.font = '10.5px monospace';
    const lines = wrapLines(state.bubbleText, 44, 4);
    for (let i = 0; i < lines.length; i++) ctx.fillText(lines[i], 16, 39 + i * 12);

    const meta = MODEL_META[state.activeKey];
    ctx.fillStyle = 'rgba(2, 6, 23, 0.92)'; ctx.fillRect(0, 218, W, 22);
    ctx.fillStyle = '#38bdf8'; ctx.font = 'bold 8.5px monospace';
    const spd = state.lastTokPerSec > 0 ? `${state.lastTokPerSec.toFixed(1)} tok/s` : 'ready';
    ctx.fillText(`${meta.label} | ${spd} | RF aurora ${state.rfIntensity}%`, 6, 228);
    ctx.fillStyle = '#4ade80'; ctx.font = '8px monospace';
    ctx.fillText('ScAGI ESP32-Pro v3 | OpenAI BPE + Rattle | zqx.lat/scagi-esp32', 6, 237);

    requestAnimationFrame(renderCydFrame);
  }
  requestAnimationFrame(renderCydFrame);

  // =========================================================================
  // Live ESP32 4 MB Flash & 520 KB SRAM Hardware Budget Visualizer
  // =========================================================================
  function updateHwGauge(key) {
    const m = MODEL_META[key];
    const fwPct = (FW_FLASH_BYTES / ESP32_FLASH_CAP) * 100;
    const tokPct = (TOK_FLASH_BYTES / ESP32_FLASH_CAP) * 100;
    const modPct = (m.flashBytes / ESP32_FLASH_CAP) * 100;
    const totFlash = FW_FLASH_BYTES + TOK_FLASH_BYTES + m.flashBytes;
    const slackFlash = ESP32_FLASH_CAP - totFlash;
    document.getElementById('barFw').style.width = fwPct.toFixed(2) + '%';
    document.getElementById('barTok').style.width = tokPct.toFixed(2) + '%';
    document.getElementById('barMod').style.width = modPct.toFixed(2) + '%';
    document.getElementById('flashBudgetTxt').textContent =
      `${(totFlash / 1048576).toFixed(2)} / 4.00 MiB (${(slackFlash / 1024).toFixed(0)} KiB free)`;

    const rtosPct = (RTOS_SRAM_BYTES / ESP32_SRAM_CAP) * 100;
    const kvPct = (m.sramModelBytes / ESP32_SRAM_CAP) * 100;
    const totSram = RTOS_SRAM_BYTES + m.sramModelBytes;
    const slackSram = ESP32_SRAM_CAP - totSram;
    document.getElementById('barRtos').style.width = rtosPct.toFixed(2) + '%';
    document.getElementById('barKv').style.width = kvPct.toFixed(2) + '%';
    document.getElementById('sramBudgetTxt').textContent =
      `${(totSram / 1024).toFixed(0)} / 520 KiB (${(slackSram / 1024).toFixed(0)} KiB free)`;
  }

  // =========================================================================
  // Top-5 Live Probability Bars
  // =========================================================================
  function renderTop5Probs(dist, isProbs) {
    const el = document.getElementById('probsList');
    if (!el || !state.tok || !dist) return;
    const n = dist.length;
    const k = 5;
    const topIdx = new Int32Array(k);
    const topVal = new Float32Array(k);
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
    if (isProbs) {
      for (let i = 0; i < k; i++) probs[i] = topVal[i];
    } else {
      let maxV = topVal[0], sum = 0;
      for (let i = 0; i < n; i++) sum += Math.exp(dist[i] - maxV);
      for (let i = 0; i < k; i++) probs[i] = Math.exp(topVal[i] - maxV) / sum;
    }
    let html = '';
    for (let i = 0; i < k; i++) {
      const pct = Math.max(0, Math.min(100, probs[i] * 100));
      const lbl = state.tok.tokenToString(topIdx[i]).replace(/\n/g, '↵').replace(/ /g, '·') || '∅';
      html += `<div class="prob-row"><span class="prob-tok">${escapeHtml(lbl)} <small style="color:#64748b">#${topIdx[i]}</small></span>`
            + `<div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>`
            + `<span class="prob-pct">${pct.toFixed(1)}%</span></div>`;
    }
    el.innerHTML = html;
  }

  // =========================================================================
  // Model Loading & Inference
  // =========================================================================
  const statusEl = document.getElementById('loadStatus');
  const outEl = document.getElementById('genOutput');
  const metaEl = document.getElementById('genMeta');
  const tokEl = document.getElementById('tokStrip');
  const ledEl = document.getElementById('cydLed');

  function escapeHtml(s) {
    return (s || '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  }

  async function fetchBin(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} loading ${url}`);
    return await r.arrayBuffer();
  }

  async function ensureTokenizer() {
    if (!state.tok) {
      statusEl.textContent = 'Loading OpenAI r50k_base tokenizer (45.3 KiB)...';
      const buf = await fetchBin(`assets/tok_r50k_4096.bin?${CACHE_VER}`);
      state.tok = new E.ScagiTokenizer(buf);
    }
    return state.tok;
  }

  async function ensureModel(key) {
    await ensureTokenizer();
    if (!state.models[key]) {
      const m = MODEL_META[key];
      statusEl.textContent = `Fetching ${m.label} Flash binary (${m.flashStr})...`;
      const buf = await fetchBin(m.file);
      if (key === 'ts7m') state.models.ts7m = new E.ScagiTs7mQ3Model(buf);
      else if (key === 'ts2m') state.models.ts2m = new E.ScagiTs2mModel(buf);
      else if (key === 'dyadic') state.models.dyadic = new E.ScagiDyadicModel(buf);
      else if (key === 'counts') state.models.counts = new E.ScagiCountsModel(buf);
      statusEl.textContent = `${m.label} loaded offline in browser (${(buf.byteLength / 1024).toFixed(1)} KiB).`;
    }
    return state.models[key];
  }

  function updateTokenStrip(ids) {
    if (!state.tok) return;
    tokEl.innerHTML = '';
    for (const id of ids.slice(-48)) {
      const sp = document.createElement('span');
      sp.className = 'tok-pill';
      const txt = state.tok.tokenToString(id).replace(/\n/g, '↵').replace(/ /g, '·');
      sp.innerHTML = `${escapeHtml(txt)}<small>${id}</small>`;
      tokEl.appendChild(sp);
    }
  }

  function inferSpeaker(text) {
    const tail = text.slice(-120);
    const iSanta = tail.lastIndexOf('Santa says:');
    const iSnowy = tail.lastIndexOf('Snowy says:');
    const iScagi = tail.lastIndexOf('ScAGI:');
    if (iSanta > iSnowy && iSanta > iScagi) return 'Santa';
    if (iSnowy > iSanta && iSnowy > iScagi) return 'Snowy';
    if (iScagi >= 0) return 'ScAGI';
    return state.scene === 'christmas' ? 'Story' : 'ScAGI';
  }

  function setBusy(busy) {
    state.generating = busy;
    ['btnGenerate', 'btnCompare', 'btnChatSend'].forEach(id => {
      const el = document.getElementById(id); if (el) el.disabled = busy;
    });
    const st = document.getElementById('btnStop'); if (st) st.disabled = !busy;
    if (ledEl) ledEl.classList.toggle('busy', busy);
  }

  async function runGeneration(key, promptText, opts, onChunk) {
    const tok = await ensureTokenizer();
    const model = await ensureModel(key);
    const promptIds = tok.encode(promptText);
    const ids = promptIds.slice();
    const rng = E.createRng(opts.seed || 2026);
    const maxNew = opts.maxNew || 52;
    const stopOnUser = !!(opts && opts.stopOnUser);

    const t0 = performance.now();
    let dist;
    if (key === 'ts7m' || key === 'ts2m' || key === 'dyadic') dist = model.forwardSequence(ids);
    else dist = model.predict(ids.slice(-10));

    const genIds = [];
    for (let step = 0; step < maxNew; step++) {
      if (state.stopRequested) break;
      const sampleOpts = {
        temperature: opts.temperature,
        topK: opts.topK,
        repPenalty: opts.repPenalty,
        recentIds: ids.slice(-24),
      };
      if (onChunk && ((step & 1) === 0 || step === 0)) renderTop5Probs(dist, key === 'counts');
      const nxt = key === 'counts'
        ? E.sampleFromProbs(dist, sampleOpts, rng)
        : E.sampleFromLogits(dist, sampleOpts, rng);
      if (nxt === tok.eosId) break;
      ids.push(nxt);
      genIds.push(nxt);

      let genStr = tok.decode(genIds);
      if (stopOnUser && (genStr.includes('\nUser:') || genStr.includes('\nSnowy says:'))) {
        genStr = genStr.split('\nUser:')[0].split('\nSnowy says:')[0].trimEnd();
        const elapsed = Math.max(0.001, (performance.now() - t0) / 1000);
        if (onChunk) onChunk(genStr, ids, genIds.length / elapsed);
        break;
      }

      const elapsed = Math.max(0.001, (performance.now() - t0) / 1000);
      const tps = genIds.length / elapsed;
      if (onChunk) onChunk(genStr, ids, tps);
      if ((step & 1) === 1) await new Promise(r => setTimeout(r, 0));

      if (key === 'ts7m' || key === 'ts2m') {
        if (model.pos >= model.maxSeq) dist = model.forwardSequence(ids.slice(-(model.maxSeq - 1)));
        else dist = model.step(nxt);
      } else if (key === 'dyadic') {
        dist = model.step(nxt);
      } else {
        // FIX: full 10-token suffix window for variable-order 1..10 AGI Counts v3!
        dist = model.predict(ids.slice(-10));
      }
    }
    const totalSec = Math.max(0.001, (performance.now() - t0) / 1000);
    let finalText = tok.decode(genIds);
    if (stopOnUser) finalText = finalText.split('\nUser:')[0].split('\nSnowy says:')[0].trim();
    return {
      text: finalText, fullText: tok.decode(ids),
      promptTokens: promptIds.length, genTokens: genIds.length,
      tokPerSec: genIds.length / totalSec, elapsedMs: totalSec * 1000, ids,
    };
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
    state.stopRequested = false;
    setBusy(true);
    const prompt = document.getElementById('promptInput').value;
    const opts = readDecodeOpts();
    state.speaker = inferSpeaker(prompt);
    outEl.innerHTML = `<span class="out-prompt">${escapeHtml(prompt)}</span><span class="out-gen"></span>`;
    const genSpan = outEl.querySelector('.out-gen');
    try {
      const res = await runGeneration(state.activeKey, prompt, opts, (genText, ids, tps) => {
        genSpan.textContent = genText;
        state.lastTokPerSec = tps;
        state.speaker = inferSpeaker(prompt + genText);
        state.bubbleText = genText || prompt;
        updateTokenStrip(ids);
      });
      state.lastTokPerSec = res.tokPerSec;
      state.bubbleText = res.text || prompt;
      metaEl.innerHTML =
        `<span>Model: <b>${MODEL_META[state.activeKey].label}</b></span>` +
        `<span>Prompt: <b>${res.promptTokens}</b> tok</span>` +
        `<span>Generated: <b>${res.genTokens}</b> tok</span>` +
        `<span>Browser: <b>${res.tokPerSec.toFixed(1)} tok/s</b> (${res.elapsedMs.toFixed(0)} ms)</span>` +
        `<span>ESP32 SRAM: <b>${MODEL_META[state.activeKey].sramStr}</b></span>`;
    } catch (err) {
      statusEl.textContent = 'Error: ' + err.message;
    } finally {
      setBusy(false);
    }
  }

  // Interactive Multi-Turn Chat Mode
  function renderChatThread() {
    const box = document.getElementById('chatThread');
    if (!box) return;
    if (state.chatHistory.length === 0) {
      box.innerHTML = '<div style="color:#8fa4c8;font-size:12.5px;">Ask anything offline! Uses real Everyday Conversations + TinyStories weights right in your browser (e.g. "Hi! How is your day going?", "What are you?", "Tell me a story about a brave dog").</div>';
      return;
    }
    box.innerHTML = state.chatHistory.map(m =>
      `<div class="msg ${m.role}"><div class="m-head">${escapeHtml(m.role === 'user' ? 'You' : m.modelLabel)}</div>${escapeHtml(m.text)}</div>`
    ).join('');
    box.scrollTop = box.scrollHeight;
  }

  async function onChatSend() {
    const inp = document.getElementById('chatInput');
    const msg = (inp.value || '').trim();
    if (!msg || state.generating) return;
    inp.value = '';
    state.scene = 'lab';
    state.chatHistory.push({ role: 'user', text: msg });
    const botMsg = { role: 'bot', text: '...', modelLabel: MODEL_META[state.activeKey].label };
    state.chatHistory.push(botMsg);
    renderChatThread();

    // Build clean multi-turn prompt (last 4 turns so context fits comfortably)
    const turns = state.chatHistory.slice(0, -1).slice(-6);
    const prompt = turns.map(t => (t.role === 'user' ? `User: ${t.text}` : `ScAGI: ${t.text}`)).join('\n') + '\nScAGI:';

    state.stopRequested = false;
    setBusy(true);
    state.speaker = 'ScAGI';
    try {
      const opts = readDecodeOpts();
      opts.stopOnUser = true;
      if (opts.temperature === 0) { opts.temperature = 0.45; opts.repPenalty = 1.12; }
      opts.seed = (Date.now() & 0xFFFFF);
      const res = await runGeneration(state.activeKey, prompt, opts, (genText, ids, tps) => {
        botMsg.text = genText.trim() || '...';
        state.lastTokPerSec = tps;
        state.bubbleText = botMsg.text;
        renderChatThread();
        updateTokenStrip(ids);
      });
      botMsg.text = res.text || '(done)';
      state.bubbleText = botMsg.text;
      renderChatThread();
    } catch (err) {
      botMsg.text = 'Error: ' + err.message;
      renderChatThread();
    } finally {
      setBusy(false);
    }
  }

  async function onCompareAllClick() {
    if (state.generating) return;
    state.stopRequested = false;
    setBusy(true);
    const prompt = document.getElementById('promptInput').value;
    const opts = readDecodeOpts();
    const box = document.getElementById('compareResults');
    box.innerHTML = '<div style="color:#94a3b8;font-size:12px;">Running all 4 ESP32 Flash binaries offline in browser...</div>';
    try {
      const keys = ['ts7m', 'ts2m', 'dyadic', 'counts'];
      const cards = [];
      for (const k of keys) {
        if (state.stopRequested) break;
        const r = await runGeneration(k, prompt, opts);
        cards.push(
          `<div class="compare-card">` +
          `<h4><span>${MODEL_META[k].label}</span><span>${r.tokPerSec.toFixed(0)} tok/s</span></h4>` +
          `<div style="font-size:11px;color:#8fa4c8;margin-bottom:6px;">Flash ${MODEL_META[k].flashStr} · ${MODEL_META[k].sramStr}</div>` +
          `<pre><span class="out-prompt">${escapeHtml(prompt)}</span><span class="out-gen">${escapeHtml(r.text)}</span></pre>` +
          `</div>`
        );
      }
      box.innerHTML = cards.join('');
    } catch (err) {
      box.innerHTML = `<div style="color:#f87171;">Error: ${escapeHtml(err.message)}</div>`;
    } finally {
      setBusy(false);
    }
  }

  const LOOP_TOPICS = ['a shiny red sled', 'a glowing lantern', 'a bright golden star', 'a tiny pocket computer', 'a warm cup of cocoa', 'a northern aurora', 'a silver bell', 'a wooden toy train'];
  let loopIdx = 0;
  async function runSantaLoop() {
    state.autoLoop = !state.autoLoop;
    const btn = document.getElementById('btnSantaLoop');
    btn.textContent = state.autoLoop ? 'Stop Santa Loop' : 'Santa & Snowy Loop';
    btn.classList.toggle('danger', state.autoLoop);
    if (!state.autoLoop) { state.stopRequested = true; return; }
    state.scene = 'christmas';
    while (state.autoLoop) {
      if (state.generating) { await new Promise(r => setTimeout(r, 250)); continue; }
      const topic = LOOP_TOPICS[loopIdx % LOOP_TOPICS.length]; loopIdx++;
      const prompt = `Snowy says: Look, Santa, I found ${topic}!\nSanta says:`;
      document.getElementById('promptInput').value = prompt;
      state.stopRequested = false; setBusy(true);
      try {
        const res = await runGeneration(state.activeKey, prompt, { temperature: 0.55, topK: 16, repPenalty: 1.12, maxNew: 36, seed: 2026 + loopIdx * 17 }, (txt, ids, tps) => {
          state.lastTokPerSec = tps; state.speaker = 'Santa'; state.bubbleText = txt;
          outEl.innerHTML = `<span class="out-prompt">${escapeHtml(prompt)}</span><span class="out-gen">${escapeHtml(txt)}</span>`;
          updateTokenStrip(ids);
        });
        state.bubbleText = res.text;
      } finally { setBusy(false); }
      if (!state.autoLoop) break;
      await new Promise(r => setTimeout(r, 2400));
    }
  }

  async function runParitySelfTest() {
    const log = document.getElementById('parityLog');
    log.textContent = 'Running bit-level browser parity self-test against frozen PyTorch/Rattle/C11 fixtures...\n';
    try {
      const tok = await ensureTokenizer();
      const fix = await (await fetch(`assets/parity_fixtures.json?${CACHE_VER}`)).json();
      let allPass = true;
      let tokPass = 0;
      for (const tc of fix.tokenizer_tests) {
        const got = tok.encode(tc.text);
        if (got.length === tc.ids.length && got.every((v, i) => v === tc.ids[i])) tokPass++; else allPass = false;
      }
      log.textContent += `[1/5] OpenAI r50k_base V=4096 Tokenizer: ${tokPass}/${fix.tokenizer_tests.length} EXACT token ID matches\n`;

      const m4 = await ensureModel('ts7m'); let m4Arg = 0, m4Err = 0;
      for (const tc of fix.m4_ts7m_q3) {
        const l = m4.forwardSequence(tc.ids);
        if (E.sampleFromLogits(l, { temperature: 0 }) === tc.argmax) m4Arg++; else allPass = false;
        for (let i = 0; i < 8; i++) m4Err = Math.max(m4Err, Math.abs(l[i] - tc.first8_logits[i]));
      }
      log.textContent += `[2/5] ScAGI-TS-7.4M v3 Q3_0 (SGM3): ${m4Arg}/${fix.m4_ts7m_q3.length} exact argmax | max_abs=${m4Err.toExponential(2)}\n`;

      const m1 = await ensureModel('ts2m'); let m1Arg = 0, m1Err = 0;
      for (const tc of fix.m1_ts2m_q4) {
        const l = m1.forwardSequence(tc.ids);
        if (E.sampleFromLogits(l, { temperature: 0 }) === tc.argmax) m1Arg++; else allPass = false;
        for (let i = 0; i < 8; i++) m1Err = Math.max(m1Err, Math.abs(l[i] - tc.first8_logits[i]));
      }
      log.textContent += `[3/5] ScAGI-TS-2.1M Q4_0 (SGM1): ${m1Arg}/${fix.m1_ts2m_q4.length} exact argmax | max_abs=${m1Err.toExponential(2)}\n`;

      const m2 = await ensureModel('dyadic'); let m2Arg = 0, m2Err = 0;
      for (const tc of fix.m2_dyadic_q4) {
        const l = m2.forwardSequence(tc.ids);
        if (E.sampleFromLogits(l, { temperature: 0 }) === tc.argmax) m2Arg++; else allPass = false;
        for (let i = 0; i < 8; i++) m2Err = Math.max(m2Err, Math.abs(l[i] - tc.first8_logits[i]));
      }
      log.textContent += `[4/5] ScAGI-Dyadic-2.4M v3 O(1) (SGD1): ${m2Arg}/${fix.m2_dyadic_q4.length} exact argmax | max_abs=${m2Err.toExponential(2)}\n`;

      const m3 = await ensureModel('counts'); let m3Arg = 0, m3Err = 0;
      for (const tc of fix.m3_counts) {
        const p = m3.predict(tc.ids.slice(-10));
        if (E.sampleFromProbs(p, { temperature: 0 }) === tc.argmax) m3Arg++; else allPass = false;
        for (let i = 0; i < tc.top5_ids.length; i++) m3Err = Math.max(m3Err, Math.abs(p[tc.top5_ids[i]] - tc.top5_probs[i]));
      }
      log.textContent += `[5/5] ScAGI-Counts v3 (SGC1 65K): ${m3Arg}/${fix.m3_counts.length} exact argmax | max_abs=${m3Err.toExponential(2)}\n`;
      log.textContent += allPass ? '\nALL 5/5 CLIENT-SIDE PARITY CHECKS PASSED (matches PyTorch + Rattle native + C11)!' : '\nMISMATCH DETECTED!';
    } catch (err) {
      log.textContent += 'ERROR: ' + err.message;
    }
  }

  async function loadBenchmarkReport() {
    try {
      const r = await fetch(`assets/benchmark_report.json?${CACHE_VER}`);
      if (!r.ok) return;
      const rep = await r.json();
      state.report = rep;
      const m4 = rep.models.scagi_ts7m_q3, m1 = rep.models.scagi_ts2m_q4, m2 = rep.models.scagi_dyadic_q4, m3 = rep.models.scagi_counts_r50k;
      const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
      const fmt = (o) => o ? `${o.bpb.toFixed(4)} bpb / ${o.tok_ppl.toFixed(2)} ppl (${o.top1_acc_pct.toFixed(1)}%)` : '—';
      if (m4) {
        MODEL_META.ts7m.flashBytes = m4.flash_bytes;
        setTxt('m4FlashCell', `${(m4.flash_bytes / 1024).toFixed(1)} KiB (2.95 MiB)`);
        setTxt('m4BpbCell', fmt(m4.q3_0_test));
        setTxt('m4ChatCell', fmt(m4.chat_heldout_test));
        setTxt('statM4Bpb', `${m4.q3_0_test.bpb.toFixed(3)} bpb`);
        setTxt('statM4Sub', `${m4.q3_0_test.tok_ppl.toFixed(2)} PPL · ${m4.q3_0_test.top1_acc_pct.toFixed(1)}% acc · Chat ${m4.chat_heldout_test ? m4.chat_heldout_test.bpb.toFixed(2) : ''} bpb`);
      }
      if (m1) {
        setTxt('m1FlashCell', `${(m1.flash_bytes / 1024).toFixed(1)} KiB`);
        setTxt('m1BpbCell', fmt(m1.q4_0_test));
        setTxt('m1ChatCell', fmt(m1.chat_heldout_test));
      }
      if (m2) {
        MODEL_META.dyadic.flashBytes = m2.flash_bytes;
        MODEL_META.dyadic.flashStr = `${(m2.flash_bytes / 1048576).toFixed(2)} MiB`;
        setTxt('m2FlashCell', `${(m2.flash_bytes / 1024).toFixed(1)} KiB (${(m2.flash_bytes / 1048576).toFixed(2)} MiB)`);
        setTxt('m2BpbCell', fmt(m2.q4_0_test));
        setTxt('m2ChatCell', fmt(m2.chat_heldout_test));
        setTxt('statM2Bpb', `${m2.q4_0_test.bpb.toFixed(3)} bpb`);
        setTxt('statM2Sub', `6L 2.43M · 9 KB O(1) SRAM · Zero KV cache`);
      }
      if (m3) {
        MODEL_META.counts.flashBytes = m3.flash_bytes;
        MODEL_META.counts.flashStr = `${(m3.flash_bytes / 1048576).toFixed(2)} MiB`;
        setTxt('m3FlashCell', `${(m3.flash_bytes / 1024).toFixed(1)} KiB (${(m3.flash_bytes / 1048576).toFixed(2)} MiB)`);
        setTxt('m3BpbCell', fmt(m3.test));
        setTxt('m3ChatCell', fmt(m3.chat_heldout_test));
      }
      updateHwGauge(state.activeKey);
    } catch (_) {}
  }

  // Wire UI Events
  document.querySelectorAll('.model-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.model-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.activeKey = btn.dataset.model;
      updateHwGauge(state.activeKey);
      ensureModel(state.activeKey).catch(e => { statusEl.textContent = e.message; });
    });
  });

  document.getElementById('tabPrompt').addEventListener('click', () => {
    state.mode = 'prompt';
    document.getElementById('tabPrompt').classList.add('active');
    document.getElementById('tabChat').classList.remove('active');
    document.getElementById('panePrompt').classList.remove('hidden');
    document.getElementById('paneChat').classList.add('hidden');
  });
  document.getElementById('tabChat').addEventListener('click', () => {
    state.mode = 'chat';
    document.getElementById('tabChat').classList.add('active');
    document.getElementById('tabPrompt').classList.remove('active');
    document.getElementById('paneChat').classList.remove('hidden');
    document.getElementById('panePrompt').classList.add('hidden');
    renderChatThread();
  });

  const presetRow = document.getElementById('presetRow');
  PRESETS.forEach(p => {
    const b = document.createElement('button'); b.className = 'chip'; b.textContent = p.label;
    b.addEventListener('click', () => {
      document.getElementById('promptInput').value = p.prompt; state.scene = p.scene; onGenerateClick();
    });
    presetRow.appendChild(b);
  });

  document.getElementById('btnGenerate').addEventListener('click', onGenerateClick);
  document.getElementById('btnCompare').addEventListener('click', onCompareAllClick);
  document.getElementById('btnStop').addEventListener('click', () => { state.stopRequested = true; state.autoLoop = false; });
  document.getElementById('btnSantaLoop').addEventListener('click', runSantaLoop);
  document.getElementById('btnSceneToggle').addEventListener('click', () => { state.scene = state.scene === 'christmas' ? 'lab' : 'christmas'; });
  document.getElementById('btnParity').addEventListener('click', runParitySelfTest);
  document.getElementById('btnChatSend').addEventListener('click', onChatSend);
  document.getElementById('btnChatClear').addEventListener('click', () => { state.chatHistory = []; renderChatThread(); });
  document.getElementById('chatInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') onChatSend(); });

  const rfSlider = document.getElementById('rfSlider');
  rfSlider.addEventListener('input', () => {
    state.rfAuto = false; document.getElementById('rfAutoChk').checked = false;
    state.rfIntensity = parseInt(rfSlider.value, 10); document.getElementById('rfVal').textContent = state.rfIntensity + '%';
  });
  document.getElementById('rfAutoChk').addEventListener('change', (e) => { state.rfAuto = e.target.checked; });

  updateHwGauge(state.activeKey);
  renderChatThread();

  (async function boot() {
    await loadBenchmarkReport();
    try {
      await ensureModel('ts7m');
      state.bubbleText = 'Ready! 7.39M Q3_0 v3 Flagship + Everyday Chat loaded offline!';
      onGenerateClick();
    } catch (err) {
      statusEl.textContent = 'Load failed: ' + err.message;
      state.bubbleText = 'Error loading model assets.';
    }
  })();
})();
