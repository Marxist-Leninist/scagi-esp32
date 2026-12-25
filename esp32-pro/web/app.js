/* SPDX-License-Identifier: MIT
 * ScAGI ESP32-Pro Interactive Playground UI + CYD 320x240 Pixel-Art Simulator
 */
(function () {
  'use strict';

  const E = window.ScagiEsp32Engine;
  const state = {
    tok: null,
    models: { ts7m: null, ts2m: null, dyadic: null, counts: null },
    activeKey: 'ts7m',
    report: null,
    fixtures: null,
    generating: false,
    stopRequested: false,
    autoLoop: false,
    rfIntensity: 55,
    rfAuto: true,
    scene: 'christmas', // 'christmas' or 'lab'
    bubbleText: 'Loading OpenAI r50k_base (45 KB) + Q4_0 weights...',
    speaker: 'ScAGI',
    lastTokPerSec: 0,
    totalGenTokens: 0,
  };

  const MODEL_META = {
    ts7m: {
      label: 'ScAGI-TS-7.4M',
      file: 'assets/scagi_ts7m_q3.bin',
      flashStr: '2.95 MiB',
      sramStr: '128 KB KV (int4)',
      paramsStr: '7.38M Q3_0',
    },
    ts2m: {
      label: 'ScAGI-TS-2.1M',
      file: 'assets/scagi_ts2m_q4.bin',
      flashStr: '1.18 MiB',
      sramStr: '128 KB KV (int4)',
      paramsStr: '2.12M Q4_0',
    },
    dyadic: {
      label: 'ScAGI-Dyadic-O1',
      file: 'assets/scagi_dyadic_q4.bin',
      flashStr: '487 KiB',
      sramStr: '4 KB O(1) SRAM',
      paramsStr: '874K Q4_0',
    },
    counts: {
      label: 'ScAGI-Counts',
      file: 'assets/scagi_counts_r50k.bin',
      flashStr: '656 KiB',
      sramStr: '<2 KB SRAM',
      paramsStr: '24K ctx / 0 MAC',
    },
  };

  const PRESETS = [
    {
      label: 'Santa & Snowy (CYD)',
      scene: 'christmas',
      prompt: 'Snowy says: Look, Santa, I found a shiny red sled!\nSanta says:',
    },
    {
      label: 'Once Upon a Time',
      scene: 'christmas',
      prompt: 'Once upon a time, there was a little girl named Lily.',
    },
    {
      label: 'ScAGI Pocket Q&A',
      scene: 'lab',
      prompt: 'User: What are you?\nScAGI:',
    },
    {
      label: 'O(1) ESP32 SRAM',
      scene: 'lab',
      prompt: 'User: Why is O(1) memory useful on an ESP32?\nScAGI:',
    },
    {
      label: 'Merry Christmas!',
      scene: 'christmas',
      prompt: 'User: Merry Christmas!\nScAGI:',
    },
  ];

  // =========================================================================
  // CYD 320x240 Pixel-Art Canvas Renderer (ESP32-2432S028R ILI9341 Replica)
  // =========================================================================
  const canvas = document.getElementById('cydCanvas');
  const ctx = canvas.getContext('2d');
  const W = 320, H = 240;
  const flakes = [];
  for (let i = 0; i < 90; i++) {
    flakes.push({
      x: Math.random() * W,
      y: Math.random() * 190,
      spd: 0.25 + Math.random() * 0.85,
      size: Math.random() < 0.3 ? 2 : 1,
      phase: Math.random() * Math.PI * 2,
    });
  }

  function wrapLines(text, maxChars, maxLines) {
    const clean = (text || '').replace(/\r/g, '').replace(/\n+/g, ' ').trim();
    if (!clean) return ['...'];
    const words = clean.split(' ');
    const lines = [];
    let cur = '';
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      if (!cur) {
        cur = w.slice(0, maxChars);
      } else if (cur.length + 1 + w.length <= maxChars) {
        cur += ' ' + w;
      } else {
        lines.push(cur);
        cur = w.slice(0, maxChars);
      }
    }
    if (cur) lines.push(cur);
    return lines.slice(-maxLines);
  }

  function drawRoundedRect(x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
  }

  function drawSanta(x, y) {
    // Boots
    ctx.fillStyle = '#1f2937';
    ctx.fillRect(x + 4, y + 36, 7, 5);
    ctx.fillRect(x + 15, y + 36, 7, 5);
    // Red coat
    ctx.fillStyle = '#dc2626';
    ctx.fillRect(x + 2, y + 18, 22, 18);
    // Belt
    ctx.fillStyle = '#111827';
    ctx.fillRect(x + 2, y + 27, 22, 3);
    ctx.fillStyle = '#facc15';
    ctx.fillRect(x + 10, y + 26, 6, 5);
    // Fur trim
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(x + 2, y + 34, 22, 3);
    // Head + beard
    ctx.fillStyle = '#fed7aa';
    ctx.fillRect(x + 6, y + 8, 14, 10);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(x + 5, y + 14, 16, 7);
    ctx.fillRect(x + 8, y + 20, 10, 3);
    // Eyes
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(x + 9, y + 11, 2, 2);
    ctx.fillRect(x + 15, y + 11, 2, 2);
    // Hat
    ctx.fillStyle = '#dc2626';
    ctx.fillRect(x + 5, y + 2, 16, 6);
    ctx.fillRect(x + 9, y - 1, 10, 4);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(x + 4, y + 7, 18, 3);
    ctx.fillRect(x + 20, y + 1, 4, 4);
  }

  function drawSnowman(x, y) {
    // Bottom & torso snowballs
    ctx.fillStyle = '#e2e8f0';
    ctx.fillRect(x + 2, y + 22, 22, 18);
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(x + 4, y + 20, 18, 20);
    ctx.fillRect(x + 6, y + 9, 14, 12);
    // Scarf
    ctx.fillStyle = '#ef4444';
    ctx.fillRect(x + 5, y + 19, 16, 3);
    ctx.fillRect(x + 16, y + 21, 3, 7);
    // Coal eyes & buttons
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(x + 9, y + 12, 2, 2);
    ctx.fillRect(x + 15, y + 12, 2, 2);
    ctx.fillRect(x + 12, y + 25, 2, 2);
    ctx.fillRect(x + 12, y + 30, 2, 2);
    // Carrot nose
    ctx.fillStyle = '#f97316';
    ctx.fillRect(x + 12, y + 14, 5, 2);
    // Top hat
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(x + 4, y + 7, 18, 2);
    ctx.fillRect(x + 7, y, 12, 7);
    ctx.fillStyle = '#ef4444';
    ctx.fillRect(x + 7, y + 5, 12, 2);
  }

  function drawTree(cx, baseY, tSec) {
    // Trunk
    ctx.fillStyle = '#78350f';
    ctx.fillRect(cx - 5, baseY - 12, 10, 12);
    // Pine tiers
    const tiers = [
      { y: baseY - 10, w: 46, h: 18 },
      { y: baseY - 24, w: 36, h: 16 },
      { y: baseY - 37, w: 26, h: 15 },
      { y: baseY - 49, w: 14, h: 13 },
    ];
    for (const tr of tiers) {
      ctx.fillStyle = '#15803d';
      ctx.beginPath();
      ctx.moveTo(cx, tr.y - tr.h);
      ctx.lineTo(cx - tr.w / 2, tr.y);
      ctx.lineTo(cx + tr.w / 2, tr.y);
      ctx.closePath();
      ctx.fill();
    }
    // Star
    ctx.fillStyle = '#fde047';
    ctx.fillRect(cx - 3, baseY - 66, 6, 6);
    ctx.fillRect(cx - 5, baseY - 64, 10, 2);
    ctx.fillRect(cx - 1, baseY - 68, 2, 10);
    // Twinkling ornaments
    const bulbs = [
      [-12, -16, '#ef4444'], [10, -18, '#38bdf8'], [0, -27, '#facc15'],
      [-8, -33, '#f472b6'], [9, -35, '#4ade80'], [0, -45, '#ef4444'],
    ];
    const phase = Math.floor(tSec * 3);
    bulbs.forEach((b, idx) => {
      ctx.fillStyle = (idx + phase) % 2 === 0 ? b[2] : '#ffffff';
      ctx.fillRect(cx + b[0], baseY + b[1], 3, 3);
    });
    // Gifts
    ctx.fillStyle = '#ef4444'; ctx.fillRect(cx - 24, baseY - 8, 12, 8);
    ctx.fillStyle = '#facc15'; ctx.fillRect(cx - 19, baseY - 8, 2, 8);
    ctx.fillStyle = '#3b82f6'; ctx.fillRect(cx + 12, baseY - 9, 13, 9);
    ctx.fillStyle = '#f8fafc'; ctx.fillRect(cx + 18, baseY - 9, 2, 9);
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

    // Night sky gradient
    const sky = ctx.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, '#040b18');
    sky.addColorStop(0.6, '#0a1f3c');
    sky.addColorStop(1, '#10294b');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H);

    // Aurora Borealis ribbons controlled by Wi-Fi RF activity
    const bands = 24;
    for (let i = 0; i < bands; i++) {
      const x = (i / bands) * W;
      const wave = Math.sin(tSec * 1.1 + i * 0.42) * 14 + Math.cos(tSec * 0.7 - i * 0.25) * 8;
      const hBar = (26 + 54 * aur) + Math.sin(tSec * 1.9 + i) * 10;
      const alpha = 0.08 + 0.28 * aur;
      const grad = ctx.createLinearGradient(x, 12 + wave, x, 12 + wave + hBar);
      grad.addColorStop(0, `rgba(56, 189, 248, 0)`);
      grad.addColorStop(0.45, `rgba(74, 222, 128, ${alpha.toFixed(3)})`);
      grad.addColorStop(0.8, `rgba(45, 212, 191, ${(alpha * 0.7).toFixed(3)})`);
      grad.addColorStop(1, `rgba(56, 189, 248, 0)`);
      ctx.fillStyle = grad;
      ctx.fillRect(x, 10 + wave, W / bands + 2, hBar);
    }

    // Stars
    ctx.fillStyle = 'rgba(255,255,255,0.65)';
    for (let s = 0; s < 18; s++) {
      const sx = (s * 47 + 13) % W;
      const sy = (s * 29 + 7) % 100;
      if (((Math.floor(tSec * 2) + s) % 5) !== 0) ctx.fillRect(sx, sy, 1, 1);
    }

    if (state.scene === 'christmas') {
      // Snowy ground
      ctx.fillStyle = '#dbeafe';
      ctx.fillRect(0, 178, W, 42);
      ctx.fillStyle = '#f8fafc';
      ctx.fillRect(0, 178, W, 6);
      drawSanta(22, 142);
      drawTree(160, 186, tSec);
      drawSnowman(268, 142);
    } else {
      // ScAGI Pocket Lab telemetry floor
      ctx.fillStyle = '#071326';
      ctx.fillRect(0, 146, W, 74);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.22)';
      ctx.lineWidth = 1;
      for (let gx = 0; gx < W; gx += 20) {
        ctx.beginPath(); ctx.moveTo(gx, 146); ctx.lineTo(gx, 220); ctx.stroke();
      }
      // Oscilloscope wave driven by RF & generation state
      ctx.strokeStyle = state.generating ? '#4ade80' : '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let x = 8; x < W - 8; x += 4) {
        const amp = (state.generating ? 18 : 7) + 12 * aur;
        const y = 180 + Math.sin(x * 0.08 + tSec * 6) * amp * Math.sin(x / W * Math.PI);
        if (x === 8) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.fillStyle = '#94a3b8';
      ctx.font = 'bold 9px monospace';
      ctx.fillText('RATTLE VERIFIED KERNELS | OPENAI r50k_base V=4096 | O(1) SRAM', 10, 212);
    }

    // Falling snow modulated by RF activity
    const activeFlakes = Math.max(12, Math.floor(flakes.length * (0.2 + 0.8 * aur)));
    ctx.fillStyle = '#ffffff';
    for (let i = 0; i < activeFlakes; i++) {
      const f = flakes[i];
      f.y += f.spd * (0.7 + 1.4 * aur);
      f.x += Math.sin(tSec + f.phase) * 0.35;
      if (f.y > 195) { f.y = 0; f.x = Math.random() * W; }
      if (f.x < 0) f.x = W;
      if (f.x > W) f.x = 0;
      ctx.fillRect(Math.round(f.x), Math.round(f.y), f.size, f.size);
    }

    // Speech bubble (crisp white rounded card just like CYD demo)
    drawRoundedRect(10, 10, W - 20, 78, 8, 'rgba(255, 255, 255, 0.96)', '#94a3b8');
    // Speaker pill
    ctx.fillStyle = state.speaker === 'Santa' ? '#dc2626' : (state.speaker === 'Snowy' ? '#0284c7' : '#0f766e');
    ctx.fillRect(16, 15, 64, 12);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 8.5px monospace';
    ctx.fillText(state.speaker.slice(0, 10), 20, 24);

    ctx.fillStyle = '#0f172a';
    ctx.font = '10.5px monospace';
    const lines = wrapLines(state.bubbleText, 44, 4);
    for (let i = 0; i < lines.length; i++) {
      ctx.fillText(lines[i], 16, 39 + i * 12);
    }

    // Status HUD bar
    const meta = MODEL_META[state.activeKey];
    ctx.fillStyle = 'rgba(2, 6, 23, 0.92)';
    ctx.fillRect(0, 218, W, 22);
    ctx.fillStyle = '#38bdf8';
    ctx.font = 'bold 8.5px monospace';
    const spd = state.lastTokPerSec > 0 ? `${state.lastTokPerSec.toFixed(1)} tok/s` : 'ready';
    ctx.fillText(`${meta.label} | ${spd} | RF aurora ${state.rfIntensity}%`, 6, 228);
    ctx.fillStyle = '#4ade80';
    ctx.font = '8px monospace';
    ctx.fillText(`ScAGI ESP32-Pro | OpenAI BPE + Rattle | zqx.lat/scagi-esp32`, 6, 237);

    requestAnimationFrame(renderCydFrame);
  }
  requestAnimationFrame(renderCydFrame);

  // =========================================================================
  // Model Loading & Inference
  // =========================================================================
  const statusEl = document.getElementById('loadStatus');
  const outEl = document.getElementById('genOutput');
  const metaEl = document.getElementById('genMeta');
  const tokEl = document.getElementById('tokStrip');
  const ledEl = document.getElementById('cydLed');

  async function fetchBin(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`HTTP ${r.status} loading ${url}`);
    return await r.arrayBuffer();
  }

  async function ensureTokenizer() {
    if (!state.tok) {
      statusEl.textContent = 'Loading OpenAI r50k_base tokenizer (45.3 KiB)...';
      const buf = await fetchBin('assets/tok_r50k_4096.bin');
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
    const slice = ids.slice(-48);
    for (const id of slice) {
      const sp = document.createElement('span');
      sp.className = 'tok-pill';
      const txt = state.tok.tokenToString(id).replace(/\n/g, '↵').replace(/ /g, '·');
      sp.innerHTML = `${escapeHtml(txt)}<small>${id}</small>`;
      tokEl.appendChild(sp);
    }
  }

  function escapeHtml(s) {
    return s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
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
    document.getElementById('btnGenerate').disabled = busy;
    document.getElementById('btnCompare').disabled = busy;
    document.getElementById('btnStop').disabled = !busy;
    if (ledEl) ledEl.classList.toggle('busy', busy);
  }

  async function runGeneration(key, promptText, opts, onChunk) {
    const tok = await ensureTokenizer();
    const model = await ensureModel(key);
    const promptIds = tok.encode(promptText);
    const ids = promptIds.slice();
    const rng = E.createRng(opts.seed || 42);
    const maxNew = opts.maxNew || 48;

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
      const nxt = key === 'counts'
        ? E.sampleFromProbs(dist, sampleOpts, rng)
        : E.sampleFromLogits(dist, sampleOpts, rng);
      if (nxt === tok.eosId) break;
      ids.push(nxt);
      genIds.push(nxt);

      const elapsed = Math.max(0.001, (performance.now() - t0) / 1000);
      const tps = genIds.length / elapsed;
      if (onChunk) onChunk(tok.decode(genIds), ids, tps);

      // Yield to browser paint loop every 2 tokens for smooth live streaming
      if ((step & 1) === 1) await new Promise(r => setTimeout(r, 0));

      if (key === 'ts7m' || key === 'ts2m') {
        if (model.pos >= model.maxSeq) {
          dist = model.forwardSequence(ids.slice(-(model.maxSeq - 1)));
        } else {
          dist = model.step(nxt);
        }
      } else if (key === 'dyadic') {
        dist = model.step(nxt);
      } else {
        dist = model.predict(ids.slice(-3));
      }
    }
    const totalSec = Math.max(0.001, (performance.now() - t0) / 1000);
    return {
      text: tok.decode(genIds),
      fullText: tok.decode(ids),
      promptTokens: promptIds.length,
      genTokens: genIds.length,
      tokPerSec: genIds.length / totalSec,
      elapsedMs: totalSec * 1000,
      ids,
    };
  }

  function readDecodeOpts() {
    return {
      temperature: parseFloat(document.getElementById('tempInput').value) || 0.0,
      topK: parseInt(document.getElementById('topKInput').value, 10) || 20,
      repPenalty: parseFloat(document.getElementById('repInput').value) || 1.0,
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
        `<span>Prompt: <b>${res.promptTokens}</b> OpenAI tok</span>` +
        `<span>Generated: <b>${res.genTokens}</b> tok</span>` +
        `<span>Browser speed: <b>${res.tokPerSec.toFixed(1)} tok/s</b> (${res.elapsedMs.toFixed(0)} ms)</span>` +
        `<span>ESP32 SRAM: <b>${MODEL_META[state.activeKey].sramStr}</b></span>`;
    } catch (err) {
      statusEl.textContent = 'Error: ' + err.message;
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

  // Santa & Snowy Continuous CYD Demo Loop (matches Lukas's live board loop)
  const LOOP_TOPICS = [
    'a shiny red sled', 'a glowing lantern', 'a bright golden star',
    'a tiny pocket computer', 'a warm cup of cocoa', 'a northern aurora',
    'a silver bell', 'a wooden toy train',
  ];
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
      const topic = LOOP_TOPICS[loopIdx % LOOP_TOPICS.length];
      loopIdx++;
      const prompt = `Snowy says: Look, Santa, I found ${topic}!\nSanta says:`;
      document.getElementById('promptInput').value = prompt;
      state.stopRequested = false;
      setBusy(true);
      try {
        const res = await runGeneration(state.activeKey, prompt, {
          temperature: 0.55, topK: 16, repPenalty: 1.12, maxNew: 36, seed: 2026 + loopIdx * 17
        }, (txt, ids, tps) => {
          state.lastTokPerSec = tps;
          state.speaker = 'Santa';
          state.bubbleText = txt;
          outEl.innerHTML = `<span class="out-prompt">${escapeHtml(prompt)}</span><span class="out-gen">${escapeHtml(txt)}</span>`;
          updateTokenStrip(ids);
        });
        state.bubbleText = res.text;
      } finally {
        setBusy(false);
      }
      if (!state.autoLoop) break;
      await new Promise(r => setTimeout(r, 2400));
    }
  }

  // =========================================================================
  // Live Browser Parity Self-Test vs PyTorch / Rattle Native / C11 Fixtures
  // =========================================================================
  async function runParitySelfTest() {
    const log = document.getElementById('parityLog');
    log.textContent = 'Running bit-level browser parity self-test against frozen PyTorch/Rattle/C11 fixtures...\n';
    try {
      const tok = await ensureTokenizer();
      const fixResp = await fetch('assets/parity_fixtures.json?v=2');
      const fix = await fixResp.json();
      let allPass = true;

      // 1. Tokenizer exact ID parity
      let tokPass = 0;
      for (const tc of fix.tokenizer_tests) {
        const got = tok.encode(tc.text);
        const eq = got.length === tc.ids.length && got.every((v, i) => v === tc.ids[i]);
        if (eq) tokPass++; else allPass = false;
      }
      log.textContent += `[1/5] OpenAI r50k_base V=4096 Tokenizer: ${tokPass}/${fix.tokenizer_tests.length} EXACT token ID matches\n`;

      // 2. Flagship Model 4 (SGM3 Q3_0-g64 7.4M)
      const m4 = await ensureModel('ts7m');
      let m4Arg = 0, m4MaxErr = 0;
      for (const tc of fix.m4_ts7m_q3) {
        const logits = m4.forwardSequence(tc.ids);
        const arg = E.sampleFromLogits(logits, { temperature: 0 });
        if (arg === tc.argmax) m4Arg++; else allPass = false;
        for (let i = 0; i < 8; i++) m4MaxErr = Math.max(m4MaxErr, Math.abs(logits[i] - tc.first8_logits[i]));
      }
      log.textContent += `[2/5] ScAGI-TS-7.4M Q3_0 (SGM3): ${m4Arg}/${fix.m4_ts7m_q3.length} exact argmax | max_abs_logit_delta=${m4MaxErr.toExponential(2)}\n`;

      // 3. Model 1 (SGM1 Q4_0 2.1M)
      const m1 = await ensureModel('ts2m');
      let m1Arg = 0, m1MaxErr = 0;
      for (const tc of fix.m1_ts2m_q4) {
        const logits = m1.forwardSequence(tc.ids);
        const arg = E.sampleFromLogits(logits, { temperature: 0 });
        if (arg === tc.argmax) m1Arg++; else allPass = false;
        for (let i = 0; i < 8; i++) m1MaxErr = Math.max(m1MaxErr, Math.abs(logits[i] - tc.first8_logits[i]));
      }
      log.textContent += `[3/5] ScAGI-TS-2.1M Q4_0 (SGM1): ${m1Arg}/${fix.m1_ts2m_q4.length} exact argmax | max_abs_logit_delta=${m1MaxErr.toExponential(2)}\n`;

      // 4. Model 2 (SGD1 O(1) Q4_0)
      const m2 = await ensureModel('dyadic');
      let m2Arg = 0, m2MaxErr = 0;
      for (const tc of fix.m2_dyadic_q4) {
        const logits = m2.forwardSequence(tc.ids);
        const arg = E.sampleFromLogits(logits, { temperature: 0 });
        if (arg === tc.argmax) m2Arg++; else allPass = false;
        for (let i = 0; i < 8; i++) m2MaxErr = Math.max(m2MaxErr, Math.abs(logits[i] - tc.first8_logits[i]));
      }
      log.textContent += `[4/5] ScAGI-Dyadic-O1 Q4_0 (SGD1): ${m2Arg}/${fix.m2_dyadic_q4.length} exact argmax | max_abs_logit_delta=${m2MaxErr.toExponential(2)}\n`;

      // 5. Model 3 (SGC1 AGI Counts)
      const m3 = await ensureModel('counts');
      let m3Arg = 0, m3MaxErr = 0;
      for (const tc of fix.m3_counts) {
        const probs = m3.predict(tc.ids.slice(-10));
        const arg = E.sampleFromProbs(probs, { temperature: 0 });
        if (arg === tc.argmax) m3Arg++; else allPass = false;
        for (let i = 0; i < tc.top5_ids.length; i++) {
          m3MaxErr = Math.max(m3MaxErr, Math.abs(probs[tc.top5_ids[i]] - tc.top5_probs[i]));
        }
      }
      log.textContent += `[5/5] ScAGI-Counts-Dialogue (SGC1): ${m3Arg}/${fix.m3_counts.length} exact argmax | max_abs_prob_delta=${m3MaxErr.toExponential(2)}\n`;
      log.textContent += allPass ? '\nALL 5/5 CLIENT-SIDE PARITY CHECKS PASSED (matches PyTorch + Rattle native + C11)!' : '\nMISMATCH DETECTED!';
    } catch (err) {
      log.textContent += 'ERROR: ' + err.message;
    }
  }

  // =========================================================================
  // Hydrate Benchmark Table from assets/benchmark_report.json
  // =========================================================================
  async function loadBenchmarkReport() {
    try {
      const r = await fetch('assets/benchmark_report.json?v=2');
      if (!r.ok) return;
      const rep = await r.json();
      state.report = rep;
      const m4 = rep.models.scagi_ts7m_q3;
      const m1 = rep.models.scagi_ts2m_q4;
      const m2 = rep.models.scagi_dyadic_q4;
      const m3 = rep.models.scagi_counts_r50k;

      const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
      if (m4) {
        setTxt('m4FlashCell', `${(m4.flash_bytes / 1024).toFixed(1)} KiB (2.95 MiB)`);
        setTxt('m4BpbCell', `${m4.q3_0_test.bpb.toFixed(4)} bpb / ${m4.q3_0_test.tok_ppl.toFixed(2)} ppl (${m4.q3_0_test.top1_acc_pct.toFixed(1)}% acc)`);
        setTxt('statM4Bpb', `${m4.q3_0_test.bpb.toFixed(3)} bpb`);
        setTxt('statM4Sub', `${m4.q3_0_test.tok_ppl.toFixed(2)} PPL · ${m4.q3_0_test.top1_acc_pct.toFixed(1)}% acc (7.38M Q3_0)`);
      }
      setTxt('m1FlashCell', `${(m1.flash_bytes / 1024).toFixed(1)} KiB`);
      setTxt('m1BpbCell', `${m1.q4_0_test.bpb.toFixed(4)} bpb / ${m1.q4_0_test.tok_ppl.toFixed(2)} ppl (${m1.q4_0_test.top1_acc_pct.toFixed(1)}% acc)`);
      setTxt('m2FlashCell', `${(m2.flash_bytes / 1024).toFixed(1)} KiB`);
      setTxt('m2BpbCell', `${m2.q4_0_test.bpb.toFixed(4)} bpb / ${m2.q4_0_test.tok_ppl.toFixed(2)} ppl (${m2.q4_0_test.top1_acc_pct.toFixed(1)}% acc)`);
      setTxt('m3FlashCell', `${(m3.flash_bytes / 1024).toFixed(1)} KiB`);
      setTxt('m3BpbCell', `${m3.test.bpb.toFixed(4)} bpb / ${m3.test.tok_ppl.toFixed(2)} ppl (${m3.test.top1_acc_pct.toFixed(1)}% acc)`);
      setTxt('statM2Bpb', `${m2.q4_0_test.bpb.toFixed(3)} bpb`);

      MODEL_META.dyadic.flashStr = `${(m2.flash_bytes / 1024).toFixed(0)} KiB`;
      MODEL_META.counts.flashStr = `${(m3.flash_bytes / 1024).toFixed(0)} KiB`;
    } catch (_) {}
  }

  // =========================================================================
  // Wire UI Events & Auto-Boot Default Model
  // =========================================================================
  document.querySelectorAll('.model-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.model-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.activeKey = btn.dataset.model;
      ensureModel(state.activeKey).catch(e => { statusEl.textContent = e.message; });
    });
  });

  const presetRow = document.getElementById('presetRow');
  PRESETS.forEach(p => {
    const b = document.createElement('button');
    b.className = 'chip';
    b.textContent = p.label;
    b.addEventListener('click', () => {
      document.getElementById('promptInput').value = p.prompt;
      state.scene = p.scene;
      onGenerateClick();
    });
    presetRow.appendChild(b);
  });

  document.getElementById('btnGenerate').addEventListener('click', onGenerateClick);
  document.getElementById('btnCompare').addEventListener('click', onCompareAllClick);
  document.getElementById('btnStop').addEventListener('click', () => { state.stopRequested = true; state.autoLoop = false; });
  document.getElementById('btnSantaLoop').addEventListener('click', runSantaLoop);
  document.getElementById('btnSceneToggle').addEventListener('click', () => {
    state.scene = state.scene === 'christmas' ? 'lab' : 'christmas';
  });
  document.getElementById('btnParity').addEventListener('click', runParitySelfTest);

  const rfSlider = document.getElementById('rfSlider');
  rfSlider.addEventListener('input', () => {
    state.rfAuto = false;
    document.getElementById('rfAutoChk').checked = false;
    state.rfIntensity = parseInt(rfSlider.value, 10);
    document.getElementById('rfVal').textContent = state.rfIntensity + '%';
  });
  document.getElementById('rfAutoChk').addEventListener('change', (e) => {
    state.rfAuto = e.target.checked;
  });

  // Boot: load report + tokenizer + default M1 model and run a crisp opening prompt!
  (async function boot() {
    await loadBenchmarkReport();
    try {
      await ensureModel('ts7m');
      state.bubbleText = 'Ready! 7.38M Q3_0 Flagship + OpenAI r50k_base loaded offline. Click Generate!';
      onGenerateClick();
    } catch (err) {
      statusEl.textContent = 'Load failed: ' + err.message;
      state.bubbleText = 'Error loading model assets.';
    }
  })();
})();
