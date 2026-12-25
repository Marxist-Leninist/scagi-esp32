/* SPDX-License-Identifier: MIT
 * ScAGI ESP32-Pro: Pure Client-Side JavaScript Inference Engine
 * Runs directly on the exact ESP32 Flash binary formats:
 *   - SGTK: OpenAI GPT-2 r50k_base closed BPE prefix (V=4096, 100% lossless UTF-8)
 *   - SGM1: ScAGI-TinyStories-2.1M-OpenAI (GPT-Neo 8L D=128 H=16 FF=512, Q4_0 group-32)
 *   - SGD1: ScAGI-Dyadic-O1-874K-OpenAI (4L Dual-Timescale Gated-Dyadic, O(1) 4 KB SRAM, Q4_0)
 *   - SGC1: ScAGI-Counts-Dialogue-OpenAI (Variable-order 1..3 FNV-1a Flash hash table, 0 matmuls)
 * Bit-for-bit verified against PyTorch, Rattle native (-O3 --no-fallback), and C11 firmware.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.ScagiEsp32Engine = factory();
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // Precompute exact IEEE-754 binary16 -> binary32 table (65,536 entries)
  const F16_TABLE = new Float32Array(65536);
  (function buildF16Table() {
    const u32 = new Uint32Array(1);
    const f32 = new Float32Array(u32.buffer);
    for (let h = 0; h < 65536; h++) {
      const sign = (h & 0x8000) << 16;
      const exp = (h >>> 10) & 0x1F;
      const frac = h & 0x03FF;
      let bits;
      if (exp === 0) {
        if (frac === 0) {
          bits = sign;
        } else {
          let e = -14;
          let m = frac;
          while ((m & 0x0400) === 0) { m <<= 1; e--; }
          m &= 0x03FF;
          bits = sign | ((e + 127) << 23) | (m << 13);
        }
      } else if (exp === 31) {
        bits = sign | 0x7F800000 | (frac << 13);
      } else {
        bits = sign | ((exp + 112) << 23) | (frac << 13);
      }
      u32[0] = bits >>> 0;
      F16_TABLE[h] = f32[0];
    }
  })();

  function readAscii4(u8, off) {
    return String.fromCharCode(u8[off], u8[off + 1], u8[off + 2], u8[off + 3]);
  }

  // =========================================================================
  // 1. OpenAI GPT-2 r50k_base Closed-Prefix Tokenizer (SGTK)
  // =========================================================================
  class ScagiTokenizer {
    constructor(arrayBuffer) {
      const u8 = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
      const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
      if (readAscii4(u8, 0) !== 'SGTK') throw new Error('Bad SGTK magic');
      this.version = dv.getUint16(4, true);
      this.vocabSize = dv.getUint16(6, true);
      this.nMerges = dv.getUint16(8, true);
      this.eosId = dv.getUint16(10, true);
      let off = 12;
      this.byteToId = u8.slice(off, off + 256); off += 256;
      const blobLen = dv.getUint32(off, true); off += 4;
      const metaOff = off; off += this.vocabSize * 3;
      const blob = u8.slice(off, off + blobLen); off += blobLen;
      this.idToBytes = new Array(this.vocabSize);
      for (let i = 0; i < this.vocabSize; i++) {
        const bo = dv.getUint16(metaOff + i * 3, true);
        const bl = u8[metaOff + i * 3 + 2];
        this.idToBytes[i] = blob.slice(bo, bo + bl);
      }
      this.pairToMerge = new Map();
      for (let r = 0; r < this.nMerges; r++) {
        const lid = dv.getUint16(off + r * 4, true);
        const rid = dv.getUint16(off + r * 4 + 2, true);
        this.pairToMerge.set((lid << 16) | rid, 256 + r);
      }
      this.textEncoder = new TextEncoder();
      this.textDecoder = new TextDecoder('utf-8');
      this.byteLength = u8.byteLength;
    }

    static isAlpha(c) { return (c >= 65 && c <= 90) || (c >= 97 && c <= 122); }
    static isDigit(c) { return c >= 48 && c <= 57; }
    static isSpace(c) { return c === 9 || c === 10 || c === 11 || c === 12 || c === 13 || c === 32; }

    pretokenizeBytes(data) {
      const out = [];
      const n = data.length;
      let i = 0;
      const isAlpha = ScagiTokenizer.isAlpha;
      const isDigit = ScagiTokenizer.isDigit;
      const isSpace = ScagiTokenizer.isSpace;
      while (i < n) {
        const c = data[i];
        if (c === 39 && i + 1 < n) {
          const c1 = data[i + 1];
          if (c1 === 115 || c1 === 116 || c1 === 109 || c1 === 100) {
            out.push(data.subarray(i, i + 2)); i += 2; continue;
          }
          if (i + 2 < n) {
            const c2 = data[i + 2];
            if ((c1 === 114 && c2 === 101) || (c1 === 118 && c2 === 101) || (c1 === 108 && c2 === 108)) {
              out.push(data.subarray(i, i + 3)); i += 3; continue;
            }
          }
        }
        if (c === 32 && i + 1 < n && !isSpace(data[i + 1])) {
          let j = i + 1;
          if (isAlpha(data[j])) {
            while (j < n && isAlpha(data[j])) j++;
          } else if (isDigit(data[j])) {
            while (j < n && isDigit(data[j])) j++;
          } else {
            while (j < n && !isAlpha(data[j]) && !isDigit(data[j]) && !isSpace(data[j])) j++;
          }
          out.push(data.subarray(i, j)); i = j; continue;
        }
        if (isAlpha(c)) {
          let j = i + 1;
          while (j < n && isAlpha(data[j])) j++;
          out.push(data.subarray(i, j)); i = j; continue;
        }
        if (isDigit(c)) {
          let j = i + 1;
          while (j < n && isDigit(data[j])) j++;
          out.push(data.subarray(i, j)); i = j; continue;
        }
        if (isSpace(c)) {
          let j = i + 1;
          while (j < n && isSpace(data[j])) j++;
          if (j < n && (j - i) > 1 && data[j - 1] === 32) j--;
          out.push(data.subarray(i, j)); i = j; continue;
        }
        let j = i + 1;
        while (j < n && !isAlpha(data[j]) && !isDigit(data[j]) && !isSpace(data[j])) j++;
        out.push(data.subarray(i, j)); i = j;
      }
      return out;
    }

    encodeChunk(chunk) {
      const ids = new Array(chunk.length);
      for (let i = 0; i < chunk.length; i++) ids[i] = this.byteToId[chunk[i]];
      while (ids.length > 1) {
        let bestMid = 1e9;
        let bestI = -1;
        for (let k = 0; k < ids.length - 1; k++) {
          const mid = this.pairToMerge.get((ids[k] << 16) | ids[k + 1]);
          if (mid !== undefined && mid < bestMid) {
            bestMid = mid;
            bestI = k;
          }
        }
        if (bestI < 0) break;
        ids.splice(bestI, 2, bestMid);
      }
      return ids;
    }

    encode(text) {
      const bytes = this.textEncoder.encode(text);
      const chunks = this.pretokenizeBytes(bytes);
      const out = [];
      for (let i = 0; i < chunks.length; i++) {
        const ids = this.encodeChunk(chunks[i]);
        for (let k = 0; k < ids.length; k++) out.push(ids[k]);
      }
      return out;
    }

    decode(ids) {
      let total = 0;
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (id >= 0 && id < this.vocabSize && id !== this.eosId) total += this.idToBytes[id].length;
      }
      const buf = new Uint8Array(total);
      let p = 0;
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (id >= 0 && id < this.vocabSize && id !== this.eosId) {
          const b = this.idToBytes[id];
          buf.set(b, p);
          p += b.length;
        }
      }
      return this.textDecoder.decode(buf);
    }

    tokenToString(id) {
      if (id === this.eosId) return '<|endoftext|>';
      if (id < 0 || id >= this.vocabSize) return '';
      return this.textDecoder.decode(this.idToBytes[id]);
    }
  }

  // =========================================================================
  // Shared Q4_0 Group-32 + Math Helpers (matches Rattle & C11 kernels)
  // =========================================================================
  function makeCursor(arrayBuffer) {
    const u8 = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let pos = 0;
    return {
      u8, dv,
      get pos() { return pos; },
      set pos(v) { pos = v; },
      readF16Vec(n) {
        const out = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          out[i] = F16_TABLE[dv.getUint16(pos, true)];
          pos += 2;
        }
        return out;
      },
      readQ4Matrix(rows, cols) {
        const ng = (rows * cols) >>> 5;
        const scales = new Float32Array(ng);
        for (let i = 0; i < ng; i++) {
          scales[i] = F16_TABLE[dv.getUint16(pos, true)];
          pos += 2;
        }
        const packed = u8.subarray(pos, pos + ng * 16);
        pos += ng * 16;
        return { rows, cols, scales, packed };
      },
      readQ3Matrix(rows, cols) {
        const ng = (rows * cols) >>> 6; // group-64
        const scales = new Float32Array(ng);
        for (let i = 0; i < ng; i++) {
          scales[i] = F16_TABLE[dv.getUint16(pos, true)];
          pos += 2;
        }
        const packed = u8.subarray(pos, pos + ng * 24);
        pos += ng * 24;
        return { rows, cols, scales, packed };
      }
    };
  }

  function q3EmbedRow(mat, row, out) {
    const cols = mat.cols;
    const gpr = cols >>> 6;
    const gBase = row * gpr;
    const scales = mat.scales;
    const packed = mat.packed;
    for (let g = 0; g < gpr; g++) {
      const sc = scales[gBase + g];
      const pOff = (gBase + g) * 24;
      const oOff = g << 6;
      for (let c = 0; c < 8; c++) {
        const bOff = pOff + c * 3;
        const bits = packed[bOff] | (packed[bOff + 1] << 8) | (packed[bOff + 2] << 16);
        const wOff = oOff + (c << 3);
        out[wOff]     = ((bits & 7) - 4) * sc;
        out[wOff + 1] = (((bits >>> 3) & 7) - 4) * sc;
        out[wOff + 2] = (((bits >>> 6) & 7) - 4) * sc;
        out[wOff + 3] = (((bits >>> 9) & 7) - 4) * sc;
        out[wOff + 4] = (((bits >>> 12) & 7) - 4) * sc;
        out[wOff + 5] = (((bits >>> 15) & 7) - 4) * sc;
        out[wOff + 6] = (((bits >>> 18) & 7) - 4) * sc;
        out[wOff + 7] = (((bits >>> 21) & 7) - 4) * sc;
      }
    }
  }

  function q3MatVec(mat, x, bias, out) {
    const rows = mat.rows;
    const cols = mat.cols;
    const gpr = cols >>> 6;
    const scales = mat.scales;
    const packed = mat.packed;
    for (let r = 0; r < rows; r++) {
      let acc = bias ? bias[r] : 0.0;
      const gBase = r * gpr;
      for (let g = 0; g < gpr; g++) {
        const sc = scales[gBase + g];
        const pOff = (gBase + g) * 24;
        const xOff = g << 6;
        let dot = 0.0;
        for (let c = 0; c < 8; c++) {
          const bOff = pOff + c * 3;
          const bits = packed[bOff] | (packed[bOff + 1] << 8) | (packed[bOff + 2] << 16);
          const wOff = xOff + (c << 3);
          dot += ((bits & 7) - 4) * x[wOff]
               + (((bits >>> 3) & 7) - 4) * x[wOff + 1]
               + (((bits >>> 6) & 7) - 4) * x[wOff + 2]
               + (((bits >>> 9) & 7) - 4) * x[wOff + 3]
               + (((bits >>> 12) & 7) - 4) * x[wOff + 4]
               + (((bits >>> 15) & 7) - 4) * x[wOff + 5]
               + (((bits >>> 18) & 7) - 4) * x[wOff + 6]
               + (((bits >>> 21) & 7) - 4) * x[wOff + 7];
        }
        acc += dot * sc;
      }
      out[r] = acc;
    }
  }

  function q4EmbedRow(mat, row, out) {
    const cols = mat.cols;
    const gpr = cols >>> 5;
    const gBase = row * gpr;
    const scales = mat.scales;
    const packed = mat.packed;
    for (let g = 0; g < gpr; g++) {
      const sc = scales[gBase + g];
      const pOff = (gBase + g) << 4;
      const oOff = g << 5;
      for (let j = 0; j < 16; j++) {
        const b = packed[pOff + j];
        out[oOff + (j << 1)] = ((b & 0x0F) - 8) * sc;
        out[oOff + (j << 1) + 1] = (((b >>> 4) & 0x0F) - 8) * sc;
      }
    }
  }

  function q4MatVec(mat, x, bias, out) {
    const rows = mat.rows;
    const cols = mat.cols;
    const gpr = cols >>> 5;
    const scales = mat.scales;
    const packed = mat.packed;
    for (let r = 0; r < rows; r++) {
      let acc = bias ? bias[r] : 0.0;
      const gBase = r * gpr;
      for (let g = 0; g < gpr; g++) {
        const sc = scales[gBase + g];
        const pOff = (gBase + g) << 4;
        const xOff = g << 5;
        let dot = 0.0;
        for (let j = 0; j < 16; j++) {
          const b = packed[pOff + j];
          dot += ((b & 0x0F) - 8) * x[xOff + (j << 1)]
               + (((b >>> 4) & 0x0F) - 8) * x[xOff + (j << 1) + 1];
        }
        acc += dot * sc;
      }
      out[r] = acc;
    }
  }

  function layerNorm(x, w, b, out, n) {
    let mean = 0.0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let v = 0.0;
    for (let i = 0; i < n; i++) {
      const d = x[i] - mean;
      v += d * d;
    }
    const inv = 1.0 / Math.sqrt(v / n + 1e-5);
    for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
  }

  function rmsNorm(x, w, out, n) {
    let ss = 0.0;
    for (let i = 0; i < n; i++) ss += x[i] * x[i];
    const inv = 1.0 / Math.sqrt(ss / n + 1e-5);
    for (let i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
  }

  function geluTanhInplace(x, n) {
    const c = 0.7978845608028654;
    for (let i = 0; i < n; i++) {
      const v = x[i];
      x[i] = 0.5 * v * (1.0 + Math.tanh(c * (v + 0.044715 * v * v * v)));
    }
  }

  function silu(v) { return v / (1.0 + Math.exp(-v)); }
  function sigmoid(v) { return 1.0 / (1.0 + Math.exp(-v)); }

  // =========================================================================
  // 2. Model 1: ScAGI-TinyStories-2.1M-OpenAI (SGM1, Q4_0 GPT-Neo)
  // =========================================================================
  class ScagiTs2mModel {
    constructor(arrayBuffer) {
      const cur = makeCursor(arrayBuffer);
      if (readAscii4(cur.u8, 0) !== 'SGM1') throw new Error('Bad SGM1 magic');
      this.version = cur.dv.getUint16(4, true);
      this.vocabSize = cur.dv.getUint16(6, true);
      this.d = cur.dv.getUint16(8, true);
      this.nLayers = cur.dv.getUint16(10, true);
      this.nHeads = cur.dv.getUint16(12, true);
      this.ff = cur.dv.getUint16(14, true);
      this.maxSeq = cur.dv.getUint16(16, true);
      this.eosId = cur.dv.getUint16(18, true);
      this.groupSize = cur.dv.getUint16(20, true);
      cur.pos = 22;

      const D = this.d;
      const FF = this.ff;
      this.wte = cur.readQ4Matrix(this.vocabSize, D);
      this.wpe = cur.readF16Vec(this.maxSeq * D);
      this.layers = [];
      for (let l = 0; l < this.nLayers; l++) {
        this.layers.push({
          ln1W: cur.readF16Vec(D),
          ln1B: cur.readF16Vec(D),
          q: cur.readQ4Matrix(D, D),
          k: cur.readQ4Matrix(D, D),
          v: cur.readQ4Matrix(D, D),
          outW: cur.readQ4Matrix(D, D),
          outB: cur.readF16Vec(D),
          ln2W: cur.readF16Vec(D),
          ln2B: cur.readF16Vec(D),
          fcW: cur.readQ4Matrix(FF, D),
          fcB: cur.readF16Vec(FF),
          prW: cur.readQ4Matrix(D, FF),
          prB: cur.readF16Vec(D),
        });
      }
      this.lnfW = cur.readF16Vec(D);
      this.lnfB = cur.readF16Vec(D);
      if (cur.pos !== cur.u8.byteLength) {
        throw new Error(`SGM1 size mismatch: parsed ${cur.pos} vs ${cur.u8.byteLength}`);
      }
      this.byteLength = cur.u8.byteLength;

      // Scratch buffers
      this._x = new Float32Array(D);
      this._h = new Float32Array(D);
      this._q = new Float32Array(D);
      this._y = new Float32Array(D);
      this._o = new Float32Array(D);
      this._m = new Float32Array(FF);
      this._att = new Float32Array(this.maxSeq);
      this.logits = new Float32Array(this.vocabSize);
      this.kCache = new Float32Array(this.nLayers * this.maxSeq * D);
      this.vCache = new Float32Array(this.nLayers * this.maxSeq * D);
      this.pos = 0;
    }

    reset() {
      this.pos = 0;
    }

    step(tok, posOpt) {
      const pos = posOpt !== undefined ? posOpt : this.pos;
      const D = this.d;
      const H = this.nHeads;
      const hd = D / H;
      const MS = this.maxSeq;
      const x = this._x;
      const h = this._h;
      const q = this._q;
      const y = this._y;
      const o = this._o;
      const m = this._m;
      const att = this._att;

      q4EmbedRow(this.wte, tok, x);
      const wpeOff = pos * D;
      for (let i = 0; i < D; i++) x[i] += this.wpe[wpeOff + i];

      for (let l = 0; l < this.nLayers; l++) {
        const ly = this.layers[l];
        layerNorm(x, ly.ln1W, ly.ln1B, h, D);
        const kvLayerOff = l * MS * D;
        const kRow = this.kCache.subarray(kvLayerOff + pos * D, kvLayerOff + (pos + 1) * D);
        const vRow = this.vCache.subarray(kvLayerOff + pos * D, kvLayerOff + (pos + 1) * D);
        q4MatVec(ly.q, h, null, q);
        q4MatVec(ly.k, h, null, kRow);
        q4MatVec(ly.v, h, null, vRow);

        // GPT-Neo unscaled causal multi-head attention (matches TinyStories-3M!)
        for (let hi = 0; hi < H; hi++) {
          const hOff = hi * hd;
          let maxS = -1e30;
          for (let t = 0; t <= pos; t++) {
            const kBase = kvLayerOff + t * D + hOff;
            let s = 0.0;
            for (let j = 0; j < hd; j++) s += q[hOff + j] * this.kCache[kBase + j];
            att[t] = s;
            if (s > maxS) maxS = s;
          }
          let sumE = 0.0;
          for (let t = 0; t <= pos; t++) {
            const e = Math.exp(att[t] - maxS);
            att[t] = e;
            sumE += e;
          }
          const invE = 1.0 / sumE;
          for (let j = 0; j < hd; j++) {
            let acc = 0.0;
            for (let t = 0; t <= pos; t++) {
              acc += (att[t] * invE) * this.vCache[kvLayerOff + t * D + hOff + j];
            }
            y[hOff + j] = acc;
          }
        }

        q4MatVec(ly.outW, y, ly.outB, o);
        for (let i = 0; i < D; i++) x[i] += o[i];

        layerNorm(x, ly.ln2W, ly.ln2B, h, D);
        q4MatVec(ly.fcW, h, ly.fcB, m);
        geluTanhInplace(m, this.ff);
        q4MatVec(ly.prW, m, ly.prB, o);
        for (let i = 0; i < D; i++) x[i] += o[i];
      }

      layerNorm(x, this.lnfW, this.lnfB, h, D);
      q4MatVec(this.wte, h, null, this.logits);
      this.pos = pos + 1;
      return this.logits;
    }

    forwardSequence(ids) {
      this.reset();
      const start = Math.max(0, ids.length - this.maxSeq);
      let out = this.logits;
      for (let i = start; i < ids.length; i++) {
        out = this.step(ids[i], i - start);
      }
      return out;
    }
  }

  // =========================================================================
  // 3. Model 2: ScAGI-Dyadic-O1-874K-OpenAI (SGD1, O(1) 4 KB SRAM)
  // =========================================================================
  class ScagiDyadicModel {
    constructor(arrayBuffer) {
      const cur = makeCursor(arrayBuffer);
      if (readAscii4(cur.u8, 0) !== 'SGD1') throw new Error('Bad SGD1 magic');
      this.version = cur.dv.getUint16(4, true);
      this.vocabSize = cur.dv.getUint16(6, true);
      this.dEmb = cur.dv.getUint16(8, true);
      this.d = cur.dv.getUint16(10, true);
      this.nLayers = cur.dv.getUint16(12, true);
      this.ff = cur.dv.getUint16(14, true);
      this.eosId = cur.dv.getUint16(16, true);
      this.groupSize = cur.dv.getUint16(18, true);
      cur.pos = 20;

      const D = this.d;
      const DE = this.dEmb;
      const FF = this.ff;
      this.wte = cur.readQ4Matrix(this.vocabSize, DE);
      this.embUp = cur.readQ4Matrix(D, DE);
      this.layers = [];
      for (let l = 0; l < this.nLayers; l++) {
        this.layers.push({
          n1W: cur.readF16Vec(D),
          inW: cur.readQ4Matrix(4 * D, D),
          inB: cur.readF16Vec(4 * D),
          outW: cur.readQ4Matrix(D, D),
          outB: cur.readF16Vec(D),
          n2W: cur.readF16Vec(D),
          fuW: cur.readQ4Matrix(FF, D),
          fuB: cur.readF16Vec(FF),
          fdW: cur.readQ4Matrix(D, FF),
          fdB: cur.readF16Vec(D),
        });
      }
      this.lnfW = cur.readF16Vec(D);
      this.embDown = cur.readQ4Matrix(DE, D);
      if (cur.pos !== cur.u8.byteLength) {
        throw new Error(`SGD1 size mismatch: parsed ${cur.pos} vs ${cur.u8.byteLength}`);
      }
      this.byteLength = cur.u8.byteLength;

      this._e = new Float32Array(DE);
      this._x = new Float32Array(D);
      this._h = new Float32Array(D);
      this._u = new Float32Array(4 * D);
      this._mix = new Float32Array(D);
      this._o = new Float32Array(D);
      this._m = new Float32Array(FF);
      this.logits = new Float32Array(this.vocabSize);
      // O(1) persistent recurrent state: only nLayers * 2 * D * 4 bytes = 4,096 bytes!
      this.sfState = new Float32Array(this.nLayers * D);
      this.ssState = new Float32Array(this.nLayers * D);
    }

    reset() {
      this.sfState.fill(0.0);
      this.ssState.fill(0.0);
    }

    step(tok) {
      const D = this.d;
      const FF = this.ff;
      const e = this._e;
      const x = this._x;
      const h = this._h;
      const u = this._u;
      const mix = this._mix;
      const o = this._o;
      const m = this._m;

      q4EmbedRow(this.wte, tok, e);
      q4MatVec(this.embUp, e, null, x);

      for (let l = 0; l < this.nLayers; l++) {
        const ly = this.layers[l];
        const sOff = l * D;
        rmsNorm(x, ly.n1W, h, D);
        q4MatVec(ly.inW, h, ly.inB, u);
        for (let i = 0; i < D; i++) {
          const val = u[i];
          const af = sigmoid(u[D + i]);
          const as_ = sigmoid(u[2 * D + i]);
          const go = u[3 * D + i];
          const sf = af * this.sfState[sOff + i] + (1.0 - af) * val;
          const ss = as_ * this.ssState[sOff + i] + (1.0 - as_) * val;
          this.sfState[sOff + i] = sf;
          this.ssState[sOff + i] = ss;
          mix[i] = silu(go) * 0.5 * (sf + ss);
        }
        q4MatVec(ly.outW, mix, ly.outB, o);
        for (let i = 0; i < D; i++) x[i] += o[i];

        rmsNorm(x, ly.n2W, h, D);
        q4MatVec(ly.fuW, h, ly.fuB, m);
        for (let i = 0; i < FF; i++) m[i] = silu(m[i]);
        q4MatVec(ly.fdW, m, ly.fdB, o);
        for (let i = 0; i < D; i++) x[i] += o[i];
      }

      rmsNorm(x, this.lnfW, h, D);
      q4MatVec(this.embDown, h, null, e);
      q4MatVec(this.wte, e, null, this.logits);
      return this.logits;
    }

    forwardSequence(ids) {
      this.reset();
      let out = this.logits;
      for (let i = 0; i < ids.length; i++) out = this.step(ids[i]);
      return out;
    }
  }

  // =========================================================================
  // 4. Model 3: ScAGI-Counts-Dialogue-OpenAI (SGC1, 0-Matmul Flash Table)
  // =========================================================================
  class ScagiCountsModel {
    constructor(arrayBuffer) {
      const u8 = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
      const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
      if (readAscii4(u8, 0) !== 'SGC1') throw new Error('Bad SGC1 magic');
      this.version = dv.getUint16(4, true);
      this.vocabSize = dv.getUint16(6, true);
      this.topK = dv.getUint16(8, true);
      this.eosId = dv.getUint16(10, true);
      this.tableSize = dv.getUint32(12, true);
      this.mask = this.tableSize - 1;
      let off = 16;
      this.unigram = new Float32Array(this.vocabSize);
      for (let i = 0; i < this.vocabSize; i++) {
        this.unigram[i] = dv.getFloat32(off + i * 4, true);
      }
      off += this.vocabSize * 4;
      // Unpack flat typed arrays for fast exact lookup
      const ts = this.tableSize;
      this.keyLo = new Uint32Array(ts);
      this.keyHi = new Uint32Array(ts);
      this.tokIds = new Uint16Array(ts * 4);
      this.tokPq = new Uint8Array(ts * 4);
      for (let s = 0; s < ts; s++) {
        const so = off + s * 20;
        this.keyLo[s] = dv.getUint32(so, true);
        this.keyHi[s] = dv.getUint32(so + 4, true);
        const tb = s << 2;
        this.tokIds[tb] = dv.getUint16(so + 8, true);
        this.tokIds[tb + 1] = dv.getUint16(so + 10, true);
        this.tokIds[tb + 2] = dv.getUint16(so + 12, true);
        this.tokIds[tb + 3] = dv.getUint16(so + 14, true);
        this.tokPq[tb] = u8[so + 16];
        this.tokPq[tb + 1] = u8[so + 17];
        this.tokPq[tb + 2] = u8[so + 18];
        this.tokPq[tb + 3] = u8[so + 19];
      }
      this.probs = new Float32Array(this.vocabSize);
      this.byteLength = u8.byteLength;
    }

    static ctxHashLoHi(order, toks) {
      let h1 = 2166136261 >>> 0;
      let h2 = 33554467 >>> 0;
      h1 = Math.imul(h1 ^ order, 16777619) >>> 0;
      h2 = Math.imul(h2 ^ Math.imul(order, 131), 2246822519) >>> 0;
      for (let i = 0; i < toks.length; i++) {
        const t = toks[i];
        const loB = t & 0xFF;
        const hiB = (t >>> 8) & 0xFF;
        h1 = Math.imul(h1 ^ loB, 16777619) >>> 0;
        h1 = Math.imul(h1 ^ hiB, 16777619) >>> 0;
        h2 = Math.imul(h2 ^ hiB, 2246822519) >>> 0;
        h2 = Math.imul(h2 ^ loB, 2246822519) >>> 0;
      }
      if (h1 === 0 && h2 === 0) h1 = 1;
      return [h1 >>> 0, h2 >>> 0];
    }

    lookup(order, toks) {
      const pair = ScagiCountsModel.ctxHashLoHi(order, toks);
      const lo = pair[0], hi = pair[1];
      let slot = lo & this.mask;
      for (let probe = 0; probe < 64; probe++) {
        const klo = this.keyLo[slot];
        const khi = this.keyHi[slot];
        if (klo === 0 && khi === 0) return -1;
        if (klo === lo && khi === hi) return slot;
        slot = (slot + 1) & this.mask;
      }
      return -1;
    }

    predict(hist) {
      const V = this.vocabSize;
      const probs = this.probs;
      for (let i = 0; i < V; i++) probs[i] = this.unigram[i] * 0.01;
      const n = hist.length;
      const orders = [10, 8, 6, 5, 4, 3, 2, 1];
      const weights = [1.80, 1.40, 0.90, 0.65, 0.45, 0.28, 0.14, 0.05];
      for (let oi = 0; oi < orders.length; oi++) {
        const order = orders[oi];
        if (n < order) continue;
        const toks = hist.slice(n - order);
        let hasEos = false;
        for (let k = 0; k < toks.length; k++) if (toks[k] === this.eosId) hasEos = true;
        if (hasEos) continue;
        const slot = this.lookup(order, toks);
        if (slot >= 0) {
          const tb = slot << 2;
          const w = weights[oi];
          for (let j = 0; j < 4; j++) {
            const pq = this.tokPq[tb + j];
            if (pq > 0) probs[this.tokIds[tb + j]] += w * (pq / 255.0);
          }
        }
      }
      let sum = 0.0;
      for (let i = 0; i < V; i++) sum += probs[i];
      const inv = sum > 0 ? 1.0 / sum : 1.0;
      for (let i = 0; i < V; i++) probs[i] *= inv;
      return probs;
    }
  }

  // =========================================================================
  // Sampling Helpers (Greedy / Top-K / Temperature with seeded PRNG)
  // =========================================================================
  function createRng(seed) {
    let s = (seed >>> 0) || 0x9E3779B9;
    return function next() {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function sampleFromLogits(logits, opts, rng) {
    const temp = opts && opts.temperature !== undefined ? opts.temperature : 0.0;
    const topK = opts && opts.topK !== undefined ? opts.topK : 20;
    const repPen = opts && opts.repPenalty !== undefined ? opts.repPenalty : 1.0;
    const recent = opts && opts.recentIds ? opts.recentIds : null;
    const n = logits.length;

    if (temp <= 1e-4) {
      let bestI = 0, bestV = -1e30;
      for (let i = 0; i < n; i++) {
        let v = logits[i];
        if (repPen > 1.0 && recent && recent.includes(i)) v = v > 0 ? v / repPen : v * repPen;
        if (v > bestV) { bestV = v; bestI = i; }
      }
      return bestI;
    }

    const k = Math.max(1, Math.min(topK, n));
    const topIdx = new Int32Array(k);
    const topVal = new Float32Array(k);
    topVal.fill(-1e30);
    for (let i = 0; i < n; i++) {
      let v = logits[i];
      if (repPen > 1.0 && recent && recent.includes(i)) v = v > 0 ? v / repPen : v * repPen;
      if (v > topVal[k - 1]) {
        let p = k - 1;
        while (p > 0 && v > topVal[p - 1]) {
          topVal[p] = topVal[p - 1];
          topIdx[p] = topIdx[p - 1];
          p--;
        }
        topVal[p] = v;
        topIdx[p] = i;
      }
    }
    const maxV = topVal[0];
    let sum = 0.0;
    for (let i = 0; i < k; i++) {
      topVal[i] = Math.exp((topVal[i] - maxV) / temp);
      sum += topVal[i];
    }
    let r = (rng ? rng() : Math.random()) * sum;
    for (let i = 0; i < k; i++) {
      r -= topVal[i];
      if (r <= 0) return topIdx[i];
    }
    return topIdx[0];
  }

  function sampleFromProbs(probs, opts, rng) {
    const temp = opts && opts.temperature !== undefined ? opts.temperature : 0.0;
    const topK = opts && opts.topK !== undefined ? opts.topK : 12;
    const n = probs.length;
    if (temp <= 1e-4) {
      let bestI = 0, bestV = -1;
      for (let i = 0; i < n; i++) if (probs[i] > bestV) { bestV = probs[i]; bestI = i; }
      return bestI;
    }
    const logits = new Float32Array(n);
    for (let i = 0; i < n; i++) logits[i] = Math.log(Math.max(probs[i], 1e-12));
    return sampleFromLogits(logits, { temperature: temp, topK, repPenalty: opts.repPenalty, recentIds: opts.recentIds }, rng);
  }

  // =========================================================================
  // 2b. Flagship Model 4: ScAGI-TinyStories-7.4M-OpenAI (SGM3, Q3_0-g64 GPT-Neo)
  // =========================================================================
  class ScagiTs7mQ3Model {
    constructor(arrayBuffer) {
      const cur = makeCursor(arrayBuffer);
      if (readAscii4(cur.u8, 0) !== 'SGM3') throw new Error('Bad SGM3 magic');
      this.version = cur.dv.getUint16(4, true);
      this.vocabSize = cur.dv.getUint16(6, true);
      this.d = cur.dv.getUint16(8, true);
      this.nLayers = cur.dv.getUint16(10, true);
      this.nHeads = cur.dv.getUint16(12, true);
      this.ff = cur.dv.getUint16(14, true);
      this.maxSeq = cur.dv.getUint16(16, true);
      this.eosId = cur.dv.getUint16(18, true);
      this.groupSize = cur.dv.getUint16(20, true);
      cur.pos = 22;

      const D = this.d;
      const FF = this.ff;
      this.wte = cur.readQ3Matrix(this.vocabSize, D);
      this.wpe = cur.readF16Vec(this.maxSeq * D);
      this.layers = [];
      for (let l = 0; l < this.nLayers; l++) {
        this.layers.push({
          ln1W: cur.readF16Vec(D),
          ln1B: cur.readF16Vec(D),
          q: cur.readQ3Matrix(D, D),
          k: cur.readQ3Matrix(D, D),
          v: cur.readQ3Matrix(D, D),
          outW: cur.readQ3Matrix(D, D),
          outB: cur.readF16Vec(D),
          ln2W: cur.readF16Vec(D),
          ln2B: cur.readF16Vec(D),
          fcW: cur.readQ3Matrix(FF, D),
          fcB: cur.readF16Vec(FF),
          prW: cur.readQ3Matrix(D, FF),
          prB: cur.readF16Vec(D),
        });
      }
      this.lnfW = cur.readF16Vec(D);
      this.lnfB = cur.readF16Vec(D);
      if (cur.pos !== cur.u8.byteLength) {
        throw new Error(`SGM3 size mismatch: parsed ${cur.pos} vs ${cur.u8.byteLength}`);
      }
      this.byteLength = cur.u8.byteLength;

      this._x = new Float32Array(D);
      this._h = new Float32Array(D);
      this._q = new Float32Array(D);
      this._y = new Float32Array(D);
      this._o = new Float32Array(D);
      this._m = new Float32Array(FF);
      this._att = new Float32Array(this.maxSeq);
      this.logits = new Float32Array(this.vocabSize);
      this.kCache = new Float32Array(this.nLayers * this.maxSeq * D);
      this.vCache = new Float32Array(this.nLayers * this.maxSeq * D);
      this.pos = 0;
    }

    reset() { this.pos = 0; }

    step(tok, posOpt) {
      const pos = posOpt !== undefined ? posOpt : this.pos;
      const D = this.d;
      const H = this.nHeads;
      const hd = D / H;
      const MS = this.maxSeq;
      const x = this._x, h = this._h, q = this._q, y = this._y, o = this._o, m = this._m, att = this._att;

      q3EmbedRow(this.wte, tok, x);
      const wpeOff = pos * D;
      for (let i = 0; i < D; i++) x[i] += this.wpe[wpeOff + i];

      for (let l = 0; l < this.nLayers; l++) {
        const ly = this.layers[l];
        layerNorm(x, ly.ln1W, ly.ln1B, h, D);
        const kvLayerOff = l * MS * D;
        const kRow = this.kCache.subarray(kvLayerOff + pos * D, kvLayerOff + (pos + 1) * D);
        const vRow = this.vCache.subarray(kvLayerOff + pos * D, kvLayerOff + (pos + 1) * D);
        q3MatVec(ly.q, h, null, q);
        q3MatVec(ly.k, h, null, kRow);
        q3MatVec(ly.v, h, null, vRow);

        for (let hi = 0; hi < H; hi++) {
          const hOff = hi * hd;
          let maxS = -1e30;
          for (let t = 0; t <= pos; t++) {
            const kBase = kvLayerOff + t * D + hOff;
            let s = 0.0;
            for (let j = 0; j < hd; j++) s += q[hOff + j] * this.kCache[kBase + j];
            att[t] = s;
            if (s > maxS) maxS = s;
          }
          let sumE = 0.0;
          for (let t = 0; t <= pos; t++) { const e = Math.exp(att[t] - maxS); att[t] = e; sumE += e; }
          const invE = 1.0 / sumE;
          for (let j = 0; j < hd; j++) {
            let acc = 0.0;
            for (let t = 0; t <= pos; t++) acc += (att[t] * invE) * this.vCache[kvLayerOff + t * D + hOff + j];
            y[hOff + j] = acc;
          }
        }

        q3MatVec(ly.outW, y, ly.outB, o);
        for (let i = 0; i < D; i++) x[i] += o[i];
        layerNorm(x, ly.ln2W, ly.ln2B, h, D);
        q3MatVec(ly.fcW, h, ly.fcB, m);
        geluTanhInplace(m, this.ff);
        q3MatVec(ly.prW, m, ly.prB, o);
        for (let i = 0; i < D; i++) x[i] += o[i];
      }

      layerNorm(x, this.lnfW, this.lnfB, h, D);
      q3MatVec(this.wte, h, null, this.logits);
      this.pos = pos + 1;
      return this.logits;
    }

    forwardSequence(ids) {
      this.reset();
      const start = Math.max(0, ids.length - this.maxSeq);
      let out = this.logits;
      for (let i = start; i < ids.length; i++) out = this.step(ids[i], i - start);
      return out;
    }
  }

  return {
    F16_TABLE,
    ScagiTokenizer,
    ScagiTs7mQ3Model,
    ScagiTs2mModel,
    ScagiDyadicModel,
    ScagiCountsModel,
    createRng,
    sampleFromLogits,
    sampleFromProbs,
  };
});
