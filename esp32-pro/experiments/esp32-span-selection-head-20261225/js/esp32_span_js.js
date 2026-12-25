/* ScAGI ESP32-Pro Learned Span-Selection Head — JS Mirror for 4-Way Bit Parity. */
"use strict";

function sgEsp32SpanValid(cStart, cEnd, seqLen, maxSpan, s, e) {
  if (seqLen > 128 || cEnd <= cStart || cEnd > seqLen || maxSpan === 0 || maxSpan > 32) return 0;
  if (s < cStart || e < s || e >= cEnd || (e - s + 1) > maxSpan) return 0;
  return 1;
}

function sgEsp32AbstainDecide(hasSpan, bestSpanOff, abstainOff, tauOff) {
  if (hasSpan !== 1) return 0;
  return bestSpanOff > (abstainOff + tauOff) ? 1 : 0;
}

function sgEsp32SpanBudgetOk(backboneFlash, headFlash, flashCap, dramBase, spanScratch, dramCap) {
  if (backboneFlash + headFlash > flashCap) return 0;
  if (dramBase + spanScratch > dramCap) return 0;
  return 1;
}

module.exports = { sgEsp32SpanValid, sgEsp32AbstainDecide, sgEsp32SpanBudgetOk };
