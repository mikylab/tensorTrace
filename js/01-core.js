// ══════════════════════════════════════════════
//  SEEDED PRNG
// ══════════════════════════════════════════════
let _seed = 42;
function seedRandom(s) { _seed = (s >>> 0) || 1; }
function lcg() {
  _seed = Math.imul(_seed, 1664525) + 1013904223 | 0;
  return (_seed >>> 0) / 4294967296;
}
function randn() {
  const u = Math.max(lcg(), 1e-10), v = lcg();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function kaiming(fanIn) { return randn() * Math.sqrt(2 / fanIn); }

// ══════════════════════════════════════════════
//  CORE MATH
// ══════════════════════════════════════════════
function matmul(A, B, M, K, N) {
  // A:[M,K] x B:[K,N] -> C:[M,N]
  const C = new Float32Array(M * N);
  for (let i = 0; i < M; i++)
    for (let k = 0; k < K; k++) {
      const a = A[i * K + k];
      for (let j = 0; j < N; j++)
        C[i * N + j] += a * B[k * N + j];
    }
  return C;
}

function softmaxRows(x, B, C) {
  const out = new Float32Array(x.length);
  for (let i = 0; i < B; i++) {
    let mx = -Infinity;
    for (let j = 0; j < C; j++) mx = Math.max(mx, x[i*C+j]);
    let s = 0;
    for (let j = 0; j < C; j++) { out[i*C+j] = Math.exp(x[i*C+j] - mx); s += out[i*C+j]; }
    for (let j = 0; j < C; j++) out[i*C+j] /= s;
  }
  return out;
}

// Rows for a rank-generic row-wise op: everything except the last dim collapses
// into the row index, because a row-major (B,S,D) buffer IS a (B*S, D) buffer.
function rowsOf(shape) {
  let n = 1;
  for (let i = 0; i < shape.length - 1; i++) n *= shape[i];
  return n;
}

// LayerNorm normalizes each ROW (each token) over its own features — the exact
// transpose of BatchNorm, which normalizes each feature over the batch.
function layerNormFwd(x, rows, D, gamma, beta, eps) {
  const out = new Float32Array(x.length);
  const mu = new Float32Array(rows), inv = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let m = 0;
    for (let j = 0; j < D; j++) m += x[r*D+j];
    m /= D;
    let v = 0;
    for (let j = 0; j < D; j++) { const d = x[r*D+j]-m; v += d*d; }
    v /= D;
    const iv = 1/Math.sqrt(v+eps);
    mu[r] = m; inv[r] = iv;
    for (let j = 0; j < D; j++) out[r*D+j] = gamma[j]*(x[r*D+j]-m)*iv + beta[j];
  }
  return {out, mu, inv};
}

function layerNormBwd(dOut, x, rows, D, gamma, mu, inv) {
  const dX = new Float32Array(x.length);
  const dGamma = new Float32Array(D), dBeta = new Float32Array(D);
  for (let r = 0; r < rows; r++) {
    const iv = inv[r], m = mu[r];
    let sumDy = 0, sumDyXhat = 0;
    for (let j = 0; j < D; j++) {
      const xhat = (x[r*D+j]-m)*iv, dy = dOut[r*D+j]*gamma[j];
      dGamma[j] += dOut[r*D+j]*xhat;
      dBeta[j]  += dOut[r*D+j];
      sumDy += dy; sumDyXhat += dy*xhat;
    }
    for (let j = 0; j < D; j++) {
      const xhat = (x[r*D+j]-m)*iv, dy = dOut[r*D+j]*gamma[j];
      dX[r*D+j] = iv*(dy - sumDy/D - xhat*sumDyXhat/D);
    }
  }
  return {dX, dGamma, dBeta};
}

// A (B,S,D) buffer holds H heads side by side: head h owns columns
// [h*dh, (h+1)*dh) of every token row. Slicing is a strided gather.
function headSlice(x, B, S, D, H, h) {
  const dh = D / H, out = new Float32Array(B * S * dh);
  for (let b = 0; b < B; b++)
    for (let s = 0; s < S; s++)
      for (let d = 0; d < dh; d++)
        out[(b*S+s)*dh + d] = x[(b*S+s)*D + h*dh + d];
  return out;
}

function headUnslice(dst, src, B, S, D, H, h) {
  const dh = D / H;
  for (let b = 0; b < B; b++)
    for (let s = 0; s < S; s++)
      for (let d = 0; d < dh; d++)
        dst[(b*S+s)*D + h*dh + d] = src[(b*S+s)*dh + d];
}

// Scaled dot-product attention, multi-head. q/k/v are (B,S,H*dh) row-major;
// out matches, attn is (B,H,S,S). Each head attends inside its own dh-dim
// subspace, which is why the scale is sqrt(dh) and NOT sqrt(D).
function sdpaForward(q, k, v, B, H, S, dh, causal) {
  const D = H * dh, scale = 1 / Math.sqrt(dh);
  const out = new Float32Array(B * S * D);
  const attn = new Float32Array(B * H * S * S);
  for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) {
    const ao = (b*H + h) * S * S, co = h*dh;
    for (let i = 0; i < S; i++) {
      const row = ao + i*S;
      let mx = -Infinity;
      for (let j = 0; j < S; j++) {
        if (causal && j > i) { attn[row+j] = -Infinity; continue; }
        let s = 0;
        for (let d = 0; d < dh; d++)
          s += q[(b*S+i)*D + co + d] * k[(b*S+j)*D + co + d];
        s *= scale;
        attn[row+j] = s;
        if (s > mx) mx = s;
      }
      let sum = 0;
      for (let j = 0; j < S; j++) {
        const e = attn[row+j] === -Infinity ? 0 : Math.exp(attn[row+j] - mx);
        attn[row+j] = e; sum += e;
      }
      for (let j = 0; j < S; j++) attn[row+j] /= sum;
      for (let d = 0; d < dh; d++) {
        let acc = 0;
        for (let j = 0; j < S; j++) acc += attn[row+j] * v[(b*S+j)*D + co + d];
        out[(b*S+i)*D + co + d] = acc;
      }
    }
  }
  return {out, attn};
}

// Backward through out = attn·V, attn = softmax(QKᵀ/√dh).
// Softmax Jacobian contracts to: dScore = attn * (dAttn - Σⱼ attn·dAttn).
function sdpaBackward(dOut, q, k, v, attn, B, H, S, dh, causal) {
  const D = H * dh, scale = 1 / Math.sqrt(dh);
  const dq = new Float32Array(B*S*D), dk = new Float32Array(B*S*D), dv = new Float32Array(B*S*D);
  const dAttn = new Float32Array(S);
  for (let b = 0; b < B; b++) for (let h = 0; h < H; h++) {
    const ao = (b*H + h) * S * S, co = h*dh;
    for (let i = 0; i < S; i++) {
      const row = ao + i*S;
      let dot = 0;
      for (let j = 0; j < S; j++) {
        let a = 0;
        for (let d = 0; d < dh; d++)
          a += dOut[(b*S+i)*D + co + d] * v[(b*S+j)*D + co + d];
        dAttn[j] = a;
        dot += attn[row+j] * a;
        for (let d = 0; d < dh; d++)
          dv[(b*S+j)*D + co + d] += attn[row+j] * dOut[(b*S+i)*D + co + d];
      }
      for (let j = 0; j < S; j++) {
        if (causal && j > i) continue;
        const dScore = attn[row+j] * (dAttn[j] - dot) * scale;
        for (let d = 0; d < dh; d++) {
          dq[(b*S+i)*D + co + d] += dScore * k[(b*S+j)*D + co + d];
          dk[(b*S+j)*D + co + d] += dScore * q[(b*S+i)*D + co + d];
        }
      }
    }
  }
  return {dq, dk, dv};
}

// embed_dim must split evenly across heads. Returns an explaining message, or
// null when valid. Pulled out as a pure function so it can be tested and so the
// message stays identical between the layer and the shape predictor.
function attnDimError(D, H) {
  if (H < 1) return `num_heads must be at least 1 (got ${H})`;
  if (D % H !== 0)
    return `embed_dim ${D} is not divisible by num_heads ${H}. Each head needs an equal slice, so pick a head count that divides ${D} (for example ${attnHeadSuggest(D)}).`;
  return null;
}

// ViT patching: cut a (C,H,W) image into (H/P)*(W/P) square patches and flatten
// each into one C*P*P vector, so a picture becomes a sequence of tokens.
// Returns a gather index: out[s*D + d] = img[ patchIndex[s*D + d] ].
function patchIndex(C, H, W, P) {
  const gh = H/P, gw = W/P, S = gh*gw, D = C*P*P;
  const idx = new Int32Array(S*D);
  for (let ph = 0; ph < gh; ph++)
    for (let pw = 0; pw < gw; pw++) {
      const s = ph*gw + pw;
      let d = 0;
      for (let c = 0; c < C; c++)
        for (let y = 0; y < P; y++)
          for (let x = 0; x < P; x++)
            idx[s*D + d++] = (c*H + ph*P + y)*W + pw*P + x;
    }
  return idx;
}

// Fixed sinusoidal position table (Vaswani et al. 2017). Even dims use sin,
// odd dims cos, with geometrically increasing wavelengths so each position
// gets a unique signature the model can learn to read.
function sinusoidTable(S, D) {
  const t = new Float32Array(S*D);
  for (let pos = 0; pos < S; pos++)
    for (let i = 0; i < D; i++) {
      const pair = Math.floor(i/2);
      const w = pos / Math.pow(10000, (2*pair)/D);
      t[pos*D+i] = (i % 2 === 0) ? Math.sin(w) : Math.cos(w);
    }
  return t;
}

function attnHeadSuggest(D) {
  const ok = [];
  for (let h = 1; h <= 8 && h <= D; h++) if (D % h === 0) ok.push(h);
  return ok.join(', ');
}

