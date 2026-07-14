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

