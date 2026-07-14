// ══════════════════════════════════════════════
//  TRAIN DATA ENGINE
//  Procedurally synthesizes a fixed, real, learnable task matched to the
//  network's input shape + output dim + loss type. Pure & seeded so training
//  fits an honest target (not the model's own argmax) and the tests can
//  reproduce it. No Math.random — mulberry32 keeps it deterministic.
// ══════════════════════════════════════════════

// Tiny seeded PRNG (mulberry32) — returns a function yielding floats in [0,1).
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Box-Muller normal from a uniform generator.
function _gauss(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const _LOSS_KIND = {
  CrossEntropyLoss: 'cls', NLLLoss: 'cls', BCELoss: 'cls', BCEWithLogitsLoss: 'cls',
  MSELoss: 'reg', L1Loss: 'reg', SmoothL1Loss: 'reg',
  KLDivLoss: 'dist',
};

// Build a fixed dataset. inShape is the full [B, ...sampleShape] input shape.
// A recognizable per-class icon on an H×W grid → intensity 0/1. Gives the synthetic
// image dataset distinct, legible shapes (disc, ring, plus, X, square, triangle, bars)
// instead of abstract stripes, so a probed sample actually looks like something.
function classPattern(cls, x, y, H, W) {
  const nx = (x + 0.5) / W - 0.5, ny = (y + 0.5) / H - 0.5;
  const r = Math.sqrt(nx * nx + ny * ny);
  switch (((cls % 8) + 8) % 8) {
    case 0: return r < 0.30 ? 1 : 0;                                                   // filled disc
    case 1: return Math.abs(r - 0.30) < 0.10 ? 1 : 0;                                  // ring
    case 2: return ((Math.abs(nx) < 0.12 && Math.abs(ny) < 0.40) ||
                    (Math.abs(ny) < 0.12 && Math.abs(nx) < 0.40)) ? 1 : 0;             // plus
    case 3: return (Math.abs(Math.abs(nx) - Math.abs(ny)) < 0.11 && r < 0.52) ? 1 : 0; // X
    case 4: { const m = Math.max(Math.abs(nx), Math.abs(ny)); return (m > 0.26 && m < 0.40) ? 1 : 0; } // square frame
    case 5: return (ny > -0.34 && ny < 0.34 && Math.abs(nx) < (ny + 0.34) * 0.75) ? 1 : 0; // triangle (point up)
    case 6: return Math.abs(ny) < 0.14 ? 1 : 0;                                        // horizontal bar
    default: return Math.abs(nx) < 0.14 ? 1 : 0;                                       // vertical bar
  }
}
// outSizeArg = how many numbers the network emits per sample. A regression target
// must match the prediction element-for-element, so it is sized by THAT, not by the
// input's element count (they only coincide when in-size === out-size). Omit it and
// the target falls back to the input's width.
function makeDataset(inShape, outDim, lossType, seed, nSamplesArg, outSizeArg) {
  const rng = mulberry32(seed);
  const sampleShape = inShape.slice(1);
  const sampleSize = sampleShape.reduce((a, b) => a * b, 1);
  const nSamples = Math.max(2, nSamplesArg || 64);
  const kind = _LOSS_KIND[lossType] || 'reg';
  const isImage = sampleShape.length === 3;
  const X = new Float32Array(nSamples * sampleSize);

  if (kind === 'cls') {
    const classes = Math.max(2, outDim);
    const Y = new Int32Array(nSamples);
    if (isImage) {
      // One recognizable icon per class (disc, ring, plus, …) + light noise.
      const [C, H, W] = sampleShape;
      for (let s = 0; s < nSamples; s++) {
        const cls = s % classes; Y[s] = cls;
        for (let c = 0; c < C; c++)
          for (let y = 0; y < H; y++)
            for (let x = 0; x < W; x++)
              X[s * sampleSize + (c * H + y) * W + x] = classPattern(cls, x, y, H, W) + 0.12 * _gauss(rng);
      }
    } else {
      // K Gaussian blobs in R^d with separated centers.
      const d = sampleSize;
      const centers = [];
      for (let k = 0; k < classes; k++) {
        const ctr = new Float32Array(d);
        for (let j = 0; j < d; j++) ctr[j] = 3 * (rng() * 2 - 1);
        centers.push(ctr);
      }
      for (let s = 0; s < nSamples; s++) {
        const cls = s % classes; Y[s] = cls;
        for (let j = 0; j < d; j++) X[s * d + j] = centers[cls][j] + 0.6 * _gauss(rng);
      }
    }
    return { X, Y, meta: {
      kind, sampleShape, sampleSize, nSamples, classes, seed, targetSize: 1,
      name: isImage ? `${classes} shape classes` : `${classes} Gaussian blobs`,
      desc: isImage
        ? `${nSamples} tiny ${sampleShape.join('×')} images, each a recognizable shape (disc, ring, plus, X, …) for one of ${classes} classes.`
        : `${nSamples} points in ℝ^${sampleSize}, ${classes} separated clusters.`,
    } };
  }

  if (kind === 'dist') {
    // Per-sample fixed target distribution over outDim classes.
    const C = Math.max(2, outDim);
    const Y = new Float32Array(nSamples * C);
    for (let s = 0; s < nSamples; s++) {
      for (let j = 0; j < sampleSize; j++) X[s * sampleSize + j] = _gauss(rng);
      let sum = 0;
      for (let j = 0; j < C; j++) { const v = rng() + 0.05; Y[s * C + j] = v; sum += v; }
      for (let j = 0; j < C; j++) Y[s * C + j] /= sum;
    }
    return { X, Y, meta: {
      kind, sampleShape, sampleSize, nSamples, classes: C, seed, targetSize: C,
      name: `target distributions`,
      desc: `${nSamples} samples, each with a fixed target probability distribution over ${C} classes.`,
    } };
  }

  // regression: Yⱼ = Aⱼ·xⱼ + bⱼ (fixed seeded map), one target per PREDICTED element.
  // T is the network's output width; when it differs from the input width the map
  // wraps around the input (j % sampleSize) so every output unit still gets a
  // deterministic linear function of the input to chase.
  const T = Math.max(1, outSizeArg || sampleSize);
  const Y = new Float32Array(nSamples * T);
  // Draw the inputs BEFORE the target map, so the sample cloud depends only on
  // (seed, input shape, nSamples). Re-widening the network's output then re-rolls the
  // targets it has to chase without moving the data out from under the user.
  for (let s = 0; s < nSamples; s++)
    for (let j = 0; j < sampleSize; j++) X[s * sampleSize + j] = _gauss(rng);
  const A = new Float32Array(T), b = new Float32Array(T);
  for (let j = 0; j < T; j++) { A[j] = rng() * 2 - 1; b[j] = rng() * 0.5; }
  for (let s = 0; s < nSamples; s++)
    for (let j = 0; j < T; j++) {
      const xv = X[s * sampleSize + (j % sampleSize)];
      Y[s * T + j] = A[j] * xv + b[j];
    }
  return { X, Y, meta: {
    kind: 'reg', sampleShape, sampleSize, nSamples, classes: 0, seed, targetSize: T,
    name: `linear regression`,
    desc: `${nSamples} samples; each of the ${T} target value${T === 1 ? '' : 's'} is a fixed linear function of the input.`,
  } };
}

// Top-1 accuracy for a classification batch; null when not applicable (C<2).
function batchAccuracy(pred, labels, B, C) {
  if (C < 2) return null;
  let correct = 0;
  for (let i = 0; i < B; i++) {
    let mx = -Infinity, mi = 0;
    for (let j = 0; j < C; j++) if (pred[i * C + j] > mx) { mx = pred[i * C + j]; mi = j; }
    if (mi === labels[i]) correct++;
  }
  return correct / B;
}

