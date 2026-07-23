// ══════════════════════════════════════════════
//  CONCEPTS  (static, teaching-level "what IS this layer")
//  Unlike NARRATIVES (post-run, stats-driven), these answer the up-front
//  questions: what is it, what does it do, what should I expect to see, and
//  what do I change? Used by the layer-walkthrough lightbox.
// ══════════════════════════════════════════════
const CONCEPTS = {
  input: {
    is: 'The raw tensor fed into the network, here shaped [batch × channels × height × width].',
    does: 'Nothing is learned yet. These are just the input numbers (image pixels or random values) that the first layer will read.',
    expect: 'You should recognize the source image. Color channels (R/G/B) are stacked into separate planes, and the network sees numbers, not a picture.',
  },
  Conv2d: {
    is: 'A convolution layer: a bank of small learnable filters that slide across the image.',
    does: 'Each filter looks at a kₕ×kᵥᵥ patch at every position and reports how strongly its pattern (an edge, blob, or texture) is present, producing one feature map per filter.',
    expect: 'Several feature maps, each lighting up for a different pattern (bright = the filter found its pattern there). Early convs catch edges and colors; deeper ones catch shapes.',
    knobs: 'out_channels = how many filters (more = richer but heavier) · kernel_size = patch size · stride / padding = output resolution.',
  },
  ReLU: {
    is: 'The most common activation: a simple nonlinearity, max(0, x).',
    does: 'Keeps positive values unchanged and sets every negative value to exactly 0. No learnable parameters.',
    expect: 'The input with all "cold" (negative) regions flattened to zero (blue). Roughly half the values becoming 0 is normal and intended; that sparsity is the point.',
    knobs: 'None. If almost everything dies at 0, that\'s a red flag: try LeakyReLU or smaller weights.',
  },
  LeakyReLU: {
    is: 'A ReLU variant that doesn\'t fully kill negatives.',
    does: 'Positives pass through; negatives are multiplied by a small slope α instead of being zeroed.',
    expect: 'Like ReLU, but the "dead" regions keep a faint signal rather than going flat, so almost nothing is exactly 0.',
    knobs: 'negative_slope α: 0.01 ≈ ReLU; 0.2 is the GAN-discriminator standard; 1.0 is fully linear.',
  },
  Sigmoid: {
    is: 'A squashing activation that maps any number into the range (0, 1).',
    does: 'Large positives → near 1, large negatives → near 0, and 0 → 0.5. Often the final layer for a yes/no probability.',
    expect: 'Everything compressed into 0–1. Very large or small inputs saturate (flatten out), where gradients nearly vanish and learning stalls.',
    knobs: 'None.',
  },
  Tanh: {
    is: 'A squashing activation that maps into (−1, 1), centered on zero.',
    does: 'Like sigmoid but zero-centered; common at the output of GAN generators.',
    expect: 'Values land in −1…1. Like sigmoid it saturates in the tails, where the gradient collapses.',
    knobs: 'None.',
  },
  Softmax: {
    is: 'Turns a vector of raw scores into a probability distribution.',
    does: 'Exponentiates each score and normalizes so all outputs are positive and sum to 1.',
    expect: 'A strip where one cell is bright (the confident class) and the rest are dim. Usually the last step before reading off a prediction.',
    knobs: 'dim = which axis sums to 1 (use 1 for a [batch, classes] tensor).',
  },
  Flatten: {
    is: 'A reshape, not a computation.',
    does: 'Unrolls the [channels × height × width] stack of feature maps into one long 1-D vector so a Linear layer can read it. The values are unchanged; only the shape.',
    expect: 'A single long strip. The 2-D spatial layout is gone; every downstream layer now treats each position as an independent feature.',
    knobs: 'None.',
  },
  Linear: {
    is: 'A fully-connected (dense) layer: the classic "neural network" layer.',
    does: 'Multiplies the input vector by a learned weight matrix and adds a bias, so every output neuron is a weighted sum of all inputs. This is where most of the parameters and learning live.',
    expect: 'A strip of N output values. As the final layer these are the class scores (logits) and the biggest one is the prediction. Open the side panel to see the weight matrix, the layer itself, drawn as an image.',
    knobs: 'out_features = number of output neurons (= number of classes at the end of a classifier).',
  },
  MaxPool2d: {
    is: 'A downsampling layer.',
    does: 'Slides a window over each feature map and keeps only the largest value in each window, shrinking height and width (often by half). No parameters.',
    expect: 'The same feature maps but smaller and blockier. Strong activations survive, and the network gains some tolerance to small input shifts.',
    knobs: 'kernel_size / stride = how aggressively you shrink.',
  },
  AvgPool2d: {
    is: 'A downsampling layer that averages.',
    does: 'Like MaxPool, but averages each window instead of taking the max, giving smoother maps and gradients that reach every position.',
    expect: 'Smaller, blurrier feature maps.',
    knobs: 'kernel_size / stride.',
  },
  BatchNorm1d: {
    is: 'A normalization layer that stabilizes and speeds up training.',
    does: 'Rescales each feature to roughly zero-mean, unit-variance across the batch, then applies a learnable scale γ and shift β so the network can undo it where useful.',
    expect: 'Outputs that are tamer and more centered than the raw activations. Since the strip is normalized to its own range, a freshly-initialized BN can look fairly uniform.',
    knobs: 'num_features must match the incoming feature count.',
  },
  InstanceNorm2d: {
    is: 'A normalization layer that normalizes each sample independently.',
    does: 'Rescales each channel to zero-mean, unit-variance within each sample (over the spatial H×W dims), then applies a learnable scale γ and shift β. It keeps no running statistics, so it behaves the same in training and eval.',
    expect: 'Per-sample normalized feature maps, tamer than the raw conv output and unaffected by batch size. Common in style-transfer and GAN generators.',
    knobs: 'num_features must match the incoming channel count.',
  },
  Dropout: {
    is: 'A regularizer used only during training.',
    does: 'Randomly zeros a fraction p of activations each pass (survivors are scaled up to compensate), so the network can\'t lean on any single neuron. At eval time it does nothing.',
    expect: 'A strip like the input but with about p of the cells knocked to 0 at random.',
    knobs: 'p = drop probability (0.1–0.5 is typical).',
  },
  CrossEntropyLoss: {
    is: 'The standard classification loss, and the training target.',
    does: 'Compares predicted class probabilities to the true label and collapses everything to one scalar. It applies softmax internally, so feed it raw logits. Backprop starts here.',
    expect: 'A single number: lower means better predictions. There is nothing spatial to display.',
    knobs: 'None (it consumes the logits plus the target labels).',
  },
  MSELoss: {
    is: 'The standard regression loss.',
    does: 'Averages the squared difference between prediction and target into one scalar; because errors are squared, outliers dominate.',
    expect: 'A single number: lower means closer to the target.',
    knobs: 'None.',
  },
  L1Loss: {
    is: 'A regression loss: mean absolute error.',
    does: 'Averages the absolute differences between prediction and target. The linear penalty makes it far less sensitive to outliers than MSE.',
    expect: 'A single number: lower is better. Its gradient is constant in magnitude (only the sign changes).',
    knobs: 'None.',
  },
  SmoothL1Loss: {
    is: 'The Huber loss: a hybrid of MSE and L1.',
    does: 'Behaves like MSE for small residuals (smooth gradients) and like L1 for large ones (robust to outliers). β sets where it switches.',
    expect: 'A single number. The standard regression loss in object detectors and reinforcement learning.',
    knobs: 'beta: the residual size at which the quadratic region turns linear.',
  },
  BCELoss: {
    is: 'Binary cross-entropy: the loss for two-class / multi-label problems.',
    does: 'Scores each output probability against a 0/1 target. ⚠ Its input must already be a probability, so put a Sigmoid before it.',
    expect: 'A single number: lower means the predicted probabilities match the labels.',
    knobs: 'None (consumes probabilities plus targets).',
  },
  BCEWithLogitsLoss: {
    is: 'Binary cross-entropy fused with a sigmoid: the stable version of BCELoss.',
    does: 'Takes raw logits and applies sigmoid + BCE in one numerically safe step. Never put a Sigmoid before it.',
    expect: 'A single number. The go-to loss for binary / multi-label classification and GAN discriminators.',
    knobs: 'None (consumes logits plus targets).',
  },
  NLLLoss: {
    is: 'Negative log-likelihood: the classification loss that pairs with LogSoftmax.',
    does: 'Picks out the log-probability of the true class and averages its negative. ⚠ Expects log-probabilities; LogSoftmax + NLLLoss = CrossEntropyLoss.',
    expect: 'A single number: lower means more probability mass on the correct class.',
    knobs: 'None (consumes log-probs plus target indices).',
  },
  KLDivLoss: {
    is: 'KL divergence: a loss that compares whole distributions.',
    does: 'Measures how far the predicted distribution sits from a target distribution. ⚠ Input must be log-probabilities; target is a distribution.',
    expect: 'A single number: zero when the distributions match. Used in distillation and variational methods.',
    knobs: 'None (reduction "batchmean" matches the math).',
  },
  LayerNorm: {
    is: 'Normalization along the feature axis: each token is rescaled using only its own numbers.',
    does: 'For every row it subtracts that row\'s mean and divides by its own standard deviation, then applies a learned scale γ and shift β.',
    expect: 'Every row centered near 0 with a spread near 1, whatever the row looked like before. The batch size never changes the result, which is exactly why transformers use this instead of BatchNorm.',
    knobs: 'normalized_shape = the feature width being normalized (must match the last dim) · eps guards against dividing by zero.',
  },
  ScaledDotProductAttention: {
    is: 'The core of a transformer: a layer that lets every token look at every other token and pull in what it needs.',
    does: 'Each token builds three vectors from itself: a query (what am I looking for), a key (what do I offer), and a value (what I pass on if chosen). Every query is dotted with every key to score how well they match, the scores are divided by √dₕ and pushed through a softmax so each row becomes weights that sum to 1, and the output for a token is those weights times everyone\'s values. Several heads do all of this independently and side by side, then get concatenated and mixed by one more projection.',
    expect: 'An S×S attention matrix per head, each row summing to 1. Heads usually specialize: one tracks the neighbouring word, another tracks longer-range structure. Open MAPS to compare them.',
    knobs: 'embed_dim = the token width · num_heads = how many independent attention patterns (each gets embed_dim/num_heads dims) · causal hides future tokens.',
  },
  Embedding: {
    is: 'A lookup table that turns an integer token id into a learned vector.',
    does: 'Row id of a [vocab × dim] weight matrix is copied out. There is no arithmetic at all: it is indexing.',
    expect: 'The same word always gives the same vector, so repeated tokens produce identical rows until a PositionalEncoding tells them apart. Backprop stops here, because there is no gradient through an integer index.',
    knobs: 'num_embeddings = vocabulary size (ids must be 0..N-1) · embedding_dim = how wide each token vector is.',
  },
  PositionalEncoding: {
    is: 'A fixed pattern of sines and cosines added on top of the token vectors.',
    does: 'Adds one value per position and per dimension, using wavelengths that grow geometrically, so every position gets its own signature. Nothing is learned.',
    expect: 'The shape is unchanged, but two identical tokens at different positions are now different vectors. Attention on its own is order-blind, so this is what makes word order mean anything.',
    knobs: 'embed_dim must match the token width · max_len bounds how long a sequence can be.',
  },
  Patchify: {
    is: 'The bridge from a picture to a sequence: it cuts the image into square patches.',
    does: 'Slices a [N,C,H,W] image into (H/P)·(W/P) non-overlapping P×P patches and flattens each one into a single C·P² vector, giving a [N, patches, features] tensor.',
    expect: 'A 3-D token tensor, the exact shape attention wants. No learnable weights: it is pure rearrangement, and it is what lets the same attention layer read an image and a sentence.',
    knobs: 'patch_size must divide both H and W. Bigger patches mean fewer, coarser tokens.',
  },
};

// ══════════════════════════════════════════════
//  STATS + CONTEXT  (computed per layer after forward pass)
// ══════════════════════════════════════════════
function countParams(layer) {
  const w = layer.weights || {};
  let n = 0;
  if (w.W) n += w.W.length;
  if (w.b) n += w.b.length;
  if (w.gamma) n += w.gamma.length;
  if (w.beta) n += w.beta.length;
  return n;
}

function computeStats(t, layer) {
  const out = t.xOut, n = out.length;
  let mean = 0, min = Infinity, max = -Infinity, dead = 0;
  for (let i = 0; i < n; i++) {
    const v = out[i];
    mean += v;
    if (v < min) min = v;
    if (v > max) max = v;
    if (v === 0) dead++;
  }
  mean /= n;
  let varr = 0;
  for (let i = 0; i < n; i++) { const d = out[i] - mean; varr += d * d; }
  const std = Math.sqrt(varr / n);
  let inSat = 0;
  if (t.xIn && t.xIn.length) {
    for (let i = 0; i < t.xIn.length; i++) if (Math.abs(t.xIn[i]) > 3) inSat++;
    inSat /= t.xIn.length;
  }
  return {
    mean, std, min, max,
    deadFraction: dead / n,
    inSaturated: inSat,
    paramCount: countParams(layer),
    shapeBefore: t.inShape || [],
    shapeAfter: t.outShape || [],
    lossVal: t.lossVal,
    attn: attnStats(t, layer),
  };
}

// Live attention statistics the narrative reads: how peaked the sharpest row is,
// whether any head has flattened out to near-uniform (a head doing no work), and
// how much weight actually leaves the diagonal (tokens looking at each other at
// all, rather than just at themselves). Null for every non-attention layer.
function attnStats(t, layer) {
  const w = layer && layer.weights;
  if (!w || !w._attn || layer.type !== 'ScaledDotProductAttention') return null;
  const H = parseInt(layer.params.num_heads), S = t.inShape[1];
  if (!H || !S) return null;
  const uniform = 1 / S;
  let peak = -Infinity, peakTok = 0, peakHead = 0;   // largest single weight
  let offDiag = 0, flatHeads = 0;
  for (let h = 0; h < H; h++) {
    let maxDev = 0;                                   // how far this head strays from uniform
    for (let i = 0; i < S; i++) {
      for (let j = 0; j < S; j++) {
        const v = w._attn[(h * S + i) * S + j];
        if (v > peak) { peak = v; peakTok = i; peakHead = h; }
        if (i !== j && v > offDiag) offDiag = v;
        const dev = Math.abs(v - uniform);
        if (dev > maxDev) maxDev = dev;
      }
    }
    if (maxDev < 0.5 * uniform) flatHeads++;          // never deviates much from 1/S
  }
  return { heads: H, tokens: S, peak, peakTok, peakHead, offDiag, flatHeads, uniform };
}

function buildCtx(idx) { return buildCtxFor(network, idx); }
function buildCtxFor(net, idx) {
  const total = net.length;
  const prev = idx > 0 ? net[idx - 1].type : null;
  const next = idx < total - 1 ? net[idx + 1].type : null;
  return {
    layerIdx: idx, totalLayers: total,
    prevType: prev, nextType: next,
    isFirst: idx === 0, isLast: idx === total - 1,
    isLastBeforeLoss: _isLoss(next),
  };
}

// Warning badge text for a node (dead ReLU / saturated sigmoid·tanh / degenerate BN), or null.
function nodeWarning(layer, t) {
  if (!t) return null;
  const type = layer.type, out = t.xOut, n = out.length;
  if (type === 'ReLU' || type === 'LeakyReLU') {
    let dead = 0;
    for (let i = 0; i < n; i++) if (out[i] === 0) dead++;
    const f = dead / n;
    if (f > 0.5) return `⚠ ${Math.round(f * 100)}% dead`;
  } else if (type === 'Sigmoid' || type === 'Tanh') {
    if (t.xIn && t.xIn.length) {
      let sat = 0;
      for (let i = 0; i < t.xIn.length; i++) if (Math.abs(t.xIn[i]) > 3) sat++;
      const f = sat / t.xIn.length;
      if (f > 0.25) return `⚠ ${Math.round(f * 100)}% sat`;
    }
  } else if (type === 'BatchNorm1d' || type === 'InstanceNorm2d') {
    const w = layer.weights;
    if (w && w._sig2) {
      for (let j = 0; j < w._sig2.length; j++) if (w._sig2[j] < 1e-6) return `⚠ var≈0`;
    }
  }
  return null;
}

