// ══════════════════════════════════════════════
//  PARAMETER DOCS  (Phase 1 — parameter effect tooltips)
//  {what, increase, decrease, formula?, range?}
// ══════════════════════════════════════════════
const PARAM_DOCS = {
  Linear: {
    in_features: { what:'Size of each input vector. Must equal the previous layer\'s output width.',
      increase:'wider input → bigger weight matrix, more capacity & compute.',
      decrease:'narrower input → fewer weights, may bottleneck information.',
      formula:'W : [out_features, in_features]', range:'matched to prev layer' },
    out_features: { what:'Number of output neurons, i.e. the dimensionality this layer projects to.',
      increase:'more neurons → richer representation, more parameters (out×in + out).',
      decrease:'fewer neurons → compression; the final layer\'s out_features = #classes.',
      formula:'params = out·in + out', range:'2 … 1024 typical' },
  },
  Conv2d: {
    in_channels: { what:'Depth of the input feature map. Must match the previous layer\'s channels (3 for RGB).',
      increase:'more input channels → each filter sees more, more params per filter.',
      decrease:'fewer input channels → cheaper, less cross-channel mixing.',
      formula:'fan_in = in_channels·k²', range:'1, 3, or prev out_channels' },
    out_channels: { what:'Number of filters = number of feature maps produced.',
      increase:'more filters → more distinct patterns detected, deeper output.',
      decrease:'fewer filters → smaller model, may miss patterns.',
      formula:'params = out·in·k² + out', range:'8 … 512 typical' },
    kernel_size: { what:'Side length of the square filter, the receptive field per output pixel.',
      increase:'k=5 sees a 5×5 patch: more context, more params (k²), output shrinks faster.',
      decrease:'k=1 mixes channels only, no spatial context.',
      formula:'H_out = ⌊(H+2p−k)/s⌋+1', range:'1, 3, 5, 7' },
    stride: { what:'Step size of the sliding window.',
      increase:'larger stride → window jumps further, output downsampled, less overlap.',
      decrease:'stride=1 → dense overlap, output ~same spatial size.',
      formula:'H_out = ⌊(H+2p−k)/s⌋+1', range:'1 or 2' },
    padding: { what:'Zeros added around the border before convolving.',
      increase:'more padding → larger output, edges seen more; padding=(k−1)/2 keeps size.',
      decrease:'no padding → output shrinks by k−1, border pixels under-sampled.',
      formula:'H_out = ⌊(H+2p−k)/s⌋+1', range:'0 … (k−1)/2' },
  },
  MaxPool2d: {
    kernel_size: { what:'Side of the pooling window; each region is reduced to its single max.',
      increase:'bigger window → more aggressive downsampling, more detail lost.',
      decrease:'k=2 → standard 2× shrink.',
      formula:'H_out = ⌊(H−k)/s⌋+1', range:'2 or 3' },
    stride: { what:'Step between pooling windows. Defaults to kernel_size in PyTorch.',
      increase:'larger stride → smaller output, windows don\'t overlap.',
      decrease:'stride<k → overlapping pooling.',
      formula:'H_out = ⌊(H−k)/s⌋+1', range:'= kernel_size usually' },
  },
  AvgPool2d: {
    kernel_size: { what:'Side of the averaging window.',
      increase:'bigger window → smoother, coarser output.',
      decrease:'k=2 → standard 2× shrink.',
      formula:'H_out = ⌊(H−k)/s⌋+1', range:'2 or 3' },
    stride: { what:'Step between windows. Defaults to kernel_size.',
      increase:'larger stride → smaller, non-overlapping output.',
      decrease:'stride<k → overlapping averages.',
      formula:'H_out = ⌊(H−k)/s⌋+1', range:'= kernel_size usually' },
  },
  BatchNorm1d: {
    num_features: { what:'Number of features (channels) to normalize, one μ/σ pair each.',
      increase:'must equal the incoming feature width.',
      decrease:'mismatched value will error.',
      formula:'γ, β : [num_features]', range:'= prev out_features' },
    eps: { what:'Small constant added to variance for numerical stability.',
      increase:'larger eps → more stable but less precise normalization.',
      decrease:'too small → risk of divide-by-near-zero on degenerate features.',
      formula:'x̂ = (x−μ)/√(σ²+ε)', range:'1e-5 (default)' },
    momentum: { what:'EMA coefficient for the running stats used at inference.',
      increase:'higher → running stats adapt faster, less stable.',
      decrease:'lower → running stats change slowly, smoother but laggy.',
      formula:'run = (1−m)·run + m·batch', range:'0.1 (default)' },
  },
  InstanceNorm2d: {
    num_features: { what:'Number of channels to normalize, one μ/σ pair per sample per channel.',
      increase:'must equal the incoming channel count.',
      decrease:'mismatched value will error.',
      formula:'γ, β : [num_features]', range:'= prev out_channels' },
    eps: { what:'Small constant added to variance for numerical stability.',
      increase:'larger eps → more stable but less precise normalization.',
      decrease:'too small → risk of divide-by-near-zero on flat channels.',
      formula:'x̂ = (x−μ)/√(σ²+ε)', range:'1e-5 (default)' },
  },
  Dropout: {
    p: { what:'Probability of zeroing each neuron during training.',
      increase:'p→0.5+ → stronger regularization, but too high starves gradient flow.',
      decrease:'p→0 → no regularization (identity).',
      formula:'y = x⊙mask / (1−p)', range:'0.1 … 0.5' },
  },
  LeakyReLU: {
    negative_slope: { what:'Gradient multiplier applied to negative inputs.',
      increase:'0.2 → GAN-discriminator standard; 1.0 → fully linear (no nonlinearity).',
      decrease:'0.01 → nearly ReLU; 0 → exactly ReLU (dying-neuron risk).',
      formula:'y = x if x>0 else α·x', range:'0.01 … 0.2' },
  },
  Softmax: {
    dim: { what:'Axis along which probabilities sum to 1.',
      increase:'dim=1 → normalize across classes (the usual choice for [B,C]).',
      decrease:'wrong dim → normalizes the batch axis, almost always a bug.',
      formula:'sᵢ = exp(xᵢ)/Σⱼexp(xⱼ)', range:'1 for [B, C]' },
  },
  SmoothL1Loss: {
    beta: { what:'Threshold where the loss switches from quadratic (L2) to linear (L1).',
      increase:'larger β → more of the error range is treated quadratically, closer to MSE.',
      decrease:'smaller β → switches to L1 sooner, more robust to outliers, closer to L1Loss.',
      formula:'0.5·r²/β if |r|<β else |r|−0.5β', range:'1.0 (default)' },
  },
};

// ══════════════════════════════════════════════
//  NARRATIVES  (Phase 1 — per-layer contextual explanation)
//  narrative(params, stats, ctx) → plain-English string
// ══════════════════════════════════════════════
const _isLoss = t => t && LAYER_DEFS[t] && LAYER_DEFS[t].group === 'Loss';
const NARRATIVES = {
  Linear: (p, s, ctx) => {
    let txt = `This Linear layer projects each ${p.in_features}-dim input to ${p.out_features} dimensions through a learned weight matrix (${s.paramCount} parameters). `;
    if (ctx.isLast || ctx.isLastBeforeLoss)
      txt += `As the final linear layer it's the classification head: these ${p.out_features} outputs are the raw class scores (logits), and their argmax is the network's prediction. `;
    else
      txt += `Every output neuron is a weighted mix of all ${p.in_features} inputs, letting the network recombine features. `;
    txt += `Outputs here span ${s.min.toFixed(2)} to ${s.max.toFixed(2)} (mean ${s.mean.toFixed(2)}). `;
    txt += `Look at the Weight Matrix heatmap below to see the layer itself: each row is one neuron's weights over all ${p.in_features} inputs (red positive, blue negative), and its output cell in the activation map is that row dotted with the input.`;
    return txt;
  },
  ReLU: (p, s, ctx) => {
    const pct = Math.round(s.deadFraction * 100);
    let txt = `ReLU zeroed ${pct}% of activations here, the sparsity this function is known for. Surviving values range 0 to ${s.max.toFixed(2)}. `;
    if (ctx.prevType === 'Conv2d') txt += `Because this follows Conv2d, each zero marks a spatial location where that filter's pattern wasn't present in the input.`;
    else if (ctx.prevType === 'Linear') txt += `Following a Linear layer, every dead unit had a negative pre-activation for the whole batch. That's normal, but watch it if the fraction climbs toward 100%.`;
    else txt += `Negatives are clamped to zero; positives pass through unchanged.`;
    return txt;
  },
  LeakyReLU: (p, s, ctx) => {
    const a = p.negative_slope;
    return `LeakyReLU passes negatives through at slope ${a} instead of killing them, so almost nothing here is exactly zero (unlike ReLU). Output ranges ${s.min.toFixed(2)} to ${s.max.toFixed(2)}. That small negative gradient keeps neurons alive and trainable${(+a === 0.2) ? ' (0.2 is the value standard in GAN discriminators)' : ''}.`;
  },
  Sigmoid: (p, s, ctx) => {
    const sat = Math.round(s.inSaturated * 100);
    let txt = `Sigmoid squashed every value into (0, 1), so outputs now range ${s.min.toFixed(3)} to ${s.max.toFixed(3)}. `;
    if (ctx.isLast || ctx.isLastBeforeLoss) txt += `As the last layer each output reads as a probability (e.g. real-vs-fake for a discriminator). `;
    txt += sat > 20
      ? `Note ${sat}% of the inputs sit in the saturated region (|x|>3) where the gradient nearly vanishes, a classic cause of slow learning.`
      : `Only ${sat}% of inputs are saturated, so gradients still flow reasonably here.`;
    return txt;
  },
  Tanh: (p, s, ctx) => {
    const sat = Math.round(s.inSaturated * 100);
    return `Tanh mapped every value into (−1, 1), zero-centered (unlike sigmoid), so outputs range ${s.min.toFixed(3)} to ${s.max.toFixed(3)}. Its peak gradient is 1 at x=0, but ${sat}% of inputs are in the saturated tails (|x|>3) where the gradient collapses toward zero.`;
  },
  Softmax: (p, s, ctx) => {
    const C = s.shapeAfter[s.shapeAfter.length - 1];
    let txt = `Softmax turned each row of ${C} raw scores into a probability distribution: all positive and summing to 1 (the largest here is ${s.max.toFixed(3)}). The exponential exaggerates the gap between the top score and the rest. `;
    if (_isLoss(ctx.nextType)) txt += `⚠ A loss layer follows. If it's CrossEntropyLoss, delete this Softmax: that loss applies softmax internally and stacking the two is a bug.`;
    else txt += `This is usually the final step before reading off a class prediction.`;
    return txt;
  },
  Flatten: (p, s, ctx) => {
    const inS = s.shapeBefore, outN = s.shapeAfter[1];
    if (inS.length === 4)
      return `You just converted spatial feature maps [${inS.slice(1).join('×')}] into a ${outN}-dim vector. The spatial structure is gone, so every downstream layer now treats those ${outN} positions as independent features. This is the bridge from the convolutional stack to the fully-connected classifier head.`;
    return `Flatten collapsed all non-batch dimensions into a single ${outN}-dim vector per example. The values are unchanged; only the shape is.`;
  },
  BatchNorm1d: (p, s, ctx) =>
    `BatchNorm normalized each of the ${p.num_features} features to roughly zero-mean, unit-variance across the batch: the output mean is ${s.mean.toFixed(3)} and std ${s.std.toFixed(2)}, far tamer than typical raw activations. The learnable γ and β then rescale and shift, so the network can undo the normalization where it helps. This stabilizes and speeds up training.`,
  InstanceNorm2d: (p, s, ctx) =>
    `InstanceNorm normalized each of the ${p.num_features} channels independently within every sample, over its spatial dimensions: output mean is ${s.mean.toFixed(3)} and std ${s.std.toFixed(2)}. Unlike BatchNorm it uses no batch statistics, so the result is unaffected by batch size and identical at train and eval time. The learnable γ and β then rescale and shift. This per-sample normalization is the workhorse of style-transfer and many GAN generators.`,
  Dropout: (p, s, ctx) => {
    const pct = Math.round(s.deadFraction * 100);
    return `Dropout randomly zeroed about ${pct}% of activations this pass (target rate p=${p.p}); the survivors are scaled by 1/(1−${p.p}) so the expected total stays the same. This stops the network leaning on any single neuron, acting as regularization. ⚠ It only fires in training mode; at eval time Dropout is a no-op.`;
  },
  Conv2d: (p, s, ctx) => {
    const o = s.shapeAfter, i = s.shapeBefore;
    let txt = `This Conv2d slides ${p.out_channels} learned ${p.kernel_size}×${p.kernel_size} filters across the input, producing ${p.out_channels} feature maps of ${o[2]}×${o[3]} (was ${i[2]}×${i[3]}). `;
    if (+p.out_channels > +p.in_channels) txt += `Channels expanded ${p.in_channels}→${p.out_channels}: the layer trades spatial resolution for a richer bank of feature detectors. `;
    txt += `Each output pixel sees a ${p.kernel_size}×${p.kernel_size} patch of its input, its receptive field. ${s.paramCount} learnable parameters.`;
    return txt;
  },
  MaxPool2d: (p, s, ctx) => {
    const o = s.shapeAfter, i = s.shapeBefore;
    return `MaxPool shrank the spatial size from ${i[2]}×${i[3]} to ${o[2]}×${o[3]}, keeping only the strongest activation in each ${p.kernel_size}×${p.kernel_size} window. The network now sees a coarser view, but the features become more translation-invariant: small input shifts no longer change the output. No learnable parameters.`;
  },
  AvgPool2d: (p, s, ctx) => {
    const o = s.shapeAfter, i = s.shapeBefore;
    return `AvgPool shrank the spatial size from ${i[2]}×${i[3]} to ${o[2]}×${o[3]} by averaging each ${p.kernel_size}×${p.kernel_size} window. Unlike MaxPool it blends every value instead of picking the max, giving smoother feature maps and gradients that reach every input position. No learnable parameters.`;
  },
  CrossEntropyLoss: (p, s, ctx) =>
    `Cross-entropy collapses the logits into a single scalar loss (here ${s.lossVal !== undefined ? s.lossVal.toFixed(4) : 'n/a'}) measuring how far the predicted class probabilities are from the targets. It applies softmax internally, so its input must be raw logits. Backprop starts here: ∂L/∂logit = softmax(logit) − one_hot(target), the clean gradient that drives all learning upstream.`,
  MSELoss: (p, s, ctx) =>
    `Mean-squared-error averages the squared difference between prediction and target into one scalar (here ${s.lossVal !== undefined ? s.lossVal.toFixed(4) : 'n/a'}). It's the standard regression loss; errors are penalized quadratically, so outliers dominate. The gradient 2(ŷ−y)/N flows back from here to begin backprop.`,
  L1Loss: (p, s, ctx) =>
    `L1 loss averages the absolute differences into one scalar (here ${s.lossVal !== undefined ? s.lossVal.toFixed(4) : 'n/a'}). Because the penalty is linear, large errors weigh less than they would under MSE, which is handy when the data has outliers. Its gradient is just sign(ŷ−y)/N: constant magnitude, so it pushes steadily but can dither near the optimum.`,
  SmoothL1Loss: (p, s, ctx) =>
    `Smooth-L1 (Huber) loss blends two regimes into a scalar (here ${s.lossVal !== undefined ? s.lossVal.toFixed(4) : 'n/a'}): for residuals smaller than β=${p.beta} it behaves like MSE (smooth, quadratic), and for larger ones it switches to L1 (linear, outlier-robust). That gives MSE's gentle gradients near zero without letting a few big errors dominate, which is why it's the standard regression loss in object detectors and RL.`,
  BCELoss: (p, s, ctx) =>
    `Binary cross-entropy scores each output as a probability against a 0/1 target, averaging to ${s.lossVal !== undefined ? s.lossVal.toFixed(4) : 'n/a'}. ⚠ Its input must already be probabilities in (0,1), so a Sigmoid belongs right before it. The gradient (ŷ−y)/(ŷ(1−ŷ))/N blows up as ŷ approaches 0 or 1, which is exactly why BCEWithLogitsLoss (the fused, stable version) is usually preferred.`,
  BCEWithLogitsLoss: (p, s, ctx) =>
    `BCE-with-logits folds a sigmoid and binary cross-entropy into one numerically stable scalar (here ${s.lossVal !== undefined ? s.lossVal.toFixed(4) : 'n/a'}). It takes raw logits directly, with no Sigmoid before it. Backprop starts here with the clean gradient σ(x)−y, the binary twin of CrossEntropy's softmax−one_hot. This is the go-to loss for binary and multi-label classification and GAN discriminators.`,
  NLLLoss: (p, s, ctx) =>
    `Negative log-likelihood picks out the log-probability of the true class and averages its negative into a scalar (here ${s.lossVal !== undefined ? s.lossVal.toFixed(4) : 'n/a'}). ⚠ It expects log-probabilities, so a LogSoftmax must come first. LogSoftmax + NLLLoss together are exactly CrossEntropyLoss. The gradient is sparse: only the target class's entry gets −1/B.`,
  KLDivLoss: (p, s, ctx) =>
    `KL-divergence measures how far the predicted distribution sits from a target distribution, here ${s.lossVal !== undefined ? s.lossVal.toFixed(4) : 'n/a'} (demo target: uniform). ⚠ Its input must be log-probabilities (log_softmax) and the target a proper distribution summing to 1. It's the loss behind knowledge distillation and variational methods, where you match whole distributions rather than a single hard label.`,
};

// Attach paramDocs + narrative onto each layer def (keeps the per-def v2 contract).
Object.keys(LAYER_DEFS).forEach(type => {
  if (PARAM_DOCS[type]) LAYER_DEFS[type].paramDocs = PARAM_DOCS[type];
  if (NARRATIVES[type]) LAYER_DEFS[type].narrative = NARRATIVES[type];
});

