// ══════════════════════════════════════════════
//  PRESETS
// ══════════════════════════════════════════════
function loadPreset(name) {
  if (compareMode) exitCompare();
  _suppressLog=true;
  clearNetwork();
  const add=(type,overrides={})=>{
    addLayer(type);
    Object.assign(network[network.length-1].params, overrides);
    const def=LAYER_DEFS[type];
    network[network.length-1].weights=def.makeWeights(network[network.length-1].params);
  };

  if (name==='linear') {
    setInputMode('random');
    document.getElementById('inputShape').value='4, 8';
    add('Linear',{in_features:8, out_features:4});
    add('Softmax',{dim:1});
  } else if (name==='mlp') {
    setInputMode('random');
    document.getElementById('inputShape').value='4, 8';
    add('Linear',{in_features:8, out_features:16});
    add('ReLU');
    add('Linear',{in_features:16, out_features:8});
    add('ReLU');
    add('Linear',{in_features:8, out_features:4});
    add('Softmax',{dim:1});
  } else if (name==='autoencoder') {
    setInputMode('random');
    document.getElementById('inputShape').value='4, 16';
    add('Linear',{in_features:16, out_features:8}); add('ReLU');
    add('Linear',{in_features:8, out_features:4});  add('ReLU');   // bottleneck / code
    add('Linear',{in_features:4, out_features:8});  add('ReLU');
    add('Linear',{in_features:8, out_features:16});                // reconstruction
    add('MSELoss');                                                // reconstruct the input → TRAIN shows regression/reconstruction
  } else if (name==='cnn') {
    setInputMode('random');
    document.getElementById('inputShape').value='2, 1, 16, 16';
    add('Conv2d',{in_channels:1, out_channels:4, kernel_size:3, stride:1, padding:0});
    add('ReLU');
    add('MaxPool2d',{kernel_size:2, stride:2});
    add('Flatten');
    add('Linear',{in_features:196, out_features:16});
    add('ReLU');
    add('Linear',{in_features:16, out_features:4});   // 4 class logits
    add('CrossEntropyLoss');                          // complete classifier → TRAIN shows classification
  } else if (name==='deep_cnn') {
    setInputMode('random');
    document.getElementById('inputShape').value='2, 1, 16, 16';
    add('Conv2d',{in_channels:1, out_channels:8, kernel_size:3, stride:1, padding:1});
    add('ReLU');
    add('MaxPool2d',{kernel_size:2, stride:2});
    add('Conv2d',{in_channels:8, out_channels:16, kernel_size:3, stride:1, padding:1});
    add('ReLU');
    add('MaxPool2d',{kernel_size:2, stride:2});
    add('Flatten');
    add('Linear',{in_features:256, out_features:32});
    add('ReLU');
    add('Linear',{in_features:32, out_features:10});
    add('Softmax',{dim:1});
    add('CrossEntropyLoss');                          // complete 10-way classifier
  } else if (name==='resnet') {
    setInputMode('random');
    document.getElementById('inputShape').value='2, 4, 8, 8';
    // A ResNet basic block: conv → relu → conv, wrapped by an identity shortcut.
    add('Conv2d',{in_channels:4, out_channels:4, kernel_size:3, stride:1, padding:1});
    add('ReLU');
    add('Conv2d',{in_channels:4, out_channels:4, kernel_size:3, stride:1, padding:1});
    add('Add',{skip:3});   // + the block input (3 layers back) → residual
    add('ReLU');
  } else if (name==='gan_d') {
    // DCGAN-style: a discriminator judges pictures, so this one takes them. Two
    // stride-2 convs halve the map each time, then a single logit through a
    // sigmoid = "how real is this?". Conv-first means it also accepts a real
    // uploaded image, which the old Linear-on-a-flat-vector version could not.
    // No BatchNorm here on purpose — an image is a batch of 1, and BatchNorm
    // over one sample subtracts its own mean and outputs zeros.
    setInputMode('random');
    document.getElementById('inputShape').value='4, 1, 16, 16';
    add('Conv2d',{in_channels:1, out_channels:8, kernel_size:3, stride:2, padding:1});
    add('LeakyReLU',{negative_slope:0.2});
    add('Conv2d',{in_channels:8, out_channels:16, kernel_size:3, stride:2, padding:1});
    add('LeakyReLU',{negative_slope:0.2});
    add('Flatten');
    add('Linear',{in_features:256, out_features:1});
    add('Sigmoid');
  } else if (name==='gan_g') {
    setInputMode('random');
    document.getElementById('inputShape').value='4, 8';   // latent noise z
    add('Linear',{in_features:8, out_features:16});
    add('BatchNorm1d',{num_features:16, eps:'1e-5', momentum:0.1});
    add('ReLU');
    add('Linear',{in_features:16, out_features:32});
    add('BatchNorm1d',{num_features:32, eps:'1e-5', momentum:0.1});
    add('ReLU');
    add('Linear',{in_features:32, out_features:16});
    add('Tanh');
  } else if (name==='clf_loss') {
    // A complete classification head: raw logits → CrossEntropyLoss. No Softmax
    // before the loss — CrossEntropyLoss applies softmax internally. This ends in
    // a scalar loss, so the OPTIM tab's ⬇ Apply step / ▶▶ Train buttons can drive it.
    setInputMode('random');
    document.getElementById('inputShape').value='4, 8';
    add('Linear',{in_features:8, out_features:16});
    add('ReLU');
    add('Linear',{in_features:16, out_features:4});   // raw logits, one per class
    add('CrossEntropyLoss');
  } else if (name==='reg_loss') {
    // Regression head: predict a single number, score it with mean-squared error.
    setInputMode('random');
    document.getElementById('inputShape').value='4, 8';
    add('Linear',{in_features:8, out_features:16});
    add('ReLU');
    add('Linear',{in_features:16, out_features:1});   // continuous prediction
    add('MSELoss');
  } else if (name==='binary_loss') {
    // Binary classifier: one raw logit → BCEWithLogitsLoss (fused sigmoid + BCE,
    // numerically stable). No Sigmoid before it — the loss does it internally.
    setInputMode('random');
    document.getElementById('inputShape').value='4, 8';
    add('Linear',{in_features:8, out_features:16});
    add('ReLU');
    add('Linear',{in_features:16, out_features:1});   // single raw logit
    add('BCEWithLogitsLoss');
  } else if (name==='attn_min') {
    // The smallest thing that is still real attention: 3 words, 4 dims, ONE
    // head, and nothing else. No positional encoding, no residual, no norm, no
    // feed-forward. The whole attention matrix is 3×3, so every weight on the
    // maps panel can be read off and checked by hand against the trace. Load
    // TRANSFORMER next to see the same layer inside the full encoder block.
    setInputMode('tokens');
    const tt=document.getElementById('tokenText'); if(tt) tt.value='the cat sat';
    add('Embedding',{num_embeddings:64, embedding_dim:4});
    add('ScaledDotProductAttention',{embed_dim:4, num_heads:1, causal:false});
  } else if (name==='transformer_block') {
    // One encoder block: attention sub-layer then feed-forward, each wrapped in
    // a residual. Add resolves its source as trace[idx-skip] and trace[0] is the
    // input, so trace indices run one ahead of network indices.
    setInputMode('tokens');
    const tt=document.getElementById('tokenText'); if(tt) tt.value='the cat sat on the mat';
    add('Embedding',{num_embeddings:64, embedding_dim:16});
    add('PositionalEncoding',{max_len:64, embed_dim:16});
    add('LayerNorm',{normalized_shape:16});
    add('ScaledDotProductAttention',{embed_dim:16, num_heads:4, causal:false});
    add('Add',{skip:2});                                   // residual around attention
    add('LayerNorm',{normalized_shape:16});
    add('Linear',{in_features:16, out_features:32});
    add('ReLU');
    add('Linear',{in_features:32, out_features:16});
    add('Add',{skip:4});                                   // residual around the feed-forward
  } else if (name==='vit') {
    // The same block, fed an image: Patchify turns [1,3,16,16] into 16 tokens.
    setInputMode('random');
    document.getElementById('inputShape').value='1, 3, 16, 16';
    add('Patchify',{patch_size:4});
    add('Linear',{in_features:48, out_features:16});
    add('PositionalEncoding',{max_len:64, embed_dim:16});
    add('LayerNorm',{normalized_shape:16});
    add('ScaledDotProductAttention',{embed_dim:16, num_heads:4, causal:false});
    add('Add',{skip:2});
    add('LayerNorm',{normalized_shape:16});
    add('Linear',{in_features:16, out_features:32});
    add('ReLU');
    add('Linear',{in_features:32, out_features:16});
    add('Add',{skip:4});
  }

  fitPresetToImage();
  _suppressLog=false;
  logAction('preset', `▶ preset ${name.toUpperCase()} loaded`, '◆');
  renderNetwork(); updateStatus();
  const summary = network.map(l=>l.type).join(' → ');
  setStatus(`loaded ${PRESET_INFO[name]||name}: ${summary}`);
  setPresetSelect(name);
  setTimeout(runForward, 50);
}

// Keep a loaded image visible AND flowing when a picture-shaped preset is
// loaded. Every preset defaults to a Random demo tensor (and auto-runs); if the
// user has already fed in an image and the example can actually consume one,
// stay in Image mode instead of snapping the input panel back to Random —
// otherwise the picture they just added looks like it vanished (it was only
// hidden behind the Random tab).
//
// imageProbe does the work: it re-dimensions a *clone* (first conv's channel
// count, first Linear's input width) and dry-runs the shapes end to end. Commit
// only if the whole chain resolves, so a preset an image can't flow through is
// left untouched rather than half-re-dimensioned. That's what lets the Vision
// Transformer accept a picture too — Patchify is the first layer, and the probe
// trims the image to a patch-divisible size before checking.
function fitPresetToImage() {
  if (!imageData || !network.length) return false;
  const pr = imageProbe();
  if (!pr.ok) return false;
  network.forEach((l,i) => {
    if (JSON.stringify(l.params) !== JSON.stringify(pr.clone[i].params)) {
      l.params = pr.clone[i].params;
      l.weights = LAYER_DEFS[l.type].makeWeights(l.params);
    }
  });
  setInputMode('image');
  return true;
}

// One-line descriptions so it's clear what each example builds (every example
// is a real multi-layer net; each layer shows both its forward and backward).
const PRESET_INFO = {
  linear:      'Linear classifier (Linear → Softmax)',
  mlp:         'MLP with 2 hidden layers (Linear/ReLU ×2 → Linear → Softmax)',
  autoencoder: 'Autoencoder (encode → bottleneck → decode)',
  cnn:         'CNN with 1 conv block (Conv → ReLU → Pool → Flatten → Linear…)',
  deep_cnn:    'Deep CNN with 2 conv blocks',
  resnet:      'ResNet residual block (Conv → ReLU → Conv → +skip → ReLU)',
  gan_d:       'GAN discriminator (conv, takes a real image)',
  gan_g:       'GAN generator',
  clf_loss:    'Classifier + CrossEntropyLoss (logits → loss)',
  reg_loss:    'Regression + MSELoss (predict a number → loss)',
  binary_loss: 'Binary classifier + BCEWithLogitsLoss',
  attn_min:    'Attention, minimal (3 words, 4 dims, 1 head, nothing else)',
  transformer_block: 'Transformer encoder block (attention + feed-forward, both residual)',
  vit:         'Vision Transformer block (Patchify → the same encoder block)',
};

function clearNetwork() {
  _training=false;   // a cleared network has nothing to train
  const had=network.length;
  network=[]; trace=[]; currentStep=-1;
  document.getElementById('sbLoss').innerHTML='';
  if (!_suppressLog) setPresetSelect('');
  if (had>0) logAction('clear', `✕ network cleared (${had} layers)`, '✕');
  renderNetwork(); updateStatus();
  document.getElementById('inspectorBody').innerHTML=
    `<div class="empty-inspector"><div class="empty-icon">⊡</div><div>Run forward pass, then click a layer</div></div>`;
  document.getElementById('stepIndicator').innerHTML='–';
}

function randomizeWeights() {
  const seed=parseInt(document.getElementById('seedInput').value)||Math.floor(Math.random()*99999);
  document.getElementById('seedInput').value=seed;
  seedRandom(seed);
  network.forEach(layer=>{
    layer.weights=LAYER_DEFS[layer.type].makeWeights(layer.params);
  });
  trace=[];
  setStatus('weights re-initialized', false);
  setTimeout(runForward,50);
}

