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
    setInputMode('random');
    document.getElementById('inputShape').value='4, 16';
    add('Linear',{in_features:16, out_features:32});
    add('LeakyReLU',{negative_slope:0.2});
    add('BatchNorm1d',{num_features:32, eps:'1e-5', momentum:0.1});
    add('Linear',{in_features:32, out_features:16});
    add('LeakyReLU',{negative_slope:0.2});
    add('Linear',{in_features:16, out_features:1});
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

// Keep a loaded image visible AND flowing when a conv-style preset is loaded.
// Every preset defaults to a Random demo tensor (and auto-runs); if the user has
// already fed in an image and the example starts with a layer that takes a
// [1,C,H,W] input, stay in Image mode instead of snapping the input panel back
// to Random — otherwise the picture they just added looks like it vanished (it
// was only hidden behind the Random tab). Fit the first conv to the image's
// channel count and the first post-Flatten Linear to the real flattened size so
// the auto-run completes on an image of any size. 2-D presets (Linear-first)
// can't take an image, so they correctly stay on Random.
function fitPresetToImage() {
  if (!imageData || expectedInputRank()!==4) return false;
  setInputMode('image');
  const C = imageChannel==='rgb' ? 3 : 1;
  let s=[1, C, imageData.H, imageData.W], convFixed=false, linFixed=false;
  for (const l of network) {
    if (l.type==='Conv2d' && !convFixed) {
      l.params.in_channels = C;
      l.weights = LAYER_DEFS.Conv2d.makeWeights(l.params);
      convFixed=true;
    } else if (l.type==='Linear' && !linFixed) {
      const inF = s[s.length-1];
      if (+l.params.in_features !== inF) {
        l.params.in_features = inF;
        l.weights = LAYER_DEFS.Linear.makeWeights(l.params);
      }
      linFixed=true;
    }
    s = predictShape(l.type, l.params, s);
    if (!s) break;
  }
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
  gan_d:       'GAN discriminator',
  gan_g:       'GAN generator',
  clf_loss:    'Classifier + CrossEntropyLoss (logits → loss)',
  reg_loss:    'Regression + MSELoss (predict a number → loss)',
  binary_loss: 'Binary classifier + BCEWithLogitsLoss',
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

