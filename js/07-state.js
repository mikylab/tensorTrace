// ══════════════════════════════════════════════
//  APP STATE
// ══════════════════════════════════════════════
let network = [];   // [{type, params, weights}]
let trace   = [];   // [{layerIdx, xIn, inShape, xOut, outShape, grad, gradIn}]
let currentStep = -1;
let currentTab  = 'layer';

// Optimizer state (OPTIM tab). currentOptim picks the rule; optimHP holds its
// hyperparameters; optimStep is the 1-based timestep t (count of applied steps,
// used for Adam bias correction). Per-parameter buffers live on layer.weights.
let currentOptim = 'SGD';
let optimHP = { ...OPTIMIZERS.SGD.defaultParams };
let optimStep = 0;
// Loss recorded per optimizer timestep (index = optimStep), so the Update view can
// show the loss moving as you Apply step → Run forward. Sparse; reset when the
// optimizer or its state is reset.
let _lossHist = [];
// True once Apply step has mutated the live weights but the trace (loss,
// activations, gradients) still reflects the OLD weights — until the next
// ▶ Run Forward. Drives the "stale" cue on the loss badge and Update beat.
let _weightsStale = false;
// True while a ▶▶ Train run is animating its apply-step → run-forward loop, so the
// loop can't be launched twice on top of itself.
let _training = false;
let _trainQuiet = false;   // during a training tick: skip network-canvas repaint/scroll so the architecture view stays still and scrollable

// Theme resolution — pure so they're unit-testable. The actual <html>
// attribute is driven by toggleTheme()/the pre-paint script in the HTML head.
function nextTheme(current){ return current === 'dark' ? 'light' : 'dark'; }
function initialTheme(stored){ return stored === 'dark' ? 'dark' : 'light'; }
function toggleTheme(){
  const current = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  const next = nextTheme(current);
  if (next === 'dark') document.documentElement.setAttribute('data-theme', 'dark');
  else document.documentElement.removeAttribute('data-theme');   // light = no attribute
  try { localStorage.setItem('tt-theme', next); } catch(e){}
  syncThemeIcon();
}
function syncThemeIcon(){
  const b = document.getElementById('themeToggle'); if (!b) return;
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  b.textContent = dark ? '☾' : '☀';
  b.title = dark ? 'Switch to light theme' : 'Switch to dark theme';
}

let dragType    = null;   // palette layer type being dragged in
let dragNodeIdx = null;   // existing node index being dragged to reorder
let inputMode   = 'random';
// Training: when a mini-batch is active these hold its input tensor and real
// targets; both null outside a training step, so every other path (Run Forward,
// OPTIM, compare) behaves exactly as before — loss layers fall back to their
// original synthetic-target demo code when currentTargets is null.
let _batchOverride = null;   // {data, shape} | null
let currentTargets = null;   // Int32Array | Float32Array | null
let dataset = null;          // makeDataset(...) result
let _trainHist = [];         // [{step, epoch, loss, acc, gradNorm, deltaNorm, lr, optim, batchStart, B}]
let _dataSeed = 1;
let _batchCursor = 0;
let _batchStart = 0;         // first sample index of the current mini-batch (for reconstruction)
let _trainStep = 0;
let _film = [];        // filmstrip frames captured during an overfit training run
let _filmLayer = -1;   // which eligible layer the filmstrip thumbnails (−1 = auto)
let _filmSize = 'M';   // filmstrip thumbnail size: 'S' | 'M' | 'L'
let _filmProbe = 0;    // which dataset sample the filmstrip follows through training
let _filmWeights = []; // per-frame weight snapshots, so the probe can be re-picked without retraining
let _dataN = 64;       // dataset size (samples) for the auto-generated non-overfit task
let _trainEpochs = 5;  // how many epochs a ▶▶ Train run does (user-set in the TRAIN controls)
let _trainSel = -1;          // selected step in _trainHist to inspect; -1 → follow the live tip
let _pendingAutoLoss = null; // suggested loss type when overfit is pressed with no loss layer (drives the ask-first prompt)
let _overfitOne = false;     // train on a SINGLE real input (the current one, incl. an uploaded image) with a fixed target
let _overfitTargetClass = 0; // the label to memorize in overfit mode (classification / distribution)
let imageData   = null;   // {rgba, W, H}
let imageChannel = 'rgb';

// Phase 2: changelog / undo
// Keep in sync with package.json "version" (no build step, so it can't be injected).
const APP_VERSION = '2.28.0';
const changelog = [];     // [{ts, action, label, icon, snapshot}]
let _suppressLog = false;  // batch multi-step ops (preset/import) into one entry

// Phase 3: comparison mode (Feature B)
// The active slot always lives in the globals above (network/trace/currentStep).
// The inactive slot is parked in `slots[other]`; setActiveSlot swaps them. This
// keeps every existing single-network function untouched — they operate on the
// active slot in the globals exactly as before.
let compareMode = false;
let activeSlot  = 0;          // 0 = A, 1 = B
const slots = [null, null];   // parked {network, trace, currentStep} for inactive slot(s)

function getSlot(s) {
  return s === activeSlot ? { network, trace, currentStep } : slots[s];
}
function setActiveSlot(s) {
  if (s === activeSlot) return;
  slots[activeSlot] = { network, trace, currentStep };
  const d = slots[s];
  network = d.network; trace = d.trace; currentStep = d.currentStep;
  slots[s] = null;
  activeSlot = s;
}
function cloneWeights(w) {
  const c = {};
  for (const k in w) {
    const v = w[k];
    c[k] = (v && v.slice) ? v.slice() : v;   // Float32Array / Array → copy; scalar → keep
  }
  return c;
}
function cloneNetwork(net) {
  return net.map(l => ({ type: l.type, params: { ...l.params }, weights: cloneWeights(l.weights), ...stageField(l) }));
}
function cloneTrace(tr) {
  return tr.map(t => {
    const c = { ...t };
    for (const k of ['xIn', 'xOut', 'grad', 'gradIn']) if (t[k] && t[k].slice) c[k] = t[k].slice();
    if (t.inShape)  c.inShape  = [...t.inShape];
    if (t.outShape) c.outShape = [...t.outShape];
    return c;
  });
}

// ══════════════════════════════════════════════
//  INPUT MODES
// ══════════════════════════════════════════════
function setInputMode(mode) {
  inputMode = mode;
  ['random','image','manual'].forEach(m => {
    document.getElementById(`input-${m}-ui`).style.display = m===mode?'':'none';
    document.getElementById(`imt-${m}`).classList.toggle('active', m===mode);
  });
  updateInputHints();
}

// What input rank does the current network's first layer require?
//   4 → [N,C,H,W] (conv/pool/2d-norm), 2 → [B,F] (Linear/1d-norm), null → flexible.
function expectedInputRank() {
  if (!network.length) return null;
  const t = network[0].type;
  if (['Conv2d','MaxPool2d','AvgPool2d','BatchNorm2d','InstanceNorm2d'].includes(t)) return 4;
  if (['Linear','BatchNorm1d'].includes(t)) return 2;
  return null; // Flatten / activations / loss accept either
}

// Explain the active input mode and flag whether it fits the loaded example.
function updateInputHints() {
  const hint = document.getElementById('inputHint');
  if (!hint) return;
  const rank = expectedInputRank();
  const firstType = network.length ? network[0].type : null;
  const imgBtn = document.getElementById('imt-image');
  // Image only ever produces a 4-D [1,C,H,W] tensor — mark it when the net wants 2-D.
  const imgFits = rank !== 2;
  if (imgBtn) {
    imgBtn.classList.toggle('incompat', !imgFits);
    imgBtn.title = imgFits
      ? 'Feed a real picture as a [1,C,H,W] tensor. Fits this network.'
      : `Feed a real picture as [1,C,H,W]. This network starts with ${firstType} (needs a 2-D [B,features] input), so an image won't fit until you put a Conv/Flatten in front.`;
  }
  let cls = '', msg = '';
  if (inputMode === 'random') {
    cls = 'ok';
    msg = `<b>Random</b> → an N(0,1) tensor of the shape on the left. This is what every <b>Example</b> uses, so the preset shapes already line up with the first layer.`;
  } else if (inputMode === 'image') {
    if (imgFits) {
      cls = 'ok';
      msg = `<b>Image</b> → a real <b>[1,C,H,W]</b> tensor (resized ≤32²). ${firstType ? `Fits this ${firstType}-first network.` : 'Fits any conv-style example.'} The conv examples (CNN / Deep CNN / ResNet) are built for this.`;
    } else {
      cls = 'warn';
      msg = `⚠ <b>Image</b> makes a 4-D <b>[1,C,H,W]</b> tensor, but this network starts with <b>${firstType}</b> (needs 2-D <b>[B,features]</b>). It won't run as-is, so load a CNN-style example, or add a Conv/Flatten first. Use <b>Random</b>/<b>Shape</b> for the Linear/MLP/GAN examples.`;
    }
  } else { // manual / Shape
    cls = '';
    const want = rank === 4 ? '[N,C,H,W]' : rank === 2 ? '[B,features]' : 'whatever the first layer expects';
    msg = `<b>Shape</b> → you set the dims & fill by hand. ${firstType ? `This network's first layer (<b>${firstType}</b>) expects <b>${want}</b>.` : 'Build a network, then match its first layer.'}`;
  }
  hint.className = 'input-hint' + (cls ? ' ' + cls : '');
  hint.innerHTML = msg;
}

function imgDragOver(e) { e.preventDefault(); e.currentTarget.classList.add('drag-over'); }
function imgDragLeave(e) { e.currentTarget.classList.remove('drag-over'); }
function imgDrop(e) {
  e.preventDefault(); e.currentTarget.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) processImageFile(file);
}
function loadImageFile(input) { if(input.files[0]) processImageFile(input.files[0]); }

function processImageFile(file) {
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    // Resize to ≤32×32 for tractable tensors
    const MAX = 32;
    let W=img.width, H=img.height;
    if (W>MAX||H>MAX) { const r=MAX/Math.max(W,H); W=Math.round(W*r); H=Math.round(H*r); }
    const cvs = document.createElement('canvas');
    cvs.width=W; cvs.height=H;
    const ctx = cvs.getContext('2d');
    ctx.drawImage(img,0,0,W,H);
    const px = ctx.getImageData(0,0,W,H);
    imageData = {rgba:px.data, W, H};
    URL.revokeObjectURL(url);
    showImagePreview(W,H);
    document.getElementById('channelSelectWrap').style.display='block';
    updateImgBadge();
  };
  img.src=url;
}

function showImagePreview(W,H) {
  const zone = document.getElementById('imageDropZone');
  zone.classList.add('has-image');
  const wrap = document.getElementById('imageDropContent');
  const cvs = document.createElement('canvas');
  cvs.width=W; cvs.height=H; cvs.style.cssText='width:100%;border-radius:3px;image-rendering:pixelated;';
  const ctx=cvs.getContext('2d');
  const id=ctx.createImageData(W,H);
  id.data.set(imageData.rgba);
  ctx.putImageData(id,0,0);
  wrap.innerHTML='';
  wrap.appendChild(cvs);
}

function setChannel(ch) {
  imageChannel = ch;
  document.querySelectorAll('.ch-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(`ch-${ch}`).classList.add('active');
  updateImgBadge();
}
function updateImgBadge() {
  if (!imageData) return;
  const {W,H} = imageData;
  const C = imageChannel==='rgb'?3:1;
  document.getElementById('imgShapeBadge').textContent = `tensor: [1, ${C}, ${H}, ${W}]`;
}

function getImageTensor() {
  const {rgba,W,H} = imageData;
  const ch = imageChannel;
  if (ch==='rgb') {
    // [1,3,H,W]
    const out=new Float32Array(3*H*W);
    for (let h=0;h<H;h++) for (let w=0;w<W;w++) {
      const p4=(h*W+w)*4;
      out[0*H*W+h*W+w]=rgba[p4+0]/255;
      out[1*H*W+h*W+w]=rgba[p4+1]/255;
      out[2*H*W+h*W+w]=rgba[p4+2]/255;
    }
    return {data:out, shape:[1,3,H,W]};
  } else {
    const cIdx = {gray:-1,r:0,g:1,b:2}[ch];
    const out=new Float32Array(H*W);
    for (let h=0;h<H;h++) for (let w=0;w<W;w++) {
      const p4=(h*W+w)*4;
      if (cIdx===-1) out[h*W+w]=(rgba[p4]+rgba[p4+1]+rgba[p4+2])/(3*255);
      else out[h*W+w]=rgba[p4+cIdx]/255;
    }
    return {data:out, shape:[1,1,H,W]};
  }
}

function buildInputTensor() {
  if (_batchOverride) return _batchOverride;
  if (inputMode==='image') {
    if (!imageData) { setStatus('upload an image first', true); return null; }
    return getImageTensor();
  }
  if (inputMode==='manual') {
    const shapeStr = document.getElementById('manualShape').value;
    const shape = shapeStr.split(',').map(s=>parseInt(s.trim()));
    const fill = document.getElementById('manualFill').value;
    const n = shape.reduce((a,b)=>a*b,1);
    const data = new Float32Array(n);
    if (fill==='randn')   { for(let i=0;i<n;i++) data[i]=randn(); }
    else if (fill==='uniform') { for(let i=0;i<n;i++) data[i]=lcg()*2-1; }
    else if (fill==='ones')  data.fill(1);
    else if (fill==='arange') { for(let i=0;i<n;i++) data[i]=i; }
    return {data, shape};
  }
  // random
  const seed = parseInt(document.getElementById('seedInput').value)||42;
  seedRandom(seed);
  const shapeStr = document.getElementById('inputShape').value;
  const shape = shapeStr.split(',').map(s=>parseInt(s.trim()));
  const n = shape.reduce((a,b)=>a*b,1);
  const data = new Float32Array(n);
  for (let i=0;i<n;i++) data[i]=parseFloat(randn().toFixed(4));
  return {data, shape};
}

