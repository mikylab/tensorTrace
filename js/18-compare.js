// ══════════════════════════════════════════════
//  COMPARISON MODE  (Phase 3 — Feature B)
// ══════════════════════════════════════════════
function forkToCompare() {
  if (compareMode) return;
  if (network.length===0) { setStatus('build & run a network first, then fork', true); return; }
  // Slot B starts as an identical clone of slot A (same weights → outputs match
  // until you change a param), parked in slots[1]. Slot A stays in the globals.
  slots[1] = {
    network: cloneNetwork(network),
    trace:   cloneTrace(trace),
    currentStep: currentStep,
  };
  compareMode=true; activeSlot=0;
  logAction('fork', '⑂ forked to compare (A → B)', '⑂');
  renderNetwork(); renderInspector(); updateStepIndicator();
  setStatus('compare mode: edit Slot B, then Run Both', false);
}

function exitCompare() {
  if (!compareMode) return;
  setActiveSlot(0);        // make sure A is back in the globals
  compareMode=false; slots[1]=null;
  logAction('exit_compare', '⊟ exited compare (kept Slot A)', '⊟');
  renderNetwork(); renderInspector(); updateStatus(); updateStepIndicator();
  setStatus('back to single network (Slot A kept)', false);
}

function runBoth() {
  if (!compareMode) { runForward(); return; }
  const prev=activeSlot;
  setActiveSlot(0); runForward();
  setActiveSlot(1); runForward();
  setActiveSlot(prev);
  renderNetwork(); renderInspector(); updateStepIndicator();
  setStatus('ran both slots ✓ · compare in the inspector', false);
}

// Quick-compare presets: reset Slot B to a fresh clone of Slot A, then apply a
// single named change to it. Re-cloning every time is what keeps the change from
// stacking — otherwise picking "stride" then "kernel" would leave both applied.
function applyQuickCompare(kind) {
  if (!kind) return;
  if (compareMode) setActiveSlot(0);              // make sure Slot A is the live baseline
  if (network.length===0) { setStatus('build & run a network first', true); return; }
  slots[1]={ network:cloneNetwork(network), trace:cloneTrace(trace), currentStep };
  compareMode=true; activeSlot=0;
  setActiveSlot(1);                                // edit Slot B in the globals
  const apply=(pred, mut, desc)=>{
    const i=network.findIndex(pred);
    if (i<0) { setStatus(`Slot B unchanged: no ${desc} layer to modify`, true); return false; }
    mut(network[i], i); return true;
  };
  let label='';
  if (kind==='stride') { apply(l=>l.type==='Conv2d', l=>{ l.params.stride=3; l.weights=LAYER_DEFS.Conv2d.makeWeights(l.params); }, 'Conv2d'); label='stride 1 vs 3'; }
  else if (kind==='kernel') { apply(l=>l.type==='Conv2d', l=>{ l.params.kernel_size=5; l.weights=LAYER_DEFS.Conv2d.makeWeights(l.params); }, 'Conv2d'); label='kernel 3 vs 5'; }
  else if (kind==='dropout') { apply(l=>l.type==='Dropout', l=>{ l.params.p=0.5; }, 'Dropout'); label='dropout 0 vs 0.5'; }
  else if (kind==='bn') { const before=network.length; network=network.filter(l=>l.type!=='BatchNorm1d'); if (network.length===before) setStatus('Slot B unchanged: no BatchNorm to remove', true); label='BN on vs off'; }
  else if (kind==='relu') { let n=0; network.forEach(l=>{ if (l.type==='ReLU') { l.type='LeakyReLU'; l.params={...LAYER_DEFS.LeakyReLU.defaultParams}; l.weights=LAYER_DEFS.LeakyReLU.makeWeights(l.params); n++; } }); if (!n) setStatus('Slot B unchanged: no ReLU to swap', true); label='ReLU vs LeakyReLU'; }
  trace=[]; currentStep=Math.min(currentStep, network.length-1);
  setActiveSlot(0);
  logAction('quick_compare', `⚡ quick compare: ${label}`, '⚡');
  renderNetwork(); renderInspector();
  setStatus(`Slot B set to "${label}": Run Both to compare`, false);
}

// Show/hide the compare toolbar controls based on current mode.
function updateToolbarMode() {
  const has=network.length>0;
  const show=(id,on)=>{ const e=document.getElementById(id); if (e) e.style.display=on?'':'none'; };
  show('forkBtn', !compareMode && has);
  show('runBothBtn', compareMode);
  show('exitCompareBtn', compareMode);
  // Reflect compare state on the menu button so it's obvious A/B is live.
  const cb=document.getElementById('compareMenuBtn');
  if (cb){ cb.textContent = compareMode ? '⑂ Comparing ▾' : '⑂ Compare ▾'; cb.classList.toggle('active-mode', compareMode); }
}

// ── Live parameter shape preview (Phase 3, item 10) ──
// Pure shape arithmetic for one layer, mirroring the forward engine. Returns the
// predicted output shape for a hypothetical param set without re-running anything.
function predictShape(type, params, inShape) {
  if (!inShape) return null;
  const p=k=>parseInt(params[k]);
  if (type==='Linear') { const s=[...inShape]; s[s.length-1]=p('out_features'); return s; }
  if (type==='Conv2d') {
    const [B,,H,W]=inShape, K=p('kernel_size'), S=p('stride'), P=p('padding');
    return [B, p('out_channels'), Math.floor((H+2*P-K)/S)+1, Math.floor((W+2*P-K)/S)+1];
  }
  if (type==='MaxPool2d'||type==='AvgPool2d') {
    const [B,C,H,W]=inShape, K=p('kernel_size'), S=p('stride');
    return [B, C, Math.floor((H-K)/S)+1, Math.floor((W-K)/S)+1];
  }
  if (type==='Flatten') { const [B,...rest]=inShape; return [B, rest.reduce((a,b)=>a*b,1)]; }
  if (type==='Embedding') { const [B,S]=inShape; return [B, S===undefined?1:S, p('embedding_dim')]; }
  if (type==='Patchify') {
    const [N,C,H,W]=inShape, P=p('patch_size');
    if (!P || H%P || W%P) return null;
    return [N, (H/P)*(W/P), C*P*P];
  }
  return [...inShape]; // shape-preserving layers
}

// Why a layer can't accept a given input shape, or null if it can. predictShape
// answers "what comes out" and is deliberately forgiving; this answers "would it
// even run", catching what predictShape lets through silently — a Linear whose
// in_features don't match the incoming width, a Conv2d handed a 2-D tensor. The
// input panel uses it to decide whether a mode fits before promising it does.
function shapeError(type, params, inShape) {
  if (!inShape) return 'no input shape';
  const p = k => parseInt(params[k]);
  const R = inShape.length, last = inShape[R-1];
  const dims = `[${inShape.join('×')}]`;
  if (['Conv2d','MaxPool2d','AvgPool2d','BatchNorm2d','InstanceNorm2d','Patchify'].includes(type) && R !== 4)
    return `${type} needs a 4-D [N,C,H,W] tensor, got ${dims}`;
  if (type === 'Conv2d' && inShape[1] !== p('in_channels'))
    return `Conv2d is set to ${p('in_channels')} input channels but got ${inShape[1]}`;
  if (type === 'Patchify') {
    const P = p('patch_size');
    if (!P) return 'Patchify needs a patch_size';
    if (inShape[2] % P || inShape[3] % P)
      return `Patchify(${P}) needs height and width divisible by ${P}, got ${inShape[2]}×${inShape[3]}`;
  }
  if (type === 'Linear') {
    if (R !== 2 && R !== 3) return `Linear needs a 2-D [B,features] or 3-D [B,S,D] tensor, got ${dims}`;
    if (last !== p('in_features')) return `Linear is set to ${p('in_features')} input features but got ${last}`;
  }
  if (type === 'BatchNorm1d') {
    if (R !== 2) return `BatchNorm1d needs a 2-D [B,features] tensor, got ${dims}`;
    if (last !== p('num_features')) return `BatchNorm1d is set to ${p('num_features')} features but got ${last}`;
  }
  if (type === 'Embedding' && R !== 2)
    return `Embedding needs a 2-D [B,S] tensor of token ids, got ${dims}`;
  if (type === 'ScaledDotProductAttention') {
    if (R !== 3) return `attention needs a 3-D [B,S,D] tensor, got ${dims}`;
    if (last !== p('embed_dim')) return `attention is set to embed_dim ${p('embed_dim')} but got ${last}`;
  }
  if (type === 'LayerNorm' && last !== p('normalized_shape'))
    return `LayerNorm is set to ${p('normalized_shape')} but the last dim is ${last}`;
  return null;
}

// Walk a whole network's shapes without running it. Returns the output shape, or
// the index and reason of the first layer that rejects its input. This is the
// dry run behind "would an image fit this network?" — see imageProbe.
//
// Residual merges need history, not just the running shape: Add pulls its
// shortcut from trace[idx - skip], and trace[0] is the network input, so hist[j]
// here is the input for j=0 and layer j-1's output after that. A skip that
// reaches past the start is an identity in the engine, so it's not an error.
function chainShape(net, shape) {
  let s = shape ? [...shape] : null;
  const hist = [s];
  for (let i = 0; i < net.length; i++) {
    const {type, params} = net[i];
    const err = shapeError(type, params, s);
    if (err) return {shape: null, failIdx: i, error: err};
    if (type === 'Add') {
      const src = hist[i - parseInt(params.skip)];
      if (src && String(src) !== String(s))
        return {shape: null, failIdx: i,
                error: `residual can't add [${src.join('×')}] to [${s.join('×')}] — a skip connection needs both sides to match`};
    }
    s = predictShape(type, params, s);
    if (!s) return {shape: null, failIdx: i, error: `${type} can't take that shape`};
    hist.push(s);
  }
  return {shape: s, failIdx: -1, error: null};
}

// Largest patch-divisible size for an image about to be fed to a Patchify net.
// Patchify needs H and W to be multiples of patch_size, but images are resized
// to fit in 32² preserving aspect ratio, so a 4:3 photo lands on 32×24 (fine) or
// 32×21 (not). Trim the remainder — at most patch_size-1 pixels off the right
// and bottom — instead of failing the run. Networks without a Patchify are
// unaffected.
function patchCrop(H, W, net) {
  let P = 0;
  for (const l of net) if (l.type === 'Patchify') { P = parseInt(l.params.patch_size) || 0; break; }
  if (P < 1) return [H, W];
  const h = Math.floor(H/P)*P, w = Math.floor(W/P)*P;
  return (h >= P && w >= P) ? [h, w] : [H, W];
}

// ── Phase 4 pure logic (PyTorch export / receptive field / distributions) ──

const LOSS_LAYERS = { CrossEntropyLoss:1, MSELoss:1, L1Loss:1, SmoothL1Loss:1,
  BCELoss:1, BCEWithLogitsLoss:1, NLLLoss:1, KLDivLoss:1 };

// One layer → its PyTorch constructor call as plain text (no syntax spans).
function layerCtor(type, p) {
  p = p || {};
  switch (type) {
    case 'Linear':          return `nn.Linear(${p.in_features}, ${p.out_features})`;
    case 'Conv2d':          return `nn.Conv2d(${p.in_channels}, ${p.out_channels}, kernel_size=${p.kernel_size}, stride=${p.stride}, padding=${p.padding})`;
    case 'ReLU':            return `nn.ReLU()`;
    case 'LeakyReLU':       return `nn.LeakyReLU(negative_slope=${p.negative_slope})`;
    case 'Sigmoid':         return `nn.Sigmoid()`;
    case 'Tanh':            return `nn.Tanh()`;
    case 'Softmax':         return `nn.Softmax(dim=${p.dim})`;
    case 'Flatten':         return `nn.Flatten()`;
    case 'BatchNorm1d':     return `nn.BatchNorm1d(${p.num_features})`;
    case 'InstanceNorm2d':  return `nn.InstanceNorm2d(${p.num_features}, affine=True)`;
    case 'Dropout':         return `nn.Dropout(p=${p.p})`;
    case 'MaxPool2d':       return `nn.MaxPool2d(kernel_size=${p.kernel_size}, stride=${p.stride})`;
    case 'AvgPool2d':       return `nn.AvgPool2d(kernel_size=${p.kernel_size}, stride=${p.stride})`;
    case 'CrossEntropyLoss':return `nn.CrossEntropyLoss()`;
    case 'MSELoss':         return `nn.MSELoss()`;
    case 'L1Loss':          return `nn.L1Loss()`;
    case 'SmoothL1Loss':    return `nn.SmoothL1Loss(beta=${p.beta})`;
    case 'BCELoss':         return `nn.BCELoss()`;
    case 'BCEWithLogitsLoss':return `nn.BCEWithLogitsLoss()`;
    case 'NLLLoss':         return `nn.NLLLoss()`;
    case 'KLDivLoss':       return `nn.KLDivLoss(reduction='batchmean')`;
    case 'LayerNorm':       return `nn.LayerNorm(${p.normalized_shape})`;
    case 'Embedding':       return `nn.Embedding(${p.num_embeddings}, ${p.embedding_dim})`;
    case 'ScaledDotProductAttention': return `SelfAttention(${p.embed_dim}, ${p.num_heads})`;
    case 'PositionalEncoding':        return `PositionalEncoding(${p.embed_dim})`;
    case 'Patchify':        return `Patchify(${p.patch_size})`;
    default:                return `nn.${type}()`;
  }
}

// Three of the transformer layers have no one-line nn. equivalent. Note that
// nn.MultiheadAttention IS a real layer, but it returns an (output, weights)
// tuple and needs batch_first=True, so it cannot sit inside an nn.Sequential.
const ATTN_HELPERS = {
  SelfAttention: `class SelfAttention(nn.Module):
    """PyTorch has no nn. layer for this: nn.MultiheadAttention returns a
    tuple, so it cannot go inside nn.Sequential."""
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h = n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        shape = (B, S, self.h, D // self.h)
        q = self.wq(x).view(shape).transpose(1, 2)
        k = self.wk(x).view(shape).transpose(1, 2)
        v = self.wv(x).view(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.wo(y.transpose(1, 2).reshape(B, S, D))`,

  PositionalEncoding: `class PositionalEncoding(nn.Module):
    """PyTorch has no nn. layer for this; this is the standard implementation."""
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]`,

  Patchify: `class Patchify(nn.Module):
    """PyTorch has no nn. layer for this; unfold is the idiomatic way."""
    def __init__(self, patch):
        super().__init__()
        self.p = patch

    def forward(self, x):
        p = self.p
        x = x.unfold(2, p, p).unfold(3, p, p)
        return x.permute(0, 2, 3, 1, 4, 5).flatten(1, 2).flatten(2)`,
};

function ATTN_HELPER_SRC(types) {
  const need = [];
  if (types.indexOf('ScaledDotProductAttention') >= 0) need.push('SelfAttention');
  if (types.indexOf('PositionalEncoding') >= 0) need.push('PositionalEncoding');
  if (types.indexOf('Patchify') >= 0) need.push('Patchify');
  if (!need.length) return '';
  return '# ── helper modules ──────────────────────────────────────────\n'
       + '# Collapse this block: the model itself is below.\n\n'
       + need.map(n => ATTN_HELPERS[n]).join('\n\n')
       + '\n\n# ── end helper modules ──────────────────────────────────────\n\n';
}

// Generate a complete, runnable nn.Module class from a network (array of
// {type, params}). Loss layers become a separate `self.criterion`, not part of
// the forward Sequential.
function exportPytorch(net, className='Net') {
  if (!net || net.length===0) return '# empty network: add layers, then export';
  const body = net.filter(l=>!LOSS_LAYERS[l.type]);
  const loss = net.find(l=>LOSS_LAYERS[l.type]);

  // Layers with no one-line nn. equivalent ship as helper classes above the
  // model. They need math (the positional table) and F (the attention call).
  const helpers = ATTN_HELPER_SRC(net.map(l=>l.type));
  const head = helpers
    ? ['import math', 'import torch', 'import torch.nn as nn',
       'import torch.nn.functional as F', '', helpers.replace(/\n$/, '')]
    : ['import torch', 'import torch.nn as nn', ''];

  // Residual connections can't live in an nn.Sequential — emit named submodules
  // plus an explicit forward() that recreates the skip adds.
  if (body.some(l=>l.type==='Add')) {
    const L = [...head,
               `class ${className}(nn.Module):`, '    def __init__(self):', '        super().__init__()'];
    body.forEach((l,i)=>{ if (l.type!=='Add') L.push(`        self.l${i} = ${layerCtor(l.type, l.params)}`); });
    if (loss) L.push(`        self.criterion = ${layerCtor(loss.type, loss.params)}`);
    L.push('', '    def forward(self, x):', '        t0 = x');
    body.forEach((l,i)=>{
      if (l.type==='Add') {
        const k=parseInt(l.params.skip);
        L.push(`        t${i+1} = t${i} + t${Math.max(0,i-k)}    # residual: Add(skip=${k})`);
      } else {
        L.push(`        t${i+1} = self.l${i}(t${i})`);
      }
    });
    L.push(`        return t${body.length}`);
    return L.join('\n');
  }

  const L = [...head,
             `class ${className}(nn.Module):`, '    def __init__(self):',
             '        super().__init__()', '        self.net = nn.Sequential('];
  const staged = body.some(l => l.stage > 1);   // emit "# stage N" dividers when grouped
  let curStage = null;
  body.forEach(l => {
    if (staged && (l.stage||1)!==curStage) { curStage=l.stage||1; L.push(`            # ── stage ${curStage} ──`); }
    L.push(`            ${layerCtor(l.type, l.params)},`);
  });
  L.push('        )');
  if (loss) L.push(`        self.criterion = ${layerCtor(loss.type, loss.params)}`);
  L.push('', '    def forward(self, x):', '        return self.net(x)');
  return L.join('\n');
}

// Receptive field of one output pixel at layer `uptoIdx`, expressed in pixels
// of the ORIGINAL network input. Standard recurrence over every spatial layer
// (Conv2d / MaxPool2d / AvgPool2d); other layers leave the field unchanged.
function receptiveField(net, uptoIdx) {
  let rf=1, jump=1, start=0.5; // start = center of the first input pixel
  for (let i=0; i<=uptoIdx && i<net.length; i++) {
    const { type, params } = net[i];
    if (type==='Conv2d' || type==='MaxPool2d' || type==='AvgPool2d') {
      const k=parseInt(params.kernel_size), s=parseInt(params.stride);
      const pad = type==='Conv2d' ? parseInt(params.padding) : 0;
      start = start + ((k-1)/2 - pad) * jump;
      rf    = rf + (k-1) * jump;
      jump  = jump * s;
    }
  }
  return { size: rf, jump, start };
}

// Histogram counts of `data` into `bins` equal buckets over [lo, hi].
function distBins(data, lo, hi, bins=24) {
  const counts = new Array(bins).fill(0);
  const rng=(hi-lo)||1;
  for (let i=0;i<data.length;i++) {
    let b=Math.floor(((data[i]-lo)/rng)*bins);
    if (b<0) b=0; if (b>=bins) b=bins-1;
    counts[b]++;
  }
  return counts;
}

// Per-layer gradient magnitude (mean |∂L/∂y|) across a whole trace — the
// classic vanishing/exploding-gradient diagnostic. trace[i+1] is layer i.
function gradFlowData(trace, net) {
  const out=[];
  for (let i=0;i<net.length;i++) {
    const t=trace[i+1];
    if (!t || !t.grad) continue;
    let s=0; for (let j=0;j<t.grad.length;j++) s+=Math.abs(t.grad[j]);
    out.push({ type: net[i].type, mag: s/(t.grad.length||1) });
  }
  return out;
}

function predictParamCount(type, params) {
  try { const w=LAYER_DEFS[type].makeWeights(params); return countParams({type, weights:w}); }
  catch(e) { return null; }
}

// As the user types into a param input, preview the resulting shape/param-count
// change inline — no re-run needed.
function previewParam(idx, key, val, slot) {
  const s=(slot===undefined)?activeSlot:slot;
  const { network:net, trace:tr } = getSlot(s);
  const el=document.getElementById(`pp-${s}-${idx}`);
  if (!el || !net[idx]) return;
  const layer=net[idx];
  const v=isNaN(+val)||val.trim()===''?val:+val;
  const newParams={...layer.params, [key]:v};
  const t=tr[idx+1];
  const curOut=t?t.outShape:null;
  const inShape=t?t.inShape:null;
  let newOut=null; try { newOut=predictShape(layer.type, newParams, inShape); } catch(e) {}
  const oldPC=predictParamCount(layer.type, layer.params), newPC=predictParamCount(layer.type, newParams);
  if (!inShape) { el.style.display='block'; el.innerHTML=`<span class="pp-muted">▶ run forward to preview shape</span>`; return; }
  const same=curOut&&newOut&&curOut.join(',')===newOut.join(',');
  const shapeBit = newOut ? `out <span class="pp-old">[${curOut.join('×')}]</span> → <span class="pp-new${same?'':' pp-chg'}">[${newOut.join('×')}]</span>` : '';
  const pcBit = (oldPC!=null&&newPC!=null&&oldPC!==newPC) ? ` · params <span class="pp-old">${oldPC}</span>→<span class="pp-new pp-chg">${newPC}</span>` : '';
  if (!shapeBit && !pcBit) { el.style.display='none'; return; }
  el.style.display='block';
  el.innerHTML=shapeBit+pcBit;
}

