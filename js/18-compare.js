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
  return [...inShape]; // shape-preserving layers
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
    default:                return `nn.${type}()`;
  }
}

// Generate a complete, runnable nn.Module class from a network (array of
// {type, params}). Loss layers become a separate `self.criterion`, not part of
// the forward Sequential.
function exportPytorch(net, className='Net') {
  if (!net || net.length===0) return '# empty network: add layers, then export';
  const body = net.filter(l=>!LOSS_LAYERS[l.type]);
  const loss = net.find(l=>LOSS_LAYERS[l.type]);

  // Residual connections can't live in an nn.Sequential — emit named submodules
  // plus an explicit forward() that recreates the skip adds.
  if (body.some(l=>l.type==='Add')) {
    const L = ['import torch', 'import torch.nn as nn', '',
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

  const L = ['import torch', 'import torch.nn as nn', '',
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

