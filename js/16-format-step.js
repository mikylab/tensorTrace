// ══════════════════════════════════════════════
//  TENSOR FORMATTERS
// ══════════════════════════════════════════════
function fmtV(v) {
  if (!isFinite(v)) return 'nan';
  if (Math.abs(v)>=100) return v.toFixed(2);
  if (Math.abs(v)>=1)   return v.toFixed(4);
  return v.toFixed(5);
}

// A tensor value is colored by its ROLE (the block it lives in), not its sign,
// so red never collides with "negative" and green never collides with "output".
// role: 'weight' → purple, 'grad' → amber, anything else → data green.
function colorV(v, role) {
  const s=fmtV(v);
  const hue = role==='weight' ? 'num-weight' : role==='grad' ? 'num-grad' : 'num-data';
  let cls = 'num '+hue;
  if (Math.abs(v)<1e-6) cls+=' is-zero';
  else if (v<0) cls+=' is-neg';
  return `<span class="${cls}">${s}</span>`;
}

// Plain-English description of a tensor's rank/axes, for the readout header.
// role: 'activation' (default) or 'weight' — changes how 4-D / 2-D axes are named.
function rankLabel(shape, role) {
  switch (shape.length) {
    case 1: return shape[0]===1 ? 'scalar' : 'vector';
    case 2: return role==='weight' ? '2-D weights · out × in' : '2-D · batch × features';
    case 3: return '3-D tensor';
    case 4: return role==='weight' ? '4-D weights · out × in × kₕ × kᵥᵥ' : '4-D feature map · batch × channels × height × width';
    default: return shape.length+'-D tensor';
  }
}
// Gradients are often tiny — format with exponent so they don't all round to
// 0.00000, which made the backward readout look empty.
function fmtGradV(v){
  if(!isFinite(v)) return 'nan';
  const a=Math.abs(v);
  if(a===0) return '0';
  if(a<1e-3 || a>=1e5) return v.toExponential(1);
  if(a>=100) return v.toFixed(2);
  if(a>=1) return v.toFixed(3);
  return v.toFixed(4);
}
function colorGrad(v){
  let cls='num num-grad';
  if(Math.abs(v)<1e-12) cls+=' is-zero';
  else if(v<0) cls+=' is-neg';
  return `<span class="${cls}">${fmtGradV(v)}</span>`;
}

let _tbid=0, _expandTensors=false;
// Collapse a tall numeric body to a short peek with a show-all toggle, so an
// opened tensor is a couple of lines — not a wall you scroll past.
function tensorBody(rows, note){
  const lines=rows.length;
  const inner=(note?note:'')+rows.join('');
  if (lines<=3 || _expandTensors) return `<div class="tensor-body">${inner}</div>`;
  const id='tb'+(_tbid++);
  return `<div class="tensor-body collapsed" id="${id}" data-rows="${lines}">${inner}<div class="tb-fade"></div></div>`+
    `<button class="tb-toggle" onclick="toggleTensorBody('${id}',this)">show all ${lines} rows ▾</button>`;
}
function toggleTensorBody(id, btn){
  const el=document.getElementById(id); if(!el) return;
  const collapsed=el.classList.toggle('collapsed');
  btn.textContent = collapsed ? `show all ${el.dataset.rows} rows ▾` : 'show less ▴';
}
function fmtTensor(data, shape, role) {
  if (!data||!shape) return '<div class="tensor-display">(no tensor)</div>';
  const arr=Array.from(data);
  const nEl=arr.length;
  const head=`<div class="tensor-shape">[${shape.join(' × ')}] · ${rankLabel(shape, role)} · ${nEl.toLocaleString()} value${nEl===1?'':'s'} · float32</div>`;
  const rows=[]; let note='';

  if (shape.length===1) {
    rows.push(`<div class="tensor-row">[${arr.map(v=>colorV(v, role)).join(', ')}]</div>`);

  } else if (shape.length===2) {
    const [R,C]=shape;
    for (let i=0;i<Math.min(R,8);i++) {
      rows.push(`<div class="tensor-row"><span class="tv-label">[${i}]</span>[${arr.slice(i*C,(i+1)*C).map(v=>colorV(v, role)).join(', ')}]</div>`);
    }
    if (R>8) rows.push(`<div class="tv-label">  … ${R-8} more rows</div>`);

  } else if (shape.length===4) {
    const [B,C,H,W]=shape;
    const shownC=Math.min(C,3);
    if (role!=='weight')
      note=`<div class="tensor-note">Raw values can't show 2-D structure, so this is a numeric peek (batch 0, ${shownC===C?`all ${C} channel${C===1?'':'s'}`:`first ${shownC} of ${C} channels`}). See the spatial heatmaps below for the full picture.</div>`;
    for (let b=0;b<Math.min(B,1);b++) {
      for (let c=0;c<shownC;c++) {
        rows.push(`<div class="tv-label">batch[${b}] ch[${c}]:</div>`);
        for (let h=0;h<Math.min(H,5);h++) {
          const s=((b*C+c)*H+h)*W;
          rows.push(`<div class="tensor-row">  [${arr.slice(s,s+Math.min(W,8)).map(v=>colorV(v, role)).join(', ')}${W>8?' …':''}]</div>`);
        }
        if (H>5) rows.push(`<div class="tv-label">  … ${H-5} more rows</div>`);
      }
      if (C>shownC) rows.push(`<div class="tv-label">… ${C-shownC} more channels</div>`);
    }
  } else {
    rows.push(`<div class="tensor-row">[${arr.slice(0,16).map(v=>colorV(v, role)).join(', ')}${arr.length>16?' …':''}]</div>`);
  }
  return `<div class="tensor-display">${head}${tensorBody(rows, note)}</div>`;
}

function shapeStr(shape) { return shape?`[${shape.join('×')}]`:''; }

// ══════════════════════════════════════════════
//  STEP CONTROLS
// ══════════════════════════════════════════════
function moveStep(dir) {
  if (trace.length<2) return;
  const next=currentStep+dir;
  if (next>=0 && next<network.length) selectNode(next);
}

// ── Run + step keyboard shortcuts and auto-run ──────────────────────────────
let autoRun=false;
let _autoRunTimer=null;
function toggleAutoRun() {
  autoRun=!autoRun;
  const b=document.getElementById('autoRunBtn');
  if (b) { b.classList.toggle('on', autoRun); b.textContent = autoRun?'⟳ Auto-run: on':'⟳ Auto-run: off'; }
  setStatus(autoRun?'auto-run on: edits re-run automatically':'auto-run off', false);
  if (autoRun) scheduleAutoRun();
}
// Re-run shortly after a structural/param edit, so you don't keep hitting Run.
// Debounced, and suppressed during batch builds (presets / import).
function scheduleAutoRun() {
  if (!autoRun || _suppressLog || network.length===0) return;
  clearTimeout(_autoRunTimer);
  _autoRunTimer=setTimeout(()=>{ compareMode?runBoth():runForward(); }, 250);
}
// Run on Shift+Enter / Ctrl+Enter (Jupyter-style); step layers with ← / →.
function handleGlobalKey(e) {
  // A modal (walkthrough / zoom / import) owns the keyboard while it's open.
  if (document.querySelector('.modal-overlay.open')) return;
  const tag=(e.target.tagName||'').toLowerCase();
  const typing=tag==='input'||tag==='textarea'||tag==='select';
  if ((e.key==='Enter') && (e.shiftKey||e.ctrlKey||e.metaKey)) {
    e.preventDefault();
    if (e.target && e.target.blur) e.target.blur();   // commit any pending param edit first
    compareMode?runBoth():runForward();
    return;
  }
  if (typing) return;                                  // don't hijack arrows while editing a field
  if (e.key==='ArrowRight'||e.key==='ArrowDown') { e.preventDefault(); moveStep(1); }
  else if (e.key==='ArrowLeft'||e.key==='ArrowUp') { e.preventDefault(); moveStep(-1); }
}
document.addEventListener('keydown', handleGlobalKey);
function updateStepIndicator() {
  document.getElementById('stepIndicator').innerHTML =
    trace.length>1 ? `<strong>${currentStep+1}</strong>/${network.length} · ${network[currentStep]?.type||''}` : '–';
}

