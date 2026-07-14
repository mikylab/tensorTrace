// ══════════════════════════════════════════════
//  NEXT-LAYER GUIDANCE  +  DATA-FLOW FILMSTRIP
// ══════════════════════════════════════════════

// Best-effort input shape WITHOUT building a full tensor (used for suggestions).
function peekInputShape() {
  try {
    if (inputMode==='manual')
      return document.getElementById('manualShape').value.split(',').map(x=>parseInt(x.trim())).filter(n=>!isNaN(n));
    if (inputMode==='image')
      return imageData ? [1, imageChannel==='rgb'?3:1, imageData.H, imageData.W] : null;
    return document.getElementById('inputShape').value.split(',').map(x=>parseInt(x.trim())).filter(n=>!isNaN(n));
  } catch(e) { return null; }
}

// Shape after the last layer — from the live trace if available, else predicted by
// chaining predictShape from the input. Returns null if it can't be determined.
function currentFlowShape() {
  if (trace.length>1) return trace[trace.length-1].outShape;
  let s=peekInputShape();
  if (!s || !s.length) return null;
  for (const l of network) { s=predictShape(l.type, l.params, s); if (!s) return null; }
  return s;
}

// What layer usually comes next, given the last layer + the current tensor rank.
function suggestNext() {
  const shape=currentFlowShape();
  const rank=shape?shape.length:null;
  const last=network.length?network[network.length-1].type:null;
  const g=last?LAYER_DEFS[last].group:null;
  return suggestNextFor(last, g, rank);
}

// Pure decision core (no DOM / globals) so it can be unit-tested:
//   last : type of the final layer (or null if the network is empty)
//   g    : that layer's palette group (or null)
//   rank : rank of the current output tensor (4 = spatial, 2 = vector, null = unknown)
// Returns { chips:[{type,why}], warn }.
function suggestNextFor(last, g, rank) {
  const chips=[]; const add=(type,why)=>chips.push({type,why});
  let warn=null;

  if (g==='Loss')
    return {chips:[], warn:'This network already ends in a loss (a single scalar). Insert layers before it, or hit ▶ Run Forward.'};

  if (!last) {
    if (rank===4) { add('Conv2d','detect spatial patterns in the image'); add('Flatten','or flatten the image into a vector first'); }
    else { add('Linear','start with a learnable transform'); }
  } else if (rank===4 || (rank===null && g==='Conv')) {
    // still a spatial [B,C,H,W] tensor
    if (last==='Conv2d') { add('ReLU','add a nonlinearity after the conv'); add('MaxPool2d','halve the spatial size, keep the strongest activations'); add('Conv2d','stack another conv for deeper features'); }
    else if (g==='Conv') { add('Conv2d','convolve the pooled maps'); add('Flatten','bridge to the dense classifier head'); add('ReLU','add a nonlinearity'); }
    else { add('Conv2d','more spatial feature extraction'); add('MaxPool2d','downsample'); add('Flatten','prepare for Linear layers'); }
    if (rank===4) warn='A Linear layer can\'t take this 4-D tensor directly. Drop in a Flatten before any Linear, or it will error on Run.';
  } else {
    // vector / dense regime ([B, N])
    if (last==='Linear') { add('ReLU','nonlinearity between Linear layers'); add('BatchNorm1d','stabilize the activations'); add('Dropout','regularize'); add('Linear','another fully-connected layer'); }
    else if (last==='Flatten') { add('Linear','classify the flattened features'); }
    else if (g==='Activation') { add('Linear','the next dense transform'); if (last!=='Softmax') add('Softmax','turn logits into class probabilities'); }
    else { add('Linear','a dense transform'); }
    if (last!=='Softmax') add('CrossEntropyLoss','classification loss on the logits');
  }
  const seen=new Set();
  return { chips: chips.filter(c=>!seen.has(c.type)&&seen.add(c.type)).slice(0,5), warn };
}

function renderSuggestions() {
  const bar=document.getElementById('suggestBar');
  if (!bar) return;
  if (compareMode) { bar.style.display='none'; return; }
  const {chips,warn}=suggestNext();
  if (!chips.length && !warn) { bar.style.display='none'; return; }
  bar.style.display='block';
  const chipHtml=chips.map(c=>{
    const def=LAYER_DEFS[c.type];
    return `<div class="suggest-chip" onclick="addSuggested('${c.type}')" title="${escapeHtml(c.type)}: ${escapeHtml(c.why)}">
      <span class="sc-dot" style="background:${def.color}"></span>${c.type}
      <span class="sc-why">${escapeHtml(c.why)}</span></div>`;
  }).join('');
  const headTail = network.length ? `: what usually follows ${network[network.length-1].type}` : '';
  bar.innerHTML=`<div class="suggest-head">＋ suggested next layer${headTail} (click to add)</div>
    <div class="suggest-chips">${chipHtml}</div>${warn?`<div class="suggest-warn">⚠ ${escapeHtml(warn)}</div>`:''}`;
}
function addSuggested(type) { addLayer(type); }

// Vertical dataflow lane: one thumbnail row per layer, positioned to align
// with that layer's canvas block (so scrolling the canvas and reading the
// matching tensor is one glance, not a lookup). Row click selects the layer
// (same as clicking its canvas block); the small expand icon opens the
// existing enlarge/concept-card modal (openWalk), unchanged.
function renderDataflowLane() {
  const lane=document.getElementById('dataflowLane');
  const body=document.getElementById('dataflowLaneBody');
  const inputRow=document.getElementById('dataflowInputRow');
  const spacer=document.getElementById('dataflowSpacer');
  if (!lane || !body || !inputRow || !spacer) return;
  const show = dataflowOn && !compareMode && trace.length>=2;
  document.documentElement.style.setProperty('--dataflow-w', show ? (dataflowWidth+'px') : '0px');
  // Scope the taller-node rule to when the lane is actually visible, so the
  // default (lane off) canvas keeps its compact block heights.
  document.querySelector('.workspace')?.classList.toggle('has-dataflow', show);
  if (!show) {
    body.innerHTML=''; inputRow.innerHTML='';
    // Drop any per-node heights we set for thumbnail alignment, so cards return
    // to their natural compact size when the lane is off.
    document.querySelectorAll('#dropZone .net-node').forEach(n=>{ n.style.minHeight=''; });
    const c=document.querySelector('.network-canvas'); if (c) c.style.paddingTop='';
    return;
  }

  // The per-layer track must start level with the canvas's first block, which
  // sits below the toolbar + the canvas's own 14px top padding. The pinned
  // input row now lives ABOVE this spacer (level with the top bar, filling what
  // used to be dead space); the spacer absorbs whatever offset the input row
  // doesn't, so the track below still lines up with the blocks. Height is set
  // after the input row is painted (below), since it depends on that row's size.
  const toolbar=document.querySelector('.canvas-toolbar');
  const toolbarH = toolbar ? toolbar.getBoundingClientRect().height : 0;
  const canvasEl=document.querySelector('.network-canvas');
  const nodes=[...document.querySelectorAll('#dropZone .net-node')];

  const cells=[];
  for (let ti=0; ti<trace.length; ti++) {
    const t=trace[ti];
    const isInput = ti===0;
    const layerIdx = ti-1;                       // -1 for the raw input
    const name = isInput ? (inputMode==='image'?'image':'input') : network[layerIdx].type;
    const color = isInput ? 'var(--muted)' : (LAYER_DEFS[network[layerIdx].type]?.color||'var(--muted)');
    cells.push({ name, shape:t.outShape, data:t.xOut, layerIdx, isInput, color });
  }

  // Pinned input header — there's no canvas block to align it with, so it sits
  // at the very top of the lane, level with the toolbar, and doesn't scroll
  // with the track below it.
  const inputCell=cells[0];
  // Paint the actual input tensor/image here (not a placeholder dot), matching the
  // per-layer rows below — so the raw input reads at a glance like every other stage.
  inputRow.innerHTML=`<div class="df-name"><span class="df-dot" style="background:${inputCell.color}"></span>${escapeHtml(inputCell.name)}</div>
    <canvas></canvas>
    <div class="df-shape">${inputCell.shape.join('×')}</div>`;
  inputRow.title=`${escapeHtml(inputCell.name)} [${inputCell.shape.join('×')}] · double-click to enlarge & view concept`;
  inputRow.ondblclick=()=>openWalk(0);
  const inCanvas=inputRow.querySelector('canvas');
  if(inCanvas){ paintFlowThumb(inCanvas, inputCell); sizeFlowCanvas(inCanvas, inputCell.shape); }

  // Now that the input row has its real height, seat the canvas's first block
  // BELOW it: grow the canvas top padding so a tall input thumbnail (big image
  // on a wide lane) can't overlap the first block's row. The spacer then absorbs
  // whatever offset the input row doesn't, so the track still lines up 1:1.
  const inputH = inputRow.getBoundingClientRect().height;
  const padTop = Math.max(14, Math.ceil(inputH - toolbarH));
  canvasEl.style.paddingTop = padTop + 'px';
  const trackTop = toolbarH + padTop;                 // == max(toolbarH+14, inputH)
  spacer.style.height = Math.max(0, trackTop - inputH) + 'px';

  // Measured only now — after the input row's real content has set its
  // final height, since that height pushes the body (a flex sibling) down.
  const laneTop=body.getBoundingClientRect().top;

  let maxBottom=0;
  let html='<div class="dataflow-lane-track" id="dataflowTrack">';
  // First pass: grow each card just enough to seat its (aspect-sized) thumbnail,
  // so the lane row and its canvas block still line up one-to-one. Done before we
  // measure tops/heights below, since a taller card pushes the ones after it down.
  cells.forEach(c=>{
    if (c.isInput) return;
    const node=nodes[c.layerIdx];
    if (!node) return;
    const {dh}=flowThumbDims(c.shape);
    node.style.minHeight = (dh + DF_LABEL_H) + 'px';
  });
  cells.forEach((c,i)=>{
    if (c.isInput) return;   // rendered separately as the pinned header above
    const node=nodes[c.layerIdx];
    if (!node) return;   // trace/canvas momentarily out of sync mid-render; skip, next render call fixes it
    const top = node.getBoundingClientRect().top - laneTop + canvasEl.scrollTop;
    const height = node.getBoundingClientRect().height;
    maxBottom = Math.max(maxBottom, top+height);
    const active = c.layerIdx===currentStep;
    const {dw,dh}=flowThumbDims(c.shape);
    html+=`<div class="df-row${active?' active':''}" style="top:${top}px;height:${height}px;" onclick="selectNode(${c.layerIdx},activeSlot)" ondblclick="event.stopPropagation();openWalk(${i})" title="${escapeHtml(c.name)} [${c.shape.join('×')}] · double-click to enlarge">
      <div class="df-name"><span class="df-dot" style="background:${c.color}"></span>${escapeHtml(c.name)}</div>
      <canvas style="width:${dw}px;height:${dh}px"></canvas>
      <div class="df-shape">${c.shape.join('×')}</div>
    </div>`;
  });
  html+='</div>';
  body.innerHTML=html;
  document.getElementById('dataflowTrack').style.height=maxBottom+'px';
  body.scrollTop=canvasEl.scrollTop;
  setTimeout(()=>{
    // paintFlowThumb → fitThumb leaves its own inline size; re-assert the
    // lane's aspect-correct box (already on the element from the HTML above) so
    // the thumbnail scales with the lane width.
    const canvases=body.querySelectorAll('.df-row canvas');
    cells.slice(1).forEach((c,i)=>{
      if (!canvases[i]) return;
      paintFlowThumb(canvases[i], c);
      sizeFlowCanvas(canvases[i], c.shape);
    });
  },0);
}
// Long edge (px) of a lane thumbnail. Name sits above and shape below, so the
// thumbnail FILLS the lane width (minus the row's own padding) — the lane width
// (draggable) is the single size knob. Capped so a very wide lane can't blow the
// thumbnail (and its card) up past readable.
const DF_ROW_PAD=20;         // row left/right inset + padding the canvas can't use
const DF_LABEL_H=40;         // vertical room for the name row + shape row + gaps
function dfThumbLong(){ return Math.max(56, Math.min(180, dataflowWidth - DF_ROW_PAD)); }
// Display size of a thumbnail canvas, aspect-preserved from the tensor's H×W so
// spatial (conv) planes read as big squares while thin 1-D activations stay short.
function flowThumbDims(shape){
  let H, W;
  if (shape.length===4)      { H=shape[2]; W=shape[3]; }
  else if (shape.length===2) { H=shape[0]; W=shape[1]; }
  else                       { H=1; W=shape[shape.length-1]||1; }
  if (!H||!W) { H=1; W=1; }
  const LONG=dfThumbLong(), MIN=14, ar=W/H;
  return W>=H ? {dw:LONG, dh:Math.max(MIN, Math.round(LONG/ar))}
              : {dh:LONG, dw:Math.max(MIN, Math.round(LONG*ar))};
}
function sizeFlowCanvas(cvs, shape){
  const {dw,dh}=flowThumbDims(shape);
  cvs.style.width=dw+'px'; cvs.style.height=dh+'px';
}
function clamp255(v) { return v<0?0:(v>255?255:Math.round(v)); }

// Paint one filmstrip tile. 4-D → channel-0 heatmap (or RGB for the input image);
// 2-D → the [B×N] activation grid as a heatmap; everything fits a ~48px box.
function paintFlowThumb(cvs, c) {
  const sh=c.shape; const data=c.data; let H, W, base=0;
  if (sh.length===4) {
    const [,C,h,w]=sh; H=h; W=w;
    if (c.isInput && C>=3) { paintRGBThumb(cvs, data, C, h, w); return; }
    base=(c.chan||0)*h*w;          // which channel plane to paint (default 0)
  } else if (sh.length===2) { H=sh[0]; W=sh[1]; }
  else { H=1; W=data.length; }
  if (!H||!W) { H=1; W=Math.max(1,data.length); }
  cvs.width=W; cvs.height=H;
  let mn=Infinity, mx=-Infinity; const n=H*W;
  for (let i=0;i<n;i++) { const v=data[base+i]; if (v<mn) mn=v; if (v>mx) mx=v; }
  const ctx=cvs.getContext('2d'); const id=ctx.createImageData(W,H); const rng=(mx-mn)||1;
  for (let p=0;p<n;p++) {
    const v=(data[base+p]-mn)/rng, i=p*4;
    id.data[i]  =clamp255(v<0.5?0:(v-0.5)*2*255);
    id.data[i+1]=clamp255(v<0.5?v*2*255:255-(v-0.5)*2*255);
    id.data[i+2]=clamp255(v<0.5?255-v*2*255:0);
    id.data[i+3]=255;
  }
  ctx.putImageData(id,0,0);
  fitThumb(cvs, W, H);
}
function paintRGBThumb(cvs, data, C, H, W) {
  cvs.width=W; cvs.height=H;
  const ctx=cvs.getContext('2d'); const id=ctx.createImageData(W,H); const n=H*W;
  for (let p=0;p<n;p++) {
    const i=p*4;
    id.data[i]  =clamp255(data[p]*255);
    id.data[i+1]=clamp255(data[n+p]*255);
    id.data[i+2]=clamp255(data[2*n+p]*255);
    id.data[i+3]=255;
  }
  ctx.putImageData(id,0,0);
  fitThumb(cvs, W, H);
}
// Scale the canvas display box to ~80px on its long edge, preserving aspect.
function fitThumb(cvs, W, H) {
  const MAX=80, MIN=16; const ar=W/H;
  let dw, dh;
  if (W>=H) { dw=MAX; dh=Math.max(MIN, Math.round(MAX/ar)); }
  else      { dh=MAX; dw=Math.max(MIN, Math.round(MAX*ar)); }
  cvs.style.width=dw+'px'; cvs.style.height=dh+'px';
}

// ══════════════════════════════════════════════
//  LAYER WALKTHROUGH LIGHTBOX
//  Enlarges a filmstrip stage and lets you step through the whole pipeline,
//  pairing the big picture with a teaching-level explanation of the layer.
// ══════════════════════════════════════════════
let _walkTi=-1, _walkEsc=null;

// Build the same cell metadata renderFlowStrip uses, for a given trace index.
function walkCell(ti) {
  const t=trace[ti]; if (!t) return null;
  const isInput=ti===0, layerIdx=ti-1;
  const name=isInput ? (inputMode==='image'?'image':'input') : network[layerIdx].type;
  return { name, shape:t.outShape, data:t.xOut, layerIdx, isInput };
}

function openWalk(ti) {
  if (trace.length<2) return;
  _walkTi=Math.max(0, Math.min(ti, trace.length-1));
  document.getElementById('walkModal').classList.add('open');
  _walkEsc=e=>{
    if (e.key==='Escape') closeWalk();
    else if (e.key==='ArrowRight'||e.key==='ArrowDown') { e.preventDefault(); walkStep(1); }
    else if (e.key==='ArrowLeft'||e.key==='ArrowUp')   { e.preventDefault(); walkStep(-1); }
  };
  document.addEventListener('keydown', _walkEsc);
  renderWalk();
}
function closeWalk() {
  document.getElementById('walkModal').classList.remove('open');
  if (_walkEsc) { document.removeEventListener('keydown', _walkEsc); _walkEsc=null; }
}
function walkStep(d) {
  const ni=_walkTi+d;
  if (ni<0||ni>=trace.length) return;
  _walkTi=ni; renderWalk();
}

// Paint a filmstrip cell large (reuses the thumb painter, then upscales the box).
function paintWalkCanvas(cvs, c, maxPx) {
  paintFlowThumb(cvs, c);                 // fills internal pixels (+ sets 80px box)
  const W=cvs.width, H=cvs.height, ar=W/H;
  let dw, dh;
  if (W>=H) { dw=maxPx; dh=Math.round(maxPx/ar); }
  else      { dh=maxPx; dw=Math.round(maxPx*ar); }
  cvs.style.width=dw+'px'; cvs.style.height=dh+'px';
}

function renderWalk() {
  const c=walkCell(_walkTi); if (!c) { closeWalk(); return; }
  const type=c.isInput ? 'input' : c.name;
  const concept=CONCEPTS[type];
  const isLast=!c.isInput && c.layerIdx===network.length-1;

  document.getElementById('walkTitle').textContent=c.isInput ? `Input: ${c.name}` : c.name;
  document.getElementById('walkSub').textContent=`stage output [${c.shape.join('×')}]`;

  // Big visual.
  const cvs=document.getElementById('walkCanvas');
  paintWalkCanvas(cvs, c, 360);

  // Legend: meaningful for a heatmap; the RGB input is true color, so hide it.
  const isRGB=c.isInput && c.shape.length===4 && c.shape[1]>=3;
  const legend=document.getElementById('walkLegend');
  if (isRGB) { legend.style.display='none'; }
  else {
    legend.style.display='';
    let mn=Infinity, mx=-Infinity;
    for (let i=0;i<c.data.length;i++){ const v=c.data[i]; if(v<mn)mn=v; if(v>mx)mx=v; }
    document.getElementById('walkMin').textContent=isFinite(mn)?mn.toFixed(2):'low';
    document.getElementById('walkMax').textContent=isFinite(mx)?mx.toFixed(2):'high';
  }

  // Concept card. On the final stage, lead with the decoded prediction.
  const box=document.getElementById('walkConcept');
  const isFinalStage = _walkTi===trace.length-1;
  const predHTML = isFinalStage ? predictionBannerHTML(trace[trace.length-1]) : '';
  if (concept) {
    let expect=concept.expect;
    if (type==='Linear' && isLast) expect='These are the final class scores (logits), and the brightest cell is the predicted class. '+expect;
    box.innerHTML=predHTML+
      `<div class="wc-is">${escapeHtml(concept.is)}</div>`+
      `<div class="wc-block"><div class="wc-h">What it does</div><div class="wc-body">${escapeHtml(concept.does)}</div></div>`+
      `<div class="wc-block"><div class="wc-h">What you're looking at</div><div class="wc-body">${escapeHtml(expect)}</div></div>`+
      (concept.knobs?`<div class="wc-block"><div class="wc-h">What you can change</div><div class="wc-body">${escapeHtml(concept.knobs)}</div></div>`:'')+
      (c.isInput?'':`<div class="wc-block"><div class="wc-h">Tip</div><div class="wc-body">Open this layer in the side panel for the live, stats-based readout and the exact math.</div></div>`);
  } else {
    box.innerHTML=predHTML+`<div class="wc-is">${escapeHtml(c.name)}</div>`;
  }

  // Nav state + counter.
  document.getElementById('walkCount').textContent=`${_walkTi+1} / ${trace.length} · ${c.isInput?'input':'layer '+c.layerIdx}`;
  document.getElementById('walkPrev').disabled=_walkTi<=0;
  document.getElementById('walkNext').disabled=_walkTi>=trace.length-1;

  // Keep the side panel in sync with the stage being viewed.
  if (!c.isInput) selectNode(c.layerIdx);
}

// ══════════════════════════════════════════════
//  STATUS
// ══════════════════════════════════════════════
function updateStatus() {
  document.getElementById('sbLayers').textContent=`layers: ${network.length}`;
  if (trace.length>1) {
    const last=trace[trace.length-1];
    document.getElementById('sbShape').innerHTML=`<span style="color:var(--c-shape)">out: [${last.outShape.join('×')}]</span>`;
  } else document.getElementById('sbShape').innerHTML='';
}

function setStatus(msg, isErr) {
  document.getElementById('sbStatus').innerHTML=
    `<span class="${isErr?'sb-err':'sb-ok'}">●</span> ${msg}`;
}

