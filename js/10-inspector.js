// ══════════════════════════════════════════════
//  INSPECTOR
// ══════════════════════════════════════════════
function setTab(tab) {
  currentTab=tab;
  document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
  document.getElementById(`tab-${tab}`).classList.add('active');
  renderInspector();
}

// Re-render the inspector WITHOUT losing scroll position — used by in-place
// heatmap/ledger interactions (click a cell, step a channel) so the view doesn't
// jump to the top and the pixel you're aiming at stays under the cursor.
function renderInspectorKeepScroll(){
  const body=document.getElementById('inspectorBody');
  const top=body?body.scrollTop:0;
  renderInspector();
  const nb=document.getElementById('inspectorBody');
  if(nb) nb.scrollTop=top;
}
function renderInspector() {
  _chmLast=null;                 // any re-render rebuilds the heatmap → invalidate the hover cache
  const body=document.getElementById('inspectorBody');
  // MODEL tab — whole-network views, independent of which layer is selected:
  // gradient flow across all layers + the optimizer that updates every layer.
  if (currentTab==='model') { renderModelTab(body); return; }
  // TRAIN tab — fit an auto-generated task and watch the loss/accuracy curve.
  if (currentTab==='train') { renderTrainTab(body); return; }
  // LAYER tab — the per-layer walkthrough.
  // Compare mode renders both slots side by side (editing a param clears the trace).
  if (compareMode) {
    if (currentStep<0) { body.innerHTML=`<div class="empty-inspector"><div class="empty-icon">⊡</div><div>Select a layer to compare</div></div>`; return; }
    renderCompareTensor(body, currentStep);
    return;
  }
  if (trace.length===0||currentStep<0) {
    body.innerHTML=`<div class="empty-inspector"><div class="empty-icon">⊡</div><div>Run the forward pass, then click a layer to walk through it</div></div>`;
    return;
  }
  const t=trace[currentStep+1];
  const layer=network[currentStep];
  if (!t||!layer) { body.innerHTML=`<div class="empty-inspector"><div>Select a layer</div></div>`; return; }
  const def=LAYER_DEFS[layer.type];
  renderLayerWalkthrough(body,t,layer,def);
  appendNarrative(body,t,layer,def);
}

// DETAILS tab — the whole-network gradient-flow view plus the selected layer's
// reference material (raw Tensors + PyTorch code), relocated out of the per-layer
// LAYER flow. (The optimizer that consumes those gradients lives in each layer's
// Update beat, where you can see its effect on that layer's weights.)
function renderModelTab(body) {
  const flow=flowChartHTML();
  // The currently selected layer (if any) — Tensors and PyTorch are per-layer
  // reference material, relocated here out of the LAYER flow.
  const t = (currentStep>=0) ? trace[currentStep+1] : null;
  const layer = (currentStep>=0) ? network[currentStep] : null;
  const def = layer ? LAYER_DEFS[layer.type] : null;
  const noSel = '<div class="insp-note">Select a layer to see its tensors and PyTorch code.</div>';
  let tensorsBody, codeBody;
  if (t && layer && def) {
    _expandTensors=true;               // this tab is a place to actually read them
    tensorsBody = tensorReadoutsHTML(t, layer);
    _expandTensors=false;
    codeBody = codeBlocksHTML(t, layer, def);
  } else {
    tensorsBody = noSel;
    codeBody = noSel;
  }
  const layerTag = layer ? ` · ${layer.type} (layer ${currentStep+1})` : '';
  body.innerHTML=`
    <div class="model-head">
      <span class="mh-title">Details</span>
      <span class="mh-sub">whole-model gradient flow, plus the selected layer's raw tensors and code</span>
    </div>
    ${tphase('netflow','Gradient flow','mean |∂L/∂y| per layer',
       flow || '<div class="insp-note">Run a forward pass with a loss layer to see how the gradient signal flows back across the network. Each layer\'s own weight update is in its <b>Update</b> beat on the Layer tab.</div>', 'var(--c-grad)')}
    ${tphase('tensors','Tensors','the raw numbers, in full'+layerTag, tensorsBody, 'var(--border2)')}
    ${tphase('code','PyTorch','the code for this layer'+layerTag, codeBody, 'var(--border2)')}`;
}

// Comparison inspector (Phase 3): slot A vs slot B for the same layer index.
function renderCompareTensor(body, idx) {
  const A=getSlot(0), B=getSlot(1);
  const la=A.network[idx], lb=B.network[idx];
  const ta=A.trace[idx+1], tb=B.trace[idx+1];
  const headType=(la&&lb&&la.type!==lb.type) ? `${la?la.type:'none'} vs ${lb?lb.type:'none'}` : (la?la.type:(lb?lb.type:'none'));

  // Stats rows
  const sa=ta?computeStats(ta,la):null;
  const sb=tb?computeStats(tb,lb):null;
  const rows=[];
  const fmtShape=s=>s?`[${s.join('×')}]`:'n/a';
  const num=(v,d=3)=>v===undefined||v===null||!isFinite(v)?'n/a':v.toFixed(d);
  function row(label, av, bv, delta, hi) {
    rows.push(`<tr${hi?' class="cmp-hi"':''}><td class="cmp-k">${label}</td><td>${av}</td><td>${bv}</td><td class="cmp-d">${delta}</td></tr>`);
  }
  const shA=sa?sa.shapeAfter:null, shB=sb?sb.shapeAfter:null;
  const shapeDiff = shA&&shB && shA.join(',')!==shB.join(',');
  row('out shape', fmtShape(shA), fmtShape(shB),
      shapeDiff?(shB&&shA&&(shB.reduce((a,b)=>a*b,1)<shA.reduce((a,b)=>a*b,1))?'▼ smaller':'▲ larger'):'same', shapeDiff);
  if (sa&&sb) {
    const pct=(a,b)=>{ if(a===0) return b===0?'0%':'n/a'; const d=(b-a)/Math.abs(a)*100; return (d>=0?'+':'')+d.toFixed(1)+'%'; };
    const meanHi=Math.abs(sb.mean-sa.mean)>Math.abs(sa.mean)*0.1+1e-6;
    row('mean activation', num(sa.mean), num(sb.mean), pct(sa.mean,sb.mean), meanHi);
    row('std', num(sa.std), num(sb.std), pct(sa.std,sb.std), false);
    const dpa=Math.round(sa.deadFraction*100), dpb=Math.round(sb.deadFraction*100);
    row('dead neurons', dpa+'%', dpb+'%', (dpb-dpa>=0?'+':'')+(dpb-dpa)+'pp', Math.abs(dpb-dpa)>=5);
    const pcHi=sa.paramCount!==sb.paramCount;
    row('param count', sa.paramCount, sb.paramCount, pct(sa.paramCount,sb.paramCount), pcHi);
  }

  // Param diff line
  let paramDiff='';
  if (la&&lb&&la.type===lb.type) {
    const diffs=Object.keys(la.params).filter(k=>String(la.params[k])!==String(lb.params[k]))
      .map(k=>`${k}: ${la.params[k]} → ${lb.params[k]}`);
    if (diffs.length) paramDiff=`<div class="cmp-paramdiff">changed: ${diffs.join(' · ')}</div>`;
  }

  // Per-slot column: output tensor + (if 4D) output feature maps and input
  // spatial view, then that slot's own narrative blurb.
  const col=(tag, t, layer, net)=>{
    if (!t) return `<div class="insp-label">SLOT ${tag}</div><div class="tensor-display">(not run / absent)</div>`;
    const is4D=t.outShape.length===4, in4D=t.inShape&&t.inShape.length===4;
    let narr='';
    const def=layer?LAYER_DEFS[layer.type]:null;
    if (def&&def.narrative) {
      try { const txt=def.narrative(layer.params, computeStats(t,layer), buildCtxFor(net, idx)); if (txt) narr=`<div class="narrative-panel">${escapeHtml(txt)}</div>`; }
      catch(e){}
    }
    return `
      <div class="insp-label">SLOT ${tag} output ${fmtShape(t.outShape)}</div>
      ${fmtTensor(t.xOut, t.outShape)}
      ${in4D?`<div class="insp-label sc-in" style="margin-top:8px;">▸ INPUT to ${headType}</div><div class="spatial-grid" id="cmpIn${tag}"></div>`:''}
      ${is4D?`<div class="insp-label sc-out" style="margin-top:8px;">▸ OUTPUT of ${headType}</div><div class="spatial-grid" id="cmpFmap${tag}"></div>`:''}
      ${narr}`;
  };

  body.innerHTML=`
    <div class="cmp-banner"><span class="cmp-dot a"></span>SLOT A &nbsp;vs&nbsp; <span class="cmp-dot b"></span>SLOT B
      <span class="cmp-layer">layer ${idx}: ${headType}</span></div>
    ${paramDiff}
    <div class="insp-section">
      <div class="insp-label">Stats comparison</div>
      <table class="cmp-table"><thead><tr><th></th><th>SLOT A</th><th>SLOT B</th><th>ΔDIFF</th></tr></thead>
      <tbody>${rows.join('')}</tbody></table>
    </div>
    <div class="cmp-cols">
      <div class="cmp-col cmp-col-a">${col('A', ta, la, A.network)}</div>
      <div class="cmp-col cmp-col-b">${col('B', tb, lb, B.network)}</div>
    </div>`;

  // Draw canvases after DOM update (mirrors drawTensorVisuals).
  setTimeout(()=>{
    const draw=(t, fmapId, inId)=>{
      if (!t) return;
      if (t.outShape.length===4 && document.getElementById(fmapId)) {
        const [,C,H,W]=t.outShape; drawFeatureMaps(fmapId, t.xOut, C, H, W, 'out ');
      }
      if (t.inShape && t.inShape.length===4 && document.getElementById(inId)) {
        const [,C,H,W]=t.inShape; drawFeatureMaps(inId, t.xIn, C, H, W, 'in ');
      }
    };
    draw(ta, 'cmpFmapA', 'cmpInA');
    draw(tb, 'cmpFmapB', 'cmpInB');
  },0);
}

// Always-visible plain-English explanation of the selected layer (Phase 1).
function appendNarrative(body,t,layer,def) {
  if (!def.narrative) return;
  let text;
  try {
    text=def.narrative(layer.params, computeStats(t,layer), buildCtx(currentStep));
  } catch(e) { console.warn('narrative error',layer.type,e); return; }
  if (!text) return;
  const div=document.createElement('div');
  div.className='narrative-panel';
  div.textContent=text;
  body.appendChild(div);
}

// The per-layer numbers + visuals, as an HTML string (no DOM writes, no xtab link).
// Numeric readouts only — the raw tensors (kept separate from the heatmaps so
// the numbers don't compete with the pictures).
function tensorReadoutsHTML(t, layer) {
  const w=layer.weights;
  let html=`
    <div class="insp-section">
      <div class="insp-label">Input Tensor <span class="tp-prov">← from previous layer</span></div>
      ${fmtTensor(t.xIn, t.inShape)}
    </div>
    <div class="insp-section">
      <div class="insp-label">Output Tensor${t.lossVal!==undefined?' (scalar loss)':''} <span class="tp-prov">→ to next layer</span></div>
      ${fmtTensor(t.xOut, t.outShape)}
    </div>`;
  if (w.W) {
    const wshape = layer.type==='Linear'
      ? [parseInt(layer.params.out_features), parseInt(layer.params.in_features)]
      : [parseInt(layer.params.out_channels), parseInt(layer.params.in_channels), parseInt(layer.params.kernel_size), parseInt(layer.params.kernel_size)];
    html+=`<div class="insp-section">
      <div class="insp-label">W ${shapeStr(wshape)}</div>
      ${fmtTensor(w.W, wshape, 'weight')}
    </div>`;
  }
  if (w.b) {
    html+=`<div class="insp-section">
      <div class="insp-label">b [${w.b.length}]</div>
      ${fmtTensor(w.b, [w.b.length], 'weight')}
    </div>`;
  }
  return html;
}

// Visual maps only — feature maps, receptive field, distribution, heatmaps.
// Returns '' when this layer has nothing visual to show.
function tensorMapsHTML(t, layer) {
  const w=layer.weights;
  let html='';
  // Spatial views, in data-flow order: what went IN (top) → what came OUT (below).
  // Input image / feature map visualization
  if (t.inShape.length===4 || (currentStep===0 && inputMode==='image')) {
    html+=`<div class="insp-section">
      <div class="insp-label">Input Spatial View${t.inShape.length===4?` [${t.inShape.join('×')}]`:''}</div>
      <div class="feature-grid" id="inputFmapGrid"></div>
    </div>`;
  }

  // Receptive field (Phase 4): for spatial layers, how big a patch of the
  // ORIGINAL input does one output pixel here depend on?
  const SPATIAL={Conv2d:1, MaxPool2d:1, AvgPool2d:1};
  const inImg=trace[0];
  if (SPATIAL[layer.type] && inImg && inImg.outShape && inImg.outShape.length===4) {
    const rf=receptiveField(network, currentStep);
    const inH=inImg.outShape[2], inW=inImg.outShape[3];
    const sz=Math.min(rf.size, Math.max(inH,inW));
    html+=`<div class="insp-section">
      <div class="insp-label">Receptive Field</div>
      <div class="rf-head">One output pixel here sees a <b>${sz}×${sz}</b> patch of the ${inH}×${inW} network input.</div>
      <div class="rf-wrap">
        <canvas id="rfCanvas"></canvas>
        <div class="rf-note">The highlighted square is what a single neuron in this layer "looks at" in the original input. Stacking convs/pools grows it, and that's how deep CNNs build up wide context from small kernels.</div>
      </div>
    </div>`;
  }

  // Activation distribution (Phase 4): what did this layer do to the value
  // distribution? Input vs output histograms over a shared range.
  if (t.xIn && t.xIn.length && t.xOut && t.lossVal===undefined) {
    html+=`<div class="insp-section">
      <div class="insp-label">Activation Distribution <span class="dh-key"><i class="dh-in"></i>input<i class="dh-out"></i>output</span></div>
      ${distHistHtml(t.xIn, t.xOut)}
    </div>`;
  }
  // Output feature maps for 4D tensors
  if (t.outShape.length===4) {
    html+=`<div class="insp-section">
      <div class="insp-label">Output Feature Maps [${t.outShape.join('×')}]</div>
      <div class="feature-grid" id="fmapGrid"></div>
    </div>`;
  }

  // 2D activation heatmap — gives Linear / BatchNorm1d / Softmax / Dropout a visual
  // instead of just a wall of numbers. Each cell of the strip is one output neuron.
  const is2D = t.outShape.length===2 && t.lossVal===undefined;
  if (is2D) {
    html+=`<div class="insp-section">
      <div class="insp-label">Output Activation Map [${t.outShape.join('×')}]</div>
      ${colorbarLegend(`Each cell is <b>one output neuron</b> for example 0, and color is its activation (blue = low/negative, red = high). <span class="zoom-hint">Click to enlarge.</span>`)}
      <div class="heat-row" id="linOutHeat"></div>
    </div>`;
  }

  // Weight-matrix heatmap for Linear: the clearest answer to "what is Linear doing?".
  // Row i = the weights neuron i applies across every input feature.
  if (layer.type==='Linear' && w.W) {
    const outF=parseInt(layer.params.out_features), inF=parseInt(layer.params.in_features);
    html+=`<div class="insp-section">
      <div class="insp-label">Weight Matrix W [${outF}×${inF}]</div>
      ${colorbarLegend(`Each <b>row</b> is one output neuron; each <b>column</b> is an input feature. The neuron's output is the dot product of its row with the input vector: red = strong positive weight, blue = strong negative. <span class="zoom-hint">Click to enlarge.</span>`)}
      <div class="heat-row" id="linWHeat"></div>
    </div>`;
  }

  return html;
}

// Deferred canvas draws for the sections above — call after the innerHTML write.
function drawTensorVisuals(t, layer) {
  const w=layer.weights;
  const SPATIAL={Conv2d:1, MaxPool2d:1, AvgPool2d:1};
  const inImg=trace[0];
  const is2D = t.outShape.length===2 && t.lossVal===undefined;
  setTimeout(()=>{
    if (SPATIAL[layer.type] && inImg && inImg.outShape && inImg.outShape.length===4) {
      drawReceptiveField('rfCanvas', inImg.outShape[2], inImg.outShape[3], receptiveField(network, currentStep));
    }
    if (t.inShape && t.inShape.length===4) {
      const [B,C,H,W2]=t.inShape;
      const grid=document.getElementById('inputFmapGrid');
      if (grid) drawFeatureMaps('inputFmapGrid', t.xIn, C, H, W2, 'in ');
    }
    if (t.outShape.length===4) {
      const [B,C,H,W2]=t.outShape;
      drawFeatureMaps('fmapGrid', t.xOut, C, H, W2, 'out ');
    }
    if (is2D) {
      const N=t.outShape[1], grid=document.getElementById('linOutHeat');
      if (grid) grid.appendChild(buildHeatTile(t.xOut, 0, 1, N, `output [1×${N}]`, `${N} neurons (example 0)`, `output activation map (example 0): ${N} neurons`));
    }
    if (layer.type==='Linear' && w.W) {
      const outF=parseInt(layer.params.out_features), inF=parseInt(layer.params.in_features);
      const grid=document.getElementById('linWHeat');
      if (grid) grid.appendChild(buildHeatTile(w.W, 0, outF, inF, `W [${outF}×${inF}]`, `${outF} neurons × ${inF} inputs`, `weight matrix: ${outF} neurons × ${inF} inputs`, 200));
    }
  },0);
}

// ── Collapsible trace phases ────────────────────────────────────────────────
// "A lot is happening" → fold the trace into named phases the reader controls.
// State is remembered across step/tab changes so a chosen layout sticks.
// The Layer walkthrough opens with Compute expanded — it now carries the whole
// Forward → Backward → Update story (switched by the phase rail inside it), so
// collapsing it by default hid that story entirely. The other beats (Feature
// maps, Notes) still start collapsed as a clean table of contents the user
// expands on demand; canvases use intrinsic sizes so they render correctly even
// while their beat is collapsed. Model's gradient-flow beat stays open.
let _tracePhaseOpen = { forward:true, maps:false, backward:false, update:false, tensors:false, code:false, notes:false, netflow:true };
function toggleTracePhase(id) {
  _tracePhaseOpen[id] = !_tracePhaseOpen[id];
  const el=document.getElementById('tphase-'+id);
  if (el) el.classList.toggle('collapsed', !_tracePhaseOpen[id]);
}
// One foldable phase. `accent` (a layer-category color) tints the left stripe
// so even collapsed, the trace still reads by function.
function tphase(id, title, sub, bodyHtml, accent) {
  const open=_tracePhaseOpen[id]!==false;
  return `<div class="tphase${open?'':' collapsed'}" id="tphase-${id}"${accent?` style="--acc:${accent}"`:''}>
    <div class="tphase-head" onclick="toggleTracePhase('${id}')">
      <span class="tphase-caret">▾</span>
      <span class="tphase-title">${title}</span>
      ${sub?`<span class="tphase-sub">${sub}</span>`:''}
    </div>
    <div class="tphase-body">${bodyHtml}</div>
  </div>`;
}
// The color key — one hue per role — pinned at the top so the language is learnable.
function traceLegendHTML() {
  return `<div class="trace-legend">
    <span class="tl-item"><i class="tl-dot d-shape"></i>shape</span>
    <span class="tl-item"><i class="tl-dot d-data"></i>data: x · y</span>
    <span class="tl-item"><i class="tl-dot d-weight"></i>weights: W · b</span>
    <span class="tl-item"><i class="tl-dot d-grad"></i>gradient: ∂L</span>
  </div>`;
}

// Single-flow Trace view: position banner → forward → tensors → backward → worked example.
function renderLayerWalkthrough(body, t, layer, def) {
  const idx=currentStep;
  const prevType = idx>0 ? network[idx-1].type : 'network input';
  const nextType = idx<network.length-1 ? network[idx+1].type : (t.lossVal!==undefined ? 'loss value' : 'loss / output');
  const eq=def.equation(layer.params);
  const viz=mvSetup(t, layer);
  const vizSection = viz ? mathVizHTML(viz)
    : `<div class="compute-empty">Run a forward pass to watch this layer compute, value by value.</div>`;
  // Backward runs in reverse: the gradient comes IN from the next layer (nearer
  // the loss) and goes OUT to the previous one. Name those neighbours explicitly.
  const upstream = idx<network.length-1 ? network[idx+1].type : 'the loss';
  const downstream = idx>0 ? network[idx-1].type : 'the input';
  const gradFlowNote = `<div class="grad-flow-note">
    Backward flows <b>in reverse</b> ⟸. The gradient <span class="grad-val">∂L/∂y</span>
    arrives from <b>${upstream}</b> (downstream, nearer the loss); this ${layer.type}
    multiplies it by its local slope <span class="grad-val">∂y/∂x</span> to get
    <span class="grad-val">∂L/∂x</span>, which is handed to <b>${downstream}</b> and
    becomes <em>its</em> ∂L/∂y.</div>`;
  const cat=def.color||'var(--accent2)';      // layer-category color — only the tick in the position banner
  // The Compute beat owns BOTH directions: forward and backward are the same
  // computation run two ways, switched by the ledger's ▶ Forward / Backward ◀
  // toggle (mvSetDir → renderInspector). The equation shown always matches the
  // ledger direction — forward equation over the forward ledger, backward
  // (gradient) equation over the backward ledger.
  // The Compute beat is a 3-way segmented walk through this layer's lifecycle:
  // Forward · Backward · Update, switched by the ledger toggle (mvSetDir). Backward
  // and Update only appear once a backward pass has produced gradients here.
  const canBwd = mvCanBwd(t, layer);
  let mode = _mvDir;
  if ((mode==='bwd' || mode==='upd') && !canBwd) mode='fwd';   // fall back if unavailable
  // This layer's learnable params → their gradient symbols (∂L/∂W, ∂L/∂b, …). These
  // are produced by Backward and consumed by Update; ∂L/∂x is the separate output
  // handed back to the previous layer. The phase rail labels this handoff.
  const learnables = layerLearnables(layer, t);
  const pgSym = k => k==='gamma'?'γ' : k==='beta'?'β' : k;
  const paramGradStr = learnables.map(p=>`∂L/∂${pgSym(p.key)}`).join(', ');
  // Shape flow strip — shared footer for either direction.
  const shapeFlowSection=`
    <div class="insp-section" style="margin-top:14px;">
      <div class="insp-label">Shape flow</div>
      <div class="shape-flow">
        <span class="sf-in">[${t.inShape.join(', ')}]</span>
        <span class="sf-op">${layer.type}</span>
        <span class="sf-out">[${t.outShape.join(', ')}]</span>
      </div>
    </div>`;
  // Heatmap + watch-it-compute ledger (the toggle lives inside vizSection); both
  // already step whichever direction _mvDir selects.
  const computeInner=`${viz?computeHeatmapHTML(t, layer):''}${vizSection}`;
  // FORWARD half: the equation hero over the forward ledger.
  const forwardBody=`
    <div class="math-forward">
      <div class="eq-hero">
        <div class="eqh-main">${eq.forward}</div>
        <div class="eqh-dims">${eq.dims}</div>
      </div>
      ${computeInner}
    </div>
    ${shapeFlowSection}`;
  // BACKWARD half: the gradient equation hero, then the SAME numbers expanded
  // inline (workedExample) rather than a symbol-glossary key — read it straight
  // off the page instead of looking up what δ/∂y/∂x mean and back-deriving the
  // value yourself. The interactive ledger below lets you step through other
  // elements/lines the same way.
  const backwardBody=`
    <div class="math-backward">
      ${gradFlowNote}
      <div class="eq-hero eq-hero-grad">
        <div class="eqh-main">${eq.backward}</div>
      </div>
      ${workedExample(t, layer)}
      ${computeInner}
      ${paramGradWorked(t, layer)}
    </div>
    ${shapeFlowSection}`;
  // UPDATE — the optimizer turns this layer's ∂L/∂θ into a weight change. It's the
  // third segment of the Compute beat (after Forward and Backward), not a separate
  // beat: same layer, the next phase of its lifecycle.
  const updateBody=`<div class="math-update">${optimLayerStepHTML(t, layer)}</div>`;
  // The phase rail IS the switcher: its Forward / Backward / Update nodes are the
  // buttons (clicking calls mvSetDir), and the connectors show what each stage hands
  // to the next. The current stage is lit — a "you are here" map you navigate by.
  const phaseRail = canBwd ? phaseRailHTML(mode, downstream, upstream, paramGradStr) : '';
  const modeBody = mode==='upd' ? updateBody : (mode==='bwd' ? backwardBody : forwardBody);
  const computeBody = `${phaseRail}${modeBody}`;
  const computeSub = mode==='upd' ? 'update: the optimizer turns ∂L/∂θ into Δθ → new weights'
    : mode==='bwd' ? 'backward: how the gradient flows in reverse ⟸'
    : 'forward: how the output is built';
  const computeAccent = mode==='upd' ? 'var(--c-weight)' : mode==='bwd' ? 'var(--c-grad)' : 'var(--c-data)';

  // FEATURE MAPS — spatial layers only (Conv / Pool / 2-D activations).
  // Attention has no spatial maps; its per-head S×S matrices take the same slot.
  const maps = layer.type==='ScaledDotProductAttention'
    ? attnMapsHTML(layer, t)
    : tensorMapsHTML(t, layer);

  const isFinal = currentStep===network.length-1;
  // The left-rail tick on each beat encodes the DATA ROLE it concerns, so the
  // walkthrough reads as one colored thread: green builds activations, amber is
  // the gradient, purple is the weight update. (Chrome stays graphite elsewhere.)
  const isAttn = layer.type==='ScaledDotProductAttention';
  const mapsPhase = maps
    ? tphase('maps',
        isAttn ? 'Attention maps' : 'Feature maps',
        isAttn ? 'who looks at whom, one matrix per head' : 'what the activations look like',
        maps, 'var(--c-data)')
    : '';
  body.innerHTML = `
    <div class="trace-pos">
      <span class="tp-step">Layer ${idx+1} of ${network.length}</span>
      <span class="tp-cat" style="--cat:${cat}"><i></i>${def.group||'Layer'}</span>
      <span class="tp-type">${layer.type}</span>
      <span class="tp-flow">input ← <b>${prevType}</b> &nbsp;·&nbsp; output → <b>${nextType}</b></span>
    </div>
    ${traceLegendHTML()}
    ${isFinal?predictionBannerHTML(trace[trace.length-1]):''}
    <div class="walkthrough">
      ${tphase('forward','Compute',computeSub, computeBody, computeAccent)}
      ${mapsPhase}
    </div>
    ${tphase('notes','Notes','', `<div class="insp-note">${eq.note}</div>`, 'var(--border2)')}`;
  if (viz && mode!=='upd') { mvDraw(); drawComputeHeatmap(); }
  if (maps) drawTensorVisuals(t, layer);
}

// TENSORS tab — the raw numbers and spatial maps, expanded and out of the way
// of the teaching flow (reachable from the inspector tab bar).
function tensorsHeader(layer, def) {
  return `<div class="trace-pos">
      <span class="tp-step">Layer ${currentStep+1} of ${network.length}</span>
      <span class="tp-cat" style="--cat:${def.color||'var(--accent2)'}"><i></i>${def.group||'Layer'}</span>
      <span class="tp-type">${layer.type}</span>
    </div>`;
}
function renderTensorsTab(body, t, layer, def) {
  const isFinal = currentStep===network.length-1;
  _expandTensors=true;                 // this tab is the place to actually read them
  const readouts=tensorReadoutsHTML(t, layer);
  _expandTensors=false;
  body.innerHTML = `
    ${tensorsHeader(layer, def)}
    ${traceLegendHTML()}
    ${isFinal?predictionBannerHTML(trace[trace.length-1]):''}
    ${readouts}`;
}

// MAPS tab — spatial feature maps, receptive field, distribution, heatmaps.
function renderMapsTab(body, t, layer, def) {
  const maps=tensorMapsHTML(t, layer);
  body.innerHTML = `
    ${tensorsHeader(layer, def)}
    ${maps || `<div class="empty-inspector"><div class="empty-icon">▦</div>
      <div>No spatial maps for this layer.<br>Conv / Pool layers and 2-D activations show feature maps & heatmaps here.</div></div>`}`;
  drawTensorVisuals(t, layer);
}

// Two overlapping histograms (input vs output of a layer) over a shared range.
function distHistHtml(inData, outData) {
  let lo=Infinity, hi=-Infinity;
  const scan=a=>{ for (let i=0;i<a.length;i++){ const v=a[i]; if(v<lo)lo=v; if(v>hi)hi=v; } };
  scan(inData); scan(outData);
  if (!isFinite(lo)||!isFinite(hi)) return '<div class="dh-axis">no data</div>';
  const BINS=24;
  const bi=distBins(inData, lo, hi, BINS), bo=distBins(outData, lo, hi, BINS);
  const peak=Math.max(...bi, ...bo, 1);
  let cols='';
  for (let i=0;i<BINS;i++) {
    const hIn=Math.round(bi[i]/peak*100), hOut=Math.round(bo[i]/peak*100);
    cols+=`<div class="dh-col"><div class="dh-in" style="height:${hIn}%"></div><div class="dh-out" style="height:${hOut}%"></div></div>`;
  }
  return `<div class="dh-chart">${cols}</div>
    <div class="dh-axis"><span>${fmtV(lo)}</span><span>0</span><span>${fmtV(hi)}</span></div>`;
}

// Draw the receptive-field square over a faint grid of the input H×W.
function drawReceptiveField(canvasId, inH, inW, rf) {
  const cvs=document.getElementById(canvasId);
  if (!cvs) return;
  const TARGET=120;
  const scale=Math.max(2, Math.floor(TARGET/Math.max(inH,inW)));
  cvs.width=inW*scale; cvs.height=inH*scale;
  const ctx=cvs.getContext('2d');
  ctx.fillStyle='#0e1320'; ctx.fillRect(0,0,cvs.width,cvs.height);
  // faint grid
  ctx.strokeStyle='rgba(255,255,255,0.06)'; ctx.lineWidth=1;
  for (let x=0;x<=inW;x++){ ctx.beginPath(); ctx.moveTo(x*scale,0); ctx.lineTo(x*scale,inH*scale); ctx.stroke(); }
  for (let y=0;y<=inH;y++){ ctx.beginPath(); ctx.moveTo(0,y*scale); ctx.lineTo(inW*scale,y*scale); ctx.stroke(); }
  // RF square centered on the input
  const sz=Math.min(rf.size, Math.max(inH,inW));
  const cx=inW/2, cy=inH/2;
  let x0=Math.round(cx-sz/2), y0=Math.round(cy-sz/2);
  x0=Math.max(0,Math.min(inW-sz,x0)); y0=Math.max(0,Math.min(inH-sz,y0));
  ctx.fillStyle='rgba(81,111,156,0.28)';   // receptive field = a spatial (shape) region → shape blue, not chrome
  ctx.fillRect(x0*scale, y0*scale, sz*scale, sz*scale);
  ctx.strokeStyle='#516f9c'; ctx.lineWidth=2;
  ctx.strokeRect(x0*scale, y0*scale, sz*scale, sz*scale);
}

// Per-channel stats over one [H,W] feature map slice.
function channelStats(data, base, H, W) {
  let mn=Infinity, mx=-Infinity, sum=0, zeros=0;
  const n=H*W;
  for (let i=0;i<n;i++) {
    const v=data[base+i];
    if (v<mn) mn=v; if (v>mx) mx=v;
    sum+=v; if (v===0) zeros++;
  }
  return { mn, mx, mean:sum/n, zeroFrac:zeros/n };
}

// Shared jet-style colormap: v in 0..1 → [r,g,b]. Blue (low) → green → red (high).
// Reused by the channel canvases, the Linear/weight heatmaps, the zoom view, and
// the CSS legend gradient (kept in sync in the stylesheet).
function jetColor(v) {
  if (v<0) v=0; else if (v>1) v=1;
  const r=Math.round(v<0.5?0:((v-0.5)*2*255));
  const g=Math.round(v<0.5?(v*2*255):(255-(v-0.5)*2*255));
  const b=Math.round(v<0.5?(255-v*2*255):0);
  return [r,g,b];
}

// Render one feature-map channel into a canvas (jet-style colormap, normalized).
function renderChannelCanvas(cvs, data, base, H, W, mn, mx, target=96, minSize=48) {
  // Phase 2 sizing fix: scale toward `target` px, never collapse to 1px.
  const SCALE=Math.max(2, Math.floor(target/Math.max(H,W)));
  const displayW=Math.max(minSize, W*SCALE);
  const displayH=Math.max(minSize, H*SCALE);
  cvs.width=W; cvs.height=H;
  cvs.style.width=displayW+'px'; cvs.style.height=displayH+'px';
  const ctx=cvs.getContext('2d');
  const id=ctx.createImageData(W,H);
  const rng=(mx-mn)||1;
  for (let p=0;p<H*W;p++) {
    const [r,g,b]=jetColor((data[base+p]-mn)/rng);
    const i=p*4;
    id.data[i]=r; id.data[i+1]=g; id.data[i+2]=b; id.data[i+3]=255;
  }
  ctx.putImageData(id,0,0);
}

// A flat (single-color) heatmap means the slice is constant — every value equal.
// That's exactly why e.g. a dead Conv channel or a zeroed BatchNorm output reads as
// "all blue": there's no range to color, so normalization paints one hue.
const FLAT_EPS=1e-6;
function isFlatSlice(mn, mx) { return (mx-mn) <= FLAT_EPS; }

// One reusable colormap legend: gradient bar + low→high labels + an explanatory note.
function colorbarLegend(note) {
  return `<div class="cmap-legend">
    <div class="cmap-bar"></div>
    <div class="cmap-scale"><span>low</span><span>high</span></div>
    ${note?`<div class="cmap-note">${note}</div>`:''}
  </div>`;
}

// ── Zoom lightbox: enlarge any heatmap to a big crisp view ──
// Called from tile onclick handlers, which close over (data, base, H, W, label).
let _zoomEsc=null;
function openZoom(data, base, H, W, label, sub, extraMeta) {
  let mn=Infinity, mx=-Infinity, sum=0, zeros=0; const n=H*W;
  for (let i=0;i<n;i++){ const v=data[base+i]; if(v<mn)mn=v; if(v>mx)mx=v; sum+=v; if(v===0)zeros++; }
  const cvs=document.getElementById('zoomCanvas');
  // Scale up to a big, crisp render bounded by the viewport (CSS caps the final size).
  const target=Math.min(560, Math.max(320, 32*Math.max(H,W)));
  renderChannelCanvas(cvs, data, base, H, W, mn, mx, target, target);
  document.getElementById('zoomTitle').textContent=label||'Heatmap';
  document.getElementById('zoomSub').textContent=sub||`${H}×${W}`;
  document.getElementById('zoomMin').textContent=mn.toFixed(3);
  document.getElementById('zoomMax').textContent=mx.toFixed(3);
  const flat=isFlatSlice(mn,mx);
  document.getElementById('zoomMeta').innerHTML=
    `min <b>${mn.toFixed(4)}</b> · max <b>${mx.toFixed(4)}</b> · mean <b>${(sum/n).toFixed(4)}</b> · zeros <b>${Math.round(zeros/n*100)}%</b>`
    +(flat?`<br><span style="color:var(--muted)">This slice is constant (${mn.toFixed(4)} everywhere): a single flat color, no spatial pattern.</span>`:'')
    +(extraMeta?`<br>${extraMeta}`:'');
  document.getElementById('zoomModal').classList.add('open');
  _zoomEsc=e=>{ if(e.key==='Escape') closeZoom(); };
  document.addEventListener('keydown',_zoomEsc);
}
function closeZoom() {
  document.getElementById('zoomModal').classList.remove('open');
  if (_zoomEsc){ document.removeEventListener('keydown',_zoomEsc); _zoomEsc=null; }
}

// Build a clickable heat tile for an arbitrary 2-D slice (a Linear output row, a
// weight matrix, …). Reuses the channel renderer; opens the zoom view on click.
function buildHeatTile(data, base, H, W, label, sub, zoomSub, extraMeta, target=120) {
  const tile=document.createElement('div');
  tile.className='heat-tile';
  const head=document.createElement('div'); head.className='ht-head'; head.textContent=label;
  const cvs=document.createElement('canvas');
  let mn=Infinity, mx=-Infinity; const n=H*W;
  for (let i=0;i<n;i++){ const v=data[base+i]; if(v<mn)mn=v; if(v>mx)mx=v; }
  renderChannelCanvas(cvs, data, base, H, W, mn, mx, target, Math.min(target,64));
  const subEl=document.createElement('div'); subEl.className='ht-sub'; subEl.textContent=sub;
  tile.appendChild(head); tile.appendChild(cvs); tile.appendChild(subEl);
  tile.onclick=()=>openZoom(data, base, H, W, label, zoomSub||sub, extraMeta);
  return tile;
}

// Tiny 20-bin histogram of a channel's activation distribution.
function histBars(data, base, H, W, mn, mx) {
  const BINS=20, counts=new Array(BINS).fill(0);
  const rng=(mx-mn)||1, n=H*W;
  for (let i=0;i<n;i++) {
    let b=Math.floor(((data[base+i]-mn)/rng)*BINS);
    if (b<0) b=0; if (b>=BINS) b=BINS-1;
    counts[b]++;
  }
  const peak=Math.max(...counts,1);
  return counts.map(c=>`<div class="hb" style="height:${Math.round((c/peak)*100)}%"></div>`).join('');
}

// Spatial viewer (Phase 2 rewrite): larger tiles, per-channel stats + histogram,
// click a tile to expand it to full width. Drives both input and output grids.
function drawFeatureMaps(gridId, data, C, H, W, chPrefix='') {
  const grid=document.getElementById(gridId);
  if (!grid) return;
  grid.classList.remove('feature-grid');
  grid.classList.add('spatial-grid');
  grid.innerHTML='';
  const show=Math.min(C,16);

  // Legend (full-width row): explains the colors so a tile is never a mystery.
  const legend=document.createElement('div');
  legend.style.flexBasis='100%';
  legend.innerHTML=colorbarLegend(
    `Each tile is scaled to <b>its own</b> min…max, so color shows the relative pattern within that channel. `+
    `A single flat color (often all blue) means the channel is <b>constant</b>: every value equal, e.g. a dead or zeroed map. `+
    `<span class="zoom-hint">Click any tile to enlarge it.</span>`);
  grid.appendChild(legend);

  for (let c=0;c<show;c++) {
    const base=c*H*W;
    const st=channelStats(data, base, H, W);
    const flat=isFlatSlice(st.mn, st.mx);
    const tile=document.createElement('div');
    tile.className='spatial-tile';
    tile.title='Click to enlarge';
    tile.onclick=()=>openZoom(data, base, H, W, `${gridId.indexOf('In')>=0||gridId.indexOf('input')>=0?'Input':'Output'} ch[${c}]`, `${H}×${W} feature map`);

    const head=document.createElement('div');
    head.className='st-head';
    head.innerHTML=`<span>${chPrefix}ch[${c}]</span><span>${st.mn.toFixed(2)}…${st.mx.toFixed(2)}</span>`;

    const cvs=document.createElement('canvas');
    renderChannelCanvas(cvs, data, base, H, W, st.mn, st.mx);

    const stats=document.createElement('div');
    stats.className='st-stats';
    stats.innerHTML=`mean <b>${st.mean.toFixed(3)}</b> · zeros <b>${Math.round(st.zeroFrac*100)}%</b>`
      +(flat?` · <span class="st-flat">flat</span>`:'');

    const hist=document.createElement('div');
    hist.className='st-hist';
    hist.innerHTML=histBars(data, base, H, W, st.mn, st.mx);

    tile.appendChild(head); tile.appendChild(cvs);
    tile.appendChild(stats); tile.appendChild(hist);
    grid.appendChild(tile);
  }
  if (C>show) {
    const more=document.createElement('div');
    more.style.cssText='font-family:var(--mono);font-size:9px;color:var(--muted);padding:4px;align-self:center;';
    more.textContent=`+${C-show} more channels`;
    grid.appendChild(more);
  }
}

// ══════════════════════════════════════════════
//  FINAL OUTPUT / PREDICTION DECODING
//  Turns the last layer's raw output into a human answer: which class, how
//  confident, or (for a loss layer) the scalar loss.
// ══════════════════════════════════════════════
function predictionSummary(last) {
  if (!last) return null;
  const sh=last.outShape, data=last.xOut;
  if (last.lossVal!==undefined) {
    return { short:`loss ${last.lossVal.toFixed(4)}`, title:'Training loss',
      main:`Loss = <b>${last.lossVal.toFixed(4)}</b>`,
      sub:'A single scalar measuring how wrong the predictions are. Lower is better, and backprop adjusts every weight to push this down.' };
  }
  if (sh.length!==2) {
    return { short:`out [${sh.join('×')}]`, title:'Output tensor',
      main:`Output shape <b>[${sh.join('×')}]</b>`,
      sub:'This network ends in a feature tensor, not a vector of class scores, so there is no single class prediction yet. Add Flatten + Linear to produce one.' };
  }
  const N=sh[1], row=[]; for (let j=0;j<N;j++) row.push(data[j]);   // example 0
  if (N===1) {
    const v=row[0];
    if (v>=-1e-6 && v<=1+1e-6)
      return { short:`p=${v.toFixed(2)}`, title:'Prediction (binary)',
        main:`Output = <b>${v.toFixed(3)}</b> → ${v>=0.5?'class 1 (positive / "real")':'class 0 (negative / "fake")'}`,
        sub:'One value in 0–1, read as the probability of the positive class (≥ 0.5 means positive). This is the typical output of a discriminator or binary classifier.' };
    return { short:`out ${v.toFixed(2)}`, title:'Output (scalar)',
      main:`Output = <b>${v.toFixed(3)}</b>`, sub:'A single regression-style output value.' };
  }
  let argmax=0; for (let j=1;j<N;j++) if (row[j]>row[argmax]) argmax=j;
  const sum=row.reduce((a,b)=>a+b,0);
  const isProb=row.every(v=>v>=-1e-6 && v<=1+1e-6) && Math.abs(sum-1)<0.02;
  if (isProb) {
    const pct=(row[argmax]*100).toFixed(1);
    return { short:`class ${argmax} · ${pct}%`, title:'Prediction (probabilities)',
      main:`Predicted class <b>${argmax}</b> · ${pct}% confidence`,
      sub:`These ${N} outputs form a probability distribution (they sum to 1). The network is most confident in class ${argmax}. Shown for example 0 of the batch.` };
  }
  return { short:`class ${argmax}`, title:'Prediction (raw logits)',
    main:`Predicted class <b>${argmax}</b> <span style="color:var(--muted);font-size:11px">(score ${row[argmax].toFixed(3)})</span>`,
    sub:`These ${N} outputs are raw class scores (logits), not yet probabilities. The largest wins, so argmax = class ${argmax}. Add a Softmax to read them as percentages, or CrossEntropyLoss to train. Example 0 of the batch.` };
}
function predictionBannerHTML(last) {
  const p=predictionSummary(last); if (!p) return '';
  return `<div class="pred-banner"><div class="pb-h">🎯 ${p.title}: the network's final output</div>
    <div class="pb-main">${p.main}</div><div class="pb-sub">${p.sub}</div></div>`;
}

