// ── Interactive activation heatmap — the visual ↔ math bridge ────────────────
// The Compute beat shows THIS layer's output as a heatmap right above the
// ledger. Hovering a cell reveals its value; clicking one points the ledger at
// that exact neuron/pixel — so the picture you see and the math you read are the
// same object, stacked. The cell↔unit mapping is pure so the harness can pin it.

// A displayed grid cell → the ledger "unit" it selects, within channel `chan`.
//  • Linear (2-D [B,N]): the column IS the neuron the ledger traces.
//  • spatial (4-D): (row,col) on the shown channel → that channel's flat pixel.
//  • everything else (map/io): the flat element index within the grid.
function cellToUnit(outShape, row, col, type, chan){
  chan=chan||0;
  if(type==='Linear' && outShape.length===2) return col;
  if(outShape.length===4){ const H=outShape[2]||1, W=outShape[3]||1; return chan*H*W + row*W + col; }
  return row*(outShape[outShape.length-1]||1) + col;
}
// The inverse: a ledger unit → {row,col} on the displayed grid, or null when the
// unit lives on a channel other than `chan` (4-D ledgers address every channel).
function unitToCell(outShape, unit, type, chan){
  chan=chan||0;
  if(type==='Linear' && outShape.length===2) return {row:0, col:unit};
  if(outShape.length===4){
    const o=chwOf(outShape, unit);            // shared flat-index → channel/row/col decode
    if(o.c!==chan) return null;               // ledger is on another channel
    return {row:o.h, col:o.w};
  }
  const last=outShape[outShape.length-1]||1;
  return {row:Math.floor(unit/last), col:unit%last};
}
// How many channels a displayed tensor has (4-D → C; otherwise a single plane).
function chmChannels(shape){ return shape.length===4 ? (shape[1]||1) : 1; }
// The selected channel clamped to a tensor's channel count — the one place that
// pins _mvChan into range, so callers don't each re-derive the same expression.
function chmOutChan(shape){ return Math.max(0, Math.min(chmChannels(shape)-1, _mvChan)); }
// The min/max of the displayed plane — the SAME range paintFlowThumb normalizes
// to, so a colorbar built from it explains the cell colors exactly. Each plane
// has its own range, which is why equal values can read as different colors.
function chmRange(shape, data, chan){
  chan=chan||0;
  let base=0, n=data.length;
  if(shape.length===4){ const H=shape[2]||1, W=shape[3]||1; base=chan*H*W; n=H*W; }
  let mn=Infinity, mx=-Infinity;
  for(let i=0;i<n;i++){ const v=data[base+i]; if(v<mn) mn=v; if(v>mx) mx=v; }
  if(!isFinite(mn)){ mn=0; mx=0; }
  return {min:mn, max:mx};
}
// Read the value shown at displayed cell (row,col) on channel `chan`.
function chmValueAt(shape, data, row, col, chan){
  chan=chan||0;
  if(shape.length===4){ const H=shape[2]||1, W=shape[3]||1; return data[chan*H*W + row*W + col]; }
  if(shape.length===2) return data[row*(shape[1]||1)+col];
  return data[col];
}
// Human label for a cell, matching the ledger's notation. `role` is 'in'/'out',
// `bwd` swaps to gradient symbols (∂L/∂y in, ∂L/∂x out).
function chmLabel(shape, row, col, type, role, bwd, chan){
  chan=chan||0;
  const coord = (type==='Linear' && shape.length===2) ? `${col}`
    : shape.length===4 ? `${chan},${row},${col}`
    : shape.length===2 ? `${row},${col}` : `${col}`;
  const sym = role==='in' ? (bwd?'∂L/∂y':'x') : (bwd?'∂L/∂x':'y');
  return `${sym}[${coord}]`;
}
// Direction-aware view of the layer's heatmap: which tensor is the interactive
// RESULT side (ringed, clickable, traced) and which is the SOURCE shown beside
// it. Forward: input → output. Backward: ∂L/∂y → ∂L/∂x (the gradient flowing).
function chmCtx(t, layer){
  const bwd = _mvDir==='bwd' && mvCanBwd(t, layer) && t.gradIn && t.grad;
  return bwd
    ? { bwd:true,  outData:t.gradIn, outShape:t.inShape,  inData:t.grad, inShape:t.outShape }
    : { bwd:false, outData:t.xOut,   outShape:t.outShape, inData:t.xIn,  inShape:t.inShape };
}
// Elementwise layers (ReLU, Sigmoid, BatchNorm, Dropout…) map input→output 1:1 at
// the same position AND channel, so the two heatmaps pair up cell-for-cell.
function chmElementwise(ctx){
  const a=ctx.inShape, b=ctx.outShape;
  return a && b && a.length===b.length && a.every((d,i)=>d===b[i]);
}
// The input plane's channel: for elementwise layers it tracks the output channel
// (so x and y line up); otherwise the source is shown on channel 0.
function chmInChan(ctx){ return chmElementwise(ctx) ? chmOutChan(ctx.outShape) : 0; }
// The SOURCE plane (input, or ∂L/∂y in backward) the compute heatmap should paint
// right now. For a conv trace the kernel reads several channels, so as the Play
// head steps through the ledger this follows the tap's channel (term.sc); the
// static input-channel-0 fallback covers everything else.
function chmDisplayInChan(t, layer, ctx){
  const d=_mvState && _mvState.data;
  if(d && d.kind==='reduce' && d.perChanSrc && d.terms && d.terms.length){
    const i=_mvState.i, idx=i<0?0:Math.min(i, d.terms.length-1);
    const sc=d.terms[idx] && d.terms[idx].sc;
    if(sc!=null) return Math.max(0, Math.min(chmChannels(ctx.inShape)-1, sc));
  }
  return chmInChan(ctx);
}

// The displayed grid dimensions for a tensor — channel 0 for 4-D, the [B×N]
// grid for 2-D — matching what paintFlowThumb actually draws.
function chmGridDims(shape, dataLen){
  if(shape.length===4) return {H:shape[2]||1, W:shape[3]||1};
  if(shape.length===2) return {H:shape[0]||1, W:shape[1]||1};
  return {H:1, W:dataLen||1};
}
// One axis ruler: n equal slots aligned to the grid cells, labelled but thinned
// to ~12 ticks so a wide grid doesn't turn into a smear of digits.
function chmTicks(n){
  const step=Math.max(1, Math.ceil(n/12));
  let s='';
  for(let i=0;i<n;i++) s+=`<span class="chm-tick">${(i%step===0||i===n-1)?i:''}</span>`;
  return s;
}
// One labelled heatmap with row/col rulers outside the image. `role` picks the
// caption (input/output, or ∂L/∂y/∂L/∂x in backward). Both sides get hover
// (value tip + loupe); only the result side is clickable (to trace a cell).
function chmUnitHTML(role, shape, dataLen, canvasId, overlayId, ringId, interactive, bwd, chan, range){
  const fourD=shape.length===4, {W,H}=chmGridDims(shape, dataLen);
  const sx = bwd?`<span class="sym-g">∂L/∂y</span>`:`<span class="sym-x">x</span>`;
  const sy = bwd?`<span class="sym-g">∂L/∂x</span>`:`<span class="sym-y">y</span>`;
  const label = role==='in'
    ? `${bwd?'incoming grad':'input'} (${sx})` : `${bwd?'outgoing grad':'output'} (${sy})`;
  const hov = `onpointermove="computeHeatMove(event)" onpointerleave="computeHeatLeave()"`;
  const attrs = interactive ? `${hov} onclick="computeHeatClick(event)"` : hov;
  // Per-tensor colorbar: blue=low … red=high over THIS plane's own min→max, so the
  // legend reads the cell colors exactly (and shows why x and y can differ).
  // The source plane can switch channels during a conv Play, so tag its caption
  // and colorbar ends with ids the stepper updates in place.
  const isIn = role==='in';
  const bar = range ? `<div class="chm-bar" title="color scale for this plane, normalized to its own min → max (blue low, red high)">
      <span class="chm-bar-end"${isIn?' id="chmInBarLo"':''}>${mvNum(range.min)}</span>
      <span class="chm-bar-grad"></span>
      <span class="chm-bar-end"${isIn?' id="chmInBarHi"':''}>${mvNum(range.max)}</span></div>` : '';
  return `<div class="chm-unit">
    <div class="chm-cap2"${isIn?' id="chmInCap"':''}>${label}${fourD?` · ch <span${isIn?' id="chmInCapCh"':''}>${chan||0}</span>`:''}</div>
    <div class="chm-axgrid">
      <div class="chm-corner"></div>
      <div class="chm-xticks">${chmTicks(W)}</div>
      <div class="chm-yticks">${chmTicks(H)}</div>
      <div class="chm-wrap">
        <canvas class="chm-canvas ${interactive?'chm-out':'chm-in'}" id="${canvasId}" ${attrs}></canvas>
        ${overlayId?`<div class="chm-overlay" id="${overlayId}"></div>`:''}
        ${ringId?`<div class="chm-ring" id="${ringId}"></div>`:''}
        <div class="chm-hov" id="${interactive?'chmHovOut':'chmHovIn'}"></div>
      </div>
    </div>
    ${bar}
  </div>`;
}
// The Compute heatmap: source → result, each with row/col index rulers outside
// the grid; the contributing input patch, the traced-result ring, and (for 4-D
// tensors) a channel selector. Renders forward (x → y) or backward (∂L/∂y → ∂L/∂x).
function computeHeatmapHTML(t, layer){
  if(!t || !t.xOut || !t.outShape || !t.outShape.length) return '';
  const ctx=chmCtx(t, layer), bwd=ctx.bwd;
  const hasIn = ctx.inData && ctx.inShape && ctx.inShape.length;
  const d=_mvState && _mvState.data, reduce=d && d.kind==='reduce';
  const C=chmChannels(ctx.outShape), chan=chmOutChan(ctx.outShape), ich=chmDisplayInChan(t, layer, ctx);
  const inHM = hasIn
    ? chmUnitHTML('in', ctx.inShape, ctx.inData.length, 'chmInCanvas', 'chmInOv', null, false, bwd, ich, chmRange(ctx.inShape, ctx.inData, ich))+`<div class="chm-arrow">→</div>`
    : '';
  const outHM = chmUnitHTML('out', ctx.outShape, ctx.outData.length, 'chmCanvas', null, 'chmRing', true, bwd, chan, chmRange(ctx.outShape, ctx.outData, chan));
  const resName = bwd?'∂L/∂x':'output (y)', srcName = bwd?'∂L/∂y':'x';
  const patchHint = hasIn && reduce && !bwd
    ? ` · the input <b>patch (x)</b> cells are numbered by <b>k</b> (the index in <span class="sym-x">x</span>[k]) and light up as you Play, feeding the ringed <b>output (y)</b>`
    : '';
  const batched = !bwd && ctx.outShape.length===2 && ctx.outShape[0]>1
    ? (layer.type==='Linear'
        ? ` · batch of ${ctx.outShape[0]}: an output pixel's <b>row</b> is the example, its <b>column</b> the neuron, and both follow your click`
        : ` · batch of ${ctx.outShape[0]}: each <b>row</b> is one example`)
    : '';
  const zoomTog = `<label class="chm-zoom-tog" title="toggle the hover magnifier; off still highlights both pixels and shows their values">
    <input type="checkbox" onchange="chmSetZoom(this.checked)"${_chmZoom?' checked':''}> magnifier</label>`;
  return `<div class="compute-hm${bwd?' chm-bwd':''}">
    <div class="chm-toolbar">${mvChanSelector(C, chan)}${zoomTog}</div>
    <div class="chm-row">${inHM}${outHM}</div>
    <div class="chm-cap">row · col indices sit outside each grid. <b>click a ${resName} cell</b> to trace it · hover to highlight the matching ${resName} ↔ ${srcName} pixels and read their values · each grid is colored over <b>its own</b> min→max (see the bars), so the same number can look different on x and y${patchHint}${batched}</div>
  </div>`;
}
// Turn the hover magnifier on/off (off → just highlight + values, no zoom).
function chmSetZoom(on){ _chmZoom=!!on; if(!_chmZoom && _chmLoupe) _chmLoupe.style.display='none'; }
// Channel stepper for 4-D tensors — pick which channel the heatmap paints and the
// ledger traces (the trace keeps the same h,w cell, just on the new channel).
function mvChanSelector(C, chan){
  if(C<=1) return '';
  return `<div class="chm-chan" title="show / trace a different channel">
    <span class="chm-chan-tag">channel</span>
    <button class="mvln-btn" onclick="mvSetChan(-1)"${chan<=0?' disabled':''}>◀</button>
    <span class="mvln-cur">${chan}</span>
    <button class="mvln-btn" onclick="mvSetChan(1)"${chan>=C-1?' disabled':''}>▶</button>
    <span class="mvln-of">of ${C}</span>
  </div>`;
}
// Step the displayed/traced channel, carrying the current (h,w) cell to it.
function mvSetChan(delta){
  const t=trace[currentStep+1], layer=network[currentStep]; if(!t || !layer) return;
  const ctx=chmCtx(t, layer), os=ctx.outShape;
  if(os.length!==4) return;
  const C=chmChannels(os), nc=Math.max(0, Math.min(C-1, _mvChan+delta));
  if(nc===_mvChan) return;
  const H=os[2]||1, W=os[3]||1, hw=H*W, d=_mvState && _mvState.data;
  // Keep the same pixel position, move it onto the new channel.
  if(d && d.kind==='reduce'){
    const cur=Math.max(0, Math.min(d.lineMax||0, _mvLine));
    _mvLine = nc*hw + (cur%hw);
  } else if(_mvState){
    const cur=_mvState.i>=0?_mvState.i:0;
    _mvState.i = nc*hw + (cur%hw);
  }
  _mvChan=nc;
  renderInspectorKeepScroll();
}
// Which output unit the ledger is tracing (reduce → _mvLine; map/io → step i).
function chmTracedUnit(){
  const d=_mvState && _mvState.data;
  if(d && d.kind==='reduce') return _mvLine;
  return (_mvState && _mvState.i>=0) ? _mvState.i : 0;
}
// Paint both heatmaps (reusing the strip painter), ring the traced result cell,
// and (forward only) outline the contributing input region.
function drawComputeHeatmap(){
  const cvs=document.getElementById('chmCanvas'); if(!cvs) return;
  const t=trace[currentStep+1]; if(!t || !t.xOut) return;
  const layer=network[currentStep]; if(!layer) return;
  const ctx=chmCtx(t, layer), chan=chmOutChan(ctx.outShape);
  paintWalkCanvas(cvs, {name:'', shape:ctx.outShape, data:ctx.outData, isInput:false, layerIdx:currentStep, chan}, 200);
  positionChmRing(cvs, t, layer);
  const inCvs=document.getElementById('chmInCanvas');
  if(inCvs && ctx.inData && ctx.inShape && ctx.inShape.length){
    const ich=chmDisplayInChan(t, layer, ctx);
    paintWalkCanvas(inCvs, {name:'', shape:ctx.inShape, data:ctx.inData, isInput:false, layerIdx:currentStep, chan:ich}, 200);
    chmUpdateInMeta(ctx, ich);
    _chmInChanPainted=ich;
    const ov=document.getElementById('chmInOv');
    if(ctx.bwd){ if(ov) ov.innerHTML=''; }   // backward: gradient heatmap only, no patch
    else buildInputRegion(inCvs, t, layer);
  }
}
// Re-label the source plane's caption channel + colorbar to the channel now painted.
function chmUpdateInMeta(ctx, ich){
  if(ctx.inShape.length!==4) return;
  const chEl=document.getElementById('chmInCapCh'); if(chEl) chEl.textContent=ich;
  const r=chmRange(ctx.inShape, ctx.inData, ich);
  const lo=document.getElementById('chmInBarLo'), hi=document.getElementById('chmInBarHi');
  if(lo) lo.textContent=mvNum(r.min);
  if(hi) hi.textContent=mvNum(r.max);
}
// The contributing input cells, in the SAME order the ledger folds its terms, so
// term i ↔ region cell i during playback. Out-of-bounds (padding) → {row:-1}.
function inputRegionCells(t, layer, unit){
  const type=layer.type, ish=t.inShape;
  if(type==='Conv2d' && ish.length===4){
    const K=parseInt(layer.params.kernel_size), S=parseInt(layer.params.stride), P=parseInt(layer.params.padding);
    const Ci=ish[1], H=ish[2], W=ish[3], o=chwOf(t.outShape, unit), cells=[];
    // One cell per (input channel × kernel tap), in the SAME order the ledger folds
    // its terms, so cell index i ↔ ledger term i even across channel boundaries.
    for(let ci=0;ci<Ci;ci++) for(let kh=0;kh<K;kh++) for(let kw=0;kw<K;kw++){
      const ih=o.h*S+kh-P, iw=o.w*S+kw-P;
      cells.push((ih>=0&&ih<H&&iw>=0&&iw<W)?{row:ih,col:iw,chan:ci}:{row:-1,col:-1,chan:ci});
    }
    return cells;
  }
  if((type==='MaxPool2d'||type==='AvgPool2d') && ish.length===4){
    const K=parseInt(layer.params.kernel_size), S=parseInt(layer.params.stride);
    const o=chwOf(t.outShape, unit), cells=[];
    for(let kh=0;kh<K;kh++) for(let kw=0;kw<K;kw++) cells.push({row:o.h*S+kh, col:o.w*S+kw});
    return cells;
  }
  if(type==='Linear' && ish.length===2){
    const B=ish[0]||1, ex=Math.max(0, Math.min(_mvExample, B-1));
    const inF=ish[1], n=Math.min(inF, 16), cells=[];     // 16 = ledger MAX terms
    for(let k=0;k<n;k++) cells.push({row:ex, col:k});    // the selected example's input row
    return cells;
  }
  // map/io & element-preserving layers are 1:1 — no patch. The output ring
  // follows playback instead (see chmSyncPlay), so the moving pixel is the cell.
  return [];
}
// Lay out one overlay div per region cell (positioned by %), then mark the active.
function buildInputRegion(inCvs, t, layer){
  const ov=document.getElementById('chmInOv'); if(!ov) return;
  const W=inCvs.width||1, H=inCvs.height||1;
  const d=_mvState && _mvState.data;
  const shown = (d && d.terms) ? d.terms.length : Infinity;   // rest-folded taps have no ledger row to light
  const activeChan = chmDisplayInChan(t, layer, chmCtx(t, layer));
  const cells=inputRegionCells(t, layer, chmTracedUnit());
  // Keep only the taps on the plane now painted (multi-channel convs cycle planes
  // as you Play) and those the ledger actually shows, tagging each with its ledger index.
  const shownCells=cells.map((c,idx)=>({row:c.row,col:c.col,chan:c.chan,idx}))
    .filter(c=>c.idx<shown && (c.chan===undefined || c.chan===activeChan));
  const num = shownCells.length<=36;   // number the patch when it isn't a dense wall
  const valid=shownCells.filter(c=>c.row>=0 && c.col>=0 && c.row<H && c.col<W);
  let html='';
  if(valid.length){
    // ONE black box around the whole contributing group (not per-pixel).
    const minR=Math.min(...valid.map(c=>c.row)), maxR=Math.max(...valid.map(c=>c.row));
    const minC=Math.min(...valid.map(c=>c.col)), maxC=Math.max(...valid.map(c=>c.col));
    html+=`<div class="chm-rgroup" style="left:${minC/W*100}%;top:${minR/H*100}%;width:${(maxC-minC+1)/W*100}%;height:${(maxR-minR+1)/H*100}%"></div>`;
    // Per-cell: just the k-number + the play highlight (no individual border).
    html+=valid.map(c=>`<div class="chm-rcell" data-idx="${c.idx}" style="left:${c.col/W*100}%;top:${c.row/H*100}%;width:${100/W}%;height:${100/H}%">${num?`<span class="chm-rnum">${c.idx}</span>`:''}</div>`).join('');
  }
  ov.innerHTML=html;
  updateRegionActive();
}
// As the ledger plays, light the input cell whose term is folding in now.
function updateRegionActive(){
  const ov=document.getElementById('chmInOv'); if(!ov || !_mvState) return;
  const i=_mvState.i;
  ov.querySelectorAll('.chm-rcell').forEach(el=>{
    const idx=+el.dataset.idx;
    el.classList.toggle('active', i>=0 && idx===i);
    el.classList.toggle('done', i>=0 && idx<i);
  });
}
// Called from mvDraw on each step: animate the input patch; for map/io kinds the
// traced cell IS the played element, so move the output ring to follow it.
function chmSyncPlay(){
  if(!document.getElementById('chmCanvas')) return;
  const d=_mvState && _mvState.data;
  const t=trace[currentStep+1], layer=network[currentStep];
  // Conv trace: when the Play head steps into taps from a new input/output-filter
  // channel, repaint the source plane (and its patch) so you SEE that channel.
  if(d && d.kind==='reduce' && d.perChanSrc && t && layer){
    const ctx=chmCtx(t, layer), ich=chmDisplayInChan(t, layer, ctx);
    if(ich!==_chmInChanPainted){
      const inCvs=document.getElementById('chmInCanvas');
      if(inCvs && ctx.inData){
        paintWalkCanvas(inCvs, {name:'', shape:ctx.inShape, data:ctx.inData, isInput:false, layerIdx:currentStep, chan:ich}, 200);
        chmUpdateInMeta(ctx, ich);
        if(!ctx.bwd) buildInputRegion(inCvs, t, layer);
      }
      _chmInChanPainted=ich;
    }
  }
  updateRegionActive();
  if(d && d.kind!=='reduce'){
    const cvs=document.getElementById('chmCanvas');
    if(cvs && t && layer) positionChmRing(cvs, t, layer);
  }
}
function positionChmRing(cvs, t, layer){
  const ring=document.getElementById('chmRing'); if(!ring) return;
  const ctx=chmCtx(t, layer), os=ctx.outShape;
  const chan=chmOutChan(os);
  // Forward Linear: ring the single selected pixel — row = example, col = neuron.
  const cell = (!ctx.bwd && layer.type==='Linear' && os.length===2)
    ? {row:Math.max(0, Math.min((os[0]||1)-1, _mvExample)), col:Math.max(0, Math.min((os[1]||1)-1, chmTracedUnit()))}
    : unitToCell(os, chmTracedUnit(), layer.type, chan);
  if(!cell || cell.col>=cvs.width || cell.row>=cvs.height){ ring.style.display='none'; return; }
  ring.style.display='block';
  ring.style.left=(cell.col/cvs.width*100)+'%';
  ring.style.top=(cell.row/cvs.height*100)+'%';
  ring.style.width=(100/cvs.width)+'%';
  ring.style.height=(100/cvs.height)+'%';
}
// clientXY → (row,col) on the canvas grid, or {row:-1} when outside.
function chmHit(e, cvs){
  const r=cvs.getBoundingClientRect();
  if(r.width<=0 || r.height<=0) return {row:-1, col:-1};
  const col=Math.floor((e.clientX-r.left)/(r.width/cvs.width));
  const row=Math.floor((e.clientY-r.top)/(r.height/cvs.height));
  if(col<0||row<0||col>=cvs.width||row>=cvs.height) return {row:-1, col:-1};
  return {row, col};
}
let _chmTip=null, _chmLast=null, _chmTipW=0, _chmTipH=0;   // cache the last hovered cell + tip size
function computeHeatMove(e){
  const cvs=e.currentTarget, t=trace[currentStep+1]; if(!t) return;
  const {row,col}=chmHit(e,cvs);
  if(row<0){ computeHeatLeave(); return; }
  const layer=network[currentStep], ctx=chmCtx(t, layer);
  const role = cvs.classList.contains('chm-out') ? 'out' : 'in';
  if(!_chmTip){ _chmTip=document.createElement('div'); _chmTip.className='chm-tip'; document.body.appendChild(_chmTip); }
  // Rebuild content only when the resolved cell changes — pointermove fires far
  // more often than the cursor crosses a cell. Between boundaries we just trail
  // the tip/loupe to the cursor (cheap), skipping the innerHTML + canvas repaints.
  if(!_chmLast || _chmLast.role!==role || _chmLast.row!==row || _chmLast.col!==col || _chmLast.step!==currentStep){
    // Pair the two planes: the hovered cell is exact, the other is the cell that
    // lines up with it (same position for 1:1 layers, window center for Conv/Pool).
    const ich=chmDisplayInChan(t, layer, ctx), och=chmOutChan(ctx.outShape);
    const inCell  = role==='in'  ? {row,col} : chmCorrespond(ctx, layer, 'out', row, col);
    const outCell = role==='out' ? {row,col} : chmCorrespond(ctx, layer, 'in',  row, col);
    const xv=chmValueAt(ctx.inShape,  ctx.inData,  inCell.row,  inCell.col,  ich);
    const yv=chmValueAt(ctx.outShape, ctx.outData, outCell.row, outCell.col, och);
    const xl=chmLabel(ctx.inShape,  inCell.row,  inCell.col,  layer.type, 'in',  ctx.bwd, ich);
    const yl=chmLabel(ctx.outShape, outCell.row, outCell.col, layer.type, 'out', ctx.bwd, och);
    _chmTip.innerHTML=`<span class="ct-lbl">${xl}</span> = <span class="ct-val">${mvNum(xv)}</span> <span class="ct-arr">→</span> <span class="ct-lbl">${yl}</span> = <span class="ct-val">${mvNum(yv)}</span>`;
    _chmTip.style.display='block';
    _chmTipW=_chmTip.offsetWidth; _chmTipH=_chmTip.offsetHeight;   // measure once per cell
    chmHoverHighlight(ctx, inCell, outCell);
    if(_chmZoom) chmBuildLoupe(role, row, col, t, layer, ctx);
    else if(_chmLoupe) _chmLoupe.style.display='none';
    _chmLast={role, row, col, step:currentStep};
  }
  // Trail the tip to the cursor, flipping left/up when it would overflow an edge.
  let tx=e.clientX+14, ty=e.clientY+14;
  if(tx+_chmTipW>window.innerWidth-6)  tx=Math.max(6, e.clientX-14-_chmTipW);
  if(ty+_chmTipH>window.innerHeight-6) ty=Math.max(6, e.clientY-14-_chmTipH);
  _chmTip.style.left=tx+'px'; _chmTip.style.top=ty+'px';
  if(_chmZoom && _chmLoupe && _chmLoupe.style.display!=='none') chmPlaceLoupe(e);
}
function computeHeatLeave(){
  if(_chmTip) _chmTip.style.display='none';
  if(_chmLoupe) _chmLoupe.style.display='none';
  ['chmHovIn','chmHovOut'].forEach(id=>{ const el=document.getElementById(id); if(el) el.style.display='none'; });
  _chmLast=null;
}
// Light the hovered cell on its plane and the matching cell on the other, so the
// x↔y correspondence is visible on the heatmaps themselves (works with zoom off).
function chmHoverHighlight(ctx, inCell, outCell){
  chmPosHov('chmHovIn',  ctx.inShape,  ctx.inData,  inCell);
  chmPosHov('chmHovOut', ctx.outShape, ctx.outData, outCell);
}
function chmPosHov(id, shape, data, cell){
  const el=document.getElementById(id); if(!el) return;
  const g=chmGridDims(shape, data.length);
  if(!cell || cell.row<0 || cell.col<0 || cell.row>=g.H || cell.col>=g.W){ el.style.display='none'; return; }
  el.style.display='block';
  el.style.left=(cell.col/g.W*100)+'%'; el.style.top=(cell.row/g.H*100)+'%';
  el.style.width=(100/g.W)+'%'; el.style.height=(100/g.H)+'%';
}
// The cell on the OTHER heatmap that lines up with (row,col) on the `from` side.
// Exact for forward Conv/Pool (window center ↔ output pixel) and 1:1 layers; a
// clamped proportional fallback otherwise — so the two loupes mirror sensibly.
function chmCorrespond(ctx, layer, from, row, col){
  const inS=ctx.inShape, outS=ctx.outShape, type=layer.type;
  const cl=(v,hi)=>v<0?0:(v>hi?hi:v);
  const spatial=!ctx.bwd && inS.length===4 && outS.length===4 &&
    (type==='Conv2d'||type==='MaxPool2d'||type==='AvgPool2d');
  if(spatial){
    const K=parseInt(layer.params.kernel_size)||1, S=parseInt(layer.params.stride)||1,
          P=parseInt(layer.params.padding)||0, h=(K-1)>>1;
    return from==='out'
      ? {row:cl(row*S+h-P,(inS[2]||1)-1),  col:cl(col*S+h-P,(inS[3]||1)-1)}        // → input window center
      : {row:cl(Math.round((row-h+P)/S),(outS[2]||1)-1), col:cl(Math.round((col-h+P)/S),(outS[3]||1)-1)};
  }
  const tgt = from==='out' ? inS : outS;
  const g=chmGridDims(tgt, (from==='out'?ctx.inData:ctx.outData).length);
  return {row:cl(row,g.H-1), col:cl(col,g.W-1)};
}
// Linked hover loupes: magnify BOTH the input (x) and output (y) planes at once.
// The hovered plane zooms tight on its cell; the partner shows the WHOLE region
// that connects to it — the K×K patch / pool window / input row that feeds the
// output cell (or, hovering the input, the output pixel it lands on).
let _chmLoupe=null;
// Repaint the loupe canvases for the hovered cell. Position is handled separately
// (chmPlaceLoupe) so the cursor-trail on every move stays cheap.
function chmBuildLoupe(role, row, col, t, layer, ctx){
  const outCvs=document.getElementById('chmCanvas'), inCvs=document.getElementById('chmInCanvas');
  if(!outCvs){ if(_chmLoupe) _chmLoupe.style.display='none'; return; }
  const bwd=ctx.bwd;
  if(!_chmLoupe){
    _chmLoupe=document.createElement('div'); _chmLoupe.className='chm-loupe';
    _chmLoupe.innerHTML=`<div class="clp-unit"><div class="clp-cap"></div><canvas class="clp-cvs"></canvas></div>
      <div class="clp-arrow">→</div>
      <div class="clp-unit"><div class="clp-cap"></div><canvas class="clp-cvs"></canvas></div>`;
    document.body.appendChild(_chmLoupe);
    const caps=_chmLoupe.querySelectorAll('.clp-cap'), cvss=_chmLoupe.querySelectorAll('.clp-cvs');
    _chmLoupe._capIn=caps[0]; _chmLoupe._capOut=caps[1]; _chmLoupe._in=cvss[0]; _chmLoupe._out=cvss[1];
  }
  let inSpec, outSpec;
  if(role==='out'){
    outSpec={cvs:outCvs, cells:[{row,col}], primary:{row,col}};         // tight on the hovered output cell
    const unit=cellToUnit(ctx.outShape, row, col, layer.type, chmOutChan(ctx.outShape));
    const patch=bwd?[]:inputRegionCells(t, layer, unit).filter(c=>c.row>=0 && c.col>=0 && (c.chan===undefined || c.chan===0));
    const cc=patch.length?null:chmCorrespond(ctx, layer, 'out', row, col);
    inSpec = patch.length ? {cvs:inCvs, cells:patch}                    // the contributing patch
                          : {cvs:inCvs, cells:[cc], primary:cc};
  } else {
    inSpec={cvs:inCvs, cells:[{row,col}], primary:{row,col}};           // tight on the hovered input cell
    const oc=chmCorrespond(ctx, layer, 'in', row, col);
    outSpec={cvs:outCvs, cells:[oc], primary:oc};
  }
  chmPaintLoupe(_chmLoupe._in,  inSpec);
  chmPaintLoupe(_chmLoupe._out, outSpec);
  _chmLoupe._capIn.innerHTML = bwd?'∂L/∂y':'input (x)';
  _chmLoupe._capOut.innerHTML= bwd?'∂L/∂x':'output (y)';
  _chmLoupe.style.display=inCvs?'flex':'none';
}
// Park the loupe above-left of the cursor; flip into view near the edges.
function chmPlaceLoupe(e){
  const PW=300, PH=160;
  let lx=e.clientX-PW-18, ly=e.clientY-PH-12;
  if(lx<6) lx=Math.min(e.clientX+22, window.innerWidth-PW-6);
  if(ly<6) ly=Math.min(e.clientY+22, window.innerHeight-PH-6);
  _chmLoupe.style.left=Math.max(6,lx)+'px'; _chmLoupe.style.top=Math.max(6,ly)+'px';
}
// Draw one magnified plane. `spec.cells` set the framed region (centered, span
// auto-fit); a group box outlines the whole region, each cell gets a faint
// outline, and spec.primary (if any) gets the solid black cell box.
function chmPaintLoupe(canvasEl, spec){
  if(!canvasEl) return;
  const SIZE=120, cells=spec.cells||[];
  const rows=cells.map(c=>c.row), cols=cells.map(c=>c.col);
  const minR=Math.min(...rows), maxR=Math.max(...rows), minC=Math.min(...cols), maxC=Math.max(...cols);
  const cR=(minR+maxR)/2, cC=(minC+maxC)/2;
  const span=Math.max(7, (maxR-minR+1)+2, (maxC-minC+1)+2);   // fit the region + margin
  const scale=SIZE/span;
  canvasEl.width=SIZE; canvasEl.height=SIZE;
  const lc=canvasEl.getContext('2d'); lc.imageSmoothingEnabled=false; lc.clearRect(0,0,SIZE,SIZE);
  const tx=SIZE/2-(cC+0.5)*scale, ty=SIZE/2-(cR+0.5)*scale;
  if(spec.cvs && spec.cvs.width){
    lc.save(); lc.translate(tx, ty);
    lc.drawImage(spec.cvs, 0,0, spec.cvs.width*scale, spec.cvs.height*scale);
    lc.restore();
  }
  const cellBox=(r,c)=>({x:tx+c*scale, y:ty+r*scale, w:scale, h:scale});
  // Faint outline on each contributing cell.
  if(cells.length>1){
    lc.lineWidth=1; lc.strokeStyle='rgba(255,255,255,.75)';
    cells.forEach(c=>{ const b=cellBox(c.row,c.col); lc.strokeRect(b.x+.5,b.y+.5,b.w-1,b.h-1); });
    // Group box around the whole region.
    const g={x:tx+minC*scale, y:ty+minR*scale, w:(maxC-minC+1)*scale, h:(maxR-minR+1)*scale};
    lc.lineWidth=2; lc.strokeStyle='#000'; lc.strokeRect(g.x,g.y,g.w,g.h);
    lc.lineWidth=1; lc.strokeStyle='rgba(255,255,255,.9)'; lc.strokeRect(g.x-1.5,g.y-1.5,g.w+3,g.h+3);
  }
  // Solid box on the focused single cell.
  if(spec.primary){
    const b=cellBox(spec.primary.row, spec.primary.col);
    lc.lineWidth=2; lc.strokeStyle='#000'; lc.strokeRect(b.x,b.y,b.w,b.h);
    lc.lineWidth=1; lc.strokeStyle='rgba(255,255,255,.9)'; lc.strokeRect(b.x+1.5,b.y+1.5,b.w-3,b.h-3);
  }
}
// Click a cell → point the ledger at that unit (reduce) or scrub to it (map/io).
function computeHeatClick(e){
  const cvs=e.currentTarget, t=trace[currentStep+1]; if(!t) return;
  const layer=network[currentStep], d=_mvState && _mvState.data, ctx=chmCtx(t, layer);
  const {row,col}=chmHit(e,cvs); if(row<0) return;
  const os=ctx.outShape;
  // Forward Linear: the output pixel's row picks the batch example, col the neuron.
  if(!ctx.bwd && layer.type==='Linear' && os.length===2){
    const B=os[0]||1, outF=os[1]||1;
    const ne=Math.max(0, Math.min(B-1, row)), nl=Math.max(0, Math.min(outF-1, col));
    if(ne!==_mvExample || nl!==_mvLine){ _mvExample=ne; _mvLine=nl; renderInspectorKeepScroll(); }
    return;
  }
  const chan=chmOutChan(os);
  const unit=cellToUnit(os, row, col, layer.type, chan);
  if(d && d.kind==='reduce'){
    const max=d.lineMax||0, nl=Math.max(0, Math.min(max, unit));
    if(nl!==_mvLine){ _mvLine=nl; renderInspectorKeepScroll(); }
  } else if(_mvState){
    _mvState.i=Math.max(0, Math.min(mvMax(), unit)); mvDraw(); positionChmRing(cvs, t, layer);
  }
}

// Vertical ledger: one row per term, with a running Σ column you watch build.
// Reads top-to-bottom and scrolls vertically, so nothing runs off the right edge.
function mathVizHTML(d){
  const C=d.cols||{}, aCls=d.aRole==='grad'?'num-grad':'num-data', accCls=d.accClass||'';
  // A short label/value list: used where a stage is one number, not a reduction.
  if(d.kind==='scalar'){
    const rows=d.rows.map((r,i)=>
      `<div class="ldg-row ldg-scalar${i===d.rows.length-1?' ldg-out':''}">
        <span class="lc-k">${r.label}</span>
        <span class="num num-data">${mvNum(r.val)}</span>
      </div>`).join('');
    return mvCard(d, `<div class="ledger"><div class="ledger-scroll">${rows}</div></div>`);
  }
  // One attention row as labelled bars, so "sums to 1" is visible, not asserted.
  if(d.kind==='attnrow'){
    let mx=0; for(const r of d.row) if(r.weight>mx) mx=r.weight;
    const bars=d.row.map(r=>
      `<div class="attnbar-row" title="attends to ${r.label}: ${r.weight.toFixed(4)}">
        <span class="attnbar-lbl">${r.label}</span>
        <span class="attnbar-track"><span class="attnbar-fill" style="width:${mx>0?(r.weight/mx*100):0}%"></span></span>
        <span class="num num-data attnbar-val">${r.weight.toFixed(4)}</span>
      </div>`).join('');
    return mvCard(d, `<div class="attnbars">${bars}
      <div class="attnbar-sum">total = <span class="acc">${d.sum.toFixed(4)}</span></div></div>`);
  }
  if(d.kind==='reduce'){
    // Pooling has no weight/product columns — a slimmer 3-column ledger.
    const gcls=d.noProd?'ldg-reduce3':'ldg-reduce';
    const head=d.noProd
      ? `<div class="ldg-row ldg-head ${gcls}"><span class="lc-k">${C.k||'k'}</span><span>${C.a||'x'}</span><span class="lc-acc-h ${accCls}">${C.acc||'Σ so far'}</span></div>`
      : `<div class="ldg-row ldg-head ${gcls}"><span class="lc-k">${C.k||'k'}</span><span>${C.a||'x[k]'}</span><span>${C.b||'W'}</span><span>${C.p||'·'}</span><span class="lc-acc-h ${accCls}">${C.acc||'Σ so far'}</span></div>`;
    let body='';
    d.terms.forEach((tm,k)=>{
      const kc=tm.pos!=null?tm.pos:k;
      body+=d.noProd
        ? `<div class="ldg-row ${gcls} pending" id="ldg-${k}"><span class="lc-k">${kc}</span><span class="num ${aCls}">${mvNum(tm.x)}</span><span class="lc-acc ${accCls}" id="ldg-acc-${k}">·</span></div>`
        : `<div class="ldg-row ${gcls} pending" id="ldg-${k}"><span class="lc-k">${kc}</span><span class="num ${aCls}">${mvNum(tm.x)}</span><span class="num num-weight">${mvNum(tm.w)}</span><span class="lc-p">${mvNum(tm.p)}</span><span class="lc-acc ${accCls}" id="ldg-acc-${k}">·</span></div>`;
    });
    let ri=d.terms.length;
    if(d.rest){
      body+=`<div class="ldg-row ${gcls} pending" id="ldg-${ri}">
        <span class="lc-k">+${d.rest.count}</span>
        <span class="num ${aCls}">…</span><span class="num num-weight">…</span>
        <span class="lc-p">${mvNum(d.rest.sum)}</span>
        <span class="lc-acc ${accCls}" id="ldg-acc-${ri}">·</span></div>`;
      ri++;
    }
    const fr=d.finalRow||{k:'=', b:'', p:''};
    body+=d.noProd
      ? `<div class="ldg-row ${gcls} ldg-out pending" id="ldg-${ri}"><span class="lc-k">${fr.k}</span><span class="lc-p">${fr.p||''}</span><span class="lc-acc ${accCls}" id="ldg-acc-${ri}">·</span></div>`
      : `<div class="ldg-row ${gcls} ldg-out pending" id="ldg-${ri}"><span class="lc-k">${fr.k}</span><span></span><span class="num num-weight">${fr.b||''}</span><span class="lc-p">${fr.p||''}</span><span class="lc-acc ${accCls}" id="ldg-acc-${ri}">·</span></div>`;
    // Where the numbers come from: the source vectors the ledger pulls apart.
    const SRC=10, ell=(d.terms.length>SRC||d.rest)?' …':'';
    const srcRows=(d.sources||[]).map(s=>{
      const cls=s.role==='grad'?'num-grad':s.role==='weight'?'num-weight':'num-data';
      const vals=s.vals.slice(0,SRC).map(v=>`<span class="num ${cls}">${mvNum(v)}</span>`).join(', ')+ell;
      return `<div class="ldg-src-row"><span class="ldg-src-lbl">${s.sym} ${s.name} <span class="ldg-src-from">${s.from}</span></span><span class="ldg-src-vals">[${vals}]</span></div>`;
    }).join('');
    const sources=(d.sources&&d.sources.length)?`<div class="ldg-src"><div class="ldg-src-head">${d.srcHead||''}</div>${srcRows}</div>`:'';
    const grid=sources+`<div class="ledger"><div class="ledger-scroll">${head}${body}</div></div>`;
    return mvCard(d, grid);
  }
  // map / io: walk elements one per row (no accumulation)
  const pCls=d.pRole==='grad'?'num-grad':'num-data';
  const head=`<div class="ldg-row ldg-head ldg-map">
    <span class="lc-k">${C.k||'i'}</span><span>${C.a||'x'}</span><span>${C.p||'y'}</span></div>`;
  let body='';
  d.terms.forEach((tm,k)=>{
    body+=`<div class="ldg-row ldg-map pending" id="ldg-${k}">
      <span class="lc-k">${k}</span>
      <span class="num ${aCls}">${tm.x==null?'':mvNum(tm.x)}</span>
      <span class="num ${pCls}">${mvNum(tm.y)}</span></div>`;
  });
  const more=d.total>d.terms.length?`<div class="ldg-more">… +${d.total-d.terms.length} more elements (same rule applies)</div>`:'';
  const grid=`<div class="ledger"><div class="ledger-scroll">${head}${body}</div>${more}</div>`;
  return mvCard(d, grid);
}

function mvMax(){
  const d=_mvState.data;
  if(!d.terms) return 0;                                      // static card: nothing to step
  if(d.kind==='reduce') return d.terms.length + (d.rest?1:0); // final index = bias step
  return d.terms.length-1;
}
function mvStop(){
  if(_mvTimer){ clearInterval(_mvTimer); _mvTimer=null; }
  const b=document.getElementById('mv-play'); if(b) b.textContent='▶ Play';
}
function mvSetup(t, layer){
  mvStop();
  const d=mathVizData(t, layer);
  _mvState = d ? {data:d, i:-1} : null;
  return d;
}
function mvReset(){ if(!_mvState) return; mvStop(); _mvState.i=-1; mvDraw(); }
function mvStep(){
  if(!_mvState) return;
  const m=mvMax();
  if(_mvState.i<m){ _mvState.i++; mvDraw(); }
  if(_mvState.i>=m) mvStop();
}
function mvPlay(){
  if(!_mvState) return;
  if(_mvTimer){ mvStop(); return; }
  if(_mvState.i>=mvMax()) _mvState.i=-1;        // replay from the top
  const b=document.getElementById('mv-play'); if(b) b.textContent='❚❚ Pause';
  _mvTimer=setInterval(()=>{ mvStep(); if(_mvState.i>=mvMax()) mvStop(); }, 750);
  mvStep();
}
function mvDraw(){
  if(!_mvState) return;
  const d=_mvState.data, i=_mvState.i;
  const sumEl=document.getElementById('mv-sum');
  const statEl=document.getElementById('mv-status');
  if(!sumEl){ mvStop(); return; }              // widget gone (tab/step changed)
  // Apply a row state and (optionally) reveal its cumulative Σ.
  const setRow=(idx,acc)=>{
    const row=document.getElementById('ldg-'+idx); if(!row) return null;
    const st = i<0 ? 'pending' : (i>idx ? 'done' : (i===idx ? 'active' : 'pending'));
    row.classList.toggle('pending', st==='pending');
    row.classList.toggle('active', st==='active');
    row.classList.toggle('done', st==='done');
    const accEl=document.getElementById('ldg-acc-'+idx);
    if(accEl) accEl.textContent = (st==='pending') ? '·' : mvNum(acc);
    // Keep the active row visible WITHOUT scrolling earlier rows off behind the
    // sticky header — only nudge when the row is actually outside the viewport.
    if(st==='active'){
      const sc=row.parentElement;
      if(sc && sc.scrollHeight>sc.clientHeight){
        const hdr=sc.querySelector('.ldg-head'), hH=hdr?hdr.offsetHeight:0;
        const scR=sc.getBoundingClientRect(), rR=row.getBoundingClientRect();
        if(rR.top < scR.top+hH) sc.scrollTop -= (scR.top+hH - rR.top) + row.offsetHeight;
        else if(rR.bottom > scR.bottom) sc.scrollTop += (rR.bottom - scR.bottom);
      }
    }
    return st;
  };

  const accCls=d.accClass||'';
  if(d.kind==='reduce'){
    const op=d.op||'sum', isMax=op==='max', glyph=isMax?'max':'Σ';
    const contribOf=tm=> tm.p!==undefined ? tm.p : tm.x;   // product, or raw value for pooling
    const nT=d.terms.length, L=nT+(d.rest?1:0);
    let acc = isMax ? -Infinity : 0;
    for(let k=0;k<nT;k++){ const rev=i>=k; if(rev){ const cv=contribOf(d.terms[k]); acc=isMax?Math.max(acc,cv):acc+cv; } setRow(k, acc); }
    if(d.rest){ const rev=i>=nT; if(rev) acc+=d.rest.sum; setRow(nT, acc); }   // rest only exists for sums
    if(i>=L) acc=d.out;                                  // final step → result
    setRow(L, acc);
    const accSym=d.accSym||'', what=d.noProd?'value':'product';
    if(i<0) sumEl.innerHTML=`Press <b>Play</b> (or <b>Step ›</b>) to fold in one ${what} at a time and watch <span class="acc ${accCls}">${glyph}</span> build toward ${accSym}.`;
    else if(i<L) sumEl.innerHTML=`running ${glyph} through ${d.cols&&d.cols.k||'k'} ≤ ${i} &nbsp;=&nbsp; <span class="acc ${accCls}">${mvNum(acc)}</span>`;
    else if(d.hasBias) sumEl.innerHTML=`Σ ${what}s + <span class="sym-b">b</span> (${mvNum(d.bias)}) &nbsp;=&nbsp; <span class="acc ${accCls}">${mvNum(d.out)}</span> &nbsp;→&nbsp; ${accSym}`;
    else if(op==='mean') sumEl.innerHTML=`Σ ÷ k² (${d.count}) &nbsp;=&nbsp; <span class="acc ${accCls}">${mvNum(d.out)}</span> &nbsp;→&nbsp; ${accSym}`;
    else sumEl.innerHTML=`${glyph} &nbsp;=&nbsp; <span class="acc ${accCls}">${mvNum(d.out)}</span> &nbsp;→&nbsp; ${accSym}`;
    if(statEl) statEl.textContent = i<0?'':(i<L?`term ${i+1} / ${L}`:'done');
  } else {
    const n=d.terms.length, single=(d.lineMax||0)>0;   // line-selected single element (e.g. pooling bwd)
    for(let k=0;k<n;k++) setRow(k, 0);
    if(i<0) sumEl.innerHTML=single
      ? `Press <b>Play</b> (or <b>Step ›</b>) to evaluate this one element.`
      : `Each element is independent, so press <b>Play</b> to walk across.`;
    else {
      const tm=d.terms[i];
      if(d.kind==='map'){
        // Single line-selected trace already names its element (with coords) in accSym.
        const sym=single?(d.accSym||'') : (d.dir==='bwd'?`<span class="grad-val">∂L/∂x[${i}]</span>`:`<span class="sym-y">y[${i}]</span>`);
        const ac=d.pRole==='grad'?'acc-grad':'';
        sumEl.innerHTML=tm.expr
          ? `${sym} = ${tm.expr} = <span class="acc ${ac}">${mvNum(tm.y)}</span>`
          : `${sym} = <span class="acc ${ac}">${mvNum(tm.y)}</span>`;
      } else {
        sumEl.innerHTML=`position ${i}: &nbsp;<span class="sym-x">x</span> = <span class="num num-data">${mvNum(tm.x)}</span> &nbsp;→&nbsp; <span class="sym-y">y</span> = <span class="acc">${mvNum(tm.y)}</span>`;
      }
    }
    if(statEl) statEl.textContent = i<0?'':(single?'done':`element ${i+1} / ${n}${d.total>n?' (of '+d.total+')':''}`);
  }
  chmSyncPlay();   // animate the input patch / move the output ring with playback
}

// PyTorch code blocks for one layer, as an HTML string (reused by the Layer
// walkthrough's collapsible "PyTorch" beat).
function codeBlocksHTML(t, layer, def) {
  const w=layer.weights;
  const wshape = w.W
    ? (layer.type==='Linear'
        ? [parseInt(layer.params.out_features), parseInt(layer.params.in_features)]
        : [parseInt(layer.params.out_channels), parseInt(layer.params.in_channels), parseInt(layer.params.kernel_size), parseInt(layer.params.kernel_size)])
    : null;
  return `
    <div class="insp-section">
      <div class="insp-label">PyTorch Layer</div>
      <div class="code-block">${def.pytorch(layer.params)}</div>
    </div>
    <div class="insp-section">
      <div class="insp-label">In a Module</div>
      <div class="code-block"><span class="ck">class</span> <span class="ct">Net</span>(nn.Module):
  <span class="ck">def</span> <span class="cf">__init__</span>(self):
    <span class="ck">super</span>().__init__()
    self.layer = ${def.pytorch(layer.params).split('\n')[0]}

  <span class="ck">def</span> <span class="cf">forward</span>(self, x):
    <span class="ck">return</span> self.layer(x)  <span class="cc"># ${t.inShape.join('×')} → ${t.outShape.join('×')}</span></div>
    </div>
    <div class="insp-section">
      <div class="insp-label">Gradient Access</div>
      <div class="code-block"><span class="cc"># After loss.backward():</span>
${wshape?`self.layer.weight.grad  <span class="cc"># ${JSON.stringify(wshape)}</span>
self.layer.bias.grad    <span class="cc"># [${w.b.length}]</span>`:`<span class="cc"># ${layer.type} has no learnable parameters</span>`}</div>
    </div>`;
}
function renderCodeTab(body, t, layer, def) { body.innerHTML=codeBlocksHTML(t, layer, def); }


// ══════════════════════════════════════════════
//  ATTENTION MAPS
// ══════════════════════════════════════════════
// One S×S map per head, on a shared scale so heads are visually comparable.
// Caps size: H·S² grows fast and a 64-token sentence would freeze the page.
const ATTN_MAX_TOKENS = 32, ATTN_MAX_HEADS = 8;

function attnMapData(layer, t){
  const w=layer.weights;
  if(!w || !w._attn) return null;
  const D=parseInt(layer.params.embed_dim), H=parseInt(layer.params.num_heads);
  const S=t.inShape[1];
  const truncated = S > ATTN_MAX_TOKENS || H > ATTN_MAX_HEADS;
  const sn=Math.min(S, ATTN_MAX_TOKENS), hn=Math.min(H, ATTN_MAX_HEADS);
  const labels=[];
  for(let i=0;i<sn;i++) labels.push((_tokenLabels && _tokenLabels[i]) || String(i));
  const maps=[];
  for(let h=0;h<hn;h++){
    const m=new Float32Array(sn*sn);
    for(let i=0;i<sn;i++) for(let j=0;j<sn;j++) m[i*sn+j]=w._attn[(h*S+i)*S+j];
    maps.push(m);
  }
  return {H:hn, S:sn, labels, maps, truncated};
}

// The grid of per-head maps. Weights are already 0..1 (each row is a softmax),
// so every head shares one scale and the maps are directly comparable.
function attnMapsHTML(layer, t){
  const d=attnMapData(layer, t);
  if(!d) return '';
  const cols = d.H===1 ? 1 : d.H<=4 ? 2 : 4;
  // Cells are 1fr so a 32-token map shrinks to fit, but cap the whole grid at
  // 34px per column: a 3x3 map in a single-head layout would otherwise stretch
  // each cell across the panel and look like a colour swatch, not a matrix.
  const gcol = `grid-template-columns:repeat(${d.S},minmax(0,1fr));max-width:${d.S*34}px`;
  const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');
  const cells=[];
  for(let h=0;h<d.H;h++){
    const m=d.maps[h];
    let rows='';
    for(let i=0;i<d.S;i++){
      let tds='';
      for(let j=0;j<d.S;j++){
        const v=m[i*d.S+j];
        const [r,g,b]=jetColor(v);
        tds+=`<span class="am-cell" style="background:rgb(${r},${g},${b})"
          title="&quot;${esc(d.labels[i])}&quot; attends to &quot;${esc(d.labels[j])}&quot;: ${v.toFixed(4)}"></span>`;
      }
      rows+=`<div class="am-row"><span class="am-rlbl" title="${esc(d.labels[i])}">${esc(d.labels[i])}</span>
        <span class="am-cells" style="${gcol}">${tds}</span></div>`;
    }
    const colLbls=d.labels.map(l=>`<span class="am-clbl" title="${esc(l)}">${esc(l)}</span>`).join('');
    cells.push(`<div class="am-cell-wrap">
      <div class="am-head">Head ${h}</div>
      <div class="am-grid">${rows}
        <div class="am-row"><span class="am-rlbl"></span>
          <span class="am-cells" style="${gcol}">${colLbls}</span></div>
      </div>
    </div>`);
  }
  const trunc = d.truncated
    ? `<div class="am-note">Showing the first ${ATTN_MAX_TOKENS} tokens and ${ATTN_MAX_HEADS} heads. Larger inputs are trimmed to keep the page responsive.</div>`
    : '';
  return `${trunc}
    <div class="am-wrap" style="grid-template-columns:repeat(${cols},minmax(0,1fr))">${cells.join('')}</div>
    <div class="am-caption">Each row sums to 1. Row i is what token i attends to. With more than one head, compare the maps: heads usually specialize, one tracking the neighbouring word, another tracking longer-range structure.</div>`;
}
