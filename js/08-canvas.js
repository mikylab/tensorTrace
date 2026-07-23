// ══════════════════════════════════════════════
//  LAYER PALETTE
// ══════════════════════════════════════════════
let _paletteGroupOpen = {};   // group name → open? (defaults open)
function buildPalette() {
  const pal = document.getElementById('layerPalette');
  pal.innerHTML='';
  const groups = {};
  for (const [name,def] of Object.entries(LAYER_DEFS)) {
    if (!groups[def.group]) groups[def.group]=[];
    groups[def.group].push(name);
  }
  for (const [grp,layers] of Object.entries(groups)) {
    const open = _paletteGroupOpen[grp]!==false;
    const wrap=document.createElement('div');
    wrap.className='layer-group'+(open?'':' collapsed');
    wrap.dataset.group=grp;
    const head=document.createElement('div');
    head.className='layer-group-label';
    head.innerHTML=`<span class="lg-caret">▾</span><span class="lg-name">${grp}</span><span class="lg-count">${layers.length}</span>`;
    head.onclick=()=>toggleLayerGroup(grp);
    wrap.appendChild(head);
    const items=document.createElement('div');
    items.className='layer-group-items';
    for (const name of layers) {
      const def=LAYER_DEFS[name];
      const el=document.createElement('div');
      el.className='palette-item'; el.draggable=true;
      el.title=def.desc; el.dataset.name=name.toLowerCase();
      el.innerHTML=`<div class="pi-dot" style="background:${def.color}"></div><div class="pi-name">${name}</div>`;
      el.addEventListener('dragstart', e=>{ dragType=name; e.dataTransfer.effectAllowed='copy'; });
      el.addEventListener('dragend', ()=>{ dragType=null; clearInsertLine(); const z=document.getElementById('dropZone'); if(z) z.classList.remove('drag-over'); });
      items.appendChild(el);
    }
    wrap.appendChild(items);
    pal.appendChild(wrap);
  }
}
function toggleLayerGroup(grp) {
  _paletteGroupOpen[grp] = _paletteGroupOpen[grp]===false;   // flip (default open)
  const wrap=document.querySelector(`.layer-group[data-group="${CSS.escape(grp)}"]`);
  if (wrap) wrap.classList.toggle('collapsed', _paletteGroupOpen[grp]===false);
}
// Filter the palette by a substring of the layer name. Matching groups auto-open;
// groups with no match hide entirely so the list stays short.
function filterPalette(q) {
  q=(q||'').trim().toLowerCase();
  document.querySelectorAll('#layerPalette .layer-group').forEach(wrap=>{
    let any=false;
    wrap.querySelectorAll('.palette-item').forEach(el=>{
      const hit = !q || el.dataset.name.includes(q);
      el.style.display = hit?'':'none';
      if (hit) any=true;
    });
    wrap.style.display = any?'':'none';
    // While filtering, force-open matching groups so hits are visible.
    if (q) wrap.classList.toggle('collapsed', !any);
    else wrap.classList.toggle('collapsed', _paletteGroupOpen[wrap.dataset.group]===false);
  });
}

// ── Panel collapse — give the canvas/walkthrough full width on demand ─────────
// Both panels default open; state persists across reloads.
function setPanelCollapsed(which, collapsed) {
  const ws=document.querySelector('.workspace');
  const cls = which==='sidebar' ? 'sidebar-collapsed' : 'inspector-collapsed';
  ws.classList.toggle(cls, collapsed);
  const btn=document.getElementById(which==='sidebar'?'sidebarToggle':'inspectorToggle');
  if (btn) {
    const arrow = which==='sidebar' ? (collapsed?'⟩':'⟨') : (collapsed?'⟨':'⟩');
    btn.textContent=arrow;
    btn.title=(collapsed?'Show the ':'Hide the ')+(which==='sidebar'?'layer sidebar':'inspector');
  }
  try { localStorage.setItem('tt-'+which, collapsed?'1':'0'); } catch(e){}
}
function toggleSidebar()   { const ws=document.querySelector('.workspace'); setPanelCollapsed('sidebar',   !ws.classList.contains('sidebar-collapsed')); }
function toggleInspector() { const ws=document.querySelector('.workspace'); setPanelCollapsed('inspector', !ws.classList.contains('inspector-collapsed')); }
function restorePanels() {
  try {
    setPanelCollapsed('sidebar',   localStorage.getItem('tt-sidebar')==='1');
    setPanelCollapsed('inspector', localStorage.getItem('tt-inspector')==='1');
  } catch(e){}
}

// ── Canvas density — skinny mode collapses inactive layers to one row ──────
let canvasDensity = 'full';   // 'full' | 'skinny'; persists across reloads
function toggleCanvasDensity() {
  canvasDensity = canvasDensity==='skinny' ? 'full' : 'skinny';
  syncDensityButton();
  try { localStorage.setItem('tt-density', canvasDensity); } catch(e){}
  renderNetwork();
}
function syncDensityButton() {
  const b=document.getElementById('densityToggle');
  if (!b) return;
  b.classList.toggle('on', canvasDensity==='skinny');
  b.textContent = canvasDensity==='skinny' ? '☰ Skinny: on' : '☰ Skinny: off';
}
function restoreCanvasDensity() {
  try { canvasDensity = localStorage.getItem('tt-density')==='skinny' ? 'skinny' : 'full'; } catch(e){}
  syncDensityButton();
}

// ── Dataflow lane — vertical thumbnail rail toggled on/off, off by default ─
let dataflowOn = false;      // whether the user has turned the lane on; persists across reloads
function toggleDataflowLane() {
  dataflowOn = !dataflowOn;
  syncDataflowToggleButton();
  try { localStorage.setItem('tt-dataflow', dataflowOn?'1':'0'); } catch(e){}
  renderDataflowLane();
}
function syncDataflowToggleButton() {
  const b=document.getElementById('dataflowToggle');
  if (!b) return;
  b.classList.toggle('on', dataflowOn);
  b.textContent = dataflowOn ? '▤ Dataflow: on' : '▤ Dataflow: off';
}
function restoreDataflowLane() {
  try { dataflowOn = localStorage.getItem('tt-dataflow')==='1'; } catch(e){}
  syncDataflowToggleButton();
}
// Re-render whenever the canvas or its toolbar actually changes size (button
// wrapping, the lane's own width transition settling, window resize, etc.)
// instead of guessing a fixed delay — self-terminating, since renderDataflowLane()
// re-affirms the same --dataflow-w value each time and doesn't itself trigger
// further resizes once the browser-driven transition/reflow is done.
let _dfResizeObserver=null;
function initDataflowResizeWatch(){
  if (_dfResizeObserver || typeof ResizeObserver==='undefined') return;
  const canvasEl=document.querySelector('.network-canvas');
  const toolbar=document.querySelector('.canvas-toolbar');
  if (!canvasEl) return;
  _dfResizeObserver=new ResizeObserver(()=>{ if (dataflowOn) renderDataflowLane(); });
  _dfResizeObserver.observe(canvasEl);
  if (toolbar) _dfResizeObserver.observe(toolbar);
}

// ══════════════════════════════════════════════
//  DRAG & DROP
// ══════════════════════════════════════════════
// Where, in the node list, would a drop at this pointer position land?
function canvasInsertIndex(e) {
  const zone=document.getElementById('dropZone');
  if (!zone) return network.length;
  const nodes=[...zone.querySelectorAll('.net-node')];
  for (let i=0;i<nodes.length;i++) {
    const r=nodes[i].getBoundingClientRect();
    if (e.clientY < r.top + r.height/2) return i;
  }
  return nodes.length;
}
function showInsertLine(idx) {
  clearInsertLine();
  const zone=document.getElementById('dropZone');
  if (!zone) return;
  const nodes=[...zone.querySelectorAll('.net-node')];
  if (nodes.length===0) return; // empty state just uses the drag-over highlight
  const line=document.createElement('div');
  line.className='drop-insert-line'; line.id='dropInsertLine';
  if (idx>=nodes.length) zone.appendChild(line);
  else zone.insertBefore(line, nodes[idx]);
}
function clearInsertLine() { const l=document.getElementById('dropInsertLine'); if (l) l.remove(); }

function handleDragOver(e) {
  e.preventDefault();
  if (compareMode) return;               // reorder/insert is single-mode only
  const z=document.getElementById('dropZone'); if (z) z.classList.add('drag-over');
  if (dragType || dragNodeIdx!==null) {
    e.dataTransfer.dropEffect = dragNodeIdx!==null?'move':'copy';
    clearInsertLine();                      // measure node positions without the stale line
    showInsertLine(canvasInsertIndex(e));
  }
}
function handleDragLeave(e) {
  // Only clear once the pointer actually leaves the canvas (not when crossing child nodes).
  if (e.currentTarget.contains(e.relatedTarget)) return;
  const z=document.getElementById('dropZone'); if (z) z.classList.remove('drag-over');
  clearInsertLine();
}
function handleDrop(e) {
  e.preventDefault();
  const z=document.getElementById('dropZone'); if (z) z.classList.remove('drag-over');
  if (compareMode) { dragType=null; dragNodeIdx=null; clearInsertLine(); return; }
  clearInsertLine();                        // measure without the line in the layout
  const idx=canvasInsertIndex(e);
  if (dragNodeIdx!==null) { moveLayer(dragNodeIdx, idx); dragNodeIdx=null; }
  else if (dragType) { addLayer(dragType, idx); dragType=null; }
}

// Reorder: a node's grip handle started/ended a drag.
function nodeDragStart(e, idx) {
  dragNodeIdx=idx;
  e.dataTransfer.effectAllowed='move';
  try { e.dataTransfer.setData('text/plain', String(idx)); } catch(_) {}
  const node=e.target.closest('.net-node'); if (node) node.classList.add('dragging');
}
function nodeDragEnd() {
  dragNodeIdx=null; clearInsertLine();
  const z=document.getElementById('dropZone'); if (z) z.classList.remove('drag-over');
  document.querySelectorAll('.net-node.dragging').forEach(n=>n.classList.remove('dragging'));
}

// ══════════════════════════════════════════════
//  NETWORK MANAGEMENT
// ══════════════════════════════════════════════
function addLayer(type, pos) {
  const def = LAYER_DEFS[type];
  const params = {...def.defaultParams};
  // Insert at `pos` (default: append). Auto-wire from the layer that ends up before it.
  const at = (pos===undefined || pos<0 || pos>network.length) ? network.length : pos;
  const prev = at>0 ? network[at-1] : null;
  if (type==='Linear' && prev) {
    if (prev.type==='Linear') params.in_features=parseInt(prev.params.out_features);
    else if (prev.type==='Flatten') params.in_features=4; // placeholder
  }
  if (type==='BatchNorm1d' && prev) {
    if (prev.type==='Linear') params.num_features=parseInt(prev.params.out_features);
  }
  if (type==='InstanceNorm2d' && prev) {
    if (prev.type==='Conv2d') params.num_features=parseInt(prev.params.out_channels);
  }
  const weights = def.makeWeights(params);
  network.splice(at, 0, {type, params, weights});
  trace=[]; currentStep=-1;
  logAction('layer_add', `+ ${type} added`, '＋');
  if (!_suppressLog) setPresetSelect('');   // hand-edited → no longer a named example
  renderNetwork();
  updateStatus();
  scheduleAutoRun();
}
// Keep the Examples dropdown showing what's actually loaded (or "custom").
function setPresetSelect(val){ const s=document.querySelector('.preset-select'); if (s) s.value=val; }

// Drag-reorder an existing layer from index `from` to insertion slot `to`.
function moveLayer(from, to) {
  if (from<0 || from>=network.length) return;
  if (to===from || to===from+1) return;          // dropped back in place → no-op
  const [item]=network.splice(from,1);
  const dest = from<to ? to-1 : to;              // account for the removed element
  network.splice(dest, 0, item);
  trace=[]; currentStep=-1;
  logAction('layer_move', `↕ ${item.type} moved to position ${dest}`, '↕');
  renderNetwork(); updateStatus(); renderInspector();
  setStatus('layer reordered: re-run forward', false);
  scheduleAutoRun();
}

function removeLayer(e, idx, slot) {
  e.stopPropagation();
  if (slot!==undefined && compareMode && slot!==activeSlot) setActiveSlot(slot);
  const removed=network[idx];
  network.splice(idx,1);
  trace=[]; currentStep=-1;
  if (!_suppressLog) setPresetSelect('');
  logAction('layer_remove', `− ${removed.type} removed (pos ${idx})`, '−');
  renderNetwork(); updateStatus(); renderInspector();
  scheduleAutoRun();
}

// Duplicate a block: insert a fresh clone (same params, re-init weights) right
// after it. Lets you stack repeated blocks fast (e.g. a CNN's conv→relu→pool).
function duplicateLayer(e, idx, slot) {
  e.stopPropagation();
  if (slot!==undefined && compareMode && slot!==activeSlot) setActiveSlot(slot);
  const src=network[idx];
  const params={...src.params};
  const clone={type:src.type, params, weights:LAYER_DEFS[src.type].makeWeights(params)};
  network.splice(idx+1, 0, clone);
  trace=[]; currentStep=-1;
  logAction('layer_add', `⧉ ${src.type} duplicated`, '⧉');
  renderNetwork(); updateStatus(); renderInspector();
}

// ══════════════════════════════════════════════
//  STAGES + REPEAT BLOCK  (model chaining)
//  A "stage" is a labelled run of layers. The forward pass still flows straight
//  through every layer end-to-end — stages are a grouping so the data flow reads
//  as Stage 1 → Stage 2 → …, and so you can repeat a block as a unit. Repeat
//  clones a run of layers onto the end as a NEW stage, re-dimensioned so its
//  input chains from the previous stage's output.
// ══════════════════════════════════════════════

// Which params carry a layer's in/out dimension (null = dimension-free layer).
const DIM_KEYS = {
  Linear: { in:'in_features', out:'out_features' },
  Conv2d: { in:'in_channels', out:'out_channels' },
};
function dimKeys(type){ return DIM_KEYS[type] || null; }
// Norm layers carry one width that must track the running channel/feature count.
const WIDTH_KEYS = { BatchNorm1d:'num_features', InstanceNorm2d:'num_features' };
// Which extra params (beyond DIM_KEYS' in/out pair) appear in a layer's
// condensed "skinny" canvas row, and how each one is formatted.
const SKINNY_PARAMS = {
  Conv2d: ['kernel_size'],
  MaxPool2d: ['kernel_size'],
  AvgPool2d: ['kernel_size'],
  Dropout: ['p'],
  BatchNorm1d: ['num_features'],
  InstanceNorm2d: ['num_features'],
  LeakyReLU: ['negative_slope'],
  Softmax: ['dim'],
  SmoothL1Loss: ['beta'],
};
const SKINNY_PARAM_FMT = {
  kernel_size: v => `k${v}`,
  p: v => `p=${v}`,
  num_features: v => `n=${v}`,
  negative_slope: v => `α=${v}`,
  dim: v => `dim=${v}`,
  beta: v => `β=${v}`,
};
// Condensed "Name key=val,key=val" text for a layer's collapsed canvas row.
function skinnyLabel(layer) {
  const dims = DIM_KEYS[layer.type];
  const extraKeys = SKINNY_PARAMS[layer.type] || [];
  const parts = [];
  if (dims) parts.push(`${layer.params[dims.in]}→${layer.params[dims.out]}`);
  extraKeys.forEach(k => {
    if (dims && (k === dims.in || k === dims.out)) return;
    const fmt = SKINNY_PARAM_FMT[k] || (v => `${k}=${v}`);
    parts.push(fmt(layer.params[k]));
  });
  return parts.length ? `${layer.type} ${parts.join(',')}` : layer.type;
}

// The stage a layer belongs to. Defaults to 1, so every pre-stages network reads
// as a single stage with zero migration.
function stageOf(layer){ return layer && layer.stage ? layer.stage : 1; }
function maxStage(net){ return net.reduce((m,l)=>Math.max(m, stageOf(l)), 1); }
// Serialize a layer's stage only when it's set (stage 1 / undefined stays implicit).
function stageField(l){ return l.stage ? { stage: l.stage } : {}; }
// Order a [start, end] index pair ascending.
function orderRange(s, e){ return e<s ? [e, s] : [s, e]; }
// Last index of the contiguous stage that starts at `start`.
function stageEnd(net, start){
  const sid=stageOf(net[start]); let e=start;
  while (e+1<net.length && stageOf(net[e+1])===sid) e++;
  return e;
}

// Running output width entering position `at` — the out dim of the last
// dim-bearing layer before it. null if there is none (can't auto-chain).
function widthBefore(net, at){
  let w=null;
  for (let i=0;i<at && i<net.length;i++){ const dk=dimKeys(net[i].type); if (dk) w=parseInt(net[i].params[dk.out]); }
  return w;
}

// The block's current in / out dims (its first/last dim-bearing layer).
function blockDims(block){
  const dimLayers=block.filter(l=>dimKeys(l.type));
  if (!dimLayers.length) return { in:null, out:null };
  const f=dimLayers[0], g=dimLayers[dimLayers.length-1];
  return { in:parseInt(f.params[dimKeys(f.type).in]), out:parseInt(g.params[dimKeys(g.type).out]) };
}

// Re-dimension a block (array of {type,params}) IN PLACE so it chains: the first
// dim-bearing layer takes `newIn`, the last takes `newOut`, dim-bearing layers
// in between chain out→in, and norm layers adopt the running width. A null
// newIn/newOut leaves that end alone. Returns the block.
function redimBlock(block, newIn, newOut){
  const dimIdx = block.map((l,i)=>dimKeys(l.type)?i:-1).filter(i=>i>=0);
  // Width entering the block: newIn when given, else the first dim layer's own input.
  const firstDk = dimIdx.length ? dimKeys(block[dimIdx[0]].type) : null;
  const entryWidth = newIn!=null ? newIn
                   : (firstDk ? parseInt(block[dimIdx[0]].params[firstDk.in]) : null);
  // Re-dimension the dim-bearing layers: first takes entryWidth, last takes
  // newOut (when given), the rest chain out→in.
  let running = entryWidth;
  dimIdx.forEach((bi,k)=>{
    const dk=dimKeys(block[bi].type);
    if (running!=null) block[bi].params[dk.in]=running;
    running = (k===dimIdx.length-1 && newOut!=null) ? newOut : parseInt(block[bi].params[dk.out]);
    block[bi].params[dk.out]=running;
  });
  // Norm layers adopt the running width at their position in the block.
  let width = entryWidth;
  for (const l of block){
    const dk=dimKeys(l.type);
    if (dk){ width=parseInt(l.params[dk.out]); continue; }
    const wk=WIDTH_KEYS[l.type];
    if (wk && width!=null) l.params[wk]=width;
  }
  return block;
}

// ── Repeat-block modal ──
function openRepeatModal(){
  if (compareMode){ setStatus('exit compare mode to repeat a block', true); return; }
  if (!network.length){ setStatus('add some layers first', true); return; }
  const startSel=document.getElementById('repeatStart');
  const endSel=document.getElementById('repeatEnd');
  const opts=network.map((l,i)=>`<option value="${i}">${i}: ${l.type}${LOSS_LAYERS[l.type]?' (loss)':''}</option>`).join('');
  startSel.innerHTML=opts; endSel.innerHTML=opts;
  // Default to the last stage's span, trimming any trailing loss layer.
  const ms=maxStage(network);
  let s=0, e=network.length-1;
  for (let i=0;i<network.length;i++){ if (stageOf(network[i])===ms){ s=i; break; } }
  for (let i=network.length-1;i>=0;i--){ if (!LOSS_LAYERS[network[i].type]){ e=i; break; } }
  if (e<s) e=s;
  startSel.value=s; endSel.value=e;
  document.getElementById('repeatModal').classList.add('open');
  repeatPreview();
}
function closeRepeatModal(){ document.getElementById('repeatModal').classList.remove('open'); }

// Recompute the modal's block summary + default in/out dims from the picked range.
function repeatPreview(){
  const startSel=document.getElementById('repeatStart'), endSel=document.getElementById('repeatEnd');
  const [s,e]=orderRange(parseInt(startSel.value), parseInt(endSel.value));
  startSel.value=s; endSel.value=e;
  const block=network.slice(s,e+1);
  const dims=blockDims(block);
  const chainIn=widthBefore(network, network.length); // appended at end → chains from last output
  const inEl=document.getElementById('repeatIn'), outEl=document.getElementById('repeatOut');
  const hasDim=block.some(l=>dimKeys(l.type));
  inEl.disabled=outEl.disabled=!hasDim;
  if (hasDim){
    inEl.value  = chainIn!=null ? chainIn : (dims.in!=null?dims.in:'');
    outEl.value = dims.out!=null ? dims.out : '';
  } else { inEl.value=''; outEl.value=''; }
  document.getElementById('repeatSummary').innerHTML =
    `<b>${block.length}</b> layer${block.length===1?'':'s'}: ${escapeHtml(block.map(l=>l.type).join(' → '))}`
    + (hasDim?`<br><span class="rb-dim">current in=${dims.in} · out=${dims.out}</span>`
             :`<br><span class="rb-dim">no dimensioned layers (pure clone)</span>`);
  document.getElementById('repeatNote').textContent = hasDim
    ? (chainIn!=null
        ? `input pre-filled to ${chainIn} so the copy chains from the network's current output.`
        : `couldn't infer a chain-in width, so set the input dim yourself.`)
    : '';
}

function doRepeatBlock(){
  const [s,e]=orderRange(parseInt(document.getElementById('repeatStart').value), parseInt(document.getElementById('repeatEnd').value));
  if (isNaN(s)||isNaN(e)) return;
  const asStage=document.getElementById('repeatAsStage').checked;
  const block=cloneNetwork(network.slice(s,e+1));
  const hasDim=block.some(l=>dimKeys(l.type));
  if (hasDim){
    const ni=parseInt(document.getElementById('repeatIn').value);
    const no=parseInt(document.getElementById('repeatOut').value);
    redimBlock(block, isNaN(ni)?null:ni, isNaN(no)?null:no);
  }
  const stageId = asStage ? maxStage(network)+1 : maxStage(network);
  block.forEach(l=>{
    l.stage=stageId;
    l.weights=LAYER_DEFS[l.type].makeWeights(l.params); // fresh weights for the new dims
    network.push(l);
  });
  trace=[]; currentStep=-1;
  setPresetSelect('');
  const d=blockDims(block);
  logAction('repeat',
    `⟳ repeated ${block.length} layer${block.length===1?'':'s'}${hasDim?` (in=${d.in}→out=${d.out})`:''}${asStage?` as stage ${stageId}`:''}`,
    '⟳');
  closeRepeatModal();
  renderNetwork(); updateStatus(); renderInspector();
  setStatus(`repeated block onto the end${asStage?` as stage ${stageId}`:''}: re-run forward`, false);
  scheduleAutoRun();
}

// ── Drag-to-reorder blocks ── reorder is driven by the node grip + the canvas
// insert-line handlers (nodeDragStart / handleDragOver / handleDrop), which set
// dragNodeIdx and call moveLayer below.
function moveLayer(from, to, slot) {
  if (from===to) return;
  if (slot!==undefined && compareMode && slot!==activeSlot) setActiveSlot(slot);
  const [item]=network.splice(from, 1);
  network.splice(to, 0, item);
  trace=[]; currentStep=-1;
  logAction('layer_move', `⇅ ${item.type} moved ${from} → ${to}`, '⇅');
  renderNetwork(); updateStatus(); renderInspector();
}

function updateParam(idx, key, val, slot) {
  if (slot!==undefined && compareMode && slot!==activeSlot) setActiveSlot(slot);
  const old=network[idx].params[key];
  network[idx].params[key] = isNaN(+val)?val:+val;
  // Re-init weights with new params
  const def=LAYER_DEFS[network[idx].type];
  network[idx].weights = def.makeWeights(network[idx].params);
  trace=[];
  logAction('param_change', `${network[idx].type}.${key}  ${old} → ${network[idx].params[key]}`, '✎');
  renderNetwork();
  if (compareMode) renderInspector();
  setStatus(compareMode?'Slot '+(activeSlot?'B':'A')+' changed: Run Both to compare':'params changed: re-run forward', false);
  scheduleAutoRun();
}

function renderNetwork() {
  const single=document.getElementById('dropZone');
  const wrap=document.getElementById('compareWrap');
  if (compareMode) {
    single.style.display='none'; wrap.style.display='flex';
    paintSlot('dropZoneA', 0);
    paintSlot('dropZoneB', 1);
  } else {
    single.style.display=''; wrap.style.display='none';
    paintSlot('dropZone', 0);
  }
  updateToolbarMode();
  // Update summary (active slot)
  const summary = network.map(l=>l.type).join(' → ');
  document.getElementById('networkSummary').textContent = summary.length>60?summary.slice(0,60)+'…':summary;
  renderSuggestions();
  renderDataflowLane();
  updateInputHints();
}

// Paint one slot's nodes into a given drop-zone element.
function paintSlot(zoneId, slot) {
  const zone=document.getElementById(zoneId);
  if (!zone) return;
  const { network:net, trace:tr, currentStep:step } = getSlot(slot);
  zone.innerHTML='';
  if (!net || net.length===0) {
    zone.innerHTML='<div class="drop-hint">← drag layers here to build your network</div>';
    return;
  }
  // Residual shortcuts: each Add at position i taps the tensor entering layer
  // (i - skip), so the rail visually spans nodes [i-skip .. i].
  const rails=[];
  net.forEach((l,i)=>{ if (l.type==='Add'){ const k=parseInt(l.params.skip); const s=i-k; if (s>=0) rails.push({start:s, end:i, k}); } });
  const onRail=(i)=>rails.some(r=> i>=r.start && i<=r.end);
  const isSkipSource=(i)=>rails.some(r=> r.start===i);

  const showStages = maxStage(net) > 1;

  net.forEach((layer,idx)=>{
    const def=LAYER_DEFS[layer.type];
    const t=tr[idx+1]; // +1 because trace[0] is input
    const computed=!!t;
    const active=(slot===activeSlot && step===idx);
    const skinny=(canvasDensity==='skinny' && !active);
    const skinnyTag=skinnyLabel(layer).slice(layer.type.length).trim();

    // Stage divider: marks where one stage's output starts feeding the next.
    if (showStages && (idx===0 || stageOf(net[idx])!==stageOf(net[idx-1]))) {
      const end=stageEnd(net, idx);
      const inT=tr[idx], outT=tr[end+1];          // input to stage / output of stage
      const shp=(inT&&outT)
        ? `<span class="stage-shape">[${inT.outShape.join('×')}] → [${outT.outShape.join('×')}]</span>` : '';
      const hdr=document.createElement('div');
      hdr.className='stage-header';
      hdr.innerHTML=`<span class="stage-badge">STAGE ${stageOf(layer)}</span>${shp}`;
      zone.appendChild(hdr);
    }

    if (idx>0) {
      const conn=document.createElement('div');
      conn.className='node-connector';
      const tIn=tr[idx];
      let label='';
      if (tIn) {
        const shp=tIn.outShape.join(' × ');
        const tag=flowTag(tIn.outShape, t?t.outShape:null);
        label=`<div class="shape-flow-label">${shp}${tag?`<span class="sf-tag">${tag}</span>`:''}</div>`;
      }
      conn.innerHTML=`<div class="connector-line"></div>${label}<div class="connector-line"></div>`;
      zone.appendChild(conn);
    }

    const node=document.createElement('div');
    node.className=`net-node${computed?' computed':''}${active?' active':''}${onRail(idx)?' on-skip':''}${skinny?' skinny':''}`;
    const shapeStr=t?`[${t.outShape.join('×')}]`:'';
    const warn=t?nodeWarning(layer,t):null;
    const grip = (!compareMode) ? `<div class="node-grip" draggable="true" title="drag to reorder" onclick="event.stopPropagation()" ondragstart="nodeDragStart(event,${idx})" ondragend="nodeDragEnd(event)">⠿</div>` : '';
    node.innerHTML=`
      <div class="node-header" onclick="selectNode(${idx},${slot})">
        ${grip}
        <div class="node-dot" style="background:${def.color}"></div>
        <div class="node-name">${layer.type}</div>
        ${skinnyTag?`<span class="node-skinny-tag">${skinnyTag}</span>`:''}
        ${layer.type==='Add'?`<div class="skip-badge" title="adds the tensor from ${layer.params.skip} layers back">⊕ +x₋${layer.params.skip}</div>`:''}
        ${isSkipSource(idx)?`<div class="skip-badge src" title="this tensor feeds a residual shortcut">↱ skip source</div>`:''}
        ${shapeStr?`<div class="node-shape-badge" title="this layer's OUTPUT shape (what it hands to the next layer)"><span class="nsb-label">out</span>${shapeStr}</div>`:''}
        ${warn?`<div class="node-warning" onclick="warnClick(event,${idx},${slot})" title="click to inspect">${warn}</div>`:''}
        <button class="node-dup" onclick="duplicateLayer(event,${idx},${slot})" title="duplicate this block">⧉</button>
        <button class="node-del" onclick="removeLayer(event,${idx},${slot})">×</button>
      </div>
      <div class="node-params">${renderParams(layer,idx,slot)}</div>
      <div class="param-preview" id="pp-${slot}-${idx}" style="display:none;"></div>
    `;
    zone.appendChild(node);
  });
}

function renderParams(layer,idx,slot) {
  const docs=LAYER_DEFS[layer.type].paramDocs||{};
  return Object.entries(layer.params).map(([k,v])=>`
    <div class="param-row">
      <span class="param-label">${k}=</span>
      <input class="param-val" value="${v}"
        oninput="previewParam(${idx},'${k}',this.value,${slot})"
        onchange="updateParam(${idx},'${k}',this.value,${slot})"
        onclick="event.stopPropagation()" />
      ${docs[k]?`<span class="param-help" onclick="showParamDoc(event,'${layer.type}','${k}')" title="what does this do?">?</span>`:''}
    </div>`).join('');
}

// Short transition tag for connector labels: spatial collapse / channel expand / downsample.
function flowTag(inShape, outShape) {
  if (!outShape) return '';
  if (inShape.length===4 && outShape.length===2) return '⬇ flatten';
  if (inShape.length===4 && outShape.length===4) {
    if (outShape[2]<inShape[2]) return '⬇ downsample';
    if (outShape[1]>inShape[1]) return '⬆ channels';
  }
  return '';
}

function warnClick(e, idx, slot) {
  e.stopPropagation();
  selectNode(idx, slot);
  setTab('layer');
}

// Parameter-effect popover (Phase 1)
function showParamDoc(e, type, key) {
  e.stopPropagation();
  closeParamDoc();
  const d=(LAYER_DEFS[type].paramDocs||{})[key];
  if (!d) return;
  const pop=document.createElement('div');
  pop.className='param-popover'; pop.id='paramPopover';
  pop.onclick=ev=>ev.stopPropagation();
  pop.innerHTML=`
    <div class="pp-title">${key}</div>
    <div class="pp-what">${d.what}</div>
    <div class="pp-row"><span class="pp-arrow up">▲</span>${d.increase}</div>
    <div class="pp-row"><span class="pp-arrow dn">▼</span>${d.decrease}</div>
    ${d.formula?`<div class="pp-formula">${d.formula}</div>`:''}
    ${d.range?`<div class="pp-range">typical: ${d.range}</div>`:''}`;
  document.body.appendChild(pop);
  const r=e.target.getBoundingClientRect();
  const pw=260, ph=pop.offsetHeight;
  let left=Math.min(r.left, window.innerWidth-pw-10);
  let top=r.bottom+6;
  if (top+ph>window.innerHeight-10) top=Math.max(10, r.top-ph-6);
  pop.style.left=Math.max(10,left)+'px';
  pop.style.top=top+'px';
  setTimeout(()=>document.addEventListener('click',closeParamDoc,{once:true}),0);
}
function closeParamDoc() {
  const p=document.getElementById('paramPopover');
  if (p) p.remove();
}

function selectNode(idx, slot) {
  if (slot===undefined) slot=activeSlot;
  if (compareMode) {
    if (slot!==activeSlot) setActiveSlot(slot);
    currentStep=idx;
    renderNetwork();   // repaint both columns so the highlight tracks the active slot
  } else {
    if (idx!==currentStep) { _mvLine=0; _mvExample=0; _mvChan=0; _mvStage=0; _mvHead=0; _mvDir='fwd'; }   // reset trace on layer change
    currentStep=idx;
    document.querySelectorAll('#dropZone .net-node').forEach((n,i)=>{
      const isActive=i===idx;
      n.classList.toggle('active', isActive);
      n.classList.toggle('skinny', canvasDensity==='skinny' && !isActive);
    });
    renderDataflowLane();   // node heights may change (skinny/full toggle on select) — re-measure row positions
    scrollActiveNodeIntoView(idx);
  }
  renderInspector();
  updateStepIndicator();
}
// Bring the selected layer's canvas block into view when it isn't already, so
// selecting from the dataflow lane scrolls the model to match (the lane then
// follows via the canvas 'scroll' listener). No-op if the block is fully visible,
// to avoid yanking the canvas when you click a card that's already on screen.
function scrollActiveNodeIntoView(idx){
  const canvasEl=document.querySelector('.network-canvas');
  const node=document.querySelectorAll('#dropZone .net-node')[idx];
  if(!canvasEl||!node) return;
  const cRect=canvasEl.getBoundingClientRect(), nRect=node.getBoundingClientRect();
  if(nRect.top>=cRect.top && nRect.bottom<=cRect.bottom) return;   // already fully visible
  const nodeTopInContent = nRect.top - cRect.top + canvasEl.scrollTop;
  const target = nodeTopInContent - (canvasEl.clientHeight - nRect.height)/2;
  canvasEl.scrollTo({ top:Math.max(0, target), behavior:'smooth' });
}

