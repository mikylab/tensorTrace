// ══════════════════════════════════════════════
//  CHANGELOG + UNDO  (Phase 2 — Feature C)
// ══════════════════════════════════════════════
function logAction(action, label, icon) {
  if (_suppressLog) return;
  changelog.unshift({
    ts:new Date().toLocaleTimeString('en',{hour12:false}),
    action, label, icon:icon||'·',
    snapshot:JSON.stringify(network.map(l=>({type:l.type, params:{...l.params}, ...stageField(l)}))),
  });
  if (changelog.length>100) changelog.pop();
  renderChangelog();
}

function renderChangelog() {
  const list=document.getElementById('changelogList');
  const count=document.getElementById('changelogCount');
  if (count) count.textContent=changelog.length;
  if (!list) return;
  list.innerHTML = changelog.length
    ? changelog.map((e,i)=>`
        <div class="cl-entry" onclick="restoreFromChangelog(${i})" title="restore to this state">
          <span class="cl-ts">${e.ts}</span>
          <span class="cl-icon">${e.icon}</span>
          <span class="cl-label">${escapeHtml(e.label)}</span>
        </div>`).join('')
    : '<div class="cl-empty">no actions yet</div>';
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

function toggleChangelog() {
  const hdr=document.getElementById('changelogHeader');
  const list=document.getElementById('changelogList');
  const open=hdr.classList.toggle('open');
  list.style.display=open?'block':'none';
}

// Restore architecture + params from a snapshot (weights get fresh Kaiming init).
function restoreFromChangelog(idx) {
  const entry=changelog[idx];
  if (!entry) return;
  if (!confirm(`Restore to this state?\n\n${entry.ts}  ${entry.label}\n\n(current network will be replaced; weights re-initialized)`)) return;
  buildNetwork(JSON.parse(entry.snapshot));
  logAction('restore', `↺ restored: ${entry.label}`, '↺');
  renderNetwork(); updateStatus(); renderInspector();
  setStatus(`restored to: ${entry.label}`, false);
}

// ══════════════════════════════════════════════
//  RESIZABLE INSPECTOR — drag the left edge to trade canvas space for reading room
// ══════════════════════════════════════════════
const INSP_MIN=340, INSP_MAX=720, INSP_KEY='tt.inspWidth';
function setInspectorWidth(px){
  const w=Math.max(INSP_MIN, Math.min(INSP_MAX, Math.round(px)));
  document.documentElement.style.setProperty('--insp-w', w+'px');
  return w;
}
function initInspectorResizer(){
  const handle=document.getElementById('inspResizer');
  if(!handle) return;
  const saved=parseInt(localStorage.getItem(INSP_KEY),10);
  if(saved) setInspectorWidth(saved);
  let dragging=false;
  const onMove=e=>{ if(!dragging) return;
    setInspectorWidth(window.innerWidth - e.clientX);   // distance from right edge
  };
  const onUp=()=>{ if(!dragging) return;
    dragging=false; handle.classList.remove('dragging');
    document.body.classList.remove('col-resizing');
    const cur=getComputedStyle(document.documentElement).getPropertyValue('--insp-w').trim();
    if(cur) localStorage.setItem(INSP_KEY, parseInt(cur,10));
  };
  handle.addEventListener('mousedown', e=>{
    e.preventDefault(); dragging=true;
    handle.classList.add('dragging'); document.body.classList.add('col-resizing');
  });
  window.addEventListener('mousemove', onMove);
  window.addEventListener('mouseup', onUp);
  // double-click resets to default
  handle.addEventListener('dblclick', ()=>{ setInspectorWidth(480); localStorage.removeItem(INSP_KEY); });
}

// ══════════════════════════════════════════════
//  RESIZABLE DATAFLOW LANE
// ══════════════════════════════════════════════
// Key bumped to reset stale wide widths saved before thumbnails filled the lane.
// DF_MAX == cap(180) + DF_ROW_PAD(20) so the thumbnail fills the lane at every
// allowed width — no dead space at the wide end, no runaway growth past readable.
const DF_MIN=120, DF_MAX=200, DF_KEY='tt.dataflowWidth2';
let dataflowWidth=175;   // persisted "shown" width; independent of the 0px used while hidden
function setDataflowLaneWidth(px){
  dataflowWidth=Math.max(DF_MIN, Math.min(DF_MAX, Math.round(px)));
  if (dataflowOn) document.documentElement.style.setProperty('--dataflow-w', dataflowWidth+'px');
  return dataflowWidth;
}
function initDataflowLaneResizer(){
  const handle=document.getElementById('dataflowResizer');
  if(!handle) return;
  const saved=parseInt(localStorage.getItem(DF_KEY),10);
  if(saved) dataflowWidth=Math.max(DF_MIN, Math.min(DF_MAX, saved));
  let dragging=false;
  const onMove=e=>{ if(!dragging) return;
    const lane=document.getElementById('dataflowLane');
    setDataflowLaneWidth(lane.getBoundingClientRect().right - e.clientX);
  };
  const onUp=()=>{ if(!dragging) return;
    dragging=false; handle.classList.remove('dragging');
    document.body.classList.remove('col-resizing');
    localStorage.setItem(DF_KEY, dataflowWidth);
    renderDataflowLane();   // row positions/heights depend on the new canvas width — re-measure
  };
  handle.addEventListener('mousedown', e=>{
    e.preventDefault(); dragging=true;
    handle.classList.add('dragging'); document.body.classList.add('col-resizing');
  });
  window.addEventListener('mousemove', onMove);
  window.addEventListener('mouseup', onUp);
  handle.addEventListener('dblclick', ()=>{ setDataflowLaneWidth(175); localStorage.removeItem(DF_KEY); renderDataflowLane(); });
}

// ══════════════════════════════════════════════
//  INIT
// ══════════════════════════════════════════════
const _v=document.getElementById('appVersion'); if (_v) _v.textContent='v'+APP_VERSION;
syncThemeIcon();
buildPalette();
renderChangelog();
initInspectorResizer();
initDataflowLaneResizer();
restorePanels();
restoreCanvasDensity();
restoreDataflowLane();
initDataflowResizeWatch();
document.querySelector('.network-canvas').addEventListener('scroll', ()=>{
  const body=document.getElementById('dataflowLaneBody');
  const canvasEl=document.querySelector('.network-canvas');
  if (body) body.scrollTop = canvasEl.scrollTop;
});
window.addEventListener('resize', ()=>{ if (dataflowOn) renderDataflowLane(); });

// ── Toolbar dropdown menus (Compare / More) ──────────────────────────────────
// The compare/fork/view controls used to sprawl across the toolbar as a row of
// buttons; they're now folded into two dropdowns to keep the toolbar compact.
function closeToolMenus(){ document.querySelectorAll('.tool-menu.open').forEach(m=>m.classList.remove('open')); }
function toggleToolMenu(id, ev){
  if (ev) ev.stopPropagation();
  const m=document.getElementById(id); if (!m) return;
  const open=m.classList.contains('open');
  closeToolMenus();
  if (!open) m.classList.add('open');
}
// Click anywhere outside an open menu closes it.
document.addEventListener('click', e=>{ if (!e.target.closest('.tool-menu-wrap')) closeToolMenus(); });
document.addEventListener('keydown', e=>{ if (e.key==='Escape') closeToolMenus(); });

loadPreset('mlp');
