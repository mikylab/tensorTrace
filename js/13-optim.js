// ── OPTIM tab ───────────────────────────────────────────────────────────────
// The learnable tensors of a layer, paired with their gradients from the trace.
// Normalizes Linear/Conv (W,b) and the norm layers (γ,β) into one shape so the
// optimizer step can treat every parameter uniformly.
function layerLearnables(layer, t) {
  const w=layer.weights||{};
  if (w.W && w.b) return [
    {key:'W', label:'weight', data:w.W, grad:t?t.dW:null},
    {key:'b', label:'bias',   data:w.b, grad:t?t.db:null},
  ];
  if (w.gamma && w.beta) return [
    {key:'gamma', label:'γ (weight)', data:w.gamma, grad:t?t.dW:null},
    {key:'beta',  label:'β (bias)',   data:w.beta,  grad:t?t.db:null},
  ];
  return [];
}
// Per-parameter optimizer buffers live on layer.weights._optState, tagged with
// the optimizer kind so switching optimizers starts from a clean slate.
function optStateFor(layer, key) {
  const w=layer.weights;
  if (w._optKind!==currentOptim) { w._optState={}; w._optKind=currentOptim; }
  if (!w._optState[key]) w._optState[key]={};
  return w._optState[key];
}
function cloneState(st) {
  const c={};
  for (const k in st) c[k]=st[k] instanceof Float32Array ? st[k].slice() : st[k];
  return c;
}
function clearAllOptState() {
  network.forEach(l=>{ if (l.weights){ delete l.weights._optState; delete l.weights._optKind; } });
}
function setOptim(kind) {
  if (!OPTIMIZERS[kind]) return;
  _training=false;   // changing the optimizer mid-train would mix two rules
  currentOptim=kind;
  optimHP={ ...OPTIMIZERS[kind].defaultParams };
  optimStep=0;
  _lossHist=[];
  clearAllOptState();
  setStatus(`switched to ${OPTIMIZERS[kind].label}: its memory (momentum / m,v) and step count reset to 0; the loss trend below clears too`, false);
  renderInspector();
}
function setOptimHP(key, val) {
  optimHP[key]=val;       // changing lr/β mid-run is fine; state is preserved
  renderInspector();
}
function resetOptim() {
  _training=false;   // stop any in-flight ▶▶ Train loop before clearing its state
  optimStep=0;
  _lossHist=[];
  clearAllOptState();
  setStatus('optimizer state reset (momentum / Adam buffers cleared, t=0)', false);
  renderInspector();
}
// Apply one optimizer step across every parametric layer that has gradients.
// Mutates the live weight tensors and advances the global timestep once.
function applyOptimStep() {
  if (!trace || trace.length===0) { if (!_trainQuiet) setStatus('run a forward + backward pass first', true); return; }
  const tNew=optimStep+1;
  let touched=0, params=0;
  network.forEach((layer,idx)=>{
    const t=trace[idx+1];
    if (!t) return;
    const learnables=layerLearnables(layer, t);
    let any=false;
    learnables.forEach(pr=>{
      if (!pr.grad) return;
      const st=optStateFor(layer, pr.key);
      const {updated}=optimStepCompute(currentOptim, optimHP, pr.data, pr.grad, st, tNew);
      pr.data.set(updated);   // write back into the live Float32Array
      params+=updated.length; any=true;
    });
    if (any) touched++;
  });
  if (touched===0) { if (!_trainQuiet) setStatus('no layers with weight gradients: add a Linear/Conv2d/BatchNorm layer and run', true); return; }
  optimStep=tNew;
  _weightsStale = true;   // weights moved; loss/activations/gradients on screen are now from the OLD weights
  logAction('optim', `⬇ ${currentOptim} step ${optimStep} · updated ${params} params in ${touched} layers`, '⬇');
  // This network may not end in a loss layer — "see the new loss" would be a
  // promise the UI can't keep, so point at what's actually true: the θ/θ′
  // columns right here already show the new weights, no re-run required.
  // During a quiet training tick, don't touch the status bar / loss badge / whole
  // inspector — the TRAIN tick renders its own live view once, preserving scroll.
  if (_trainQuiet) return;
  const hasLoss = trace[trace.length-1] && trace[trace.length-1].lossVal!==undefined;
  setStatus(hasLoss
    ? `✓ ${currentOptim} step ${optimStep} applied to ${touched} layers. Weights changed, ▶ Run Forward to see the new loss`
    : `✓ ${currentOptim} step ${optimStep} applied to ${touched} layers. See the W′/b′ columns below for the new weights (no loss layer here, so ▶ Run Forward updates activations but there's no loss number to watch)`, false);
  staleLossBadge();
  renderInspector();
}

