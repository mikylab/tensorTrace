// ══════════════════════════════════════════════
//  FORWARD + BACKWARD PASS
// ══════════════════════════════════════════════
function runForward() {
  if (network.length===0) { setStatus('add some layers first', true); return; }

  const input = buildInputTensor();
  if (!input) return;
  _weightsStale = false;

  trace=[{layerIdx:-1, xIn:null, inShape:null, xOut:input.data, outShape:input.shape, type:'input'}];

  let curX=input.data, curShape=input.shape;

  for (let idx=0;idx<network.length;idx++) {
    const {type,params,weights}=network[idx];
    const def=LAYER_DEFS[type];
    // Residual merge: hand the skip-source tensor (from `skip` layers back) to
    // the layer via its weights. trace already holds every prior activation.
    if (type==='Add') {
      const src=trace[idx - parseInt(params.skip)];
      weights._skip      = src ? src.xOut : null;
      weights._skipShape = src ? src.outShape : null;
    }
    try {
      const res=def.forward(curX, curShape, params, weights);
      trace.push({
        layerIdx:idx, xIn:curX.slice(), inShape:[...curShape],
        xOut:res.data, outShape:[...res.shape],
        type, lossVal:res.lossVal
      });
      curX=res.data; curShape=res.shape;
    } catch(err) {
      setStatus(`Error at ${type}: ${err.message}`, true);
      console.error(err);
      return;
    }
  }

  // Backward pass
  const last=trace[trace.length-1];
  if (last.lossVal!==undefined) {
    _lossHist[optimStep]=last.lossVal;   // record loss at the current step for the Update trend
    document.getElementById('sbLoss').innerHTML=
      `<span class="loss-badge">loss: ${last.lossVal.toFixed(6)}</span>`;
  } else {
    const pred=predictionSummary(last);
    document.getElementById('sbLoss').innerHTML=
      pred ? `<span class="loss-badge">🎯 ${pred.short}</span>` : '';
  }

  let gradOut=new Float32Array(last.xOut.length).fill(1.0);
  // Residual skip gradients: when an Add taps layer s's input, the gradient at
  // the Add's output must ALSO be added onto the gradient leaving layer s-1.
  // inject[j] holds the extra gradient to fold into layer j's output-gradient.
  const inject={};
  for (let idx=network.length-1;idx>=0;idx--) {
    const {type,params,weights}=network[idx];
    const def=LAYER_DEFS[type];
    const t=trace[idx+1];
    // fold in any skip gradient destined for this layer's output
    if (inject[idx]) {
      const g=inject[idx];
      for (let i=0;i<gradOut.length && i<g.length;i++) gradOut[i]+=g[i];
    }
    // record the skip branch's gradient for the tapped layer, upstream
    if (type==='Add' && weights._skip) {
      const srcIdx=idx - parseInt(params.skip);
      const tgt=srcIdx-1; // the layer whose output feeds the shortcut
      if (tgt>=0) {
        const g=gradOut.slice();
        if (inject[tgt]) { for (let i=0;i<g.length && i<inject[tgt].length;i++) inject[tgt][i]+=g[i]; }
        else inject[tgt]=g;
      }
    }
    try {
      const gr=def.backward(gradOut, t.xIn, t.inShape, params, weights, t.xOut);
      t.grad=gradOut.slice();
      t.gradIn=gr.dX;
      if (gr.dW) t.dW=gr.dW;     // ∂L/∂weight  (also ∂L/∂γ for norm layers)
      if (gr.db) t.db=gr.db;     // ∂L/∂bias    (also ∂L/∂β for norm layers)
      if (!gr.dX) break;   // Embedding has no input gradient: backprop stops here
      gradOut=gr.dX;
    } catch(e) { console.warn('backward error',type,e); }
  }

  // Keep whatever layer (and Compute/Backward/Update mode) the user was already
  // looking at — this is the only way "Apply step → Run Forward" reads as cause
  // and effect on the SAME screen instead of bouncing back to layer 1 every time.
  // Only fall back to layer 0 on the very first run (currentStep starts at -1).
  // During dataset-backed training we run forward many times a second; repainting
  // the network canvas and scrolling it to the active node each time makes the
  // architecture view jitter and fight the user's scroll. Skip all of that — the
  // TRAIN tab renders its own live view — and leave the canvas exactly as-is.
  if (_trainQuiet) return;
  const keepStep = (currentStep>=0 && currentStep<network.length) ? currentStep : 0;
  currentStep=keepStep;
  renderNetwork();
  selectNode(keepStep);
  updateStatus();
  setStatus(`forward + backward complete ✓  [${last.outShape.join('×')}]`, false);
  const lossStr = last.lossVal!==undefined ? `  loss: ${last.lossVal.toFixed(4)}` : '';
  logAction('run', `▶ run  [${input.shape.join(',')}] → [${last.outShape.join(',')}]${lossStr}`, '▶');
}

