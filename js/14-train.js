// ── Dataset-backed training (TRAIN view) ────────────────────────────────────
// Final non-loss layer's output width — the dataset's class/target count.
function networkOutDim() {
  for (let i = trace.length - 1; i >= 1; i--) {
    const t = trace[i];
    if (t && t.type && !/Loss$/.test(t.type)) return t.outShape[t.outShape.length - 1];
  }
  return 2;
}
// How many numbers the network emits per sample: the product of the final non-loss
// layer's non-batch dims. For a feature map [B,C,H,W] that's C·H·W — networkOutDim()
// alone would only give W. A regression target must be this wide to line up with the
// prediction element-for-element. 0 → unknown (no trace yet).
function networkOutSize() {
  for (let i = trace.length - 1; i >= 1; i--) {
    const t = trace[i];
    if (t && t.type && !/Loss$/.test(t.type))
      return t.outShape.slice(1).reduce((a, b) => a * b, 1);
  }
  return 0;
}
function lossType() {
  const last = network[network.length - 1];
  return last && /Loss$/.test(last.type) ? last.type : 'MSELoss';
}
// Batch size = first dim of the network's configured input shape.
function buildInputShapeBatch() {
  const saved = _batchOverride; _batchOverride = null;
  const input = buildInputTensor(); _batchOverride = saved;
  return input ? input.shape[0] : 1;
}
// Overfit mode: a one-sample "dataset" that IS the current real input (an uploaded
// image, a manual tensor, whatever is loaded), with a fixed target to memorize.
// Training on it repeatedly drives the loss toward 0 — the classic "watch it
// memorize one example" demo, and the one place your actual data is trained on.
function makeOverfitDataset(input, outDim, lossType, outSize) {
  const sampleShape = input.shape.slice(1);
  const sampleSize = sampleShape.reduce((a, b) => a * b, 1);
  const kind = _LOSS_KIND[lossType] || 'reg';
  const X = input.data.slice();   // the ACTUAL current input tensor
  let Y, classes = 0, name, desc, targetSize = 1;
  if (kind === 'cls') {
    classes = Math.max(2, outDim);
    const tc = Math.max(0, Math.min(_overfitTargetClass, classes - 1));
    Y = Int32Array.from([tc]);
    name = `your input → class ${tc}`;
    desc = `A single sample (your current input) with the fixed label ${tc}. Train and watch the loss fall toward 0 as the network memorizes this one example.`;
  } else if (kind === 'dist') {
    classes = Math.max(2, outDim);
    const tc = Math.max(0, Math.min(_overfitTargetClass, classes - 1));
    Y = new Float32Array(classes); Y[tc] = 1;   // peaked target distribution
    targetSize = classes;
    name = `your input → peak at ${tc}`;
    desc = `One sample; the target distribution peaks on class ${tc}. Watch the KL divergence fall as the output learns to match it.`;
  } else {
    const rng = mulberry32(_dataSeed);
    // One target per PREDICTED element (not per input element) so it lines up with ŷ.
    targetSize = Math.max(1, outSize || sampleSize);
    Y = new Float32Array(targetSize);
    for (let j = 0; j < targetSize; j++) Y[j] = rng() * 2 - 1;   // an arbitrary fixed target in [-1,1], independent of the input — pure memorization
    name = `your input → fixed target`;
    desc = `One sample mapped to an arbitrary fixed target vector of ${targetSize} value${targetSize === 1 ? '' : 's'} (unrelated to the input). Watch the loss fall toward 0 as the network memorizes this single input→output pair.`;
  }
  return { X, Y, meta: { kind, sampleShape, sampleSize, nSamples: 1, classes, seed: _dataSeed, targetSize, name, desc, overfit: true } };
}
// (Re)build the dataset when missing or when the input/output shape / mode changed.
function ensureDataset() {
  const saved = _batchOverride; _batchOverride = null;
  const input = buildInputTensor(); _batchOverride = saved;
  if (!input) return;
  const wantIn = input.shape.join(','), wantOut = networkOutDim(), wantLoss = lossType();
  const wantSize = networkOutSize();   // regression targets are sized by this, so it keys the cache too
  const wantMode = _overfitOne ? `of${_overfitTargetClass}` : `ds${_dataN}`;
  if (dataset && dataset.meta._in === wantIn && dataset.meta._out === wantOut && dataset.meta._size === wantSize && dataset.meta._loss === wantLoss && dataset.meta._mode === wantMode) return;
  dataset = _overfitOne ? makeOverfitDataset(input, wantOut, wantLoss, wantSize) : makeDataset(input.shape, wantOut, wantLoss, _dataSeed, _dataN, wantSize);
  dataset.meta._in = wantIn; dataset.meta._out = wantOut; dataset.meta._size = wantSize; dataset.meta._loss = wantLoss; dataset.meta._mode = wantMode;
  _trainHist = []; _batchCursor = 0; _trainStep = 0; _trainSel = -1; _film = []; _filmLayer = -1; _filmWeights = []; _filmProbe = 0;
}
// Toggle single-sample overfit mode / choose the label to memorize.
function setOverfit(on) { _overfitOne = !!on; _pendingAutoLoss = null; dataset = null; ensureDataset(); if (currentTab === 'train') renderInspector(); }
function setOverfitClass(v) { _overfitTargetClass = Math.max(0, parseInt(v) || 0); dataset = null; ensureDataset(); if (currentTab === 'train') renderInspector(); }
function regenerateDataset() {
  _dataSeed++; dataset = null; ensureDataset();
  if (currentTab === 'train') renderInspector();
}
// Dataset size (non-overfit): how many samples the auto-generated task holds.
function setDataN(v) {
  _dataN = Math.max(2, Math.min(512, parseInt(v) || 64));
  dataset = null; ensureDataset();
  if (currentTab === 'train') renderInspector();
}
// Batch size = first dim of the configured input shape. Rewrite it and rebuild.
function setTrainBatch(v) {
  const B = Math.max(1, Math.min(256, parseInt(v) || 1));
  const el = document.getElementById('inputShape'); if (!el) return;
  const dims = el.value.split(',').map(s => s.trim()).filter(s => s.length);
  if (!dims.length) return;
  dims[0] = String(B); el.value = dims.join(', ');
  _trainQuiet = true; runForward(); _trainQuiet = false;   // reflect the new batch in trace
  dataset = null; ensureDataset();
  if (currentTab === 'train') renderInspector();
}
// Filmstrip thumbnail size: cycle S → M → L.
function setFilmSize(v) { _filmSize = v; if (currentTab === 'train') renderInspectorKeepScroll(); }
// Load the next mini-batch into the input + targets globals.
function loadBatch() {
  if (!dataset) return;
  const B = buildInputShapeBatch();
  const { X, Y, meta } = dataset;
  const data = new Float32Array(B * meta.sampleSize);
  const isCls = meta.kind === 'cls';
  const perT = meta.targetSize;   // targets per sample: 1 label / C probs / one per predicted element
  const tgt = isCls ? new Int32Array(B) : new Float32Array(B * perT);
  _batchStart = _batchCursor;   // remember where this batch began so history can reconstruct it
  for (let b = 0; b < B; b++) {
    const s = (_batchCursor + b) % meta.nSamples;
    data.set(X.subarray(s * meta.sampleSize, (s + 1) * meta.sampleSize), b * meta.sampleSize);
    if (isCls) tgt[b] = Y[s];
    else tgt.set(Y.subarray(s * perT, (s + 1) * perT), b * perT);
  }
  _batchCursor = (_batchCursor + B) % meta.nSamples;
  _batchOverride = { data, shape: [B, ...meta.sampleShape] };
  currentTargets = tgt;
}
function clearBatch() { _batchOverride = null; currentTargets = null; }

// Dataset-backed training: step through mini-batches, applying the optimizer
// and recording honest loss + accuracy. Runs an apply-step → run-forward loop on
// a timer, feeding real batches and targets so the curve reflects a task learned.
function trainEpochs(nEpochs) {
  if (_training) return;
  if (network.length === 0) { setStatus('add layers first', true); return; }
  if (!trace || !trace.length) { _trainQuiet = true; runForward(); _trainQuiet = false; }  // populate trace so networkOutDim/dataset sizing are correct
  // Overfit needs a loss layer to make a gradient, but CNN/encoder/ResNet presets ship
  // without one. Rather than silently editing the user's network, ASK: stash the
  // suggested loss, surface an inline prompt in the TRAIN controls, and bail. The user
  // confirms (acceptAutoLoss → appends the loss), then presses Train again.
  if (_overfitOne && trace.length) {
    const lastL = network[network.length - 1];
    const hasLoss = lastL && /Loss$/.test(lastL.type);
    const out = trace[trace.length - 1], inp = trace[0];
    if (!hasLoss && out && out.outShape && inp && inp.outShape) {
      const outPer = out.outShape.slice(1), inPer = inp.outShape.slice(1);
      const outSize = outPer.reduce((a, b) => a * b, 1), inSize = inPer.reduce((a, b) => a * b, 1);
      _pendingAutoLoss = overfitAutoLoss(outPer.length, outSize, inSize);
      setStatus(`this network has no loss layer, so overfit has no gradient to train on. Add ${_pendingAutoLoss}? (confirm in the TRAIN controls)`, true);
      if (currentTab === 'train') renderInspector();
      return;
    }
  }
  _pendingAutoLoss = null;   // a loss exists (or not overfit) — clear any stale prompt
  ensureDataset();
  if (!dataset) { setStatus('could not build a dataset for this network', true); return; }
  // Shape sanity: a conv-first network needs a 4-D [B,C,H,W] input; a Linear-first
  // one needs 2-D [B,features]. If the configured input rank doesn't match, the
  // conv would silently pass its input through and produce NaN — refuse with a
  // clear fix instead of "training" on garbage (this is the CNN "no loss" trap).
  const rank = expectedInputRank(), sd = dataset.meta.sampleShape.length;
  if (rank === 4 && sd !== 3) { setStatus(`this conv network needs a 4-D image input [B,C,H,W], but the input is [${dataset.meta._in}]. Set a 4-D input shape (e.g. 4, 1, 8, 8) or load a CNN example, then train.`, true); return; }
  if (rank === 2 && sd !== 1) { setStatus(`this network starts with a Linear/BatchNorm1d layer, which needs a 2-D input [B,features], but the input is [${dataset.meta._in}]. Put a Flatten in front, or set a 2-D input shape.`, true); return; }
  runForward();  // ensure trace exists so learnable-with-grad check is valid
  const finalT = trace[trace.length - 1];
  if (finalT && finalT.lossVal !== undefined && !isFinite(finalT.lossVal)) {
    setStatus('the forward pass produced NaN/∞, so your layer dimensions don\'t line up (the shape preview in the builder flags the mismatch). Fix that, then train.', true); return;
  }
  const canStep = network.some((layer, idx) => {
    const t = trace[idx + 1];
    return t && layerLearnables(layer, t).some(pp => pp.grad);
  });
  if (!canStep) { setStatus('no learnable layer with gradients: add a Linear / Conv2d / BatchNorm', true); return; }
  // In overfit mode there's only one sample, so define an "epoch" as a fixed run
  // of repeated steps — enough to watch the loss actually converge toward 0.
  // Otherwise an epoch is ⌊samples ÷ batch⌋ full batches (drop-last): the cursor
  // is reset to 0 at each epoch start, so an epoch covers each sample once with no
  // mid-epoch wrap-around/reuse. A ragged remainder (samples < a full last batch)
  // is dropped, exactly like PyTorch's DataLoader(drop_last=True).
  const stepsPerEpoch = _overfitOne ? 20 : Math.max(1, Math.floor(dataset.meta.nSamples / buildInputShapeBatch()));
  const total = nEpochs * stepsPerEpoch;
  _training = true; _suppressLog = true;
  // Fresh filmstrip for this run. A FIXED probe sample (sample 0 of the dataset) is
  // run through the network at ~12 evenly-spaced steps, so the strip isolates what
  // the WEIGHTS are doing — the input never changes, only the network. Works in both
  // overfit (probe = the one sample) and normal multi-class training. Frame 0 is the
  // pristine (initial) network; later frames capture k=1..FRAMES-1 across the run.
  _film = []; _filmWeights = [];
  probeForwardCapture(0);   // initial network on the probe, before any update
  const filmSteps = new Set();
  const FRAMES = 12;
  for (let k = 1; k < FRAMES; k++) filmSteps.add(Math.round(k * (total - 1) / (FRAMES - 1)));
  let i = 0;
  const tick = () => {
    if (!_training) { finish(); return; }
    _trainQuiet = true;    // keep the whole tick quiet: no canvas repaint, no scroll-jumping inspector re-render
    if (i % stepsPerEpoch === 0) _batchCursor = 0;   // restart the pass each epoch → deterministic, no mid-epoch reuse
    loadBatch();
    const batchStart = _batchStart, batchB = buildInputShapeBatch();
    runForward();          // honest loss+grad on this batch
    // Snapshot learnable params + gradient magnitude BEFORE the optimizer moves them.
    let g2 = 0; const before = network.map((layer, idx) => {
      const t = trace[idx + 1]; if (!t) return [];
      return layerLearnables(layer, t).filter(p => p.grad).map(p => {
        for (let k = 0; k < p.grad.length; k++) g2 += p.grad[k] * p.grad[k];
        return p.data.slice();
      });
    });
    applyOptimStep();      // mutate weights, advance optimizer t
    // Update magnitude ‖Δθ‖ = distance the weights actually moved this step.
    let d2 = 0; network.forEach((layer, idx) => {
      const t = trace[idx + 1]; if (!t) return; const bs = before[idx]; let bi = 0;
      layerLearnables(layer, t).forEach(p => { if (!p.grad) return; const b = bs[bi++];
        for (let k = 0; k < p.data.length; k++) { const dd = p.data[k] - b[k]; d2 += dd * dd; } });
    });
    const last = trace[trace.length - 1];
    const outT = trace[trace.length - 2];
    const C = dataset.meta.kind === 'cls' ? dataset.meta.classes : 1;
    const acc = (dataset.meta.kind === 'cls' && outT)
      ? batchAccuracy(outT.xOut, currentTargets, outT.outShape[0], C) : null;
    // Store the network's actual output on this batch so the step can show
    // input → prediction later (small: [B, outDim]).
    const pred = outT ? outT.xOut.slice() : null;
    const predC = outT ? outT.outShape[outT.outShape.length - 1] : 0;
    _trainStep++;
    _trainHist.push({ step: _trainStep, epoch: Math.ceil(_trainStep / stepsPerEpoch),
      loss: last.lossVal, acc, gradNorm: Math.sqrt(g2), deltaNorm: Math.sqrt(d2),
      lr: parseFloat(optimHP.lr), optim: currentOptim, batchStart, B: batchB, pred, predC });
    if (_trainHist.length > 500) _trainHist.shift();
    _trainQuiet = false;   // done mutating; now do the single live render below
    _trainSel = -1;        // follow the live tip while training runs
    // Capture a filmstrip frame at the chosen steps: run the FIXED probe sample
    // through the just-updated network so the strip reflects the new weights.
    if (filmSteps.has(i)) probeForwardCapture(_trainStep);
    i++;
    if (currentTab === 'train') renderInspectorKeepScroll();
    if (i >= total) { finish(); return; }
    setTimeout(tick, 90);
  };
  const finish = () => {
    _trainQuiet = false;
    if (!_training && i === 0) { clearBatch(); return; }
    _training = false; _suppressLog = false;
    clearBatch();
    const first = _trainHist[0], lastH = _trainHist[_trainHist.length - 1];
    const fmt = v => (v !== undefined && isFinite(v)) ? v.toFixed(4) : 'n/a';
    if (first && lastH) logAction('train', `▶▶ trained ${i} steps · loss ${fmt(first.loss)} → ${fmt(lastH.loss)}`, '▶▶');
    setStatus(`▶▶ trained ${i} steps${lastH && lastH.acc != null ? ` · acc ${(lastH.acc * 100).toFixed(0)}%` : ''}`, false);
    if (currentTab === 'train') renderInspector();
  };
  tick();
}

// Stop an in-flight ▶▶ Train run (the next tick sees _training=false and bails).
function stopTraining() { if (_training) { _training=false; setStatus('training stopped', false); } }

// Mark the loss badge stale right away (don't wait for the next renderInspector
// tick) so applying a step is visibly different from doing nothing — the one
// thing on screen that's always in view, even with the inspector closed.
function staleLossBadge() {
  const el=document.getElementById('sbLoss');
  if (el && el.querySelector('.loss-badge')) el.querySelector('.loss-badge').classList.add('stale');
}

// Loss-over-steps trend for the Update view — the payoff of Apply step → Run forward.
// _lossHist[optimStep] is filled by runForward, so after applying a step and re-running
// the latest point appears and the delta from the previous step is highlighted.
function lossTrendHTML(){
  const pts=[];
  for (let s=0;s<_lossHist.length;s++) if (_lossHist[s]!==undefined && isFinite(_lossHist[s])) pts.push({step:s, loss:_lossHist[s]});
  if (pts.length===0)
    return `<div class="insp-note">No loss recorded yet: this layer's branch has no loss layer, or you haven't run forward. Add a loss layer and ▶ Run Forward to start the trend.</div>`;
  const cur=pts[pts.length-1];
  let delta='';
  if (pts.length>=2){
    const prev=pts[pts.length-2], d=cur.loss-prev.loss;
    const dir=d<0?'down':d>0?'up':'flat', arrow=d<0?'↓':d>0?'↑':'→', sign=d<0?'−':d>0?'+':'';
    const msg=d<0?'loss went down, the step helped':d>0?'loss went up: the step was too big or pointed the wrong way':'no change this step';
    delta=`<span class="lt-delta lt-${dir}">${arrow} ${sign}${Math.abs(d).toFixed(5)}</span><span class="lt-msg">${msg}</span>`;
  } else {
    delta=`<span class="lt-msg">starting loss recorded: <b>Apply step</b>, then ▶ Run Forward to watch it move</span>`;
  }
  return `<div class="loss-trend">
      <div class="lt-head">
        <span class="lt-now">loss <b>${cur.loss.toFixed(5)}</b> <span class="lt-step">after ${cur.step} step${cur.step===1?'':'s'}</span></span>
        ${delta}
      </div>
      ${lossSparkline(pts)}
    </div>`;
}
// Tiny zero-dep SVG sparkline of the loss series; green if the last step lowered loss.
function lossSparkline(pts){
  if (pts.length<2) return '';
  const W=300, H=44, pad=5, n=pts.length;
  const losses=pts.map(p=>p.loss), lo=Math.min(...losses), hi=Math.max(...losses), span=(hi-lo)||1;
  const X=i=>pad+(i/(n-1))*(W-2*pad), Y=v=>pad+(1-(v-lo)/span)*(H-2*pad);
  const path=pts.map((p,i)=>`${i?'L':'M'}${X(i).toFixed(1)},${Y(p.loss).toFixed(1)}`).join(' ');
  const dots=pts.map((p,i)=>`<circle cx="${X(i).toFixed(1)}" cy="${Y(p.loss).toFixed(1)}" r="2.2"/>`).join('');
  const good=pts[n-1].loss<=pts[n-2].loss;
  return `<svg class="lt-spark ${good?'lt-good':'lt-bad'}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-label="loss over steps">
      <path d="${path}" fill="none"/>${dots}</svg>`;
}
// A compact θ / ∂L/∂θ / Δθ / θ_new table for the first few elements of a tensor.
function optStepTableHTML(pr, layer) {
  const N=Math.min(pr.data.length, 6);
  const st=cloneState(optStateFor(layer, pr.key));   // preview: never mutate live state
  const {updated, delta}=optimStepCompute(currentOptim, optimHP, pr.data, pr.grad, st, optimStep+1);
  let rows='';
  for (let i=0;i<N;i++) {
    rows+=`<tr>
      <td class="opt-i">${i}</td>
      <td>${colorV(pr.data[i],'weight')}</td>
      <td>${colorGrad(pr.grad[i])}</td>
      <td class="opt-d ${delta[i]<0?'neg':'pos'}">${fmtGradV(delta[i])}</td>
      <td>${colorV(updated[i],'weight')}</td>
    </tr>`;
  }
  const more=pr.data.length>N?`<div class="opt-more">… ${pr.data.length-N} more of ${pr.data.length}</div>`:'';
  // Use this parameter's real symbol (W, b, γ, β) in the header instead of a generic
  // θ, so the gradient column reads exactly as ∂L/∂W (or ∂L/∂b) — the same quantity
  // Backward produced and the phase rail says it hands here.
  const s = pr.key==='gamma'?'γ' : pr.key==='beta'?'β' : pr.key;
  return `<div class="insp-label">${pr.label} <span class="tp-prov">[${pr.data.length}]</span></div>
    <table class="opt-table">
      <thead><tr><th>i</th><th>${s}</th><th class="opt-gh">∂L/∂${s}</th><th>Δ${s}</th><th>${s}′</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>${more}`;
}

// The traceable "Update" beat — the optimizer step, in one place, right after
// Backward in the Layer walkthrough. You pick the optimizer (it governs the whole
// model), see its rule, and watch THIS layer's ∂L/∂θ become an actual weight
// change θ → θ′ — a visible cause (the gradient) and a visible effect (new weights).
function optimLayerStepHTML(t, layer) {
  const opt=OPTIMIZERS[currentOptim];
  const eq=opt.equation(optimHP);
  const picker=Object.keys(OPTIMIZERS).map(k=>
    `<option value="${k}"${k===currentOptim?' selected':''}>${OPTIMIZERS[k].label}</option>`).join('');
  const hpInputs=Object.keys(opt.defaultParams).map(key=>
    `<label class="opt-hp"><span>${key}</span>
      <input class="opt-hp-in" value="${optimHP[key]}"
        onchange="setOptimHP('${key}', this.value)"></label>`).join('');
  const learnables=layer?layerLearnables(layer, t):[];
  const hasGrad=learnables.some(p=>p.grad);
  let stepBody;
  if (!layer) {
    stepBody=`<div class="insp-note">Select a layer to watch its weights update.</div>`;
  } else if (learnables.length===0) {
    stepBody=`<div class="insp-note">${layer.type} has no learnable parameters, so the optimizer skips it. The update step appears on <b>Linear</b>, <b>Conv2d</b>, <b>BatchNorm1d</b> and <b>InstanceNorm2d</b> layers.</div>`;
  } else if (!hasGrad) {
    stepBody=`<div class="insp-note">Run a forward + backward pass (▶ Run Forward) so this layer's ∂L/∂θ is filled in. Then its weight update appears here.</div>`;
  } else {
    stepBody=learnables.filter(p=>p.grad).map(p=>
      `<div class="insp-section">${optStepTableHTML(p, layer)}</div>`).join('');
  }
  // This layer's parameter symbols (W, b / γ, β) — used to make the lead and the key
  // concrete instead of speaking in abstract θ.
  const pgSym = k => k==='gamma'?'γ' : k==='beta'?'β' : k;
  const symList = learnables.map(p=>pgSym(p.key));
  const gradList = symList.map(s=>`<span class="grad-val">∂L/∂${s}</span>`).join(', ');
  const handoff = symList.length
    ? `only the parameter gradients ${gradList}, one number for every ${symList.join(' and every ')} (the <span class="grad-val">∂L/∂${symList[0]}</span> column below).`
    : `the parameter gradients <span class="grad-val">∂L/∂θ</span>, but ${layer?layer.type:'this layer'} has none, so Update skips it.`;
  // Key — universal step symbols plus this optimizer's own hyperparameters and state,
  // so nothing in the rule above is left unexplained (Adam's m/v/β, RMSprop's α, …).
  const HP_GLOSS={
    lr:'learning rate: how big a step to take',
    momentum:'momentum (μ): fraction of the previous step carried forward',
    weight_decay:'weight decay: shrinks weights toward 0 each step (L2 regularization)',
    beta1:'β₁: decay rate for the 1st moment m (running mean of the gradient)',
    beta2:'β₂: decay rate for the 2nd moment v (running mean of the squared gradient)',
    eps:'ε: a tiny constant added to denominators so you never divide by 0',
    alpha:'α: decay rate for the running average of the squared gradient',
  };
  const stateItem = ['Adam','AdamW'].includes(currentOptim)
    ? {sym:'m, v', def:`the optimizer's memory: running averages of the gradient (m) and its square (v)`}
    : currentOptim==='RMSprop' ? {sym:'v', def:`running average of the squared gradient (the optimizer's memory)`}
    : (currentOptim==='SGD' && parseFloat(optimHP.momentum)>0) ? {sym:'v', def:`velocity: the accumulated momentum buffer`}
    : null;
  // θ / ∂L/∂θ / Δθ / θ′ are already the column headers right below, with real
  // numbers under each — no separate glossary entry needed for those. Only the
  // optimizer's own hyperparameters and memory (lr, β, m/v, …) aren't shown
  // anywhere else, so that's all the key needs to cover.
  const key = notationKeyHTML([
    stateItem,
    {sym:'t', def:`the timestep: how many steps applied so far (now ${optimStep})`},
    ...Object.keys(optimHP).map(k=>HP_GLOSS[k]?{sym:k, def:HP_GLOSS[k]}:null),
  ]);
  const hasLoss = trace.length && trace[trace.length-1].lossVal!==undefined;
  const staleNote = _weightsStale
    ? `<div class="update-stale">✓ Applied: this layer's weights just changed (θ → θ′ in the table below, and that
        IS the effect, so look there first). Forward/backward numbers elsewhere still reflect the <em>old</em> weights
        until you <b>▶ Run Forward</b> again.${hasLoss
          ? ' Do that to watch the loss number move in the trend chart below.'
          : ' This network has no loss layer, so there is no loss number to watch. Re-running just refreshes the activations and gradients for the new weights.'}</div>`
    : '';
  return `<div class="update-lead"><b>What Update reads from Backward:</b> ${handoff}
      The activations <b>x</b>, <b>y</b> and the passed-back <span class="grad-val">∂L/∂x</span>
      are already used up, so the optimizer needs nothing else. Pick a rule (it governs
      <b>every</b> layer); it turns each gradient into a step <b>Δθ</b>, giving the new
      value <b>θ′ = θ + Δθ</b>.</div>
    ${staleNote}
    ${key}
    <div class="insp-section">
      <div class="insp-label">Optimizer</div>
      <div class="opt-controls">
        <select class="opt-select" onchange="setOptim(this.value)">${picker}</select>
        ${hpInputs}
      </div>
    </div>
    <div class="insp-section">
      <div class="insp-label">The update rule (timestep t = ${optimStep})</div>
      <div class="eq-block"><div class="eq-main" style="white-space:pre-wrap;">${eq.update}</div></div>
      <div class="insp-note">${eq.note}</div>
    </div>
    <div class="insp-section">
      <div class="insp-label">This layer's step: θ′ = θ + Δθ</div>
      ${stepBody}
    </div>
    <div class="insp-section">
      <div class="insp-label">Did the step help? Loss across steps</div>
      ${lossTrendHTML()}
    </div>
    <div class="opt-actions">
      <button class="btn run" onclick="applyOptimStep()" title="apply one ${opt.label} step to every parametric layer, then re-run to see the loss move">⬇ Apply step &amp; update weights</button>
      <button class="btn" onclick="resetOptim()" title="clear momentum / Adam buffers and reset t to 0">↺ Reset state</button>
    </div>
    <div class="trace-tip">The loop: <b>⬇ Apply step</b> writes θ′ into the live weights, then <b>▶ Run Forward</b> recomputes the loss with those new weights, and the new point lands on the trend above. Repeat by hand to watch the loss move${hasLoss?'':' (no loss layer here, so watch the weight columns instead, or load a “With a loss” example to see the curve)'}, or open the <b>TRAIN</b> tab to run a real dataset-backed loop over many steps automatically. Δθ is computed live from this layer's ∂L/∂θ and the current optimizer state.</div>`;
}
function renderOptimTab(body, t, layer, def) { body.innerHTML = optimLayerStepHTML(t, layer); }

