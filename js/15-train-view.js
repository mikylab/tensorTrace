// ── TRAIN view — dataset card, controls, loss/accuracy curve, narrative ──────
// Which recorded step is currently being inspected (−1 → the live tip).
function trainSelIndex() {
  const n = _trainHist.length;
  if (!n) return -1;
  return _trainSel < 0 ? n - 1 : Math.max(0, Math.min(_trainSel, n - 1));
}
function renderTrainTab(body) {
  if (network.length === 0) { body.innerHTML = `<div class="empty-inspector"><div class="empty-icon">⊡</div><div>Build a network, then train it on an auto-generated task</div></div>`; return; }
  ensureDataset();
  const picker = Object.keys(OPTIMIZERS).map(k =>
    `<option value="${k}"${k === currentOptim ? ' selected' : ''}>${OPTIMIZERS[k].label}</option>`).join('');
  const lr = optimHP.lr !== undefined
    ? `<label class="opt-hp"><span>lr</span><input class="opt-hp-in" value="${optimHP.lr}" onchange="setOptimHP('lr', this.value)"></label>` : '';
  const sel = trainSelIndex();
  const imgNote = inputMode === 'image'
    ? `<div class="train-imgnote">📷 You uploaded an image, but training needs a <b>dataset</b>: many labeled examples, not one picture. So TRAIN fits an auto-generated task matched to your input shape; your uploaded image is still used for the forward-pass demo in LAYER / DETAILS.</div>`
    : '';
  // Define "epoch" in this tool's terms so the count on the Train button isn't a mystery.
  const B = buildInputShapeBatch();
  const spe = dataset ? Math.max(1, Math.floor(dataset.meta.nSamples / B)) : 1;
  const epochNote = `<div class="insp-note train-epoch-note">${_overfitOne
    ? `An <b>epoch</b> here = 20 optimizer steps on the one sample, so <b>${_trainEpochs}</b> epoch${_trainEpochs === 1 ? '' : 's'} = <b>${_trainEpochs * 20}</b> steps.`
    : `An <b>epoch</b> = one pass over the dataset: ⌊${dataset ? dataset.meta.nSamples : 'n/a'} samples ÷ ${B} batch⌋ = <b>${spe}</b> step${spe === 1 ? '' : 's'} each (each sample used once, ragged remainder dropped). <b>${_trainEpochs}</b> epoch${_trainEpochs === 1 ? '' : 's'} = <b>${_trainEpochs * spe}</b> steps.`}</div>`;
  body.innerHTML = `
    <div class="train-view">
      ${datasetCardHTML()}
      ${imgNote}
      ${autoLossPromptHTML()}
      <div class="train-controls">
        <select class="opt-select" onchange="setOptim(this.value)" title="optimizer governs every layer">${picker}</select>
        ${lr}
        <label class="opt-hp" title="how many epochs (passes over the dataset) one Train run does"><span>epochs</span><input class="opt-hp-in" value="${_trainEpochs}" onchange="setTrainEpochs(this.value)"></label>
        ${_training
          ? `<button class="btn" onclick="stopTraining()">⏸ Stop</button>`
          : `<button class="btn run" onclick="trainEpochs(_trainEpochs)" title="${_overfitOne ? `repeatedly fit the one sample over ${_trainEpochs} epoch(s) and watch the loss fall toward 0` : `run ${_trainEpochs} epoch(s) over the dataset, watching the curve`}">▶▶ Train${_overfitOne ? '' : ` ${_trainEpochs} epoch${_trainEpochs === 1 ? '' : 's'}`}</button>`}
        <button class="btn" onclick="resetTrain()" title="clear the curve and optimizer state">↺ Reset</button>
      </div>
      <div class="train-controls of-row">
        <label class="of-toggle" title="train on just the current input (your uploaded image, if any) with a fixed label, then watch it memorize one example"><input type="checkbox" ${_overfitOne ? 'checked' : ''} onchange="setOverfit(this.checked)"> Overfit one sample</label>
        ${_overfitOne && dataset && dataset.meta.kind !== 'reg'
          ? `<label class="opt-hp"><span>target class</span><input class="opt-hp-in" value="${_overfitTargetClass}" onchange="setOverfitClass(this.value)"></label>` : ''}
      </div>
      <div class="train-controls of-row">
        <label class="opt-hp" title="samples per step: the first dim of the input shape"><span>batch</span><input class="opt-hp-in" value="${buildInputShapeBatch()}" onchange="setTrainBatch(this.value)"></label>
        ${_overfitOne
          ? `<span class="of-hint">overfit mode trains 1 sample; batch just repeats it</span>`
          : `<label class="opt-hp" title="how many samples the auto-generated task holds"><span>dataset</span><input class="opt-hp-in" value="${_dataN}" onchange="setDataN(this.value)"></label>`}
      </div>
      ${epochNote}
      ${trainCurveHTML(sel)}
      ${trainScrubberHTML(sel)}
      ${stepDetailHTML(sel)}
      ${batchPreviewHTML(sel)}
      ${filmstripHTML()}
      <div class="trace-tip">Every step draws the mini-batch shown below, runs a real forward + backward, and applies one optimizer step, all self-contained here. The loss falls because the network is fitting a fixed, honest target, not its own guess.</div>
    </div>`;
}

function datasetCardHTML() {
  const m = dataset ? dataset.meta : null;
  if (!m) return `<div class="insp-note">Run forward once so the input shape is known, then the task appears here.</div>`;
  const badge = m.kind === 'cls' ? `${m.classes} classes` : m.kind === 'dist' ? `${m.classes}-way distribution` : 'regression';
  // The task is DERIVED from the final loss layer — CrossEntropyLoss/NLLLoss/BCE →
  // classification, MSE/L1/SmoothL1 → regression, KLDiv → distribution. Make that
  // link explicit so "why is this linear regression?" is answered on the card.
  const lastL = network[network.length - 1];
  const hasLoss = lastL && /Loss$/.test(lastL.type);
  const derive = hasLoss
    ? `Task chosen from your <b>${lastL.type}</b>: ${m.kind === 'cls' ? 'a classification loss, so the task is classify-into-classes' : m.kind === 'dist' ? 'a distribution loss, so the task is match-a-distribution' : 'a regression loss, so the task is fit-a-number'}. Swap the loss layer to change the task (e.g. <b>CrossEntropyLoss</b> for classification).`
    : `<b>No loss layer</b> in this network, so training has nothing to optimize toward and defaults to a regression target. Add one to pick the task:
       <span class="dc-add"><button class="btn btn-mini" onclick="trainAddLoss('CrossEntropyLoss')" title="classify into classes">+ CrossEntropyLoss</button><button class="btn btn-mini" onclick="trainAddLoss('MSELoss')" title="fit a number">+ MSELoss</button></span>`;
  return `<div class="dataset-card">
      <div class="dc-head"><span class="dc-name">${m.name}</span>
        <button class="btn btn-mini" onclick="regenerateDataset()" title="the task is fixed by a random seed, so it's fully reproducible; click to reseed for a fresh (but again deterministic) task">↻ Regenerate</button></div>
      <div class="dc-desc">${m.desc}</div>
      <div class="dc-meta"><span>${m.nSamples} samples</span><span>${badge}</span><span>input [${m.sampleShape.join('×')}]</span><span title="the task is deterministic: same seed always builds the same data">seed ${m.seed}</span></div>
      <div class="dc-derive">${derive}</div>
    </div>`;
}

function trainCurveHTML(sel) {
  const h = _trainHist;
  if (h.length < 2) return `<div class="insp-note">Press <b>▶▶ Train</b> to start, and the loss${dataset && dataset.meta.kind==='cls'?' and accuracy':''} curve will grow here, step by step.</div>`;
  const n = h.length;
  const W = 320, H = 120, pad = 8;
  const fin = v => (v !== undefined && isFinite(v));
  const losses = h.map(p => p.loss).filter(fin);
  if (!losses.length) return `<div class="insp-note">Trained ${n} steps, but this network has no loss layer. Add a loss (e.g. CrossEntropyLoss) to get a loss curve.</div>`;
  const lo = Math.min(...losses), hi = Math.max(...losses), span = (hi - lo) || 1;
  const X = i => pad + (i / (n - 1)) * (W - 2 * pad);
  const Yl = v => pad + (1 - (v - lo) / span) * (H - 2 * pad);
  const lossPath = h.map((p, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${(fin(p.loss) ? Yl(p.loss) : Yl(lo)).toFixed(1)}`).join(' ');
  const hasAcc = h.some(p => p.acc != null);
  const Ya = v => pad + (1 - v) * (H - 2 * pad);
  const accPath = hasAcc ? h.map((p, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Ya(p.acc == null ? 0 : p.acc).toFixed(1)}`).join(' ') : '';
  const s = (sel == null || sel < 0) ? n - 1 : sel;
  const cur = h[s], first = h[0], last = h[n - 1];
  const mx = X(s);
  const marker = `<line class="tc-mark" x1="${mx.toFixed(1)}" y1="${pad}" x2="${mx.toFixed(1)}" y2="${H - pad}"/>` +
    (fin(cur.loss) ? `<circle class="tc-dot" cx="${mx.toFixed(1)}" cy="${Yl(cur.loss).toFixed(1)}" r="3"/>` : '');
  const dir = fin(last.loss) && fin(first.loss) ? (last.loss <= first.loss ? 'fell' : 'rose') : 'moved';
  const f3 = v => fin(v) ? v.toFixed(3) : 'n/a';
  const narrative = `Loss ${f3(first.loss)} → ${f3(last.loss)} over ${n} steps (${dir})${last.acc != null ? `; accuracy ${(last.acc * 100).toFixed(0)}%` : ''}. The network is fitting <b>${dataset.meta.name}</b>.`;
  const f4 = v => fin(v) ? v.toFixed(4) : 'n/a';
  return `<div class="train-curve">
      <div class="tc-status">${_training ? '<span class="tc-live">● live</span> ' : ''}epoch ${last.epoch} · step ${last.step} · loss <b>${f4(last.loss)}</b>${last.acc != null ? ` · acc <b>${(last.acc * 100).toFixed(0)}%</b>` : ''}</div>
      <svg class="tc-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-label="training curve">
        <path class="tc-loss" d="${lossPath}" fill="none"/>
        ${hasAcc ? `<path class="tc-acc" d="${accPath}" fill="none"/>` : ''}
        ${marker}
      </svg>
      <div class="tc-legend"><span class="tc-k tc-k-loss">loss</span>${hasAcc ? `<span class="tc-k tc-k-acc">accuracy</span>` : ''}</div>
      <div class="train-narrative">${narrative}</div>
    </div>`;
}

// Step scrubber: slide across recorded steps to inspect any one; ← → nudge; ⤓ live.
function trainScrubberHTML(sel) {
  const n = _trainHist.length;
  if (n < 1) return '';
  const s = sel < 0 ? n - 1 : sel;
  const cur = _trainHist[s];
  const live = _trainSel < 0;
  return `<div class="train-scrub">
      <button class="btn btn-mini" onclick="trainStepNudge(-1)" title="previous step"${s <= 0 ? ' disabled' : ''}>◀</button>
      <input class="scrub-range" type="range" min="0" max="${n - 1}" value="${s}" oninput="selectTrainStep(this.value)" title="scrub to a step">
      <button class="btn btn-mini" onclick="trainStepNudge(1)" title="next step"${s >= n - 1 ? ' disabled' : ''}>▶</button>
      <span class="scrub-label">step ${cur.step}/${_trainHist[n-1].step} · epoch ${cur.epoch}${live ? ' · <b>live</b>' : `<button class="scrub-live" onclick="trainStepLive()" title="jump to the latest step">⤓ live</button>`}</span>
    </div>`;
}

// The actual per-step numbers — the "calculations" for the selected step, so the
// TRAIN view is self-contained (no need to hop to LAYER/DETAILS to see the math).
function stepDetailHTML(sel) {
  const n = _trainHist.length;
  if (n < 1) return '';
  const s = sel < 0 ? n - 1 : sel;
  const e = _trainHist[s], prev = s > 0 ? _trainHist[s - 1] : null;
  const fin = v => (v !== undefined && isFinite(v));
  const f = (v, d = 4) => fin(v) ? v.toFixed(d) : 'n/a';
  const dLoss = prev && fin(e.loss) && fin(prev.loss) ? e.loss - prev.loss : null;
  const dCls = dLoss == null ? '' : (dLoss <= 0 ? 'neg' : 'pos');
  const dTxt = dLoss == null ? '' : `<span class="sd-delta ${dCls}">${dLoss <= 0 ? '↓' : '↑'} ${Math.abs(dLoss).toFixed(4)}</span>`;
  const kind = dataset ? dataset.meta.kind : 'reg';
  const rows = [
    ['loss', `${f(e.loss)} ${dTxt}`, 'the honest loss on this mini-batch'],
    e.acc != null
      ? ['accuracy', `${(e.acc * 100).toFixed(0)}%`, 'argmax matches the true label']
      : ['accuracy', 'n/a', `only defined for classification; this is a ${kind === 'dist' ? 'distribution-matching' : 'regression'} task, judged by loss alone`],
    ['‖∂L/∂θ‖', f(e.gradNorm), 'total gradient magnitude across every layer; open any layer\'s DETAILS to see its own ∂L/∂θ that fed this'],
    ['‖Δθ‖', f(e.deltaNorm), 'how far all weights moved combined, the optimizer\'s actual step size this update'],
    [`${e.optim} · lr`, `${e.lr}`, 'update rule + learning rate this step'],
  ].filter(Boolean);
  const why = dLoss == null ? `First recorded step, so nothing to compare against yet.`
    : dLoss <= 0 ? `The optimizer moved the weights by ‖Δθ‖=${f(e.deltaNorm)} along the negative gradient, and the batch loss dropped ${Math.abs(dLoss).toFixed(4)}.`
    : `Loss ticked up ${dLoss.toFixed(4)} this step, which is normal on a fresh mini-batch or if the learning rate is a touch high.`;
  return `<div class="step-detail">
      <div class="sd-head">Step ${e.step} · epoch ${e.epoch} · the numbers</div>
      <table class="sd-table">${rows.map(r =>
        `<tr><td class="sd-k">${r[0]}</td><td class="sd-v">${r[1]}</td><td class="sd-note">${r[2]}</td></tr>`).join('')}</table>
      <div class="sd-why">${why}</div>
    </div>`;
}

// Rebuild the exact mini-batch a recorded step trained on, from the live dataset.
function reconstructBatch(entry) {
  if (!dataset || !entry) return null;
  const { X, Y, meta } = dataset;
  const B = entry.B || 1, rows = [];
  const perT = meta.targetSize;
  for (let b = 0; b < B; b++) {
    const s = (entry.batchStart + b) % meta.nSamples;
    rows.push({
      x: X.subarray(s * meta.sampleSize, (s + 1) * meta.sampleSize),
      y: meta.kind === 'cls' ? Y[s] : Y.subarray(s * perT, (s + 1) * perT),
    });
  }
  return { rows, meta };
}

const _CLS_COLORS = ['#516f9c', '#3f8268', '#a6762e', '#8a5a83', '#4a5160', '#7c6af7', '#bb524a', '#2f7d8a'];

// A compact, honest picture of the mini-batch the selected step actually saw —
// both what went IN (the data) and what came OUT (the network's prediction).
function batchPreviewHTML(sel) {
  const n = _trainHist.length;
  if (n < 1 || !dataset) return '';
  const s = sel < 0 ? n - 1 : sel;
  const entry = _trainHist[s];
  const batch = reconstructBatch(entry);
  if (!batch) return '';
  const { rows, meta } = batch;
  let inputInner;
  if (meta.kind === 'cls' && meta.sampleShape.length === 3) {
    inputInner = batchImageTiles(rows, meta);
  } else if (meta.kind === 'cls' && meta.sampleSize === 2) {
    inputInner = batchScatter(rows, meta);
  } else if (meta.kind === 'cls') {
    inputInner = batchClassChips(rows);
  } else if (meta.kind === 'dist') {
    inputInner = batchDistBars(rows, meta);
  } else {
    inputInner = batchRegTable(rows, meta);
  }
  const outputInner = outputPreviewHTML(entry, rows, meta);
  return `<div class="batch-preview">
      <div class="bp-head">This step's mini-batch <span class="bp-sub">${rows.length} samples · input [${meta.sampleShape.join('×')}]</span></div>
      <div class="bp-section"><div class="bp-label">▸ input: what went in</div>${inputInner}</div>
      ${outputInner ? `<div class="bp-section"><div class="bp-label">▸ output: what the network predicted</div>${outputInner}</div>` : ''}
    </div>`;
}

// The network's actual output on this step's batch, paired with the true target.
function outputPreviewHTML(entry, rows, meta) {
  const pred = entry.pred, C = entry.predC;
  if (!pred || !C) return '';
  const B = rows.length;
  if (meta.kind === 'cls') {
    const sm = softmaxRows(pred, B, C);
    const MAX = 16, show = Math.min(B, MAX);
    let right = 0, cells = '';
    for (let b = 0; b < B; b++) {
      let mx = -Infinity, mi = 0;
      for (let j = 0; j < C; j++) if (pred[b * C + j] > mx) { mx = pred[b * C + j]; mi = j; }
      if (mi === rows[b].y) right++;
      if (b < show) {
        const ok = mi === rows[b].y, conf = (sm[b * C + mi] * 100).toFixed(0);
        cells += `<span class="bp-pred ${ok ? 'ok' : 'bad'}" title="sample ${b}: predicted ${mi} @ ${conf}%, true ${rows[b].y}"><b style="color:${_CLS_COLORS[mi % _CLS_COLORS.length]}">${mi}</b><i>${conf}%</i><em>${ok ? '✓' : '✗ ·' + rows[b].y}</em></span>`;
      }
    }
    return `<div class="bp-preds">${cells}</div><div class="bp-note">predicted class · confidence · ✓ / ✗ vs true · ${right}/${B} correct this batch${B > show ? ` (first ${show} shown)` : ''}</div>`;
  }
  if (meta.kind === 'dist') {
    const sm = softmaxRows(pred, B, C), mx = Math.max(...Array.from(sm.subarray(0, C)));
    const bars = Array.from({ length: C }, (_, j) => `<div class="bp-bar" title="class ${j}: ${(sm[j]).toFixed(3)}"><span style="height:${(mx ? sm[j] / mx * 48 : 0).toFixed(0)}px"></span><i>${j}</i></div>`).join('');
    return `<div class="bp-bars">${bars}</div><div class="bp-note">predicted distribution for sample 0 (softmax of the output); compare with the target above</div>`;
  }
  // regression: predicted vs target for the first few samples. Columns are bounded by
  // BOTH widths so a network whose output is narrower than its input can't over-read.
  const d = Math.min(3, C, meta.targetSize), show = Math.min(B, 6);
  const head = `<tr><td>#</td>${Array.from({ length: d }, (_, j) => `<td>ŷ${j}</td>`).join('')}<td>vs</td>${Array.from({ length: d }, (_, j) => `<td>y${j}</td>`).join('')}</tr>`;
  const body = Array.from({ length: show }, (_, b) => `<tr><td>${b}</td>${Array.from({ length: d }, (_, j) => `<td>${pred[b * C + j].toFixed(2)}</td>`).join('')}<td>vs</td>${Array.from({ length: d }, (_, j) => `<td>${rows[b].y[j].toFixed(2)}</td>`).join('')}</tr>`).join('');
  return `<table class="bp-reg">${head}${body}</table><div class="bp-note">prediction ŷ vs fixed target y (first ${show})</div>`;
}

// 2-D vector classification → scatter, colored by true class.
function batchScatter(rows, meta) {
  const W = 220, H = 150, pad = 16;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  rows.forEach(r => { x0 = Math.min(x0, r.x[0]); x1 = Math.max(x1, r.x[0]); y0 = Math.min(y0, r.x[1]); y1 = Math.max(y1, r.x[1]); });
  const sx = v => pad + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * (W - 2 * pad);
  const sy = v => H - pad - (y1 === y0 ? 0.5 : (v - y0) / (y1 - y0)) * (H - 2 * pad);
  const dots = rows.map(r => `<circle cx="${sx(r.x[0]).toFixed(1)}" cy="${sy(r.x[1]).toFixed(1)}" r="4" fill="${_CLS_COLORS[r.y % _CLS_COLORS.length]}" fill-opacity="0.85"/>`).join('');
  const classes = [...new Set(rows.map(r => r.y))].sort((a, b) => a - b);
  const legend = classes.map(c => `<span class="bp-k"><span class="bp-sw" style="background:${_CLS_COLORS[c % _CLS_COLORS.length]}"></span>class ${c}</span>`).join('');
  return `<svg class="bp-svg" viewBox="0 0 ${W} ${H}" aria-label="mini-batch scatter">${dots}</svg>
      <div class="bp-legend">${legend}</div>`;
}

// Higher-dim vector classification → one colored chip per sample, labeled by class.
function batchClassChips(rows) {
  const chips = rows.map(r => `<span class="bp-chip" style="border-color:${_CLS_COLORS[r.y % _CLS_COLORS.length]};color:${_CLS_COLORS[r.y % _CLS_COLORS.length]}">${r.y}</span>`).join('');
  return `<div class="bp-chips">${chips}</div><div class="bp-note">each chip = one sample, numbered by its true class</div>`;
}

// Image classification → small grayscale tiles (channel 0), labeled by class.
function batchImageTiles(rows, meta) {
  const [C, H, Wd] = meta.sampleShape;
  const MAX = 12, show = rows.slice(0, MAX), cell = Math.max(3, Math.min(10, Math.floor(60 / Math.max(H, Wd))));
  const tiles = show.map(r => {
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < H * Wd; i++) { mn = Math.min(mn, r.x[i]); mx = Math.max(mx, r.x[i]); }
    const rng = (mx - mn) || 1, sw = Wd * cell, sh = H * cell;
    let rects = '';
    for (let y = 0; y < H; y++) for (let x = 0; x < Wd; x++) {
      const v = Math.round(((r.x[y * Wd + x] - mn) / rng) * 255);
      rects += `<rect x="${x * cell}" y="${y * cell}" width="${cell}" height="${cell}" fill="rgb(${v},${v},${v})"/>`;
    }
    return `<div class="bp-tile"><svg viewBox="0 0 ${sw} ${sh}" width="${sw}" height="${sh}">${rects}</svg><span class="bp-tlabel" style="color:${_CLS_COLORS[r.y % _CLS_COLORS.length]}">${r.y}</span></div>`;
  }).join('');
  return `<div class="bp-tiles">${tiles}</div><div class="bp-note">channel 0 shown · label = true class${rows.length > MAX ? ` · first ${MAX} of ${rows.length}` : ''}</div>`;
}

// Overfit needs a task to optimize, but the CNN/encoder/ResNet presets ship with
// no loss layer — so training has no gradient and refuses to run. Pick a sensible
// loss from the final output: a vector output whose width differs from the input
// is class logits → CrossEntropyLoss; anything else (same size as input, or a
// spatial map) is treated as reconstruction/regression → MSELoss.
function overfitAutoLoss(outRank, outSize, inSize) {
  if (outRank === 1 && outSize !== inSize) return 'CrossEntropyLoss';
  return 'MSELoss';
}

// Which layers can the filmstrip thumbnail? Any whose per-sample output is a
// grid: spatial [C,H,W] (conv/pool/norm2d/activations) or a vector [D]
// (linear/flatten/latent). Labels are "<Type> #<n>" with n the 1-based count of
// that type across ALL layers. Default pick: last spatial (deepest feature map /
// bottleneck), else last vector.
function filmEligibleLayers(network, trace) {
  const seen = {}, layers = [];
  let lastSpatial = -1, lastVector = -1;
  for (let idx = 0; idx < network.length; idx++) {
    const type = network[idx].type;
    seen[type] = (seen[type] || 0) + 1;
    const t = trace[idx + 1];
    if (!t || !t.outShape) continue;
    const per = t.outShape.slice(1);   // drop batch dim
    let kind = null;
    if (per.length === 3) kind = 'spatial';
    else if (per.length === 1) kind = 'vector';
    else continue;
    layers.push({ idx, label: `${type} #${seen[type]}`, kind });
    if (kind === 'spatial') lastSpatial = idx; else lastVector = idx;
  }
  const def = lastSpatial >= 0 ? lastSpatial : lastVector;
  return { layers, def };
}

// Reduce a per-sample activation buffer to a small raw-valued grid for the
// filmstrip thumbnail. Spatial [C,H,W] → mean over channels → area-average
// pool to at most 16×16. Vector (H===1 && C===1) → pool to at most 32 wide.
// Returns RAW values; the renderer owns the (shared) color scale.
function filmDownsample(data, C, H, W) {
  // Vector case: one row, cap width at 32.
  if (C === 1 && H === 1) {
    const OW = Math.min(32, W), grid = new Float32Array(OW);
    for (let ox = 0; ox < OW; ox++) {
      const x0 = Math.floor(ox * W / OW), x1 = Math.max(x0 + 1, Math.floor((ox + 1) * W / OW));
      let s = 0; for (let x = x0; x < x1; x++) s += data[x];
      grid[ox] = s / (x1 - x0);
    }
    return { grid, w: OW, h: 1 };
  }
  // Spatial: mean over channels into [H,W].
  const plane = new Float32Array(H * W);
  for (let c = 0; c < C; c++) { const base = c * H * W; for (let i = 0; i < H * W; i++) plane[i] += data[base + i]; }
  for (let i = 0; i < H * W; i++) plane[i] /= C;
  // Area-average pool to ≤16×16.
  const OH = Math.min(16, H), OW = Math.min(16, W), grid = new Float32Array(OH * OW);
  for (let oy = 0; oy < OH; oy++) {
    const y0 = Math.floor(oy * H / OH), y1 = Math.max(y0 + 1, Math.floor((oy + 1) * H / OH));
    for (let ox = 0; ox < OW; ox++) {
      const x0 = Math.floor(ox * W / OW), x1 = Math.max(x0 + 1, Math.floor((ox + 1) * W / OW));
      let s = 0, n = 0;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { s += plane[y * W + x]; n++; }
      grid[oy * OW + ox] = s / n;
    }
  }
  return { grid, w: OW, h: OH };
}

// Overfit filmstrip: how the ONE sample's feature map (chosen layer) and the
// network's prediction evolve across training steps. Shown only in overfit mode.
// Build one filmstrip frame from the CURRENT live forward pass: the chosen sample's
// downsampled map at every eligible layer, plus the network's prediction. Used both
// to seed a live "before training" frame and (during training) to capture each step.
function filmFrameFromTrace(step) {
  const elig = filmEligibleLayers(network, trace);
  const maps = {};
  elig.layers.forEach(l => {
    const t = trace[l.idx + 1]; if (!t || !t.xOut) return;
    const per = t.outShape.slice(1);
    const sampleSize = per.reduce((a, b) => a * b, 1);
    const first = t.xOut.subarray(0, sampleSize);   // sample 0 of the batch
    const [C, H, W] = l.kind === 'spatial' ? per : [1, 1, per[0]];
    maps[l.idx] = filmDownsample(first, C, H, W);
  });
  const outT = trace[trace.length - 2];
  let pred = null, predC = 0;
  if (outT && outT.xOut) {
    const outSize = outT.outShape.slice(1).reduce((a, b) => a * b, 1);
    pred = outT.xOut.slice(0, outSize);   // sample 0's output
    predC = outT.outShape[outT.outShape.length - 1];
  }
  return { step, pred, predC, maps };
}

// Build one filmstrip frame by running the FIXED probe sample (dataset sample 0)
// through the CURRENT network. Temporarily swaps the input + targets to the probe,
// forwards quietly, then restores the live training/inspection state untouched — so
// it's safe to call both during training and during a render. The probe is constant,
// so every difference across frames is the network learning, which is what makes the
// strip meaningful in normal multi-class training, not just overfit.
function probeFrame(step) {
  if (!dataset || !dataset.X) return filmFrameFromTrace(step);
  const { X, Y, meta } = dataset;
  const s = Math.max(0, Math.min(_filmProbe, meta.nSamples - 1));
  const off = s * meta.sampleSize;
  const savedOverride = _batchOverride, savedTrace = trace, savedTargets = currentTargets;
  _batchOverride = { data: X.slice(off, off + meta.sampleSize), shape: [1, ...meta.sampleShape] };
  const perT = meta.targetSize;
  currentTargets = meta.kind === 'cls' ? Int32Array.from([Y[s]]) : Y.slice(s * perT, s * perT + perT);
  _trainQuiet = true; runForward(); _trainQuiet = false;
  const f = filmFrameFromTrace(step);
  _batchOverride = savedOverride; trace = savedTrace; currentTargets = savedTargets;
  return f;
}
// Capture: snapshot the current weights (so the probe can be re-picked later) and push
// the probe's frame at those weights.
function probeForwardCapture(step) { _filmWeights.push(snapshotWeights()); _film.push(probeFrame(step)); }

// Deep-copy every layer's learnable weight arrays / restore them. Used to re-run the
// probe under each frame's historical weights when the user picks a different sample.
function snapshotWeights() {
  return network.map(l => { const w = {}; if (l.weights) for (const k in l.weights) { const v = l.weights[k]; if (v && v.slice) w[k] = v.slice(); } return w; });
}
function loadWeights(snap) {
  network.forEach((l, i) => { const w = snap[i]; if (!w || !l.weights) return; for (const k in w) if (l.weights[k] && l.weights[k].set) l.weights[k].set(w[k]); });
}
// Pick which dataset sample the filmstrip follows. Rebuilds every stored frame by
// re-running the new probe under each frame's snapshotted weights — instant, no retrain.
function setFilmProbe(v) {
  if (!dataset) return;
  _filmProbe = Math.max(0, Math.min(parseInt(v) || 0, dataset.meta.nSamples - 1));
  if (_filmWeights.length === _film.length && _film.length) {
    const live = snapshotWeights();
    const rebuilt = _film.map((f, i) => { loadWeights(_filmWeights[i]); return probeFrame(f.step); });
    loadWeights(live);
    _film = rebuilt;
  }
  if (currentTab === 'train') renderInspectorKeepScroll();
}

// The ACTUAL input sample, rendered as a real image (RGB or grayscale) or a heat
// strip — so "what does my sample look like" is answered directly, at a legible size.
function filmSampleHTML(meta) {
  if (!dataset || !dataset.X) return '';
  const per = meta.sampleShape, X = dataset.X, sz = meta.sampleSize;
  const s = Math.max(0, Math.min(_filmProbe, meta.nSamples - 1)), off = s * sz;
  const who = _overfitOne ? 'the one example being memorized'
    : `sample ${s}${meta.kind === 'cls' && dataset.Y ? ` (true class ${dataset.Y[s]})` : ''}, a fixed probe run through the net each step`;
  if (per.length === 3) {
    const [C, H, W] = per, target = 132, cell = Math.max(2, Math.round(target / Math.max(H, W)));
    let mn = Infinity, mx = -Infinity;
    for (let i = 0; i < C * H * W; i++) { mn = Math.min(mn, X[off + i]); mx = Math.max(mx, X[off + i]); }
    const rng = (mx - mn) || 1;
    let rects = '';
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let col;
      if (C === 3) {
        const r = Math.round(((X[off + y * W + x] - mn) / rng) * 255);
        const g = Math.round(((X[off + H * W + y * W + x] - mn) / rng) * 255);
        const b = Math.round(((X[off + 2 * H * W + y * W + x] - mn) / rng) * 255);
        col = `rgb(${r},${g},${b})`;
      } else {
        let sum = 0; for (let c = 0; c < C; c++) sum += X[off + c * H * W + y * W + x]; sum /= C;
        const v = Math.round(((sum - mn) / rng) * 255); col = `rgb(${v},${v},${v})`;
      }
      rects += `<rect x="${x * cell}" y="${y * cell}" width="${cell}" height="${cell}" fill="${col}"/>`;
    }
    return `<div class="film-sample"><div class="fs-label">▸ your sample: the actual input [${per.join('×')}]</div>
      <svg class="fs-img" viewBox="0 0 ${W * cell} ${H * cell}" width="${W * cell}" height="${H * cell}">${rects}</svg>
      <div class="fs-note">${C === 3 ? 'RGB' : 'mean over ' + C + ' channel' + (C > 1 ? 's' : '')} · ${who}</div></div>`;
  }
  // Vector input → a single-row heat strip.
  const D = sz;
  let mn = Infinity, mx = -Infinity; for (let i = 0; i < D; i++) { mn = Math.min(mn, X[off + i]); mx = Math.max(mx, X[off + i]); }
  const rng = (mx - mn) || 1, cw = Math.max(4, Math.min(16, Math.floor(240 / D)));
  let rects = ''; for (let i = 0; i < D; i++) { const v = Math.round(((X[off + i] - mn) / rng) * 255); rects += `<rect x="${i * cw}" y="0" width="${cw}" height="26" fill="rgb(${v},${v},${v})"/>`; }
  return `<div class="film-sample"><div class="fs-label">▸ your sample: input vector [${D}]</div>
      <svg class="fs-img" viewBox="0 0 ${D * cw} 26" width="${Math.min(D * cw, 260)}" height="26">${rects}</svg>
      <div class="fs-note">${who}</div></div>`;
}

function filmstripHTML() {
  if (!dataset || !trace || trace.length < 2) return '';
  const elig = filmEligibleLayers(network, trace);
  if (!elig.layers.length) return `<div class="insp-note">No filmstrip here: it visualizes one sample through a feature map, but this network has no spatial <b>[C×H×W]</b> or vector <b>[D]</b> layer to thumbnail (only loss/scalar outputs). Add a Conv2d, Linear, or Flatten layer to watch a sample evolve as it trains.</div>`;
  // Resolve the selected layer: keep prior choice if still eligible, else default.
  let sel = _filmLayer;
  if (!elig.layers.some(l => l.idx === sel)) sel = elig.def;
  const selLayer = elig.layers.find(l => l.idx === sel) || elig.layers[0];
  const opts = elig.layers.map(l =>
    `<option value="${l.idx}"${l.idx === sel ? ' selected' : ''}>${l.label}</option>`).join('');
  const meta = dataset.meta;
  // Before training: seed a single live frame from the current (untrained) network so
  // the sample's journey is visible up front. After training: the captured strip,
  // whose first frame is the INITIAL network and last is the TRAINED one.
  const trained = _film.length >= 2;
  const frames = trained ? _film : [probeFrame(0)];
  // Shared color scale across the shown frames, so change across the strip is real.
  let lo = Infinity, hi = -Infinity;
  frames.forEach(f => { const m = f.maps[sel]; if (!m) return; for (let i = 0; i < m.grid.length; i++) { lo = Math.min(lo, m.grid[i]); hi = Math.max(hi, m.grid[i]); } });
  const span = (hi - lo) || 1;
  const box = _filmSize === 'S' ? 46 : _filmSize === 'L' ? 104 : 70;
  const n = frames.length;
  const track = frames.map((f, i) => {
    const m = f.maps[sel];
    const map = m ? filmMapSVG(m, lo, span, box) : '<div class="film-nomap">n/a</div>';
    const pred = filmPredHTML(f, meta, box);
    const tag = !trained ? 'now' : i === 0 ? 'initial' : i === n - 1 ? 'trained' : `s${f.step}`;
    const cls = trained && (i === 0 || i === n - 1) ? ' key' : '';
    return `<div class="film-frame${cls}"><div class="film-map">${map}</div><div class="film-pred">${pred}</div><div class="film-step">${tag}</div></div>`;
  }).join('');
  const sizeBtns = ['S', 'M', 'L'].map(s => `<button class="btn btn-mini${_filmSize === s ? ' on' : ''}" onclick="setFilmSize('${s}')" title="thumbnail size">${s}</button>`).join('');
  const probeName = _overfitOne ? 'your sample' : 'a fixed probe sample';
  const hint = trained
    ? `${probeName} is held constant across frames (first = <b>initial</b> network, last = <b>trained</b>), so every change in ${selLayer.label} is the <b>weights learning</b>, not the input.`
    : `showing the <b>current</b> (untrained) network on ${probeName}. Press <b>▶▶ Train</b> to grow the strip and watch the feature maps evolve as it learns.`;
  const nSamp = meta.nSamples;
  const probeS = Math.max(0, Math.min(_filmProbe, nSamp - 1));
  const probePick = nSamp > 1
    ? `<label class="film-pick" title="which dataset sample to follow through training">sample <input class="opt-hp-in film-probe" type="number" min="0" max="${nSamp - 1}" value="${probeS}" onchange="setFilmProbe(this.value)"></label>` : '';
  return `<div class="filmstrip">
      <div class="film-head">Filmstrip: one sample through the network
        <span class="film-tools">${probePick}<label class="film-pick">layer <select onchange="setFilmLayer(this.value)">${opts}</select></label><span class="film-size">size ${sizeBtns}</span></span>
      </div>
      ${filmSampleHTML(meta)}
      <div class="film-track">${track}</div>
      <div class="film-cap">top: ${selLayer.label} activations (mean over channels, shared scale) · bottom: prediction. ${hint}</div>
    </div>`;
}

// One thumbnail grid → grayscale SVG rects using a shared [lo, lo+span] scale.
// `box` is the target pixel size of the longest side (drives thumbnail size S/M/L).
function filmMapSVG(m, lo, span, box) {
  const cell = Math.max(2, Math.min(22, Math.floor((box || 60) / Math.max(m.w, m.h))));
  let rects = '';
  for (let y = 0; y < m.h; y++) for (let x = 0; x < m.w; x++) {
    const v = Math.round(((m.grid[y * m.w + x] - lo) / span) * 255);
    rects += `<rect x="${x * cell}" y="${y * cell}" width="${cell}" height="${cell}" fill="rgb(${v},${v},${v})"/>`;
  }
  return `<svg viewBox="0 0 ${m.w * cell} ${m.h * cell}" width="${m.w * cell}" height="${m.h * cell}">${rects}</svg>`;
}

// The prediction cell for a frame: class@conf, dist peak, reconstruction, or ŷ0.
function filmPredHTML(f, meta, box) {
  const pred = f.pred, C = f.predC;
  if (!pred || !C) return 'n/a';
  if (meta.kind === 'cls' || meta.kind === 'dist') {
    const sm = softmaxRows(pred, 1, C);
    let mx = -Infinity, mi = 0;
    for (let j = 0; j < C; j++) if (sm[j] > mx) { mx = sm[j]; mi = j; }
    const col = _CLS_COLORS[mi % _CLS_COLORS.length];
    return `<b style="color:${col}">${mi}</b> <i>${(mx * 100).toFixed(0)}%</i>`;
  }
  // Regression. If output matches the input sample shape → reconstruction thumbnail.
  const per = meta.sampleShape, sampleSize = meta.sampleSize;
  if (C === sampleSize && per.length === 3) {
    const [Cc, H, W] = per;
    const m = filmDownsample(pred.subarray(0, sampleSize), Cc, H, W);
    let rlo = Infinity, rhi = -Infinity;
    for (let i = 0; i < m.grid.length; i++) { rlo = Math.min(rlo, m.grid[i]); rhi = Math.max(rhi, m.grid[i]); }
    return filmMapSVG(m, rlo, (rhi - rlo) || 1, box);
  }
  return `ŷ₀ <i>${pred[0].toFixed(2)}</i>`;
}

// Layer dropdown handler: switch which stored map the filmstrip shows (no retrain).
function setFilmLayer(v) { _filmLayer = parseInt(v); if (currentTab === 'train') renderInspectorKeepScroll(); }

// Distribution target → bars of the first sample's target distribution.
function batchDistBars(rows, meta) {
  const r = rows[0], C = meta.classes, mx = Math.max(...Array.from(r.y));
  const bars = Array.from({ length: C }, (_, j) => {
    const h = mx ? (r.y[j] / mx) * 48 : 0;
    return `<div class="bp-bar" title="class ${j}: ${r.y[j].toFixed(3)}"><span style="height:${h.toFixed(0)}px"></span><i>${j}</i></div>`;
  }).join('');
  return `<div class="bp-bars">${bars}</div><div class="bp-note">target probability distribution for sample 0 (${C} classes)</div>`;
}

// Regression → a small input→target table for the first few samples.
function batchRegTable(rows, meta) {
  // x and y can have different widths (input size vs the network's output size), so
  // each side gets its own column count instead of sharing one.
  const dx = Math.min(3, meta.sampleSize), dy = Math.min(3, meta.targetSize), show = rows.slice(0, 6);
  const cols = (n, tag) => Array.from({ length: n }, (_, j) => `<td>${tag}${j}</td>`).join('');
  const vals = (v, n) => Array.from({ length: n }, (_, j) => `<td>${v[j].toFixed(2)}</td>`).join('');
  const head = `<tr><td>#</td>${cols(dx, 'x')}<td>→</td>${cols(dy, 'y')}</tr>`;
  const body = show.map((r, i) => `<tr><td>${i}</td>${vals(r.x, dx)}<td>→</td>${vals(r.y, dy)}</tr>`).join('');
  const trunc = [meta.sampleSize > dx ? `${dx} of ${meta.sampleSize} input dims` : '', meta.targetSize > dy ? `${dy} of ${meta.targetSize} target dims` : '']
    .filter(Boolean).join(', ');
  return `<table class="bp-reg">${head}${body}</table><div class="bp-note">input → fixed target (first ${show.length}${trunc ? `, ${trunc}` : ''})</div>`;
}

// Step-selection handlers (scrub / nudge / jump-to-live).
function selectTrainStep(v) { _trainSel = parseInt(v); if (_trainSel >= _trainHist.length - 1) _trainSel = -1; if (currentTab === 'train') renderInspectorKeepScroll(); }
function trainStepNudge(delta) {
  const n = _trainHist.length; if (!n) return;
  const cur = trainSelIndex();
  _trainSel = Math.max(0, Math.min(cur + delta, n - 1));
  if (_trainSel >= n - 1) _trainSel = -1;
  if (currentTab === 'train') renderInspectorKeepScroll();
}
function trainStepLive() { _trainSel = -1; if (currentTab === 'train') renderInspectorKeepScroll(); }

// One-click: append a loss layer so the network has a task, then rebuild the
// dataset around it and refresh the TRAIN view (used by the "no loss layer" hint).
function trainAddLoss(type) {
  addLayer(type);
  runForward();          // populate trace so networkOutDim/lossType are correct
  dataset = null; _trainSel = -1; _pendingAutoLoss = null;
  ensureDataset();
  if (currentTab === 'train') renderInspector();
}
// How many epochs one ▶▶ Train run does. Clamped to a sane range.
function setTrainEpochs(v) {
  _trainEpochs = Math.max(1, Math.min(200, parseInt(v) || 5));
  if (currentTab === 'train') renderInspector();
}
// The ask-first auto-loss prompt: user confirmed → append the suggested loss.
function acceptAutoLoss() {
  const t = _pendingAutoLoss; if (!t) return;
  _pendingAutoLoss = null;
  trainAddLoss(t);   // appends the loss, rebuilds the dataset, re-renders
  setStatus(`added ${t}; press ▶▶ Train again to overfit this sample`, false);
}
function dismissAutoLoss() { _pendingAutoLoss = null; if (currentTab === 'train') renderInspector(); }
// The inline "add a loss?" banner shown when overfit was pressed with no loss layer.
function autoLossPromptHTML() {
  if (!_pendingAutoLoss) return '';
  const lastL = network[network.length - 1];
  if (lastL && /Loss$/.test(lastL.type)) { _pendingAutoLoss = null; return ''; }   // a loss got added elsewhere
  return `<div class="train-autoloss">
      <span class="al-msg">⚠ Overfit needs a loss layer to make a gradient. Add <b>${_pendingAutoLoss}</b> so this network can train?</span>
      <span class="al-actions">
        <button class="btn btn-mini run" onclick="acceptAutoLoss()" title="append ${_pendingAutoLoss} to the network and rebuild the task">+ Add ${_pendingAutoLoss}</button>
        <button class="btn btn-mini" onclick="dismissAutoLoss()" title="leave the network unchanged">Dismiss</button>
      </span>
    </div>`;
}

// Reset the training curve + optimizer state (leaves the dataset intact).
function resetTrain() {
  if (_training) stopTraining();
  _trainHist = []; _batchCursor = 0; _trainStep = 0; _trainSel = -1; _film = []; _filmLayer = -1; _filmWeights = []; _filmProbe = 0;
  if (typeof resetOptim === 'function') resetOptim();
  clearBatch();
  if (currentTab === 'train') renderInspector();
}

// Whole-network gradient-flow chart (mean |∂L/∂y| per layer). Returns '' if no grads.
function flowChartHTML() {
  if (!trace || trace.length===0 || !trace.some(t=>t&&t.grad)) return '';
  const data=gradFlowData(trace, network);
  if (!data.length) return '';
  const mags=data.map(d=>d.mag);
  const maxMag=Math.max(...mags, 1e-12);
  const logs=mags.map(m=>Math.log10(m+1e-12));
  const lo=Math.min(...logs), hi=Math.max(...logs), span=(hi-lo)||1;
  const rows=data.map((d,i)=>{
    const pct=Math.max(3, Math.round(((logs[i]-lo)/span)*100));
    const cls=d.mag<maxMag*1e-3 ? 'gf-vanish' : (d.mag>1e3 ? 'gf-explode' : '');
    return `<div class="gf-row">
      <div class="gf-name" title="${d.type}">${i}. ${d.type}</div>
      <div class="gf-track"><div class="gf-bar ${cls}" style="width:${pct}%"></div></div>
      <div class="gf-val">${fmtV(d.mag)}</div>
    </div>`;
  }).join('');
  return `
    <div class="insp-section">
      <div class="insp-label">Gradient flow: mean |∂L/∂y| per layer (whole network)</div>
      <div class="gf-chart">${rows}</div>
      <div class="gf-legend">bar length = log₁₀ magnitude · bottom row is nearest the loss · <span class="gf-vanish-t">amber</span> = vanishing (&lt;0.1% of peak)</div>
    </div>
    <div class="narrative-panel">${flowNarrative(data)}</div>`;
}

function flowNarrative(data) {
  const mags=data.map(d=>d.mag), mx=Math.max(...mags), mn=Math.min(...mags.filter(m=>m>0).concat(mx));
  const ratio = mn>0 ? mx/mn : Infinity;
  const weakest=data.reduce((a,b)=>b.mag<a.mag?b:a, data[0]);
  let diag;
  if (data.some(d=>d.mag>1e3)) diag=`Some layers show very large gradients (>10³), a sign of exploding gradients. Watch for instability; gradient clipping or lower learning rate would help.`;
  else if (ratio>1e4) diag=`Gradient magnitude drops by over 4 orders of magnitude from the loss back to "${weakest.type}" (layer ${data.indexOf(weakest)}). That's classic vanishing-gradient territory, where the earliest layers barely learn. Saturating activations (Sigmoid/Tanh) and deep stacks are the usual cause.`;
  else diag=`Gradients stay within ${ratio<10?'one':Math.round(Math.log10(ratio))+' orders of'} magnitude across the network: healthy flow, every layer receives a usable training signal.`;
  return `Each bar is the average absolute gradient arriving at a layer's output during backprop. Reading bottom-to-top traces the signal from the loss back toward the input. ${diag}`;
}

