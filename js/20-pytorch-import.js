// ══════════════════════════════════════════════
//  PYTORCH IMPORT  (Phase 2 — Feature A)
// ══════════════════════════════════════════════
const PYTORCH_TO_LAYER = {
  'nn.Linear':'Linear', 'nn.Conv2d':'Conv2d', 'nn.ReLU':'ReLU',
  'nn.LeakyReLU':'LeakyReLU', 'nn.Sigmoid':'Sigmoid', 'nn.Tanh':'Tanh',
  'nn.Softmax':'Softmax', 'nn.Flatten':'Flatten', 'nn.BatchNorm1d':'BatchNorm1d',
  'nn.BatchNorm2d':'BatchNorm1d', 'nn.InstanceNorm2d':'InstanceNorm2d', 'nn.Dropout':'Dropout',
  'nn.MaxPool2d':'MaxPool2d', 'nn.AvgPool2d':'AvgPool2d',
  'nn.CrossEntropyLoss':'CrossEntropyLoss', 'nn.MSELoss':'MSELoss',
  'nn.L1Loss':'L1Loss', 'nn.SmoothL1Loss':'SmoothL1Loss',
  'nn.BCELoss':'BCELoss', 'nn.BCEWithLogitsLoss':'BCEWithLogitsLoss',
  'nn.NLLLoss':'NLLLoss', 'nn.KLDivLoss':'KLDivLoss',
  'nn.LayerNorm':'LayerNorm', 'nn.Embedding':'Embedding',
  'nn.MultiheadAttention':'ScaledDotProductAttention',
};
const POSITIONAL_ARGS = {
  Linear:['in_features','out_features'],
  Conv2d:['in_channels','out_channels','kernel_size','stride','padding'],
  MaxPool2d:['kernel_size','stride'], AvgPool2d:['kernel_size','stride'],
  BatchNorm1d:['num_features'], InstanceNorm2d:['num_features'], Dropout:['p'],
  LeakyReLU:['negative_slope'], Softmax:['dim'], SmoothL1Loss:['beta'],
  LayerNorm:['normalized_shape'], Embedding:['num_embeddings','embedding_dim'],
  ScaledDotProductAttention:['embed_dim','num_heads'], Patchify:['patch_size'],
  PositionalEncoding:['embed_dim'],
};

// Dimension params that must end up numeric for shapes to compute. When an arg
// resolves to an unresolved variable name (a string), we substitute a placeholder
// and flag it so the user knows to correct it.
const PLACEHOLDER_DIM = {
  in_features:64, out_features:64, in_channels:64, out_channels:64,
  num_features:64, kernel_size:3, stride:1, padding:0,
  normalized_shape:64, num_embeddings:64, embedding_dim:64, embed_dim:64, num_heads:1,
};

// Convert a Python literal token to a JS value. Evaluates simple int arithmetic
// (e.g. "32 * 14 * 14") so expressions common in fc-layer sizing import cleanly.
// `syms` (optional) maps known variable names → numeric values, so expressions
// like "3 + c_dim" or "conv_dim * 2" resolve when the variables were declared as
// constructor defaults or simple assignments (see ingestSymbols).
function parseVal(s, syms) {
  s=String(s).trim();
  if (s==='True') return true;
  if (s==='False') return false;
  if (s==='None') return null;
  // tuple like (3,3) → take first element (square kernels)
  const tup=s.match(/^\(\s*([^,)]+)/);
  if (tup) return parseVal(tup[1], syms);
  // substitute known variables, then evaluate as pure arithmetic
  let expr=s;
  if (syms && /[A-Za-z_]/.test(expr)) {
    expr=expr.replace(/[A-Za-z_]\w*/g, t => Object.prototype.hasOwnProperty.call(syms,t) ? String(syms[t]) : t);
  }
  // pure arithmetic over ints / floats (digits, . , + - * / and spaces only)
  if (/^[\d.\s*+/()-]+$/.test(expr) && /[\d]/.test(expr)) {
    try { const v=Function(`"use strict";return (${expr});`)(); if (typeof v==='number'&&isFinite(v)) return v; } catch(e){}
  }
  const n=parseFloat(s);
  return isNaN(n)?s:n;
}

// Build/extend a variable→value table from source text. Picks up two common
// sources of numeric constants used as layer dims:
//   • function/__init__ signature defaults:  def __init__(self, conv_dim=64, c_dim=5)
//   • plain assignments:                     curr_dim = conv_dim   /   hidden = 256
// Each value is evaluated against the table built so far, so later assignments
// may reference earlier ones. Non-numeric results are ignored. Loop-mutated
// variables (curr_dim *= 2 inside a for-loop) are intentionally out of scope.
function ingestSymbols(text, syms) {
  // signature defaults — name=default pairs inside def ...( ... )
  const defRe=/def\s+\w+\s*\(([\s\S]*?)\)\s*:/g;
  let d;
  while ((d=defRe.exec(text))!==null) {
    for (const part of smartSplit(d[1])) {
      const kv=part.match(/^\s*([A-Za-z_]\w*)\s*=\s*([\s\S]+)$/);
      if (kv) { const v=parseVal(kv[2], syms); if (typeof v==='number') syms[kv[1]]=v; }
    }
  }
  // simple assignments  name = expr  (skip ==, +=, *=, etc. via the [^=] guard)
  for (const line of text.split('\n')) {
    const a=line.match(/^\s*([A-Za-z_]\w*)\s*=\s*([^=].*)$/);
    if (a) { const v=parseVal(a[2], syms); if (typeof v==='number') syms[a[1]]=v; }
  }
  return syms;
}

// Split an arg string on top-level commas only (ignores commas inside (), [], {}).
function smartSplit(argsStr) {
  const parts=[]; let depth=0, cur='';
  for (const ch of argsStr) {
    if (ch==='('||ch==='['||ch==='{') depth++;
    else if (ch===')'||ch===']'||ch==='}') depth--;
    if (ch===',' && depth===0) { parts.push(cur); cur=''; }
    else cur+=ch;
  }
  if (cur.trim()!=='') parts.push(cur);
  return parts;
}

function parseArgs(argsStr, positional, syms) {
  const result={};
  const parts=smartSplit(argsStr);
  let posIdx=0;
  for (const part of parts) {
    if (part.trim()==='') continue;
    const kv=part.match(/^\s*([A-Za-z_]\w*)\s*=\s*([\s\S]+)$/);
    if (kv) result[kv[1]]=parseVal(kv[2], syms);
    else { if (posIdx<positional.length) result[positional[posIdx]]=parseVal(part, syms); posIdx++; }
  }
  return result;
}

// Transparent containers: their constructor args are themselves layers.
const PYTORCH_CONTAINERS = new Set(['nn.Sequential','nn.ModuleList']);

// Functional / method ops that commonly appear inside a forward() instead of as
// nn.* submodules — map each to the equivalent layer so a class whose forward
// uses F.relu / F.max_pool2d / x.view(...) imports those steps in the right place.
const FUNCTIONAL_TO_LAYER = {
  relu:'ReLU', leaky_relu:'LeakyReLU', sigmoid:'Sigmoid', tanh:'Tanh', softmax:'Softmax',
  max_pool2d:'MaxPool2d', avg_pool2d:'AvgPool2d',
  flatten:'Flatten', view:'Flatten', reshape:'Flatten',
};

// Build params for a functional call like F.max_pool2d(x, 2) or F.softmax(x, dim=1).
// The first positional arg is always the input tensor, so drop it before mapping the
// rest onto the layer's positional args.
function functionalParams(fn, type, argsStr, syms) {
  const pos=POSITIONAL_ARGS[type];
  if (!pos || !argsStr || !argsStr.trim()) return {};
  const rest=smartSplit(argsStr).slice(1).join(',');   // drop the tensor arg
  const params=parseArgs(rest, pos, syms);
  if ((type==='MaxPool2d'||type==='AvgPool2d') && params.stride===undefined && params.kernel_size!==undefined)
    params.stride=params.kernel_size;
  for (const k of Object.keys(params))
    if (PLACEHOLDER_DIM[k]!==undefined && typeof params[k]==='string') params[k]=PLACEHOLDER_DIM[k];
  return params;
}

// Import a full `class Net(nn.Module): __init__ + forward`. The flat scan in
// parsePytorch orders layers by where they appear in the source; this orders them
// by the sequence forward() actually calls them in — the only faithful order when
// forward reorders, skips, or nests its submodules. Returns {layers, warnings,
// notes}, or null when the source isn't a class-with-forward (so parsePytorch
// falls back to its flat scan, preserving the Sequential / bare-list behavior).
function parseClassForward(src, syms) {
  if (!/def\s+forward\s*\(/.test(src)) return null;        // no forward → not this path
  if (!/self\.\w+\s*=\s*nn\./.test(src)) return null;      // no nn submodules → not this path
  syms=syms||{};
  ingestSymbols(src, syms);   // constructor defaults + assignments → resolve dims

  const warnings=[], notes=[];
  if ((src.match(/class\s+\w+\s*\(/g)||[]).length > 1)
    notes.push('multiple class definitions found, so layers from all of them were read together; import one nn.Module at a time for reliable ordering');

  // 1) Module table: self.NAME = nn.Xxx(...) / nn.Sequential(...). Each name maps to
  //    the layer spec(s) it builds (a Sequential expands into several).
  const modLayers={}, defined=[];
  const assignRe=/self\.(\w+)\s*=\s*nn\./g;
  let a;
  while ((a=assignRe.exec(src))!==null) {
    const name=a[1];
    const nnStart=src.indexOf('nn.', a.index);
    const open=src.indexOf('(', nnStart);
    if (open<0) continue;
    let depth=1, i=open+1;
    while (i<src.length && depth>0) { const c=src[i]; if (c==='(') depth++; else if (c===')') depth--; i++; }
    const expr=src.slice(nnStart, i);   // "nn.Linear(8, 4)" / "nn.Sequential(...)"
    const sub=parsePytorch(expr, {...syms});
    warnings.push(...sub.warnings); notes.push(...sub.notes);
    if (sub.layers.length) { modLayers[name]=sub.layers; if (!defined.includes(name)) defined.push(name); }
  }

  // 2) forward() body — from its signature to the next method (or end of source).
  let body=src.slice(src.search(/def\s+forward\s*\(/));
  body=body.slice(body.indexOf(':')+1);
  const nextDef=body.search(/\n[ \t]*def\s/);
  if (nextDef>=0) body=body.slice(0, nextDef);

  // 3) Call order. Scan each statement left→right for module refs (self.NAME) and
  //    functional ops (F.relu, x.view, …); within one statement nested calls run
  //    inside-out, so reverse that statement's tokens — in
  //    `self.fc2(self.relu(self.fc1(x)))` the textual order fc2,relu,fc1 reverses
  //    to the true run order fc1,relu,fc2.
  const order=[];
  const tokRe=/self\.(\w+)|\bF\.(\w+)|\btorch\.(\w+)|\.(view|reshape|flatten)\s*\(/g;
  for (const stmt of body.split('\n')) {
    const toks=[]; let m; tokRe.lastIndex=0;
    while ((m=tokRe.exec(stmt))!==null) {
      if (m[1]!==undefined) { if (modLayers[m[1]]) toks.push({kind:'mod', name:m[1]}); }
      else {
        const fn=m[2]||m[3]||m[4];
        if (!FUNCTIONAL_TO_LAYER[fn]) continue;
        const op=stmt.indexOf('(', m.index);
        let args='';
        if (op>=0) { let d=1,j=op+1; while (j<stmt.length && d>0){ const c=stmt[j]; if (c==='(')d++; else if (c===')')d--; j++; } args=stmt.slice(op+1, j-1); }
        toks.push({kind:'fn', name:fn, args});
      }
    }
    toks.reverse();
    order.push(...toks);
  }

  // 4) Emit layers in call order; modules expand to their stored specs, functional
  //    ops become a fresh layer with args parsed for pooling / softmax.
  const layers=[], used=new Set();
  for (const tok of order) {
    if (tok.kind==='mod') { layers.push(...modLayers[tok.name].map(l=>({type:l.type, params:{...l.params}}))); used.add(tok.name); }
    else { const type=FUNCTIONAL_TO_LAYER[tok.name]; layers.push({type, params:functionalParams(tok.name, type, tok.args, syms)}); }
  }
  if (layers.length===0) return null;   // forward called nothing we recognize → fall back

  // 5) Note any submodule defined but never reached by forward (off the path).
  for (const name of defined) if (!used.has(name))
    notes.push(`self.${name} is defined but never called in forward(), so it was left out of the imported path`);

  return {layers, warnings, notes};
}

// Scan source for nn.Xyz(...) calls, matching balanced parens (handles nested tuples).
// `syms` carries the variable→value table across the recursive container descent so
// that constructor defaults / assignments declared above a call resolve in its args.
function parsePytorch(src, syms) {
  syms=syms||{};
  // A full class with a forward() is ordered by what forward calls, not by source
  // position — delegate to parseClassForward, which returns null for everything else.
  const cls=parseClassForward(src, syms);
  if (cls) return cls;
  const layers=[], warnings=[], notes=[];
  const re=/nn\.([A-Za-z_]\w*)\s*\(/g;
  let m, lastPos=0;
  while ((m=re.exec(src))!==null) {
    // ingest any variable declarations appearing before this call (position-aware,
    // so a variable's value reflects assignments seen above the layer)
    ingestSymbols(src.slice(lastPos, m.index), syms);
    const ptName='nn.'+m[1];
    // find matching close paren from m's open paren
    let depth=1, i=re.lastIndex;
    while (i<src.length && depth>0) {
      const ch=src[i];
      if (ch==='(') depth++;
      else if (ch===')') depth--;
      i++;
    }
    const argsStr=src.slice(re.lastIndex, i-1);
    re.lastIndex=i; lastPos=i;
    const internalName=PYTORCH_TO_LAYER[ptName];
    if (!internalName) {
      if (PYTORCH_CONTAINERS.has(ptName)) {
        // descend into the wrapper — its args are layers, not constructor params
        const inner=parsePytorch(argsStr, syms);
        layers.push(...inner.layers); warnings.push(...inner.warnings); notes.push(...inner.notes);
      } else warnings.push(ptName);
      continue;
    }
    const params=parseArgs(argsStr, POSITIONAL_ARGS[internalName]||[], syms);
    // PyTorch: pooling stride defaults to kernel_size when omitted
    if ((internalName==='MaxPool2d'||internalName==='AvgPool2d') && params.stride===undefined && params.kernel_size!==undefined)
      params.stride=params.kernel_size;
    // Unresolved dim (a leftover variable name) → substitute a placeholder so shapes
    // still compute, and record a note so the user knows to correct it.
    for (const key of Object.keys(params)) {
      if (PLACEHOLDER_DIM[key]!==undefined && typeof params[key]==='string') {
        notes.push(`${internalName}.${key}: couldn't resolve "${params[key]}" → using ${PLACEHOLDER_DIM[key]}`);
        params[key]=PLACEHOLDER_DIM[key];
      }
    }
    layers.push({type:internalName, params});
  }
  return {layers, warnings, notes};
}

// Replace the live network from a list of {type, params} specs, merging each
// onto its layer defaults and giving it fresh weights. Shared by import + restore.
function buildNetwork(specs) {
  _suppressLog=true;
  clearNetwork();
  specs.forEach(l=>{
    const def=LAYER_DEFS[l.type];
    const params={...def.defaultParams, ...l.params};
    network.push({type:l.type, params, weights:def.makeWeights(params), ...stageField(l)});
  });
  trace=[]; currentStep=-1;
  _suppressLog=false;
}

// Build the live network from parsed PyTorch layer specs.
function importNetwork(parsed) {
  if (compareMode) exitCompare();
  buildNetwork(parsed);
  logAction('import', `⇩ imported ${parsed.length} layer${parsed.length===1?'':'s'} from PyTorch`, '⇩');
  renderNetwork(); updateStatus();
}

function openImportModal() {
  document.getElementById('importError').textContent='';
  document.getElementById('importWarnBanner').style.display='none';
  document.getElementById('importModal').classList.add('open');
  setTimeout(()=>document.getElementById('importTextarea').focus(),50);
}
function closeImportModal() { document.getElementById('importModal').classList.remove('open'); }

// ── Export PyTorch (Phase 4) ──
function openExportModal() {
  const ta=document.getElementById('exportTextarea');
  ta.value=exportPytorch(network);
  document.getElementById('exportNote').textContent='';
  document.getElementById('exportModal').classList.add('open');
  setTimeout(()=>{ ta.focus(); ta.select(); },50);
}
function closeExportModal() { document.getElementById('exportModal').classList.remove('open'); }
function copyExport() {
  const ta=document.getElementById('exportTextarea');
  const note=document.getElementById('exportNote');
  const done=()=>{ note.textContent='✓ copied'; setTimeout(()=>note.textContent='',2000); };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(ta.value).then(done, ()=>{ ta.select(); document.execCommand('copy'); done(); });
  } else { ta.select(); document.execCommand('copy'); done(); }
}

function doImport() {
  const src=document.getElementById('importTextarea').value;
  const errEl=document.getElementById('importError');
  const banner=document.getElementById('importWarnBanner');
  errEl.textContent=''; banner.style.display='none';
  if (!src.trim()) { errEl.textContent='Paste some PyTorch layer definitions first.'; return; }
  let parsed;
  try { parsed=parsePytorch(src); }
  catch(e) { errEl.textContent='Parse error: '+e.message; return; }
  if (parsed.layers.length===0) {
    errEl.textContent='No recognized nn.* layers found. Check the format and try again.';
    return;
  }
  importNetwork(parsed.layers);
  closeImportModal();
  const notes=parsed.notes||[];
  if (parsed.warnings.length || notes.length) {
    const sections=[];
    if (parsed.warnings.length) {
      const lines=parsed.warnings.map(w=>`  · ${w} (not in TensorTrace layer library)`);
      sections.push(`⚠ Skipped ${parsed.warnings.length} unsupported layer(s):\n${lines.join('\n')}`);
    }
    if (notes.length) {
      const lines=notes.map(n=>`  · ${n}`);
      sections.push(`⚠ Substituted ${notes.length} unresolved dim(s). Edit these layers to correct:\n${lines.join('\n')}`);
    }
    banner.style.display='block';
    banner.textContent=sections.join('\n\n');
    setTimeout(()=>{ banner.style.display='none'; },12000);
  }
  setStatus(`imported ${parsed.layers.length} layers${parsed.warnings.length?` (${parsed.warnings.length} skipped)`:''}${notes.length?` (${notes.length} dim(s) need editing)`:''}: run forward`, false);
}

