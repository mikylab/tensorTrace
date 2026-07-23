// ══════════════════════════════════════════════
//  WATCH-IT-COMPUTE  — a number grid you can play through term by term
// ══════════════════════════════════════════════
let _mvState=null, _mvTimer=null;
let _mvLine=0;     // which output line (neuron) the compute card traces, for Linear
let _mvExample=0;  // which batch example (output row) Linear traces — set by clicking an output pixel
let _mvChan=0;     // which channel the Compute heatmap paints / traces, for 4-D (Conv/Pool) tensors
let _chmZoom=true; // whether hovering a heatmap pops the magnifier loupe (vs. just highlight + values)
let _chmInChanPainted=-1; // channel currently painted on the source plane, so the stepper only repaints on a channel change
let _mvStage=0;    // which of the 8 attention stages the trace is showing
let _mvHead=0;     // which attention head

const ATTN_STAGES = [
  {key:'q',    label:'Q = x·Wq'},
  {key:'k',    label:'K = x·Wk'},
  {key:'v',    label:'V = x·Wv'},
  {key:'score',label:'S = Q·Kᵀ'},
  {key:'scale',label:'S / √dₕ'},
  {key:'soft', label:'softmax(S)'},
  {key:'av',   label:'A·V'},
  {key:'out',  label:'concat heads · Wo'},
];

function mvSetStage(i){ _mvStage=Math.max(0,Math.min(ATTN_STAGES.length-1,i)); renderInspector(); }
function mvSetHead(h){ _mvHead=Math.max(0,h); renderInspector(); }

function mvNum(v){
  if(v==null) return '·';
  if(!isFinite(v)) return 'nan';
  const a=Math.abs(v);
  if(a>=100) return v.toFixed(1);
  if(a>=10)  return v.toFixed(2);
  return v.toFixed(3);
}

// Direction of the player: 'fwd' computes y from x·W+b; 'bwd' computes ∂L/∂x
// from the incoming gradient. Backward is offered wherever a backward pass ran,
// so every layer can be traced in both directions, not just Linear + activations.
let _mvDir='fwd';
function mvCanBwd(t, layer){ return !!(t && t.grad && t.gradIn); }
function mvSetDir(dir){ if(dir===_mvDir) return; _mvDir=dir; _mvLine=0; _mvExample=0; _mvChan=0; renderInspector(); }

// Decode a flat index within example 0 of a [B,C,H,W] tensor into its coords.
function chwOf(shape, idx){
  const C=shape[1]||1, H=shape[2]||1, W=shape[3]||1, hw=H*W;
  const c=Math.floor(idx/hw)%C, r=idx%hw;
  return {c, h:Math.floor(r/W), w:r%W, C, H, W};
}

// Build the data the player animates, or null if this layer has no real numbers yet.
function mathVizData(t, layer){
  if(!t || !t.xIn || !t.xOut) return null;
  if(_mvDir==='bwd' && mvCanBwd(t, layer)) return mathVizDataBwd(t, layer);
  return mathVizDataFwd(t, layer);
}

// Shared shell for a dot-product (reduce) trace: products that sum into a result.
function mvReduceBase(extra){
  return Object.assign({kind:'reduce', dir:'fwd', op:'sum', aRole:'data'}, extra);
}

// The 8-stage walkthrough of attention. Stages 1-7 work inside one head on
// dh-sized vectors; stage 8 is the only one that sees all heads at once, which
// is where the concatenation becomes visible.
function mvAttnStage(t, layer){
  const p=layer.params, w=layer.weights;
  const D=parseInt(p.embed_dim), H=parseInt(p.num_heads), dh=D/H;
  const S=t.inShape[1], MAX=16;
  const i=Math.max(0, Math.min(_mvLine, S-1));          // the query token
  const h=Math.max(0, Math.min(_mvHead, H-1));
  const st=ATTN_STAGES[Math.max(0,Math.min(_mvStage,7))].key;
  const lbl=(n)=> (_tokenLabels && _tokenLabels[n]) ? `"${_tokenLabels[n]}"` : `token ${n}`;
  const stageNav={stages:ATTN_STAGES, stage:_mvStage, head:h, headMax:H-1, dh:dh};

  // Stages 1-3: a projection is a dot product of the token row with a weight row.
  if(st==='q'||st==='k'||st==='v'){
    const M = st==='q'?w.Wq : st==='k'?w.Wk : w.Wv;
    const cached = st==='q'?w._q : st==='k'?w._k : w._v;
    const j=h*dh;                                        // first output dim of this head
    const n=Math.min(D, MAX), terms=[];
    for(let c=0;c<n;c++) terms.push({x:t.xIn[i*D+c], w:M[j*D+c], p:t.xIn[i*D+c]*M[j*D+c]});
    let rest=null;
    if(D>MAX){ let s=0; for(let c=MAX;c<D;c++) s+=t.xIn[i*D+c]*M[j*D+c]; rest={count:D-MAX, sum:s}; }
    const U=st.toUpperCase();
    return mvReduceBase({canBwd:false, attn:stageNav, terms, rest, hasBias:false, bias:0,
      out:cached[i*D+j], total:D, line:i, lineMax:S-1, lineLabel:'token',
      cols:{k:'c', a:'x[c]', b:`W${st}[${j},c]`, p:'x·W', acc:'Σ so far'},
      sources:[
        {sym:'<span class="sym-x">x</span>', name:`${lbl(i)}'s vector`, from:'previous layer', role:'data', vals:terms.map(tm=>tm.x)},
        {sym:`<span class="sym-w">W${st}[${j}]</span>`, name:`${U} weights`, from:`row ${j} (head ${h}, dim 0)`, role:'weight', vals:terms.map(tm=>tm.w)},
      ],
      accSym:`<span class="sym-y">${U}[${i},${j}]</span>`, traceLbl:`<span class="sym-y">${U}[${i}]</span>`,
      cap:`${U} is just a Linear projection of the input. This traces dim 0 of head ${h}'s ${U} vector for ${lbl(i)}. Q asks "what am I looking for", K advertises "what do I offer", V carries "what I pass on if chosen". Same input, three different learned views of it.`});
  }

  // Stage 4: the raw score between the query token and one key token.
  if(st==='score'){
    const j=Math.max(0, Math.min(_mvExample, S-1));      // the key token
    const terms=[];
    for(let d=0;d<dh;d++) terms.push({x:w._q[i*D+h*dh+d], w:w._k[j*D+h*dh+d], p:w._q[i*D+h*dh+d]*w._k[j*D+h*dh+d]});
    let raw=0; for(const tm of terms) raw+=tm.p;
    return mvReduceBase({canBwd:false, attn:stageNav, terms, rest:null, hasBias:false, bias:0,
      out:raw, total:dh, line:i, lineMax:S-1, lineLabel:'token',
      cols:{k:'d', a:`Q[${i},d]`, b:`K[${j},d]`, p:'Q·K', acc:'Σ so far'},
      sources:[
        {sym:`<span class="sym-x">Q[${i}]</span>`, name:`${lbl(i)}'s query`, from:'stage 1', role:'data', vals:terms.map(tm=>tm.x)},
        {sym:`<span class="sym-w">K[${j}]</span>`, name:`${lbl(j)}'s key`, from:'stage 2', role:'weight', vals:terms.map(tm=>tm.w)},
      ],
      accSym:`<span class="sym-y">S[${i},${j}]</span>`, traceLbl:`<span class="sym-y">S[${i},${j}]</span>`,
      cap:`The score is a plain dot product: how well does ${lbl(i)}'s query match ${lbl(j)}'s key? High means "pay attention to this one". Only ${dh} terms, because head ${h} works in its own ${dh}-dimensional slice.`});
  }

  // Stage 5: the scale. One number, but the reason for it is the lesson.
  if(st==='scale'){
    const j=Math.max(0, Math.min(_mvExample, S-1));
    let raw=0; for(let d=0;d<dh;d++) raw+=w._q[i*D+h*dh+d]*w._k[j*D+h*dh+d];
    return {kind:'scalar', dir:'fwd', attn:stageNav, line:i, lineMax:S-1, lineLabel:'token',
      rows:[{label:`raw score S[${i},${j}]`, val:raw},
            {label:`÷ √dₕ = √${dh}`, val:Math.sqrt(dh)},
            {label:'scaled score', val:raw/Math.sqrt(dh)}],
      cap:`Dot products grow with dimension: ${dh} random terms give a score of size about √${dh}. Feed that straight to softmax and it saturates, the gradient goes flat, and nothing learns. Dividing by √${dh} holds the variance near 1. Note it is √dₕ (the PER-HEAD width), not √${D}.`};
  }

  // Stage 6: softmax across the whole row. This IS the attention row.
  if(st==='soft'){
    const ao=(h*S+i)*S, row=[];
    for(let j=0;j<S;j++) row.push({j, label:lbl(j), weight:w._attn[ao+j]});
    let sum=0; for(const r of row) sum+=r.weight;
    return {kind:'attnrow', dir:'fwd', attn:stageNav, row, sum, line:i, lineMax:S-1, lineLabel:'token',
      cap:`Softmax turns the ${S} scaled scores into weights that sum to exactly ${sum.toFixed(4)}. This row IS what ${lbl(i)} attends to. Because it is a normalized distribution, attending more to one token necessarily means attending less to another.`};
  }

  // Stage 7: blend the value vectors by those weights.
  if(st==='av'){
    const d=0, ao=(h*S+i)*S, terms=[];
    for(let j=0;j<Math.min(S,MAX);j++)
      terms.push({x:w._attn[ao+j], w:w._v[j*D+h*dh+d], p:w._attn[ao+j]*w._v[j*D+h*dh+d]});
    return mvReduceBase({canBwd:false, attn:stageNav, terms, rest:null, hasBias:false, bias:0,
      out:w._ctx[i*D+h*dh+d], total:S, line:i, lineMax:S-1, lineLabel:'token',
      cols:{k:'j', a:`A[${i},j]`, b:`V[j,0]`, p:'A·V', acc:'Σ so far'},
      sources:[
        {sym:`<span class="sym-x">A[${i}]</span>`, name:'attention weights', from:'stage 6', role:'data', vals:terms.map(tm=>tm.x)},
        {sym:'<span class="sym-w">V</span>', name:'value vectors', from:'stage 3', role:'weight', vals:terms.map(tm=>tm.w)},
      ],
      accSym:`<span class="sym-y">ctx[${i},0]</span>`, traceLbl:`<span class="sym-y">ctx[${i}]</span>`,
      cap:`The output for ${lbl(i)} is a weighted average of every token's value vector, weighted by the attention row. Tokens with weight near 0 contribute nothing. This is the step where information actually moves between tokens.`});
  }

  // Stage 8: heads rejoin, then one more projection.
  const n=Math.min(D, MAX), terms=[];
  for(let c=0;c<n;c++) terms.push({x:w._ctx[i*D+c], w:w.Wo[c], p:w._ctx[i*D+c]*w.Wo[c]});
  return mvReduceBase({canBwd:false, attn:stageNav, terms, rest:null, hasBias:false, bias:0,
    out:t.xOut[i*D], total:D, line:i, lineMax:S-1, lineLabel:'token',
    cols:{k:'c', a:'ctx[c]', b:'Wo[0,c]', p:'ctx·Wo', acc:'Σ so far'},
    sources:[
      {sym:'<span class="sym-x">ctx</span>', name:`all ${H} heads, concatenated`, from:'stage 7', role:'data', vals:terms.map(tm=>tm.x)},
      {sym:'<span class="sym-w">Wo[0]</span>', name:'output projection', from:'row 0 of Wo', role:'weight', vals:terms.map(tm=>tm.w)},
    ],
    accSym:`<span class="sym-y">y[${i},0]</span>`, traceLbl:`<span class="sym-y">y[${i}]</span>`,
    cap:`Every head produced its own ${dh}-dim answer for ${lbl(i)}. They sit side by side in one ${D}-dim vector, and Wo mixes them. Until this point the ${H} heads never saw each other.`});
}

function mathVizDataFwd(t, layer){
  const type=layer.type, MAX=16, canBwd=mvCanBwd(t, layer);
  if(type==='ScaledDotProductAttention' && layer.weights._attn) return mvAttnStage(t, layer);
  if(type==='Linear' && layer.weights.W){
    const inF=parseInt(layer.params.in_features), outF=parseInt(layer.params.out_features);
    const B=t.inShape[0]||1, ex=Math.max(0, Math.min(_mvExample, B-1));   // which batch example
    const li=Math.max(0, Math.min(_mvLine, outF-1));   // which output neuron / line
    const x=t.xIn, W=layer.weights.W, b=layer.weights.b, off=li*inF, xoff=ex*inF;
    const n=Math.min(inF, MAX), terms=[];
    for(let k=0;k<n;k++){ terms.push({x:x[xoff+k], w:W[off+k], p:x[xoff+k]*W[off+k]}); }
    let rest=null;
    if(inF>MAX){ let s=0; for(let k=MAX;k<inF;k++) s+=x[xoff+k]*W[off+k]; rest={count:inF-MAX, sum:s}; }
    const yi = B>1 ? `${ex},${li}` : `${li}`;
    return mvReduceBase({canBwd, terms, rest, bias:b?b[li]:0, hasBias:true, out:t.xOut[ex*outF+li],
      total:inF, line:li, lineMax:outF-1, lineLabel:'neuron',
      cols:{k:'k', a:'x[k]', b:`W[${li},k]`, p:'x·W', acc:'Σ so far'},
      sources:[
        {sym:'<span class="sym-x">x</span>', name:B>1?`input row ${ex}`:'input', from:"prev layer's output", role:'data', vals:terms.map(tm=>tm.x)},
        {sym:`<span class="sym-w">W[${li}]</span>`, name:'weights', from:`row ${li} of W`, role:'weight', vals:terms.map(tm=>tm.w)},
      ],
      finalRow:{k:'+b', b:mvNum(b?b[li]:0), p:`→ <span class="sym-y">y[${yi}]</span>`},
      accSym:`<span class="sym-y">y[${yi}]</span>`, traceLbl:`<span class="sym-y">y[${yi}]</span>`,
      cap:`Output y[${yi}] is the dot product of ${B>1?`input row ${ex} (example ${ex})`:'the input row x'} with weight row W[${li},:], then plus bias b[${li}]. Each Step adds one product into the running sum. Use ◀ ▶ to trace a different neuron${B>1?', or click another output pixel to pick the example (row) and neuron (column)':''}.`});
  }
  if(type==='Conv2d' && layer.weights.W && t.inShape.length===4){
    const K=parseInt(layer.params.kernel_size), S=parseInt(layer.params.stride), P=parseInt(layer.params.padding);
    const Ci=t.inShape[1], H=t.inShape[2], W2=t.inShape[3];
    const outN=t.outShape[1]*t.outShape[2]*t.outShape[3];          // output px in example 0
    const li=Math.max(0, Math.min(_mvLine, outN-1));
    const o=chwOf(t.outShape, li), co=o.c, oh=o.h, ow=o.w;          // this output pixel
    const x=t.xIn, W=layer.weights.W, b=layer.weights.b;
    const all=[];
    for(let ci=0;ci<Ci;ci++) for(let kh=0;kh<K;kh++) for(let kw=0;kw<K;kw++){
      const ih=oh*S+kh-P, iw=ow*S+kw-P, inB=ih>=0&&ih<H&&iw>=0&&iw<W2;
      const xv=inB?x[((ci)*H+ih)*W2+iw]:0, wv=W[((co*Ci+ci)*K+kh)*K+kw];
      // sc/ph/pw let the heatmap follow this tap to the right input channel & cell.
      all.push({x:xv, w:wv, p:xv*wv, sc:ci, ph:inB?ih:-1, pw:inB?iw:-1,
        pos:`c${ci}·${ih<0||ih>=H?'∅':ih},${iw<0||iw>=W2?'∅':iw}`});
    }
    // Show the full receptive field when it's modest (an image reads only 1–3
    // input channels) so every channel's taps get their own ledger row and
    // heatmap plane; only a deep stack (>MVCONV_MAX taps) folds the tail into rest.
    const MVCONV_MAX=49, cap=all.length<=MVCONV_MAX?all.length:MAX;
    const terms=all.slice(0,cap);
    let rest=null;
    if(all.length>cap){ let s=0; for(let k=cap;k<all.length;k++) s+=all[k].p; rest={count:all.length-cap, sum:s}; }
    return mvReduceBase({canBwd, terms, rest, perChanSrc:true, bias:b?b[co]:0, hasBias:true, out:t.xOut[li],
      total:all.length, line:li, lineMax:outN-1, lineLabel:'output px', kCol:'pos',
      cols:{k:'c·y,x', a:'x', b:'W', p:'x·W', acc:'Σ so far'},
      sources:[
        {sym:'<span class="sym-x">x</span>', name:'input patch', from:`${K}×${K} window`, role:'data', vals:terms.map(tm=>tm.x)},
        {sym:`<span class="sym-w">W[${co}]</span>`, name:'kernel', from:`filter ${co}`, role:'weight', vals:terms.map(tm=>tm.w)},
      ],
      finalRow:{k:'+b', b:mvNum(b?b[co]:0), p:`→ <span class="sym-y">y</span>`},
      accSym:`<span class="sym-y">y[${co},${oh},${ow}]</span>`, traceLbl:`<span class="sym-y">y[${co},${oh},${ow}]</span>`,
      srcHead:`One conv output is just a dot product: slide kernel ${co} over the ${K}×${K} input patch under it${Ci>1?`, across all ${Ci} input channels`:''}, multiply, and add, then add the bias.`,
      cap:`Output pixel y[${co},${oh},${ow}] sums W·x over ${Ci>1?`all ${Ci} input channels × `:''}the ${K}×${K} window, then adds bias b[${co}]. (∅ = padding, counts as 0.)${Ci>1?' As you Play, the input heatmap switches to whichever channel the current tap reads.':''} Use ◀ ▶ to trace a different output pixel.`});
  }
  if((type==='MaxPool2d'||type==='AvgPool2d') && t.inShape.length===4){
    const K=parseInt(layer.params.kernel_size), S=parseInt(layer.params.stride);
    const C=t.inShape[1], H=t.inShape[2], W2=t.inShape[3], isMax=type==='MaxPool2d';
    const outN=t.outShape[1]*t.outShape[2]*t.outShape[3];
    const li=Math.max(0, Math.min(_mvLine, outN-1));
    const o=chwOf(t.outShape, li), c=o.c, oh=o.h, ow=o.w;
    const x=t.xIn, terms=[];
    for(let kh=0;kh<K;kh++) for(let kw=0;kw<K;kw++){
      const ih=oh*S+kh, iw=ow*S+kw;
      terms.push({x:x[(c*H+ih)*W2+iw], pos:`${ih},${iw}`});
    }
    return mvReduceBase({op:isMax?'max':'mean', noProd:true, canBwd, terms, rest:null,
      hasBias:false, count:K*K, out:t.xOut[li], total:K*K, line:li, lineMax:outN-1, lineLabel:'output px',
      cols:{k:'h,w', a:'x in window', acc:isMax?'max so far':'Σ so far'},
      finalRow:{k:isMax?'max':'÷k²', p:`→ <span class="sym-y">y</span>`},
      accSym:`<span class="sym-y">y[${c},${oh},${ow}]</span>`, traceLbl:`<span class="sym-y">y[${c},${oh},${ow}]</span>`,
      cap:isMax
        ? `Max-pool keeps the single largest value in each ${K}×${K} window. Step to watch the running max climb. Use ◀ ▶ to trace a different output pixel.`
        : `Avg-pool sums the ${K}×${K} window then divides by k²=${K*K}. Step to build the sum; the last step takes the mean. Use ◀ ▶ to trace a different output pixel.`});
  }
  if(['ReLU','LeakyReLU','Sigmoid','Tanh','Softmax'].includes(type)){
    const x=t.xIn, y=t.xOut, n=Math.min(x.length, MAX);
    const a=type==='LeakyReLU'?(+layer.params.negative_slope||0.01):0;
    const expr=i=>{
      if(type==='ReLU') return `max(0, ${mvNum(x[i])})`;
      if(type==='LeakyReLU') return x[i]>0?`${mvNum(x[i])}`:`${a}·${mvNum(x[i])}`;
      if(type==='Sigmoid') return `σ(${mvNum(x[i])})`;
      if(type==='Tanh') return `tanh(${mvNum(x[i])})`;
      return `exp(x[${i}]) / Σ exp(x)`; // Softmax
    };
    const terms=[]; for(let i=0;i<n;i++) terms.push({x:x[i], y:y[i], expr:expr(i)});
    const X=`<span class="sym-x">x[i]</span>`;
    const eqExpr=type==='ReLU'?`max(0, ${X})`
      :type==='LeakyReLU'?`${X} if ${X}>0 else ${a}·${X}`
      :type==='Sigmoid'?`σ(${X}) = 1 / (1 + e⁻ˣ)`
      :type==='Tanh'?`tanh(${X})`
      :`exp(${X}) / Σⱼ exp(x[j])`;
    const caps={
      ReLU:'Each output is computed on its own: y = max(0, x). Play to walk element by element.',
      LeakyReLU:`Element-wise: y = x if x>0 else ${a}·x. Play to walk element by element.`,
      Sigmoid:'Element-wise squash y = 1/(1+e⁻ˣ) into (0,1). Play to walk element by element.',
      Tanh:'Element-wise squash y = tanh(x) into (−1,1). Play to walk element by element.',
      Softmax:'Each output is exp(xᵢ) ÷ Σⱼexp(xⱼ); the whole row sums to 1. Play to walk element by element.'
    };
    return {kind:'map', dir:'fwd', canBwd, terms, total:x.length, line:0, lineMax:0,
      cols:{k:'i', a:'x[i]', p:'y[i] = f(x[i])'}, aRole:'data', pRole:'data', accSym:'y[i]',
      traceLbl:`<span class="sym-y">y</span> = ${eqExpr}`, cap:caps[type]};
  }
  // Element-preserving layers (Flatten, Dropout, Add, BatchNorm…) — a true 1:1 map.
  const x=t.xIn, y=t.xOut;
  if(x.length===y.length){
    const n=Math.min(x.length, MAX), terms=[];
    for(let i=0;i<n;i++) terms.push({x:x[i], y:y[i], expr:''});
    const caps={
      Flatten:'Flatten only reshapes: every value is copied straight through, just reindexed into one long vector.',
      Dropout:'At eval time Dropout is the identity: every value passes through unchanged.',
      Add:'Residual add: each output is this input plus the matching value from the skip branch.',
      BatchNorm1d:'Per-feature: each value is normalized then scaled/shifted by γ, β. Play to walk across.'
    };
    return {kind:'map', dir:'fwd', canBwd, terms, total:x.length, line:0, lineMax:0,
      cols:{k:'i', a:'x[i]', p:'y[i]'}, aRole:'data', pRole:'data', accSym:'y[i]',
      traceLbl:`<span class="sym-y">y[i]</span> = ${type}(<span class="sym-x">x</span>)[i]`,
      cap:caps[type]||`${type}: walk the input → output values one position at a time.`};
  }
  // Last resort: counts differ and there's no per-element rule — show the value stream.
  const n=Math.min(Math.max(x.length,y.length), MAX), terms=[];
  for(let i=0;i<n;i++) terms.push({x:i<x.length?x[i]:null, y:i<y.length?y[i]:null});
  return {kind:'io', dir:'fwd', canBwd, terms, total:Math.max(x.length,y.length), line:0, lineMax:0,
    cols:{k:'pos', a:'x', p:'y'}, aRole:'data', pRole:'data', accSym:'y',
    traceLbl:`<span class="sym-y">y</span> = ${type}(<span class="sym-x">x</span>)`,
    cap:`${type}: top column is the input tensor, bottom the output. The positions don't line up 1:1, so this is just the value stream.`};
}

// Backward player data — how this layer turns the incoming ∂L/∂y into ∂L/∂x.
function mathVizDataBwd(t, layer){
  const type=layer.type, MAX=16;
  const upName = currentStep<network.length-1 ? network[currentStep+1].type : 'the loss';
  if(type==='Linear' && layer.weights.W){
    const inF=parseInt(layer.params.in_features), outF=parseInt(layer.params.out_features);
    const j=Math.max(0, Math.min(_mvLine, inF-1));          // which ∂L/∂x[j]
    const g=t.grad, W=layer.weights.W;                       // g = ∂L/∂y (len outF)
    const n=Math.min(outF, MAX), terms=[];
    for(let i=0;i<n;i++){ const w=W[i*inF+j]; terms.push({x:g[i], w:w, p:g[i]*w}); }
    let rest=null;
    if(outF>MAX){ let s=0; for(let i=MAX;i<outF;i++) s+=g[i]*W[i*inF+j]; rest={count:outF-MAX, sum:s}; }
    const out=t.gradIn?t.gradIn[j]:(terms.reduce((s,tm)=>s+tm.p,0)+(rest?rest.sum:0));
    return mvReduceBase({dir:'bwd', op:'sum', canBwd:true, terms, rest, hasBias:false, out,
      total:outF, line:j, lineMax:inF-1, lineLabel:'input', accClass:'acc-grad', aRole:'grad',
      cols:{k:'i', a:'δ[i]', b:`W[i,${j}]`, p:'δ·W', acc:'Σ so far'},
      srcHead:`Backward is a dot product too, but over the OUTPUT neurons. Input ${j}'s gradient collects δ[i] (arriving from ${upName}) times the weight W[i,${j}] that linked them.`,
      sources:[
        {sym:'<span class="grad-val">δ</span>', name:'∂L/∂y in', from:`from ${upName}`, role:'grad', vals:terms.map(tm=>tm.x)},
        {sym:`<span class="sym-w">W[:,${j}]</span>`, name:'weights', from:`column ${j} of W`, role:'weight', vals:terms.map(tm=>tm.w)},
      ],
      finalRow:{k:'=', b:'', p:`→ <span class="grad-val">∂L/∂x[${j}]</span>`},
      accSym:`<span class="grad-val">∂L/∂x[${j}]</span>`, traceLbl:`<span class="grad-val">∂L/∂x[${j}]</span>`,
      cap:`The gradient for input ${j} accumulates a contribution from every output neuron i. Step to add them up; use ◀ ▶ to trace a different input.`});
  }
  if(type==='Conv2d' && layer.weights.W && t.inShape.length===4 && t.gradIn){
    const K=parseInt(layer.params.kernel_size), S=parseInt(layer.params.stride), P=parseInt(layer.params.padding);
    const Ci=t.inShape[1], H=t.inShape[2], W2=t.inShape[3];
    const Co=t.outShape[1], Ho=t.outShape[2], Wo=t.outShape[3];
    const inN=Ci*H*W2;
    const j=Math.max(0, Math.min(_mvLine, inN-1));
    const ip=chwOf(t.inShape, j), ci=ip.c, ih=ip.h, iw=ip.w;        // this input pixel
    const g=t.grad, W=layer.weights.W, all=[];
    for(let co=0;co<Co;co++) for(let kh=0;kh<K;kh++) for(let kw=0;kw<K;kw++){
      const ohn=ih+P-kh, own=iw+P-kw;
      if(ohn%S||own%S) continue;                                    // this offset can't hit (ih,iw)
      const oh=ohn/S, ow=own/S;
      if(oh<0||oh>=Ho||ow<0||ow>=Wo) continue;
      const gv=g[((co*Ho+oh)*Wo+ow)], wv=W[((co*Ci+ci)*K+kh)*K+kw];
      // sc = the output-filter plane this δ comes from, so the grad heatmap follows it.
      all.push({x:gv, w:wv, p:gv*wv, sc:co, ph:oh, pw:ow, pos:`f${co}·${oh},${ow}`});
    }
    const MVCONV_MAX=49, cap=all.length<=MVCONV_MAX?all.length:MAX;
    const terms=all.slice(0,cap);
    let rest=null;
    if(all.length>cap){ let s=0; for(let k=cap;k<all.length;k++) s+=all[k].p; rest={count:all.length-cap, sum:s}; }
    return mvReduceBase({dir:'bwd', op:'sum', canBwd:true, terms, rest, perChanSrc:true, hasBias:false,
      out:t.gradIn[j], total:all.length, line:j, lineMax:inN-1, lineLabel:'input px', accClass:'acc-grad', aRole:'grad',
      cols:{k:'f·y,x', a:'δ', b:'W', p:'δ·W', acc:'Σ so far'},
      srcHead:`Input ${ci},${ih},${iw}'s gradient gathers δ from every output pixel that used it, each weighted by the kernel tap that connected them.`,
      sources:[
        {sym:'<span class="grad-val">δ</span>', name:'∂L/∂y in', from:`from ${upName}`, role:'grad', vals:terms.map(tm=>tm.x)},
        {sym:'<span class="sym-w">W</span>', name:'kernel taps', from:'weights that touched it', role:'weight', vals:terms.map(tm=>tm.w)},
      ],
      finalRow:{k:'=', b:'', p:`→ <span class="grad-val">∂L/∂x</span>`},
      accSym:`<span class="grad-val">∂L/∂x[${ci},${ih},${iw}]</span>`, traceLbl:`<span class="grad-val">∂L/∂x[${ci},${ih},${iw}]</span>`,
      cap:`This input fed ${all.length} output${all.length===1?' pixel':' pixels'}; its gradient is the sum of each δ times the kernel weight that linked them. Use ◀ ▶ to trace a different input pixel.`});
  }
  if((type==='MaxPool2d'||type==='AvgPool2d') && t.inShape.length===4 && t.gradIn){
    const C=t.inShape[1], H=t.inShape[2], W2=t.inShape[3], isMax=type==='MaxPool2d';
    const inN=C*H*W2, j=Math.max(0, Math.min(_mvLine, inN-1));
    const ip=chwOf(t.inShape, j);
    return {kind:'map', dir:'bwd', canBwd:true,
      terms:[{x:t.grad?null:null, y:t.gradIn[j], expr:isMax
        ? (t.gradIn[j]?'δ of its window (it was the max)':'0 (another value won the max)')
        : `δ of its window ÷ k²`}],
      total:1, line:j, lineMax:inN-1, lineLabel:'input px',
      cols:{k:'c,h,w', a:'', p:'∂L/∂x'}, aRole:'grad', pRole:'grad',
      accSym:`<span class="grad-val">∂L/∂x[${ip.c},${ip.h},${ip.w}]</span>`,
      traceLbl:`<span class="grad-val">∂L/∂x[${ip.c},${ip.h},${ip.w}]</span>`,
      cap:isMax
        ? `Max-pool routes gradient sparsely: only the position that won its window gets δ, everything else gets 0. Use ◀ ▶ to check a different input pixel.`
        : `Avg-pool spreads gradient evenly: every position in a window gets δ ÷ k². Use ◀ ▶ to check a different input pixel.`};
  }
  if(['ReLU','LeakyReLU','Sigmoid','Tanh'].includes(type)){
    const x=t.xIn, g=t.grad, gin=t.gradIn, n=Math.min(x.length, MAX);
    const a=type==='LeakyReLU'?(+layer.params.negative_slope||0.01):0;
    const slopeTxt = type==='ReLU'?'1 where x>0, else 0'
      : type==='LeakyReLU'?`1 where x>0, else ${a}`
      : type==='Sigmoid'?'y·(1−y)' : '1−y²';
    const exprFn=i=>{
      if(type==='ReLU') return `${mvNum(g[i])}·(x>0?1:0)`;
      if(type==='LeakyReLU') return `${mvNum(g[i])}·(x>0?1:${a})`;
      if(type==='Sigmoid') return `${mvNum(g[i])}·y(1−y)`;
      return `${mvNum(g[i])}·(1−y²)`;
    };
    const terms=[]; for(let i=0;i<n;i++) terms.push({x:g[i], y:gin?gin[i]:null, expr:exprFn(i)});
    return {kind:'map', dir:'bwd', canBwd:true, terms, total:x.length, line:0, lineMax:0,
      cols:{k:'i', a:'δ[i]', p:'∂L/∂x[i]'}, aRole:'grad', pRole:'grad', accSym:'∂L/∂x[i]',
      traceLbl:`<span class="grad-val">∂L/∂x[i]</span> = <span class="grad-val">δ[i]</span> · f′(x[i])`,
      cap:`Element-wise: each input gradient is the incoming δ[i] scaled by the local slope f′(x[i]). For ${type}, that slope is ${slopeTxt}.`};
  }
  // Generic element-preserving backward (Flatten, Dropout, Add, BatchNorm…): δ[i] → ∂L/∂x[i].
  const g=t.grad, gin=t.gradIn;
  if(gin && g && g.length===gin.length){
    const n=Math.min(g.length, MAX), terms=[];
    for(let i=0;i<n;i++) terms.push({x:g[i], y:gin[i], expr:''});
    const caps={
      Flatten:'Flatten just reshapes, so backward reshapes too: each ∂L/∂x[i] is the matching ∂L/∂y, unchanged.',
      Dropout:'At eval time Dropout is the identity, so gradient passes straight through.',
      Add:'A residual add copies gradient to both branches: ∂L/∂x[i] = ∂L/∂y[i].',
      BatchNorm1d:'Per-feature affine: gradient is scaled by γ (and the normalization), shown element by element.'
    };
    return {kind:'map', dir:'bwd', canBwd:true, terms, total:g.length, line:0, lineMax:0,
      cols:{k:'i', a:'δ[i]', p:'∂L/∂x[i]'}, aRole:'grad', pRole:'grad', accSym:'∂L/∂x[i]',
      traceLbl:`<span class="grad-val">∂L/∂x[i]</span> ← <span class="grad-val">δ[i]</span>`,
      cap:caps[type]||`${type} passes gradient through element by element.`};
  }
  // No usable backward numbers — fall back to the forward trace.
  return mathVizDataFwd(t, layer);
}

const _mvControls = `
  <div class="mviz-ctrl">
    <button class="mviz-btn play" id="mv-play" onclick="mvPlay()">▶ Play</button>
    <button class="mviz-btn" onclick="mvStep()">Step ›</button>
    <button class="mviz-btn" onclick="mvReset()">↻ Reset</button>
    <span class="mviz-status" id="mv-status"></span>
  </div>`;

// One grid row: a colored symbol/name label paired with its cell strip.
function mvRow(sym, name, cls, cellsHtml){
  return `<div class="mviz-row">
    <div class="mviz-rowlbl ${cls}"><span class="rl-sym">${sym}</span><span class="rl-name">${name}</span></div>
    <div class="mviz-cells">${cellsHtml}</div>
  </div>`;
}

// Wrap the grid + controls + readout in a card. The header names exactly what
// the player is tracing right now (one neuron, one output pixel, …) — the
// general formula lives once in the equation hero above, so nothing repeats.
// The attention stage/head picker. Stages are the 8 named steps of the layer;
// the head selector only appears when there is more than one head to compare.
function mvAttnNav(d){
  if(!d || !d.attn) return '';
  const a=d.attn;
  const stages=a.stages.map((s,i)=>
    `<button class="mvst-btn${i===a.stage?' on':''}" onclick="mvSetStage(${i})" title="stage ${i+1} of ${a.stages.length}">${s.label}</button>`).join('');
  let heads='';
  if(a.headMax>0){
    const btns=[];
    for(let h=0;h<=a.headMax;h++)
      btns.push(`<button class="mvst-btn${h===a.head?' on':''}" onclick="mvSetHead(${h})" title="head ${h} works in its own ${a.dh}-dim slice">${h}</button>`);
    heads=`<div class="mv-attnrow"><span class="mvst-tag">head</span>${btns.join('')}
      <span class="mvst-note">${a.headMax+1} heads of ${a.dh} dims each</span></div>`;
  }
  return `<div class="mv-attnnav"><div class="mv-attnrow"><span class="mvst-tag">stage</span>${stages}</div>${heads}</div>`;
}

function mvCard(d, gridRows){
  const bwd=d.dir==='bwd';
  const lbl=d.traceLbl || d.accSym || '';
  // Plain-language preview of what the table below actually IS, shown before the
  // reader hits the (otherwise unlabeled) rows — so "what is this thing" is
  // answered up front instead of inferred from a caption underneath it.
  // Static cards (a single scalar, or a whole attention row) have nothing to
  // fold in one term at a time, so they skip the player and its running total.
  const isStatic = d.kind==='scalar' || d.kind==='attnrow';
  const intro = isStatic
    ? (d.kind==='scalar'
        ? `No sum to walk through here: this stage is one number, and what it is <em>for</em>.`
        : `The whole row at once, because softmax is a single operation over all the scores together.`)
    : d.kind==='reduce'
    ? `One row per term: press <b>▶ Play</b> or <b>Step</b> to fold each one into the running sum <b>Σ</b> on the right, until it lands on the final value below.`
    : `One row per element, and this layer applies the same rule to each value independently (no running sum here).`;
  return `<div class="compute${bwd?' compute-bwd':''}">
    <div class="compute-head">
      <span class="ch-title">${bwd?'◀ backward':'▶ forward'}</span>
      <span class="ch-trace">tracing ${lbl}</span>
      ${mvLineSelector(d)}
    </div>
    <div class="compute-body">
      ${mvAttnNav(d)}
      <div class="mviz-intro">${intro}</div>
      ${isStatic?'':_mvControls}
      <div class="mviz-grid">${gridRows}</div>
      ${isStatic?'':'<div class="mviz-sum" id="mv-sum"></div>'}
      <div class="mviz-cap">${d.cap||''}</div>
    </div>
  </div>`;
}
// "You are here" rail for the layer's lifecycle: Forward → Backward → Update. The
// three nodes ARE the mode buttons (clicking switches via mvSetDir); the connectors
// label the handoff between stages (what one produces that the next consumes), and
// the current stage is lit. Role colors tag the artifacts: green=data (x, y),
// amber=grad (∂L/∂θ), purple=weights (θ′).
function phaseRailHTML(mode, toPrev, fromNext, paramGradStr){
  const titles={fwd:'show the forward pass: how y is built',
    bwd:'show the backward pass: how the gradients are computed',
    upd:'show the update: how the optimizer changes the weights'};
  const node=(id,name,desc)=>`<button type="button" class="pr-node pr-${id}${mode===id?' on':''}" onclick="mvSetDir('${id}')" title="${titles[id]}">
      <span class="pr-name">${name}</span><span class="pr-desc">${desc}</span></button>`;
  const link=(art,cls)=>`<div class="pr-link"><span class="pr-art ${cls}">${art}</span><span class="pr-tip">▶</span></div>`;
  // What Forward hands Backward: the cached activations the local gradients need.
  // What Backward hands Update: this layer's parameter gradients (or nothing if none).
  const fwdToBwd=link('caches x, y', 'art-data');
  const bwdToUpd=link(paramGradStr || 'no params', paramGradStr?'art-grad':'art-none');
  return `<div class="phase-rail">
    <div class="pr-track">
      ${node('fwd','Forward','y = f(x, θ)')}
      ${fwdToBwd}
      ${node('bwd','Backward','δ in → grads out')}
      ${bwdToUpd}
      ${node('upd','Update','θ′ = θ + Δθ')}
    </div>
    <div class="pr-ext">
      <span>δ = <span class="art-grad">∂L/∂y</span> arrives from <b>${fromNext}</b></span>
      <span><span class="art-grad">∂L/∂x</span> leaves to <b>${toPrev}</b></span>
      <span><span class="art-weight">θ′</span> feeds the next forward pass</span>
    </div>
  </div>`;
}
// Worked numeric example — plugs THIS layer's real numbers into the equation,
// written out as one expanded expression (not an interactive ledger you have to
// Play/Step through, and not a symbol glossary): forward builds y[0] term by
// term in plain sight, then backward shows ∂L/∂x[0] the same way. This is the
// bridge between the symbolic equation above and the live numbers elsewhere.
function workedExample(t, layer){
  const N=v=>fmtV(v);
  const yOut = t.xOut && t.xOut.length ? t.xOut[0] : null;
  const gIn  = t.gradIn && t.gradIn.length ? t.gradIn[0] : null;
  const gOut = t.grad && t.grad.length ? t.grad[0] : null;
  let lines='';
  if (layer.type==='Linear' && layer.weights.W) {
    const inF=parseInt(layer.params.in_features), x=t.xIn, W=layer.weights.W, b=layer.weights.b;
    const terms=Math.min(3, inF);
    const sym=[]; const num=[];
    for (let j=0;j<terms;j++){ sym.push(`W[0,${j}]·x[${j}]`); num.push(`(${N(W[j])})(${N(x[j])})`); }
    const tail=inF>terms?' + …':'';
    lines=
      `<div class="wk-line">forward: <span class="wk-y">y[0]</span> = b[0] + <span class="wk-w">${sym.join(' + ')}</span>${tail}</div>`+
      `<div class="wk-line">= ${b?N(b[0]):'0'} + ${num.join(' + ')}${tail} = <span class="wk-y">${N(yOut)}</span></div>`+
      (gOut!==null?`<div class="wk-line">backward: <span class="wk-g">∂L/∂x[0]</span> = Σᵢ <span class="wk-g">∂L/∂y[i]</span>·<span class="wk-w">W[i,0]</span> = <span class="wk-g">${gIn!==null?N(gIn):'n/a'}</span></div>`:'');
  } else if (layer.type==='ReLU' || layer.type==='LeakyReLU') {
    const a = layer.type==='LeakyReLU' ? (+layer.params.negative_slope||0.01) : 0;
    const x0=t.xIn[0];
    lines=
      `<div class="wk-line">forward: <span class="wk-y">y[0]</span> = ${a?`x>0 ? x : ${a}·x`:'max(0, x[0])'} = ${a&&x0<0?`${a}·${N(x0)}`:`max(0, ${N(x0)})`} = <span class="wk-y">${N(yOut)}</span></div>`+
      (gOut!==null?`<div class="wk-line">backward: <span class="wk-g">∂L/∂x[0]</span> = <span class="wk-g">∂L/∂y[0]</span> · (x[0]${x0>0?'>0 → 1':`≤0 → ${a||0}`}) = ${N(gOut)} · ${x0>0?1:(a||0)} = <span class="wk-g">${gIn!==null?N(gIn):'n/a'}</span></div>`:'');
  } else if (['Sigmoid','Tanh','Softmax'].includes(layer.type)) {
    const fn = layer.type==='Sigmoid'?'σ(x[0])':layer.type==='Tanh'?'tanh(x[0])':'softmax(x)[0]';
    lines=
      `<div class="wk-line">forward: <span class="wk-y">y[0]</span> = ${fn} = <span class="wk-y">${N(yOut)}</span> &nbsp;<span style="color:var(--muted)">(from x[0] = ${N(t.xIn[0])})</span></div>`+
      (gIn!==null?`<div class="wk-line">backward: <span class="wk-g">∂L/∂x[0]</span> = <span class="wk-g">${N(gIn)}</span></div>`:'');
  } else {
    // Generic bridge: output[0] and ∂L/∂x[0] are the values shown above.
    lines=
      `<div class="wk-line"><span class="wk-y">output[0]</span> = <span class="wk-y">${N(yOut)}</span> &nbsp;<span style="color:var(--muted)">(this is the first value in the Output Tensor)</span></div>`+
      (gIn!==null?`<div class="wk-line"><span class="wk-g">∂L/∂input[0]</span> = <span class="wk-g">${N(gIn)}</span> &nbsp;<span style="color:var(--muted)">(this is the gradient ∂L/∂x shown above)</span></div>`:'');
  }
  return `<div class="insp-section">
      <div class="insp-label">Worked example</div>
      <div class="worked">${lines}</div>
    </div>`;
}
// The backward ledger traces ∂L/∂x (the gradient handed back). But the optimizer
// consumes a DIFFERENT pair — ∂L/∂W and ∂L/∂b — and those are never traced there.
// This block computes them explicitly from the same δ and x, with real numbers that
// land on the exact value the Update tab shows, closing the Backward → Update gap.
function paramGradWorked(t, layer){
  if(!t || (!t.dW && !t.db)) return '';
  const learn=layerLearnables(layer, t).filter(p=>p.grad);
  if(!learn.length) return '';
  const G=v=>fmtGradV(v), X=v=>fmtV(v), type=layer.type;
  let rows='';
  if(type==='Linear' && t.dW && t.db){
    const B=t.inShape[0]||1, inF=t.inShape[1], outF=t.outShape[1], g=t.grad, x=t.xIn;
    const cap=Math.min(B,3), tail=B>cap?' + …':'';
    const wt=[]; for(let i=0;i<cap;i++) wt.push(`(${G(g[i*outF])})(${X(x[i*inF])})`);
    const bt=[]; for(let i=0;i<cap;i++) bt.push(G(g[i*outF]));
    const sumLbl=B>1?'Σ<sub>batch</sub> ':'';
    rows=
      `<div class="pgw-line"><span class="pgw-sym">∂L/∂W[0,0]</span> = ${sumLbl}δ[i,0]·x[i,0]
        = ${wt.join(' + ')}${tail} = <span class="pgw-val">${G(t.dW[0])}</span></div>`+
      `<div class="pgw-line"><span class="pgw-sym">∂L/∂b[0]</span> = ${sumLbl}δ[i,0]
        = ${bt.join(' + ')}${tail} = <span class="pgw-val">${G(t.db[0])}</span></div>`;
  } else {
    // Conv / norm layers: the sum runs over too many positions to expand inline, so
    // name the formula and show the landed value (still the exact Update input).
    const F={
      Conv2d:[['∂L/∂W[0]','Σ δ·x over every output position (cross-correlation)', t.dW],
              ['∂L/∂b[0]','Σ δ over every output position', t.db]],
      BatchNorm1d:[['∂L/∂γ[0]','Σ δ·x̂ over the batch', t.dW],['∂L/∂β[0]','Σ δ over the batch', t.db]],
      InstanceNorm2d:[['∂L/∂γ[0]','Σ δ·x̂', t.dW],['∂L/∂β[0]','Σ δ', t.db]],
    }[type] || [['∂L/∂W[0]','sum of δ·x', t.dW],['∂L/∂b[0]','sum of δ', t.db]];
    rows=F.filter(r=>r[2]&&r[2].length).map(r=>
      `<div class="pgw-line"><span class="pgw-sym">${r[0]}</span> = ${r[1]} = <span class="pgw-val">${G(r[2][0])}</span></div>`).join('');
  }
  return `<div class="insp-section">
      <div class="insp-label">This layer's parameter gradients: what <b>Update</b> consumes</div>
      <div class="pgw">
        <div class="pgw-intro">The ledger above traced <span class="grad-val">∂L/∂x</span> (handed back).
          These are the <em>other</em> gradients backprop produces here, built from the same δ and the cached x:</div>
        ${rows}
        <div class="pgw-tie">▶ Switch to <b>Update</b>: these exact numbers are its
          <span class="grad-val">∂L/∂W</span> / <span class="grad-val">∂L/∂b</span> column.</div>
      </div>
    </div>`;
}
// Shared compact glossary renderer — a grid of <symbol, meaning> pairs. Null/blank
// items are dropped so callers can build the list conditionally.
function notationKeyHTML(items){
  const lis=items.filter(Boolean).map(it=>`<span class="nk-item"><b>${it.sym}</b> ${it.def}</span>`).join('');
  return `<div class="notation-key"><span class="nk-title">key: what the symbols mean</span>${lis}</div>`;
}
// Prev/next selector to trace a different output line (forward) or input line (backward).
function mvLineSelector(d){
  if(!d || (d.lineMax||0)<=0) return '';
  return `<span class="mv-linesel" title="trace a different ${d.lineLabel||'line'}">
    <span class="mvln-tag">${d.lineLabel||'line'}</span>
    <button class="mvln-btn" onclick="mvSetLine(-1)"${d.line<=0?' disabled':''}>◀</button>
    <span class="mvln-cur">${d.line+1}</span>
    <button class="mvln-btn" onclick="mvSetLine(1)"${d.line>=d.lineMax?' disabled':''}>▶</button>
    <span class="mvln-of">of ${d.lineMax+1}</span>
  </span>`;
}
// Switch which line the compute card traces, then re-render in place.
function mvSetLine(delta){
  if(!_mvState || !_mvState.data) return;
  const max=_mvState.data.lineMax||0;
  const nl=Math.max(0, Math.min(max, _mvLine+delta));
  if(nl===_mvLine) return;
  _mvLine=nl;
  renderInspectorKeepScroll();
}

