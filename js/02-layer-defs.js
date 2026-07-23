// ══════════════════════════════════════════════
//  LAYER DEFINITIONS
// ══════════════════════════════════════════════
const LAYER_DEFS = {

  Linear: {
    group:'Core', color:'#7c6af7',
    defaultParams:{ in_features:4, out_features:4 },
    desc:'y = x·Wᵀ + b',
    makeWeights(p) {
      const {in_features:inF, out_features:outF} = p;
      const W = new Float32Array(outF * inF);
      const b = new Float32Array(outF);
      for (let i=0;i<W.length;i++) W[i]=kaiming(inF);
      return {W, b};
    },
    forward(x, shape, p, w) {
      const B = rowsOf(shape);   // (B,S,D) is row-major (B*S, D), so one loop covers both
      const inF = parseInt(p.in_features), outF = parseInt(p.out_features);
      // y = x @ W.T + b
      const out2 = new Float32Array(B * outF);
      for (let i=0;i<B;i++)
        for (let j=0;j<outF;j++) {
          let acc = w.b[j];
          for (let k=0;k<inF;k++) acc += x[i*inF+k] * w.W[j*inF+k];
          out2[i*outF+j] = acc;
        }
      const outShape = [...shape]; outShape[outShape.length-1] = outF;
      return { data: out2, shape: outShape };
    },
    backward(dOut, xIn, inShape, p, w) {
      const B = rowsOf(inShape);
      const inF = parseInt(p.in_features), outF = parseInt(p.out_features);
      // dX = dOut @ W  (dOut:[B,outF] @ W:[outF,inF])
      const dX = new Float32Array(B * inF);
      for (let i=0;i<B;i++)
        for (let k=0;k<inF;k++) {
          let acc=0;
          for (let j=0;j<outF;j++) acc += dOut[i*outF+j] * w.W[j*inF+k];
          dX[i*inF+k] = acc;
        }
      // dW = dOut^T @ xIn  ([outF,B] @ [B,inF]) -> [outF,inF]
      const dW = new Float32Array(outF * inF);
      for (let j=0;j<outF;j++)
        for (let k=0;k<inF;k++) {
          let acc=0;
          for (let i=0;i<B;i++) acc += dOut[i*outF+j] * xIn[i*inF+k];
          dW[j*inF+k] = acc;
        }
      const db = new Float32Array(outF);
      for (let i=0;i<B;i++) for (let j=0;j<outF;j++) db[j] += dOut[i*outF+j];
      return { dX, dW, db };
    },
    equation(p) { return {
      forward:`y = x·Wᵀ + b`,
      dims:`x:[B,${p.in_features}]  W:[${p.out_features},${p.in_features}]  b:[${p.out_features}]`,
      backward:`∂L/∂x = δ·W     shape: [B,${p.in_features}]\n∂L/∂W = δᵀ·x   shape: [${p.out_features},${p.in_features}]\n∂L/∂b = Σᵢ δᵢ  shape: [${p.out_features}]`,
      note:`W init: Kaiming normal  σ=√(2/${p.in_features})=${(Math.sqrt(2/p.in_features)).toFixed(4)}`
    };},
    pytorch(p) { return `<span class="ct">nn</span>.<span class="cf">Linear</span>(<span class="cn">${p.in_features}</span>, <span class="cn">${p.out_features}</span>)\n<span class="cc"># weight: [${p.out_features}, ${p.in_features}]  bias: [${p.out_features}]</span>\n<span class="cc"># forward: x @ weight.T + bias</span>`; }
  },

  ReLU: {
    group:'Activation', color:'#22d3a0',
    defaultParams:{},
    desc:'max(0, x)',
    makeWeights(){return {};},
    forward(x, shape) {
      const out = new Float32Array(x.length);
      for (let i=0;i<x.length;i++) out[i] = x[i]>0?x[i]:0;
      return {data:out, shape:[...shape]};
    },
    backward(dOut, xIn) {
      const dX = new Float32Array(dOut.length);
      for (let i=0;i<dOut.length;i++) dX[i] = xIn[i]>0?dOut[i]:0;
      return {dX};
    },
    equation(){ return {
      forward:`y = max(0, x)`,
      dims:`element-wise: shape unchanged`,
      backward:`∂L/∂x = δ · 𝟏[x > 0]`,
      note:`Dead neuron: once x≤0, gradient is 0 forever through that unit`
    };},
    pytorch(){ return `<span class="ct">nn</span>.<span class="cf">ReLU</span>()\n<span class="cc"># equivalent: F.relu(x)</span>\n<span class="cc"># inplace variant: nn.ReLU(inplace=True)</span>`; }
  },

  LeakyReLU: {
    group:'Activation', color:'#34d399',
    defaultParams:{ negative_slope:0.01 },
    desc:'x if x>0 else α·x',
    makeWeights(){return {};},
    forward(x, shape, p) {
      const a = parseFloat(p.negative_slope);
      const out = new Float32Array(x.length);
      for (let i=0;i<x.length;i++) out[i] = x[i]>0?x[i]:a*x[i];
      return {data:out, shape:[...shape]};
    },
    backward(dOut, xIn, inShape, p) {
      const a = parseFloat(p.negative_slope);
      const dX = new Float32Array(dOut.length);
      for (let i=0;i<dOut.length;i++) dX[i] = xIn[i]>0?dOut[i]:a*dOut[i];
      return {dX};
    },
    equation(p){ return {
      forward:`y = x       if x > 0\n    ${p.negative_slope}·x  if x ≤ 0`,
      dims:`element-wise: shape unchanged`,
      backward:`∂L/∂x = δ        if x > 0\n         ${p.negative_slope}·δ   if x ≤ 0`,
      note:`Fixes dying ReLU: negative inputs still get small gradient ${p.negative_slope}`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">LeakyReLU</span>(negative_slope=<span class="cn">${p.negative_slope}</span>)`; }
  },

  Sigmoid: {
    group:'Activation', color:'#38bdf8',
    defaultParams:{},
    desc:'1/(1+e^-x)',
    makeWeights(){return {};},
    forward(x, shape) {
      const out = new Float32Array(x.length);
      for (let i=0;i<x.length;i++) out[i] = 1/(1+Math.exp(-x[i]));
      return {data:out, shape:[...shape]};
    },
    backward(dOut, xIn) {
      const dX = new Float32Array(dOut.length);
      for (let i=0;i<dOut.length;i++) {
        const s = 1/(1+Math.exp(-xIn[i]));
        dX[i] = dOut[i]*s*(1-s);
      }
      return {dX};
    },
    equation(){ return {
      forward:`σ(x) = 1 / (1 + e⁻ˣ)`,
      dims:`element-wise, output ∈ (0, 1)`,
      backward:`∂L/∂x = δ · σ(x)·(1−σ(x))`,
      note:`Max gradient = 0.25 (at x=0). Saturates near 0/1 → vanishing gradients`
    };},
    pytorch(){ return `<span class="ct">nn</span>.<span class="cf">Sigmoid</span>()\n<span class="cc"># or: torch.sigmoid(x)</span>`; }
  },

  Tanh: {
    group:'Activation', color:'#a78bfa',
    defaultParams:{},
    desc:'(e^x - e^-x)/(e^x + e^-x)',
    makeWeights(){return {};},
    forward(x, shape) {
      const out = new Float32Array(x.length);
      for (let i=0;i<x.length;i++) out[i]=Math.tanh(x[i]);
      return {data:out, shape:[...shape]};
    },
    backward(dOut, xIn) {
      const dX = new Float32Array(dOut.length);
      for (let i=0;i<dOut.length;i++) { const t=Math.tanh(xIn[i]); dX[i]=dOut[i]*(1-t*t); }
      return {dX};
    },
    equation(){ return {
      forward:`tanh(x) = (eˣ − e⁻ˣ) / (eˣ + e⁻ˣ)`,
      dims:`element-wise, output ∈ (−1, 1)`,
      backward:`∂L/∂x = δ · (1 − tanh²(x))`,
      note:`Zero-centered (unlike sigmoid). Max gradient = 1 (at x=0). Still saturates.`
    };},
    pytorch(){ return `<span class="ct">nn</span>.<span class="cf">Tanh</span>()\n<span class="cc"># or: torch.tanh(x)</span>`; }
  },

  Softmax: {
    group:'Activation', color:'#fb923c',
    defaultParams:{ dim:1 },
    desc:'eˣⁱ / Σeˣʲ along dim',
    makeWeights(){return {};},
    forward(x, shape, p) {
      const C = shape[shape.length-1], B = rowsOf(shape);
      const out = softmaxRows(x, B, C);
      return {data:out, shape:[...shape]};
    },
    backward(dOut, xIn, inShape, p, w, fwdOut) {
      const C = inShape[inShape.length-1], B = rowsOf(inShape);
      const dX = new Float32Array(dOut.length);
      for (let i=0;i<B;i++) {
        let dot=0;
        for (let j=0;j<C;j++) dot += fwdOut[i*C+j]*dOut[i*C+j];
        for (let j=0;j<C;j++) dX[i*C+j] = fwdOut[i*C+j]*(dOut[i*C+j]-dot);
      }
      return {dX};
    },
    equation(){ return {
      forward:`sᵢ = exp(xᵢ) / Σⱼ exp(xⱼ)`,
      dims:`operates row-wise on the last dim`,
      backward:`∂L/∂xᵢ = sᵢ·(δᵢ − Σⱼ sⱼδⱼ)   (Jacobian contracted with δ)`,
      note:`⚠ Don't use before nn.CrossEntropyLoss: it includes softmax internally`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">Softmax</span>(dim=<span class="cn">${p.dim}</span>)\n<span class="cc"># or: F.softmax(x, dim=${p.dim})</span>`; }
  },

  LayerNorm: {
    group:'Normalization', color:'#f472b6',
    defaultParams:{ normalized_shape:8, eps:'1e-5' },
    desc:'Normalize each token over its own features',
    makeWeights(p) {
      const D = parseInt(p.normalized_shape);
      return { gamma:new Float32Array(D).fill(1), beta:new Float32Array(D).fill(0) };
    },
    forward(x, shape, p, w) {
      const D = shape[shape.length-1], eps = parseFloat(p.eps);
      const r = layerNormFwd(x, rowsOf(shape), D, w.gamma, w.beta, eps);
      w._mu = r.mu; w._inv = r.inv;
      return {data:r.out, shape:[...shape]};
    },
    backward(dOut, xIn, inShape, p, w) {
      const D = inShape[inShape.length-1];
      const r = layerNormBwd(dOut, xIn, rowsOf(inShape), D, w.gamma, w._mu, w._inv);
      return {dX:r.dX, dW:r.dGamma, db:r.dBeta};
    },
    equation(p){ return {
      forward:`ŷ = γ · (x − μ) / √(σ²+ε) + β`,
      dims:`μ, σ² over the LAST dim (per token)  γ,β∈[${p.normalized_shape}]`,
      backward:`∂L/∂γ = Σ δ·x̂,  ∂L/∂β = Σ δ\n∂L/∂x = (1/σ)·(δγ − mean(δγ) − x̂·mean(δγ·x̂))`,
      note:`Unlike BatchNorm, this uses no batch statistics: each token normalizes itself, so batch size never changes the result. That is why transformers use it.`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">LayerNorm</span>(<span class="cn">${p.normalized_shape}</span>)\n<span class="cc"># γ (weight): ones, β (bias): zeros</span>\n<span class="cc"># eps=${p.eps}</span>\n<span class="cc"># normalizes over the last dim, per token</span>`; }
  },

  ScaledDotProductAttention: {
    group:'Attention', color:'#38bdf8',
    defaultParams:{ embed_dim:16, num_heads:4, causal:false },
    desc:'softmax(QKᵀ/√dₕ)·V: tokens look at each other',
    makeWeights(p) {
      const D = parseInt(p.embed_dim);
      const mk = () => { const a = new Float32Array(D*D); for (let i=0;i<a.length;i++) a[i]=kaiming(D); return a; };
      return { Wq:mk(), Wk:mk(), Wv:mk(), Wo:mk() };
    },
    forward(x, shape, p, w) {
      if (shape.length !== 3)
        throw new Error(`attention needs a 3-D [B,S,D] tensor, got [${shape.join('×')}]. Put an Embedding or Patchify in front.`);
      const D = parseInt(p.embed_dim), H = parseInt(p.num_heads);
      const err = attnDimError(D, H); if (err) throw new Error(err);
      if (shape[2] !== D)
        throw new Error(`attention embed_dim is ${D} but the incoming tensor's last dim is ${shape[2]}; they must match`);
      const B = shape[0], S = shape[1], dh = D/H;
      const proj = (M) => {
        const o = new Float32Array(B*S*D);
        for (let r = 0; r < B*S; r++)
          for (let j = 0; j < D; j++) {
            let acc = 0;
            for (let c = 0; c < D; c++) acc += x[r*D+c] * M[j*D+c];
            o[r*D+j] = acc;
          }
        return o;
      };
      const q = proj(w.Wq), k = proj(w.Wk), v = proj(w.Wv);
      const r = sdpaForward(q, k, v, B, H, S, dh, p.causal===true||p.causal==='true');
      const out = new Float32Array(B*S*D);
      for (let rw = 0; rw < B*S; rw++)
        for (let j = 0; j < D; j++) {
          let acc = 0;
          for (let c = 0; c < D; c++) acc += r.out[rw*D+c] * w.Wo[j*D+c];
          out[rw*D+j] = acc;
        }
      w._q=q; w._k=k; w._v=v; w._attn=r.attn; w._ctx=r.out;   // cached for the compute trace
      return {data:out, shape:[B,S,D]};
    },
    backward(dOut, xIn, inShape, p, w) {
      const D = parseInt(p.embed_dim), H = parseInt(p.num_heads);
      const B = inShape[0], S = inShape[1], dh = D/H, N = B*S;
      // through Wo
      const dCtx = new Float32Array(N*D), dWo = new Float32Array(D*D);
      for (let r = 0; r < N; r++)
        for (let j = 0; j < D; j++) {
          const g = dOut[r*D+j];
          for (let c = 0; c < D; c++) { dCtx[r*D+c] += g*w.Wo[j*D+c]; dWo[j*D+c] += g*w._ctx[r*D+c]; }
        }
      const bw = sdpaBackward(dCtx, w._q, w._k, w._v, w._attn, B, H, S, dh, p.causal===true||p.causal==='true');
      // through Wq/Wk/Wv back to x
      const dX = new Float32Array(N*D);
      const dWq = new Float32Array(D*D), dWk = new Float32Array(D*D), dWv = new Float32Array(D*D);
      const acc = (dProj, M, dM) => {
        for (let r = 0; r < N; r++)
          for (let j = 0; j < D; j++) {
            const g = dProj[r*D+j];
            for (let c = 0; c < D; c++) { dX[r*D+c] += g*M[j*D+c]; dM[j*D+c] += g*xIn[r*D+c]; }
          }
      };
      acc(bw.dq, w.Wq, dWq); acc(bw.dk, w.Wk, dWk); acc(bw.dv, w.Wv, dWv);
      w._dWq=dWq; w._dWk=dWk; w._dWv=dWv;
      return {dX, dW:dWq, db:null};
    },
    equation(p){
      const D=parseInt(p.embed_dim), H=parseInt(p.num_heads), dh=H?D/H:D;
      return {
        forward:`Q,K,V = x·Wqᵀ, x·Wkᵀ, x·Wvᵀ\nA = softmax(Q·Kᵀ / √${dh})\ny = (A·V)·Woᵀ`,
        dims:`x:[B,S,${D}]  ${H} head${H>1?'s':''} of ${dh} dims  A:[B,${H},S,S]`,
        backward:`∂L/∂A = δ·Vᵀ,  ∂L/∂V = Aᵀ·δ\n∂L/∂scores = A ⊙ (∂L/∂A − Σⱼ A·∂L/∂A)   (softmax Jacobian)`,
        note:`The scale is √dₕ = √${dh}, the PER-HEAD width, not √${D}. Without it the dot products grow with dimension, the softmax saturates, and gradients vanish.`
      };
    },
    pytorch(p){ return `<span class="cc"># no single nn. layer: attention returns a tuple,</span>\n<span class="cc"># so it cannot sit inside nn.Sequential</span>\n<span class="cf">F</span>.<span class="cf">scaled_dot_product_attention</span>(q, k, v)\n<span class="cc"># q,k,v reshaped to [B, ${p.num_heads}, S, ${parseInt(p.embed_dim)/parseInt(p.num_heads)}]</span>\n<span class="cc"># equivalent: nn.MultiheadAttention(${p.embed_dim}, ${p.num_heads}, batch_first=True)</span>`; }
  },

  Embedding: {
    group:'Attention', color:'#a78bfa',
    defaultParams:{ num_embeddings:64, embedding_dim:16 },
    desc:'token ID → learned vector (a lookup table)',
    makeWeights(p) {
      const N=parseInt(p.num_embeddings), D=parseInt(p.embedding_dim);
      const W=new Float32Array(N*D);
      for (let i=0;i<W.length;i++) W[i]=kaiming(D);
      return {W};
    },
    forward(x, shape, p, w) {
      const N=parseInt(p.num_embeddings), D=parseInt(p.embedding_dim);
      const B=shape[0], S=shape.length>1?shape[1]:1;
      const out=new Float32Array(B*S*D);
      for (let i=0;i<B*S;i++) {
        const id=Math.round(x[i]);
        if (id<0||id>=N) throw new Error(`token id ${id} is outside the vocab of ${N}; ids must be 0..${N-1}`);
        for (let d=0;d<D;d++) out[i*D+d]=w.W[id*D+d];
      }
      w._ids=Array.from({length:B*S},(_,i)=>Math.round(x[i]));
      return {data:out, shape:[B,S,D]};
    },
    // No gradient flows to an integer index, so dX is null. dW is a scatter-add:
    // a token used twice accumulates both positions' gradients into its row.
    backward(dOut, xIn, inShape, p, w) {
      const N=parseInt(p.num_embeddings), D=parseInt(p.embedding_dim);
      const dW=new Float32Array(N*D);
      for (let i=0;i<w._ids.length;i++) {
        const id=w._ids[i];
        for (let d=0;d<D;d++) dW[id*D+d]+=dOut[i*D+d];
      }
      return {dX:null, dW};
    },
    equation(p){ return {
      forward:`y[b,s] = W[ x[b,s] ]   (row lookup)`,
      dims:`x:[B,S] of ints  W:[${p.num_embeddings},${p.embedding_dim}]  y:[B,S,${p.embedding_dim}]`,
      backward:`∂L/∂W[id] = Σ δ over every position that used id\n∂L/∂x = none: you cannot differentiate through an integer index`,
      note:`This is the only layer with no input gradient, so backprop stops here. A token appearing twice gets both gradients summed into its row.`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">Embedding</span>(<span class="cn">${p.num_embeddings}</span>, <span class="cn">${p.embedding_dim}</span>)\n<span class="cc"># weight: [${p.num_embeddings}, ${p.embedding_dim}]</span>\n<span class="cc"># input must be dtype=torch.long</span>`; }
  },

  PositionalEncoding: {
    group:'Attention', color:'#818cf8',
    defaultParams:{ max_len:64, embed_dim:16 },
    desc:'add a fixed position signal so order matters',
    makeWeights(){ return {}; },
    forward(x, shape, p, w) {
      if (shape.length !== 3)
        throw new Error(`PositionalEncoding needs a 3-D [B,S,D] tensor, got [${shape.join('×')}]`);
      const B=shape[0], S=shape[1], D=shape[2];
      const t=sinusoidTable(S, D);
      const out=new Float32Array(x.length);
      for (let b=0;b<B;b++) for (let s=0;s<S;s++) for (let d=0;d<D;d++)
        out[(b*S+s)*D+d] = x[(b*S+s)*D+d] + t[s*D+d];
      w._table=t;
      return {data:out, shape:[...shape]};
    },
    backward(dOut) { return {dX:new Float32Array(dOut)}; },
    equation(p){ return {
      forward:`y[pos,2i]   = x + sin(pos / 10000^(2i/D))\ny[pos,2i+1] = x + cos(pos / 10000^(2i/D))`,
      dims:`shape unchanged; the table is [S, D] and has no learnable weights`,
      backward:`∂L/∂x = δ   (adding a constant passes gradient straight through)`,
      note:`Attention alone is order-blind: shuffle the tokens and you get the same answer shuffled. This is what breaks that symmetry.`
    };},
    pytorch(){ return `<span class="cc"># no built-in nn. layer; standard implementation:</span>\n<span class="cf">x</span> = x + self.pe[:, :x.size(<span class="cn">1</span>)]\n<span class="cc"># pe registered as a buffer, not a parameter</span>`; }
  },

  Patchify: {
    group:'Attention', color:'#2dd4bf',
    defaultParams:{ patch_size:4 },
    desc:'cut an image into patches → a sequence of tokens',
    makeWeights(){ return {}; },
    forward(x, shape, p, w) {
      if (shape.length !== 4)
        throw new Error(`Patchify needs a 4-D [N,C,H,W] image tensor, got [${shape.join('×')}]`);
      const [N,C,H,W2]=shape, P=parseInt(p.patch_size);
      if (H%P || W2%P)
        throw new Error(`patch_size ${P} does not divide the image ${H}×${W2}. Pick a size that divides both, or resize the input.`);
      const S=(H/P)*(W2/P), D=C*P*P, idx=patchIndex(C,H,W2,P);
      const out=new Float32Array(N*S*D), img=C*H*W2;
      for (let n=0;n<N;n++) for (let i=0;i<S*D;i++) out[n*S*D+i]=x[n*img+idx[i]];
      w._idx=idx; w._img=img;
      return {data:out, shape:[N,S,D]};
    },
    backward(dOut, xIn, inShape, p, w) {
      const dX=new Float32Array(xIn.length), n0=inShape[0], len=w._idx.length;
      for (let n=0;n<n0;n++) for (let i=0;i<len;i++) dX[n*w._img+w._idx[i]] += dOut[n*len+i];
      return {dX};
    },
    equation(p){ return {
      forward:`[N,C,H,W] → [N, (H/${p.patch_size})·(W/${p.patch_size}), C·${p.patch_size}²]`,
      dims:`each ${p.patch_size}×${p.patch_size} patch flattens into one token vector`,
      backward:`∂L/∂x = scatter δ back to the pixels each patch came from`,
      note:`No learnable weights: this is pure reshaping. It is what lets the SAME attention layer read an image and a sentence.`
    };},
    pytorch(p){ return `<span class="cc"># no built-in nn. layer; standard ViT patching:</span>\n<span class="cf">x</span> = x.unfold(<span class="cn">2</span>, <span class="cn">${p.patch_size}</span>, <span class="cn">${p.patch_size}</span>).unfold(<span class="cn">3</span>, <span class="cn">${p.patch_size}</span>, <span class="cn">${p.patch_size}</span>)\n<span class="cf">x</span> = x.permute(<span class="cn">0</span>,<span class="cn">2</span>,<span class="cn">3</span>,<span class="cn">1</span>,<span class="cn">4</span>,<span class="cn">5</span>).flatten(<span class="cn">1</span>,<span class="cn">2</span>).flatten(<span class="cn">2</span>)`; }
  },

  Flatten: {
    group:'Core', color:'#94a3b8',
    defaultParams:{},
    desc:'[B,...] → [B, N]',
    makeWeights(){return {};},
    forward(x, shape) {
      const B=shape[0], N=x.length/B;
      return {data:new Float32Array(x), shape:[B,N]};
    },
    backward(dOut, xIn, inShape) {
      return {dX:new Float32Array(dOut)};
    },
    equation(){ return {
      forward:`y = x.flatten(start_dim=1)`,
      dims:`[B, C, H, W] → [B, C·H·W]`,
      backward:`∂L/∂x = ∂L/∂y  (reshape back; trivial)`,
      note:`No learnable parameters. Gradient just flows through unchanged.`
    };},
    pytorch(){ return `<span class="ct">nn</span>.<span class="cf">Flatten</span>()\n<span class="cc"># or: x.flatten(1)</span>\n<span class="cc"># or: x.view(x.size(0), -1)</span>`; }
  },

  // Residual / skip merge. Adds (element-wise) the tensor from `skip` layers
  // back onto the current tensor — the ResNet shortcut. runForward injects the
  // skip-source tensor into w._skip before calling forward(); the backward loop
  // routes the gradient to BOTH paths (see runForward).
  Add: {
    group:'Merge', color:'#f59e0b',
    defaultParams:{ skip:2 },
    desc:'residual: y = x + x₋ₖ (skip connection)',
    makeWeights(){ return {}; },
    forward(x, shape, p, w) {
      if (!w._skip) return { data:new Float32Array(x), shape:[...shape] }; // no valid source → identity
      if (w._skip.length !== x.length)
        throw new Error(`residual shape mismatch: shortcut [${(w._skipShape||[]).join('×')}] vs input [${shape.join('×')}]; they must match to add`);
      const out=new Float32Array(x.length);
      for (let i=0;i<x.length;i++) out[i]=x[i]+w._skip[i];
      return { data:out, shape:[...shape] };
    },
    // Identity on the main path; the skip path's gradient is injected upstream
    // by runForward, so here ∂L/∂x is simply δ passed through.
    backward(dOut) { return { dX:new Float32Array(dOut) }; },
    equation(p){ return {
      forward:`y = x + x₋${p.skip}   (add the tensor from ${p.skip} layers back)`,
      dims:`element-wise: both tensors must share the same shape`,
      backward:`∂L/∂x = δ   and   ∂L/∂x₋${p.skip} = δ\n(gradient flows un-attenuated down BOTH paths, which is why residual nets train when very deep)`,
      note:`No learnable parameters. The shortcut gives gradients a direct route back, sidestepping vanishing gradients.`
    };},
    pytorch(p){ return `<span class="cc"># residual / skip connection (not a Sequential layer):</span>\n<span class="cf">out</span> = x + identity  <span class="cc"># x from ${p.skip} layer(s) back</span>\n<span class="cc"># see "Export PyTorch" for the full forward()</span>`; },
    paramDocs:{
      skip:{
        what:'How many layers back the shortcut taps. skip=k adds the tensor that was flowing k layers before this merge onto the current tensor.',
        increase:'k↑ → the shortcut spans more layers (a longer residual block). The tapped tensor must still match this point\'s shape.',
        decrease:'k↓ → a shorter skip. skip=1 just adds the immediately-preceding tensor.',
        formula:'y = x + activation[idx − k]',
        range:'2–4 for a typical ResNet basic block (conv→bn→relu→conv wrapped by the shortcut)'
      }
    },
    narrative(p, s, ctx){
      const sh=(s.shapeAfter||[]).join('×');
      return `This is a residual merge: it adds the tensor from ${p.skip} layer(s) back onto the current one, element-wise, leaving the shape [${sh}] unchanged. The branch in between learns a *residual* (only the correction the block needs to make), while the shortcut carries the original signal forward untouched. In backprop the gradient splits and flows full-strength down both paths, which is exactly what lets very deep networks (ResNets) keep training instead of vanishing.`;
    }
  },

  BatchNorm1d: {
    group:'Normalization', color:'#f472b6',
    defaultParams:{ num_features:4, eps:'1e-5', momentum:0.1 },
    desc:'Normalize over batch, scale+shift',
    makeWeights(p) {
      return { gamma: new Float32Array(p.num_features).fill(1), beta: new Float32Array(p.num_features).fill(0) };
    },
    forward(x, shape, p, w) {
      const [B,C] = shape;
      const eps = parseFloat(p.eps);
      const out = new Float32Array(x.length);
      const mu = new Float32Array(C), sig2 = new Float32Array(C);
      for (let j=0;j<C;j++) {
        for (let i=0;i<B;i++) mu[j]+=x[i*C+j];
        mu[j]/=B;
        for (let i=0;i<B;i++) sig2[j]+=(x[i*C+j]-mu[j])**2;
        sig2[j]/=B;
      }
      for (let i=0;i<B;i++)
        for (let j=0;j<C;j++)
          out[i*C+j] = w.gamma[j]*(x[i*C+j]-mu[j])/Math.sqrt(sig2[j]+eps) + w.beta[j];
      w._mu=mu; w._sig2=sig2;
      return {data:out, shape:[...shape]};
    },
    backward(dOut, xIn, inShape, p, w) {
      const [B,C]=inShape, eps=parseFloat(p.eps);
      const dX=new Float32Array(xIn.length);
      const dGamma=new Float32Array(C), dBeta=new Float32Array(C);
      for (let j=0;j<C;j++) {
        const std=Math.sqrt(w._sig2[j]+eps);
        let dvar=0, dmean=0;
        for (let i=0;i<B;i++) {
          const xhat=(xIn[i*C+j]-w._mu[j])/std;
          dGamma[j]+=dOut[i*C+j]*xhat;   // ∂L/∂γ = Σ δ·x̂
          dBeta[j]+=dOut[i*C+j];         // ∂L/∂β = Σ δ
          dvar+=dOut[i*C+j]*w.gamma[j]*xhat*(-0.5)/(w._sig2[j]+eps);
          dmean+=dOut[i*C+j]*w.gamma[j]*(-1/std);
        }
        for (let i=0;i<B;i++) {
          dX[i*C+j] = dOut[i*C+j]*w.gamma[j]/std
            + dvar*2*(xIn[i*C+j]-w._mu[j])/B
            + dmean/B;
        }
      }
      return {dX, dW:dGamma, db:dBeta};
    },
    equation(p){ return {
      forward:`ŷ = γ · (x − μ) / √(σ²+ε) + β`,
      dims:`μ, σ² over batch axis  γ,β∈[${p.num_features}]`,
      backward:`Full derivation: Ioffe & Szegedy 2015\n∂L/∂γ = Σᵢ δᵢ·x̂ᵢ,  ∂L/∂β = Σᵢ δᵢ`,
      note:`Training: uses batch stats. Eval: uses running stats (EMA with m=${p.momentum})`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">BatchNorm1d</span>(<span class="cn">${p.num_features}</span>)\n<span class="cc"># γ (weight): ones, β (bias): zeros</span>\n<span class="cc"># eps=${p.eps}, momentum=${p.momentum}</span>\n<span class="cc"># running_mean, running_var tracked automatically</span>`; }
  },

  InstanceNorm2d: {
    group:'Normalization', color:'#ec4899',
    defaultParams:{ num_features:2, eps:'1e-5' },
    desc:'Normalize each sample per-channel over H×W',
    makeWeights(p) {
      return { gamma: new Float32Array(p.num_features).fill(1), beta: new Float32Array(p.num_features).fill(0) };
    },
    forward(x, shape, p, w) {
      if (shape.length<4) return {data:x.slice(), shape:[...shape]};
      const [B,C,H,W2]=shape, eps=parseFloat(p.eps), HW=H*W2;
      const out=new Float32Array(x.length);
      const mu=new Float32Array(B*C), sig2=new Float32Array(B*C);
      for (let b=0;b<B;b++)
        for (let c=0;c<C;c++) {
          const base=(b*C+c)*HW;
          let m=0; for (let k=0;k<HW;k++) m+=x[base+k]; m/=HW;
          let v=0; for (let k=0;k<HW;k++) v+=(x[base+k]-m)**2; v/=HW;
          mu[b*C+c]=m; sig2[b*C+c]=v;
          const inv=1/Math.sqrt(v+eps), g=w.gamma[c], be=w.beta[c];
          for (let k=0;k<HW;k++) out[base+k]=g*(x[base+k]-m)*inv+be;
        }
      w._mu=mu; w._sig2=sig2;
      return {data:out, shape:[...shape]};
    },
    backward(dOut, xIn, inShape, p, w) {
      if (inShape.length<4) return {dX:dOut.slice()};
      const [B,C,H,W2]=inShape, eps=parseFloat(p.eps), HW=H*W2;
      const dX=new Float32Array(xIn.length);
      const dGamma=new Float32Array(C), dBeta=new Float32Array(C);
      for (let b=0;b<B;b++)
        for (let c=0;c<C;c++) {
          const base=(b*C+c)*HW, std=Math.sqrt(w._sig2[b*C+c]+eps), m=w._mu[b*C+c];
          let dvar=0, dmean=0;
          for (let k=0;k<HW;k++) {
            const xhat=(xIn[base+k]-m)/std;
            dGamma[c]+=dOut[base+k]*xhat;   // ∂L/∂γ summed over samples & space
            dBeta[c]+=dOut[base+k];
            dvar+=dOut[base+k]*w.gamma[c]*xhat*(-0.5)/(w._sig2[b*C+c]+eps);
            dmean+=dOut[base+k]*w.gamma[c]*(-1/std);
          }
          for (let k=0;k<HW;k++)
            dX[base+k]=dOut[base+k]*w.gamma[c]/std + dvar*2*(xIn[base+k]-m)/HW + dmean/HW;
        }
      return {dX, dW:dGamma, db:dBeta};
    },
    equation(p){ return {
      forward:`ŷ = γ · (x − μ_bc) / √(σ²_bc+ε) + β`,
      dims:`μ, σ² per sample & channel over H×W  γ,β∈[${p.num_features}]`,
      backward:`∂L/∂γ = Σ_{h,w} δ·x̂,  ∂L/∂β = Σ_{h,w} δ   (per channel)`,
      note:`No batch statistics: each sample normalized independently, identical at train & eval`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">InstanceNorm2d</span>(<span class="cn">${p.num_features}</span>, affine=<span class="cn">True</span>)\n<span class="cc"># γ (weight): ones, β (bias): zeros</span>\n<span class="cc"># eps=${p.eps}</span>\n<span class="cc"># normalizes each sample per-channel over spatial dims (H×W)</span>`; }
  },

  Dropout: {
    group:'Regularization', color:'#64748b',
    defaultParams:{ p:0.5 },
    desc:'Randomly zero neurons (training only)',
    makeWeights(){return {mask:null};},
    forward(x, shape, p, w) {
      const prob=parseFloat(p.p), scale=1/(1-prob);
      const mask=new Float32Array(x.length);
      for (let i=0;i<x.length;i++) mask[i]=lcg()>prob?scale:0;
      const out=new Float32Array(x.length);
      for (let i=0;i<x.length;i++) out[i]=x[i]*mask[i];
      w.mask=mask;
      return {data:out, shape:[...shape]};
    },
    backward(dOut, xIn, inShape, p, w) {
      const dX=new Float32Array(dOut.length);
      for (let i=0;i<dOut.length;i++) dX[i]=dOut[i]*(w.mask?w.mask[i]:1);
      return {dX};
    },
    equation(p){ return {
      forward:`y = x ⊙ mask / (1−p),   mask ~ Bernoulli(1−${p.p})`,
      dims:`element-wise: shape unchanged`,
      backward:`∂L/∂x = ∂L/∂y ⊙ mask / (1−${p.p})`,
      note:`p=${p.p} probability of zeroing. Scale by 1/(1-p) keeps expected value = x`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">Dropout</span>(p=<span class="cn">${p.p}</span>)\n<span class="cc"># model.eval() → identity (no drop)</span>\n<span class="cc"># model.train() → drops with prob ${p.p}</span>`; }
  },

  Conv2d: {
    group:'Conv', color:'#f59e0b',
    defaultParams:{ in_channels:1, out_channels:2, kernel_size:3, stride:1, padding:0 },
    desc:'Sliding kernel cross-correlation',
    makeWeights(p) {
      const {in_channels:Ci, out_channels:Co, kernel_size:K} = p;
      const k=parseInt(K), ci=parseInt(Ci), co=parseInt(Co);
      const W=new Float32Array(co*ci*k*k), b=new Float32Array(co);
      const fanIn=ci*k*k;
      for (let i=0;i<W.length;i++) W[i]=kaiming(fanIn);
      return {W, b};
    },
    forward(x, shape, p, w) {
      if (shape.length<4) return {data:x.slice(), shape};
      const [B,Ci,H,W2]=shape;
      const Co=parseInt(p.out_channels), K=parseInt(p.kernel_size);
      const S=parseInt(p.stride), P=parseInt(p.padding);
      const ci=parseInt(p.in_channels);
      const Ho=Math.floor((H+2*P-K)/S)+1, Wo=Math.floor((W2+2*P-K)/S)+1;
      const out=new Float32Array(B*Co*Ho*Wo);
      for (let b=0;b<B;b++)
        for (let co=0;co<Co;co++)
          for (let oh=0;oh<Ho;oh++)
            for (let ow=0;ow<Wo;ow++) {
              let acc=w.b[co];
              for (let ci2=0;ci2<ci;ci2++)
                for (let kh=0;kh<K;kh++)
                  for (let kw=0;kw<K;kw++) {
                    const ih=oh*S+kh-P, iw=ow*S+kw-P;
                    if (ih>=0&&ih<H&&iw>=0&&iw<W2) {
                      acc+=x[((b*ci+ci2)*H+ih)*W2+iw] * w.W[((co*ci+ci2)*K+kh)*K+kw];
                    }
                  }
              out[((b*Co+co)*Ho+oh)*Wo+ow]=acc;
            }
      return {data:out, shape:[B,Co,Ho,Wo]};
    },
    backward(dOut, xIn, inShape, p, w) {
      // Full conv backward: dX via transposed conv, plus weight/bias gradients.
      const [B,Ci,H,W2]=inShape;
      const dX=new Float32Array(xIn.length);
      const Co=parseInt(p.out_channels), K=parseInt(p.kernel_size);
      const S=parseInt(p.stride), P=parseInt(p.padding);
      const ci=parseInt(p.in_channels);
      const Ho=Math.floor((H+2*P-K)/S)+1, Wo=Math.floor((W2+2*P-K)/S)+1;
      const dW=new Float32Array(w.W.length), db=new Float32Array(Co);
      for (let b=0;b<B;b++)
        for (let co=0;co<Co;co++)
          for (let oh=0;oh<Ho;oh++)
            for (let ow=0;ow<Wo;ow++) {
              const g=dOut[((b*Co+co)*Ho+oh)*Wo+ow];
              db[co]+=g;
              for (let ci2=0;ci2<ci;ci2++)
                for (let kh=0;kh<K;kh++)
                  for (let kw=0;kw<K;kw++) {
                    const ih=oh*S+kh-P, iw=ow*S+kw-P;
                    if (ih>=0&&ih<H&&iw>=0&&iw<W2) {
                      const wIdx=((co*ci+ci2)*K+kh)*K+kw;
                      const xIdx=((b*ci+ci2)*H+ih)*W2+iw;
                      dX[xIdx]+=g*w.W[wIdx];
                      dW[wIdx]+=g*xIn[xIdx];   // ∂L/∂W = Σ δ·x (cross-correlation)
                    }
                  }
            }
      return {dX, dW, db};
    },
    equation(p){ const K=p.kernel_size,S=p.stride,Pa=p.padding; return {
      forward:`y[b,co,oh,ow] = Σ_ci Σ_kh Σ_kw  W[co,ci,kh,kw]·x[b,ci,oh·${S}+kh,ow·${S}+kw] + b[co]`,
      dims:`Hout = ⌊(H+2·${Pa}−${K})/${S}⌋+1\nW:[${p.out_channels},${p.in_channels},${K},${K}]  params: ${p.out_channels*p.in_channels*K*K+parseInt(p.out_channels)}`,
      backward:`∂L/∂W[co,ci,kh,kw] = Σ_b Σ_oh Σ_ow δ·x (cross-corr)\n∂L/∂x = full_conv(W_rotated_180°, δ), a transposed conv`,
      note:`PyTorch calls this "Conv2d" but actually computes cross-correlation (no kernel flip)`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">Conv2d</span>(\n    in_channels=<span class="cn">${p.in_channels}</span>, out_channels=<span class="cn">${p.out_channels}</span>,\n    kernel_size=<span class="cn">${p.kernel_size}</span>, stride=<span class="cn">${p.stride}</span>, padding=<span class="cn">${p.padding}</span>\n)\n<span class="cc"># weight: [${p.out_channels}, ${p.in_channels}, ${p.kernel_size}, ${p.kernel_size}]</span>\n<span class="cc"># F.conv2d(x, weight, bias, stride, padding)</span>`; }
  },

  MaxPool2d: {
    group:'Conv', color:'#d97706',
    defaultParams:{ kernel_size:2, stride:2 },
    desc:'Max value in each sliding window',
    makeWeights(){return {argmax:null};},
    forward(x, shape, p, w) {
      if (shape.length<4) return {data:x.slice(),shape};
      const [B,C,H,W2]=shape;
      const K=parseInt(p.kernel_size), S=parseInt(p.stride);
      const Ho=Math.floor((H-K)/S)+1, Wo=Math.floor((W2-K)/S)+1;
      const out=new Float32Array(B*C*Ho*Wo);
      const argmax=new Int32Array(B*C*Ho*Wo);
      for (let b=0;b<B;b++)
        for (let c=0;c<C;c++)
          for (let oh=0;oh<Ho;oh++)
            for (let ow=0;ow<Wo;ow++) {
              let mx=-Infinity, mi=0;
              for (let kh=0;kh<K;kh++) for (let kw=0;kw<K;kw++) {
                const ih=oh*S+kh, iw=ow*S+kw;
                const idx=((b*C+c)*H+ih)*W2+iw;
                if (x[idx]>mx){mx=x[idx];mi=idx;}
              }
              const oi=((b*C+c)*Ho+oh)*Wo+ow;
              out[oi]=mx; argmax[oi]=mi;
            }
      w.argmax=argmax;
      return {data:out, shape:[B,C,Ho,Wo]};
    },
    backward(dOut, xIn, inShape, p, w) {
      const dX=new Float32Array(xIn.length);
      for (let i=0;i<dOut.length;i++) dX[w.argmax[i]]+=dOut[i];
      return {dX};
    },
    equation(p){ return {
      forward:`y[b,c,oh,ow] = max_{kh,kw} x[b,c, oh·${p.stride}+kh, ow·${p.stride}+kw]`,
      dims:`Hout = ⌊(H−${p.kernel_size})/${p.stride}⌋+1`,
      backward:`∂L/∂x[argmax] = δ,   ∂L/∂x[others] = 0\n(sparse: only the winning position gets gradient)`,
      note:`Argmax positions stored in forward pass for backward routing`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">MaxPool2d</span>(kernel_size=<span class="cn">${p.kernel_size}</span>, stride=<span class="cn">${p.stride}</span>)\n<span class="cc"># no learnable params</span>\n<span class="cc"># return_indices=True to see argmax positions</span>`; }
  },

  AvgPool2d: {
    group:'Conv', color:'#b45309',
    defaultParams:{ kernel_size:2, stride:2 },
    desc:'Average value in each sliding window',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      if (shape.length<4) return {data:x.slice(),shape};
      const [B,C,H,W2]=shape;
      const K=parseInt(p.kernel_size), S=parseInt(p.stride);
      const Ho=Math.floor((H-K)/S)+1, Wo=Math.floor((W2-K)/S)+1;
      const out=new Float32Array(B*C*Ho*Wo);
      for (let b=0;b<B;b++)
        for (let c=0;c<C;c++)
          for (let oh=0;oh<Ho;oh++)
            for (let ow=0;ow<Wo;ow++) {
              let acc=0;
              for (let kh=0;kh<K;kh++) for (let kw=0;kw<K;kw++)
                acc+=x[((b*C+c)*H+oh*S+kh)*W2+ow*S+kw];
              out[((b*C+c)*Ho+oh)*Wo+ow]=acc/(K*K);
            }
      return {data:out, shape:[B,C,Ho,Wo]};
    },
    backward(dOut, xIn, inShape, p, w) {
      const [B,C,H,W2]=inShape;
      const K=parseInt(p.kernel_size), S=parseInt(p.stride);
      const Ho=Math.floor((H-K)/S)+1, Wo=Math.floor((W2-K)/S)+1;
      const dX=new Float32Array(xIn.length);
      const n=K*K;
      for (let b=0;b<B;b++)
        for (let c=0;c<C;c++)
          for (let oh=0;oh<Ho;oh++)
            for (let ow=0;ow<Wo;ow++) {
              const g=dOut[((b*C+c)*Ho+oh)*Wo+ow]/n;
              for (let kh=0;kh<K;kh++) for (let kw=0;kw<K;kw++)
                dX[((b*C+c)*H+oh*S+kh)*W2+ow*S+kw]+=g;
            }
      return {dX};
    },
    equation(p){ return {
      forward:`y[b,c,oh,ow] = (1/k²) Σ_{kh,kw} x[b,c,oh·${p.stride}+kh,ow·${p.stride}+kw]`,
      dims:`k=${p.kernel_size}  Hout=⌊(H−${p.kernel_size})/${p.stride}⌋+1`,
      backward:`∂L/∂x = δ / k²  broadcast to all k² positions in each window`,
      note:`Smoother gradients than MaxPool: every input position gets signal`
    };},
    pytorch(p){ return `<span class="ct">nn</span>.<span class="cf">AvgPool2d</span>(kernel_size=<span class="cn">${p.kernel_size}</span>, stride=<span class="cn">${p.stride}</span>)\n<span class="cc"># also: F.avg_pool2d(x, ${p.kernel_size}, stride=${p.stride})</span>`; }
  },

  CrossEntropyLoss: {
    group:'Loss', color:'#ef4444',
    defaultParams:{},
    desc:'CE = −log(p_y) (classification)',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      const [B,C]=shape;
      const sm=softmaxRows(x,B,C);
      let loss=0;
      const targets=new Int32Array(B);
      for (let i=0;i<B;i++){
        let mi;
        if (currentTargets) { mi = currentTargets[i]; }
        else { // use argmax as "true label" for demo (no labels provided)
          let mx=-Infinity; mi=0;
          for (let j=0;j<C;j++) if (x[i*C+j]>mx){mx=x[i*C+j];mi=j;}
        }
        targets[i]=mi;
        loss += -Math.log(sm[i*C+mi]+1e-10);
      }
      loss/=B;
      w._sm=sm; w._targets=targets;
      return {data:new Float32Array([loss]), shape:[1], lossVal:loss};
    },
    backward(dOut, xIn, inShape, p, w) {
      const [B,C]=inShape;
      const dX=new Float32Array(xIn.length);
      for (let i=0;i<B;i++)
        for (let j=0;j<C;j++)
          dX[i*C+j]=(w._sm[i*C+j]-(j===w._targets[i]?1:0))/B;
      return {dX};
    },
    equation(){ return {
      forward:`L = −(1/B)·Σᵢ log(softmax(xᵢ)[yᵢ])`,
      dims:`x:[B,C] logits → scalar`,
      backward:`∂L/∂xⱼ = (sⱼ − 𝟏[j=y]) / B\n(combined softmax + cross-entropy gradient)`,
      note:`⚠ nn.CrossEntropyLoss includes softmax: never add nn.Softmax before it`
    };},
    pytorch(){ return `criterion = <span class="ct">nn</span>.<span class="cf">CrossEntropyLoss</span>()\nloss = criterion(logits, targets)\n<span class="cc"># logits: [B, C] raw, no softmax</span>\n<span class="cc"># targets: [B] integer class indices</span>\n<span class="cc"># ∂L/∂logit = softmax − one_hot(y)</span>`; }
  },

  MSELoss: {
    group:'Loss', color:'#f87171',
    defaultParams:{},
    desc:'(1/N)·Σ(ŷ−y)²  (regression)',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      const tgt=currentTargets;   // element targets, or null → demo y=0
      let loss=0;
      for (let i=0;i<x.length;i++){ const d=x[i]-(tgt?tgt[i]:0); loss+=d*d; }
      loss/=x.length;
      w._tgt=tgt;
      return {data:new Float32Array([loss]),shape:[1],lossVal:loss};
    },
    backward(dOut, xIn, inShape, p, w) {
      const dX=new Float32Array(xIn.length);
      const n=xIn.length, tgt=w._tgt;
      for (let i=0;i<n;i++) dX[i]=2*(xIn[i]-(tgt?tgt[i]:0))/n;
      return {dX};
    },
    equation(){ return {
      forward:`L = (1/N)·Σᵢ (ŷᵢ − yᵢ)²   (demo: y=0)`,
      dims:`element-wise → scalar`,
      backward:`∂L/∂ŷᵢ = 2·(ŷᵢ − yᵢ)/N`,
      note:`reduction="mean" by default in PyTorch (divides by total elements)`
    };},
    pytorch(){ return `criterion = <span class="ct">nn</span>.<span class="cf">MSELoss</span>()\nloss = criterion(pred, target)\n<span class="cc"># pred, target: same shape</span>\n<span class="cc"># ∂L/∂pred = 2*(pred-target)/N</span>`; }
  },

  L1Loss: {
    group:'Loss', color:'#fb923c',
    defaultParams:{},
    desc:'(1/N)·Σ|ŷ−y|  (regression)',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      const tgt=currentTargets;
      let loss=0;
      for (let i=0;i<x.length;i++) loss+=Math.abs(x[i]-(tgt?tgt[i]:0));
      loss/=x.length;
      w._tgt=tgt;
      return {data:new Float32Array([loss]),shape:[1],lossVal:loss};
    },
    backward(dOut, xIn, inShape, p, w) {
      const dX=new Float32Array(xIn.length);
      const n=xIn.length, tgt=w._tgt;
      for (let i=0;i<n;i++){ const d=xIn[i]-(tgt?tgt[i]:0); dX[i]=(d>0?1:d<0?-1:0)/n; }
      return {dX};
    },
    equation(){ return {
      forward:`L = (1/N)·Σᵢ |ŷᵢ − yᵢ|   (demo: y=0)`,
      dims:`element-wise → scalar`,
      backward:`∂L/∂ŷᵢ = sign(ŷᵢ − yᵢ)/N`,
      note:`Penalty grows linearly, so outliers count less than in MSE. Gradient magnitude is constant (just its sign), which can make convergence near the optimum slower.`
    };},
    pytorch(){ return `criterion = <span class="ct">nn</span>.<span class="cf">L1Loss</span>()\nloss = criterion(pred, target)\n<span class="cc"># mean absolute error</span>\n<span class="cc"># ∂L/∂pred = sign(pred-target)/N</span>`; }
  },

  SmoothL1Loss: {
    group:'Loss', color:'#f59e0b',
    defaultParams:{ beta:1.0 },
    desc:'Huber: L2 near 0, L1 in tails',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      const beta=parseFloat(p.beta)||1.0;
      const tgt=currentTargets;
      let loss=0;
      for (let i=0;i<x.length;i++) {
        const d=x[i]-(tgt?tgt[i]:0), a=Math.abs(d);
        loss += a<beta ? 0.5*d*d/beta : a-0.5*beta;
      }
      loss/=x.length;
      w._tgt=tgt;
      return {data:new Float32Array([loss]),shape:[1],lossVal:loss};
    },
    backward(dOut, xIn, inShape, p, w) {
      const beta=parseFloat(p.beta)||1.0;
      const dX=new Float32Array(xIn.length);
      const n=xIn.length, tgt=w._tgt;
      for (let i=0;i<n;i++) {
        const d=xIn[i]-(tgt?tgt[i]:0);
        dX[i] = (Math.abs(d)<beta ? d/beta : (d>0?1:-1)) / n;
      }
      return {dX};
    },
    equation(p){ const b=p.beta; return {
      forward:`L = (1/N)·Σᵢ  0.5·(ŷ−y)²/β   if |ŷ−y| < ${b}\n              |ŷ−y| − 0.5·β  otherwise   (demo: y=0)`,
      dims:`element-wise → scalar`,
      backward:`∂L/∂ŷ = (ŷ−y)/β        if |ŷ−y| < ${b}\n         sign(ŷ−y)      otherwise   (÷N)`,
      note:`The Huber loss: quadratic for small errors (smooth gradients, like MSE) and linear for large ones (robust to outliers, like L1). β sets the crossover.`
    };},
    pytorch(p){ return `criterion = <span class="ct">nn</span>.<span class="cf">SmoothL1Loss</span>(beta=<span class="cn">${p.beta}</span>)\nloss = criterion(pred, target)\n<span class="cc"># a.k.a. Huber loss (used in object detection / RL)</span>`; }
  },

  BCELoss: {
    group:'Loss', color:'#fbbf24',
    defaultParams:{},
    desc:'Binary cross-entropy (needs probs)',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      // input must be probabilities in (0,1); demo target = the model's own
      // hard prediction (1 if p≥0.5 else 0), giving a small but instructive loss.
      const n=x.length, eps=1e-7;
      const t=new Float32Array(n);
      let loss=0;
      for (let i=0;i<n;i++) {
        const pi=Math.min(1-eps,Math.max(eps,x[i]));
        t[i]=currentTargets?currentTargets[i]:(x[i]>=0.5?1:0);
        loss += -(t[i]*Math.log(pi)+(1-t[i])*Math.log(1-pi));
      }
      loss/=n;
      w._t=t;
      return {data:new Float32Array([loss]),shape:[1],lossVal:loss};
    },
    backward(dOut, xIn, inShape, p, w) {
      const n=xIn.length, eps=1e-7;
      const dX=new Float32Array(n);
      for (let i=0;i<n;i++) {
        const pi=Math.min(1-eps,Math.max(eps,xIn[i]));
        dX[i]=(pi-w._t[i])/(pi*(1-pi))/n;
      }
      return {dX};
    },
    equation(){ return {
      forward:`L = −(1/N)·Σᵢ [ yᵢ·log ŷᵢ + (1−yᵢ)·log(1−ŷᵢ) ]`,
      dims:`ŷ:[…] probabilities in (0,1) → scalar`,
      backward:`∂L/∂ŷ = (ŷ − y) / (ŷ·(1−ŷ)) / N`,
      note:`⚠ Input must be probabilities, so put a Sigmoid before this. For raw logits use BCEWithLogitsLoss (numerically safer).`
    };},
    pytorch(){ return `criterion = <span class="ct">nn</span>.<span class="cf">BCELoss</span>()\nloss = criterion(probs, targets)\n<span class="cc"># probs = sigmoid(logits), in (0,1)</span>\n<span class="cc"># targets: float 0.0 / 1.0</span>`; }
  },

  BCEWithLogitsLoss: {
    group:'Loss', color:'#eab308',
    defaultParams:{},
    desc:'Sigmoid + BCE fused (stable)',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      // input = raw logits; demo target = sign of logit (1 if x≥0 else 0).
      // Stable form: L = max(x,0) − x·y + log(1+exp(−|x|))
      const n=x.length;
      const t=new Float32Array(n);
      let loss=0;
      for (let i=0;i<n;i++) {
        t[i]=currentTargets?currentTargets[i]:(x[i]>=0?1:0);
        loss += Math.max(x[i],0) - x[i]*t[i] + Math.log1p(Math.exp(-Math.abs(x[i])));
      }
      loss/=n;
      w._t=t;
      return {data:new Float32Array([loss]),shape:[1],lossVal:loss};
    },
    backward(dOut, xIn, inShape, p, w) {
      const n=xIn.length;
      const dX=new Float32Array(n);
      for (let i=0;i<n;i++) {
        const s=1/(1+Math.exp(-xIn[i]));
        dX[i]=(s-w._t[i])/n;
      }
      return {dX};
    },
    equation(){ return {
      forward:`L = (1/N)·Σᵢ [ max(xᵢ,0) − xᵢ·yᵢ + log(1+e^−|xᵢ|) ]`,
      dims:`x:[…] raw logits → scalar`,
      backward:`∂L/∂xᵢ = (σ(xᵢ) − yᵢ) / N`,
      note:`Fuses Sigmoid + BCELoss into one log-sum-exp-stable step, so never add a Sigmoid before it. The clean gradient σ(x)−y mirrors CrossEntropy's softmax−onehot.`
    };},
    pytorch(){ return `criterion = <span class="ct">nn</span>.<span class="cf">BCEWithLogitsLoss</span>()\nloss = criterion(logits, targets)\n<span class="cc"># logits: raw, no sigmoid</span>\n<span class="cc"># ∂L/∂logit = sigmoid(logit) − target</span>`; }
  },

  NLLLoss: {
    group:'Loss', color:'#dc2626',
    defaultParams:{},
    desc:'−log-likelihood (needs log-probs)',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      // input = log-probabilities [B,C]; demo target = argmax row (as in CE).
      const [B,C]=shape.length>=2?shape:[1,x.length];
      const targets=new Int32Array(B);
      let loss=0;
      for (let i=0;i<B;i++) {
        let mi;
        if (currentTargets) { mi = currentTargets[i]; }
        else { let mx=-Infinity; mi=0; for (let j=0;j<C;j++) if (x[i*C+j]>mx){mx=x[i*C+j];mi=j;} }
        targets[i]=mi;
        loss += -x[i*C+mi];
      }
      loss/=B;
      w._targets=targets;
      return {data:new Float32Array([loss]),shape:[1],lossVal:loss};
    },
    backward(dOut, xIn, inShape, p, w) {
      const [B,C]=inShape.length>=2?inShape:[1,xIn.length];
      const dX=new Float32Array(xIn.length);
      for (let i=0;i<B;i++) dX[i*C+w._targets[i]] = -1/B;
      return {dX};
    },
    equation(){ return {
      forward:`L = −(1/B)·Σᵢ x[i, yᵢ]   (x = log-probabilities)`,
      dims:`x:[B,C] log-probs → scalar`,
      backward:`∂L/∂x[i,j] = −𝟏[j = yᵢ] / B`,
      note:`⚠ Expects log-probabilities, so put a LogSoftmax before it. LogSoftmax + NLLLoss together equal CrossEntropyLoss.`
    };},
    pytorch(){ return `criterion = <span class="ct">nn</span>.<span class="cf">NLLLoss</span>()\nlogp = <span class="ct">F</span>.<span class="cf">log_softmax</span>(logits, dim=<span class="cn">1</span>)\nloss = criterion(logp, targets)\n<span class="cc"># targets: integer class indices</span>`; }
  },

  KLDivLoss: {
    group:'Loss', color:'#b91c1c',
    defaultParams:{},
    desc:'KL divergence between distributions',
    makeWeights(){return {};},
    forward(x, shape, p, w) {
      // input = log-probabilities [B,C]; demo target = uniform distribution 1/C.
      // batchmean reduction: divide the summed KL by B.
      const [B,C]=shape.length>=2?shape:[1,x.length];
      const tgt=currentTargets;   // per-sample distribution rows, or null → uniform
      let loss=0;
      for (let i=0;i<B;i++)
        for (let j=0;j<C;j++){
          const tj = tgt ? tgt[i*C+j] : 1/C;
          loss += tj>0 ? tj*(Math.log(tj) - x[i*C+j]) : 0;
        }
      loss/=B;
      w._tgt=tgt; w._C=C;
      return {data:new Float32Array([loss]),shape:[1],lossVal:loss};
    },
    backward(dOut, xIn, inShape, p, w) {
      const [B,C]=inShape.length>=2?inShape:[1,xIn.length];
      const dX=new Float32Array(xIn.length);
      const tgt=w._tgt;
      for (let i=0;i<B;i++)
        for (let j=0;j<C;j++) dX[i*C+j] = -(tgt?tgt[i*C+j]:1/C)/B;
      return {dX};
    },
    equation(){ return {
      forward:`L = (1/B)·Σᵢ Σⱼ tⱼ·(log tⱼ − xᵢⱼ)   (x = log-probs, demo: t = uniform 1/C)`,
      dims:`x:[B,C] log-probs, t:[B,C] target probs → scalar`,
      backward:`∂L/∂xᵢⱼ = −tⱼ / B`,
      note:`Measures how far the predicted distribution diverges from a target distribution. Input must be log-probabilities (log_softmax); target is a probability distribution. Reduction "batchmean" matches the math definition.`
    };},
    pytorch(){ return `criterion = <span class="ct">nn</span>.<span class="cf">KLDivLoss</span>(reduction=<span class="cs">'batchmean'</span>)\nlogp = <span class="ct">F</span>.<span class="cf">log_softmax</span>(logits, dim=<span class="cn">1</span>)\nloss = criterion(logp, target_probs)\n<span class="cc"># target_probs sum to 1 per row</span>`; }
  },

};

