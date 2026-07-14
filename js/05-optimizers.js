// ══════════════════════════════════════════════
//  OPTIMIZERS  (the weight-update step, traced like everything else)
//
//  Backprop fills in ∂L/∂θ for every learnable tensor. An optimizer turns that
//  gradient into an actual parameter change θ ← θ − (something). Each optimizer
//  is a declarative entry, mirroring LAYER_DEFS:
//    defaultParams  — hyperparameters (lr, momentum, …)
//    buffers        — names of the per-parameter state tensors it keeps
//    equation(hp)   — {update, note} shown in the OPTIM tab
//    pytorch(hp)    — the torch.optim constructor line
//    narrative(hp)  — plain-English "what this update is doing"
//  The numeric update itself lives in optimStepCompute() so it stays pure and
//  testable (no DOM, no globals).
// ══════════════════════════════════════════════
const OPTIMIZERS = {
  SGD: {
    label:'SGD', color:'#22d3a0',
    defaultParams:{ lr:0.1, momentum:0, weight_decay:0 },
    buffers:['v'],
    desc:'θ ← θ − lr·∇θ',
    equation(hp){
      const m=parseFloat(hp.momentum)||0;
      return {
        update: m>0
          ? `g ← ∇θ ${parseFloat(hp.weight_decay)>0?`+ ${hp.weight_decay}·θ`:''}\nv ← ${m}·v + g\nθ ← θ − ${hp.lr}·v`
          : `g ← ∇θ ${parseFloat(hp.weight_decay)>0?`+ ${hp.weight_decay}·θ`:''}\nθ ← θ − ${hp.lr}·g`,
        note: m>0
          ? `Momentum accumulates a running average of past gradients in v, so updates build speed in consistent directions and damp oscillations.`
          : `Vanilla gradient descent: step straight downhill, scaled only by the learning rate.`
      };
    },
    pytorch(hp){
      const extra=[`lr=${hp.lr}`];
      if (parseFloat(hp.momentum)>0) extra.push(`momentum=${hp.momentum}`);
      if (parseFloat(hp.weight_decay)>0) extra.push(`weight_decay=${hp.weight_decay}`);
      return `optimizer = <span class="ct">torch.optim</span>.<span class="cf">SGD</span>(model.parameters(), ${extra.join(', ')})`;
    },
    narrative(hp){
      const m=parseFloat(hp.momentum)||0;
      return m>0
        ? `SGD with momentum ${m}: each parameter moves along a velocity v that blends this gradient with the accumulated history, at learning rate ${hp.lr}. This smooths noisy gradients and accelerates through long shallow valleys.`
        : `Plain SGD at learning rate ${hp.lr}: every parameter takes one step of size lr directly down its gradient. Simple and unbiased, but sensitive to the learning rate and slow in ravines.`;
    }
  },
  Adam: {
    label:'Adam', color:'#7c6af7',
    defaultParams:{ lr:0.01, beta1:0.9, beta2:0.999, eps:'1e-8', weight_decay:0 },
    buffers:['m','v'],
    desc:'adaptive per-parameter step',
    equation(hp){ return {
      update:`g ← ∇θ ${parseFloat(hp.weight_decay)>0?`+ ${hp.weight_decay}·θ`:''}\nm ← ${hp.beta1}·m + ${(1-parseFloat(hp.beta1)).toFixed(3)}·g\nv ← ${hp.beta2}·v + ${(1-parseFloat(hp.beta2)).toFixed(3)}·g²\nm̂ = m/(1−${hp.beta1}ᵗ),  v̂ = v/(1−${hp.beta2}ᵗ)\nθ ← θ − ${hp.lr}·m̂/(√v̂ + ${hp.eps})`,
      note:`Adam keeps an EMA of the gradient (m, momentum) and of its square (v, scale). Dividing by √v gives every parameter its own adaptive step; the 1−βᵗ terms de-bias the early estimates.`
    };},
    pytorch(hp){
      const extra=[`lr=${hp.lr}`, `betas=(${hp.beta1}, ${hp.beta2})`, `eps=${hp.eps}`];
      if (parseFloat(hp.weight_decay)>0) extra.push(`weight_decay=${hp.weight_decay}`);
      return `optimizer = <span class="ct">torch.optim</span>.<span class="cf">Adam</span>(model.parameters(), ${extra.join(', ')})`;
    },
    narrative(hp){
      return `Adam (lr ${hp.lr}, β=(${hp.beta1}, ${hp.beta2})) adapts the step size per parameter: it tracks a moving average of the gradient (m) and of the squared gradient (v), then steps by m̂/√v̂. Parameters with small, steady gradients take larger steps; noisy or large-gradient ones take smaller, normalized steps. That is why Adam often trains fast with little tuning.`;
    }
  },
  AdamW: {
    label:'AdamW', color:'#a78bfa',
    defaultParams:{ lr:0.01, beta1:0.9, beta2:0.999, eps:'1e-8', weight_decay:0.01 },
    buffers:['m','v'],
    desc:'Adam + decoupled weight decay',
    equation(hp){ return {
      update:`m ← ${hp.beta1}·m + ${(1-parseFloat(hp.beta1)).toFixed(3)}·g\nv ← ${hp.beta2}·v + ${(1-parseFloat(hp.beta2)).toFixed(3)}·g²\nm̂ = m/(1−${hp.beta1}ᵗ),  v̂ = v/(1−${hp.beta2}ᵗ)\nθ ← θ − ${hp.lr}·m̂/(√v̂ + ${hp.eps}) − ${hp.lr}·${hp.weight_decay}·θ`,
      note:`AdamW separates weight decay from the gradient: the −lr·wd·θ shrink is applied directly to θ, not folded into g. This decoupling regularizes more correctly than Adam's L2 and is the default for transformers.`
    };},
    pytorch(hp){
      return `optimizer = <span class="ct">torch.optim</span>.<span class="cf">AdamW</span>(model.parameters(), lr=${hp.lr}, betas=(${hp.beta1}, ${hp.beta2}), eps=${hp.eps}, weight_decay=${hp.weight_decay})`;
    },
    narrative(hp){
      return `AdamW (lr ${hp.lr}, weight_decay ${hp.weight_decay}) is Adam with decoupled weight decay: it takes the same adaptive m̂/√v̂ step, then separately pulls every weight a little toward zero. Keeping decay out of the gradient makes the regularization behave as intended, the standard choice for training transformers.`;
    }
  },
  RMSprop: {
    label:'RMSprop', color:'#f59e0b',
    defaultParams:{ lr:0.01, alpha:0.99, eps:'1e-8', weight_decay:0 },
    buffers:['sq'],
    desc:'divide step by RMS of gradients',
    equation(hp){ return {
      update:`g ← ∇θ ${parseFloat(hp.weight_decay)>0?`+ ${hp.weight_decay}·θ`:''}\ns ← ${hp.alpha}·s + ${(1-parseFloat(hp.alpha)).toFixed(3)}·g²\nθ ← θ − ${hp.lr}·g/(√s + ${hp.eps})`,
      note:`RMSprop keeps an EMA of the squared gradient (s) and divides the step by its root. Parameters with large recent gradients are damped, those with small ones are amplified, adapting the effective learning rate per parameter.`
    };},
    pytorch(hp){
      const extra=[`lr=${hp.lr}`, `alpha=${hp.alpha}`, `eps=${hp.eps}`];
      if (parseFloat(hp.weight_decay)>0) extra.push(`weight_decay=${hp.weight_decay}`);
      return `optimizer = <span class="ct">torch.optim</span>.<span class="cf">RMSprop</span>(model.parameters(), ${extra.join(', ')})`;
    },
    narrative(hp){
      return `RMSprop (lr ${hp.lr}, α ${hp.alpha}) normalizes each parameter's step by the root-mean-square of its recent gradients. It's Adam without the momentum term, good at handling the wildly different gradient scales found in RNNs and many non-stationary problems.`;
    }
  },
};

// Pure numeric optimizer step. Mutates `state` (its buffer Float32Arrays) and
// returns the new parameter values + the delta applied. `t` is the 1-based
// timestep used for Adam/AdamW bias correction. Kept free of DOM/globals so the
// test runner can exercise it directly.
function optimStepCompute(kind, hp, param, grad, state, t) {
  const n=param.length;
  const updated=new Float32Array(n), delta=new Float32Array(n);
  const lr=parseFloat(hp.lr);
  const wd=parseFloat(hp.weight_decay)||0;
  if (kind==='SGD') {
    const mom=parseFloat(hp.momentum)||0;
    const v=state.v||(state.v=new Float32Array(n));
    for (let i=0;i<n;i++) {
      let g=grad[i]+wd*param[i];
      let step;
      if (mom>0) { v[i]=mom*v[i]+g; step=v[i]; } else { step=g; }
      delta[i]=-lr*step;
      updated[i]=param[i]+delta[i];
    }
  } else if (kind==='RMSprop') {
    const alpha=parseFloat(hp.alpha), eps=parseFloat(hp.eps);
    const sq=state.sq||(state.sq=new Float32Array(n));
    for (let i=0;i<n;i++) {
      const g=grad[i]+wd*param[i];
      sq[i]=alpha*sq[i]+(1-alpha)*g*g;
      delta[i]=-lr*g/(Math.sqrt(sq[i])+eps);
      updated[i]=param[i]+delta[i];
    }
  } else { // Adam / AdamW
    const b1=parseFloat(hp.beta1), b2=parseFloat(hp.beta2), eps=parseFloat(hp.eps);
    const m=state.m||(state.m=new Float32Array(n));
    const v=state.v||(state.v=new Float32Array(n));
    const bc1=1-Math.pow(b1,t), bc2=1-Math.pow(b2,t);
    const decoupled=(kind==='AdamW');
    for (let i=0;i<n;i++) {
      const g=grad[i]+(decoupled?0:wd*param[i]);
      m[i]=b1*m[i]+(1-b1)*g;
      v[i]=b2*v[i]+(1-b2)*g*g;
      const mhat=m[i]/bc1, vhat=v[i]/bc2;
      let d=-lr*mhat/(Math.sqrt(vhat)+eps);
      if (decoupled) d-=lr*wd*param[i];
      delta[i]=d;
      updated[i]=param[i]+d;
    }
  }
  return {updated, delta};
}

