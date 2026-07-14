# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

TensorTrace is a single-page, zero-dependency browser tool for dissecting neural-network forward/backward passes. You build a network by drag-and-dropping layers, hit Run, and step through each layer to see its real tensor values, the equation, a worked numeric example, PyTorch syntax, gradients, and a plain-English narrative. All math is computed in JS (no libraries, no backend, no CDN, no API calls). The teaching goal — explained in `TENSORTRACE_SPEC.md` — is to show not just *what* each layer did but *what it means* in context.

The app is `index.html` (markup + modals; named `index.html` because the app is served from GitHub Pages at the repo root), `styles.css`, and the logic split across 21 component scripts under `js/` (`01-core.js` … `21-shell.js`, ~7,000 lines total). The HTML loads them as ordered **classic** `<script>` tags — they share one global scope, so functions and top-level state are visible across files exactly as if it were one file. There is no build step and no framework — DOM is manipulated directly and handlers are wired via inline `onclick=` attributes in the HTML. The `js/` files are contiguous slices of the old single `app.js`; keep them in source order (`cat js/*.js` should reproduce a coherent whole), and when you add a file, add its `<script>` tag to the HTML in the right position — that ordered list is the single source of truth for load order, and the tests read it.

## Commands

```bash
npm test          # node tests/run-tests.mjs — the only test command
```

Open the app by loading `index.html` in a browser (file:// works; no server needed).

## Testing model — read this before editing the `js/` files

`tests/run-tests.mjs` cannot load the DOM. Instead it reads the `js/` component files as text — concatenating them **in the order `index.html` lists them** into one `SCRIPT` string (the files end in newlines, so the concatenation reproduces the old single-file text) — and **extracts the pure functions** out of it, two ways:

1. `extractFunction('name')` — brace-matches a top-level `function name(...) {...}`.
2. `sliceBetween('// MARKER A', '// MARKER B')` and `sliceConst('const NAME', '};')` — slice source text between the `// ═══`-style section-header comments.

Consequences:
- **Those section-header marker comments are load-bearing.** Renaming or removing a marker like `//  PYTORCH IMPORT` or `//  CHANGELOG + UNDO` (the bounds of the import block) breaks the harness with "markers not found." Grep `run-tests.mjs` for the exact strings before touching headers.
- **The `js/` load order and file boundaries are load-bearing too.** The harness concatenates the files, so a marker pair that spans a file boundary must stay adjacent — in particular `20-pytorch-import.js` must be followed immediately by `21-shell.js`, because `sliceBetween('//  PYTORCH IMPORT', '//  CHANGELOG + UNDO')` runs from the import file into the shell file. Keep the `<script>` order in the HTML matching the numeric filename order, and don't move a tested function across a boundary such that its slice range breaks.
- Functions under test must stay **pure and top-level** (`function name(...)`, not a method or closure) so `extractFunction` can find them and `new Function(...)` can eval them in isolation. Tested functions include `parsePytorch`/`parseArgs`/`parseVal`/`ingestSymbols`, `predictShape`, `suggestNextFor`, `layerCtor`/`exportPytorch`, `receptiveField`, `distBins`, `gradFlowData`, `optimStepCompute`, the theme helpers, and the stages/repeat helpers (`dimKeys`, `stageOf`, `widthBefore`, `blockDims`, `redimBlock`).
- The compute-trace builders (`mathVizDataFwd`/`mathVizDataBwd`, `chwOf`, `mvReduceBase`) are extracted into a hand-built harness that fakes a few globals (`network`, `currentStep`, `_mvDir`, `_mvLine`). If you add a global dependency to those functions, update that harness too.

## Architecture of the `js/` files

The code is organized top-to-bottom by the section-header comments, one or more sections per `js/` file (see the load-order list in `index.html`). The spine:

**Layer system — `LAYER_DEFS` (the core abstraction, `js/02-layer-defs.js`).** Every layer type is one self-contained object keyed by name (`Linear`, `Conv2d`, `ReLU`, `BatchNorm1d`, `MaxPool2d`, loss layers, etc.). The per-def contract is: `group`, `color`, `defaultParams`, `desc`, and the math methods `makeWeights(p)`, `forward(x, shape, p, w)`, `backward(...)`. Static teaching metadata (`PARAM_DOCS`, `NARRATIVES`, `CONCEPTS`) is defined in separate blocks and **attached onto each def at load time** by a loop at the end of `js/04-teaching-docs.js` — keep that pattern (don't inline narratives into the def literals). To add a layer type, add a `LAYER_DEFS` entry plus its `PYTORCH_TO_LAYER`/`POSITIONAL_ARGS` mapping (for import), a `layerCtor` branch (for export), and optionally param docs / narrative / concept.

**Forward/backward pass.** `runForward()` walks `network`, calls each def's `forward`, and accumulates into the global `trace` (one entry per layer: `{layerIdx, xIn, inShape, xOut, outShape, grad, gradIn}`). Backward runs in reverse filling `grad`/`gradIn`. The three teaching tabs (TRACE/TENSORS/MAPS/CODE/OPTIM/NETWORK) all read from `trace` + `currentStep`.

**App state is module-level globals**, not a store: `network`, `trace`, `currentStep`, `inputMode`, `compareMode`, plus optimizer state (`currentOptim`, `optimHP`). Comparison mode (Slot A vs B) works by parking the inactive slot in `slots[other]` and swapping the live globals on `setActiveSlot` — the rest of the code always reads the live `network`/`trace`/`currentStep` and is unaware which slot is active.

**Three distinct explanation layers** (don't conflate them): `CONCEPTS` = static "what IS this layer" shown up front; `NARRATIVES` = post-run, stats-driven "what did this layer just do to these numbers"; `PARAM_DOCS` = per-parameter effect tooltips. `STATS + CONTEXT` (`js/06-concepts-stats.js`) computes the live per-layer stats (dead-neuron %, activation range, etc.) the narratives consume.

**Optimizers.** `optimStepCompute(name, hp, params, grad, state, t)` is the pure update rule (SGD/Adam/AdamW/RMSprop) — it mutates `state`'s buffers and returns `{updated, delta}`. The OPTIM tab traces a live θ′ = θ + Δθ step; "Apply step" mutates the real weights so you re-run and watch the loss move.

**Stages + repeat block (model chaining).** A "stage" is a labelled run of layers; the forward pass still flows straight through. `stageOf`/`maxStage` read the optional `layer.stage` field (defaults to 1, kept implicit on serialize). `redimBlock(block, newIn, newOut)` re-dimensions a cloned block in place so it chains from the current output (first layer's in-dim, last layer's out-dim, middle dims chained, norm layers track the running width) — this is what "⟳ Repeat block" uses. `DIM_KEYS`/`WIDTH_KEYS` map layer types to their dimension params.

**PyTorch import/export.** `parsePytorch` handles `nn.Sequential`, a Module `__init__`, imperative `layers.append(...)`, and bare lists; `ingestSymbols`/`parseVal` resolve constructor-default variables and arithmetic (`32 * 14 * 14`). Unsupported layers become warnings; unresolved dims get a numeric placeholder + a note so shapes still compute. `exportPytorch` rebuilds a runnable `nn.Module`, dropping loss layers out of the `Sequential` into `self.criterion`, emitting an explicit `forward` (with residual tap-adds) when an `Add` skip is present, and stage-divider comments when grouped.

## Conventions

- Version lives in `package.json` and is surfaced in the header; bump it and add a `CHANGELOG.md` entry for user-facing changes (the changelog is detailed and per-feature).
- New event handlers are wired as inline `on*=` attributes in `index.html` calling a global function in the relevant `js/` file.
- Keep tested logic pure and top-level; keep the section-header marker comments intact (see Testing model above).
