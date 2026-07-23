# Changelog

All notable changes to TensorTrace are recorded here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

No build step and no external runtime dependencies. As of 2.28.0 the app ships as
`index.html`, `styles.css`, and a set of relative-linked component scripts
under `js/` (loaded in source order by the HTML) — all still opening directly from
disk via `file://`.

## [2.30.0] — 2026-07-23

### Added

- **`Attention, minimal` example** — the smallest network that is still real
  attention: three words, four dimensions, one head, and nothing else. No
  positional encoding, no residual, no LayerNorm, no feed-forward. The whole
  attention matrix is 3×3, so every weight on the maps panel can be read off and
  checked by hand against the compute trace. The full `Transformer` example is
  the same layer wrapped in the machinery that makes it trainable; start with the
  minimal one and load the other to see what got added.

### Changed

- **The `GAN discriminator` example takes a real image.** It was a stack of
  `Linear` layers on a flat 16-vector, which meant the one example about telling
  real pictures from fake ones could not be shown a picture. It is now DCGAN-style
  — two stride-2 convs, then `Flatten` and a single logit through a sigmoid — so
  Image mode works on it. No `BatchNorm`: an uploaded image is a batch of one, and
  normalizing a single sample over the batch subtracts its own mean and emits
  zeros.
- **The `Vision Transformer` example takes a real image too.** `Patchify` is a
  4-D input layer, but the input panel did not know that, so loading the example
  with a picture already open silently snapped back to a random tensor.

### Fixed

- **Images are trimmed to a patch-divisible size instead of failing.** Pictures
  are resized to fit in 32² preserving aspect ratio, so a 4:3 photo lands on
  32×21 — which `Patchify(4)` cannot divide. The tensor is now cropped to the
  largest multiple of `patch_size` (at most 3 pixels off the right and bottom),
  and both the shape badge and the input hint say so rather than leaving a
  mystery shape on screen.
- **The `ResNet` example no longer breaks when fed an image.** Fitting the
  example to a 3-channel picture rewrote the first conv's input channels but left
  its output at 4, so the residual tried to add a 3-channel shortcut to a
  4-channel tensor and the run died with a console error. Channel-preserving
  convolutions — exactly the ones a residual block is built from — now keep
  preserving under the new channel count.
- **"This mode won't fit" now names the layer that refuses and why.** The input
  panel used to guess from the first layer's rank alone, so it called any
  `Linear`-first network incompatible and everything else compatible, which was
  both too strict and too generous. A new shape dry-run (`shapeError` /
  `chainShape`) walks the whole network — including residual merges, which need
  the shape history rather than just the running shape — and the panel reports
  the first real objection: *"Embedding needs a 2-D [B,S] tensor of token ids,
  got [1×3×22×32]"*. The same dry-run gates the automatic switch into Image mode,
  so a network the picture cannot flow through is left alone rather than
  half-re-dimensioned.
- **Small attention maps are no longer stretched.** A 3×3 single-head map filled
  the panel width, turning a matrix into three colour swatches. Cells stay
  flexible for long sequences but the grid is capped at 34px per column.

## [2.29.0] — 2026-07-23

### Added — transformers: attention, and the four layers around it

- **`ScaledDotProductAttention`** — a real multi-head attention layer, the first
  layer where information moves *between* positions instead of within one. Every
  token builds a query, a key, and a value; scores are query-key dot products
  scaled by √dₕ; a softmax turns each row into weights that sum to 1; the output
  is a weighted blend of values. `num_heads` is a parameter rather than a separate
  layer type, so the heads genuinely run in independent `embed_dim/num_heads`-wide
  slices. Q/K/V/output projections live inside the layer because the network is a
  linear chain and cannot express attention's fan-out and fan-in. A `causal`
  option masks future positions for decoder-style behaviour.
- **`LayerNorm`** — normalizes each token over its own features rather than over
  the batch. That distinction is the whole reason transformers use it: batch size
  never changes the result, which BatchNorm cannot promise.
- **`Embedding`** — a `[vocab × dim]` lookup table turning integer token ids into
  learned vectors. It is the one layer with no input gradient (you cannot
  differentiate through an integer index), so backprop now stops cleanly there;
  its weight gradient is a scatter-add, so a token used twice accumulates both
  positions into its row.
- **`PositionalEncoding`** — the fixed sinusoidal table from Vaswani et al. Adds
  a per-position signal so word order means something; without it attention is
  order-blind and shuffling the input just shuffles the output.
- **`Patchify`** — cuts a `[N,C,H,W]` image into `P×P` patches and flattens each
  into one token, turning a picture into a sequence. No weights, pure
  rearrangement, and it is what lets the identical attention layer read an image
  and a sentence.

### Added — an 8-stage compute trace for attention

- The compute player now walks attention in **eight named stages** (Q, K, V, raw
  scores, the √dₕ scale, softmax, the value blend, and the concat-plus-output
  projection) with a **head selector** alongside the existing token stepper. Five
  of the stages reuse the existing dot-product ledger, so the term-by-term Play
  and Step behaviour is unchanged.
- Two new card types back the stages that are not reductions: a **scalar** card
  for the scale step (one number, and the explanation of why dividing by √dₕ is
  what keeps the softmax out of saturation), and an **attention-row** card that
  draws the softmax output as labelled bars with the total printed, so "each row
  sums to 1" is visible rather than asserted.

### Added — per-head attention maps in MAPS

- Selecting an attention layer now renders **one S×S map per head** on a shared
  colour scale, laid out 1/2/4 columns by head count. Rows and columns are
  labelled with the actual words when the input came from Sentence mode, and
  hovering a cell reports which token attends to which, and how strongly. Inputs
  are trimmed to the first 32 tokens and 8 heads to keep the page responsive,
  with a note when that happens.

### Added — Sentence input mode

- A fourth input mode turns typed text into a `[1, S]` tensor of token ids
  against a fixed 64-word vocabulary (whole words, not subwords: BPE would
  obscure the lesson). The surface forms are kept so the attention maps and the
  compute trace can label themselves with the real words. Unknown words map to
  id 0. The input hint flags the mode when the network does not start with an
  `Embedding`, since nothing else can read integer ids.

### Added — two examples

- **Transformer** — a complete encoder block: embedding, positional encoding, and
  an attention sub-layer and a feed-forward sub-layer, each wrapped in its own
  residual. Loads in Sentence mode with a sentence already filled in.
- **Vision Transformer** — the same encoder block fed a `[1,3,16,16]` image
  through `Patchify`, which is the point: the block is unchanged, only the way
  the input becomes tokens differs.

### Added — import and export

- `nn.LayerNorm`, `nn.Embedding`, and `nn.MultiheadAttention` now **import**.
- **Export** emits `nn.LayerNorm` and `nn.Embedding` as ordinary one-liners.
  Attention, positional encoding, and patchify have no one-line `nn.` equivalent,
  so they emit helper `nn.Module` classes in a labelled, collapsible fold above
  the model, each with a docstring explaining why no built-in layer exists
  (`nn.MultiheadAttention` is real, but it returns a tuple and so cannot sit
  inside an `nn.Sequential`). The imports grow `math` and
  `torch.nn.functional as F` only when a helper is actually emitted.

### Fixed — Softmax and Linear silently mishandled 3-D tensors

- **`Softmax` hardcoded `shape[0]`/`shape[1]`**, so on a rank-3 `[1,6,8]` tensor
  it computed only 6 of the 48 elements and left the rest zero. Both `Softmax`
  and `Linear` are now rank-generic via a new `rowsOf(shape)` helper: a row-major
  `(B,S,D)` buffer *is* a `(B*S, D)` buffer, so one loop covers both. `Linear`
  also preserves rank instead of flattening a 3-D input to 2-D.
  Verified bit-for-bit identical on every rank-2 shape the examples produce.

### Testing

- The suite grows from 294 to 387 assertions. The attention math is covered by
  deliberately adversarial tests: row sums across every head, exact-zero causal
  masking, a hand-computed 2×2 example, finite-difference gradient checks with
  and without the mask, a check that the scale is √dₕ and not √D (which only
  differ when there is more than one head), and a head-independence test that
  perturbs one head and requires the others back bit-identical, which is the
  guard against per-head slicing bugs.

## [2.28.0] — 2026-07-14

### Changed — published to GitHub Pages

- **`tensor_trace.html` is now `index.html`** so the repo root serves directly as
  a GitHub Pages site. Nothing about the app changed; the test runner, `CLAUDE.md`,
  and the README were updated to the new filename.
- **README rewritten for users** — what TensorTrace is, a link to the live app, a
  getting-started walkthrough, the three tabs, things worth trying, the supported
  layer list, and how to run it locally.
- **`docs/` untracked** (still gitignored on disk) so the published repo contains
  only the app, its tests, and the user-facing docs.

### Fixed — the header version was stale

- **`APP_VERSION` said 2.27.0 while `package.json` said 2.27.2.** Both now read
  2.28.0. There's no build step to inject the version, so the header const is
  hardcoded and had quietly drifted; a new test now asserts `APP_VERSION` equals
  `package.json`'s version, so the two can't diverge again.

### Changed — UI copy: no em dashes

- **Every em dash in on-screen text is gone**, across `index.html` and all 20 `js/`
  component files (377 occurrences audited; the ~380 in code comments were left
  alone). Sentences were reworded to read naturally with a comma, colon,
  parentheses, or a sentence split rather than swapping in a hyphen. Em dashes
  used as bare empty-value placeholders (missing loss, no-accuracy cell, empty
  compare slot) now read `n/a` or a short explicit label.

### Changed — the layer shape badge says which shape it is

- **The `[4×8]` badge on each canvas layer row is now labelled `out [4×8]`**, with a
  hover tooltip reading "this layer's OUTPUT shape (what it hands to the next
  layer)". It always showed the layer's output, but nothing on the badge said so,
  so it was easy to read as the input.

## [2.27.2] — 2026-07-12

### Changed — internal: split the mathviz component into per-feature files

- **`js/11-mathviz.js` (~2,400 lines) is now five files**, cut at its existing
  `// ══`/`// ──` section headers so each is one cohesive feature: `11-mathviz.js`
  (the WATCH-IT-COMPUTE term-by-term ledger), `12-heatmap.js` (the interactive
  activation heatmap / visual↔math bridge), `13-optim.js` (the OPTIM tab),
  `14-train.js` (the dataset-backed training engine), and `15-train-view.js` (the
  TRAIN view UI). The former `12`–`17` files shift up to `16`–`21`
  (`…-format-step`, `-presets`, `-compare`, `-guidance`, `-pytorch-import`,
  `-shell`), keeping the numeric prefix in load order.
- **No functional change.** The split is byte-identical to the old file — the
  concatenation of all `js/` files in `tensor_trace.html`'s script order is
  unchanged, so the browser executes the exact same characters in the same order.
  Every top-level statement in the five new files is a pure declaration, so no
  cross-file load-time reference is introduced. `npm test` passes unchanged (292).

## [2.27.1] — 2026-07-12

### Changed — internal: split `app.js` into component files

- **`app.js` (~7,360 lines) is now 17 component files under `js/`**, each a
  contiguous section of the original (`01-core.js` … `17-shell.js`), loaded in
  source order by ordered `<script>` tags in `tensor_trace.html`. Classic scripts
  share one global scope, so every inline `on*=` handler and cross-file reference
  keeps working with no code changes. The split is byte-identical to the old file
  (`cat js/*.js` reproduces it exactly), so there is **no functional change** — same
  execution order, same globals, same `file://` support.
- **The test runner reads the load order from the HTML.** `tests/run-tests.mjs` now
  concatenates the `js/` files in the order `tensor_trace.html` lists them (instead
  of reading one `app.js`), so every extracted-function/marker test runs unchanged
  and a script tag missing from the HTML fails tests rather than silently passing.

## [2.27.0] — 2026-07-08

### Changed — TRAIN view: clearer, more honest training

- **Retired the "toy" training loop.** The OPTIM tab's `▶▶ Train 10 steps` button
  (a no-dataset loop that just repeated Apply-step on a timer) is gone. It shared the
  `▶▶ Train` glyph with the real, dataset-backed loop on the TRAIN tab but behaved
  completely differently — a persistent source of confusion. The OPTIM tab keeps its
  single **⬇ Apply step** button for the manual loop, and its trace-tip now points at
  the TRAIN tab for automated multi-step training.
- **Epochs are now a control, not a hardcoded 5.** The TRAIN controls have an **epochs**
  input; the Train button reflects it (`▶▶ Train N epochs`). A new inline explainer
  defines what an "epoch" means *in this tool* — one pass over the dataset,
  ⌊samples ÷ batch⌋ steps (or 20 steps on the one sample in overfit mode) — so the
  numbers on the button aren't a mystery.
- **Auto-loss asks before editing your network.** Previously, pressing Train on a
  loss-less CNN/encoder in overfit mode silently appended a loss layer. Now it pauses
  and shows an inline prompt — *"Overfit needs a loss layer… add CrossEntropyLoss?"* —
  with confirm/dismiss buttons. No surprise architecture edits; you opt in, then train.

### Fixed — TRAIN view correctness & explainability

- **Epochs no longer reuse samples mid-pass.** An epoch is now exactly ⌊samples ÷ batch⌋
  full batches with the cursor reset each epoch (drop-last, like PyTorch's
  `DataLoader(drop_last=True)`), so a single epoch covers each sample once with no
  wrap-around/reuse. Epoch boundaries in the curve are now exact.
- **Overfit-regression target is a true memorization target.** It was `0.5·X + noise`
  (a transform of the input); it's now an arbitrary fixed vector independent of the
  input, matching the "memorize one input→output pair" framing.
- **No more status-bar flicker mid-training.** `applyOptimStep`'s guard messages are now
  suppressed during a quiet training tick.
- **Metrics tie back to the layer math.** `‖∂L/∂θ‖` / `‖Δθ‖` notes now say they're summed
  across every layer and point to a layer's DETAILS for its own gradient.
- **Accuracy absence is explained.** Regression/distribution tasks now show
  `accuracy —` with a note that accuracy is only defined for classification, instead of
  the line silently vanishing.
- **"Why no filmstrip" note.** Networks with no spatial/vector feature map now explain
  why the filmstrip is absent and what to add, instead of showing nothing.
- **Dataset determinism surfaced.** The dataset card shows the `seed` and notes the task
  is reproducible; the Regenerate tooltip explains reseeding.

## [2.26.0] — 2026-07-08

### Added — TRAIN view: overfit filmstrip (watch one sample evolve)
- **Filmstrip of one sample over training.** In *Overfit one sample* mode, a new
  horizontal filmstrip shows how the sample evolves as it trains: each frame stacks
  the chosen layer's feature-map thumbnail over the network's prediction, at ~12
  evenly-spaced steps. Watch confidence climb (or an autoencoder reconstruction
  sharpen) frame by frame — the *temporal* companion to stepping through the model
  in space.
- **Per-layer, no retrain.** A layer dropdown picks which conv/encoder layer to
  thumbnail; every eligible layer is captured each frame, so switching is instant.
  Feature maps are mean-over-channels on a shared color scale, so darkening/
  brightening across the strip reflects real change, not per-frame renormalization.
- **See the sample before training.** The filmstrip now shows a live *before-training*
  frame from the current (untrained) network, and a `▸ your sample` panel renders the
  actual input as a real image (RGB or grayscale) at a legible size — so "what does my
  sample look like, and what does the network do to it?" is answered up front, not just
  after training.
- **Works in normal multi-class training, not just overfit.** The filmstrip now holds a
  fixed *probe* sample (sample 0 of the dataset) constant and runs it through the network
  at ~12 steps across the whole training run — so when you train a CNN on all its classes,
  you watch that one sample's feature maps and prediction evolve as the weights learn.
  Because the input never changes, every difference across frames is the network learning.
- **Initial ↔ trained comparison.** After training, the strip's first frame is the
  **initial** network and its last is the **trained** one (both highlighted), so you can
  read the before/after of one sample's journey at a glance.
- **Controls.** Filmstrip thumbnail size (S/M/L), training **batch size**, and — outside
  overfit mode — **dataset size** are now adjustable from the TRAIN view.
- **Presets are complete, trainable models.** The CNN, Deep CNN, ResNet, and Autoencoder
  presets now ship with a task-appropriate loss layer (CrossEntropyLoss / MSELoss), so
  loading one shows the right task immediately instead of defaulting to "linear
  regression." As a safety net, overfit training still auto-appends a fitting loss if a
  hand-built network lacks one.

## [2.25.0] — 2026-07-07

### Added — TRAIN view: fit a real, auto-generated task
Training in TensorTrace is now honest. Until now, the `▶▶ Train` loop on the
OPTIM tab did real gradient descent but against **self-referential targets** —
cross-entropy chased the model's own argmax, MSE chased zeros, BCE chased the
sign of its own logit. The loss fell because the network was fitting a target it
partly authored. There was no dataset, no task, and no meaningful accuracy.

- **New TRAIN tab** (next to LAYER / DETAILS). Peer view; LAYER and DETAILS are
  untouched.
- **Procedurally-generated task matched to your network.** A seeded engine reads
  the input shape, final output width, and loss type and synthesizes a fixed,
  learnable dataset: **Gaussian blobs** (vector classification), **pattern
  images** — stripes / checker / solid (image classification), a fixed **linear
  map** (MSE / L1 / SmoothL1 regression), or a **target distribution** per sample
  (KLDiv). Deterministic given the seed; **↻ Regenerate** reseeds.
- **Honest targets.** During a training step each loss layer reads the batch's
  real target instead of synthesizing one; the loss falls because the network is
  genuinely fitting the task.
- **Live loss (+ accuracy) curve** with epoch / step / loss / accuracy status and
  a one-line narrative. Accuracy is shown for classification tasks only.
- **Self-contained — everything lives in TRAIN.** No hopping to LAYER / DETAILS:
  - **Per-step calculations** for the inspected step: batch loss (with Δ vs. the
    previous step), accuracy, gradient magnitude ‖∂L/∂θ‖, update magnitude ‖Δθ‖,
    and the optimizer + learning rate, with a one-line "why it moved."
  - **Step/epoch scrubber** — slide (or ◀ ▶) across every recorded step to inspect
    any one; a marker tracks it on the curve; **⤓ live** snaps back to the tip.
  - **Mini-batch preview** of exactly what that step trained on: a 2-D scatter
    (colored by class) for vector tasks, grayscale tiles for image tasks, class
    chips for higher-dim vectors, an input→target table for regression, or target
    distribution bars for KLDiv.
- **↺ Reset** clears the curve and optimizer state (keeps the dataset).

Additive only: standalone `▶ Run Forward`, the OPTIM step-table, comparison mode,
and presets behave exactly as before when no training batch is active — the
honest-target path and batch-input override are inert unless a training step is
running.

## [2.24.0] — 2026-07-01

### Changed — Bigger, width-scaled dataflow thumbnails
The vertical dataflow lane's tensor thumbnails were pinned at a fixed 48px box,
so the real data flow read tiny next to the wide, mostly-empty builder canvas.

- **Vertical rows: name on top, image, shape below.** Each lane row now stacks
  its label above the thumbnail and the shape beneath it, so the thumbnail fills
  the full lane width instead of sharing a row with side text.
- **Thumbnails fill the lane width — no dead space.** The lane width is the
  single size knob: drag it narrower for smaller thumbnails, wider for bigger.
  The max width is tuned so the thumbnail fills the lane at every allowed width
  (no gap at the wide end) while staying readable, not overwhelming. Default
  lane 175px (min 120 / max 200).
- **Aspect ratio is preserved.** Spatial conv/pool planes (`[B,C,H,W]`) render
  as squares you can actually inspect, while thin 1-D activations
  (`[B,features]`) stay short instead of ballooning into empty boxes.
- **Cards still line up with their thumbnail.** Each layer block grows just
  enough to seat its name + thumbnail + shape, keeping the one-to-one row
  alignment; cards return to their compact size when the lane is off. A tall
  input image now pushes the first block down (via canvas top padding) instead
  of overlapping its row on a wide lane.
- **Double-click to enlarge; the ⤢ button is gone.** Removing the little expand
  button declutters each row — double-click a thumbnail (or the input image) to
  open the enlarge / concept view; single-click still selects the layer.
- **Selecting a layer scrolls the model to it.** Clicking a thumbnail in the
  lane now scrolls the canvas so that layer's block comes into view (if it
  wasn't already), keeping the lane and the model in sync.

## [2.23.0] — 2026-07-01

### Fixed — Loading a preset no longer drops your uploaded image
Uploading an image and then loading a conv-style example (which auto-runs)
snapped the input panel back to Random, so the picture looked like it vanished
on Run — it was only hidden behind the Random tab, recoverable by clicking
Image again.

- **Presets keep a loaded image.** When you have an image loaded and the
  example starts with a layer that takes a `[1,C,H,W]` input (conv/pool-first),
  loading it now stays in Image mode instead of switching to Random. The first
  conv is fit to the image's channel count and the first post-Flatten Linear to
  the real flattened size, so the auto-run flows end-to-end on an image of any
  size. Linear-first examples (MLP, GAN, loss heads) still use Random, since an
  image can't feed them.

### Changed — Bigger dataflow thumbnails, input pinned to the top
- **Larger, aspect-correct thumbnails.** The lane's tensor thumbnails grew from
  26px to 48px and preserve aspect ratio, so a real image reads clearly instead
  of being squeezed into a tiny box. Layer blocks gain a minimum height while
  the lane is open so the taller thumbnails still line up with their block.
- **Input row at the top.** The pinned input thumbnail now sits at the very top
  of the lane, level with the canvas toolbar, reclaiming the blank strip that
  used to sit above it.

### Changed — Wider inspector by default
- The inspector panel now defaults to 480px (was 390px), giving the per-layer
  walkthrough more reading room out of the box. Double-clicking the resizer
  resets to the new width.

## [2.22.0] — 2026-07-01

### Added — Real input thumbnail in the dataflow lane
The dataflow lane painted a tensor thumbnail for every layer but marked the
raw input with only a small placeholder dot — the one stage you can't see
was the one you fed in.

- **Input thumbnail.** The lane's pinned input row now paints the actual
  input tensor — an RGB image renders in true color, a single-channel image
  or a random tensor renders as its heatmap — matching the per-layer rows
  below it, with the shape and a click-to-enlarge affordance.

### Fixed — Conv2d compute tab now walks every input channel
Stepping through a convolution's worked example on a multi-channel input
(e.g. an RGB image) left the input heatmap stuck on channel 0. The kernel
sums taps across *all* input channels, but the ledger's highlight died after
the first channel's taps and the pictured plane never changed — so channels
1+ looked like they weren't part of the computation.

- The input heatmap now follows the Play head to whichever input channel the
  current tap reads: the plane, its channel label, and its colorbar switch as
  you cross from one channel's taps into the next, and the patch highlight
  lights the right cell on the right plane throughout.
- The same channel-tracking applies to the backward pass, where the incoming
  ∂L/∂y plane follows each output filter's contribution.
- A modest receptive field (an image conv reads only 1–3 channels) now shows
  every tap as its own ledger row instead of folding channels past the 16th
  into the "rest" aggregate; only deep stacks (>49 taps) still truncate.

### Changed — Condensed the canvas toolbar
The comparison, fork, quick-compare, repeat-block and view-toggle buttons
sprawled across the toolbar as a long row that wrapped onto extra lines.

- **Compare menu.** Fork to Compare, the quick-compare A/B presets, and
  Run Both / Exit Compare are now folded into one "⑂ Compare ▾" dropdown that
  labels itself "Comparing" while a comparison is live.
- **More menu.** Repeat block, Auto-run, Skinny, and Dataflow toggles moved
  into a "⋯ More ▾" dropdown. Both menus close on outside-click or Escape.

## [2.21.0] — 2026-07-01

### Added — Vertical dataflow lane
The only end-to-end view of the tensor moving through the network was a
horizontal filmstrip pinned above the canvas — disconnected from the
canvas's own top-to-bottom layer stack, so there was no direct spatial link
between a thumbnail and the block it came from.

- **Dataflow lane.** A new "▤ Dataflow" toolbar toggle opens a vertical rail
  between the canvas and the inspector, resizable by dragging its edge: one
  tensor thumbnail per layer, positioned to line up with that layer's
  canvas block as you scroll or switch skinny/full density. Click a row to
  select that layer (same as clicking its canvas block); click the small
  "⤢" on a row to open the existing enlarge-and-concept-card view. A small
  dot above the per-layer rows marks the raw input. Hidden in compare mode
  and before you've clicked Run, same as the filmstrip it replaces.
- Wraps the canvas toolbar's buttons onto additional lines instead of
  letting them silently overflow off-screen on narrower windows — a
  regression the lane's own width could otherwise trigger.

## [2.20.1] — 2026-07-01

### Added — Skinny canvas view
Long networks made the builder canvas tall and hard to scan — every layer
always rendered its full editable param block, whether or not you were
touching it.

- **Skinny/full density toggle.** A new "☰ Skinny" button in the canvas
  toolbar collapses every layer to a single condensed row — name, a couple
  of key params (`Conv2d 3→32,k3`, `Dropout p=0.5`), and the output shape
  badge. Clicking a layer expands just that one back to full editable view;
  clicking elsewhere collapses it again. The choice persists across reloads.

## [2.20.0] — 2026-06-30

### Added — Loss-function examples, class import, and a toy training loop
Three additions that close gaps in what you could explore end-to-end.

- **Examples that end in a loss.** A new "With a loss (trainable)" group in the
  Examples menu adds three presets that run all the way to a scalar loss:
  *Classifier + CrossEntropyLoss* (raw logits → CE, no Softmax before it, since CE
  applies softmax internally), *Regression + MSELoss*, and *Binary +
  BCEWithLogitsLoss* (one raw logit → fused sigmoid+BCE). Until now no example
  reached a loss layer, so the loss layers' forward/backward and the OPTIM trend
  had nothing to demonstrate on out of the box.
- **Import a whole `nn.Module` class — ordered by `forward()`.** Import PyTorch
  previously regex-scanned for `nn.X(...)` calls and ordered layers by where they
  sat in the source, so pasting a real class whose `forward()` reordered, skipped,
  or nested its submodules imported the wrong sequence. It now reads the class:
  `self.name = nn.X(...)` assignments build a module table, and layers are emitted
  in the order `forward()` calls them. Nested calls are unwound inside-out
  (`self.fc2(self.relu(self.fc1(x)))` → fc1, relu, fc2), and common functional ops
  in `forward` are imported too — `F.relu`, `F.max_pool2d`/`F.avg_pool2d` (kernel
  parsed, input-tensor arg dropped), `F.softmax`, and `x.view(...)`/`flatten` →
  Flatten. A submodule defined but never called in `forward` is left off the path
  with a note; multiple classes in one paste are flagged. Sequential / `__init__`-
  only / bare-list pastes (anything without a `forward`) are unchanged.
- **▶▶ Train N steps.** The OPTIM tab gains a *Train 10 steps* button next to
  *Apply step*. It auto-repeats the existing Apply-step → Run-forward loop on a
  short timer so the loss badge and the trend sparkline animate down step by step,
  instead of having to click through ten manual rounds. Same math as the single
  step; pair it with one of the new loss examples to watch the curve fall.

## [2.19.0] — 2026-06-30

### Changed — Backward's symbol-key replaced with a worked numeric example
The Backward beat's symbol-glossary box (δ, ∂y/∂x, Σ, ·ᵀ, …) is gone, replaced
with `workedExample()` — the layer's actual numbers plugged straight into the
equation and expanded inline (`y[0] = b[0] + W[0,0]·x[0] + … = 1.83`, then the
matching backward line), the same approach earlier versions of the math view
used before it was replaced by an interactive-only ledger. The ledger still
lets you step through other elements; this gives you the first one to read at
a glance, no Play/Step required.
- **Update's key trimmed** to only the optimizer's own hyperparameters and
  memory (lr, β, m/v, …) — θ / ∂L/∂θ / Δθ / θ′ are dropped since the step table
  right below already shows them as column headers with real numbers under
  each, making the glossary entries redundant.

## [2.18.0] — 2026-06-30

### Fixed — The merged Compute beat was hiding Backward/Update, and Update's effect was invisible
The 2.17.0 Compute merge had real usability bugs, not just a content gap — found by
driving the app and reproducing them directly:
- **Compute opened collapsed by default.** It now carries the whole Forward →
  Backward → Update story, so starting collapsed hid that story entirely. It now
  opens expanded.
- **The phase-rail Forward/Backward/Update buttons overflowed the inspector at
  normal width**, clipping the Update button off-screen — unclickable even once
  Compute was open. The rail now wraps to a second row instead of clipping.
- **Run Forward always snapped back to layer 1**, even mid-Update-step on a later
  layer — so "Apply step → Run Forward" landed you on a different layer's Compute
  view with nothing to compare. It now keeps your current layer and phase (Forward
  /Backward/Update) across a re-run, so the same on-screen numbers update in place.
- **Apply step gave no visible confirmation** beyond a status-bar line — the loss
  badge and Update beat looked unchanged. The loss badge now flags itself
  `· stale, re-run ▶` immediately, and the Update beat shows a banner naming what
  changed and where to look (the θ/θ′ columns), including for networks with no loss
  layer, where re-running can't produce a loss number at all.
- **Switching optimizers silently reset the loss trend and step count** with no
  explanation. Now says so via the status bar.
- **The term-by-term compute table had no plain-language label** before the reader
  hit it. Added a one-line intro above the table.

## [2.17.0] — 2026-06-30

### Changed — One Compute beat for the whole layer lifecycle; Tensors + PyTorch move to DETAILS
- **Forward · Backward · Update in one beat, navigated by the phase rail.** The
  standalone *Backward* and *Update* beats are gone; the LAYER tab is now
  **Compute · Feature maps** (plus Notes). The **phase rail** at the top of Compute
  doubles as the switcher — its **Forward / Backward / Update** nodes are the
  buttons (the old segmented toggle is removed). Each connector names what one stage
  hands the next (Forward *caches x, y* → Backward *produces ∂L/∂W, ∂L/∂b* → Update
  *makes θ′*), the current stage is lit in its role color, and the external taps
  (δ in, ∂L/∂x out, θ′ forward) are spelled out — a "you are here" map you click.
- **The equation matches the stage.** Forward shows the forward equation (green)
  over the forward ledger; Backward shows the gradient equation (amber) over the
  backward ledger; Update shows the optimizer step (θ → θ′).
- **Backward → Update is now traceable.** The backward ledger traces `∂L/∂x` (handed
  back to the previous layer); a new **parameter-gradient block** then computes
  `∂L/∂W` and `∂L/∂b` explicitly from the same δ and cached x — with real numbers
  that land on the exact value the **Update** tab consumes, closing the gap of
  "where do ∂L/∂W and ∂L/∂b come from."
- **Notation keys.** Both Backward and Update carry a compact **key** explaining
  every symbol (δ, ∂L/∂x, ∂y/∂x, x/y, transpose, Σ in Backward; θ, ∂L/∂θ, g/∇θ, Δθ,
  θ′, t in Update). The Update key is optimizer-aware — it also defines that
  optimizer's hyperparameters and state (β₁, β₂, ε, α, momentum, m/v), so nothing in
  the rule is left unexplained.
- **"Did the step help?" loss trend.** The Update view records the loss at each
  optimizer step and draws a sparkline with the before→after delta (green if loss
  fell, red if it rose), so **Apply step → Run forward** has a visible payoff. The
  step table headers use the parameter's real symbol (`W`, `∂L/∂W`, `ΔW`, `W′`)
  instead of a generic θ, tying each column to what Backward produced.
- **Removed the redundant backward readouts.** The backward view no longer repeats
  the raw ∂L/∂y / ∂L/∂x tensors or a hardcoded element-0 "worked example" — the
  live ledger already traces it value-by-value for whichever line you select. Full
  gradient tensors live in **DETAILS → Tensors**.
- **MODEL tab renamed to DETAILS.** It keeps the whole-network gradient-flow
  chart and now also hosts the relocated **Tensors** (raw numbers) and **PyTorch**
  (code) sections for the currently selected layer — reference material pulled out
  of the per-layer flow so the LAYER walkthrough stays a clean
  forward→backward→update story. With no layer selected, those two sections show
  "select a layer" guidance instead of erroring.

## [2.16.0] — 2026-06-30

### Added — Channel picker, backward heatmap, and linked zoom loupes
- **Pick a Conv/Pool channel.** 4-D heatmaps now carry a `◀ channel N of C ▶`
  stepper. It repaints the Compute heatmap to the chosen output channel and moves
  the trace onto it (keeping the same h,w cell), so every output pixel is
  selectable — not just channel 0. Mirrors how an output pixel's row/col picks the
  example/neuron for Linear.
- **The heatmap no longer blanks in Backward.** Flipping the Compute card to
  `Backward ◀` now shows a gradient heatmap — incoming `∂L/∂y` → outgoing `∂L/∂x`,
  painted in the gradient color — and clicking an `∂L/∂x` cell traces that input's
  gradient. (Forward stays `x → y`.)
- **Linked zoom loupes.** Hovering either heatmap pops a floating magnifier that
  scales the small grid up so single cells are readable on large (>10px) images.
  The two planes are **linked**: the hovered cell zooms in tight, and the partner
  loupe shows the **whole region that connects to it** — the K×K patch / pool
  window / input row that feeds a hovered output cell (outlined as a group), or the
  output pixel a hovered input lands on — so you see exactly what contributes.

### Changed
- Both heatmaps (input and output) are now hover-interactive for the value tip and
  loupe; clicking to trace remains output-only.
- **Hover shows the input ↔ output pair.** The tooltip now reads
  `x[…] = … → y[…] = …` for every layer — the hovered cell exact, the matching
  cell on the other plane — so `y = f(x)` is readable at a glance. Both pixels are
  highlighted on the heatmaps, so it works with the magnifier off too.
- **Magnifier is optional** via a "magnifier" toggle above the heatmaps; off keeps
  the highlight + paired values without the zoom panel.
- The hover tooltip clamps to the viewport (flips left/up at the edges) instead of
  overflowing off-screen.

### Fixed
- **Elementwise layers (ReLU, Sigmoid, BatchNorm…) now read the input on the same
  channel as the output.** Previously the input heatmap was locked to channel 0
  while the output showed the selected channel, so a 4-D ReLU viewed at channel ≥1
  appeared to violate `y = max(0, x)`. Input and output now track the same channel
  for 1:1 layers.
- **Clicking a new heatmap cell no longer jumps the inspector to the top.** The
  re-render now preserves the scroll position, so you can select pixel after pixel
  without the view leaping away from the cursor.
- Each heatmap now shows a **colorbar** labelled with that plane's own min → max.
  Cells are normalized per tensor (same as the flow strip), so equal values can
  read as different colors on x vs y — the bars make the scale explicit.
- The batched caption no longer calls a 2-D activation's columns "neurons"
  (that wording is Linear-only); other 2-D layers just say "each row is one example".

## [2.15.0] — 2026-06-30

### Added — Interactive activation heatmap: the visual ↔ math bridge
- **The Compute beat now leads with the layer's output as a clickable heatmap**,
  painted in the same colors as the top flow strip — so the picture you see and
  the math you read are the same object, stacked, instead of a strip up top and a
  ledger off to the side that look nothing alike.
- **Hover any output cell → its value** (`y[…] = …`) in a floating tooltip, zero
  clicks. **Click a cell → the ledger traces that exact neuron / pixel**, no more
  stepping the `◀ N of M ▶` selector to reach it. The traced cell is ringed, and
  the selector stays in sync.
- **Input → output, with the contributing patch.** The beat shows the input
  heatmap beside the output. For `Conv2d` / pooling the **K×K input patch** that
  feeds the traced pixel is outlined; for `Linear` the contributing input row is
  marked. Each grid is captioned **input (x)** / **output (y)** with **row · col
  index rulers outside** the image, and the patch cells carry their **fold-order
  number** inside, so the picture maps cell-for-cell onto the ledger rows.
  Selection boxes are **black edged in white** so they pop on the colored heatmap
  cells in either theme. As you **Play**, each input pixel lights up as its term
  folds into the running sum. Patch cells are numbered by **k** — the same index
  as the ledger's `x[k]` / `k` column — so the picture and the math share one
  index.
- **Every output pixel is selectable.** For a batched `Linear` output `[B,N]`,
  clicking an output pixel uses its **row as the batch example** and its **column
  as the neuron**, and the ledger now traces *that* example (`y[e,j] = x[e]·W[j]
  + b[j]`), lighting the matching **input row e**. The output ring marks the
  single pixel; the colors still match the flow-strip thumbnails.
- **One box around the whole contributing group.** The input region is now
  outlined by a *single* black box around the group (the input row for `Linear`,
  the K×K window for `Conv`) instead of a border on every pixel; cells keep their
  `k` number and the per-term Play highlight inside the box. For element-wise layers (activations, etc.) the output ring instead
  follows playback, so the moving pixel is the value being computed.
- Pure cell↔unit mapping (`cellToUnit` / `unitToCell`) is unit-tested; the bridge
  only binds in the forward direction, where the output heatmap matches the trace.

## [2.14.0] — 2026-06-30

### Changed — Inspector redesign: one walkthrough, one color language
- **Six inspector tabs collapse to two.** The old TRACE / TENSORS / MAPS / CODE /
  OPTIM / NETWORK bar fractured a single layer's story across six siblings. It's
  now **Layer** and **Model**. The Layer tab is one top-to-bottom walkthrough of
  the selected layer — *Compute → Feature maps → Backward → Update → Tensors →
  PyTorch* — and the Model tab holds the whole-network gradient flow.
- **Every beat is collapsible and starts collapsed**, so the panel opens as a
  clean table of contents of the layer's story; expand the beat you want. Feature
  maps and the compute ledger render correctly even while their beat is folded.
- **The optimizer is now the traceable "Update" beat.** It sits right after
  Backward in the same flow: pick the rule, see it applied, and watch *this*
  layer's `∂L/∂θ` become a real weight change `θ → θ′`. No more separate OPTIM tab
  that echoed the trace.
- **One color = one meaning.** Purple was doing double duty — both the "weights"
  role color *and* the UI accent for active tabs, focus, hover and selection. All
  chrome now uses a neutral graphite accent, so the five role hues (blue = shape,
  green = data, **purple = weights**, amber = gradients, red = loss) appear only
  on data. The walkthrough's left rail is tinted by the role each beat concerns
  (green builds activations, amber is the gradient, purple is the weight update).
- **More readable text** — the muted label color was darkened to clear the
  small-text contrast floor in both themes.

### Added — Collapsible panels & a tidier sidebar
- **Hide either side panel.** Toggle the layer sidebar and the inspector from the
  canvas toolbar; an edge handle reopens a collapsed panel. State persists across
  reloads.
- **Layer Library is filterable and grouped.** A filter box jumps to a layer by
  name, and each category (Core / Conv / Activation / …) is a collapsible header.

## [2.13.0] — 2026-06-29

### Added — Stages + Repeat block (chain a model into the next pass)
- **Repeat a block onto the end as a new stage.** A new `⟳ Repeat block` button
  in the canvas toolbar clones a run of layers and stamps a fresh copy on the end,
  re-dimensioned so it *chains*: the copy's input is pre-filled to the network's
  current output width, and you set the new output width. Build a deep stack —
  `128→64`, then `64→32`, then `32→16` — by repeating the same `Linear → ReLU`
  block three times instead of hand-adding every layer. Pick the exact range to
  repeat (`from layer … to layer …`); norm layers inside the block (BatchNorm1d /
  InstanceNorm2d) automatically follow the new width.
- **Stages make the data flow read as a pipeline.** Layers now carry an optional
  stage id; once a network has more than one stage, the canvas shows `STAGE n`
  dividers, each annotated after a run with that stage's `[in] → [out]` shape —
  so you can see one stage's output feeding the next. The forward + backward pass
  still flows straight through every layer end-to-end (one ▶ Run covers all
  stages, and you can step each layer as before); stages are a grouping, not a
  break in the graph.
- **Stages survive restore and show up in exported code.** Changelog snapshots
  keep stage grouping, and `Export PyTorch` emits `# ── stage N ──` dividers in
  the generated `nn.Sequential` so the chaining is visible where you paste it.

## [2.11.0] — 2026-06-19

### Changed — Every layer is now truly traceable, forward and backward
- **Conv2d plays as a real dot product.** Instead of a meaningless "value stream"
  that admitted its own positions didn't line up, a conv output pixel now traces
  honestly: pick an output pixel with `◀ ▶` and Step through `W·x` over the input
  patch (channels × the k×k window), accumulating in Σ down to `+ bias`. Padding
  taps are shown as `∅` and count as 0. Backward works the same way — pick an
  input pixel and watch its gradient gather `δ` from every output pixel that used
  it, each times the kernel tap that linked them. Both directions are verified by
  tests to reconstruct the exact forward output / input gradient.
- **MaxPool / AvgPool play their windows.** Max-pool steps a running *max* across
  the k×k window; avg-pool builds the sum then divides by k². Backward shows the
  routing rule per input pixel — max-pool gives `δ` only to the winner (0 to the
  rest), avg-pool spreads `δ ÷ k²` evenly.
- **Flatten / Dropout / Add / BatchNorm trace as 1:1 maps**, walking input → output
  value by value, with backward passing the gradient through element by element.
- **The Forward / Backward toggle now appears on every layer** that ran a backward
  pass, not just Linear and four activations.

### Fixed — Less clutter, no wrong numbers
- **The equation appears exactly once.** The compute card no longer repeats the
  formula already shown in the hero above it; its header now just names what's
  being traced right now (e.g. `tracing y[2,3,4]`).
- **Removed the misleading "at element 0" line.** For Conv it implied
  `y[0] = b[0] + x[0]·W[0]` — but a conv output is a *sum of many* products. The
  real, correct per-term numbers now live in the interactive ledger instead.
- **The backward player wears the gradient hue** so the direction you're watching
  is obvious at a glance.

## [2.10.0] — 2026-06-19

### Added — Backward is playable too
- **The compute card has a Forward / Backward toggle.** Backward is no longer a
  static wall of equations — for Linear and the element-wise activations you can
  now *play* it: the same vertical ledger traces how `∂L/∂x` is built. For Linear
  it's a dot product over the OUTPUT neurons — `δ[i]` (the gradient arriving from
  the next layer) times column `j` of `W` — accumulating in an amber Σ down to
  `∂L/∂x[j]`. The line selector picks which input's gradient to trace. The formal
  Backward phase (equations, gradient tensors, chain rule) stays as collapsed
  reference.
- **The default network is now labelled.** On open the app loads the MLP example;
  the Examples dropdown now shows which example is live (and reads blank/"custom"
  once you hand-edit), so it's clear what you're looking at.

### Fixed
- **CODE tab is legible again.** The code panel is a dark editor in both themes;
  it now sets its own light text and dark-bg-friendly syntax colors instead of
  inheriting the light theme's dark text (which was invisible on the black panel).

### Added — MAPS tab + example descriptions
- **Spatial maps moved to their own MAPS tab**, separate from TENSORS, so numbers
  and pictures each get a clean, full-width home.
- **Loading an example now describes what it built** in the status bar (name +
  the full layer chain), so it's clear an example is a real multi-layer network.

### Added — TENSORS tab
- **Raw tensors and spatial maps moved to their own TENSORS tab**, out of the
  teaching flow. They render expanded there (easy to read) instead of buried
  behind collapsed sections in the Trace. The Trace now ends with a pointer to
  the tab.

### Changed — Backward reads as a flow
- **The Backward phase now explains the direction.** A plain-English note spells
  out that backprop runs in reverse: `∂L/∂y` arrives from the downstream layer
  (nearer the loss), the layer applies its local slope `∂y/∂x`, and `∂L/∂x` is
  handed to the upstream layer — *becoming its* `∂L/∂y`. The two gradient
  readouts are now labelled with the actual neighbour layer names (① arrives
  from… / ② handed to…).
- **Tiny gradients are readable.** Gradient values now use exponent notation
  (`1.2e-7`) instead of rounding to a wall of `0.00000`, and each readout shows
  the mean magnitude — flagged as "nearly vanished" when it's ~0.

### Changed — Compute trace is now a vertical ledger
- **The term-by-term compute view is a vertical ledger** instead of three rows of
  cells that ran off the right edge. Each row is one term `k` with its `x[k]`,
  `W[i,k]`, product, and a running **Σ so far** column — press Step/Play and watch
  the cumulative sum build down to `+ b` and the final `y[i]`. No horizontal
  overflow, and the accumulation is finally visible.
- **Shows where the numbers come from.** Above the ledger, the two source vectors
  are printed — `x` (the previous layer's output) and `W[i]` (row `i` of the
  weight matrix) — so the ledger visibly pulls `x[k]` and `W[i,k]` from them. The
  auto-scroll was also fixed so the first term (`k = 0`) no longer hides behind
  the sticky header.

### Changed — Tensors and Maps are separate phases
- **Split the old "Data" phase into Tensors and Maps.** Raw numeric readouts
  (in · out · W · b) live under **Tensors**; the heatmaps, feature maps,
  receptive field, and distribution live under **Maps** — both collapsed by
  default — so the numbers and the pictures no longer crowd each other and you can
  open just the one you want. The final prediction banner sits above the phases,
  always visible.

### Added — Trace any output line
- **The compute card can trace any neuron, not just neuron 0.** A `line ◀ y[i] ▶`
  selector in the card header walks the output index; the equation, the weight
  row `W[i,k]`, the running sum, and the inline element values all retrace for the
  chosen line. Run the whole network, then inspect just the line or two you care
  about — value by value, with Play/Step. The traced line resets to 0 when you
  move to another layer.

### Changed — Stronger contrast, peeked tensors
- **Role colors are now tuned for text contrast.** The four hues were deepened
  and the numbers bolded so they're legible on the light panels (≥5:1 contrast,
  ≥7.5:1 on dark) instead of washing out.
- **Tall tensors collapse to a peek.** An expanded tensor now shows a couple of
  rows with a `show all N rows ▾` toggle, so opening the Data phase no longer
  drops a wall of numbers on you.

### Changed — One color = one meaning, and a foldable Trace
- **Unified the text color language.** Across the whole Trace, every colored
  symbol and number now follows a single rule — **blue = shape, green = data
  (activations x · y), purple = weights (W · b), amber = gradients (∂L)**, with
  red reserved for loss/error. This removes the old cross-context clashes where
  the same hue meant different things in different places:
  - Input `x` and output `y` are both **data** (green) now, instead of input
    being blue (which collided with shape) and output green (which collided with
    positive values).
  - **Bias `b`** is colored as a weight (purple), no longer amber like gradients.
  - **Both shapes** in the shape-flow row are blue; the output shape is no longer
    tinted green as if it were data.
  - **Tensor numbers take the color of their block's role** rather than their
    sign, so red never means "negative" — it stays the loss/error color, matching
    the heatmaps where red means "high". Sign is shown by the minus glyph;
    near-zero values dim out.
  - Chain-rule and gradient readouts are consistently amber.
- **A pinned color key** at the top of the Trace teaches the four-role language at
  a glance.

### Added — Collapsible trace phases + color-coding by function
- **The Trace folds into named phases** — Forward · Data (tensors & maps) ·
  Backward · Notes — each collapsible with a caret. Your open/closed layout is
  remembered as you step between layers, so you can hide the parts you don't need
  and focus on how the calculation flows. Only **Forward** is open by default;
  Data, Backward, and Notes start collapsed.
- **Values inline with the equation.** Right under the forward equation, an
  "at element 0" line binds each symbol to its real number — e.g. `b[0]`, `x[0]`,
  `W[0,0]` → `y[0]` — colored by role. Reading "… + b[0]" you now see b[0]'s value
  on the spot instead of scrolling down to the bias tensor far below.
- **Color-coded by layer function.** The selected layer's category (Core,
  Activation, Conv, Normalization, …) shows as a colored chip in the position
  banner and tints each phase's left stripe. The network filmstrip now carries a
  matching category dot per stage, so the whole computation reads by function at a
  glance. These category colors live only on chips, dots, and stripes — never on
  numbers — so they never compete with the math color language.

## [2.9.0] — 2026-06-18

### Changed — Light theme + single-flow traceable inspector
- **Light theme is now the default.** A clean light palette replaces the previous
  dark-only design. The header carries a ☀ / ☾ toggle that switches between light
  and dark; the choice persists across reloads via `localStorage`.
- **Inspector replaced with a single linear Trace view.** The five separate
  TENSOR / MATH / PYTORCH / ∇GRAD / ∇FLOW tabs are gone. In their place is one
  continuous **Trace** view that flows top-to-bottom: position banner → forward
  pass (numbers and visuals) → backward pass → worked numeric example. Two
  reference segments — **Code** (PyTorch export) and **Network** (gradient-flow
  chart) — are reachable via a Trace · Code · Network toggle at the top of the
  inspector, so nothing is lost.
  - **Provenance labels** on the worked-example section (`input ← prev layer` /
    `output → next layer`) make the data-flow direction explicit without requiring
    you to jump between tabs.
- **Test harness repointed at `app.js`.** The test runner now imports pure-logic
  functions directly from `app.js` instead of the old HTML-embedded script block.

## [2.8.0] — 2026-06-18

### Changed — Decramp the inspector and make the MATH tab read as one computation
- **The inspector panel is now resizable.** Drag its left edge to trade canvas
  space for reading room (340–720px); double-click the handle to reset. The width
  persists across reloads. This is the main fix for the cramped 390px column.
- **MATH tab redesigned into one forward-computation unit.** The forward equation
  is now a hero block, and the **Watch it compute** player sits flush beneath it
  under the header "The equation, on this layer's numbers" — so the relationship
  between the symbols and the animated number grid is explicit rather than implied.
  - The player's grid rows carry color-keyed labels (`x` input · `W` weights ·
    `b` bias · `y` output) that match the colors in the indexed equation shown
    directly above them, so you can trace each symbol to its row of numbers.
  - Cells, controls, and the running-sum readout were enlarged and given clearer
    active/done states and a result panel.
- **Refactor: CSS and JS extracted** from `tensor_trace.html` into `styles.css`
  and `app.js`. No behavior change; the markup just links them.
- **Tighter visual hierarchy** across all inspector tabs: more consistent section
  rhythm, breathing room, and a chip-style shape-flow row.

## [2.7.0] — 2026-06-18

### Added — Watch the math happen + make input modes legible against the examples
- **"Watch it compute" panel on the MATH tab.** The math is no longer text-only.
  A new number grid lays the *actual* values out as cells with a **Play / Step ›
  / Reset** control that walks a highlight through the computation and shows a
  live running result:
  - **Linear** renders the neuron-0 dot product — input row `x[k]`, weight row
    `W[0,k]`, and the `x[k]·W[0,k]` products — and accumulates them term by term,
    then adds `b[0]` to land exactly on output `y[0]`. Wide layers (>16 in-features)
    fold the remaining taps into a single `+N…` cell so the final number stays exact.
  - **ReLU / LeakyReLU / Sigmoid / Tanh / Softmax** step element by element,
    showing `y[i] = f(x[i])` for each cell.
  - Every other layer (Flatten, pooling, conv, norms) gets a generic input→output
    value scan.
- **Input modes now say whether they fit the loaded example.** A hint line under
  **Random / Image / Shape** explains what each mode feeds and flags compatibility
  with the current network's first layer: **Image** (which only ever makes a 4-D
  `[1,C,H,W]` tensor) is dimmed and warns when the network starts with a `Linear`
  layer, and points you at the conv-style examples instead. Tooltips were added to
  all three mode buttons, and every **Example** preset now reads as "uses Random,
  so the preset shape already lines up."

## [2.6.0] — 2026-06-18

### Added — Merge the Phase 4/5 branch with the readout/walkthrough branch
This release integrates two parallel feature lines into a single build: the
prediction-readout / worked-example / layer-walkthrough work (2.3.0–2.5.0 below)
plus the advanced-tools and branching work that had been developed independently.

- **Residual `Add` (skip-connection) layer + ResNet preset.** A new "Merge" layer
  adds a tapped skip-source activation element-wise onto the current tensor; the
  backward pass routes the gradient down **both** paths. A "ResNet" preset builds a
  basic block out of the box, skip spans get an amber left rail with `⊕`/`↱` badges,
  and PyTorch export emits an explicit residual `forward()` instead of a flat
  `nn.Sequential`.
- **Phase 4 advanced tools.** PyTorch architecture **export** (runnable `nn.Module`
  rebuilt from the canvas), the **∇ FLOW** gradient-flow heatmap (log-scale, with a
  vanishing/exploding diagnosis), a Conv/pool **receptive-field** visualizer, and
  input-vs-output **activation-distribution** histograms.

### Changed
- Test suite combines both branches' additions; see `tests/run-tests.mjs`.

## [2.5.0] — 2026-06-18

### Added — Read the final output, connect the tabs, more architectures
- **Final-output / prediction readout.** The network's last layer is now decoded
  into a plain answer instead of a bare tensor: *"Predicted class 3 — 72%
  confidence"* for a softmax, *"class 3 (score 2.05)"* for raw logits, a
  positive/negative call for a single sigmoid, or the scalar loss for a loss
  layer. It appears as a banner atop the TENSOR tab and the walkthrough's final
  stage, plus a 🎯 chip in the status bar.
- **Worked numeric example bridges Tensor ↔ Math ↔ Grad.** The MATH and GRAD tabs
  now plug the layer's *actual* numbers into the equation — e.g. for Linear,
  `y[0] = b[0] + W[0,0]·x[0] + … = 2.05`, then the matching `∂L/∂x[0]`. A caption
  states outright that the y-value is element 0 of the Output Tensor and the
  gradient is element 0 of the Grad tab: same numbers, three views. Detailed
  forms for Linear, ReLU/LeakyReLU and the activations; a value-linking fallback
  for the rest. Cross-tab links explain how each view feeds the next.
- **More prebuilt architectures.** The three preset buttons are now an **Examples**
  dropdown with seven archetypes: Linear classifier, MLP, Autoencoder, CNN,
  Deep CNN (2 conv blocks), GAN discriminator, and GAN generator (BatchNorm +
  Tanh output).

### Fixed
- The MATH (equation) and GRAD (chain-rule) boxes no longer overflow their
  panel — long equations now wrap or scroll horizontally instead of spilling.

## [2.4.0] — 2026-06-18

### Added — Walk the data flow and learn what each layer *is*
- **Layer walkthrough lightbox.** Clicking any tile in the top data-flow
  filmstrip now opens a large, enlarged view of that stage and lets you step
  through the entire pipeline with ◀ Prev / Next ▶ or the ← / → arrow keys (Esc
  to close). The filmstrip thumbnails were too small to read and only selected a
  node — now you can actually enlarge them and flip through the transformation.
- **Concept cards — "what is this layer?"** Each walkthrough stage pairs the big
  picture with a teaching-level explanation that answers the questions the
  side-panel stats don't: *what it is*, *what it does*, *what you're looking at*,
  and *what you can change*. Covers the input plus every layer type (ReLU,
  Flatten, Conv2d, Linear, pooling, norms, activations, losses, …). The final
  Linear layer is called out as the class-score head.
- The walkthrough keeps the side panel in sync with the stage you're viewing, and
  the global arrow-key shortcuts now defer to whichever modal is open.

## [2.3.0] — 2026-06-18

### Added — Make the visuals legible, not just present
- **Click-to-zoom lightbox.** Clicking any heatmap — a Conv feature map, the
  input spatial view, a Linear activation map, or a weight matrix — now opens a
  large, crisp (pixelated) enlargement with its full min/max/mean/zeros readout
  and the colormap legend. Press Esc or click outside to dismiss. This replaces
  the old in-panel "expand to 220px" tap, which never got big enough to read.
- **Linear layers are now visual.** The TENSOR tab renders two new heatmaps for
  a Linear layer: an *Output Activation Map* (one cell per output neuron) and the
  *Weight Matrix W* (rows = neurons, columns = input features, red = strong
  positive weight, blue = strong negative). Seeing W as an image is the clearest
  answer to "what is this layer actually doing?" The narrative now points at it.
- **Activation maps for every 2-D output.** BatchNorm1d, Softmax, and any other
  layer that emits a `[B, N]` tensor get the same Output Activation Map strip, so
  they're no longer just a wall of numbers.

### Changed — The colors finally have a key
- **Colormap legend everywhere.** Spatial views and the new heatmaps now carry a
  blue→green→red gradient bar with low→high labels and a plain-English note: each
  tile is scaled to *its own* min…max, so color shows the relative pattern.
- **"All blue" is explained.** A constant channel (a dead Conv map, a zeroed
  BatchNorm output) has no range to color, so it paints one flat hue — previously
  a silent mystery. Flat slices are now tagged `flat` on the tile and called out
  explicitly in the zoom view, so you know it's a constant, not a rendering bug.

## [2.2.2] — 2026-06-18

### Changed — Clearer tensor readouts
- The numeric tensor blocks now lead with a plain-English header instead of a
  bare `shape [..] | N elements`: e.g. `[1 × 2 × 19 × 30] — 4-D feature map ·
  batch × channels × height × width · 1,140 values`. Vectors, 2-D batches, and
  weight tensors get their own axis names (weights read `out × in × kₕ × kᵥᵥ`).
- For 4-D activations, an italic note explains that the printed numbers are only
  a peek (batch 0, first few channels) and points to the spatial heatmaps below —
  so a terse `[0.00000, …]` dump is no longer mistaken for the whole story. The
  note is suppressed for weight tensors, which have no heatmap.

## [2.2.1] — 2026-06-18

### Changed — Follow-ups on the 2.2.0 build-flow features
- **TENSOR tab now reads in data-flow order:** the *Input Spatial View* renders
  above the *Output Feature Maps* (input → output, top to bottom), and both labels
  carry their shape. Previously the output maps sat above the input view.
- **Filmstrip tiles are larger** (~80px long edge, was ~48px) with bigger
  name/shape labels, so the across-layer view is actually readable.

### Added
- **Slideshow stepping.** ← / → (and ↑ / ↓) step through the layers when you're
  not typing in a field; the active filmstrip tile scrolls itself into view. Click
  any tile to jump in, then arrow through.
- **Run shortcut + auto-run.** Shift+Enter (or Ctrl/Cmd+Enter) runs the forward +
  backward pass from anywhere — Jupyter-style — committing any pending param edit
  first. A new toolbar "⟳ Auto-run" toggle re-runs automatically (debounced) after
  any add / remove / reorder / param change, so you don't keep clicking Run.

## [2.2.0] — 2026-06-18

### Added — Build-flow & comprehension improvements
- **Drag to reorder + drop-to-insert.** Once you have an architecture, dragging
  is no longer add-to-end only. Every node now has a `⠿` grip you can drag to
  reorder layers, and dropping a palette layer shows a live insertion line so it
  lands exactly where you point — between existing nodes, not just at the bottom.
  New `moveLayer()` plus an `addLayer(type, pos)` insertion position back this;
  `canvasInsertIndex()` resolves the pointer to a slot. (Single-canvas mode;
  comparison mode is unchanged.)
- **Next-layer guidance.** A "suggested next layer" bar under the canvas proposes
  the layers that usually come next — shape-aware (it knows whether you're holding
  a 4-D feature map or a 2-D vector) — each chip carries a one-line *why* and adds
  the layer on click. It also warns about what would break, e.g. "a Linear layer
  can't take this 4-D tensor — add a Flatten first." The decision core
  (`suggestNextFor`) is pure and unit-tested.
- **Data-flow filmstrip.** After a run, a horizontal strip across the top of the
  canvas shows the tensor as it enters and exits *every* layer — the input image
  (in RGB), then a thumbnail at each stage with its shape — so you can watch the
  image transform end-to-end instead of only inside one selected layer. Click any
  tile to jump the inspector to that layer; the selected tile highlights.

### Changed
- Test suite grows to 57 tests (was 45): `suggestNextFor` is exercised across the
  empty / spatial / dense / terminal regimes, plus de-dup and cap behavior.

## [2.1.0] — 2026-06-18

### Added — Phase 3 (Comparison / what-if engine)
- **Comparison Mode (Feature B).** A new "⑂ Fork to Compare" button (in the canvas
  toolbar, once a network exists) clones the current network — weights and all —
  into a second slot and splits the canvas into two columns: **Slot A** (accent
  purple, left) and **Slot B** (value green, right). Edit a parameter in Slot B,
  hit **▶▶ Run Both**, and the inspector's TENSOR tab becomes a side-by-side
  comparison:
  - A stats table (out shape, mean activation, std, dead-neuron %, param count)
    with a ΔDIFF column; rows that differ meaningfully are highlighted amber.
  - The two slots' output tensors rendered next to each other, plus — for 4D
    tensors — their feature-map heatmaps and input spatial views side by side,
    and each slot's own plain-English narrative blurb under its column.
  - A "changed: …" banner calling out exactly which params differ.
  - "Exit Compare" returns to a single canvas, keeping Slot A and discarding B.
  - Implemented with a swap model: the active slot always lives in the existing
    `network`/`trace`/`currentStep` globals, so every single-network code path is
    untouched; the inactive slot is parked in `slots[]` and swapped in on demand.
- **Quick-compare presets.** A "⚡ Quick compare…" dropdown forks the network and
  applies a common A/B change to Slot B in one click: *stride 1 vs 3*, *kernel 3
  vs 5*, *dropout 0 vs 0.5*, *BN on vs off*, *ReLU vs LeakyReLU*. Each pick resets
  Slot B to a fresh clone of Slot A first, so successive picks don't stack (e.g.
  choosing stride then kernel no longer leaves both changes applied).
- **Live parameter shape preview (item 10).** As you type into a layer's param
  input, an inline preview shows the resulting output shape and learnable-param
  count *before* re-running — pure shape arithmetic via a new `predictShape()`.

### Changed
- Test suite grows to 45 tests (was 36): `predictShape` is exercised across
  Linear / Conv2d (stride + padding) / Pool / Flatten / pass-through / null-input.

## [2.0.1] — 2026-06-18

### Changed
- Internal cleanup of the Phase 2 code (no behavior change): extracted a shared
  `buildNetwork(specs)` primitive used by both PyTorch import and changelog
  restore (removing duplicated merge-defaults → makeWeights → push loops);
  collapsed the duplicate `renderChannelCanvas` paint on tile-expand into a
  single call with size parameters; simplified `parseVal` and the
  `renderChangelog` empty-state branch.

## [2.0.0] — 2026-06-18

### Added — Phase 2 (Workflow)
- **PyTorch Import (Feature A).** New "Import PyTorch" button opens a modal where
  you can paste an `nn.Sequential`, a Module `__init__` body, or a bare layer
  list and have it parsed into the canvas.
  - Balanced-paren parser handles nested tuples (`kernel_size=(3, 3)`), keyword
    and positional args, and integer arithmetic in sizes (`32 * 14 * 14`).
  - Pooling `stride` defaults to `kernel_size` (matching PyTorch).
  - `nn.Sequential` / `nn.ModuleList` containers are descended into; `BatchNorm2d`
    maps to the closest available `BatchNorm1d`.
  - Unsupported layers (e.g. `nn.MultiheadAttention`) are skipped and reported in
    a warning banner instead of failing the whole import.
- **Changelog + Undo (Feature C).** Collapsible panel at the bottom of the left
  sidebar logs every meaningful action (layer add/remove, param change, run,
  preset load, import, clear) with a timestamp. Click any entry to restore the
  network architecture + params to that state (weights re-initialized).
- **Spatial viewer rewrite.** Feature-map tiles now size to a ~96px target
  (fixing the 1px-canvas bug for larger inputs), show per-channel stats
  (mean, % zeros, min/max), include a 20-bin activation histogram, and expand to
  a large view on click.

### Added — Project infrastructure
- Zero-dependency test runner (`tests/run-tests.mjs`, `npm test`) that extracts
  the pure logic (PyTorch parser + spatial-viewer stats) from the HTML and
  asserts against it. 36 tests at introduction.
- In-app version badge in the header, sourced from `APP_VERSION`.
- This `CHANGELOG.md` and a `package.json` test script.

## [1.1.0] — Phase 1 (Understanding)

### Added
- Per-layer plain-English narratives in the inspector, computed from live stats.
- Parameter-effect tooltips (`?` popovers) for every parameterized layer.
- Tensor shape labels on the connector lines between nodes, with transition tags
  (flatten / downsample / channel expand).
- Dead-neuron / saturation / degenerate-BatchNorm warning badges on nodes.

## [1.0.0] — Initial

### Added
- Single-file browser tool: drag-and-drop network builder with a real JS forward
  and backward pass (no libraries).
- Layer library: Linear, ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, Flatten,
  BatchNorm1d, Dropout, Conv2d, MaxPool2d, AvgPool2d, CrossEntropyLoss, MSELoss.
- Random / image-upload / manual-shape inputs, feature-map heatmaps, and the
  MLP, CNN, and GAN-D presets.

[2.6.0]: #260--2026-06-18
[2.5.0]: #250--2026-06-18
[2.4.0]: #240--2026-06-18
[2.3.0]: #230--2026-06-18
[2.2.2]: #222--2026-06-18
[2.2.1]: #221--2026-06-18
[2.2.0]: #220--2026-06-18
[2.1.0]: #210--2026-06-18
[2.0.1]: #201--2026-06-18
[2.0.0]: #200--2026-06-18
[1.1.0]: #110--phase-1-understanding
[1.0.0]: #100--initial
