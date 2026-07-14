# TensorTrace

**[Open TensorTrace](https://mikylab.github.io/tensorTrace/)**

TensorTrace is a browser tool for seeing exactly what a neural network does to its numbers. You build a network by dragging layers onto a canvas, hit **Run**, then step through it one layer at a time. Each step shows the real tensor values going in and out, the equation, a worked numeric example on the actual numbers, the equivalent PyTorch code, the gradient flowing back, and a plain English explanation of what that layer just did.

It runs entirely in your browser. No install, no backend, no accounts, and no data leaves your machine, because all of the math is computed in plain JavaScript.

## Getting started

1. Open the [live app](https://mikylab.github.io/tensorTrace/).
2. Pick an **Example** from the dropdown (start with MLP or CNN), or drag layers from the palette onto the canvas to build your own.
3. Click a layer to edit its parameters, such as input and output size, kernel, or stride. Shapes are validated as you go, so you see immediately if two layers don't fit together.
4. Press **Run** to push a tensor through the network.
5. Use the step controls, or click any layer, to walk the forward pass one layer at a time. The inspector on the right follows along.

### The three tabs

- **LAYER**: the selected layer end to end, covering what it computes, a worked example on its actual numbers, its gradient, and the weight update it would receive.
- **DETAILS**: the whole model's gradient flow, plus the selected layer's raw tensors and its PyTorch code.
- **TRAIN**: fit the network on a real auto generated task and watch the loss and accuracy curves move.

### Things worth trying

- **Feed it an image.** Drop in a picture and watch it become a tensor and flow through a conv stack, with feature maps rendered at every layer.
- **Compare two networks.** Slot A and Slot B let you build two variants and put their traces side by side, for example with and without BatchNorm.
- **Break something on purpose.** Build a deep net with a saturating activation and watch the gradients vanish in the gradient flow view.
- **Change the optimizer.** SGD, Adam, AdamW, and RMSprop each trace a live θ′ = θ + Δθ update. "Apply step" actually mutates the weights, so you can re-run and see the loss move.
- **Bring your own model.** Paste PyTorch code (an `nn.Sequential`, a `Module.__init__`, or a plain list of layers) and TensorTrace will import it. Export works too, emitting a runnable `nn.Module`.

### Built in examples

Linear classifier, MLP, autoencoder, CNN, deep CNN, ResNet residual block, GAN generator and discriminator, classifier with CrossEntropyLoss, regression with MSELoss, and binary classifier with BCEWithLogitsLoss.

## Supported layers

Linear, Conv2d, MaxPool2d, AvgPool2d, Flatten, BatchNorm1d, InstanceNorm2d, Dropout, residual Add, activations (ReLU, LeakyReLU, Sigmoid, Tanh, Softmax), and losses (CrossEntropy, NLL, MSE, L1, SmoothL1, BCE, BCEWithLogits, KLDiv).

## Running it locally

There is no build step. Clone the repo and open `index.html` in a browser. `file://` works fine, and no server is needed.

```bash
git clone https://github.com/mikylab/tensorTrace.git
cd tensorTrace
npm test          # run the math and parser test suite (Node, no dependencies)
```

## How it's built

`index.html` for markup, `styles.css` for styling, and 21 ordered scripts under `js/`, loaded as plain classic `<script>` tags sharing one global scope. Zero dependencies: no framework, no bundler, no CDN. Every layer type is a self contained object in `LAYER_DEFS` with its own `forward` and `backward`, so adding a layer is a local change.

If you want to hack on it, `CLAUDE.md` documents the architecture and the (load bearing) testing conventions, and `CHANGELOG.md` tracks what has changed.
