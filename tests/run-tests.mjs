#!/usr/bin/env node
// ──────────────────────────────────────────────────────────────────────────
// TensorTrace test runner — zero dependencies, no build step.
//
// TensorTrace is a single self-contained HTML file. These tests extract the
// pure logic functions (the PyTorch import parser + spatial-viewer stats
// helpers) directly from the app's scripts and exercise them against fixed
// expectations. Run with:  node tests/run-tests.mjs
// ──────────────────────────────────────────────────────────────────────────
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const __dirname = dirname(fileURLToPath(import.meta.url));
// Logic lives in the js/ component files, loaded in source order by
// index.html (see docs/component-refactor-plan.md). The HTML's ordered
// <script src="js/..."> list is the single source of truth for load order, so
// we read that list and concatenate the files into one SCRIPT — reproducing the
// exact text the browser executes. Every extraction below (extractFunction /
// sliceConst / sliceBetween) then works on the concatenation unchanged; the
// only invariant is that section-header marker comments stay intact and that
// 20-pytorch-import.js is immediately followed by 21-shell.js (the PyTorch
// IMPORT → CHANGELOG + UNDO slice spans exactly that boundary).
const HTML = readFileSync(join(__dirname, '..', 'index.html'), 'utf8');
const scriptFiles = [...HTML.matchAll(/<script\s+src="(js\/[^"]+)"><\/script>/g)].map(m => m[1]);
if (scriptFiles.length === 0) throw new Error('no js/ component scripts found in index.html');
// Each component file ends in a newline, so joining with '' reproduces the
// original single-file text byte-for-byte (cat js/*.js == the old app.js).
const SCRIPT = scriptFiles.map(f => readFileSync(join(__dirname, '..', f), 'utf8')).join('');

// Slice the source text between two marker comments (inclusive of start).
function sliceBetween(start, end) {
  const a = SCRIPT.indexOf(start);
  const b = SCRIPT.indexOf(end);
  if (a < 0 || b < 0) throw new Error(`markers not found: ${start} / ${end}`);
  return SCRIPT.slice(a, b);
}

// Extract a top-level `function name(...){ ... }` by brace matching.
function extractFunction(name) {
  const sig = `function ${name}(`;
  const start = SCRIPT.indexOf(sig);
  if (start < 0) throw new Error(`function ${name} not found`);
  let i = SCRIPT.indexOf('{', start), depth = 0;
  const open = i;
  for (; i < SCRIPT.length; i++) {
    if (SCRIPT[i] === '{') depth++;
    else if (SCRIPT[i] === '}') { depth--; if (depth === 0) { i++; break; } }
  }
  return SCRIPT.slice(start, i);
}

// Slice a top-level const from its keyword to the given closing token. Object
// and array literals aren't functions, so brace-matching doesn't apply.
const sliceConst = (name, close) => {
  const a = SCRIPT.indexOf(name);
  const b = SCRIPT.indexOf(close, a) + close.length;
  return SCRIPT.slice(a, b);
};

// The whole PyTorch-import block is pure at definition time (its DOM-touching
// functions are never called here), so we can eval it wholesale.
const importBlock = sliceBetween('//  PYTORCH IMPORT', '//  CHANGELOG + UNDO');
const statsHelpers = [extractFunction('channelStats'), extractFunction('histBars')].join('\n');
const compareHelpers = [
  extractFunction('predictShape'),
  extractFunction('shapeError'),
  extractFunction('chainShape'),
  extractFunction('patchCrop'),
  extractFunction('rowsOf'),
  extractFunction('softmaxRows'),
  extractFunction('layerNormFwd'),
  extractFunction('layerNormBwd'),
].join('\n');
// Attention math (pure, top-level in 01-core.js).
const attnHelpers = [
  extractFunction('headSlice'),
  extractFunction('headUnslice'),
  extractFunction('sdpaForward'),
  extractFunction('sdpaBackward'),
  extractFunction('attnDimError'),
  extractFunction('attnHeadSuggest'),
  extractFunction('sinusoidTable'),
  extractFunction('patchIndex'),
  sliceConst('const TOKEN_VOCAB', '];'),
  extractFunction('tokenizeSentence'),
].join('\n');
const guidanceHelpers = extractFunction('suggestNextFor');
const themeHelpers = [extractFunction('nextTheme'), extractFunction('initialTheme')].join('\n');
// Phase 4 pure logic: PyTorch export, receptive field, distributions.
const phase4Helpers = [
  // LOSS_LAYERS const is referenced by layerCtor/exportPytorch
  SCRIPT.slice(SCRIPT.indexOf('const LOSS_LAYERS'), SCRIPT.indexOf('const LOSS_LAYERS') + SCRIPT.slice(SCRIPT.indexOf('const LOSS_LAYERS')).indexOf(';') + 1),
  extractFunction('layerCtor'),
  sliceConst('const ATTN_HELPERS', '};'),
  extractFunction('ATTN_HELPER_SRC'),
  extractFunction('exportPytorch'),
  extractFunction('receptiveField'),
  extractFunction('distBins'),
  extractFunction('gradFlowData'),
  extractFunction('optimStepCompute'),
].join('\n');

// Stages + repeat-block pure logic (model chaining). The two DIM/WIDTH consts
// are object literals; sliceConst (above) slices each from its keyword to the
// closing brace.
const stagesHelpers = [
  sliceConst('const DIM_KEYS', '};'),
  extractFunction('dimKeys'),
  sliceConst('const WIDTH_KEYS', '};'),
  extractFunction('stageOf'),
  extractFunction('maxStage'),
  extractFunction('widthBefore'),
  extractFunction('blockDims'),
  extractFunction('redimBlock'),
  sliceConst('const SKINNY_PARAMS', '};'),
  sliceConst('const SKINNY_PARAM_FMT', '};'),
  extractFunction('skinnyLabel'),
].join('\n');

// Compute-heatmap cell↔unit mapping (the click bridge between picture and math).
const heatmapHelpers = [
  extractFunction('chwOf'),
  extractFunction('cellToUnit'),
  extractFunction('unitToCell'),
  extractFunction('chmChannels'),
  extractFunction('chmElementwise'),
  extractFunction('chmRange'),
].join('\n');

// TRAIN data engine: seeded PRNG + procedural dataset + accuracy (all pure).
// makeOverfitDataset reads the _dataSeed / _overfitTargetClass module globals, so the
// harness declares them and exposes a setter (see "Testing model" in CLAUDE.md).
const trainHelpers = [
  'var _dataSeed = 1, _overfitTargetClass = 0;',
  'function _setDataGlobals(seed, cls) { _dataSeed = seed; _overfitTargetClass = cls; }',
  extractFunction('mulberry32'),
  extractFunction('_gauss'),
  sliceConst('const _LOSS_KIND', '};'),
  extractFunction('makeDataset'),
  extractFunction('makeOverfitDataset'),
  extractFunction('batchAccuracy'),
  extractFunction('filmDownsample'),
  extractFunction('filmEligibleLayers'),
  extractFunction('overfitAutoLoss'),
  extractFunction('classPattern'),
].join('\n');

const harness = `
  ${importBlock}
  ${statsHelpers}
  ${compareHelpers}
  ${attnHelpers}
  ${guidanceHelpers}
  ${phase4Helpers}
  ${themeHelpers}
  ${stagesHelpers}
  ${heatmapHelpers}
  ${trainHelpers}
  return { parseVal, smartSplit, parseArgs, parsePytorch, ingestSymbols, channelStats, histBars,
           predictShape, shapeError, chainShape, patchCrop, rowsOf, softmaxRows, layerNormFwd, layerNormBwd,
           headSlice, headUnslice, sdpaForward, sdpaBackward, attnDimError, attnHeadSuggest, sinusoidTable, patchIndex, TOKEN_VOCAB, tokenizeSentence,
           suggestNextFor, PYTORCH_TO_LAYER, POSITIONAL_ARGS,
           layerCtor, exportPytorch, ATTN_HELPER_SRC, ATTN_HELPER_SRC, receptiveField, distBins, gradFlowData,
           optimStepCompute, nextTheme, initialTheme,
           dimKeys, stageOf, maxStage, widthBefore, blockDims, redimBlock, skinnyLabel,
           cellToUnit, unitToCell, chmChannels, chmElementwise, chmRange,
           mulberry32, makeDataset, makeOverfitDataset, _setDataGlobals,
           batchAccuracy, filmDownsample, filmEligibleLayers, overfitAutoLoss, classPattern };
`;

let api;
try {
  api = new Function(harness)();
} catch (e) {
  console.error('Failed to load functions from HTML:', e.message);
  process.exit(1);
}
const { parseVal, smartSplit, parseArgs, parsePytorch, ingestSymbols, PYTORCH_TO_LAYER, channelStats, histBars, predictShape, shapeError, chainShape, patchCrop, rowsOf, softmaxRows, layerNormFwd, layerNormBwd,
        headSlice, headUnslice, sdpaForward, sdpaBackward, attnDimError, attnHeadSuggest, sinusoidTable, patchIndex, TOKEN_VOCAB, tokenizeSentence, suggestNextFor,
        layerCtor, exportPytorch, ATTN_HELPER_SRC, receptiveField, distBins, gradFlowData,
        optimStepCompute, nextTheme, initialTheme,
        dimKeys, stageOf, maxStage, widthBefore, blockDims, redimBlock, skinnyLabel,
        cellToUnit, unitToCell, chmChannels, chmElementwise, chmRange,
        mulberry32, makeDataset, makeOverfitDataset, _setDataGlobals,
        batchAccuracy, filmDownsample, filmEligibleLayers, overfitAutoLoss, classPattern } = api;

// ── tiny assertion framework ──────────────────────────────────────────────
let passed = 0, failed = 0;
const fails = [];
function eq(actual, expected, msg) {
  const a = JSON.stringify(actual), e = JSON.stringify(expected);
  if (a === e) { passed++; }
  else { failed++; fails.push(`✗ ${msg}\n    expected ${e}\n    got      ${a}`); }
}
function ok(cond, msg) {
  if (cond) passed++; else { failed++; fails.push(`✗ ${msg}`); }
}
function approx(actual, expected, msg, tol = 1e-6) {
  if (Math.abs(actual - expected) <= tol) passed++;
  else { failed++; fails.push(`✗ ${msg}\n    expected ≈${expected}\n    got      ${actual}`); }
}

// ── parseVal ──────────────────────────────────────────────────────────────
eq(parseVal('3'), 3, 'parseVal int');
eq(parseVal('0.5'), 0.5, 'parseVal float');
eq(parseVal('True'), true, 'parseVal True');
eq(parseVal('False'), false, 'parseVal False');
eq(parseVal('None'), null, 'parseVal None');
eq(parseVal('32 * 14 * 14'), 6272, 'parseVal arithmetic');
eq(parseVal('(3, 3)'), 3, 'parseVal tuple → first elem');
eq(parseVal('  7 '), 7, 'parseVal trims');

// ── smartSplit ──────────────────────────────────────────────────────────
eq(smartSplit('1, 32, 3'), ['1', ' 32', ' 3'], 'smartSplit flat');
eq(smartSplit('1, 32, kernel_size=(3, 3)'),
   ['1', ' 32', ' kernel_size=(3, 3)'], 'smartSplit ignores nested commas');
eq(smartSplit(''), [], 'smartSplit empty');

// ── parseArgs ─────────────────────────────────────────────────────────────
eq(parseArgs('128, 64', ['in_features', 'out_features']),
   { in_features: 128, out_features: 64 }, 'parseArgs positional');
eq(parseArgs('1, 32, kernel_size=3, padding=1',
   ['in_channels', 'out_channels', 'kernel_size', 'stride', 'padding']),
   { in_channels: 1, out_channels: 32, kernel_size: 3, padding: 1 },
   'parseArgs mixed positional + keyword');
eq(parseArgs('p=0.5', ['p']), { p: 0.5 }, 'parseArgs keyword only');

// ── parsePytorch: nn.Sequential ────────────────────────────────────────────
{
  const src = `nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(256, 10),
  )`;
  const { layers, warnings } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Linear', 'ReLU', 'Dropout', 'Linear'], 'Sequential layer types');
  eq(layers[0].params, { in_features: 784, out_features: 256 }, 'Sequential Linear params');
  eq(layers[2].params, { p: 0.3 }, 'Sequential Dropout params');
  eq(warnings, [], 'Sequential no warnings');
}

// ── parsePytorch: Module __init__ with arithmetic + pooling stride default ──
{
  const src = `
    self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
    self.pool  = nn.MaxPool2d(2)
    self.fc1   = nn.Linear(32 * 14 * 14, 128)
    self.fc2   = nn.Linear(128, 10)`;
  const { layers } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Conv2d', 'MaxPool2d', 'Linear', 'Linear'], 'Module layer types');
  eq(layers[0].params,
     { in_channels: 1, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 },
     'Conv2d full params');
  eq(layers[1].params, { kernel_size: 2, stride: 2 }, 'MaxPool2d stride defaults to kernel_size');
  eq(layers[2].params.in_features, 6272, 'Linear in_features arithmetic resolved');
}

// ── parsePytorch: nested tuple kernel + bare list ──────────────────────────
{
  const { layers } = parsePytorch('nn.Conv2d(3, 16, kernel_size=(3, 3))');
  eq(layers[0].params.kernel_size, 3, 'tuple kernel_size collapses to scalar');
  eq(layers[0].params.in_channels, 3, 'tuple-arg call still parses positionals');
}
{
  const src = `nn.Linear(128, 64)
nn.BatchNorm1d(64)
nn.ReLU()
nn.Linear(64, 10)`;
  const { layers } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Linear', 'BatchNorm1d', 'ReLU', 'Linear'], 'bare list parses');
}

// ── parsePytorch: unsupported layers collected as warnings ──────────────────
{
  // MultiheadAttention/LayerNorm are supported now, so use two that still aren't.
  const src = `nn.Linear(10, 10)
nn.LSTM(10, 20)
nn.GRU(10, 20)`;
  const { layers, warnings } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Linear'], 'supported layer kept');
  eq(warnings, ['nn.LSTM', 'nn.GRU'], 'unsupported layers warned');
}

// ── parsePytorch: BatchNorm2d maps to BatchNorm1d ──────────────────────────
{
  const { layers } = parsePytorch('nn.BatchNorm2d(32)');
  eq(layers[0].type, 'BatchNorm1d', 'BatchNorm2d maps to closest available');
}

// ── parseVal / ingestSymbols: variable resolution ──────────────────────────
{
  const syms = ingestSymbols('def __init__(self, conv_dim=64, c_dim=5):', {});
  eq(syms, { conv_dim: 64, c_dim: 5 }, 'ingestSymbols reads constructor defaults');
  eq(parseVal('3 + c_dim', syms), 8, 'parseVal resolves variable in arithmetic');
  eq(parseVal('conv_dim * 2', syms), 128, 'parseVal resolves variable multiplication');
  eq(parseVal('unknown_var', syms), 'unknown_var', 'parseVal leaves unknown var as string');
}
{
  // plain assignment referencing an earlier-declared variable
  const syms = ingestSymbols('conv_dim = 32\ncurr_dim = conv_dim', {});
  eq(syms.curr_dim, 32, 'ingestSymbols chains assignments');
}

// ── parsePytorch: imperative layers.append with constructor-default vars ────
{
  const src = `
    def __init__(self, conv_dim=64, c_dim=5, repeat_num=6):
        layers = []
        layers.append(nn.Conv2d(3+c_dim, conv_dim, kernel_size=7, stride=1, padding=3, bias=False))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(conv_dim, conv_dim*2, kernel_size=4, stride=2, padding=1, bias=False))
        self.main = nn.Sequential(*layers)`;
  const { layers, warnings } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Conv2d', 'ReLU', 'Conv2d'], 'append-built layer types');
  eq(layers[0].params.in_channels, 8, '3+c_dim resolves to 8');
  eq(layers[0].params.out_channels, 64, 'conv_dim resolves to 64');
  eq(layers[2].params.out_channels, 128, 'conv_dim*2 resolves to 128');
  eq(warnings, [], 'append-built model parses without warnings');
}

// ── parsePytorch: InstanceNorm2d is a supported layer type ─────────────────
{
  eq(PYTORCH_TO_LAYER['nn.InstanceNorm2d'], 'InstanceNorm2d', 'InstanceNorm2d mapped');
  const { layers, warnings } = parsePytorch('nn.InstanceNorm2d(32, affine=True, track_running_stats=True)');
  eq(layers[0].type, 'InstanceNorm2d', 'InstanceNorm2d parses');
  eq(layers[0].params.num_features, 32, 'InstanceNorm2d num_features positional');
  eq(layers[0].params.affine, true, 'InstanceNorm2d keeps affine kwarg');
  eq(warnings, [], 'InstanceNorm2d not warned as unsupported');
}
{
  eq(layerCtor('InstanceNorm2d', { num_features: 16 }), 'nn.InstanceNorm2d(16, affine=True)',
     'layerCtor InstanceNorm2d');
}

// ── parsePytorch: unresolved dims get a placeholder + note ─────────────────
{
  const src = `
    def __init__(self, dim_in, dim_out):
        self.main = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(dim_out, affine=True),
            nn.ReLU(inplace=True))`;
  const { layers, warnings, notes } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Conv2d', 'InstanceNorm2d', 'ReLU'], 'residual-block layer types');
  eq(layers[0].params.in_channels, 64, 'unresolved dim_in → placeholder 64');
  eq(layers[0].params.out_channels, 64, 'unresolved dim_out → placeholder 64');
  eq(layers[1].params.num_features, 64, 'unresolved num_features → placeholder 64');
  eq(typeof layers[0].params.in_channels, 'number', 'placeholder is numeric so shapes compute');
  eq(warnings, [], 'unresolved dims are not unsupported-layer warnings');
  ok(notes.length === 3, 'one note per substituted dim');
  ok(notes.every(n => n.includes('→ using 64')), 'notes describe the substitution');
}

// ── parsePytorch: full class ordered by forward() (not source position) ─────
{
  // forward calls fc1 → relu → fc2, but __init__ declares them fc2 first. The
  // import must follow forward's call order, not the source order in __init__.
  const src = `
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc2 = nn.Linear(16, 4)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(8, 16)
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc2(x)`;
  const { layers } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Linear', 'ReLU', 'Linear'], 'class ordered by forward, not __init__ source order');
  eq(layers[0].params, { in_features: 8, out_features: 16 }, 'first forward call is fc1 (8→16)');
  eq(layers[2].params, { in_features: 16, out_features: 4 }, 'last forward call is fc2 (16→4)');
}

// ── parsePytorch: nested forward calls run inside-out ──────────────────────
{
  // self.fc2(self.relu(self.fc1(x))) executes fc1, relu, fc2 — the reverse of
  // the order the names appear textually.
  const src = `
class Net(nn.Module):
    def __init__(self):
        self.fc1 = nn.Linear(8, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 4)
    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))`;
  const { layers } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Linear', 'ReLU', 'Linear'], 'nested call reversed to true run order');
  eq(layers[0].params.in_features, 8, 'innermost call (fc1) emitted first');
}

// ── parsePytorch: functional ops in forward (F.relu, F.max_pool2d, view) ────
{
  const src = `
class Net(nn.Module):
    def __init__(self):
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.fc1   = nn.Linear(8 * 8 * 8, 10)
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = x.view(x.size(0), -1)
        return self.fc1(x)`;
  const { layers } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Conv2d', 'ReLU', 'MaxPool2d', 'Flatten', 'Linear'],
     'functional ReLU/MaxPool/view imported in forward order');
  eq(layers[2].params.kernel_size, 2, 'F.max_pool2d kernel parsed (tensor arg dropped)');
  eq(layers[2].params.stride, 2, 'F.max_pool2d stride defaults to kernel');
  eq(layers[4].params.in_features, 512, 'Linear dim arithmetic 8*8*8 resolved');
}

// ── parsePytorch: a submodule never called in forward is noted, not emitted ─
{
  const src = `
class Net(nn.Module):
    def __init__(self):
        self.fc1 = nn.Linear(8, 4)
        self.unused = nn.Linear(4, 4)
    def forward(self, x):
        return self.fc1(x)`;
  const { layers, notes } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Linear'], 'only the called submodule is imported');
  ok(notes.some(n => n.includes('unused')), 'uncalled submodule is noted');
}

// ── parsePytorch: a class WITHOUT forward still uses the flat source scan ────
{
  // No forward() → behaves exactly as before (source order), so Sequential /
  // __init__-only pastes are unaffected by the class path.
  const src = `
class Net(nn.Module):
    def __init__(self):
        self.a = nn.Linear(8, 16)
        self.b = nn.Linear(16, 4)`;
  const { layers } = parsePytorch(src);
  eq(layers.map(l => l.type), ['Linear', 'Linear'], 'no-forward class falls back to source order');
  eq(layers[0].params.out_features, 16, 'source-order first layer kept');
}

// ── channelStats ───────────────────────────────────────────────────────────
{
  // 2x2 channel: [0, 1, 2, 4] → mean 1.75, min 0, max 4, one zero
  const data = new Float32Array([0, 1, 2, 4]);
  const s = channelStats(data, 0, 2, 2);
  approx(s.mn, 0, 'channelStats min');
  approx(s.mx, 4, 'channelStats max');
  approx(s.mean, 1.75, 'channelStats mean');
  approx(s.zeroFrac, 0.25, 'channelStats zeroFrac');
}
{
  // channel offset: base picks the right slice
  const data = new Float32Array([9, 9, 9, 9, 0, 0, 0, 0]);
  const s = channelStats(data, 4, 2, 2);
  approx(s.mean, 0, 'channelStats respects base offset');
  approx(s.zeroFrac, 1, 'channelStats all-zero slice');
}

// ── histBars ───────────────────────────────────────────────────────────────
{
  const data = new Float32Array([0, 0, 1, 1]);
  const html = histBars(data, 0, 2, 2, 0, 1);
  const bars = (html.match(/class="hb"/g) || []).length;
  eq(bars, 20, 'histBars emits 20 bins');
  ok(html.includes('height:100%'), 'histBars normalizes tallest bin to 100%');
}

// ── predictShape (Phase 3 live preview) ────────────────────────────────────
eq(predictShape('Linear', { out_features: 10 }, [4, 8]), [4, 10], 'predictShape Linear replaces last dim');
eq(predictShape('Conv2d', { out_channels: 4, kernel_size: 3, stride: 1, padding: 0 }, [2, 1, 16, 16]),
   [2, 4, 14, 14], 'predictShape Conv2d k=3 s=1 p=0');
eq(predictShape('Conv2d', { out_channels: 8, kernel_size: 3, stride: 1, padding: 1 }, [2, 1, 16, 16]),
   [2, 8, 16, 16], 'predictShape Conv2d padding preserves size');
eq(predictShape('Conv2d', { out_channels: 4, kernel_size: 5, stride: 2, padding: 0 }, [2, 1, 16, 16]),
   [2, 4, 6, 6], 'predictShape Conv2d k=5 s=2');
eq(predictShape('MaxPool2d', { kernel_size: 2, stride: 2 }, [2, 4, 14, 14]),
   [2, 4, 7, 7], 'predictShape MaxPool2d halves spatial dims');
eq(predictShape('AvgPool2d', { kernel_size: 2, stride: 2 }, [2, 4, 16, 16]),
   [2, 4, 8, 8], 'predictShape AvgPool2d');
eq(predictShape('Flatten', {}, [2, 4, 7, 7]), [2, 196], 'predictShape Flatten collapses to [B, C*H*W]');
eq(predictShape('ReLU', {}, [2, 4, 7, 7]), [2, 4, 7, 7], 'predictShape passes through shape-preserving layers');
eq(predictShape('Linear', { out_features: 10 }, null), null, 'predictShape null input → null');

// ── rowsOf + 3-D foundation ───────────────────────────────────────────────
eq(rowsOf([4, 8]), 4, 'rowsOf rank-2');
eq(rowsOf([1, 6, 8]), 6, 'rowsOf rank-3');
eq(rowsOf([2, 3, 4, 5]), 24, 'rowsOf rank-4');
eq(rowsOf([8]), 1, 'rowsOf rank-1');

// Softmax must be bit-for-bit unchanged on every rank-2 shape the presets make.
// (Verified against the pre-change implementation on 2026-07-21.)
const SM_SHAPES = [[4,4],[4,8],[4,10],[2,4],[1,10],[8,16],[2,1],[16,3]];
for (const sh of SM_SHAPES) {
  const n = sh.reduce((a,b)=>a*b,1);
  const x = Float32Array.from({length:n}, (_,i)=>Math.sin(i*1.7)*3);
  const oldWay = softmaxRows(x, sh[0], sh[1]);           // the pre-change call
  const newWay = softmaxRows(x, rowsOf(sh), sh[sh.length-1]);
  ok(oldWay.every((v,i)=>Object.is(v,newWay[i])), `softmax rank-2 unchanged ${sh}`);
}

// Rank-3: every row must sum to 1 (the old code silently zeroed most of the tensor).
{
  const sh = [1,6,8], n = 48;
  const x = Float32Array.from({length:n}, (_,i)=>Math.sin(i*1.7)*3);
  const y = softmaxRows(x, rowsOf(sh), sh[2]);
  for (let r = 0; r < 6; r++) {
    let s = 0; for (let j = 0; j < 8; j++) s += y[r*8+j];
    approx(s, 1, `softmax rank-3 row ${r} sums to 1`, 1e-6);
  }
}

// ── LayerNorm ─────────────────────────────────────────────────────────────
{
  const rows = 3, D = 4;
  const x = Float32Array.from({length: rows*D}, (_,i)=>Math.sin(i*2.1)*5+1);
  const g = new Float32Array(D).fill(1), b = new Float32Array(D).fill(0);
  const {out, mu, inv} = layerNormFwd(x, rows, D, g, b, 1e-5);
  for (let r = 0; r < rows; r++) {
    let m = 0; for (let j = 0; j < D; j++) m += out[r*D+j];
    approx(m/D, 0, `layerNorm row ${r} mean 0`, 1e-5);
    let v = 0; for (let j = 0; j < D; j++) v += out[r*D+j]**2;
    approx(v/D, 1, `layerNorm row ${r} var 1`, 1e-4);
  }
  ok(mu.length === rows && inv.length === rows, 'layerNorm caches are per-row');

  // gamma/beta actually apply
  const g2 = new Float32Array(D).fill(2), b2 = new Float32Array(D).fill(3);
  const r2 = layerNormFwd(x, rows, D, g2, b2, 1e-5);
  approx(r2.out[0], out[0]*2+3, 'layerNorm applies gamma and beta', 1e-5);

  // numeric gradient check on dX
  const dOut = Float32Array.from({length: rows*D}, (_,i)=>Math.cos(i*1.3));
  const bw = layerNormBwd(dOut, x, rows, D, g, mu, inv);
  const EPS = 1e-3, probe = 5;
  const loss = (xx) => {
    const o = layerNormFwd(xx, rows, D, g, b, 1e-5).out;
    let s = 0; for (let i = 0; i < o.length; i++) s += o[i]*dOut[i];
    return s;
  };
  const xp = Float32Array.from(x); xp[probe] += EPS;
  const xm = Float32Array.from(x); xm[probe] -= EPS;
  approx(bw.dX[probe], (loss(xp)-loss(xm))/(2*EPS), 'layerNorm dX matches finite diff', 1e-2);
}

// ── scaled dot-product attention ──────────────────────────────────────────
const mkT = (n, seed) => Float32Array.from({length:n}, (_,i)=>Math.sin((i+seed)*1.7));

// (a) every attention row sums to 1, for every head
{
  const B=2,H=4,S=5,dh=3,D=H*dh;
  const q=mkT(B*S*D,1), k=mkT(B*S*D,2), v=mkT(B*S*D,3);
  const {attn} = sdpaForward(q,k,v,B,H,S,dh,false);
  let allOk = true;
  for (let b=0;b<B;b++) for (let h=0;h<H;h++) for (let i=0;i<S;i++) {
    let s=0; for (let j=0;j<S;j++) s+=attn[((b*H+h)*S+i)*S+j];
    if (Math.abs(s-1) > 1e-5) allOk = false;
  }
  ok(allOk, 'sdpa: every attention row sums to 1 across all heads');
}

// (b) causal mask zeroes the strict upper triangle exactly
{
  const B=1,H=2,S=4,dh=3,D=H*dh;
  const q=mkT(B*S*D,1), k=mkT(B*S*D,2), v=mkT(B*S*D,3);
  const {attn} = sdpaForward(q,k,v,B,H,S,dh,true);
  let zeros = true;
  for (let h=0;h<H;h++) for (let i=0;i<S;i++) for (let j=i+1;j<S;j++)
    if (attn[((0*H+h)*S+i)*S+j] !== 0) zeros = false;
  ok(zeros, 'sdpa: causal mask gives exactly-zero upper triangle');
}

// (c) hand-computed 2x2, single head. q0=[1,0] k0=[1,0] k1=[0,1] -> scores
//     [1,0]/sqrt(2); softmax -> [e^.7071, e^0]/sum
{
  const B=1,H=1,S=2,dh=2;
  const q=Float32Array.from([1,0, 0,1]);
  const k=Float32Array.from([1,0, 0,1]);
  const v=Float32Array.from([2,0, 0,3]);
  const {out, attn} = sdpaForward(q,k,v,B,H,S,dh,false);
  const s = 1/Math.sqrt(2);
  const a = Math.exp(s)/(Math.exp(s)+Math.exp(0));
  approx(attn[0], a, 'sdpa hand-check: attn[0][0]', 1e-6);
  approx(attn[1], 1-a, 'sdpa hand-check: attn[0][1]', 1e-6);
  approx(out[0], a*2, 'sdpa hand-check: out[0][0]', 1e-6);
  approx(out[1], (1-a)*3, 'sdpa hand-check: out[0][1]', 1e-6);
}

// (d) THE SLICING TEST: heads are genuinely independent.
//     Perturb head 2's queries; heads 0,1,3 must come back bit-identical.
{
  const B=1,H=4,S=4,dh=3,D=H*dh;
  const q=mkT(B*S*D,1), k=mkT(B*S*D,2), v=mkT(B*S*D,3);
  const base = sdpaForward(q,k,v,B,H,S,dh,false).attn;
  const q2 = Float32Array.from(q);
  for (let s=0;s<S;s++) q2[s*D + 2*dh + 0] += 5.0;   // head 2 only
  const pert = sdpaForward(q2,k,v,B,H,S,dh,false).attn;
  let untouched = true, touched = false;
  for (let h=0;h<H;h++) for (let i=0;i<S*S;i++) {
    const idx = (h*S)*S + i;
    if (h === 2) { if (base[idx] !== pert[idx]) touched = true; }
    else if (!Object.is(base[idx], pert[idx])) untouched = false;
  }
  ok(untouched, 'sdpa: perturbing head 2 leaves heads 0,1,3 bit-identical');
  ok(touched,   'sdpa: perturbing head 2 actually changes head 2');
}

// (e) the scale is sqrt(dh), not sqrt(D). These differ only when H > 1.
{
  const B=1,H=2,S=2,dh=2,D=4;
  const q=Float32Array.from([1,0,0,0, 0,0,0,0]);
  const k=Float32Array.from([1,0,0,0, 0,0,0,0]);
  const v=Float32Array.from([1,0,0,0, 0,0,0,0]);
  const {attn} = sdpaForward(q,k,v,B,H,S,dh,false);
  // head 0: scores = [1/sqrt(2), 0]  ->  softmax
  const withDh = Math.exp(1/Math.sqrt(dh))/(Math.exp(1/Math.sqrt(dh))+1);
  const withD  = Math.exp(1/Math.sqrt(D)) /(Math.exp(1/Math.sqrt(D)) +1);
  approx(attn[0], withDh, 'sdpa scales by sqrt(dh)', 1e-6);
  ok(Math.abs(withDh-withD) > 1e-3, 'sdpa scale test has power (dh != D)');
}

// (f) headSlice round-trips
{
  const B=2,S=3,H=3,dh=2,D=H*dh;
  const x = mkT(B*S*D, 7);
  const rebuilt = new Float32Array(B*S*D);
  for (let h=0;h<H;h++) headUnslice(rebuilt, headSlice(x,B,S,D,H,h), B,S,D,H,h);
  ok(rebuilt.every((val,i)=>Object.is(val, x[i])), 'headSlice/headUnslice round-trip');
}

// (g) backward matches finite differences at H=4
{
  const B=1,H=4,S=3,dh=2,D=H*dh;
  const q=mkT(B*S*D,1), k=mkT(B*S*D,2), v=mkT(B*S*D,3);
  const dOut = mkT(B*S*D, 9);
  const fw = sdpaForward(q,k,v,B,H,S,dh,false);
  const bw = sdpaBackward(dOut, q,k,v, fw.attn, B,H,S,dh,false);
  const loss = (qq,kk,vv) => {
    const o = sdpaForward(qq,kk,vv,B,H,S,dh,false).out;
    let s=0; for (let i=0;i<o.length;i++) s+=o[i]*dOut[i];
    return s;
  };
  const EPS = 1e-3;
  for (const [name, arr, grad] of [['dq',q,bw.dq], ['dk',k,bw.dk], ['dv',v,bw.dv]]) {
    const probe = 7;
    const up = Float32Array.from(arr); up[probe] += EPS;
    const dn = Float32Array.from(arr); dn[probe] -= EPS;
    const num = name==='dq' ? (loss(up,k,v)-loss(dn,k,v))/(2*EPS)
              : name==='dk' ? (loss(q,up,v)-loss(q,dn,v))/(2*EPS)
              :               (loss(q,k,up)-loss(q,k,dn))/(2*EPS);
    approx(grad[probe], num, `sdpa ${name} matches finite diff`, 1e-2);
  }
}

// (h) backward is also correct WITH the causal mask on. The mask changes which
//     terms contribute, so a non-causal gradcheck would not catch a mask bug.
{
  const B=1,H=2,S=3,dh=2,D=H*dh;
  const q=mkT(B*S*D,1), k=mkT(B*S*D,2), v=mkT(B*S*D,3), dOut=mkT(B*S*D,9);
  const fw = sdpaForward(q,k,v,B,H,S,dh,true);
  const bw = sdpaBackward(dOut,q,k,v,fw.attn,B,H,S,dh,true);
  const loss = (qq,kk,vv) => {
    const o = sdpaForward(qq,kk,vv,B,H,S,dh,true).out;
    let s=0; for (let i=0;i<o.length;i++) s+=o[i]*dOut[i];
    return s;
  };
  const EPS=1e-3, probe=3;
  const up=Float32Array.from(q); up[probe]+=EPS;
  const dn=Float32Array.from(q); dn[probe]-=EPS;
  approx(bw.dq[probe], (loss(up,k,v)-loss(dn,k,v))/(2*EPS), 'sdpa causal dq matches finite diff', 1e-2);
}

// ── sinusoidal positional encoding ────────────────────────────────────────
{
  const S=6, D=8, t = sinusoidTable(S, D);
  eq(t.length, S*D, 'sinusoidTable length');
  // position 0: sin(0)=0 on even dims, cos(0)=1 on odd dims
  for (let d=0; d<D; d+=2) approx(t[d], 0, `sinusoid pos0 even dim ${d} is 0`, 1e-6);
  for (let d=1; d<D; d+=2) approx(t[d], 1, `sinusoid pos0 odd dim ${d} is 1`, 1e-6);
  // every value stays in [-1, 1]
  ok(t.every(v => v >= -1.0001 && v <= 1.0001), 'sinusoid values bounded');
  // distinct positions get distinct encodings
  let same = true;
  for (let d=0; d<D; d++) if (t[d] !== t[D+d]) same = false;
  ok(!same, 'sinusoid distinguishes position 0 from position 1');
}

// ── import ────────────────────────────────────────────────────────────────
{
  const r = parsePytorch(`nn.Sequential(
    nn.Embedding(64, 16),
    nn.LayerNorm(16),
    nn.MultiheadAttention(16, 4, batch_first=True),
  )`);
  eq(r.layers.map(l=>l.type), ['Embedding','LayerNorm','ScaledDotProductAttention'], 'import maps transformer layers');
  eq(r.layers[0].params.num_embeddings, 64, 'import Embedding num_embeddings');
  eq(r.layers[0].params.embedding_dim, 16, 'import Embedding embedding_dim');
  eq(r.layers[1].params.normalized_shape, 16, 'import LayerNorm normalized_shape');
  eq(r.layers[2].params.embed_dim, 16, 'import attention embed_dim');
  eq(r.layers[2].params.num_heads, 4, 'import attention num_heads carries across');
}

// ── export ────────────────────────────────────────────────────────────────
eq(layerCtor('LayerNorm', {normalized_shape:16}), 'nn.LayerNorm(16)', 'layerCtor LayerNorm');
eq(layerCtor('Embedding', {num_embeddings:64, embedding_dim:16}), 'nn.Embedding(64, 16)', 'layerCtor Embedding');
eq(layerCtor('ScaledDotProductAttention', {embed_dim:16,num_heads:4}), 'SelfAttention(16, 4)', 'layerCtor attention');
eq(layerCtor('PositionalEncoding', {embed_dim:16}), 'PositionalEncoding(16)', 'layerCtor posenc');
eq(layerCtor('Patchify', {patch_size:4}), 'Patchify(4)', 'layerCtor Patchify');
{
  const net=[{type:'Embedding',params:{num_embeddings:64,embedding_dim:16}},
             {type:'PositionalEncoding',params:{embed_dim:16}},
             {type:'ScaledDotProductAttention',params:{embed_dim:16,num_heads:4}}];
  const src=exportPytorch(net);
  ok(/class SelfAttention/.test(src), 'export emits the SelfAttention helper');
  ok(/class PositionalEncoding/.test(src), 'export emits the PositionalEncoding helper');
  ok(!/class Patchify/.test(src), 'export omits helpers the network does not use');
  ok(/helper modules/.test(src), 'export wraps helpers in a labelled fold');
  ok(/nn\.Embedding\(64, 16\)/.test(src), 'export keeps real nn. layers as one-liners');
  ok(/scaled_dot_product_attention/.test(src), 'export uses the idiomatic F. call');
}

// ── predictShape for the transformer layers ───────────────────────────────
eq(predictShape('Embedding', {num_embeddings:64, embedding_dim:16}, [1,6]), [1,6,16], 'predictShape Embedding');
eq(predictShape('PositionalEncoding', {}, [1,6,16]), [1,6,16], 'predictShape PositionalEncoding');
eq(predictShape('LayerNorm', {normalized_shape:16}, [1,6,16]), [1,6,16], 'predictShape LayerNorm');
eq(predictShape('ScaledDotProductAttention', {embed_dim:16,num_heads:4}, [1,6,16]), [1,6,16], 'predictShape attention');
eq(predictShape('Patchify', {patch_size:4}, [1,3,16,16]), [1,16,48], 'predictShape Patchify');
eq(predictShape('Linear', {in_features:48,out_features:16}, [1,16,48]), [1,16,16], 'predictShape Linear keeps rank 3');

// ── tokenizer ─────────────────────────────────────────────────────────────
{
  const r = tokenizeSentence('the cat sat on the mat');
  eq(r.ids.length, 6, 'tokenize gives 6 ids');
  eq(r.labels, ['the','cat','sat','on','the','mat'], 'tokenize keeps surface forms');
  eq(r.ids[0], r.ids[4], 'tokenize maps repeated words to the same id');
  ok(r.ids.every(i => i >= 0 && i < TOKEN_VOCAB.length), 'tokenize ids are in vocab range');
  const unk = tokenizeSentence('zzzz');
  eq(unk.labels, ['zzzz'], 'tokenize keeps the unknown surface form');
  eq(unk.ids[0], 0, 'tokenize maps unknown words to id 0');
  eq(tokenizeSentence('  the   cat  ').labels, ['the','cat'], 'tokenize collapses whitespace');
  eq(tokenizeSentence('').labels, [], 'tokenize handles empty input');
}

// ── Patchify ──────────────────────────────────────────────────────────────
{
  const C=1,H=4,W=4,P=2;              // 4 patches of 4 pixels
  const idx = patchIndex(C,H,W,P);
  eq(idx.length, 4*4, 'patchIndex length = S*D');
  // patch 0 is the top-left 2x2: pixels (0,0)(0,1)(1,0)(1,1) -> 0,1,4,5
  eq(Array.from(idx.slice(0,4)), [0,1,4,5], 'patchIndex patch 0 is top-left 2x2');
  // patch 1 is the top-right 2x2: 2,3,6,7
  eq(Array.from(idx.slice(4,8)), [2,3,6,7], 'patchIndex patch 1 is top-right 2x2');
  // every pixel used exactly once
  const seen = new Set(Array.from(idx));
  eq(seen.size, C*H*W, 'patchIndex covers every pixel exactly once');
}
{
  const C=2,H=4,W=4,P=2;
  const idx = patchIndex(C,H,W,P);
  eq(idx.length, 4*(2*2*2), 'patchIndex multi-channel length');
  eq(new Set(Array.from(idx)).size, C*H*W, 'patchIndex multi-channel covers all pixels');
}

// ── attention layer: dimension validation ─────────────────────────────────
ok(/embed_dim/.test(attnDimError(16, 5)), 'attention error names embed_dim');
ok(/5/.test(attnDimError(16, 5)), 'attention error names num_heads');
eq(attnDimError(16, 4), null, 'attention accepts divisible dims');

// ── suggestNextFor (next-layer guidance) ────────────────────────────────────
{
  const types = r => suggestNextFor(...r).chips.map(c => c.type);
  // empty network: shape drives the starting suggestion
  eq(types([null, null, 2]), ['Linear'], 'empty + vector input → Linear');
  ok(suggestNextFor(null, null, 4).chips.some(c => c.type === 'Conv2d'), 'empty + image input → Conv2d');
  // spatial regime
  ok(types(['Conv2d', 'Conv', 4]).includes('ReLU'), 'after Conv2d → ReLU offered');
  ok(types(['Conv2d', 'Conv', 4]).includes('MaxPool2d'), 'after Conv2d → MaxPool2d offered');
  ok(suggestNextFor('Conv2d', 'Conv', 4).warn.includes('Flatten'),
     'spatial tensor warns that Linear needs a Flatten first');
  ok(types(['MaxPool2d', 'Conv', 4]).includes('Flatten'), 'after pool → Flatten bridges to dense');
  // vector / dense regime
  ok(types(['Flatten', 'Core', 2]).includes('Linear'), 'after Flatten → Linear');
  ok(types(['Linear', 'Core', 2]).includes('ReLU'), 'after Linear → ReLU');
  ok(types(['Linear', 'Core', 2]).includes('CrossEntropyLoss'), 'dense regime offers a loss');
  ok(!types(['Softmax', 'Activation', 2]).includes('CrossEntropyLoss'),
     'no CrossEntropyLoss suggested right after Softmax');
  // terminal
  eq(suggestNextFor('MSELoss', 'Loss', 1).chips, [], 'a loss layer ends the network → no chips');
  // suggestions are de-duplicated and capped
  ok(suggestNextFor('Linear', 'Core', 2).chips.length <= 5, 'suggestions capped at 5');
}

// ── Phase 4: layerCtor (PyTorch export) ─────────────────────────────────────
eq(layerCtor('Linear', { in_features: 128, out_features: 64 }),
   'nn.Linear(128, 64)', 'layerCtor Linear');
eq(layerCtor('Conv2d', { in_channels: 1, out_channels: 32, kernel_size: 3, stride: 1, padding: 1 }),
   'nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)', 'layerCtor Conv2d');
eq(layerCtor('ReLU', {}), 'nn.ReLU()', 'layerCtor ReLU no args');
eq(layerCtor('Dropout', { p: 0.5 }), 'nn.Dropout(p=0.5)', 'layerCtor Dropout');
eq(layerCtor('MaxPool2d', { kernel_size: 2, stride: 2 }),
   'nn.MaxPool2d(kernel_size=2, stride=2)', 'layerCtor MaxPool2d');

// ── Phase 4: exportPytorch ──────────────────────────────────────────────────
{
  const net = [
    { type: 'Conv2d', params: { in_channels: 1, out_channels: 8, kernel_size: 3, stride: 1, padding: 1 } },
    { type: 'ReLU', params: {} },
    { type: 'Flatten', params: {} },
    { type: 'Linear', params: { in_features: 8, out_features: 10 } },
    { type: 'CrossEntropyLoss', params: {} },
  ];
  const src = exportPytorch(net);
  ok(src.includes('class Net(nn.Module):'), 'exportPytorch emits a Module class');
  ok(src.includes('self.net = nn.Sequential('), 'exportPytorch wraps body in Sequential');
  ok(src.includes('nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),'), 'exportPytorch includes conv');
  const seqBlock = src.slice(src.indexOf('Sequential('), src.indexOf('\n        )'));
  ok(!seqBlock.includes('CrossEntropyLoss'), 'exportPytorch keeps loss out of Sequential');
  ok(src.includes('self.criterion = nn.CrossEntropyLoss()'), 'exportPytorch emits criterion for loss layer');
  ok(src.includes('def forward(self, x):'), 'exportPytorch emits forward');
}
eq(exportPytorch([]), '# empty network: add layers, then export', 'exportPytorch empty network');

// ── Phase 5: residual export (explicit forward when an Add is present) ───────
{
  const net = [
    { type: 'Conv2d', params: { in_channels: 4, out_channels: 4, kernel_size: 3, stride: 1, padding: 1 } },
    { type: 'ReLU', params: {} },
    { type: 'Conv2d', params: { in_channels: 4, out_channels: 4, kernel_size: 3, stride: 1, padding: 1 } },
    { type: 'Add', params: { skip: 3 } },
    { type: 'ReLU', params: {} },
  ];
  const src = exportPytorch(net);
  ok(!src.includes('nn.Sequential'), 'residual export drops Sequential');
  ok(src.includes('self.l0 = nn.Conv2d'), 'residual export names submodules');
  ok(!src.includes('self.l3'), 'residual export does not create a submodule for Add');
  ok(src.includes('t4 = t3 + t0    # residual: Add(skip=3)'), 'residual export adds the tapped activation');
  ok(src.includes('return t5'), 'residual export returns the final activation');
}

// ── Phase 5: Add is shape-preserving in the live preview ────────────────────
eq(predictShape('Add', { skip: 2 }, [2, 4, 8, 8]), [2, 4, 8, 8], 'predictShape Add preserves shape');

// ── Phase 4: receptiveField ─────────────────────────────────────────────────
eq(receptiveField([{ type: 'Conv2d', params: { kernel_size: 3, stride: 1, padding: 1 } }], 0).size,
   3, 'receptiveField single 3x3 conv → 3');
{
  // two stride-1 3x3 convs: RF = 1 + 2 + 2 = 5
  const net = [
    { type: 'Conv2d', params: { kernel_size: 3, stride: 1, padding: 1 } },
    { type: 'Conv2d', params: { kernel_size: 3, stride: 1, padding: 1 } },
  ];
  eq(receptiveField(net, 1).size, 5, 'receptiveField two stacked 3x3 convs → 5');
}
{
  // conv3 (rf 3, jump 1) → pool2 stride2 (rf 3+(2-1)*1=4, jump 2) → conv3 (rf 4+2*2=8)
  const net = [
    { type: 'Conv2d', params: { kernel_size: 3, stride: 1, padding: 1 } },
    { type: 'MaxPool2d', params: { kernel_size: 2, stride: 2 } },
    { type: 'Conv2d', params: { kernel_size: 3, stride: 1, padding: 1 } },
  ];
  eq(receptiveField(net, 1).size, 4, 'receptiveField conv→pool RF=4');
  eq(receptiveField(net, 2).size, 8, 'receptiveField conv→pool→conv RF=8');
  eq(receptiveField(net, 1).jump, 2, 'receptiveField jump doubles after stride-2 pool');
}
eq(receptiveField([{ type: 'ReLU', params: {} }], 0).size, 1, 'receptiveField non-spatial layer leaves RF=1');

// ── Phase 4: distBins ───────────────────────────────────────────────────────
{
  const c = distBins(new Float32Array([0, 0, 1, 1]), 0, 1, 2);
  eq(c, [2, 2], 'distBins splits evenly into 2 buckets');
}
{
  const c = distBins(new Float32Array([0, 0.5, 1]), 0, 1, 4);
  eq(c.reduce((a, b) => a + b, 0), 3, 'distBins conserves total count');
  eq(c[3], 1, 'distBins clamps the max value into the last bucket');
}

// ── Phase 4: gradFlowData ───────────────────────────────────────────────────
{
  const net = [{ type: 'Linear' }, { type: 'ReLU' }];
  const trace = [
    { /* input */ },
    { type: 'Linear', grad: new Float32Array([1, -1, 2, -2]) }, // mean abs = 1.5
    { type: 'ReLU', grad: new Float32Array([0, 0, 4, 4]) },     // mean abs = 2
  ];
  const f = gradFlowData(trace, net);
  eq(f.map(d => d.type), ['Linear', 'ReLU'], 'gradFlowData preserves layer order');
  approx(f[0].mag, 1.5, 'gradFlowData mean |grad| for Linear');
  approx(f[1].mag, 2, 'gradFlowData mean |grad| for ReLU');
}
{
  // layers without a recorded gradient are skipped
  const net = [{ type: 'Linear' }, { type: 'ReLU' }];
  const trace = [{}, { type: 'Linear', grad: new Float32Array([2, 2]) }, { type: 'ReLU' }];
  eq(gradFlowData(trace, net).length, 1, 'gradFlowData skips layers with no grad');
}

// ── Compute-trace builders: the term-by-term forward/backward ledger ─────────
// mathVizDataFwd/Bwd turn a layer's real numbers into a playable trace. The
// risky part is the Conv/pool index arithmetic — assert each traced output
// pixel's terms sum back to the actual forward output (and the same for the
// backward gradient), so an off-by-one in the windowing can't slip through.
{
  const mvReduceBase = extractFunction('mvReduceBase');
  const buildersHarness = `
    let _mvDir='fwd', _mvLine=0, _mvExample=0, currentStep=0, network=[{type:'_'},{type:'_'}];
    function mvCanBwd(t,l){ return !!(t && t.grad && t.gradIn); }
    ${extractFunction('mvNum')}
    ${extractFunction('chwOf')}
    ${mvReduceBase}
    ${extractFunction('mathVizDataFwd')}
    ${extractFunction('mathVizDataBwd')}
    return {
      setLine:(l,d)=>{ _mvLine=l; _mvDir=d; },
      setExample:(e)=>{ _mvExample=e; },
      fwd:mathVizDataFwd, bwd:mathVizDataBwd, chwOf
    };`;
  const B = new Function(buildersHarness)();

  // chwOf decodes a flat index (example 0) into channel/row/col coords.
  eq(B.chwOf([1, 3, 4, 5], 0), { c: 0, h: 0, w: 0, C: 3, H: 4, W: 5 }, 'chwOf first element');
  eq(B.chwOf([1, 3, 4, 5], 1 * 20 + 2 * 5 + 3), { c: 1, h: 2, w: 3, C: 3, H: 4, W: 5 }, 'chwOf mid element');

  // reference conv (cross-correlation, matches LAYER_DEFS.Conv2d)
  const refConv = (x, sh, p, W, bias) => {
    const [, Ci, H, Wd] = sh, { out_channels: Co, kernel_size: K, stride: S, padding: P } = p;
    const Ho = Math.floor((H + 2 * P - K) / S) + 1, Wo = Math.floor((Wd + 2 * P - K) / S) + 1;
    const out = new Float32Array(Co * Ho * Wo);
    for (let co = 0; co < Co; co++) for (let oh = 0; oh < Ho; oh++) for (let ow = 0; ow < Wo; ow++) {
      let acc = bias[co];
      for (let ci = 0; ci < Ci; ci++) for (let kh = 0; kh < K; kh++) for (let kw = 0; kw < K; kw++) {
        const ih = oh * S + kh - P, iw = ow * S + kw - P;
        if (ih >= 0 && ih < H && iw >= 0 && iw < Wd) acc += x[(ci * H + ih) * Wd + iw] * W[((co * Ci + ci) * K + kh) * K + kw];
      }
      out[(co * Ho + oh) * Wo + ow] = acc;
    }
    return { out, Ho, Wo };
  };
  const refConvBwd = (dOut, sh, p, W, Ho, Wo) => {
    const [, Ci, H, Wd] = sh, { out_channels: Co, kernel_size: K, stride: S, padding: P } = p;
    const dX = new Float32Array(Ci * H * Wd);
    for (let co = 0; co < Co; co++) for (let oh = 0; oh < Ho; oh++) for (let ow = 0; ow < Wo; ow++) {
      const g = dOut[(co * Ho + oh) * Wo + ow];
      for (let ci = 0; ci < Ci; ci++) for (let kh = 0; kh < K; kh++) for (let kw = 0; kw < K; kw++) {
        const ih = oh * S + kh - P, iw = ow * S + kw - P;
        if (ih >= 0 && ih < H && iw >= 0 && iw < Wd) dX[(ci * H + ih) * Wd + iw] += g * W[((co * Ci + ci) * K + kh) * K + kw];
      }
    }
    return dX;
  };
  const seeded = (n, seed) => { const a = new Float32Array(n); let s = seed; for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; a[i] = (s / 0x7fffffff) * 2 - 1; } return a; };

  for (const cfg of [
    { Ci: 2, Co: 3, H: 5, W: 5, K: 3, S: 1, P: 0 },   // multi-channel receptive field
    { Ci: 1, Co: 2, H: 6, W: 6, K: 3, S: 1, P: 1 },   // padding (∅ taps count as 0)
    { Ci: 3, Co: 2, H: 7, W: 7, K: 3, S: 2, P: 1 },   // stride + padding
    { Ci: 8, Co: 2, H: 5, W: 5, K: 3, S: 1, P: 0 },   // 72 taps > cap → exercises the rest-aggregation row
  ]) {
    const { Ci, Co, H, W: Wd, K, S, P } = cfg, sh = [1, Ci, H, Wd];
    const x = seeded(Ci * H * Wd, 7), W = seeded(Co * Ci * K * K, 11), bias = seeded(Co, 13);
    const p = { out_channels: Co, in_channels: Ci, kernel_size: K, stride: S, padding: P };
    const { out, Ho, Wo } = refConv(x, sh, p, W, bias);
    const layer = { type: 'Conv2d', params: p, weights: { W, b: bias } };
    const t = { xIn: x, inShape: sh, xOut: out, outShape: [1, Co, Ho, Wo] };
    const tag = `Ci${Ci} Co${Co} K${K} S${S} P${P}`;

    let okF = true;
    for (let li = 0; li < Co * Ho * Wo; li++) {
      B.setLine(li, 'fwd');
      const d = B.fwd(t, layer);
      const s = d.terms.reduce((a, tm) => a + tm.p, 0) + (d.rest ? d.rest.sum : 0) + d.bias;
      if (Math.abs(s - out[li]) > 1e-3) { okF = false; break; }
    }
    ok(okF, `Conv2d forward trace terms reconstruct every output pixel (${tag})`);

    const dOut = seeded(Co * Ho * Wo, 17), dX = refConvBwd(dOut, sh, p, W, Ho, Wo);
    t.grad = dOut; t.gradIn = dX;
    let okB = true;
    for (let j = 0; j < Ci * H * Wd; j++) {
      B.setLine(j, 'bwd');
      const d = B.bwd(t, layer);
      const s = d.terms.reduce((a, tm) => a + tm.p, 0) + (d.rest ? d.rest.sum : 0);
      if (Math.abs(s - dX[j]) > 1e-3) { okB = false; break; }
    }
    ok(okB, `Conv2d backward trace terms reconstruct every input gradient (${tag})`);
  }

  // Pooling: forward trace's running max / running mean must equal the real output.
  for (const type of ['MaxPool2d', 'AvgPool2d']) for (const { C, H, W: Wd, K, S } of [{ C: 2, H: 4, W: 4, K: 2, S: 2 }, { C: 1, H: 6, W: 6, K: 3, S: 3 }]) {
    const Ho = Math.floor((H - K) / S) + 1, Wo = Math.floor((Wd - K) / S) + 1, isMax = type === 'MaxPool2d';
    const x = seeded(C * H * Wd, 23), out = new Float32Array(C * Ho * Wo);
    for (let c = 0; c < C; c++) for (let oh = 0; oh < Ho; oh++) for (let ow = 0; ow < Wo; ow++) {
      let acc = isMax ? -Infinity : 0;
      for (let kh = 0; kh < K; kh++) for (let kw = 0; kw < K; kw++) { const v = x[(c * H + oh * S + kh) * Wd + ow * S + kw]; acc = isMax ? Math.max(acc, v) : acc + v; }
      out[(c * Ho + oh) * Wo + ow] = isMax ? acc : acc / (K * K);
    }
    const layer = { type, params: { kernel_size: K, stride: S }, weights: {} };
    const t = { xIn: x, inShape: [1, C, H, Wd], xOut: out, outShape: [1, C, Ho, Wo] };
    let okP = true;
    for (let li = 0; li < C * Ho * Wo; li++) {
      B.setLine(li, 'fwd');
      const d = B.fwd(t, layer);
      const acc = isMax ? Math.max(...d.terms.map(tm => tm.x)) : d.terms.reduce((a, tm) => a + tm.x, 0) / d.count;
      if (Math.abs(acc - out[li]) > 1e-3) { okP = false; break; }
    }
    ok(okP, `${type} forward trace window reduces to the real output (C${C} K${K} S${S})`);
  }

  // Linear with a batch: clicking output pixel (example e, neuron j) must trace
  // x[e]·W[j]+b[j] — i.e. the term sum reproduces THAT example's output, not ex 0.
  {
    const Bn = 3, inF = 5, outF = 4;
    const x = seeded(Bn * inF, 7), Wt = seeded(outF * inF, 11), bs = seeded(outF, 3);
    const out = new Float32Array(Bn * outF);
    for (let e = 0; e < Bn; e++) for (let j = 0; j < outF; j++) {
      let s = bs[j]; for (let k = 0; k < inF; k++) s += x[e * inF + k] * Wt[j * inF + k];
      out[e * outF + j] = s;
    }
    const layer = { type: 'Linear', params: { in_features: inF, out_features: outF }, weights: { W: Wt, b: bs } };
    const t = { xIn: x, inShape: [Bn, inF], xOut: out, outShape: [Bn, outF] };
    let okL = true;
    for (let e = 0; e < Bn; e++) for (let j = 0; j < outF; j++) {
      B.setExample(e); B.setLine(j, 'fwd');
      const d = B.fwd(t, layer);
      const s = d.terms.reduce((a, tm) => a + tm.p, 0) + d.bias;
      if (Math.abs(s - out[e * outF + j]) > 1e-3 || Math.abs(d.out - out[e * outF + j]) > 1e-3) { okL = false; }
    }
    B.setExample(0);
    ok(okL, 'Linear forward trace reproduces the selected (example, neuron) output');
  }
}

// ── new loss layers: import mapping, parse, export ──────────────────────────
{
  eq(PYTORCH_TO_LAYER['nn.L1Loss'], 'L1Loss', 'L1Loss mapped');
  eq(PYTORCH_TO_LAYER['nn.SmoothL1Loss'], 'SmoothL1Loss', 'SmoothL1Loss mapped');
  eq(PYTORCH_TO_LAYER['nn.BCELoss'], 'BCELoss', 'BCELoss mapped');
  eq(PYTORCH_TO_LAYER['nn.BCEWithLogitsLoss'], 'BCEWithLogitsLoss', 'BCEWithLogitsLoss mapped');
  eq(PYTORCH_TO_LAYER['nn.NLLLoss'], 'NLLLoss', 'NLLLoss mapped');
  eq(PYTORCH_TO_LAYER['nn.KLDivLoss'], 'KLDivLoss', 'KLDivLoss mapped');
}
eq(layerCtor('L1Loss', {}), 'nn.L1Loss()', 'layerCtor L1Loss');
eq(layerCtor('SmoothL1Loss', { beta: 0.5 }), 'nn.SmoothL1Loss(beta=0.5)', 'layerCtor SmoothL1Loss');
eq(layerCtor('BCEWithLogitsLoss', {}), 'nn.BCEWithLogitsLoss()', 'layerCtor BCEWithLogitsLoss');
eq(layerCtor('KLDivLoss', {}), "nn.KLDivLoss(reduction='batchmean')", 'layerCtor KLDivLoss');
{
  const { layers, warnings } = parsePytorch('nn.SmoothL1Loss(beta=0.5)');
  eq(layers[0].type, 'SmoothL1Loss', 'SmoothL1Loss parses');
  eq(layers[0].params.beta, 0.5, 'SmoothL1Loss beta positional');
  eq(warnings, [], 'SmoothL1Loss not warned as unsupported');
}
{
  // a new loss stays out of the forward Sequential and becomes the criterion
  const net = [
    { type: 'Linear', params: { in_features: 8, out_features: 1 } },
    { type: 'Sigmoid', params: {} },
    { type: 'BCELoss', params: {} },
  ];
  const src = exportPytorch(net);
  ok(src.includes('self.criterion = nn.BCELoss()'), 'exportPytorch emits BCELoss criterion');
  const seqBlock = src.slice(src.indexOf('Sequential('), src.indexOf('\n        )'));
  ok(!seqBlock.includes('BCELoss'), 'exportPytorch keeps BCELoss out of Sequential');
}

// ── optimStepCompute: the weight-update rules ───────────────────────────────
{
  // SGD, no momentum: θ ← θ − lr·g
  const p = new Float32Array([1.0, -2.0]);
  const g = new Float32Array([0.5, 0.5]);
  const { updated, delta } = optimStepCompute('SGD', { lr: 0.1, momentum: 0, weight_decay: 0 }, p, g, {}, 1);
  approx(updated[0], 0.95, 'SGD update θ0', 1e-6);
  approx(updated[1], -2.05, 'SGD update θ1', 1e-6);
  approx(delta[0], -0.05, 'SGD delta θ0', 1e-6);
}
{
  // SGD weight decay folds into the gradient: g = grad + wd·θ
  const p = new Float32Array([2.0]);
  const g = new Float32Array([0.0]);
  const { updated } = optimStepCompute('SGD', { lr: 0.1, momentum: 0, weight_decay: 0.5 }, p, g, {}, 1);
  approx(updated[0], 2.0 - 0.1 * (0 + 0.5 * 2.0), 'SGD weight_decay shrinks θ', 1e-6);
}
{
  // SGD momentum accumulates velocity across two steps (v starts at 0)
  const p = new Float32Array([0.0]);
  const g = new Float32Array([1.0]);
  const st = {};
  optimStepCompute('SGD', { lr: 0.1, momentum: 0.9, weight_decay: 0 }, p, g, st, 1); // v=1
  approx(st.v[0], 1.0, 'SGD momentum buffer after step 1', 1e-6);
  optimStepCompute('SGD', { lr: 0.1, momentum: 0.9, weight_decay: 0 }, p, g, st, 2); // v=1.9
  approx(st.v[0], 1.9, 'SGD momentum buffer accumulates', 1e-6);
}
{
  // Adam first step: with bias correction, the step ≈ lr·sign(g) regardless of |g|
  const p = new Float32Array([0.0]);
  const g = new Float32Array([3.0]);
  const hp = { lr: 0.01, beta1: 0.9, beta2: 0.999, eps: '1e-8', weight_decay: 0 };
  const { delta } = optimStepCompute('Adam', hp, p, g, {}, 1);
  // m̂ = g, v̂ = g² → step = -lr·g/√(g²) = -lr
  approx(delta[0], -0.01, 'Adam first-step magnitude ≈ lr', 1e-5);
}
{
  // AdamW adds a decoupled decay term on top of the Adam step
  const p = new Float32Array([2.0]);
  const g = new Float32Array([3.0]);
  const hp = { lr: 0.01, beta1: 0.9, beta2: 0.999, eps: '1e-8', weight_decay: 0.1 };
  const adam = optimStepCompute('Adam', { ...hp, weight_decay: 0 }, p.slice(), g, {}, 1);
  const adamw = optimStepCompute('AdamW', hp, p.slice(), g, {}, 1);
  approx(adamw.delta[0], adam.delta[0] - 0.01 * 0.1 * 2.0, 'AdamW = Adam step + decoupled decay', 1e-6);
}
{
  // RMSprop: s = (1-α)·g², step = -lr·g/(√s+eps)
  const p = new Float32Array([0.0]);
  const g = new Float32Array([2.0]);
  const hp = { lr: 0.01, alpha: 0.99, eps: '1e-8', weight_decay: 0 };
  const st = {};
  const { delta } = optimStepCompute('RMSprop', hp, p, g, st, 1);
  const s = (1 - 0.99) * 4;
  approx(st.sq[0], s, 'RMSprop square-avg buffer', 1e-6);
  approx(delta[0], -0.01 * 2.0 / (Math.sqrt(s) + 1e-8), 'RMSprop normalized step', 1e-6);
}

// ── theme helpers ───────────────────────────────────────────────────────────
eq(nextTheme('dark'), 'light', 'nextTheme dark → light');
eq(nextTheme('light'), 'dark', 'nextTheme light → dark');
eq(nextTheme(null), 'dark', 'nextTheme unset → dark');
eq(initialTheme('dark'), 'dark', 'initialTheme stored dark');
eq(initialTheme('light'), 'light', 'initialTheme stored light');
eq(initialTheme(null), 'light', 'initialTheme unset defaults light');
eq(initialTheme('garbage'), 'light', 'initialTheme unknown defaults light');

// ── stages + repeat block (model chaining) ────────────────────────────────────
// dim/stage helpers
eq(dimKeys('Linear'), { in:'in_features', out:'out_features' }, 'dimKeys Linear');
eq(dimKeys('Conv2d'), { in:'in_channels', out:'out_channels' }, 'dimKeys Conv2d');
eq(dimKeys('ReLU'), null, 'dimKeys non-dim layer → null');
eq(skinnyLabel({ type:'Conv2d', params:{ in_channels:3, out_channels:32, kernel_size:3, stride:1, padding:0 } }),
   'Conv2d 3→32,k3', 'skinnyLabel Conv2d shows in→out + kernel');
eq(skinnyLabel({ type:'ReLU', params:{} }), 'ReLU', 'skinnyLabel layer with no mapping → name only');
eq(skinnyLabel({ type:'MaxPool2d', params:{ kernel_size:2, stride:2 } }),
   'MaxPool2d k2', 'skinnyLabel non-dim layer shows just its extra param');
eq(skinnyLabel({ type:'Dropout', params:{ p:0.5 } }), 'Dropout p=0.5', 'skinnyLabel Dropout shows p');
eq(skinnyLabel({ type:'Add', params:{ skip:2 } }), 'Add', 'skinnyLabel Add omits skip (already shown by the always-visible skip-badge)');
eq(stageOf({ type:'Linear' }), 1, 'stageOf default → 1');
eq(stageOf({ type:'Linear', stage:3 }), 3, 'stageOf reads field');
eq(maxStage([{type:'Linear'},{type:'ReLU',stage:2}]), 2, 'maxStage');
{
  const net = [
    { type:'Linear', params:{ in_features:8, out_features:16 } },
    { type:'ReLU', params:{} },
    { type:'Linear', params:{ in_features:16, out_features:4 } },
  ];
  eq(widthBefore(net, net.length), 4, 'widthBefore → last out dim');
  eq(widthBefore(net, 1), 16, 'widthBefore mid-network');
  eq(widthBefore([{type:'ReLU',params:{}}], 1), null, 'widthBefore no dim layer → null');
}
// blockDims reads first-in / last-out across a block
eq(blockDims([
  { type:'Linear', params:{ in_features:8, out_features:16 } },
  { type:'ReLU', params:{} },
  { type:'Linear', params:{ in_features:16, out_features:4 } },
]), { in:8, out:4 }, 'blockDims first-in/last-out');
eq(blockDims([{ type:'ReLU', params:{} }]), { in:null, out:null }, 'blockDims no dim layer');

// redimBlock: single Linear→ReLU chains to new in/out
{
  const block = [
    { type:'Linear', params:{ in_features:8, out_features:16 } },
    { type:'ReLU', params:{} },
  ];
  redimBlock(block, 4, 32);
  eq(block[0].params, { in_features:4, out_features:32 }, 'redimBlock sets in + out');
}
// redimBlock: two Linears chain through (first.in, last.out, middle chained)
{
  const block = [
    { type:'Linear', params:{ in_features:16, out_features:8 } },
    { type:'ReLU', params:{} },
    { type:'Linear', params:{ in_features:8, out_features:4 } },
  ];
  redimBlock(block, 32, 10);
  eq(block[0].params.in_features, 32, 'redimBlock first in = newIn');
  eq(block[2].params.out_features, 10, 'redimBlock last out = newOut');
  eq(block[2].params.in_features, 8, 'redimBlock middle chain preserved');
}
// redimBlock: norm layer adopts the running width
{
  const block = [
    { type:'Linear', params:{ in_features:8, out_features:16 } },
    { type:'BatchNorm1d', params:{ num_features:16 } },
    { type:'ReLU', params:{} },
  ];
  redimBlock(block, 4, 32);
  eq(block[0].params.out_features, 32, 'redimBlock Linear out');
  eq(block[1].params.num_features, 32, 'redimBlock BatchNorm tracks new width');
}
// redimBlock: null ends leave that side alone
{
  const block = [{ type:'Linear', params:{ in_features:8, out_features:16 } }];
  redimBlock(block, null, 5);
  eq(block[0].params, { in_features:8, out_features:5 }, 'redimBlock null newIn keeps in');
}
// exportPytorch emits stage dividers when grouped
{
  const code = exportPytorch([
    { type:'Linear', params:{ in_features:8, out_features:16 }, stage:1 },
    { type:'ReLU', params:{}, stage:1 },
    { type:'Linear', params:{ in_features:16, out_features:4 }, stage:2 },
  ]);
  ok(code.includes('# ── stage 1 ──') && code.includes('# ── stage 2 ──'), 'exportPytorch emits stage dividers');
}
// exportPytorch unchanged when ungrouped (no stage > 1)
ok(!exportPytorch([{ type:'Linear', params:{ in_features:8, out_features:4 } }]).includes('# ── stage'),
   'exportPytorch no dividers for single stage');

// ── compute-heatmap cell ↔ unit mapping ──────────────────────────────────────
// Linear [B,N]: the clicked column IS the neuron; row (batch) is ignored.
eq(cellToUnit([1,16], 0, 5, 'Linear'), 5, 'cellToUnit Linear col→neuron');
eq(cellToUnit([4,16], 2, 5, 'Linear'), 5, 'cellToUnit Linear ignores batch row');
eq(unitToCell([1,16], 5, 'Linear'), { row:0, col:5 }, 'unitToCell Linear neuron→col on row 0');
// 4-D spatial: thumb shows channel 0, so (row,col)→that channel-0 pixel index.
eq(cellToUnit([1,8,5,5], 2, 3, 'Conv2d'), 2*5+3, 'cellToUnit Conv channel-0 px');
eq(unitToCell([1,8,5,5], 13, 'Conv2d'), { row:2, col:3 }, 'unitToCell Conv px→(row,col)');
// A unit on a non-zero channel isn't on the shown thumb → no ring.
eq(unitToCell([1,8,5,5], 25, 'Conv2d'), null, 'unitToCell hides non-channel-0 unit');
// map/io kind (activations etc.): flat element index within the [B,N] grid.
eq(cellToUnit([2,8], 1, 3, 'ReLU'), 1*8+3, 'cellToUnit map flat index');
eq(unitToCell([2,8], 11, 'ReLU'), { row:1, col:3 }, 'unitToCell map flat→(row,col)');
// round-trip: cellToUnit ∘ unitToCell is identity for shown cells.
ok([[1,16,'Linear'],[1,8,5,5,'Conv2d'],[2,8,'ReLU']].every(spec=>{
  const type=spec.pop(), sh=spec, c=unitToCell(sh, 4, type);
  return c && cellToUnit(sh, c.row, c.col, type)===4;
}), 'cell↔unit round-trips for unit 4');
// channel selector: a cell on channel N maps to that channel's pixel block, and
// only that channel rings — picking a channel reveals pixels the thumb can't show.
eq(cellToUnit([1,8,5,5], 2, 3, 'Conv2d', 0), 2*5+3, 'cellToUnit Conv chan 0 = base');
eq(cellToUnit([1,8,5,5], 2, 3, 'Conv2d', 1), 25 + 2*5+3, 'cellToUnit Conv chan 1 offsets by H*W');
eq(unitToCell([1,8,5,5], 25 + 13, 'Conv2d', 1), { row:2, col:3 }, 'unitToCell Conv finds px on its channel');
eq(unitToCell([1,8,5,5], 25 + 13, 'Conv2d', 0), null, 'unitToCell hides a channel-1 unit from channel 0');
ok([0,1,3,7].every(ch=>{                                  // round-trip across channels
  const u=cellToUnit([1,8,5,5], 2, 3, 'Conv2d', ch), c=unitToCell([1,8,5,5], u, 'Conv2d', ch);
  return c && c.row===2 && c.col===3;
}), 'cell↔unit round-trips on every channel');
// chmChannels: 4-D has a channel axis; everything else is a single plane.
eq(chmChannels([2,8,5,5]), 8, 'chmChannels reads C from 4-D');
eq(chmChannels([4,16]), 1, 'chmChannels 2-D → single plane');
eq(chmChannels([10]), 1, 'chmChannels 1-D → single plane');
// chmElementwise: input↔output pair up 1:1 only when shapes match exactly — this
// is what lets ReLU show x and y together on the same channel (the bug fix).
ok(chmElementwise({inShape:[2,8,5,5], outShape:[2,8,5,5]}), 'chmElementwise true when shapes equal');
ok(!chmElementwise({inShape:[2,4,8,8], outShape:[2,8,8,8]}), 'chmElementwise false on channel change (Conv)');
ok(!chmElementwise({inShape:[2,16], outShape:[2,8]}), 'chmElementwise false on width change (Linear)');
ok(!chmElementwise({inShape:[2,4,8,8], outShape:[2,4,4,4]}), 'chmElementwise false on downsample (Pool)');
// chmRange: the per-plane min/max that the colorbar (and the cell colors) use.
eq(chmRange([2,8], new Float32Array([0,1,2,3,  -5,4,9,1]), 0), {min:-5, max:9}, 'chmRange spans the whole 2-D grid');
// 4-D: each channel has its OWN range (why equal values can differ in color).
eq(chmRange([1,2,2,2], new Float32Array([1,2,3,4,  10,20,30,40]), 0), {min:1, max:4}, 'chmRange reads only channel 0');
eq(chmRange([1,2,2,2], new Float32Array([1,2,3,4,  10,20,30,40]), 1), {min:10, max:40}, 'chmRange reads only channel 1');

// ── mulberry32 (seeded PRNG) ───────────────────────────────────────────────
{
  const a = mulberry32(42), b = mulberry32(42);
  const seqA = [a(), a(), a()], seqB = [b(), b(), b()];
  eq(seqA, seqB, 'mulberry32 deterministic for same seed');
  ok(seqA.every(v => v >= 0 && v < 1), 'mulberry32 in [0,1)');
  ok(mulberry32(1)() !== mulberry32(2)(), 'mulberry32 differs by seed');
}

// ── makeDataset ────────────────────────────────────────────────────────────
{
  // Vector classification: [B=4, d=2] input, 3 classes, CrossEntropy
  const d = makeDataset([4, 2], 3, 'CrossEntropyLoss', 7);
  eq(d.meta.kind, 'cls', 'CE dataset is classification');
  eq(d.meta.sampleShape, [2], 'sampleShape strips batch dim');
  eq(d.meta.classes, 3, 'classes = outDim');
  ok(d.X.length === d.meta.nSamples * 2, 'X length = nSamples * sampleSize');
  ok(d.Y.length === d.meta.nSamples, 'one label per sample');
  ok(Array.from(d.Y).every(y => y >= 0 && y < 3), 'labels within [0,classes)');

  // Determinism
  const d2 = makeDataset([4, 2], 3, 'CrossEntropyLoss', 7);
  eq(Array.from(d.X), Array.from(d2.X), 'makeDataset X deterministic for same seed');
  eq(Array.from(d.Y), Array.from(d2.Y), 'makeDataset Y deterministic for same seed');

  // Image classification: [2,1,4,4]
  const img = makeDataset([2, 1, 4, 4], 4, 'CrossEntropyLoss', 3);
  eq(img.meta.sampleShape, [1, 4, 4], 'image sampleShape');
  ok(img.X.length === img.meta.nSamples * 16, 'image X length');

  // Regression: MSE gives element targets
  const reg = makeDataset([4, 3], 3, 'MSELoss', 5);
  eq(reg.meta.kind, 'reg', 'MSE dataset is regression');
  ok(reg.Y.length === reg.meta.nSamples * 3, 'reg targets sized per element');

  // Distribution: KLDiv rows sum to 1
  const kl = makeDataset([2, 5], 5, 'KLDivLoss', 9);
  eq(kl.meta.kind, 'dist', 'KLDiv dataset is distribution');
  let rowSum = 0; for (let j = 0; j < 5; j++) rowSum += kl.Y[j];
  approx(rowSum, 1, 'KLDiv target row sums to 1', 1e-5);
}

// ── regression targets are sized by the network's OUTPUT, not its input ────
// A regression loss compares ŷ to y element-for-element. Sizing the target by the
// input width made MSELoss read past the end of the target (→ NaN loss) whenever the
// network was wider than its input, and silently compare the wrong slice when narrower.
{
  eq(makeDataset([4, 2], 3, 'CrossEntropyLoss', 7).meta.targetSize, 1, 'cls targetSize = 1 label/sample');
  eq(makeDataset([2, 5], 5, 'KLDivLoss', 9).meta.targetSize, 5, 'dist targetSize = classes');

  // Wider output than input: Linear(4 → 16). This is the case that used to go NaN.
  const wide = makeDataset([8, 4], 16, 'MSELoss', 5, 32, 16);
  eq(wide.meta.targetSize, 16, 'reg targetSize follows the output size (wide)');
  ok(wide.Y.length === wide.meta.nSamples * 16, 'wide reg Y has one target per predicted element');
  ok(Array.from(wide.Y).every(Number.isFinite), 'wide reg targets are all finite (no NaN reads)');

  // Narrower output than input: Linear(16 → 2).
  const narrow = makeDataset([8, 16], 2, 'MSELoss', 5, 32, 2);
  eq(narrow.meta.targetSize, 2, 'reg targetSize follows the output size (narrow)');
  ok(narrow.Y.length === narrow.meta.nSamples * 2, 'narrow reg Y has one target per predicted element');

  // Conv feature-map output [B,2,4,4]: outSize = 2*4*4 = 32, while the last dim is only 4.
  const conv = makeDataset([8, 1, 4, 4], 4, 'MSELoss', 5, 32, 32);
  eq(conv.meta.targetSize, 32, 'reg targetSize uses C·H·W, not just the last dim');
  ok(conv.Y.length === conv.meta.nSamples * 32, 'conv reg Y covers the whole feature map');

  // Omitting outSize falls back to the input width (old behavior).
  eq(makeDataset([4, 3], 3, 'MSELoss', 5).meta.targetSize, 3, 'reg targetSize falls back to sampleSize');

  // Targets stay a deterministic function of the input, and X is untouched by the sizing.
  const a = makeDataset([8, 4], 16, 'MSELoss', 5, 32, 16);
  eq(Array.from(a.Y), Array.from(wide.Y), 'reg targets deterministic for same seed');
  eq(Array.from(a.X), Array.from(wide.X), 'reg inputs deterministic for same seed');
  eq(Array.from(makeDataset([8, 4], 16, 'MSELoss', 5, 32, 4).X), Array.from(wide.X),
     'output width does not perturb the generated inputs');
}

// ── makeOverfitDataset ─────────────────────────────────────────────────────
{
  const input = { shape: [1, 4], data: Float32Array.from([0.5, -0.25, 1, 0]) };

  _setDataGlobals(3, 2);
  const cls = makeOverfitDataset(input, 5, 'CrossEntropyLoss', 5);
  eq(cls.meta.kind, 'cls', 'overfit CE is classification');
  eq(cls.meta.nSamples, 1, 'overfit dataset holds exactly one sample');
  eq(cls.meta.targetSize, 1, 'overfit cls targetSize = 1');
  eq(Array.from(cls.Y), [2], 'overfit label is the chosen target class');
  eq(Array.from(cls.X), Array.from(input.data), 'overfit X is the real input tensor');

  const dist = makeOverfitDataset(input, 4, 'KLDivLoss', 4);
  eq(dist.meta.targetSize, 4, 'overfit dist targetSize = classes');
  eq(Array.from(dist.Y), [0, 0, 1, 0], 'overfit dist target peaks on the chosen class');

  // Regression target is sized by the OUTPUT and independent of the input (memorization).
  const reg = makeOverfitDataset(input, 3, 'MSELoss', 3);
  eq(reg.meta.kind, 'reg', 'overfit MSE is regression');
  eq(reg.meta.targetSize, 3, 'overfit reg targetSize follows the output size');
  ok(reg.Y.length === 3, 'overfit reg Y has one target per predicted element');
  ok(Array.from(reg.Y).every(v => Number.isFinite(v) && v >= -1 && v <= 1), 'overfit reg target in [-1,1]');

  // Wider output than the 4-element input: the old sizing produced a 4-wide target.
  const wide = makeOverfitDataset(input, 10, 'MSELoss', 10);
  ok(wide.Y.length === 10, 'overfit reg target widens with the network output');
  ok(Array.from(wide.Y).every(Number.isFinite), 'wide overfit reg targets all finite');

  // Same seed → same memorization target.
  _setDataGlobals(3, 2);
  eq(Array.from(makeOverfitDataset(input, 3, 'MSELoss', 3).Y), Array.from(reg.Y),
     'overfit reg target deterministic for same seed');
}

// ── batchAccuracy ──────────────────────────────────────────────────────────
{
  // 2 rows, 3 classes; row0 argmax=2, row1 argmax=0
  const pred = Float32Array.from([0.1, 0.2, 0.9,  0.8, 0.1, 0.1]);
  const labels = Int32Array.from([2, 0]);
  approx(batchAccuracy(pred, labels, 2, 3), 1, 'all correct → 1.0');
  approx(batchAccuracy(pred, Int32Array.from([0, 0]), 2, 3), 0.5, 'half correct → 0.5');
  eq(batchAccuracy(pred, labels, 2, 1), null, 'C<2 → null (no accuracy)');
}

// ── filmDownsample ──────────────────────────────────────────────────────────
{
  // 2 channels, 2x2 each: mean over channels then (already ≤16) identity grid.
  // ch0 = [[1,2],[3,4]], ch1 = [[3,4],[5,6]] → mean = [[2,3],[4,5]]
  const data = Float32Array.from([1,2,3,4,  3,4,5,6]);
  const r = filmDownsample(data, 2, 2, 2);
  eq([r.w, r.h], [2, 2], 'filmDownsample spatial keeps small dims');
  eq(Array.from(r.grid), [2,3,4,5], 'filmDownsample means over channels');

  // Large spatial pools down to ≤16 on each axis.
  const big = new Float32Array(1 * 32 * 32).fill(7);
  const rb = filmDownsample(big, 1, 32, 32);
  ok(rb.w <= 16 && rb.h <= 16, 'filmDownsample pools spatial to <=16');
  ok(rb.grid.length === rb.w * rb.h, 'filmDownsample grid length matches w*h');
  approx(rb.grid[0], 7, 'filmDownsample area-average of constant is the constant');

  // Vector path: C=1,H=1,W=D, width capped at 32, height 1.
  const vec = Float32Array.from(Array.from({length: 40}, (_, i) => i));
  const rv = filmDownsample(vec, 1, 1, 40);
  eq(rv.h, 1, 'filmDownsample vector height is 1');
  ok(rv.w <= 32, 'filmDownsample vector width capped at 32');
}

// ── filmEligibleLayers ──────────────────────────────────────────────────────
{
  const network = [{type:'Conv2d'}, {type:'ReLU'}, {type:'Conv2d'}, {type:'Flatten'}, {type:'Linear'}, {type:'CrossEntropyLoss'}];
  // trace[idx+1].outShape includes batch dim first.
  const trace = [
    { outShape: [1,1,8,8] },      // input
    { outShape: [1,4,8,8] },      // Conv2d #1  → spatial
    { outShape: [1,4,8,8] },      // ReLU       → spatial
    { outShape: [1,8,4,4] },      // Conv2d #2  → spatial
    { outShape: [1,128] },        // Flatten    → vector
    { outShape: [1,10] },         // Linear     → vector
    { outShape: [1] },            // loss (scalar) → not eligible
  ];
  const r = filmEligibleLayers(network, trace);
  const idxs = r.layers.map(l => l.idx);
  eq(idxs, [0,1,2,3,4], 'eligible = spatial + vector layers, loss excluded');
  eq(r.layers.find(l => l.idx===2).label, 'Conv2d #2', 'per-type count spans all layers');
  eq(r.layers.find(l => l.idx===2).kind, 'spatial', 'conv is spatial');
  eq(r.layers.find(l => l.idx===4).kind, 'vector', 'linear is vector');
  eq(r.def, 2, 'default pick = last spatial layer idx');
}
{
  // No spatial layers → default is last vector.
  const network = [{type:'Linear'}, {type:'Linear'}, {type:'MSELoss'}];
  const trace = [{outShape:[1,4]}, {outShape:[1,8]}, {outShape:[1,4]}, {outShape:[1]}];
  const r = filmEligibleLayers(network, trace);
  eq(r.def, 1, 'no spatial → default = last vector idx');
}

// ── overfitAutoLoss ─────────────────────────────────────────────────────────
{
  // cnn preset: final Linear → 4 logits, input 1×16×16=256 → classification.
  eq(overfitAutoLoss(1, 4, 256), 'CrossEntropyLoss', 'vector out ≠ input → CrossEntropyLoss');
  // deep_cnn: 10 logits, input 256 → classification.
  eq(overfitAutoLoss(1, 10, 256), 'CrossEntropyLoss', '10-way vector out → CrossEntropyLoss');
  // resnet: spatial out 4×8×8=256 == input 256 → reconstruction/regression.
  eq(overfitAutoLoss(3, 256, 256), 'MSELoss', 'spatial out → MSELoss');
  // linear autoencoder: vector out 16 == input 16 → reconstruction.
  eq(overfitAutoLoss(1, 16, 16), 'MSELoss', 'vector out == input → MSELoss');
}

// ── classPattern ────────────────────────────────────────────────────────────
{
  const H = 16, W = 16, cx = 8, cy = 8;   // center pixel
  // Disc (class 0): center is filled, far corner is empty.
  ok(classPattern(0, cx, cy, H, W) === 1, 'disc filled at center');
  ok(classPattern(0, 0, 0, H, W) === 0, 'disc empty at corner');
  // Ring (class 1): hollow — center empty, mid-radius filled.
  ok(classPattern(1, cx, cy, H, W) === 0, 'ring hollow at center');
  // Plus (class 2): center filled, off-axis corner empty.
  ok(classPattern(2, cx, cy, H, W) === 1, 'plus filled at center');
  ok(classPattern(2, 1, 1, H, W) === 0, 'plus empty off-axis');
  // Distinct classes should not all produce identical images.
  const sig = k => Array.from({length: H*W}, (_, i) => classPattern(k, i % W, (i / W) | 0, H, W)).join('');
  ok(sig(0) !== sig(1) && sig(2) !== sig(3) && sig(4) !== sig(5), 'shape classes are visually distinct');
  // Output is always 0 or 1, and wraps for cls >= 8.
  ok([0,1].includes(classPattern(9, 3, 5, H, W)), 'pattern is binary and wraps past 8');
}

// ── shapeError / chainShape: does an input actually fit a network? ──────────
// predictShape is deliberately forgiving; shapeError is the strict counterpart
// the input panel consults before promising a mode fits.
{
  const L = (type, params={}) => ({type, params});
  // Rank mistakes, named by the layer that rejects them.
  ok(/4-D/.test(shapeError('Conv2d', {in_channels:1}, [4,16])), 'Conv2d rejects a 2-D tensor');
  ok(/4-D/.test(shapeError('Patchify', {patch_size:4}, [1,6,16])), 'Patchify rejects a 3-D tensor');
  ok(/2-D/.test(shapeError('Linear', {in_features:16}, [1,3,16,16])), 'Linear rejects a 4-D tensor');
  ok(/token ids/.test(shapeError('Embedding', {}, [1,3,32,32])), 'Embedding rejects an image');
  ok(/3-D/.test(shapeError('ScaledDotProductAttention', {embed_dim:16}, [4,16])), 'attention rejects a 2-D tensor');
  // Width mismatches predictShape would have let through silently.
  ok(/8 input features/.test(shapeError('Linear', {in_features:8}, [4,16])), 'Linear catches a width mismatch');
  ok(/3 input channels/.test(shapeError('Conv2d', {in_channels:3}, [4,1,16,16])), 'Conv2d catches a channel mismatch');
  ok(/embed_dim 16/.test(shapeError('ScaledDotProductAttention', {embed_dim:16}, [1,6,8])), 'attention catches a width mismatch');
  ok(/divisible by 4/.test(shapeError('Patchify', {patch_size:4}, [1,3,32,21])), 'Patchify catches an indivisible image');
  // Valid shapes report no error.
  eq(shapeError('Linear', {in_features:16}, [4,16]), null, 'Linear accepts a matching width');
  eq(shapeError('Linear', {in_features:48}, [1,16,48]), null, 'Linear accepts rank 3 (per-token)');
  eq(shapeError('Patchify', {patch_size:4}, [1,3,32,32]), null, 'Patchify accepts a divisible image');
  eq(shapeError('ReLU', {}, [1,6,16]), null, 'activations accept any shape');

  // A whole network, end to end.
  const vit = [L('Patchify',{patch_size:4}), L('Linear',{in_features:48,out_features:16}),
               L('PositionalEncoding',{}), L('LayerNorm',{normalized_shape:16}),
               L('ScaledDotProductAttention',{embed_dim:16,num_heads:4})];
  eq(chainShape(vit, [1,3,16,16]).shape, [1,16,16], 'chainShape walks the ViT stack');
  eq(chainShape(vit, [1,3,16,16]).failIdx, -1, 'ViT accepts a 16×16 image');
  // A 32×32 image needs the first Linear re-dimensioned (48 → 3*4*4 is the same
  // here, patch count changes not patch width) — the chain still resolves.
  eq(chainShape(vit, [1,3,32,32]).shape, [1,64,16], 'ViT scales to a 32×32 image');
  // The Linear-first MLP cannot take an image, and says which layer refused.
  const mlp = [L('Linear',{in_features:8,out_features:16}), L('ReLU',{})];
  eq(chainShape(mlp, [1,3,32,32]).failIdx, 0, 'MLP rejects an image at layer 0');
  ok(/Linear/.test(chainShape(mlp, [1,3,32,32]).error), 'rejection names the layer');
  // The conv discriminator does take one.
  const ganD = [L('Conv2d',{in_channels:1,out_channels:8,kernel_size:3,stride:2,padding:1}),
                L('LeakyReLU',{}),
                L('Conv2d',{in_channels:8,out_channels:16,kernel_size:3,stride:2,padding:1}),
                L('LeakyReLU',{}), L('Flatten',{}),
                L('Linear',{in_features:256,out_features:1}), L('Sigmoid',{})];
  eq(chainShape(ganD, [4,1,16,16]).shape, [4,1], 'GAN discriminator resolves to one logit');
  eq(chainShape([], [1,3,8,8]).failIdx, -1, 'an empty network rejects nothing');

  // Residual merges: Add reads trace[idx-skip] and trace[0] is the input, so a
  // channel-changing conv inside the block breaks the shortcut. Catching this in
  // the dry run is what stops the image panel promising a fit that then throws.
  const res = c => [L('Conv2d',{in_channels:c,out_channels:4,kernel_size:3,stride:1,padding:1}),
                    L('ReLU',{}),
                    L('Conv2d',{in_channels:4,out_channels:4,kernel_size:3,stride:1,padding:1}),
                    L('Add',{skip:3}), L('ReLU',{})];
  eq(chainShape(res(4), [2,4,8,8]).failIdx, -1, 'residual block resolves when channels are preserved');
  eq(chainShape(res(4), [2,4,8,8]).shape, [2,4,8,8], 'residual block is shape-preserving');
  const broken = chainShape(res(3), [1,3,22,32]);
  eq(broken.failIdx, 3, 'a 3-channel image into a 4-channel residual fails at the Add');
  ok(/residual can't add/.test(broken.error), 'the residual failure explains both sides');
  // A skip reaching past the network input is an identity in the engine, not an error.
  eq(chainShape([L('ReLU',{}), L('Add',{skip:9})], [2,4]).failIdx, -1, 'an over-long skip is not an error');
}

// ── patchCrop: trim an image to a patch-divisible size ──────────────────────
{
  const patchNet = [{type:'Patchify', params:{patch_size:4}}];
  eq(patchCrop(32, 32, patchNet), [32,32], 'already divisible: unchanged');
  eq(patchCrop(32, 21, patchNet), [32,20], 'trims the odd width down to a multiple of 4');
  eq(patchCrop(21, 32, patchNet), [20,32], 'trims the odd height');
  eq(patchCrop(3, 3, patchNet), [3,3], 'too small to crop: left alone rather than zeroed');
  eq(patchCrop(32, 21, [{type:'Conv2d', params:{}}]), [32,21], 'no Patchify: no crop');
  eq(patchCrop(32, 21, []), [32,21], 'empty network: no crop');
}

// ── Presets: the minimal attention example, and an image-capable GAN ────────
{
  const preset = name => {
    const i = SCRIPT.indexOf(`name==='${name}'`);
    return i < 0 ? '' : SCRIPT.slice(i, SCRIPT.indexOf("} else if (name===", i + 10) + 1 || undefined);
  };
  const min = preset('attn_min');
  ok(min.length > 0, 'attn_min preset exists');
  ok(/embedding_dim:4/.test(min), 'attn_min uses a 4-dim embedding');
  ok(/num_heads:1/.test(min), 'attn_min uses a single head');
  ok(!/PositionalEncoding|LayerNorm|Add|ReLU/.test(min), 'attn_min has no norm, residual or feed-forward');
  ok(/tokenText.*'the cat sat'/.test(min), 'attn_min defaults to a 3-word sentence');
  ok(SCRIPT.includes('attn_min:'), 'attn_min has a PRESET_INFO description');
  const d = preset('gan_d');
  ok(/Conv2d/.test(d), 'GAN discriminator is conv-first so it can take an image');
  ok(!/add\('BatchNorm/.test(d), 'GAN discriminator adds no BatchNorm (a single image is a batch of 1)');
}

// ── APP_VERSION matches package.json ──
// The header version is a hardcoded const (no build step can inject it), so it
// silently drifts from package.json. Pin them together.
{
  const pkg = JSON.parse(readFileSync(join(__dirname, '..', 'package.json'), 'utf8'));
  const m = SCRIPT.match(/const APP_VERSION\s*=\s*'([^']+)'/);
  ok(!!m, 'APP_VERSION const found');
  eq(m && m[1], pkg.version, 'APP_VERSION matches package.json version');
}

// ── results ─────────────────────────────────────────────────────────────────
console.log(`\nTensorTrace tests: ${passed} passed, ${failed} failed\n`);
if (failed) { console.error(fails.join('\n\n')); process.exit(1); }
console.log('All tests passed ✓');
