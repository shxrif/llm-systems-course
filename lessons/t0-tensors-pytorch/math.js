// Lesson 0.10, "Tensors in PyTorch": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-tensors-pytorch/ (README.txt says how each was saved) and the Qwen3-8B config.
// tests/check-t0-tensors-pytorch.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
const D = 't0-tensors-pytorch/';
const TEN = D + 'pytorch-2.9-tensors.txt', ATT = D + 'pytorch-2.9-tensor_attributes.txt', MOD = D + 'pytorch-2.9-module.txt', NOG = D + 'pytorch-2.9-nograd.txt', AUT = D + 'pytorch-2.9-autograd-mechanics.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  tensor: ['A torch.Tensor is a multi-dimensional matrix containing elements of a single data type.', TEN],
  dtype: ['create a tensor of the default dtype (typically torch.float32 )', TEN],
  copies: ['torch.tensor() always copies data .', TEN],
  storage: ['Each strided tensor has an associated torch.Storage , which holds its data.', ATT],
  strides: ['Strides are a list of integers: the k-th stride represents the jump in the memory necessary to go from one element to the next one in the k-th dimension of the Tensor.', ATT],
  view: ['Returns a new tensor with the same data as the self tensor but of a different shape .', TEN],
  contig: ['Returns True if self tensor is contiguous in memory in the order specified by memory format.', TEN],
  flag: ['requires_grad is a flag, defaulting to false unless wrapped in a nn.Parameter', AUT],
  record: ['During the forward pass, an operation is only recorded in the backward graph if at least one of its input tensors require grad.', AUT],
  accum: ['During the backward pass ( .backward() ), only leaf tensors with requires_grad=True will have gradients accumulated into their .grad fields.', AUT],
  zero: ['Reset gradients of all model parameters.', MOD],
  nograd: ['Disabling gradient calculation is useful for inference, when you are sure that you will not call Tensor.backward() .', NOG],
  saves: ['It will reduce memory consumption for computations that would otherwise have requires_grad=True .', NOG],
  update: ["when performing the training update you'd like to update parameters in-place without the update being recorded by autograd.", AUT],
  module: ['Base class for all neural network modules.', MOD],
  nested: ['Modules can also contain other Modules, allowing them to be nested in a tree structure.', MOD],
  params: ['Return an iterator over module parameters. This is typically passed to an optimizer.', MOD],
  fwdHook: ['The hook will be called every time after forward() has computed an output.', MOD],
  fwdMod: ['The hook can modify the output.', MOD],
  bwdHook: ['The hook will be called every time the gradients with respect to a module are computed', MOD],
  inplace: ['Supporting in-place operations in autograd is a hard matter, and we discourage their use in most cases.', AUT],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  tensors: { label: 'PyTorch 2.9 documentation, torch.Tensor', url: 'https://pytorch.org/docs/2.9/tensors.html' },
  attrs: { label: 'PyTorch 2.9 documentation, Tensor attributes (dtype, strides)', url: 'https://pytorch.org/docs/2.9/tensor_attributes.html' },
  module: { label: 'PyTorch 2.9 documentation, torch.nn.Module', url: 'https://pytorch.org/docs/2.9/generated/torch.nn.Module.html' },
  nograd: { label: 'PyTorch 2.9 documentation, torch.no_grad', url: 'https://pytorch.org/docs/2.9/generated/torch.no_grad.html' },
  autograd: { label: 'PyTorch 2.9 documentation, Autograd mechanics', url: 'https://pytorch.org/docs/2.9/notes/autograd.html' },
  qwen3Config: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

// ---- the toys (ours, for teaching; not PyTorch code and not from any model) ------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const SEED = 7, COUNT = 6, SHAPE = [2, 3];
export const BOWL = { a: 3, b: 1, k: 10 };            // loss = (w1 - 3)^2 + 10 (w2 + 1)^2, the bowl of lesson 0.4
export const START = [0, 0], LR = 0.05;
export const HOOK = { w: 2, b: 1, x: 3, scale: 10 };  // forward(x) = w * x + b; the second hook multiplies the output
export const QW = { vocab: 151936, hidden: 4096, bytesPer: 2 };   // vocab_size, hidden_size, BF16 from the Qwen3-8B config

export const f2 = (x) => x.toFixed(2);
export const pt = (v) => `(${v.map(f2).join(', ')})`;
export const ints = (v) => `(${v.join(', ')})`;

export const FORMULA = {
  loss: 'loss = (w1 - 3)² + 10 × (w2 + 1)²',
  at: 'storage[offset + i × stride0 + j × stride1]',
  step: 'w = w - lr × w.grad',
  hook: 'forward(x) = w × x + b',
  table: 'embedding table = vocab_size × hidden_size',
};
export const CMD = {
  seed: 'x = x × 48271 mod 2147483647',
  tensor: 'torch.tensor([[..], [..]])', shape: 'x.shape', stride: 'x.stride()', t: 'x.t()', view: 'x.view(3, 2)',
  req: 'w = torch.tensor(0.0, requires_grad=True)', back: 'loss.backward()', grad: 'w.grad', zero: 'w.grad.zero_()',
  nograd: 'with torch.no_grad():', module: 'class Net(nn.Module)', params: 'model.parameters()', zeroGrad: 'optimizer.zero_grad()',
  hook: 'module.register_forward_hook(hook)', bhook: 'module.register_full_backward_hook(hook)',
  detach: 'x.detach()', dtype: 'x.dtype',
};

// ---- a tiny strided tensor: one storage, shape, strides, offset ----------------------------------------------------------------
const defaultStrides = (shape) => shape.map((_, i) => shape.slice(i + 1).reduce((a, b) => a * b, 1));
const T = (storage, shape, strides) => ({ storage, shape, strides });
const at = (t, i, j) => t.storage[i * t.strides[0] + j * t.strides[1]];
const rows = (t) => Array.from({ length: t.shape[0] }, (_, i) => Array.from({ length: t.shape[1] }, (_, j) => at(t, i, j)));
const isContig = (t) => t.strides.every((v, i) => v === defaultStrides(t.shape)[i]);
const transpose = (t) => T(t.storage, [t.shape[1], t.shape[0]], [t.strides[1], t.strides[0]]);
const reshaped = (t, shape) => T(t.storage, shape, defaultStrides(shape));
const rowsText = (r) => `[${r.map((x) => `[${x.join(', ')}]`).join(', ')}]`;
export { rowsText };

// ---- a tiny autograd: values that remember how they were made --------------------------------------------------------------------
let gradOn = true;
class V {
  constructor(data, req = false) { this.data = data; this.req = req; this.grad = 0; this.parents = []; this.back = null; }
}
const make = (data, parents, back) => {
  const req = gradOn && parents.some((p) => p.req);
  const v = new V(data, req);
  if (req) { v.parents = parents; v.back = back; }
  return v;
};
const add = (a, b) => make(a.data + b.data, [a, b], (o) => { if (a.req) a.grad += o.grad; if (b.req) b.grad += o.grad; });
const mul = (a, b) => make(a.data * b.data, [a, b], (o) => { if (a.req) a.grad += o.grad * b.data; if (b.req) b.grad += o.grad * a.data; });
const konst = (x) => new V(x, false);
function lossOf(w1, w2) {
  const t1 = add(w1, konst(-BOWL.a)), t2 = add(w2, konst(BOWL.b));
  return add(mul(t1, t1), mul(konst(BOWL.k), mul(t2, t2)));
}
function opsIn(root) {
  const seen = new Set(); let n = 0;
  const walk = (v) => { if (seen.has(v)) return; seen.add(v); if (v.back) n++; v.parents.forEach(walk); };
  walk(root); return n;
}
function backward(root) {
  const order = [], seen = new Set();
  const topo = (v) => { if (seen.has(v)) return; seen.add(v); v.parents.forEach(topo); order.push(v); };
  topo(root); root.grad = 1;
  for (let i = order.length - 1; i >= 0; i--) if (order[i].back) order[i].back(order[i]);
}
const noGrad = (fn) => { const keep = gradOn; gradOn = false; try { return fn(); } finally { gradOn = keep; } };

function autogradDemo() {
  const w1 = new V(START[0], true), w2 = new V(START[1], true);
  const l = lossOf(w1, w2);
  const ops = opsIn(l);
  backward(l);
  const g1 = [w1.grad, w2.grad];
  backward(lossOf(w1, w2));                      // a second backward without zeroing: gradients add up
  const g2 = [w1.grad, w2.grad];
  w1.grad = 0; w2.grad = 0;                      // zero the gradients
  backward(lossOf(w1, w2));
  const g3 = [w1.grad, w2.grad];
  noGrad(() => { w1.data -= LR * w1.grad; w2.data -= LR * w2.grad; });   // the update, not recorded
  const after = noGrad(() => lossOf(w1, w2));
  return { loss: l.data, ops, g1, g2, g3, w: [w1.data, w2.data], lossAfter: after.data, opsAfter: opsIn(after), reqAfter: after.req };
}

// ---- a tiny module with forward hooks ----------------------------------------------------------------------------------------------
function hookDemo() {
  const mod = { hooks: [], forward: (x) => HOOK.w * x + HOOK.b };
  const call = (x) => { let out = mod.forward(x); for (const h of mod.hooks) { const r = h(mod, [x], out); if (r !== undefined) out = r; } return out; };
  let saw = null;
  mod.hooks.push((m, args, out) => { saw = out; });              // watch: returns nothing
  mod.hooks.push((m, args, out) => out * HOOK.scale);             // change: returns a new output
  const plain = mod.forward(HOOK.x), got = call(HOOK.x);
  return { plain, saw, got };
}

export function story() {
  const storage = []; let x = SEED;
  for (let i = 0; i < COUNT; i++) { x = x * RNG.mul % RNG.mod; storage.push(x % 10); }
  const a = T(storage, SHAPE, defaultStrides(SHAPE));
  const t = transpose(a), v = reshaped(a, [SHAPE[1], SHAPE[0]]);
  const ag = autogradDemo(), hk = hookDemo();
  const table = QW.vocab * QW.hidden;
  return {
    storage, a, t, v, aRows: rows(a), tRows: rows(t), vRows: rows(v), aContig: isContig(a), tContig: isContig(t), vContig: isContig(v),
    sameStorage: t.storage === a.storage && v.storage === a.storage,
    ag, hk, table, tableBytes: table * QW.bytesPer, tableGB: table * QW.bytesPer / 1e9,
  };
}

export const WORK = {
  lead: 'Use this when you read or write PyTorch code: a training step, a model class, or a debugging print.',
  rows: [
    { want: 'Know what a tensor in your code holds.', do: 'Print its shape, its dtype and its device before and after each step you are unsure about.', check: 'Compare the printed shape with the shape you worked out on paper; a mismatch is a bug in one of them.' },
    { want: 'Find out whether two tensors share memory.', do: 'Print the strides of both and compare them; a transpose or a view only changes the shape and strides.', check: 'Change one element in place and see whether the other tensor shows the same change.' },
    { want: 'Stop gradients from piling up.', do: 'Zero the gradients once per step, before the backward call, and run evaluation code under no_grad.', check: 'Print one gradient after two backward calls and confirm it is not simply doubled.' },
    { want: 'Look inside a model without editing it.', do: 'Register a forward hook on the layer you care about and print what it sees.', check: 'Remove the hook afterwards and confirm the model output is unchanged.' },
    { want: 'Try the ideas on real PyTorch.', do: 'Install PyTorch, then run `real_pytorch.py` from the lesson folder and read each printed line.', check: 'Compare the printed shapes and slopes with the toy of this lesson; any difference is worth finding out.' },
  ],
};

export const DEEPER = [
  { title: 'PyTorch 2.9 documentation, torch.Tensor', url: SOURCES.tensors.url, why: 'The full list of what a tensor can do, with the rules for copies and views.' },
  { title: 'PyTorch 2.9 documentation, torch.nn.Module', url: SOURCES.module.url, why: 'How modules nest, how parameters are found, and every kind of hook.' },
  { title: 'PyTorch 2.9 documentation, Autograd mechanics', url: SOURCES.autograd.url, why: 'How the graph is built in the forward pass and walked backward, and when to switch it off.' },
];

export function quiz() {
  const s = story(), g = s.ag;
  return [
    { q: 'What three things describe a tensor, and what is a stride?',
      a: `A shape, a data type and numbers kept in storage. A stride is, in the docs' words, "${say('strides')}" Our toy tensor has shape ${ints(SHAPE)} and strides ${ints(s.a.strides)}.` },
    { q: 'Does transposing a tensor copy its numbers?',
      a: `In our toy, no: the transpose shares the same storage and only swaps the shape to ${ints(s.t.shape)} and the strides to ${ints(s.t.strides)}. The docs describe a view as having "the same data" but a different shape.` },
    { q: 'What does calling backward twice without zeroing do?',
      a: `The gradients add up. In our toy the gradient at the start is ${pt(g.g1)} after one backward call and ${pt(g.g2)} after two; after zeroing and one more call it is ${pt(g.g3)} again.` },
    { q: 'Why run the weight update under no_grad?',
      a: `The update is arithmetic on the weights, and it should not be recorded in the graph. In our toy, the update at learning rate ${LR} moves the weights to ${pt(g.w)}, and the loss there is ${f2(g.lossAfter)} with ${g.opsAfter} operations recorded.` },
    { q: 'What can a forward hook do?',
      a: `It runs after the module's forward and can read the output, or return a new one. In our toy, forward gives ${s.hk.plain}, the first hook sees ${s.hk.saw}, and the caller gets ${s.hk.got} after the second hook multiplies it by ${HOOK.scale}.` },
  ];
}
