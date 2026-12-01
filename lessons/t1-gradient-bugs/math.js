// Lesson 1.3, "Gradient bugs": the single source of truth for every fact and number.
// Facts: saved files under sources/t1-gradient-bugs/ (README.txt says how each was saved).
// tests/check-t1-gradient-bugs.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '27 Nov 2026';
const D = 't1-gradient-bugs/';
const MECH = D + 'pytorch-2.9-autograd-mechanics.txt', BWD = D + 'pytorch-2.9-tensor-backward.txt', DET = D + 'pytorch-2.9-tensor-detach.txt', ZG = D + 'pytorch-2.9-optimizer-zero_grad.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  accum: ['This function accumulates gradients in the leaves - you might need to zero .grad attributes or set them to None before calling it.', BWD],
  chain: ['The graph is differentiated using the chain rule.', BWD],
  detachNew: ['Returns a new Tensor, detached from the current graph. The result will never require gradient.', DET],
  detachShare: ['Returned Tensor shares the same storage with the original one. In-place modifications on either of them will be seen, and may trigger errors in correctness checks.', DET],
  setNone: ['Instead of setting to zero, set the grads to None.', ZG],
  noneGuar: ['are guaranteed to be None for params that did not receive a gradient.', ZG],
  zeroSkip: ['torch.optim optimizers have a different behavior if the gradient is 0 or None (in one case it does the step with a gradient of 0 and in the other it skips the step altogether).', ZG],
  overwrite: ['In-place operations can potentially overwrite values required to compute gradients.', MECH],
  discourage: ['Supporting in-place operations in autograd is a hard matter, and we discourage their use in most cases.', MECH],
  counter: ['Every tensor keeps a version counter, that is incremented every time it is marked dirty in any operation.', MECH],
  saveVer: ['When a Function saves any tensors for backward, a version counter of their containing Tensor is saved as well.', MECH],
  raise: ['Once you access self.saved_tensors it is checked, and if it is greater than the saved value an error is raised.', MECH],
  correct: ["This ensures that if you're using in-place functions and not seeing any errors, you can be sure that the computed gradients are correct.", MECH],
  noGrad: ["when performing the training update you'd like to update parameters in-place without the update being recorded by autograd.", MECH],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  autograd: { label: 'PyTorch 2.9 documentation, Autograd mechanics', url: 'https://pytorch.org/docs/2.9/notes/autograd.html' },
  backward: { label: 'PyTorch 2.9 documentation, torch.Tensor.backward', url: 'https://pytorch.org/docs/2.9/generated/torch.Tensor.backward.html' },
  detach: { label: 'PyTorch 2.9 documentation, torch.Tensor.detach', url: 'https://pytorch.org/docs/2.9/generated/torch.Tensor.detach.html' },
  zeroGrad: { label: 'PyTorch 2.9 documentation, torch.optim.Optimizer.zero_grad', url: 'https://pytorch.org/docs/2.9/generated/torch.optim.Optimizer.zero_grad.html' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;

// ---- our running example (ours, for teaching; no GPU, no PyTorch run) -------------------------------------------------------
// Two weights in a row: a = w1 × x, o = w2 × a, loss = mean of (o − t)². The right answer is w1 × w2 = TARGET.
// The data come from the Park-Miller generator (x = x × 48271 mod 2147483647), the same in JavaScript and Python.
export const DATA = { n: 8, seed: 1, lo: 0.5, span: 2001, target: 1.5 };
export const INIT = { w1: 0.6, w2: 0.75 };
export const PT = '2.9';              // the PyTorch docs version we quote
export const LR = 0.03;
export const STEPS = 20;
export const SHOW = [0, 5, 10, 20];
export const EDIT = 1;                 // the in-place edit: a gets this added after the forward pass
export const VER = { saved: 0, after: 1 };   // version counter when saved, and after the edit (our model of the documented rule)
export const FORMULA = {
  model: 'a = w1 × x;  o = w2 × a;  loss = mean of (o − t) × (o − t)',
  accum: '.grad after k backward calls = sum of the k gradients',
  grads: 'dL/dw2 = dL/do × a;  dL/dw1 = dL/do × w2 × x',
  step: 'w = w − lr × .grad',
};
export const CMD = {
  zero: 'optimizer.zero_grad()', backward: 'loss.backward()', detach: 'a.detach()', step: 'optimizer.step()', none: 'set_to_none=True',
  inplace: 'a.add_(1)', gradNone: 'w1.grad is None',
};

export const pm = (x) => (x * 48271) % 2147483647;
export function data() {
  let x = DATA.seed; const xs = [];
  for (let i = 0; i < DATA.n; i++) { x = pm(x); xs.push(DATA.lo + (x % DATA.span) / 1000); }
  return { xs, ts: xs.map((v) => DATA.target * v) };
}
// One forward and backward pass over all the data: the loss and the two gradients (the chain rule, lesson 0.3).
export function grads(w1, w2, d = data()) {
  const n = DATA.n; let L = 0, g1 = 0, g2 = 0;
  for (let i = 0; i < n; i++) {
    const a = w1 * d.xs[i], o = w2 * a, e = o - d.ts[i];
    L += (e * e) / n; const go = (2 * e) / n;
    g2 += go * a; g1 += go * w2 * d.xs[i];
  }
  return { L, g1, g2 };
}
// mode: 'ok' (zero each step), 'noZero' (never zero: gradients pile up), 'detach' (a is cut from w1, so w1 gets nothing)
export function train(mode, d = data()) {
  let w1 = INIT.w1, w2 = INIT.w2; const acc = [0, 0], losses = [];
  for (let k = 0; k <= STEPS; k++) {
    let { L, g1, g2 } = grads(w1, w2, d);
    losses.push(L);
    if (k === STEPS) break;
    if (mode === 'detach') g1 = 0;
    if (mode === 'noZero') { acc[0] += g1; acc[1] += g2; g1 = acc[0]; g2 = acc[1]; }
    w1 -= LR * g1; w2 -= LR * g2;
  }
  return { losses, w1, w2, product: w1 * w2 };
}

export function story() {
  const d = data();
  const first = grads(INIT.w1, INIT.w2, d);
  const double = { g1: first.g1 + first.g1, g2: first.g2 + first.g2 };
  const ratio = double.g1 / first.g1;
  const ok = train('ok', d), noZero = train('noZero', d), detach = train('detach', d);
  // in-place edit on one sample: the saved value of a changes after the forward pass
  const x0 = d.xs[0], t0 = d.ts[0];
  const a = INIT.w1 * x0, o = INIT.w2 * a, go = 2 * (o - t0);
  const edited = a + EDIT;
  const inplace = { x0, a, edited, go, right: go * a, wrong: go * edited, off: Math.abs(go * edited - go * a) };
  const at = (r, k) => r.losses[k];
  const last = (r) => r.losses[STEPS];
  return { d, first, double, ratio, ok, noZero, detach, inplace, at, last, lossStart: ok.losses[0], target: DATA.target, n: DATA.n, steps: STEPS };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`data: ${DATA.n} inputs ${s.d.xs.map(f3).join(' ')}; target slope ${DATA.target}`);
  out.push(`one backward: dL/dw1 = ${f4(s.first.g1)}, dL/dw2 = ${f4(s.first.g2)}`);
  out.push(`second backward without zeroing: .grad = ${f4(s.double.g1)}, ${f4(s.double.g2)} (${f2(s.ratio)} times)`);
  for (const [name, r] of [['zero each step', s.ok], ['never zeroed', s.noZero], ['a detached', s.detach]]) {
    out.push(`${name}: loss at steps ${SHOW.join(', ')} = ${SHOW.map((k) => f4(r.losses[k])).join(', ')}; w1 = ${f4(r.w1)}, w2 = ${f4(r.w2)}`);
  }
  const i = s.inplace;
  out.push(`in place: saved a = ${f4(i.a)}, edited a = ${f4(i.edited)}; version ${VER.saved} -> ${VER.after}; right dL/dw2 = ${f4(i.right)}, unchecked = ${f4(i.wrong)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when a training run looks fine on the loss but behaves oddly, or when you write a custom training step and want to trust its gradients.',
  rows: [
    { want: 'Be sure each step uses only its own gradients.', do: 'Zero the gradients once per optimizer step (or once per accumulation cycle, if you accumulate on purpose) and keep that call in one obvious place.', check: 'Call backward twice on the same batch without zeroing and confirm the gradient doubles; then zero and confirm it is back to the single value.' },
    { want: 'Be sure every weight you expect to learn is in the graph.', do: 'After one backward pass, list the parameters whose gradient is missing or exactly zero, and ask why for each one.', check: 'With the default zero_grad, a weight cut off from the loss shows no gradient at all; expect that only for weights you froze on purpose.' },
    { want: 'Keep detach where you mean it.', do: 'Use detach only for values that should act as constants (a target, a stored statistic); never on a tensor between two layers you train.', check: 'Compare a weight before and after a few steps: it must move unless you froze it.' },
    { want: 'Edit tensors in place safely.', do: 'Prefer the out-of-place form inside the forward pass; do in-place updates on parameters only where autograd is off, such as in an optimizer step.', check: 'Treat an in-place error from backward as a real bug report and fix the edit, rather than working around the message.' },
  ],
};

export const DEEPER = [
  { title: 'PyTorch, Autograd mechanics', url: SOURCES.autograd.url, why: 'The version counter, saved tensors, and why in-place edits are discouraged inside the graph.' },
  { title: 'PyTorch, torch.Tensor.backward', url: SOURCES.backward.url, why: 'States that backward accumulates into the leaves, and how the graph is differentiated.' },
  { title: 'PyTorch, torch.Tensor.detach', url: SOURCES.detach.url, why: 'What detach returns and the shared-storage note.' },
  { title: 'PyTorch, torch.optim.Optimizer.zero_grad', url: SOURCES.zeroGrad.url, why: 'What zero_grad does, and how None differs from zeros for the optimizer.' },
];

export function quiz() {
  const s = story(), i = s.inplace;
  return [
    { q: 'Why does a forgotten zero_grad give wrong updates and no error?',
      a: `Backward adds into .grad instead of replacing it. In our toy, a second backward on the same batch gives ${f4(s.double.g1)} for w1, ${f2(s.ratio)} times the single value ${f4(s.first.g1)} (our arithmetic). The PyTorch docs say: "${say('accum')}"` },
    { q: 'In our run, what did never zeroing do to the loss?',
      a: `With zeroing, the loss fell from ${f4(s.lossStart)} to ${f4(s.last(s.ok))} in ${s.steps} steps. Without it, the loss at step ${s.steps} was ${f4(s.last(s.noZero))}, because old gradients kept pushing the weights (our arithmetic, our toy, learning rate ${LR}).` },
    { q: 'You detach the output of the first layer. What happens to the first layer?',
      a: `Its weights get no gradient from the loss, so they never move. In our run w1 stayed at ${f4(s.detach.w1)} while the loss still fell to ${f4(s.last(s.detach))}, which is why nothing looks broken. The docs: "${say('detachNew')}"` },
    { q: 'Why is an in-place edit usually a loud bug and not a silent one?',
      a: `PyTorch keeps a version counter on each tensor and saves it when a value is saved for backward. If the counter has grown by backward time, it raises an error. In our model of that rule the counter went from ${VER.saved} to ${VER.after}. Without the check, dL/dw2 would have been ${f4(i.wrong)} instead of ${f4(i.right)}.` },
    { q: 'How can you tell a detached weight from a frozen one?',
      a: `You cannot tell from the loss. Look at the gradient: with the default zero_grad, a weight that got nothing from the last backward pass has no gradient (None), and the docs guarantee that. Check it on purpose after one backward pass.` },
  ];
}
