// Lesson 11.2, "Diffusion and flow": the single source of truth for every fact and number.
// Facts: the saved files under sources/t11-diffusion-flow/ (README.txt says how each was saved).
// tests/check-t11-diffusion-flow.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 11: a one-pixel "image" that is either dark (-1) or bright (+1), made by hand-rolled maths only.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;

// ---- the schedule: DDPM's own numbers (T steps, beta rising linearly) ---------------------------------------------------------
export const SCHED = { T: 1000, beta1: 0.0001, betaT: 0.02, show: [1, 100, 250, 500, 1000] };
export function schedule() {
  const beta = [0], ab = [1];
  for (let t = 1; t <= SCHED.T; t++) {
    beta.push(SCHED.beta1 + ((SCHED.betaT - SCHED.beta1) * (t - 1)) / (SCHED.T - 1));
    ab.push(ab[t - 1] * (1 - beta[t]));
  }
  return { beta, ab };
}
const SC = schedule();

// ---- the toy: data are -1 or +1 with equal chance (pixels scaled to [-1, 1] as DDPM does) -------------------------------------
export const TOY = { data: [-1, 1], runs: 500, seed: 7, ddim: [50, 10, 4, 2, 1], flow: [50, 10, 4, 2, 1], near: 0.1 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const EXAMPLE = { x0: 1, eps: 0.5, t: 500 };    // one training example, picked by us

// exp() from plain adds and multiplies, so the JavaScript and the Python print the same digits
function expo(x) {
  if (x < -40) return 0;
  const r = x / 64;
  let term = 1, sum = 1;
  for (let k = 1; k <= 14; k++) { term = (term * r) / k; sum += term; }
  for (let i = 0; i < 6; i++) sum = sum * sum;
  return sum;
}
export function tanh(z) {
  const e = expo(-2 * Math.abs(z)), v = (1 - e) / (1 + e);
  return z < 0 ? -v : v;
}
// The best possible noise-predicting network for this toy, worked out by hand: given x_t it knows the data are -1 or +1.
// guess of the clean value: tanh(sqrt(ab) x / (1 - ab)); guess of the noise: what is left over.
export const cleanGuess = (x, t) => tanh((Math.sqrt(SC.ab[t]) * x) / (1 - SC.ab[t]));
export const noiseGuess = (x, t) => (x - Math.sqrt(SC.ab[t]) * cleanGuess(x, t)) / Math.sqrt(1 - SC.ab[t]);

export function rng(seed = TOY.seed) {
  let x = seed;
  const uni = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const normal = () => { let s = 0; for (let i = 0; i < 12; i++) s += uni(); return s - 6; };   // sum of twelve uniforms, minus six
  return { normal };
}

function ddpm(z0, r) {
  const { beta, ab } = SC;
  return z0.map((z) => {
    let x = z;
    for (let t = SCHED.T; t >= 1; t--) {
      const e = noiseGuess(x, t);
      x = (x - (beta[t] / Math.sqrt(1 - ab[t])) * e) / Math.sqrt(1 - beta[t]);
      if (t > 1) x += Math.sqrt(beta[t]) * r.normal();
    }
    return x;
  });
}
function ddim(z0, N) {
  const { ab } = SC;
  return z0.map((z) => {
    let x = z;
    for (let k = N; k >= 1; k--) {
      const t = (SCHED.T * k) / N, tp = (SCHED.T * (k - 1)) / N;
      const h = cleanGuess(x, t), e = (x - Math.sqrt(ab[t]) * h) / Math.sqrt(1 - ab[t]);
      x = Math.sqrt(ab[tp]) * h + Math.sqrt(1 - ab[tp]) * e;
    }
    return x;
  });
}
function flow(z0, N) {   // straight path from noise (time 0) to data (time 1); the velocity is the best average over both outcomes
  return z0.map((z) => {
    let x = z;
    for (let k = 0; k < N; k++) {
      const t = k / N, m = tanh((x * t) / ((1 - t) * (1 - t)));
      x += (m - (x - t * m) / (1 - t)) / N;
    }
    return x;
  });
}
function score(xs) {
  const d = xs.map((v) => Math.abs(Math.abs(v) - 1));
  return { dist: d.reduce((a, b) => a + b, 0) / d.length, near: d.filter((v) => v < TOY.near).length / d.length };
}
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const r = rng(), z0 = [];
  for (let i = 0; i < TOY.runs; i++) z0.push(r.normal());
  const out = { ddpm: { passes: SCHED.T, ...score(ddpm(z0, r)) }, ddim: [], flow: [] };
  for (const N of TOY.ddim) out.ddim.push({ passes: N, ...score(ddim(z0, N)) });
  for (const N of TOY.flow) out.flow.push({ passes: N, ...score(flow(z0, N)) });
  return (toyMemo = out);
}
export function example() {
  const { ab } = SC, { x0, eps, t } = EXAMPLE;
  const xt = Math.sqrt(ab[t]) * x0 + Math.sqrt(1 - ab[t]) * eps;
  const guess = noiseGuess(xt, t), known = (xt - Math.sqrt(ab[t]) * x0) / Math.sqrt(1 - ab[t]);
  return { xt, guess, off: Math.abs(guess - eps), known, signal: Math.sqrt(ab[t]), noise: Math.sqrt(1 - ab[t]) };
}

// ---- costs: our arithmetic on the papers' step counts --------------------------------------------------------------------------
export const GUIDE = { passesPerStep: 2 };             // classifier-free guidance: one pass with the prompt, one without
export const LATENT = { side: 256, f: 8 };             // our example image size; f is one of the downsampling factors LDM tried
export const DDIM_SPEED = [10, 50];                    // DDIM abstract: 10x to 50x faster in wall-clock time
export const DDPM_FID = 3.17;                          // DDPM paper, unconditional CIFAR10 (lower is better)

export function story() {
  const { ab } = SC, t = toy();
  const latentSide = LATENT.side / LATENT.f;
  return {
    abT: ab[SCHED.T], sqrtAbT: Math.sqrt(ab[SCHED.T]),
    rows: SCHED.show.map((k) => ({ t: k, signal: Math.sqrt(ab[k]), noise: Math.sqrt(1 - ab[k]) })),
    ex: example(), toy: t,
    ddpm: t.ddpm, ddim: t.ddim, flow: t.flow,
    ddim10: t.ddim[1], ddim1: t.ddim[4], flow4: t.flow[2], flow1: t.flow[4],
    cut50: SCHED.T / TOY.ddim[0], cut10: SCHED.T / TOY.ddim[1],
    guided50: TOY.ddim[0] * GUIDE.passesPerStep, guidedT: SCHED.T * GUIDE.passesPerStep, guidedCut: (SCHED.T * GUIDE.passesPerStep) / (TOY.ddim[0] * GUIDE.passesPerStep),
    latent: { side: latentSide, pixels: LATENT.side * LATENT.side, positions: latentSide * latentSide, cut: (LATENT.side * LATENT.side) / (latentSide * latentSide), sideCut: LATENT.f },
  };
}

export const FORMULA = {
  forward: 'noisy = sqrt(a) × clean + sqrt(1 − a) × noise, where a ("alpha-bar") falls from one towards zero',
  loss: 'loss = average of (noise − the network\'s guess of the noise)²',
  ddimStep: 'next = sqrt(a_next) × guess of clean + sqrt(1 − a_next) × guess of noise',
  flowPath: 'x_t = (1 − t) × noise + t × data, so the velocity is data − noise',
  guide: 'guided guess = prompted guess + w × (prompted guess − unprompted guess)',
};
export const EXPR = {
  abT: `${SCHED.T} steps, beta from ${SCHED.beta1} to ${SCHED.betaT}`,
  latent: `${LATENT.side} ÷ ${LATENT.f} = ${LATENT.side / LATENT.f} per side`,
  cut: `${LATENT.side}² ÷ ${LATENT.side / LATENT.f}² = ${(LATENT.side * LATENT.side) / ((LATENT.side / LATENT.f) ** 2)}`,
  passes: `${fmtInt(SCHED.T)} ÷ ${TOY.ddim[0]} = ${SCHED.T / TOY.ddim[0]}`,
  guided: `${TOY.ddim[0]} steps × ${GUIDE.passesPerStep} passes = ${TOY.ddim[0] * GUIDE.passesPerStep}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't11-diffusion-flow/', P = D + 'papers/';
const DDPM = P + 'arxiv-2006.11239.txt', DDIM = P + 'arxiv-2010.02502.txt', FM = P + 'arxiv-2210.02747.txt', LDM = P + 'arxiv-2112.10752.txt', CFG = P + 'arxiv-2207.12598.txt';
const HF = D + 'hf/unit1-README.md', LLADA = P + 'arxiv-2502.09992.txt';
export const Q = {
  hfStart: ['Generation begins with random noise, but this is gradually refined over a number of steps until an output image emerges.', HF],
  hfEstimate: ['At each step, the model estimates how we could go from the current input to a completely denoised version.', HF],
  hfNoise: ['Add noise, in different amounts.', HF],
  ddpmClosed: ['at an arbitrary timestep t in closed form', DDPM],
  ddpmT: ['We set T=1000 for all experiments so that the number of neural network evaluations needed during sampling matches previous work', DDPM],
  ddpmBeta: ['We set the forward process variances to constants increasing linearly from', DDPM],
  ddpmSimple: ['we found it beneficial to sample quality (and simpler to implement) to train on the following variant of the variational bound', DDPM],
  ddpmLangevin: ['The complete sampling procedure, Algorithm 2, resembles Langevin dynamics with', DDPM],
  ddpmFid: ['With our FID score of 3.17, our unconditional model achieves better sample quality than most models in the literature', DDPM],
  ddimDrawback: ['A critical drawback of these models is that they require many iterations to produce a high quality sample.', DDIM],
  ddimDet: ['These non-Markovian processes can correspond to generative processes that are deterministic, giving rise to implicit models that produce high quality samples much faster.', DDIM],
  ddimSame: ['with the same training procedure as DDPMs', DDIM],
  ddimLinear: ['the amount of time needed to produce a sample scales linearly with the length of the sample trajectory', DDIM],
  ddimTen: ['For the DDPM, the sample quality deteriorates rapidly when the sampling trajectory has 10 steps.', DDIM],
  ddimSuperior: ['superior sample generation quality compared to DDPMs', DDIM],
  fmGoal: ['Flow Matching (FM), an efficient simulation-free approach to training CNF models', FM],
  fmRegress: ['Simply put, the FM loss regresses the vector field', FM],
  fmStraight: ['We find that conditional OT paths are simpler than diffusion paths, forming straight line trajectories whereas diffusion paths result in curved paths.', FM],
  fmMove: ['particles under the OT displacement map always move in straight line trajectories and with constant speed', FM],
  fmClaim: ['These paths are more efficient than diffusion paths, provide faster training and sampling, and result in better generalization.', FM],
  ldmCost: ['optimization of powerful DMs often consumes hundreds of GPU days and inference is expensive due to sequential evaluations.', LDM],
  ldmLatent: ['we apply them in the latent space of powerful pretrained autoencoders', LDM],
  ldmPixels: ['gradients (during training) and the neural network backbone (training and inference) still need to be evaluated on all pixels', LDM],
  ldmCross: ['By introducing cross-attention layers into the model architecture, we turn diffusion models into powerful and flexible generators for general conditioning inputs such as text or bounding boxes', LDM],
  cfgDef: ['we jointly train a conditional and an unconditional diffusion model, and we combine the resulting conditional and unconditional score estimates', CFG],
  cfgDrop: ['Randomly discard conditioning to train unconditionally', CFG],
  lladaView: ['The capabilities of large language models (LLMs) are widely regarded as relying on autoregressive models (ARMs).', LLADA],
  lladaHow: ['LLaDA employs a forward data masking process and a reverse generation process, parameterized by a Transformer to predict masked tokens.', LLADA],
  cfgTwice: ['each sampling step for our method requires evaluating the denoising model twice', CFG],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ddpm: { label: 'Ho, Jain and Abbeel, Denoising Diffusion Probabilistic Models (arXiv 2006.11239)', url: 'https://arxiv.org/abs/2006.11239' },
  ddim: { label: 'Song, Meng and Ermon, Denoising Diffusion Implicit Models (arXiv 2010.02502)', url: 'https://arxiv.org/abs/2010.02502' },
  fm: { label: 'Lipman et al., Flow Matching for Generative Modeling (arXiv 2210.02747)', url: 'https://arxiv.org/abs/2210.02747' },
  ldm: { label: 'Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models (arXiv 2112.10752)', url: 'https://arxiv.org/abs/2112.10752' },
  cfg: { label: 'Ho and Salimans, Classifier-Free Diffusion Guidance (arXiv 2207.12598)', url: 'https://arxiv.org/abs/2207.12598' },
  llada: { label: 'Nie et al., Large Language Diffusion Models (arXiv 2502.09992)', url: 'https://arxiv.org/abs/2502.09992' },
  hf: { label: 'Hugging Face Diffusion Models Course, unit 1 introduction (repo commit 72bf3dd7)', url: 'https://github.com/huggingface/diffusion-models-class/blob/72bf3dd739da641075dcff0ee54ce28e7a38a8ab/unit1/README.md' },
};

export const WORK = {
  lead: 'Use this when you serve or fine-tune an image model and need to reason about its speed before you run it.',
  rows: [
    { want: 'Predict how long one image takes.', do: 'Count network passes: steps times passes per step (twice with guidance). Multiply by the time of one pass, measured on your own hardware.', check: 'Time one pass alone, then time a full image. The full time should be near the pass count times the pass time.' },
    { want: 'Cut the cost of an image.', do: 'Lower the step count with a sampler built for few steps, keep the seed fixed, and compare the pictures side by side.', check: 'Look for blur and lost detail first: too few steps give an average of the possible pictures.' },
    { want: 'Know which family a model is.', do: 'Read the model card or the scheduler config: a noise-prediction model with a noise schedule is diffusion; a velocity model with a straight path is flow.', check: 'Match the sampler to the training. A sampler made for one family may give poor pictures from the other, so test it on a few pictures.' },
    { want: 'Spend less memory per image.', do: 'Check whether the model works on a compressed latent grid and how much the decoder adds at the end.', check: 'Compare the memory used by the denoising network with the memory used by the decoder.' },
  ],
};

export const DEEPER = [
  { title: 'DDPM paper (Ho et al.)', url: SOURCES.ddpm.url, why: 'The noise schedule, the simple noise-prediction loss and the step-by-step sampler, with the chain of steps written out.' },
  { title: 'DDIM paper (Song et al.)', url: SOURCES.ddim.url, why: 'How the same trained network can be sampled in far fewer steps, and why the result is repeatable from one starting noise.' },
  { title: 'Flow Matching paper (Lipman et al.)', url: SOURCES.fm.url, why: 'The straight-path training target, written for general paths, with diffusion as one special case.' },
  { title: 'Latent diffusion paper (Rombach et al.)', url: SOURCES.ldm.url, why: 'Why running the denoiser on a compressed grid saves cost, and how text enters through cross-attention.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'In the forward process, why can training pick any noise level directly instead of running the chain?',
      a: `The paper shows the noisy image at any step can be written in one formula from the clean image and one draw of noise (${FORMULA.forward}). So a training example needs one network pass, not a chain.` },
    { q: 'In our toy at t = 500 the best network is off by a clear amount on the noise guess. Why can it not be exact?',
      a: `At that step the signal weight is ${f4(s.ex.signal)} and the noise weight is ${f4(s.ex.noise)}: the pixel is mostly hidden. The network cannot tell whether the clean pixel was dark or bright, so its guess of the noise is off by ${f4(s.ex.off)}, where one that knew the clean pixel would be exact (our arithmetic).` },
    { q: 'What do you get from a single step with a perfect network, and why?',
      a: `The average of all possible pictures. In the toy, one step lands at ${f3(s.ddim1.dist)} from the nearest real value on average, and ${pct(s.ddim1.near)} of runs land close to a real value. The step has to guess dark and bright at once and splits the difference. Our reading for real images: a blur.` },
    { q: `What does classifier-free guidance cost, and where does the second pass come from?`,
      a: `Each step runs the network twice: once with the prompt and once without. ${EXPR.guided}, against ${TOY.ddim[0]} without it. The guess moves further in the direction the prompt adds.` },
    { q: 'What does a latent diffusion model change about the cost?',
      a: `It runs the denoiser on a compressed grid instead of on pixels. With a factor of ${LATENT.f} per side (${EXPR.latent}), a ${LATENT.side}-pixel image has ${s.latent.cut} times fewer positions (${EXPR.cut}); a decoder turns the result back into pixels at the end (our arithmetic).` },
  ];
}
