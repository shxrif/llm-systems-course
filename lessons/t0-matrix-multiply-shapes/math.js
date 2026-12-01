// Lesson 0.2, "Matrix multiply: shapes, FLOPs, rank": the single source of truth for every fact and number.
// Facts: saved files under sources/t0-matrix-multiply-shapes/ (README.txt says how each was saved) and the Qwen3-8B config.
// tests/check-t0-matrix-multiply-shapes.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '27 Nov 2026';

// ---- the small seeded demo (Park-Miller, the same in the Python cell) ---------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647, seed: 7, digits: 9 };      // each entry is a whole number from zero up to eight
export const TOY = { m: 4, k: 3, n: 2 };                                      // (4x3) times (3x2)
export const LOWRANK = { d: 6, r: 2 };                                        // a 6x6 matrix made from a 6x2 and a 2x6
export function rng(seed = RNG.seed) {
  let x = seed;
  return () => { x = (x * RNG.mul) % RNG.mod; return x % RNG.digits; };
}
const mat = (next, rows, cols) => Array.from({ length: rows }, () => Array.from({ length: cols }, next));
export function matmul(A, B) {
  const m = A.length, k = B.length, n = B[0].length;
  let macs = 0;
  const C = Array.from({ length: m }, (_, i) => Array.from({ length: n }, (_, j) => { let s = 0; for (let t = 0; t < k; t++) { s += A[i][t] * B[t][j]; macs++; } return s; }));
  return { C, macs };
}
// Rank by exact integer row reduction (BigInt, so nothing rounds).
export function rank(M) {
  const R = M.map((r) => r.map(BigInt)), rows = R.length, cols = R[0].length;
  let rk = 0;
  for (let c = 0; c < cols && rk < rows; c++) {
    let p = -1;
    for (let i = rk; i < rows; i++) if (R[i][c] !== 0n) { p = i; break; }
    if (p < 0) continue;
    [R[rk], R[p]] = [R[p], R[rk]];
    for (let i = rk + 1; i < rows; i++) {
      if (R[i][c] === 0n) continue;
      const a = R[rk][c], b = R[i][c];
      R[i] = R[i].map((v, j) => v * a - R[rk][j] * b);
    }
    rk++;
  }
  return rk;
}
export function toy() {
  const next = rng();
  const A = mat(next, TOY.m, TOY.k), B = mat(next, TOY.k, TOY.n);
  const { C, macs } = matmul(A, B);
  const U = mat(next, LOWRANK.d, LOWRANK.r), V = mat(next, LOWRANK.r, LOWRANK.d);
  const W = matmul(U, V).C, Rnd = mat(next, LOWRANK.d, LOWRANK.d);
  const first = A[0].map((a, t) => [a, B[t][0], a * B[t][0]]);
  return { A, B, C, first, macs, flops: 2 * macs, outputs: TOY.m * TOY.n, rankW: rank(W), rankRandom: rank(Rnd), stored: LOWRANK.d * LOWRANK.d, factors: 2 * LOWRANK.d * LOWRANK.r };
}

// ---- Qwen3-8B (config.json): the running example for Track 0 ----------------------------------------------------------
export const QW = { h: 4096, ff: 12288, heads: 32, hd: 128, layers: 36 };    // checked against the saved config in the test
export const BYTES = 2;                                                       // BF16: two bytes per number
export const TOKENS = 512;                                                    // a prompt of this many tokens: our example
export const RANK = 16;                                                       // the rank we pick for the low-rank example: our choice
export const flopsOf = (m, k, n) => 2 * m * n * k;
export const intensity = (m, k, n) => (m * n * k) / (m * k + n * k + m * n);  // FLOPs per byte at two bytes a number (NVIDIA's formula)

export function story() {
  const t = toy();
  const ffW = QW.h * QW.ff, ffBytes = ffW * BYTES;
  const f1 = flopsOf(1, QW.h, QW.ff), fT = flopsOf(TOKENS, QW.h, QW.ff);
  const d = QW.heads * QW.hd;                                                 // width of the query matrix: heads times head size
  const dense = d * QW.h, low = RANK * (d + QW.h);
  const lowF1 = flopsOf(1, QW.h, RANK) + flopsOf(1, RANK, d);
  const merge = flopsOf(d, RANK, QW.h);
  const ex = { m: 8192, k: 8192, n: 128 };
  return {
    t, ffW, ffBytes, f1, fT, perTokenSame: fT / TOKENS === f1,
    i1: intensity(1, QW.h, QW.ff), iT: intensity(TOKENS, QW.h, QW.ff), iEx: intensity(ex.m, ex.k, ex.n), ex,
    d, dense, low, lowX: dense / low, denseF1: flopsOf(1, QW.h, d), lowF1, flopX: flopsOf(1, QW.h, d) / lowF1, merge,
    mergeTokens: merge / lowF1, bytesDense: dense * BYTES, bytesLow: low * BYTES,
  };
}

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const fmtM = (x) => `${(x / 1e6).toFixed(1)} million`;
export const fmtG = (x) => `${(x / 1e9).toFixed(1)} billion`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtKB = (b) => `${(b / 1e3).toFixed(1)} KB`;
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);

export const FORMULA = { flops: '2 · m · n · k', shape: '(m × k) · (k × n) = (m × n)', intensity: 'm·n·k ÷ (m·k + k·n + m·n)', lowrank: 'W ≈ B · A, B is d × r, A is r × k', rankBound: 'rank(B · A) ≤ r' };
export const EXPR = { ff: '4096 × 12288', price: '2 · 1 · 4096 · 12288', toy: '2 · 4 · 2 · 3', order: 'B · (A · x)', merge: '(B · A) · x' };
export const CMD = { py: 'python3 t0-matrix-multiply-shapes.py', shapeErr: 'inner sizes differ' };

// ---- quotes: [text, path under sources/]; the test finds each one, word for word, in the saved file ----------------------
const WP = 't0-matrix-multiply-shapes/wikipedia-rank-linear-algebra.txt', NV = 't0-matrix-multiply-shapes/nvidia-matmul-guide.txt', LR = 't0-matrix-multiply-shapes/lora-2106.09685.txt';
export const Q = {
  nvShape: ['we will say that matrix A is an M x K matrix, meaning that it has M rows and K columns.', NV],
  nvDot: ['The product of A and B has M x N values, each of which is a dot-product of K-element vectors.', NV],
  nvFlops: ['Each FMA is 2 operations, a multiply and an add, so a total of 2 * M * N * K FLOPS are required.', NV],
  nvEx: ['let’s consider a M x N x K = 8192 x 128 x 8192 GEMM.', NV],
  nvInt: ['arithmetic intensity is 124.1 FLOPS/B', NV],
  rkBound: ['The rank of an m × n matrix is a nonnegative integer and cannot be greater than either m or n', WP],
  rkCols: ['the maximal number of linearly independent columns of A', WP],
  loraHyp: ['We hypothesize that the change in weights during model adaptation also has a low “intrinsic rank”', LR],
  loraFull: ['The weight matrices in these layers typically have full-rank.', LR],
  loraWhat: ['LoRA allows us to train some dense layers in a neural network indirectly by optimizing rank decomposition matrices of the dense layers', LR],
  loraCut: ['LoRA can reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times', LR],
  loraLimit: ['However, we do not expect a small r to work for every task or dataset.', LR],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  nvidia: { label: 'NVIDIA, Matrix Multiplication Background User\'s Guide (Deep Learning Performance docs)', url: 'https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html' },
  lora: { label: 'Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (arXiv 2106.09685)', url: 'https://arxiv.org/abs/2106.09685' },
  wiki: { label: 'Wikipedia, Rank (linear algebra) (revision 1346716366)', url: 'https://en.wikipedia.org/wiki/Rank_(linear_algebra)' },
  qwen3Config: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you read a model card or a profiler line and want to know how big the matrix work is.',
  rows: [
    { want: 'Cost of one layer for one step.', do: 'Write the shapes as (m × k) times (k × n), then count twice m times n times k. Take m as the number of tokens in the step.', check: 'Run the same count for two layers and see that the bigger matrix costs more in the same ratio as its sizes.' },
    { want: 'Cost of a whole model per token.', do: 'Add the count for every weight matrix from the model\'s config.json and the weights index. Leave out what you cannot name.', check: 'Say which parts you left out (attention scores, the output layer, normalisation) so nobody reads the sum as complete.' },
    { want: 'Tell if a matrix multiply is starved for data.', do: 'Divide its FLOPs by the bytes of its three matrices. Compare with the chip\'s datasheet ratio of FLOPs to bytes (lesson 3.5).', check: 'A single token against a big weight matrix lands near one FLOP per byte, so the weights set the time.' },
    { want: 'Judge a low-rank claim.', do: 'Ask for the shapes of the two factors, the rank, and the task it was measured on.', check: 'A saving in parameters is arithmetic; whether quality survives is a measured claim, so find the measurement.' },
  ],
};

export const DEEPER = [
  { title: 'NVIDIA: Matrix Multiplication Background User\'s Guide', url: SOURCES.nvidia.url, why: 'The shapes, the count of multiply-adds, arithmetic intensity and why odd sizes waste work on tiles, from the people who build the chips.' },
  { title: 'LoRA: Low-Rank Adaptation of Large Language Models', url: SOURCES.lora.url, why: 'The paper that made low-rank updates the standard way to tune a big model cheaply, with its limits stated.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'Where the sizes in this lesson come from: hidden size, feed-forward size, heads and layers.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `A is ${TOY.m} × ${TOY.k} and B is ${TOY.k} × ${TOY.n}. What shape is A · B, and how many multiply-adds does it take?`,
      a: `${TOY.m} × ${TOY.n}: the inner size ${TOY.k} must match and disappears. Each of the ${s.t.outputs} outputs is a dot product of ${TOY.k} pairs, so ${s.t.macs} multiply-adds, which is ${s.t.flops} FLOPs.` },
    { q: 'Why is the count 2 · m · n · k and not m · n · k?',
      a: `${say('nvFlops')} (NVIDIA's guide). m · n · k counts the multiply-adds; each is two operations.` },
    { q: `One token goes through a ${QW.h} × ${QW.ff} matrix of Qwen3-8B. How many FLOPs, and how does the cost change for ${TOKENS} tokens?`,
      a: `${EXPR.price} = ${fmtInt(s.f1)} FLOPs for one token. For ${TOKENS} tokens it is ${TOKENS} times that, ${fmtInt(s.fT)}: the cost grows in step with m (our arithmetic).` },
    { q: `Why does one token against that matrix do about one FLOP per byte, while ${TOKENS} tokens do far more?`,
      a: `The weights, ${fmtInt(s.ffBytes)} bytes in BF16, are read once whatever m is. One token does ${fmtInt(s.f1)} FLOPs on them: about ${f2(s.i1)} FLOPs per byte. With ${TOKENS} tokens the same read feeds ${TOKENS} times the work: ${f1(s.iT)} FLOPs per byte (our arithmetic with NVIDIA's formula).` },
    { q: `A matrix is made as B · A with B of size ${LOWRANK.d} × ${LOWRANK.r} and A of size ${LOWRANK.r} × ${LOWRANK.d}. What is its rank at most, and what do you save?`,
      a: `At most ${LOWRANK.r} (rank(B · A) ≤ r). You store ${fmtInt(s.t.factors)} numbers instead of ${fmtInt(s.t.stored)}. In our seeded run the product had rank ${s.t.rankW}, while a plain random ${LOWRANK.d} × ${LOWRANK.d} matrix had rank ${s.t.rankRandom}.` },
  ];
}
