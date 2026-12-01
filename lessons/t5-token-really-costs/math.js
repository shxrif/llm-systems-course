// Lesson 5.47, "What a token really costs": the single source of truth for every fact and number.
// Prices, power and electricity come from the pages saved under sources/t5-token-really-costs/ (README.txt says how each was saved);
// tests/check-t5-token-really-costs.mjs finds every quote below, word for word, in its saved file.
// Throughput is a FLOOR from lesson 5.12's model (Qwen3-8B, one H100, vLLM v0.34.0): no GPU run was made for this lesson.
import { stepFloor, MODELS, GPUS, KV_DTYPES, bytesPerToken, kvBudget, fmtInt, SOURCES as SC } from '../chunking/math.js';
import { CTX, CHAT } from '../specdec/math.js';

export { fmtInt, CTX, CHAT };
export const CHECKED = '27 Nov 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const PER_TOK = bytesPerToken(M, KV_DTYPES.bf16.bytes);

// ---- the price sheets (listed on CHECKED; one GPU) ----------------------------------------------------------------------------
export const PRICE = { lambda: 4.89, runpod: 4.39, modalPerSec: 0.001097 };      // dollars per GPU-hour, and per second for Modal
export const SEC_H = 3600, YEAR_H = 8760, MONTH_H = YEAR_H / 12, DAY_S = 86400;
export const modalHr = () => PRICE.modalPerSec * SEC_H;

// ---- throughput: our floor ----------------------------------------------------------------------------------------------------
export const BATCHES = [1, 8, 32, 128];
export const REF_B = 128;                        // the batch we use for the comparisons: 128 chats decoding at once
export const PREFILL_STEP = 8192;                // a prompt read in one step of this many tokens (the batch-budget size of lesson 5.12)
export const maxChats = () => Math.floor(kvBudget(G.bytes, M.weightBytes) / (CTX * PER_TOK));
export function decode(B) {
  const f = stepFloor({ tokens: B, kvReadBytes: B * CTX * PER_TOK, kvWriteBytes: B * PER_TOK }, M, G);
  return { B, s: f.s, bound: f.bound, tps: B / f.s };
}
export function prefill() {
  const f = stepFloor({ tokens: PREFILL_STEP, kvReadBytes: 0, kvWriteBytes: PREFILL_STEP * PER_TOK }, M, G);
  return { s: f.s, bound: f.bound, tps: PREFILL_STEP / f.s };
}
// dollars per million tokens: price per hour, tokens per second, and the share of the paid hour the GPU is busy
export const perM = (priceHr, tps, busy = 1) => (priceHr / (tps * SEC_H * busy)) * 1e6;

// ---- renting by the busy hour, or always on -----------------------------------------------------------------------------------
export const BUSY = [1, 0.5, 0.25, 0.1];         // share of the paid hours the GPU is serving: what-if values
export const BUSY_REF = 0.5;

// ---- buying: what-if prices (no public list price was found) ------------------------------------------------------------
export const CAPEX = [10000, 20000, 30000, 40000];   // what-if purchase price per GPU, dollars; not a quote
export const CAPEX_REF = 30000;
export const LIFE_Y = 3;                              // what-if years of use before it is replaced
export const KW = 0.7;                                // H100 SXM TDP, 700 W (Q.tdp): an upper bound on the draw
export const ELEC_C = 14.27;                          // US commercial average, cents per kWh, September 2026 (Q.eia)
export const powerHr = () => KW * (ELEC_C / 100);
export const ownHr = (capex) => capex / (LIFE_Y * YEAR_H) + powerHr();

// ---- spot: what-if discounts and interruption rates; load time from the saved EBS page ----------------------------------------
export const DISC = [0.3, 0.6, 0.9];                  // 0.9 is AWS's "up to"; the others are what-if values
export const DISC_REF = 0.6;
export const PER_DAY = [1, 4];                        // interruptions a day: what-if values
export const WAIT_S = [0, 600];                       // seconds to get replacement capacity: what-if values
export const NOTICE_S = 120;                          // AWS: a two-minute warning (Q.spotNotice)
export const MIB = 1048576;
export const EBS = { slow: 125, fast: 2000 };         // MiB/s: gp3 baseline and its maximum (Q.ebsBase, Q.ebsMax)
export const loadS = (rate) => M.weightBytes / (rate * MIB);
export const lostShare = (perDay, waitS, rate = EBS.slow) => (perDay * (loadS(rate) + waitS)) / DAY_S;

// ---- the toy: 30 days of hours, a seeded coin per hour for an interruption ---------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const DEMO = { seed: 7, hours: 720, perDay: 3, waitS: 600, coin: 1000, hitIn: 125 };   // 3 a day = 1 hour in 8 = 125 in 1000
export function spotDemo() {
  let x = DEMO.seed, hits = 0;
  for (let h = 0; h < DEMO.hours; h++) { x = (x * RNG.mul) % RNG.mod; if (x % DEMO.coin < DEMO.hitIn) hits++; }
  const lostS = hits * (loadS(EBS.slow) + DEMO.waitS), share = lostS / (DEMO.hours * SEC_H);
  return { hits, expected: (DEMO.hours * DEMO.hitIn) / DEMO.coin, lostS, share, perM: perM(PRICE.lambda * (1 - DISC_REF), decode(REF_B).tps, 1 - share) };
}

export function story() {
  const fit = maxChats(), pf = prefill();
  const rows = [...BATCHES, fit].map((B) => { const d = decode(B); return { ...d, perM: perM(PRICE.lambda, d.tps), month: PRICE.lambda * MONTH_H }; });
  const ref = decode(REF_B), one = decode(1);
  const chatCost = (price) => (CHAT.prompt * perM(price, pf.tps) + CHAT.answer * perM(price, ref.tps)) / 1e6;
  const busy = BUSY.map((u) => ({ u, perM: perM(PRICE.lambda, ref.tps, u) }));
  const own = CAPEX.map((c) => ({ capex: c, hr: ownHr(c), breakEven: ownHr(c) / PRICE.lambda, perM: perM(ownHr(c), ref.tps, BUSY_REF) }));
  const spot = [];
  for (const d of DISC) for (const n of PER_DAY) for (const w of WAIT_S) {
    const lost = lostShare(n, w);
    spot.push({ d, n, w, lost, perM: perM(PRICE.lambda * (1 - d), ref.tps, BUSY_REF * (1 - lost)) });
  }
  const sRef = spot.find((x) => x.d === DISC_REF && x.n === PER_DAY[1] && x.w === WAIT_S[1]);
  const drainS = CHAT.answer * ref.s;
  const compare = [
    { label: 'rent, always on', hr: PRICE.lambda, perM: perM(PRICE.lambda, ref.tps, BUSY_REF) },
    { label: 'rent per second', hr: modalHr(), perM: perM(modalHr(), ref.tps, 1) },
    { label: 'buy (what-if)', hr: ownHr(CAPEX_REF), perM: perM(ownHr(CAPEX_REF), ref.tps, BUSY_REF) },
    { label: 'spot (what-if)', hr: PRICE.lambda * (1 - DISC_REF), perM: sRef.perM },
  ];
  return {
    fit, rows, ref, one, pf, perMOne: perM(PRICE.lambda, one.tps), perMRef: perM(PRICE.lambda, ref.tps), perMPre: perM(PRICE.lambda, pf.tps),
    batchGain: ref.tps / one.tps, batchCut: perM(PRICE.lambda, one.tps) / perM(PRICE.lambda, ref.tps), preGap: perM(PRICE.lambda, ref.tps) / perM(PRICE.lambda, pf.tps),
    month: PRICE.lambda * MONTH_H, monthModal: modalHr() * MONTH_H, modalHr: modalHr(), runpodMonth: PRICE.runpod * MONTH_H,
    chat: chatCost(PRICE.lambda), chatK: chatCost(PRICE.lambda) * 1000,
    busy, busyCut: busy[busy.length - 1].perM / busy[0].perM,
    payBreak: PRICE.lambda / modalHr(),
    power: powerHr(), powerMonth: powerHr() * MONTH_H, own, ownRef: own.find((o) => o.capex === CAPEX_REF),
    load: { slow: loadS(EBS.slow), fast: loadS(EBS.fast) }, spot, sRef, drainS, drainMargin: NOTICE_S / drainS, demo: spotDemo(),
    compare, cmpSpan: Math.max(...compare.map((c) => c.perM)) / Math.min(...compare.map((c) => c.perM)),
    stepRatio: ref.s / one.s, spotLow: spot.find((x) => x.d === DISC_REF && x.n === PER_DAY[0] && x.w === WAIT_S[0]),
    spotCut: PRICE.lambda / (PRICE.lambda * (1 - DISC_REF)),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const usd = (x, d = 2) => `$${x.toFixed(d)}`;
export const usd6 = (x) => `$${x.toFixed(6)}`;
export const usdI = (x) => `$${fmtInt(Math.round(x))}`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtSec = (s, d = 1) => `${s.toFixed(d)} s`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const rate = (tps) => `${fmtInt(Math.round(tps))} tokens/s`;
export const CMD = { maxSeqs: '--max-num-seqs' };
export const FORMULA = { cost: 'dollars per million tokens = price per hour ÷ (tokens per second × 3,600 × busy share) × 1,000,000' };
export const EXPR = {
  month: `${usd(PRICE.lambda)} × ${fmtInt(MONTH_H)} hours`,
  modalHr: `${PRICE.modalPerSec} × ${fmtInt(SEC_H)} seconds`,
  power: `${KW} kW × ${(ELEC_C / 100).toFixed(4)} dollars per kWh`,
  ownHr: `purchase price ÷ (${LIFE_Y} years × ${fmtInt(YEAR_H)} hours) + power`,
  eiaMonth: 'September 2026',
  load: `${fmtInt(M.weightBytes)} bytes ÷ (${EBS.slow} MiB/s × ${fmtInt(MIB)})`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't5-token-really-costs/';
export const Q = {
  lambda1x: ['NVIDIA H100 SXM | 80 GB | 26 | 225 GiB | 2.75 TiB SSD | $4.89', T + 'lambda-pricing.txt'],
  runpod: ['H100 SXM 80 GB VRAM 125 GB RAM 20 vCPUs $4.39/hr', T + 'runpod.txt'],
  modalSec: ['Nvidia H100 SXM5 $0.001097 0.001097 / sec', T + 'modal.txt'],
  modalSpiky: ['your overall costs are lower if your request volumes are spiky or unpredictable.', T + 'modal.txt'],
  spotUpTo: ['available at up to a 90% discount compared to On-Demand prices.', T + 'aws-ec2-spot.txt'],
  spotRuns: ['Your Spot Instance runs whenever capacity is available.', T + 'aws-spot-docs.txt'],
  spotNotice: ['gives the instance a two-minute warning before it is interrupted.', T + 'aws-spot-docs.txt'],
  spotPrice: ['The hourly price for Spot Instances varies based on long-term supply and demand.', T + 'aws-spot-docs.txt'],
  tdp: ['Max Thermal Design Power (TDP) Up to 700W (configurable)', 'multigpu/nvidia-h100-page.txt'],
  eia: ['U.S. Total | 18.17 | 18.05 | 14.27 | 13.92 | 9.52 | 8.90', T + 'eia-price.txt'],
  ebsBase: ['gp3 volumes deliver a consistent baseline throughput performance of 125 MiB/s,', 'fleet/aws-ebs-general-purpose.txt'],
  ebsMax: ['(up to a maximum of 2,000 MiB/s)', 'fleet/aws-ebs-general-purpose.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  lambda: { label: 'Lambda, GPU cloud pricing page (instances, H100 SXM, one GPU), listed 27 Nov 2026', url: 'https://lambda.ai/pricing' },
  runpod: { label: 'Runpod, GPU cloud pricing page (H100 SXM), listed 27 Nov 2026', url: 'https://www.runpod.io/pricing' },
  modal: { label: 'Modal, pricing page (per-second GPU prices and its note on serverless versus on-demand), listed 27 Nov 2026', url: 'https://modal.com/pricing' },
  spotPage: { label: 'AWS, Amazon EC2 Spot Instances page ("up to" discount)', url: 'https://aws.amazon.com/ec2/spot/' },
  spotDocs: { label: 'AWS EC2 User Guide, Spot Instances (Spot price, interruption notice)', url: 'https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html' },
  eia: { label: 'US Energy Information Administration, Electric Power Monthly, Table 5.6.A (data for September 2026)', url: 'https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a' },
  h100: SC.h100,
  ebs: { label: 'AWS EBS User Guide, General Purpose SSD volumes (gp3 throughput)', url: 'https://docs.aws.amazon.com/ebs/latest/userguide/general-purpose.html' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this before you commit to a GPU plan for a model you serve yourself.',
  rows: [
    { want: 'Get your own cost per million tokens.', do: 'Run your real traffic through your engine, read the tokens per second it sustains, and put it in the formula with your price per hour.', check: 'Use output tokens per second at your real batch size, not the best single run. The next lesson covers how to measure it honestly.' },
    { want: 'Know your busy share before you choose.', do: 'Count the hours in a week when the GPU is serving requests, and divide by the hours you pay for.', check: 'If the share is low, compare an always-on rental with per-second pricing before anything else.' },
    { want: 'Test buying against renting.', do: 'Ask for a written quote for the whole server, then add power, space, network and the person who runs it. Divide by the hours you will really use it.', check: 'Compare that hourly figure with the rental price at the same busy share; leave nothing out on the buying side.' },
    { want: 'Try spot capacity.', do: 'Make the engine safe to lose: stop taking new requests at the warning, let running chats finish, and let clients retry.', check: 'Kill a replica on purpose during a test and watch the error rate and how long the replacement takes to serve.' },
  ],
};

export const DEEPER = [
  { title: 'Lambda GPU cloud pricing', url: SOURCES.lambda.url, why: 'The price sheet the lesson uses, with larger machines and longer commitments beside it.' },
  { title: 'AWS Spot Instances guide', url: SOURCES.spotDocs.url, why: 'How the spot price moves, what an interruption notice is, and the differences from on-demand.' },
  { title: 'Modal pricing', url: SOURCES.modal.url, why: 'Per-second pricing and the maker\'s own argument for when it costs less than an always-on machine.' },
  { title: 'EIA Electric Power Monthly', url: SOURCES.eia.url, why: 'Average electricity prices by state and sector, which set the power line for a machine you own.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What three numbers turn a GPU price into a price per million tokens?',
      a: `The price per hour, the tokens per second the GPU really serves, and the share of paid time it is busy: ${FORMULA.cost}.` },
    { q: `Why does our floor price drop from ${usd(s.perMOne)} to ${usd(s.perMRef)} per million tokens when ${REF_B} chats share the GPU instead of one?`,
      a: `Each step reads the same ${fmtInt(M.weightBytes)} bytes of weights whether it serves one chat or many, so the hour of rent is shared by more tokens: ${rate(s.one.tps)} against ${rate(s.ref.tps)}, ${times(s.batchGain, 1)} more. Our arithmetic on a floor.` },
    { q: 'At the same hourly price, which is cheaper to make on our floor, an input token or an output token, and why?',
      a: `An input token: ${usd(s.perMPre, 3)} against ${usd(s.perMRef, 3)} per million. A prompt is read in one big step that is limited by maths, while an output token waits for a step that must read all the weights. Both are floors.` },
    { q: `A GPU is busy half of the hours you pay for. What does that do to the price per million tokens?`,
      a: `It doubles it: the paid hours are twice as many as the busy hours. At ${pct(BUSY[BUSY.length - 1], 0)} busy the price is ${times(s.busyCut, 0)} the busy-all-hours price.` },
    { q: 'Spot is cheaper per hour. Is the cost of interruptions the main risk?',
      a: `In our arithmetic, not for the bill: ${PER_DAY[1]} interruptions a day with ${fmtSec(s.load.slow, 0)} to load the weights and ${fmtInt(WAIT_S[1])} s to find replacement capacity lose ${pct(s.sRef.lost, 1)} of the day. The risk is dropped requests and no capacity at all: AWS's guide says: "${say('spotRuns')}" (our reading: no replacement is promised). Draining ${CHAT.answer}-token chats at the floor takes about ${fmtSec(s.drainS)}, inside the ${NOTICE_S}-second notice.` },
  ];
}
