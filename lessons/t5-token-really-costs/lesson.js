// Lesson 5.47: what a token really costs. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-token-really-costs.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, PRICE, G, BATCHES, REF_B, PREFILL_STEP, BUSY, BUSY_REF, CAPEX_REF, LIFE_Y, DISC_REF, PER_DAY, WAIT_S, NOTICE_S, DEMO, M, CHAT, CTX,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, usd, usd6, usdI, fmtMs, fmtSec, fmtGB, times, pct, rate,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const code = (k) => raw(say(k));
const chips = (where, cost, result) => ({ where: metric(where, 'where it comes from'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const per = (x, d = 2) => `${usd(x, d)} per million`;
const two = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The bill', chapter: 'problem', title: 'The GPU bills by the hour; users count tokens',
    body: [
      `<p>A rented GPU costs the same per hour whether it serves one chat, a hundred chats or none. The people who use it count <b>tokens</b> (the small pieces of text a model reads and writes). To compare a GPU plan with anything else, you need <b>dollars per million tokens</b>.</p>`,
      `<p>Three numbers make it: the price of an hour, the tokens the GPU serves each second, and the <b>busy share</b> (the part of the paid hours in which it really serves requests). ${raw(FORMULA.cost)}.</p>`,
      `<p>We follow one chat service on one H100 with Qwen3-8B and vLLM ${VERSION}, as in lesson 5.12. We have no GPU here, so tokens per second come from our floor model, the best the hardware could do (lesson 5.2). Prices come from public price pages listed on ${CHECKED}. The question: how far can the price per million tokens move between renting, buying and spot?</p>`,
    ],
    callout: { kind: 'insight', text: 'Price per token = price of an hour, shared by every token made in it.' },
    changes: [['+', 'dollars per million tokens']], metrics: chips('price sheet, floor', 'three numbers', 'one comparable price'),
    scene: () => textCard('What sets the price of a token', [
      'the price of one GPU-hour',
      'tokens served each second',
      'the share of paid time it is busy',
      'divide, then scale to a million',
    ], 'three numbers'),
  },
  {
    short: 'The hour', chapter: 'concept', title: 'The price of an hour',
    body: [
      `<p>Three public price pages, one H100 SXM each, listed on ${CHECKED}. Lambda's instance table: "${say('lambda1x')}", in dollars per GPU per hour. Runpod lists "${say('runpod')}". Modal bills by the second: "${say('modalSec')}", which is ${EXPR.modalHr} = ${usd(s.modalHr)} per hour.</p>`,
      `<p>Left on all month, Lambda's price is ${EXPR.month} = ${usdI(s.month)} a month (our arithmetic; a month is a twelfth of a year). Prices on these pages change, and each service bundles different things (processors, memory, disk, network, how fast a container starts), so the sheets are not like for like. We use Lambda's ${usd(PRICE.lambda)} as our main price and show the others beside it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A price page is a listing on one day, not a quote; check what the hour includes.' },
    changes: [['+', `${usd(PRICE.lambda)} per hour, listed`]], metrics: chips('three price pages', `${usd(PRICE.lambda)} per hour`, `${usdI(s.month)} a month`),
    scene: () => barsCard('Dollars per GPU-hour (listed)', [
      { label: 'Lambda', v: PRICE.lambda, text: usd(PRICE.lambda), color: COL.own },
      { label: 'Runpod', v: PRICE.runpod, text: usd(PRICE.runpod), color: COL.own },
      { label: 'Modal', v: s.modalHr, text: usd(s.modalHr), color: COL.mixed },
    ], 'price of one hour'),
  },
  {
    short: 'Tokens/s', chapter: 'concept', title: 'Tokens per second from the floor',
    body: [
      `<p>Each decode step reads all of Qwen3-8B's weights (${fmtGB(M.weightBytes)}) and the K and V (the saved keys and values, the KV cache) of every chat in the batch, then makes one token per chat. Lesson 5.12's floor: the step cannot take less than that reading at the H100's ${G.bandwidthTBs} TB/s peak, or the arithmetic the GPU must do, whichever takes longer. For one chat at ${fmtInt(CTX)} tokens of context: ${fmtMs(s.one.s)}, so ${rate(s.one.tps)}.</p>`,
      `<p>On Lambda's price that is ${per(s.perMOne)} tokens. The same hour, shared by more chats, makes more tokens. Our floor, a table (our arithmetic; real engines are slower than their floors):</p>`,
    ],
    callout: { kind: 'tip', text: 'Use output tokens per second at your real batch size; the best single run flatters you.' },
    changes: [['+', `${rate(s.one.tps)} for one chat`]], metrics: chips('our floor', per(s.perMOne), 'one chat alone'),
    scene: () => tableCard('Decode floor, one H100', [['chats', 14, 'start'], ['tokens/s', 230, 'end'], ['$/million', 406, 'end']],
      s.rows.map((r) => [String(r.B), fmtInt(Math.round(r.tps)), usd(r.perM, 3)]), 'tokens per second', 0),
  },
  {
    short: 'Batch', chapter: 'concept', title: 'Batch size is the biggest lever',
    body: [
      `<p>With ${REF_B} chats in the batch the floor step is ${fmtMs(s.ref.s)}, only ${times(s.stepRatio, 1)} longer than one chat's, but it makes ${REF_B} tokens: ${rate(s.ref.tps)}, ${times(s.batchGain, 1)} the single chat. The price falls the same ${times(s.batchCut, 1)}, from ${per(s.perMOne)} to ${per(s.perMRef, 3)} (lesson 5.3: the weights are read once however many chats ride along).</p>`,
      `<p>Two limits. Memory: at ${fmtInt(CTX)} tokens each, the cache pool holds ${fmtInt(s.fit)} chats (lesson 5.7), and the last row of the table is that edge. Latency: each chat now waits ${fmtMs(s.ref.s)} per token instead of ${fmtMs(s.one.s)}. Our reading: a real service picks the batch its delay budget allows, and a cheap price at a batch your users cannot stand is not a price you can use.</p>`,
    ],
    callout: { kind: 'insight', text: 'In our floor, the price falls with every extra chat that shares a step.' },
    changes: [['-', `${per(s.perMOne)} to ${per(s.perMRef, 3)}`]], metrics: chips('weights read once', per(s.perMRef, 3), `${times(s.batchCut, 0)} cheaper`),
    scene: () => barsCard('Floor price per million tokens', s.rows.slice(0, BATCHES.length).map((r) => ({ label: `${r.B} chats`, v: r.perM, text: usd(r.perM, 2), color: r.B === REF_B ? COL.hit : COL.own })), 'batch decides'),
  },
  {
    short: 'In and out', chapter: 'concept', title: 'Input tokens cost less than output tokens',
    body: [
      `<p>A prompt is read in big steps. Take a step of ${fmtInt(PREFILL_STEP)} prompt tokens: its floor is set by the arithmetic, not by memory: ${fmtMs(s.pf.s)}, so ${rate(s.pf.tps)} (lesson 5.1). On the same ${usd(PRICE.lambda)} hour that is ${per(s.perMPre, 3)} input tokens, against ${per(s.perMRef, 3)} output tokens at ${REF_B} chats. Output costs ${times(s.preGap, 1)} more to make (our arithmetic, both floors).</p>`,
      `<p>So a chat is not a number of tokens but two: ${CHAT.prompt} in and ${CHAT.answer} out cost ${usd6(s.chat)} at the floor, ${usd(s.chatK, 3)} for a thousand chats (our arithmetic). A cached prompt (lesson 5.23) skips most of the input side. We compare nothing here with any company's list price, because we did not collect those prices.</p>`,
    ],
    callout: { kind: 'tip', text: 'Price input and output separately; the mix of a workload sets its true cost.' },
    changes: [['~', `input ${per(s.perMPre, 3)}, output ${per(s.perMRef, 3)}`]], metrics: chips('prefill vs decode', `${times(s.preGap, 1)} more for output`, `${usd6(s.chat)} a chat`),
    scene: () => tableCard('One chat at the floor (our arithmetic)', two, [
      ['input, per million', usd(s.perMPre, 3)],
      ['output, per million', usd(s.perMRef, 3)],
      [`one chat (${CHAT.prompt} in, ${CHAT.answer} out)`, usd6(s.chat)],
      ['a thousand chats', usd(s.chatK, 3)],
    ], 'input, then output', 3),
  },
  {
    short: 'Busy share', chapter: 'concept', title: 'Idle hours are still billed',
    body: [
      `<p>The floor assumes every paid second is spent decoding at the full batch. Traffic is not like that: it comes in waves, and a service that wants short waits keeps some room (lesson 5.15). If the GPU is busy ${pct(BUSY_REF, 0)} of the paid hours, the same tokens cost twice as much per million, because the hours that make no tokens are still on the bill.</p>`,
      `<p>At ${REF_B} chats on Lambda's ${usd(PRICE.lambda)}: ${s.busy.map((b) => `${pct(b.u, 0)} busy ${per(b.perM, 3)}`).join('; ')}. At the lowest share the price is ${times(s.busyCut, 0)} the all-busy one (our arithmetic). The busy shares are what-if values, not measurements of any service.</p>`,
      `<p>Real engines also fall short of their floors. If yours reaches half of the floor's tokens per second, the price doubles again. That is why the number to put in the formula is one you measured (lesson 5.48), not one from a table like ours.</p>`,
    ],
    callout: { kind: 'warn', text: 'Always-on hours that make no tokens are paid for like any other hour.' },
    changes: [['~', `${pct(BUSY[BUSY.length - 1], 0)} busy: ${times(s.busyCut, 0)} the price`]], metrics: chips('what-if busy shares', `${times(s.busyCut, 0)} at the lowest`, 'idle hours still bill'),
    scene: () => barsCard('Floor price by busy share', s.busy.map((b, i) => ({ label: `${pct(b.u, 0)} busy`, v: b.perM, text: usd(b.perM, 2), color: i === 0 ? COL.hit : i === s.busy.length - 1 ? COL.changed : COL.mixed })), 'idle costs money'),
  },
  {
    short: 'Rent', chapter: 'concept', title: 'Renting: always on, or by the second',
    body: [
      `<p>An always-on rental charges every hour (Lambda, above). Per-second pricing charges only while a container runs, so a quiet service pays less. Modal's page says so in its own words: "${say('modalSpiky')}" Quiet hours then cost nothing, but containers start and stop, and a model that takes minutes to load pays that time at the start of each container (lesson 5.45).</p>`,
      `<p>Our arithmetic from the two sheets: at the same busy share, an always-on hour at ${usd(PRICE.lambda)} costs more than a per-second hour at ${usd(s.modalHr)}, because the always-on rate is ${times(s.payBreak)} the per-second one before any idle time. Here per-second pricing is billed only for the busy time and ignores container start-up. At ${pct(BUSY_REF, 0)} busy and ${REF_B} chats: ${per(s.compare[0].perM, 3)} always-on, ${per(s.compare[1].perM, 3)} per second. The sheets differ in what they include, so this is a gap in listed prices, not a verdict on the services.</p>`,
    ],
    callout: { kind: 'tip', text: 'Spiky traffic favours paying per second; steady traffic favours a steady machine.' },
    changes: [['~', 'pay for busy time, not paid time']], metrics: chips('two price sheets', per(s.compare[1].perM, 3), `vs ${usd(s.compare[0].perM, 3)} always on`),
    scene: () => tableCard(`Floor price, ${pct(BUSY_REF, 0)} busy, ${REF_B} chats`, two, [
      ['always on (Lambda)', usd(s.compare[0].perM, 3)],
      ['per second (Modal)', usd(s.compare[1].perM, 3)],
      ['listed hour, Lambda', usd(PRICE.lambda)],
      ['listed hour, Modal', usd(s.modalHr)],
    ], 'pay for busy time', 1),
  },
  {
    short: 'Buy', chapter: 'concept', title: 'Buying: the price of an hour you own',
    body: [
      `<p>An owned GPU has no hourly bill, but each hour still has a cost: ${raw(EXPR.ownHr)}. Power: NVIDIA lists the H100 SXM at "${say('tdp')}"; the US commercial average was ${say('eia').split(' | ')[3]} cents per kWh in ${EXPR.eiaMonth} (EIA, preliminary). ${EXPR.power} = ${usd(s.power, 3)} per hour, ${usdI(s.powerMonth)} a month at full draw (our arithmetic; the real draw is usually lower).</p>`,
      `<p>We found no public purchase price for an H100, so the prices below are what-ifs, not quotes, each used for ${LIFE_Y} years. An owned GPU costs the same per hour busy or idle. It beats a rental you could switch off when idle (billed only for the hours you use) once its busy share is above its hourly cost divided by the rental price: ${s.own.map((o) => `${usdI(o.capex)}: ${usd(o.hr)} an hour, ${pct(o.breakEven, 0)}`).join('; ')} (our arithmetic).</p>`,
      `<p>The table leaves out the server around the GPU, network, space, cooling, the people who run it, spare machines and resale value. Each one raises the buying side, so the real break-even busy share is higher. We have no number for them, and we do not guess one.</p>`,
    ],
    callout: { kind: 'warn', text: 'Owning only counts if you add the costs around the GPU and keep it busy.' },
    changes: [['+', `${usd(s.ownRef.hr)} an hour at ${usdI(CAPEX_REF)} (what-if)`]], metrics: chips('what-if price', `${usd(s.ownRef.hr)} an hour`, `break-even ${pct(s.ownRef.breakEven, 0)} busy`),
    scene: () => tableCard('Owning one GPU (what-if)', [['purchase', 14, 'start'], ['per hour', 230, 'end'], ['break-even', 406, 'end']],
      s.own.map((o) => [usdI(o.capex), usd(o.hr), pct(o.breakEven, 0)]), 'what you pay per hour', 2),
  },
  {
    short: 'Spot', chapter: 'concept', title: 'Spot: cheap until the machine is taken back',
    body: [
      `<p>AWS says Spot instances are "${say('spotUpTo')}" and that "${say('spotPrice')}" The risk is in two more quotes. On an interruption, AWS says its notice "${say('spotNotice')}" And AWS also says: "${say('spotRuns')}" Our reading: you may lose the machine, and a replacement is not promised at once.</p>`,
      `<p>What an interruption costs in hours, by our arithmetic: reloading the weights, ${EXPR.load} = ${fmtSec(s.load.slow, 0)} when read at the baseline of a gp3 disk (up to ${fmtSec(s.load.fast)} at its maximum), plus the wait for new capacity, which we do not know. We assume the weights are read from such a disk and ignore the engine's own start-up. At ${PER_DAY[1]} interruptions a day with ${fmtInt(WAIT_S[1])} s of waiting each, the day loses ${pct(s.sRef.lost, 1)}; at ${PER_DAY[0]} a day with no wait, ${pct(s.spotLow.lost, 2)}. Those rates and waits are what-ifs.</p>`,
      `<p>So the bill is the smaller worry. At ${pct(DISC_REF, 0)} off Lambda's price (a what-if; AWS's own figure is only "up to"), ${PER_DAY[1]} interruptions a day, ${fmtInt(WAIT_S[1])} s of waiting and ${pct(BUSY_REF, 0)} busy: ${per(s.sRef.perM, 3)}. The worry is the chats on the machine. Draining ${CHAT.answer}-token answers at the ${REF_B}-chat floor takes ${fmtSec(s.drainS)}, ${times(s.drainMargin, 1)} inside the ${NOTICE_S}-second notice, if the engine stops taking new chats at the warning (lesson 5.44). Real steps are slower than floors. Our seeded toy (the code cell): ${fmtInt(DEMO.hours)} hours, ${s.demo.hits} interruptions where ${fmtInt(s.demo.expected)} were expected, ${pct(s.demo.share, 1)} of the time lost.</p>`,
    ],
    callout: { kind: 'insight', text: 'On spot the price is low and the risk is dropped chats, so build the drain and the retry first.' },
    changes: [['+', `${pct(DISC_REF, 0)} off, ${pct(s.sRef.lost, 1)} of the day lost (what-if)`]], metrics: chips('AWS pages, our maths', per(s.sRef.perM, 3), `${times(s.drainMargin, 0)} drain margin`),
    scene: () => tableCard(`Spot, ${pct(DISC_REF, 0)} off (what-if)`, [['per day', 14, 'start'], ['wait', 160, 'end'], ['lost', 290, 'end'], ['$/million', 406, 'end']],
      s.spot.filter((x) => x.d === DISC_REF).map((x) => [String(x.n), `${fmtInt(x.w)} s`, pct(x.lost, 1), usd(x.perM, 3)]), 'lost time is small', 3),
  },
  {
    short: 'Side by side', chapter: 'concept', title: 'Four ways, one price per million tokens',
    body: [
      `<p>Same floor throughput (${REF_B} chats, ${rate(s.ref.tps)}), same ${pct(BUSY_REF, 0)} busy share where the plan pays for idle time: ${s.compare.map((c) => `${c.label}, ${per(c.perM, 3)}`).join('; ')}. The widest gap is ${times(s.cmpSpan, 1)} (our arithmetic).</p>`,
      `<p>Read it with care. The buying row uses a what-if price of ${usdI(CAPEX_REF)} and leaves out every cost around the GPU. The spot row uses what-if discount, interruption and wait values. The per-second row has no idle cost by construction, but real containers start slowly. The always-on row is the one fully built from a listed price. None of this was measured on a GPU, and a real engine below its floor raises every row by the same factor, so the order stays and the gaps do not change.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each plan is a way to cut the paid hours that make no tokens.' },
    changes: [['~', `${times(s.cmpSpan, 1)} between the highest and lowest row`]], metrics: chips('the steps above', `${times(s.cmpSpan, 1)} apart`, 'order, not a rank'),
    scene: () => barsCard(`Floor price per million, ${pct(BUSY_REF, 0)} busy`, s.compare.map((c, i) => ({ label: c.label, v: c.perM, text: usd(c.perM, 3), color: i === 0 ? COL.changed : COL.mixed })), 'four ways'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Which lever is biggest',
    body: [
      `<p>Our reading of the floors, as a ranking of the levers (they measure different things, so treat it as a guide). Batch size: ${times(s.batchCut, 0)}, from one chat to ${REF_B}. Busy share: up to ${times(s.busyCut, 0)}, from all-busy to the lowest what-if. Rent, buy or spot: ${times(s.cmpSpan, 1)} across the rows, on what-if values. Input against output: ${times(s.preGap, 1)}. Before you pick a plan, fix the first two.</p>`,
      `<p>To price your own service: measure tokens per second at your real batch and prompt mix, count busy hours over a week, then try each plan with its full list of costs. Do not trust a figure, including ours, until you have run your own load.</p>`,
      `<p>Next: benchmarking without lying (lesson 5.48).</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure tokens per second and busy share first; the plan comes second.' },
    changes: [['+', 'a price per million tokens you can defend']], metrics: chips('all steps', 'batch, busy, plan', 'a defensible price'),
    scene: () => textCard('Levers, biggest first (our floors)', [
      `batch size: ${times(s.batchCut, 0)}`,
      `busy share: up to ${times(s.busyCut, 0)}`,
      `rent, buy or spot: ${times(s.cmpSpan, 1)}`,
      `output against input: ${times(s.preGap, 1)}`,
    ], 'batch first'),
  },
];

export const lesson = {
  id: 't5-token-really-costs', number: '5.47', track: 'Track 5: Inference engineering', section: 'I. Running it',
  title: 'What a token really costs',
  summary: `From a GPU's hourly price and our floor throughput to dollars per million tokens for Qwen3-8B on one H100, and how renting, buying and spot change it.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.48 Benchmarking without lying', nextHref: '#/5.48/1',
  metrics: [{ key: 'where', label: 'From' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The three numbers behind a token price', step: 1 },
    { text: 'Why batch size moves the price most', step: 4 },
    { text: 'What idle hours and input against output do', step: 6 },
    { text: 'Rent, buy and spot side by side', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-token-really-costs.py', import.meta.url), 'The floor price per million tokens for Qwen3-8B on one H100, what owning an hour costs, and a seeded month of spot interruptions. Change the price, the batch or the interruption rate and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-token-really-costs/math.js'),
  },
};
