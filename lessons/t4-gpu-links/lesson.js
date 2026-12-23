// Lesson 4.1: GPU links. Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-gpu-links.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SPEC, RATE, BITS, BATCH, CHUNK, HIDDEN, DEMO, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtUs, fmtGBs, fmtGB, pct, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [nv, pc, ib] = s.weightTimes.slice(1);
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it runs'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const TWO = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'One model, eight GPUs, four kinds of wire',
    body: [
      `<p>A big model does not fit on one GPU, or one GPU is too slow for it, so the work is split over several. The GPUs then have to talk: they send tensors (blocks of numbers) to each other. How fast they can talk decides which split is sensible.</p>`,
      `<p>This lesson measures the wires. We use one running example for the whole track: Qwen3-8B (${s.layers} layers, hidden size ${fmtInt(HIDDEN)}, weights ${fmtGB(s.weights)} in BF16) on an eight-GPU H100 SXM server like NVIDIA's DGX H100. Qwen3-8B fits on one GPU; we use it because its sizes are real and small, and the arithmetic is the same for a larger model.</p>`,
      `<p>The four wires: GPU memory (the ruler), <b>NVLink</b> (GPU to GPU inside a server), <b>PCIe</b> (the general bus of the server) and <b>InfiniBand</b> (server to server). We read each from NVIDIA's own pages and then ask what a tensor costs on each. No GPU was run for this lesson; every time is our arithmetic on vendor numbers, bandwidth only.</p>`,
    ],
    callout: { kind: 'insight', text: 'Speed of the wire decides which parallel split a GPU group can afford.' },
    changes: [['+', 'four wires to compare']], metrics: chips('eight GPUs, one server', 'bytes ÷ bandwidth', 'a layout rule'),
    scene: () => textCard('Four wires', [
      'GPU memory: the ruler',
      'NVLink: GPU to GPU, in a server',
      'PCIe: the server\'s general bus',
      'InfiniBand: server to server',
    ], 'which wire carries what'),
  },
  {
    short: 'The ruler', chapter: 'concept', title: 'The ruler: a GPU reading its own memory',
    body: [
      `<p>Before any link, one reference. An H100 SXM reads its own memory at ${fmtGBs(RATE.hbm)}: NVIDIA's table says "${say('hbm')}" for the SXM card (the table's second column is a different card, covered in the PCIe step). A decode step must read all the weights once (lesson 5.1), so for Qwen3-8B the weights alone take ${fmtGB(s.weights)} ÷ ${fmtGBs(RATE.hbm)} = ${fmtMs(s.wRead)}. We call it the weight-read time.</p>`,
      `<p>Every link below is slower than this. The question is how much slower, because a message that takes longer than the weight read becomes the new limit.</p>`,
      `<p>One rule does all the arithmetic in this lesson: ${raw(FORMULA.time)}. It gives a floor: a real message also pays a start-up delay that depends on the software and the hardware (lesson 4.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Time for a message = bytes ÷ bandwidth. It is a floor, never a promise.' },
    changes: [['+', `weight read ${fmtMs(s.wRead)}`]], metrics: chips('inside one GPU', fmtGBs(RATE.hbm), `${fmtMs(s.wRead)} weight read`),
    scene: () => tableCard('Reading Qwen3-8B\'s weights', TWO, [
      ['bytes', fmtInt(s.weights)],
      ['memory speed', fmtGBs(RATE.hbm)],
      ['time', fmtMs(s.wRead)],
    ], `${fmtMs(s.wRead)} per read`, 2),
  },
  {
    short: 'NVLink', chapter: 'concept', title: 'NVLink: a direct wire between GPUs',
    body: [
      `<p>NVLink is NVIDIA's own link between GPUs. NVIDIA's H100 table gives the SXM card "${say('h100Sxm')}", and the Hopper write-up says it is the fourth generation, "${say('nvlinkTotal')}"</p>`,
      `<p>The word "total" matters. NVIDIA's own PCIe line shows how it counts: "${say('pcie')}". The totals count both directions together. Our reading is that NVLink's total counts the same way, so one direction is ${EXPR.nvEach}.</p>`,
      `<p>NVIDIA's NVLink page lists ${SPEC.nvlinkLinks} links as the most one GPU has in this generation. Our arithmetic: ${EXPR.perLink} total per link. A GPU has many parallel links, like many lanes of a road, and their speeds add.</p>`,
    ],
    callout: { kind: 'warn', text: 'Vendor totals count both directions; one direction is half.' },
    changes: [['+', `${fmtGBs(RATE.nvlink)} each way`]], metrics: chips('GPU to GPU, in a box', `${fmtGBs(SPEC.nvlink)} total`, `${fmtGBs(RATE.nvlink)} each way`),
    scene: () => tableCard('NVLink, H100 SXM', TWO, [
      ['total per GPU', fmtGBs(SPEC.nvlink)],
      ['links per GPU', String(SPEC.nvlinkLinks)],
      ['per link (total)', fmtGBs(s.perLink)],
      ['one direction', fmtGBs(RATE.nvlink)],
    ], `${fmtGBs(RATE.nvlink)} each way`, 3),
  },
  {
    short: 'NVSwitch', chapter: 'concept', title: 'NVSwitch: every pair at full speed',
    body: [
      `<p>Eight GPUs cannot each have a private wire to the other seven without splitting their links. A DGX H100 puts <b>NVSwitch</b> chips (switches for NVLink) between the GPUs. NVIDIA: "${say('nvswitch')}" The same box holds "${say('dgxGpus')}"</p>`,
      `<p>The effect, in our reading: any GPU can talk to any other through the switch without sharing its links among seven neighbours, so a group of eight behaves like one flat pool. That is why a collective such as AllReduce (lesson 4.2) can use the full bandwidth of every GPU at the same time.</p>`,
      `<p>Other vendors have their own fast link. AMD's MI355X sheet lists "${say('amdLinks')}" and "${say('amdLink')}": ${EXPR.amd} per GPU (our arithmetic). Our reading: that is one link for each of the ${SPEC.amdLinks} other GPUs in a box of eight, so a single pair gets one link, ${fmtGBs(SPEC.amdLink)}. The sheet does not say whether the figure counts both directions, so find that out before you compare it with NVLink's ${fmtGBs(SPEC.nvlink)}.</p>`,
      `<p>NVLink can also cross servers, but only with extra switches. NVIDIA: "${say('nvswitchSystem')}" That is a special build; an ordinary cluster joins servers with InfiniBand, next.</p>`,
    ],
    callout: { kind: 'insight', text: 'Inside one server NVSwitch makes all eight GPUs equal neighbours.' },
    changes: [['+', 'all pairs share one fast fabric']], metrics: chips('inside the server', `${SPEC.nvSwitchPorts} ports per switch`, 'one flat pool'),
    scene: () => textCard('One DGX H100 server', [
      `${SPEC.gpus} GPUs`,
      'NVSwitch chips between them',
      `each GPU: ${fmtGBs(RATE.nvlink)} each way`,
      'a pair talks through the switch',
    ], 'a flat pool of eight'),
  },
  {
    short: 'PCIe', chapter: 'concept', title: 'PCIe: the slower general bus',
    body: [
      `<p>PCIe is the bus that joins every card in a computer to the CPU. NVIDIA's Hopper write-up: "${say('pcie')}", and the same text says NVLink runs at seven times PCIe Gen 5. Our arithmetic: ${SPEC.nvlink} ÷ ${SPEC.pcie} = ${times(s.ratio.total, 2)}, so NVIDIA's ratio is the ratio of the two totals.</p>`,
      `<p>The H100 also comes as a plain PCIe card. In NVIDIA's table the second column is the H100 NVL, a PCIe card. It lists "${say('h100Card')}". So it has an NVLink bridge to one partner card at ${fmtGBs(SPEC.nvlinkCard)} total (${fmtGBs(RATE.nvlinkCard)} each way, our arithmetic), and PCIe is the path to everything else.</p>`,
      `<p>vLLM's code shows the difference in practice. A code comment in its custom all-reduce file reads "${say('customAr')}" and goes on to say this gives little gain over NCCL (NVIDIA's collective library). The faster path that vLLM writes for NVLink machines does not help when the GPUs have no NVLink.</p>`,
    ],
    callout: { kind: 'tip', text: 'Run the topology command before you plan: PCIe-only GPUs get a different layout from NVLink GPUs.' },
    changes: [['+', `PCIe ${fmtGBs(SPEC.pcieEach)} each way`]], metrics: chips('GPU to CPU, the rest', `${fmtGBs(SPEC.pcie)} total`, `${times(s.ratio.total, 2)} below NVLink`),
    scene: () => barsCard('One direction, GB/s', [
      { label: 'NVLink', v: RATE.nvlink, text: fmtGBs(RATE.nvlink), color: COL.hit },
      { label: 'PCIe', v: RATE.pcie, text: fmtGBs(RATE.pcie), color: COL.changed },
    ], 'NVLink is much faster'),
  },
  {
    short: 'InfiniBand', chapter: 'concept', title: 'InfiniBand: between servers',
    body: [
      `<p>Different servers connect through network cards. In the DGX H100: "${say('dgxNics')}" The guide gives that line for the network cards; there are ${SPEC.nics} cards for ${SPEC.gpus} GPUs, and our reading is one card per GPU.</p>`,
      `<p>Network speeds are in bits. The card's spec says "${say('ndr')}": that is the NDR rate, four lanes at one hundred gigabits. A byte has ${BITS} bits, so ${EXPR.ib} (${raw(FORMULA.bits)}). Our reading is that a port's speed is for one direction. For the whole server: ${EXPR.node}.</p>`,
      `<p>The gap is large. Our arithmetic, one direction: NVLink ${fmtGBs(RATE.nvlink)} against InfiniBand ${fmtGBs(RATE.ib)} is ${times(s.ratio.ib, 0)} per GPU. The gap is old, not new. Megatron-LM's authors describe their own (older V100) cluster as "${say('megatron')}", which is ${times(s.ratio.mega, 0)} (our arithmetic). The paper does not say whether both figures count the same way, so take it as a rough sign only.</p>`,
      `<p>The same job can run over Ethernet switches. <b>RoCE</b> (RDMA over Converged Ethernet) lets a network card read and write another machine's memory directly, as InfiniBand does. Meta trained its largest Llama 3 model on RoCE and the smaller ones on InfiniBand. The paper: "${say('roceBoth')}" It adds: "${say('roceSame')}". So look first at how many cards a server has and how fast they are (our reading). A ${SPEC.oldNicGbit} Gbit/s card gives ${RATE.oldIb} GB/s, and Qwen3-8B's weights would take ${fmtMs(s.oldIbT, 0)} over it instead of ${fmtMs(ib.t, 0)} (our arithmetic).</p>`,
    ],
    callout: { kind: 'warn', text: 'Network ports are quoted in bits; divide by eight to compare with GB/s.' },
    changes: [['+', `${fmtGBs(RATE.ib)} per card`]], metrics: chips('server to server', `${fmtGBs(RATE.ib)} per card`, `${times(s.ratio.ib, 0)} slower than NVLink`),
    scene: () => tableCard('InfiniBand, one DGX H100', TWO, [
      ['port speed', `${SPEC.nicGbit} Gbit/s`],
      ['per card', fmtGBs(RATE.ib)],
      ['cards', String(SPEC.nics)],
      ['whole server', fmtGBs(s.ratio.node)],
    ], `${fmtGBs(RATE.ib)} per card`, 1),
  },
  {
    short: 'The switches', chapter: 'concept', title: 'Above the port: switches that thin out',
    body: [
      `<p>Servers hang on layers of switches: one per rack, more to join the racks. If the upper layers can carry everything the ports below can send, the network has <b>full bisection bandwidth</b>: any half of the GPUs can talk to the other half at full port speed. If not, it is <b>oversubscribed</b>.</p>`,
      `<p>Llama 3's training cluster has both. Its racks form "${say('pod')}"; the layer above the pods has "${say('overSub')}". If every GPU sends across pods at once, a ${fmtGBs(RATE.ib)} port gets ${EXPR.thin} (our arithmetic).</p>`,
      `<p>Our reading: keep groups that talk often under the same switches, and test at your full size. In that cluster "${say('rack16')}" on one switch, so a test on the two servers of one rack would never touch the thin layer.</p>`,
      `<p>DeepSeek-V3's cluster avoided a third layer. It had ${SPEC.planes} separate two-layer networks, called planes, one per GPU of a server. Each plane joins only one GPU from each server, so two layers reach more servers (our reading). To change plane, traffic first hops inside the server to another network card.</p>`,
    ],
    callout: { kind: 'warn', text: 'Port speed is what you get under the same switches. Ask what is left when every GPU sends to the far side at once.' },
    changes: [['+', `${EXPR.thin} per GPU across pods`]], metrics: chips('above the racks', `${RATE.thin.toFixed(1)} GB/s across pods`, `${fmtGBs(RATE.ib)} at the port`),
    scene: () => tableCard('One GPU\'s share, every GPU sending', TWO, [
      [`${SPEC.nicGbit} Gbit/s port`, fmtGBs(RATE.ib)],
      [`${SPEC.oldNicGbit} Gbit/s port`, `${RATE.oldIb} GB/s`],
      [`${SPEC.nicGbit} Gbit/s, across pods`, `${RATE.thin.toFixed(1)} GB/s`],
    ], 'the thin layer decides', 2),
  },
  {
    short: 'Compare', chapter: 'concept', title: 'The same weights over each wire',
    body: [
      `<p>Now the same bytes over each wire. Qwen3-8B's weights (${fmtGB(s.weights)}) from one GPU to another, one direction, bandwidth only (our arithmetic, ${FORMULA.time}): over NVLink ${fmtMs(nv.t)}, over PCIe ${fmtMs(pc.t)}, over InfiniBand ${fmtMs(ib.t)}. Reading them from the GPU's own memory: ${fmtMs(s.wRead)}.</p>`,
      `<p>So NVLink is ${times(s.ratio.mem)} slower than memory, and the other two are ${times(s.slower.pcie, 0)} and ${times(s.slower.ib, 0)} slower. Memory to NVLink is a big step, and so is NVLink to PCIe; InfiniBand is only a little slower again than PCIe.</p>`,
      `<p>Moving weights is rare (it happens when a replica starts). What matters at run time is the stream of small tensors between GPUs, next.</p>`,
    ],
    callout: { kind: 'insight', text: `Every link is far slower than the GPU's own memory; NVLink is the fastest of the three.` },
    changes: [['~', 'time to move the weights']], metrics: chips('one direction', `${fmtMs(nv.t)} on NVLink`, `${fmtMs(ib.t, 0)} on InfiniBand`),
    scene: () => barsCard('Moving the weights (our arithmetic)', [
      { label: 'memory', v: s.wRead, text: fmtMs(s.wRead), color: COL.own },
      { label: 'NVLink', v: nv.t, text: fmtMs(nv.t, 1), color: COL.hit },
      { label: 'PCIe', v: pc.t, text: fmtMs(pc.t, 0), color: COL.mixed },
      { label: 'InfiniBand', v: ib.t, text: fmtMs(ib.t, 0), color: COL.changed },
    ], 'each step down is slower'),
  },
  {
    short: 'A tensor', chapter: 'concept', title: 'A hidden state at each layer',
    body: [
      `<p>Tensor parallel (lesson 4.5) splits each layer's matrices over several GPUs, and after the split each GPU holds only part of the answer. They must add their parts. The Megatron-LM paper says its MLP block "${say('megaOne')}", so at least one sum across GPUs per layer. We count only that one: lesson 4.6 gives the full count.</p>`,
      `<p>What is sent is the hidden state of every token in the batch. For ${BATCH} decoding chats: ${EXPR.msg}. For a ${CHUNK}-token chunk of prompt: ${EXPR.chunk}.</p>`,
      `<p>One copy of the small message takes ${fmtUs(s.dec.rows[0].t)} over NVLink, ${fmtUs(s.dec.rows[1].t)} over PCIe and ${fmtUs(s.dec.rows[2].t)} over InfiniBand. Our arithmetic. A real AllReduce moves about twice that per GPU (lesson 4.2) and pays the start-up delay, so these are floors.</p>`,
    ],
    callout: { kind: 'insight', text: 'A decode message is small; a prefill message is large. The same wire treats them very differently.' },
    changes: [['+', `${fmtInt(s.dec.bytes)} bytes per layer in decode`]], metrics: chips('every layer', `${fmtInt(s.dec.bytes)} B (decode)`, `${fmtInt(s.pre.bytes)} B (prefill)`),
    scene: () => tableCard('One copy of the hidden state', [['wire', 14, 'start'], ['decode', 270, 'end'], ['chunk', 406, 'end']], s.dec.rows.map((r, i) => [r.name, fmtUs(r.t), fmtUs(s.pre.rows[i].t)]), 'bytes ÷ bandwidth', 0),
  },
  {
    short: 'Every layer', chapter: 'concept', title: 'Why the layer count matters',
    body: [
      `<p>Qwen3-8B has ${s.layers} layers, so at least ${s.layers} such messages per step. Our arithmetic, bandwidth only, one copy each, compared with the ${fmtMs(s.wRead)} weight read:</p>`,
      `<p>Decode, ${BATCH} chats: ${s.dec.rows.map((r) => `${r.name} ${fmtMs(r.steps, 3)} (${pct(r.share)})`).join(', ')}. Small: bandwidth is not what hurts here. What is left to study is the start-up delay per message, which we did not measure (lesson 4.4).</p>`,
      `<p>Prefill, one ${CHUNK}-token chunk: ${s.pre.rows.map((r) => `${r.name} ${fmtMs(r.steps, 2)} (${pct(r.share, 0)})`).join(', ')}. On NVLink the messages cost a fraction of the weight read; on the slower wires they cost more than the whole weight read, before counting the extra AllReduce traffic. This lower bound is what ties the split to the wire.</p>`,
    ],
    callout: { kind: 'warn', text: 'Long messages on a slow wire cost more than reading the weights; keep them on NVLink.' },
    changes: [['~', `${s.layers} messages per step, at least`]], metrics: chips('per prefill chunk', `${pct(s.pre.rows[0].share, 0)} on NVLink`, `${pct(s.pre.rows[2].share, 0)} on InfiniBand`),
    scene: () => barsCard(`${s.layers} messages, ${CHUNK}-token chunk (floor)`, [
      { label: 'weight read', v: s.wRead, text: fmtMs(s.wRead), color: COL.own },
      ...s.pre.rows.map((r, i) => ({ label: r.name, v: r.steps, text: fmtMs(r.steps, 2), color: i ? COL.changed : COL.hit })),
    ], 'wire speed decides'),
  },
  {
    short: 'The rule', chapter: 'concept', title: 'The layout rule',
    body: [
      `<p>So tensor parallel, which sends a tensor at every layer, goes inside one server on NVLink. vLLM's guide says it plainly: "${say('vllmTp')}" The flags are ${raw(CMD.tp)} and ${raw(CMD.pp)}.</p>`,
      `<p>Pipeline parallel (lesson 4.7) cuts the layers into stages. In vLLM's Qwen2 file a stage hands the next one a pair of tensors, written ${code('stage')} in the code, once, not at every layer. Our reading: that is why stages are the split to use across the slower wire between servers.</p>`,
      `<p>Our reading of the whole picture: put the chattiest split on the fastest wire. The fast wire is small (one server), the slow wire is large (many servers), and the layout puts chatter where the speed is. Lessons 4.5 to 4.7 give the byte counts for each split.</p>`,
    ],
    callout: { kind: 'tip', text: 'Tensor parallel in the server on NVLink; pipeline stages across servers.' },
    changes: [['+', 'tensor in, pipeline across']], metrics: chips('layout', 'tensor: in a server', 'stages: across servers'),
    scene: () => textCard('Where each split lives', [
      'tensor parallel: NVLink, in a server',
      'pipeline stages: InfiniBand, between servers',
      'chatty split on the fast wire',
      'quiet split on the slow wire',
    ], 'chatty on fast, quiet on slow'),
  },
  {
    short: 'A whole rack', chapter: 'concept', title: 'When the fast group is a whole rack',
    body: [
      `<p>The rule says "inside one server" because that is where NVLink ends in a DGX H100. Newer systems stretch it. NVIDIA's GB200 NVL72 is one rack with "${say('nvl72')}": ${SPEC.nvl72} GPUs that reach each other over NVLink. Its page and the GB300 NVL72 page both list "${say('nvl72Bw')}".</p>`,
      `<p>Per GPU that is ${EXPR.rack}. Read as a total of both directions, like the H100's ${SPEC.nvlink} GB/s (our reading), it is ${fmtGBs(RATE.nvlink5)} each way: ${times(s.rack.x450, 0)} the H100's ${RATE.nvlink} and ${times(s.rack.xIb, 0)} one ${SPEC.nicGbit} Gbit/s card.</p>`,
      `<p>Take the prefill chunk again: ${s.layers} messages of ${fmtInt(s.pre.bytes)} bytes. A group of ${SPEC.twoServers} GPUs on two H100 servers must cross InfiniBand: ${fmtMs(s.rack.ibT)}. Inside the rack: ${fmtMs(s.rack.t)} (our arithmetic, bandwidth only).</p>`,
      `<p>So the chattiest split goes inside one NVLink group, whatever its size. Groups past eight GPUs become worth trying, for example to spread a model's experts (lesson 4.8; our reading). Two limits stay: outside the rack you are on the network again (${fmtGBs(RATE.gb300)} per GPU on GB300), and the group size must still divide the model's heads (lesson 4.6).</p>`,
    ],
    callout: { kind: 'insight', text: 'The boundary that matters is the end of the NVLink group, not the edge of the server box.' },
    changes: [['~', 'one server becomes one NVLink group']], metrics: chips('inside one rack', `${SPEC.nvl72} GPUs on NVLink`, `${fmtGBs(RATE.nvlink5)} each way`),
    scene: () => tableCard('How big is the fast group?', [['group', 14, 'start'], ['GPUs', 230, 'end'], ['each way', 406, 'end']], [
      ['DGX H100', String(SPEC.gpus), fmtGBs(RATE.nvlink)],
      ['NVL72 rack', String(SPEC.nvl72), fmtGBs(RATE.nvlink5)],
      ['two DGX H100', String(SPEC.twoServers), `${fmtGBs(RATE.ib)} between`],
    ], `${fmtMs(s.rack.ibT)} falls to ${fmtMs(s.rack.t)}`, 1),
  },
  {
    short: 'Demo', chapter: 'concept', title: 'A small seeded run',
    body: [
      `<p>The code cell below recomputes this lesson's numbers and runs one small demo. It draws ${fmtInt(s.demo.steps)} decode steps with a random batch from one to ${DEMO.maxTokens} tokens (seeded, so every run prints the same), and finds the mean message of ${fmtInt(Math.round(s.demo.meanBytes))} bytes.</p>`,
      `<p>One copy of the mean message: ${s.demo.rows.map((r) => `${r.name} ${fmtUs(r.t)}`).join(', ')}. ${s.layers} copies are ${s.demo.rows.map((r) => `${r.name} ${pct(r.share)}`).join(', ')} of the weight read. It is the same story as the fixed batch: small messages, small bandwidth cost, so for decode the start-up delay is what is left to study (lesson 4.4).</p>`,
    ],
    callout: { kind: 'insight', text: 'For small decode messages bandwidth is cheap on every wire; for big prefill messages it is not.' },
    changes: [['+', 'seeded demo in the code cell']], metrics: chips('code cell', `${fmtInt(s.demo.steps)} random steps`, `${fmtInt(Math.round(s.demo.meanBytes))} bytes mean`),
    scene: () => barsCard(`Mean decode message, ${s.layers} copies`, s.demo.rows.map((r, i) => ({ label: r.name, v: r.steps, text: fmtMs(r.steps, 3), color: i ? COL.mixed : COL.hit })), 'small on every wire'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to remember',
    body: [
      `<p>Four wires, and every link far slower than memory: memory ${fmtGBs(RATE.hbm)}, NVLink ${fmtGBs(RATE.nvlink)} each way (${fmtGBs(SPEC.nvlink)} total), PCIe ${fmtGBs(RATE.pcie)} each way, InfiniBand ${fmtGBs(RATE.ib)} per card. All from NVIDIA's pages; the per-direction figures and the InfiniBand reading are ours.</p>`,
      `<p>The arithmetic is one line, bytes ÷ bandwidth, and it gives a floor. It says that a long message at every layer belongs on NVLink, and that the layout follows the wires. We did not run a GPU and did not measure the start-up delay.</p>`,
      `<p>Next: how GPUs add their parts together with a ring (lesson 4.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Know the wire first: bytes ÷ bandwidth tells you which split it can carry.' },
    changes: [['+', 'four wires, one rule']], metrics: chips('all', 'bytes ÷ bandwidth', 'a floor per message'),
    scene: () => tableCard('The four wires (one direction)', TWO, [
      ['memory', fmtGBs(RATE.hbm)],
      ['NVLink', fmtGBs(RATE.nvlink)],
      ['PCIe', fmtGBs(RATE.pcie)],
      ['InfiniBand', fmtGBs(RATE.ib)],
    ], 'four wires, four speeds', 1),
  },
];

export const lesson = {
  id: 't4-gpu-links', number: '4.1', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'GPU links',
  summary: `How fast are NVLink, NVSwitch, InfiniBand and PCIe, what do they cost for Qwen3-8B's tensors, and why that decides the layout. Vendor numbers and our arithmetic; no GPU run.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '4.2 Ring AllReduce', nextHref: '#/4.2/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Read each wire\'s speed and its unit', step: 3 },
    { text: 'Compare links in one unit and one direction', step: 8 },
    { text: 'Price a tensor on each wire', step: 10 },
    { text: 'Place tensor and pipeline splits', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-gpu-links.py', import.meta.url), 'The time to move Qwen3-8B\'s weights and its hidden-state messages over each wire, and the seeded demo. Change a bandwidth or the token count and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-gpu-links/math.js'),
  },
};
