// Lesson 5.45a: the platform layer. Every fact comes from ./math.js; no number is typed here
// (tests/check-platform.mjs fails if one is).
import {
  story, quiz, show, EXPR, FORMULA, CMD, TERMS, PIN, PIN_OF, GROUP, PODS_PER_GROUP, TOY, SCALE, SEQ, LOCK, TOOLS, JOBS, DGD, exactMixed, matched, routable,
  VERSION, SOURCES, CHECKED, FETCHED, WORK, DEEPER, fmtGB, fmtInt, pct, f2, points,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const q = (k) => `"${show(k)}"`;
const chips = (unit, rule, gives) => ({ unit: metric(unit, 'what is managed'), rule: metric(rule, 'what moves together'), gives: metric(gives, 'what you get') });
const li = (items) => `<ul class="takeaways">${items.map((x) => `<li>${x}</li>`).join('')}</ul>`;
const pinOf = (t) => PIN[PIN_OF[t.key]];
const fewer = (list) => Math.min(...list.map(([a, b]) => matched(a, b)));
const worst = (list) => Math.max(...list.map(([a, b]) => exactMixed(a, b)));
const dead = (list) => list.filter(([a, b]) => !routable(a, b)).length;

const steps = [
  {
    short: 'Many pods', chapter: 'problem', title: 'One replica is now several pods',
    body: [
      `<p>Lessons 5.43, 5.44 and 5.45 talk about routing, draining and scaling replicas. All three assume that something creates the pods of a replica, keeps them together and updates them. This lesson is about that layer: the Kubernetes tools that sit around vLLM. (A <b>pod</b> is the smallest thing Kubernetes runs: one or more containers started together on one machine.)</p>`,
      `<p>Our story: Qwen3-8B and Qwen3-32B replicas on H100 GPUs, vLLM ${VERSION}. Qwen3-8B has ${fmtGB(s.q8.weightBytes)} of weights and fits one GPU, so one pod is one replica. Qwen3-32B has ${fmtGB(s.q32.weightBytes)}. On one GPU that leaves ${fmtGB(s.one32.poolGB * 1e9)} for the KV cache; split over a group of ${GROUP.tp} GPUs (tensor parallel, lesson 5.38) each GPU holds ${fmtGB(s.two32.weightGB * 1e9)} and leaves ${fmtGB(s.two32.poolGB * 1e9)}. This is our arithmetic and an upper bound: it reserves nothing else. That replica is a group that lives and dies together.</p>`,
      `<p>Now split prefill from decode (lesson 5.41) and put a router in front. One slice of the service is a router, a prefill group and a decode group. If each group spans ${PODS_PER_GROUP} pods of one GPU each (our setup choice, to show the idea), that is ${EXPR.pods} and ${EXPR.gpus}. To plain Kubernetes these are unrelated pods.</p>`,
      `<p>What this lesson is: a reading of each project's own pages, at one commit each, saved on ${FETCHED}. We installed nothing, applied no manifest and ran no controller. The behaviour below is what the pages document, not what we tested.</p>`,
    ],
    callout: { kind: 'insight', text: 'A replica can be a group of pods, and a service can be several roles. Something must treat each as one unit.' },
    changes: [['+', `one slice: ${s.pods} pods`]], metrics: chips('a slice', `${s.pods} pods, ${s.gpus} GPUs`, 'one service'),
    scene: () => tableCard('The story, counted', [['item', 14, 'start'], ['value', 406, 'end']], [
      [`${s.q8.name} weights`, fmtGB(s.q8.weightBytes)],
      [`${s.q32.name} weights`, fmtGB(s.q32.weightBytes)],
      [`${s.q32.name}, each of ${GROUP.tp} GPUs`, fmtGB(s.two32.weightGB * 1e9)],
      ['pods in one slice', String(s.pods)],
      ['GPUs in one slice', String(s.gpus)],
    ], `${s.pods} pods, one service`, 3),
  },
  {
    short: 'Four words', chapter: 'concept', title: 'The Kubernetes words, in one line each',
    body: [
      `<p>Our plain glosses, not quotes (Kubernetes' own pages say more):</p>`,
      li([
        `<b>Pod</b>: one or more containers started together on one machine. The vLLM server is a container in a pod.`,
        `<b>Deployment</b>: an object that says "keep this many identical pods running", and replaces them when you update. The pods are interchangeable.`,
        `<b>Custom resource</b>: a new kind of object added to Kubernetes, with its own fields, for example a LeaderWorkerSet. It records what you want. It does nothing by itself.`,
        `<b>Operator</b> (also called a controller): a program in the cluster that watches those objects and creates, deletes and updates pods to match them.`,
        `<b>Horizontal Pod Autoscaler</b> (HPA): Kubernetes' own autoscaler. Its page says: ${q('hpa')} (such as a Deployment) to match demand.`,
      ]),
      `<p>Every tool below is a custom resource plus an operator. You apply the resource; the operator makes the pods.</p>`,
    ],
    callout: { kind: 'tip', text: 'Tool = custom resource (what you ask for) + operator (what makes it so).' },
    changes: [['+', 'resource plus operator']], metrics: chips('pods, via objects', 'the operator decides', 'what you applied'),
    scene: () => textCard('Four words', [
      'pod: containers on one machine',
      'Deployment: identical pods, kept up',
      'custom resource: a new kind of object',
      'operator: the program that acts on it',
    ], 'objects plus operators'),
  },
  {
    short: 'Deployment', chapter: 'concept', title: 'Where a plain Deployment stops',
    body: [
      `<p>llm-d's docs say it directly: ${q('lmoDeploy')} Large models spread over several GPUs ${q('lmoGroups')}</p>`,
      `<p>Splitting prefill from decode adds a second problem: the roles ${q('lmoRoles')} RoleBasedGroup's README makes the same point from its own side. A service is ${q('rbgChain')}, and it needs atomic operations: ${q('rbgAtomic')}.</p>`,
      `<p>Two separate projects state one problem. For ${s.q8.name}, on one machine, a Deployment is still the right tool (our reading): one pod, one GPU, nothing to keep together. vLLM's own Kubernetes guide uses a Deployment with health probes for that case.</p>`,
    ],
    callout: { kind: 'warn', text: 'A Deployment treats pods as interchangeable. A group of pods, and a service of roles, are not.' },
    changes: [['~', 'pods are no longer independent']], metrics: chips('independent pods', 'nothing', 'fine for one pod'),
    scene: () => textCard('A Deployment against the story', [
      `${s.q8.name}: one pod, one GPU`,
      `${s.q32.name}: a group of pods`,
      'service: roles that need a ratio',
      'Deployment: independent pods only',
    ], 'independent pods only'),
  },
  {
    short: 'Five jobs', chapter: 'concept', title: 'Five jobs for a group of pods',
    body: [
      `<p>Our reading of the two problem statements: a platform for grouped, multi-role serving must do five jobs that a Deployment does not.</p>`,
      li(JOBS.map((j) => j.text.charAt(0).toUpperCase() + j.text.slice(1))),
      `<p>We use these five to read each tool. Where a tool's pages are silent on one, we say so. Routing choices (lesson 5.43), draining and health (lesson 5.44) and scale policy and cold start (lesson 5.45) belong to other lessons; here the question is only which pods form a unit.</p>`,
    ],
    callout: { kind: 'insight', text: 'Create, restart, update, scale, tell the router: five jobs, all at the level of the group.' },
    changes: [['+', 'five jobs, our reading']], metrics: chips('group or role', 'five jobs', 'a checklist'),
    scene: () => textCard('Five jobs', JOBS.map((j) => j.line), 'five jobs'),
  },
  {
    short: 'LWS', chapter: 'concept', title: 'LeaderWorkerSet: one replica is one group',
    body: [
      `<p>LeaderWorkerSet (LWS) is a Kubernetes SIG project. Its README: ${q('lwsUnit')} ${q('lwsReplica')}. The group size is the number of pods in it: ${EXPR.size} (our setup).</p>`,
      `<p>Everything counts groups, not pods: ${q('lwsGroup')} For scaling: ${q('lwsScale')}. For restarts: ${q('lwsRestart')} Our reading: that is the "restart together" job, switched on by you.</p>`,
      `<p>vLLM's own example for LWS shows the shape: a ${raw(CMD.size)}, a ${raw(CMD.restart)}, a leader template and a worker template. It needs ${q('vlwsPrereq')} We did not apply it. Gang scheduling (all pods placed or none) is there too, marked ${q('lwsGang')}</p>`,
    ],
    callout: { kind: 'insight', text: 'In LWS, HPA, rolling updates and restarts all count groups, not pods.' },
    changes: [['+', 'group = one replica'], ['+', 'restart the group (opt-in)']], metrics: chips('a group', 'its pods', 'one replica'),
    scene: () => tableCard('One LWS group for a Qwen3-32B role', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['pods in the group (size)', String(s.size)],
      ['GPUs per pod', String(s.perPodGpus)],
      ['GPUs in the group', String(GROUP.tp)],
      ['HPA counts', 'groups'],
      ['restart', 'whole group, opt-in'],
    ], 'one group, one unit', 0),
  },
  {
    short: 'DisaggSet', chapter: 'concept', title: 'DisaggregatedSet: all roles as one slice',
    body: [
      `<p>LWS handles one role. For prefill plus decode, the same project has DisaggregatedSet (DS): ${q('dsBuilds')} Both APIs are being co-designed with llm-d.</p>`,
      `<p>Among its features, the README lists: ${q('dsUnit')} Roles are the parts of the service, such as prefill and decode. ${q('dsSlice')} The generated objects are named so you can see it: ${q('dsName')}. In our story one slice holds a prefill LWS and a decode LWS, each a group of ${GROUP.tp} GPUs.</p>`,
      `<p>Three more things. The README: ${q('dsLockstep')} It also lists: ${q('dsHeadless')} And llm-d's page on DS says: ${q('dsPlacement')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'DS puts the roles of one service into one slice, and gives the router a revision to read.' },
    changes: [['+', 'slice = all roles'], ['+', 'revision label on every pod']], metrics: chips('a slice', 'all roles', 'LWS under the hood'),
    scene: () => textCard('One slice, two LWS objects', [
      'DisaggregatedSet',
      '  prefill: a LeaderWorkerSet',
      '  decode: a LeaderWorkerSet',
      'one revision label on every pod',
    ], 'a slice of roles'),
  },
  {
    short: 'RBG', chapter: 'concept', title: 'RoleBasedGroup: roles, instances, a policy',
    body: [
      `<p>RoleBasedGroup (RBG) takes a different route. Its repository is under the SGLang project's organisation, and its README: ${q('rbgTag')} It treats a service as ${q('rbgUnit')}</p>`,
      `<p>Its words: a <b>Role</b> is the ${q('rbgRole')} A <b>RoleInstance</b> is ${q('rbgInstance')} A <b>${CMD.coordinated}</b> is ${q('rbgCoord')} It controls ${raw(CMD.maxSkew)} and ${raw(CMD.progression)} during rolling updates and scaling, to keep roles from drifting apart: ${q('rbgSkew')}</p>`,
      `<p>Per role it also has a rollout setting, start-up order (${q('rbgDeps')}), a scaling adapter (a later step) and a restart policy: ${q('rbgRestart')} A role can be one pod per instance or, for tensor parallelism, ${q('rbgLeader')}.</p>`,
      `<p>Age matters. Its README lists ${TERMS.rbgNew} as a stable release on ${TERMS.rbgDate} (release ${TERMS.rbgStable}), and says the ${TERMS.rbgOld} API and the Deployment, StatefulSet and LeaderWorkerSet workload types ${q('rbgOld')} Field names will move; record the version you read.</p>`,
    ],
    callout: { kind: 'warn', text: 'The API is young. Read the version, and expect names to change.' },
    changes: [['+', 'role, instance, policy']], metrics: chips('a group of roles', 'a coordinated policy', 'one service'),
    scene: () => textCard('RoleBasedGroup, one service', [
      'Role: scheduling and rollout unit',
      'RoleInstance: pods, one lifecycle',
      'CoordinatedPolicy: maxSkew, progression',
      'dependencies: start roles in order',
    ], 'roles as one service'),
  },
  {
    short: 'The router', chapter: 'concept', title: 'The router and the revision',
    body: [
      `<p>Why "one unit" must reach the router. From llm-d's rollout guide: ${q('lsrSpan')} If the two run different versions, the transfer can fail, ${q('lsrBad')} Also: ${q('lsrDrain')}</p>`,
      `<p>The guide has three parts: the controller side, ${q('lsrRevision')} The router side, the rollout screener, which ${q('lsrScreener')} ${q('lsrAlpha')} and needs ${q('lsrVersion')}. And images must be pinned: ${q('lsrPin')}</p>`,
      `<p>How big is the mix-up without the screener? Our toy: ${TOY.prefill} prefill groups and ${TOY.decode} decode groups, a router that pairs any prefill group with any decode group at random, ${fmtInt(s.toy.runs)} requests per step, the roles replaced together one pair at a time. With ${s.midLock[0]} new groups of each role, ${pct(exactMixed(s.midLock[0], s.midLock[1]), 0)} of pairs mix revisions: with a of the P prefill groups and b of the D decode groups new, the share is ${FORMULA.mixed} (our toy; the simulation lands within ${points(s.simGap)} of it). The screener's rule removes the mixing by construction. The toy shows the size of the problem, not that any router does it.</p>`,
    ],
    callout: { kind: 'insight', text: 'The rollout controller and the router share one label. That label is the unit the router respects.' },
    changes: [['+', 'one revision per request']], metrics: chips('revision label', 'roles and router', 'no mixed pairs'),
    scene: () => barsCard('Pairs that mix revisions (toy)', LOCK.map(([a, b], i) => ({ label: `new ${a} of ${TOY.prefill}`, v: exactMixed(a, b) || 0.0001, text: pct(exactMixed(a, b), 1), color: exactMixed(a, b) > 0.4 ? COL.changed : exactMixed(a, b) > 0 ? COL.mixed : COL.hit })), 'one revision per request'),
  },
  {
    short: 'Together', chapter: 'concept', title: 'Roll the roles together, not one after the other',
    body: [
      `<p>Our toy again, now with two ways to update. <b>One role after the other</b>: all prefill groups first, then decode. <b>Together</b>: one prefill and one decode group per step, which is what DS means by ${q('dsLockstep')} and what RBG's ${CMD.maxSkew} limits.</p>`,
      `<p>Count the groups that still have a partner of the same revision (${FORMULA.matched}). One after the other, the fewest is ${fewer(SEQ)} (all prefill groups new, no decode group new), and the screener then meets ${dead(SEQ)} step with no revision that has both roles, so it has nowhere to send traffic. Together, the fewest is ${fewer(LOCK)} and no such step occurs. Without a screener, random pairs mix up to ${pct(worst(SEQ), 0)} of requests one after the other, and up to ${pct(worst(LOCK), 0)} together. This is a toy: it ignores surge and unavailable limits and the time a new group needs to become Ready.</p>`,
      `<p>That time is not small. The LWS proposal on scaling during a rollout starts: ${q('kepMinutes')} It makes scaling during a rollout opt-in, and says ${q('kepUp')} We did not check whether that proposal was merged.</p>`,
      `<p>Manual canaries are possible too: llm-d's guide says the automatic update has no pause: ${q('lsrCanary')}. To hold a canary you use one set per version.</p>`,
    ],
    callout: { kind: 'tip', text: 'Update roles together to keep matched groups; let the router read the revision to keep pairs honest. Two different jobs.' },
    changes: [['~', 'roles move in step']], metrics: chips('all roles', 'one step at a time', `${fewer(LOCK)} matched, always`),
    scene: () => tableCard('The update, two ways (toy)', [['', 14, 'start'], ['one by one', 290, 'end'], ['together', 406, 'end']], [
      ['worst mixed pairs', pct(worst(SEQ), 0), pct(worst(LOCK), 0)],
      ['fewest matched groups', String(fewer(SEQ)), String(fewer(LOCK))],
      ['steps with no route', String(dead(SEQ)), String(dead(LOCK))],
    ], 'roles move in step', 1),
  },
  {
    short: 'Scaling', chapter: 'concept', title: 'Who scales one role',
    body: [
      `<p>Scaling a role means changing its count without breaking the ratio to the other role. The tools split the job like this. (KEDA, KPA and the HPA are autoscalers that add or remove replicas based on a metric. Helm, used later, is a packaging tool that installs a set of Kubernetes objects in one step.)</p>`,
      li([
        `<b>LWS</b>: ${q('lwsScale')}.`,
        `<b>DisaggregatedSet</b>: ${q('dsExternal')}.`,
        `<b>RoleBasedGroup</b>: ${q('rbgScale')}`,
        `<b>llm-d</b>: "${show('llmdKeda')} ${show('llmdHpa')}"`,
        `<b>Dynamo</b>: its Planner is an ${q('dynPlanner')}`,
        `<b>AIBrix</b>: a PodAutoscaler points at a workload, and the target can be a Deployment or a StormService, ${q('abTarget')}.`,
      ]),
      `<p>One contradiction is inside AIBrix's own pages. The StormService page says ${q('abPooledNo')} while another note in the same file says ${q('abPooledSource')} We did not test which holds at that commit, so we say it is stated both ways.</p>`,
      `<p>A scale-up of one role moves the ratio. In the toy, decode alone goes from ${TOY.decode} to ${SCALE.decodeTo} groups: ${EXPR.ratio}, down from ${f2(s.ratio.before)} (our arithmetic). Something must watch it. Which signal triggers the scale is lesson 5.45.</p>`,
    ],
    callout: { kind: 'warn', text: 'Per-role scaling changes the ratio. AIBrix states role-level scaling both ways; we did not test which holds.' },
    changes: [['~', 'one role scales alone']], metrics: chips('one role', 'its own count', `ratio ${f2(s.ratio.after)}`),
    scene: () => barsCard('Prefill groups per decode group (toy)', [
      { label: 'before', v: s.ratio.before, text: f2(s.ratio.before), color: COL.hit },
      { label: 'decode grown', v: s.ratio.after, text: f2(s.ratio.after), color: COL.changed },
    ], 'the ratio moves'),
  },
  {
    short: 'Side by side', chapter: 'concept', title: 'The tools side by side: the unit they manage',
    body: [
      `<p>One list, from each project's own pages (our paraphrase; each line traces to sentences from those pages, checked word for word by our tests). No ranking: the sources give none.</p>`,
      li(TOOLS.map((t) => `<b>${t.name}</b>. Unit: ${t.unit}. Rolls out: ${t.roll}. (Read at commit ${pinOf(t)}.)`)),
      `<p>Dynamo's page makes the split small: ${q('dgdOne')} Its graph lists ${DGD.aggregated.length} services when aggregated (${DGD.aggregated.join(', ')}) and ${DGD.disaggregated.length} when split (${DGD.disaggregated.join(', ')}). KServe's README lists ${q('ksBackends')} and, for the standard install, says ${q('ksRaw')} (Knative is the other way).</p>`,
      `<p>vLLM's own pages tell you where its part ends: its Kubernetes docs cover Deployments, Helm and LWS, and its integration pages name KServe, Dynamo, AIBrix and llm-d and link out. Production-stack is the vLLM project's own stack. vLLM's docs say: ${q('psHelm')} Its router README lists: ${q('psDiscover')}. That makes the unit there a Helm release of replicas behind a router; we read no multi-role object for it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Three families: a group of pods (LWS), a set of roles (DS, RBG, StormService, graph), and a stack that composes them (llm-d, KServe).' },
    changes: [['+', 'one table, seven rows']], metrics: chips('varies by tool', 'varies by tool', 'a reading, not a test'),
    scene: () => tableCard('The unit each tool manages', [['tool', 14, 'start'], ['unit', 406, 'end']], TOOLS.map((t) => [t.name, t.short.unit]), 'one unit per tool'),
  },
  {
    short: 'Scale, route', chapter: 'concept', title: 'The tools side by side: who scales, who routes',
    body: [
      `<p>Same list, the other two columns.</p>`,
      li(TOOLS.map((t) => `<b>${t.name}</b>. Scaling: ${t.scale}. Routing: ${t.route}.`)),
      `<p>Two notes. llm-d does not invent a workload type: our reading of its architecture page is that it composes LWS and DS for the pods, the Gateway API's ${raw(CMD.pool)} for the router (${q('llmdPool')}), and KEDA for scaling. KServe's README lists ${q('ksBackends')}; we did not read how ${raw(CMD.llmisvc)} maps to LWS or DS.</p>`,
      `<p>Dynamo moves KV between pods too: ${q('dgdNvlink')}. Its page has a step for enabling that transfer. The details of KV connectors and leases are lesson 5.41's. Dynamo's planner and operator pages beyond those quoted here we did not read in full.</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask of each tool: who owns the count of each role, and how does the router learn who belongs together?' },
    changes: [['+', 'scaling owner and routing link']], metrics: chips('varies by tool', 'varies by tool', 'pages, not tests'),
    scene: () => tableCard('Who scales a role', [['tool', 14, 'start'], ['scaling', 406, 'end']], TOOLS.map((t) => [t.name, t.short.scale]), 'who owns the count'),
  },
  {
    short: 'Ask five', chapter: 'result', title: 'Five questions to ask before you choose',
    body: [
      li([
        'What is the unit: a pod, a group of pods, a slice of roles?',
        'What is the rollout rule: do all roles move together, and is the revision visible to the router?',
        'Who owns the count of each role, and may an outside autoscaler change one role alone?',
        'How does the router learn which pods belong together: a label, a pool, a service?',
        'Who restarts the group when one pod fails, and is that on by default?',
      ]),
      `<p>Then one more, about the project: its API version, what its own pages call alpha or on its way out, and the commit you read. For this lesson those commits are in the sources box, and every page above is the project's own description, not a test of ours.</p>`,
      `<p>What we did not do: run any controller, apply any manifest, measure a rollout or a failure, read the Dynamo and KServe operator reference pages, or settle the AIBrix contradiction. Where the tools' pages go further than this lesson: lesson 5.43 for routing, 5.44 for draining and health, 5.45 for scale and cold start, 5.41 for the KV transfer, 5.42 for wide expert parallelism. Next: many LoRA adapters on one GPU (lesson 5.46).</p>`,
    ],
    callout: { kind: 'tip', text: 'Same five questions for every tool: unit, rollout, scaling owner, routing link, restart.' },
    changes: [['+', 'five questions, no ranking']], metrics: chips('any tool', 'five questions', 'a fair comparison'),
    scene: () => textCard('Ask every tool', [
      'unit: pod, group or slice?',
      'rollout: roles together? revision shown?',
      'scaling: who owns each role count?',
      'routing: how are members found?',
      'restart: who restarts a failed group?',
    ], 'the same questions'),
  },
];

export const lesson = {
  id: 'platform', number: '5.45a', track: 'Track 5: Inference engineering', section: 'H. The fleet',
  title: 'The platform layer: one unit per replica group',
  summary: `How the Kubernetes tools around vLLM (LeaderWorkerSet, RoleBasedGroup, llm-d, Dynamo, AIBrix, KServe) treat a group of pods, or a set of prefill and decode roles, as one unit to create, restart, update, scale and route to.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.46 Many LoRA adapters on one GPU', nextHref: '#/5.46/1',
  metrics: [{ key: 'unit', label: 'Unit' }, { key: 'rule', label: 'Moves together' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why a group of pods needs more than a Deployment', step: 3 },
    { text: 'LWS, DisaggregatedSet and RoleBasedGroup', step: 5 },
    { text: 'Why the router must read the revision', step: 8 },
    { text: 'The tools side by side, and five questions', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./platform.py', import.meta.url), 'The sizes of the two models, the pod count of one slice, and the toy rollout of two roles (random pairs that mix revisions, matched groups). Change the number of groups or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/platform/math.js'),
  },
};
