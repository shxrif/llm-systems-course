// The start page: what the course is, one button to begin, and every track with its lessons.
import { TRACKS, trackName, lessonList } from './course.js';
import { REG } from './registry.js';
import { PROJECTS } from './builds.js';
import { esc } from './iso.js';
import { paint } from './player.js';

const FIRST = '0.0b'; // "What is a language model?". 0.0, on how the pages work, is the first line of track 0.
const SHOWN = '5.8';  // the lesson whose first picture stands beside the title

// What each track is about, in the order of TRACKS.
const ABOUT = [
  'Vectors, gradients, probability, number formats and tensors. Start here if your maths is rusty.',
  'What one training step does, how gradients flow, and what to try when a run goes wrong.',
  'Tokens, attention, positions and mixture of experts, the text a model learns from, and a tiny GPT you train yourself.',
  'What fits in its memory, what limits its speed, and how to read a datasheet and a profiler trace.',
  'How GPUs pass numbers to each other, and the ways to split one model across them.',
  'How one model answers many people at once: the KV cache, batching, speculative decoding, smaller numbers, routing and cost.',
  'Splitting a training run over many GPUs, up to the real layout of Llama 3 405B.',
  'Forecasting a big run from small ones, what it will cost, and how to check a claim in a paper.',
  'From a base model to an assistant: fine-tuning, LoRA, reward models, PPO, DPO and GRPO.',
  'Looking inside a model: probes, sparse autoencoders, patching and circuits.',
  'Retrieval, agents, testing, monitoring and security for a system people use.',
  'Images, audio and diffusion, and what it takes to serve them.',
];

// What a reader can do after each track, in the same order.
const AFTER = [
  'read the maths in the other tracks, and check a result with a few lines of Python',
  'follow one training step by hand, and say what a loss curve is telling you',
  'count a model\'s parameters and the memory its cache needs, and train a small GPT yourself',
  'say whether a model fits on a GPU, and whether memory or maths sets its speed',
  'work out what each GPU has to send, and how long the sending takes',
  'size a server for a model, find out why it is slow, and work out what a token costs',
  'choose how to split a training run, and find out why it hangs or slows down',
  'forecast what a run will reach and what it will cost, and check the claim in a paper',
  'fine-tune a model, train it on preferences, and tell whether it really got better',
  'test a claim about what one part of a model does, and say how sure you are',
  'build an app with retrieval or an agent, test it, and watch it once people use it',
  'say what changes when a model reads images or sound, and what serving it costs',
];

// The shortest way to track 5, and what its part on several GPUs needs first.
const SERVE_FIRST = ['0.1', '0.2', '0.5', '0.7', '0.10', '2.2', '2.4', '2.5', '2.6', '2.9', '2.13', '3.1', '3.2', '3.5', '3.6'];
const SERVE_LATER = ['4.1', '4.2', '4.3', '4.5'];
const TRAIN = ['0', '1', '2', '3', '4', '6', '7', '8'];

const inTrack = (t) => t.sections.flatMap((s) => s.lessons.map(([n]) => n)).filter((n) => REG[n]);
const hours = (list) => Math.round(list.reduce((a, n) => a + REG[n].min, 0) / 60);
const links = (list) => list.map((n) => `<a href="./#/${n}/1" title="${esc(REG[n].title)}">${n}</a>`).join(', ').replace(/, ([^,]*)$/, ' and $1');

function ways(built) {
  const serve = TRACKS.find((t) => trackName(t)[0] === '5'), train = TRACKS.filter((t) => TRAIN.includes(trackName(t)[0])).flatMap(inTrack);
  return `<section class="ways">
    <h2>Where to start</h2>
    <div class="way"><h3>You are new to this</h3><p>Start with <a href="./#/${FIRST}/1">${esc(REG[FIRST].title)}</a> and go in order. One or two lessons a day is a good pace. Reading all ${built.length} takes about ${hours(built)} hours.</p></div>
    <div class="way"><h3>You want to serve models</h3><p>Serving means running a model for other people. Read these ${SERVE_FIRST.length} first, about ${hours(SERVE_FIRST)} hours: ${links(SERVE_FIRST)}. Then take track 5, about ${hours(inTrack(serve))} hours. Before its part on several GPUs, read ${links(SERVE_LATER)}.</p></div>
    <div class="way"><h3>You want to train models</h3><p>Take tracks 0 to 4, then 6, 7 and 8: about ${hours(train)} hours. Track 7 tells you what a run will cost before you pay for it.</p></div>
    <p class="ways-note">There is no GPU behind this site. You work things out with small numbers and short programs, and lessons <a href="./#/5.18/1">5.18</a> and <a href="./#/5.37/1">5.37</a> have you run a real model on your own computer. Practice on a real cluster is still up to you.</p>
  </section>`;
}

// Where this reader stopped last time (saved by js/player.js), if that lesson exists.
function stoppedAt() {
  try {
    const [n, step] = (localStorage.getItem('fc:last') || '').split('/');
    return REG[n] ? { n, step } : null;
  } catch (e) { return null; }
}

export async function mountStart(el) {
  const built = Object.keys(REG), last = stoppedAt();
  const first = `<a class="btn${last ? '' : ' primary'}" href="./#/${FIRST}/1">Start with the first lesson</a>`;
  el.innerHTML = `
    <section class="intro">
      <div class="intro-words">
        <h1>How language models are trained and run</h1>
        <p>${built.length} short lessons, from a dot product to a fleet of GPUs. Each step is one picture and a short explanation, with the numbers worked out. You need a browser and nothing else.</p>
        <div class="intro-go">${last ? `<a class="btn primary" href="./#/${last.n}/${last.step}">Carry on with ${esc(last.n)} ${esc(REG[last.n].title)}</a>` : ''}${first}</div>
        <p class="intro-small">The first lesson builds a language model in ten lines of Python.</p>
      </div>
      <a class="intro-pic" href="./#/${SHOWN}/1">
        <svg class="stage" id="start-pic" viewBox="0 0 900 560" role="img" aria-label="A GPU's memory drawn as a tower of blocks"></svg>
        <span>From lesson ${SHOWN}: every chat reserves room in the GPU's memory for its longest answer, and most of that room stays empty.</span>
      </a>
    </section>
    ${ways(built)}
    <section class="tracks">
      <h2>The ${TRACKS.length} tracks</h2>
      <p>Open a track to see what you can do after it, and its lessons. Every lesson ends with Python you can run, copy or open in Colab, a few questions, and the source of each number.</p>
      ${TRACKS.map((t, i) => {
        const [num, name] = trackName(t), n = t.sections.reduce((a, s) => a + s.lessons.length, 0);
        return `<details class="track"><summary><span class="n">${num}</span><span class="t-words"><b>${esc(name)}</b><span>${ABOUT[i]}</span></span><span class="t-count">${n} lessons</span></summary><p class="t-after">After it you can ${AFTER[i]}.</p>${lessonList(t, built)}</details>`;
      }).join('')}
    </section>
    <footer class="foot"><a href="builds.html">Build it yourself: ${Object.keys(PROJECTS).length} models rebuilt from scratch by Yuvraj Singh</a><a href="guide.html">The best sources for inference engineering</a><a href="words.html">Every word explained</a><a href="llms.txt">Every lesson as plain text</a><a href="https://github.com/shxrif/llm-systems-course">Code on GitHub</a></footer>`;
  el.hidden = false;
  const { lesson } = await import(`../lessons/${REG[SHOWN].dir}/lesson.js`);
  const draw = () => paint(document.getElementById('start-pic'), lesson.steps[0].scene, { withDefs: true, ratio: 'box' });
  draw();
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(draw, 200); });
}
