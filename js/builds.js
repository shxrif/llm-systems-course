// Yuvraj Singh's from-scratch rebuilds (SmolHub), and which lessons they belong to.
import { esc } from './iso.js';

export const SMOLHUB = 'https://smolhub.com/smolhub/';

const CODE_BASE = 'https://github.com/YuvrajSingh-mist/Paper-Replications-and-Experiments/tree/master/Replications/';

export const CATEGORIES = [
  'Language Models',
  'Fine-tuning',
  'Training Methods',
  'Vision-Language',
  'Audio/Speech',
  'Generative Models',
  'Computer Vision',
  'Sequential Models',
  'Attention',
];

export const PROJECTS = {
  attention: {
    name: 'Attention Mechanisms',
    category: 'Attention',
    page: 'https://smolhub.com/models/01-attention-mechanisms/',
    code: `${CODE_BASE}Attention%20Mechanisms`,
    line: 'From-scratch implementations of Bahdanau and Luong attention in PyTorch.',
  },
  bert: {
    name: 'BERT',
    category: 'Language Models',
    page: 'https://smolhub.com/models/02-bert/',
    code: `${CODE_BASE}BERT`,
    line: 'Bidirectional encoder pre-trained with masked language modelling on the Cornell Movie Dialogs corpus.',
  },
  cgans: {
    name: 'CGANs',
    category: 'Generative Models',
    page: 'https://smolhub.com/models/03-cgans/',
    code: `${CODE_BASE}CGANs`,
    line: 'Conditional GAN on MNIST — class-conditioned 64×64 digit generation. 30 epochs, BCE loss, TensorBoard logging.',
  },
  clap: {
    name: 'CLAP',
    category: 'Audio/Speech',
    page: 'https://smolhub.com/models/04-clap/',
    code: `${CODE_BASE}CLAP`,
    line: 'Contrastive Language-Audio Pretraining from scratch on GigaSpeech. 768D text / 2048D audio → 1024D shared space.',
  },
  clip: {
    name: 'CLIP',
    category: 'Vision-Language',
    page: 'https://smolhub.com/models/05-clip/',
    code: `${CODE_BASE}CLiP`,
    line: 'Contrastive vision-language model trained on Flickr8K. Train loss 1.3 / val loss 2.2 in 30 epochs on T4.',
  },
  cyclegans: {
    name: 'CycleGANs',
    category: 'Generative Models',
    page: 'https://smolhub.com/models/06-cyclegans/',
    code: `${CODE_BASE}CycleGANs`,
    line: 'Cycle-consistent unpaired image translation on Cityscapes — two generators, two discriminators, cycle + identity losses.',
  },
  dcgans: {
    name: 'DCGANs',
    category: 'Generative Models',
    page: 'https://smolhub.com/models/07-dcgans/',
    code: `${CODE_BASE}DCGANs`,
    line: 'Deep Convolutional GAN trained on CelebA and CIFAR-10. ~7,800 steps (CelebA) and ~11,700 steps (CIFAR-10).',
  },
  ddp: {
    name: 'DDP',
    category: 'Training Methods',
    page: 'https://smolhub.com/models/08-ddp/',
    code: `${CODE_BASE}DDP`,
    line: 'Llama trained with PyTorch DistributedDataParallel (torchrun). Val loss 1.1 in 8,000 iterations on TinyShakespeare.',
  },
  dpo: {
    name: 'DPO',
    category: 'Fine-tuning',
    page: 'https://smolhub.com/models/09-dpo/',
    code: `${CODE_BASE}DPO`,
    line: 'Direct Preference Optimization applied to Qwen0.5B-Instruct on UltraFeedback. Train loss 0.67 in 3,000 iterations.',
  },
  deepseekv3: {
    name: 'DeepSeek-V3',
    category: 'Language Models',
    page: 'https://smolhub.com/models/10-deepseekv3/',
    code: `${CODE_BASE}DeepSeekV3`,
    line: '16×4 MoE with Multi-head Latent Attention and auxiliary-free load balancing, trained on TinyStories on Kaggle P100.',
  },
  difftransformer: {
    name: 'Differential Transformer',
    category: 'Language Models',
    page: 'https://smolhub.com/models/11-differential-transformer/',
    code: `${CODE_BASE}Differential%20Transformer`,
    line: 'Differential attention replicated from scratch — two attention maps subtracted to cancel noise. Trained on TinyShakespeare on A100.',
  },
  encdec: {
    name: 'Encoder-Decoder',
    category: 'Sequential Models',
    page: 'https://smolhub.com/models/12-encoder-decoder/',
    code: `${CODE_BASE}Encoder-Decoder`,
    line: 'LSTM-based Seq2Seq encoder-decoder for German→English translation. Train/val loss ~1.38 in 10 epochs.',
  },
  gpt: {
    name: 'GPT',
    category: 'Language Models',
    page: 'https://smolhub.com/models/14-gpt/',
    code: `${CODE_BASE}GPT`,
    line: 'Decoder-only transformer trained on TinyShakespeare, replicating the original OpenAI GPT architecture from scratch.',
  },
  gru: {
    name: 'GRU',
    category: 'Sequential Models',
    page: 'https://smolhub.com/models/15-gru/',
    code: `${CODE_BASE}GRU`,
    line: 'GRU from scratch. 16 hidden units, 50 epochs. Train loss 0.51 / val loss 0.48.',
  },
  gemma: {
    name: 'Gemma',
    category: 'Language Models',
    page: 'https://smolhub.com/models/16-gemma/',
    code: `${CODE_BASE}Gemma`,
    line: 'Google’s Gemma architecture replicated from scratch — multi-query attention and GeGLU activations on TinyShakespeare.',
  },
  gemma3: {
    name: 'Gemma 3',
    category: 'Language Models',
    page: 'https://smolhub.com/models/17-gemma3/',
    code: `${CODE_BASE}Gemma3`,
    line: '90M-parameter Gemma 3 with local sliding-window attention (128-token blocks). Val loss 1.77 in 25k steps on TinyStories.',
  },
  kimik2: {
    name: 'Kimi-K2',
    category: 'Language Models',
    page: 'https://smolhub.com/models/18-kimi-k2/',
    code: `${CODE_BASE}Kimi-K2`,
    line: 'DeepSeekV3-inspired MoE with latent attention trained with Muon optimizer. Pre-trained weights on HuggingFace.',
  },
  llama: {
    name: 'Llama',
    category: 'Language Models',
    page: 'https://smolhub.com/models/19-llama/',
    code: `${CODE_BASE}Llama`,
    line: 'Decoder-only Llama replicated from scratch with RoPE, SwiGLU, RMSNorm and GQA.',
  },
  llama4: {
    name: 'Llama 4',
    category: 'Language Models',
    page: 'https://smolhub.com/models/20-llama4/',
    code: `${CODE_BASE}Llama4`,
    line: '1.2B-parameter MoE (32×12M experts, top-1 routing) trained on TinyStories. Val loss 1.70 in 20k steps on Kaggle P100.',
  },
  llava: {
    name: 'LLaVA',
    category: 'Vision-Language',
    page: 'https://smolhub.com/models/21-llava/',
    code: `${CODE_BASE}Llava`,
    line: 'Visual instruction tuning replicated from scratch on Flickr8K. Train loss 0.23 / val loss 0.22 in 5 epochs on T4.',
  },
  lora: {
    name: 'LoRA',
    category: 'Fine-tuning',
    page: 'https://smolhub.com/models/22-lora/',
    code: `${CODE_BASE}LoRA`,
    line: 'Low-rank adaptation implemented from scratch in PyTorch. Train/val loss ~3.5 in 1,000 steps on A100.',
  },
  mixtral: {
    name: 'Mixtral',
    category: 'Language Models',
    page: 'https://smolhub.com/models/23-mixtral/',
    code: `${CODE_BASE}Mixtral`,
    line: 'Sparse MoE transformer replicated from scratch on TinyShakespeare. Train loss 2.04 / val loss 2.09 in 1,000 steps on T4.',
  },
  moonshine: {
    name: 'Moonshine',
    category: 'Audio/Speech',
    page: 'https://smolhub.com/models/24-moonshine/',
    code: `${CODE_BASE}Moonshine`,
    line: 'Compact transformer ASR (288-dim, 6 heads) trained on GigaSpeech for 1,500 steps. Notes on overfitting at ~25 hours.',
  },
  orpo: {
    name: 'ORPO',
    category: 'Fine-tuning',
    page: 'https://smolhub.com/models/25-orpo/',
    code: `${CODE_BASE}ORPO`,
    line: 'Odds Ratio Preference Optimization on OPT-330M. Reference-free alignment reaching train loss 1.70 in 3,000 iterations.',
  },
  paligemma: {
    name: 'PaliGemma',
    category: 'Vision-Language',
    page: 'https://smolhub.com/models/26-paligemma/',
    code: `${CODE_BASE}PaliGemma`,
    line: 'Google’s PaliGemma VLM (SigLIP + Gemma) replicated from scratch on Flickr8K.',
  },
  pix2pix: {
    name: 'Pix2Pix',
    category: 'Generative Models',
    page: 'https://smolhub.com/models/27-pix2pix/',
    code: `${CODE_BASE}Pix2Pix`,
    line: 'Conditional GAN for paired image-to-image translation (aerial→map) replicated from scratch. PatchGAN discriminator.',
  },
  rnns: {
    name: 'RNNs',
    category: 'Sequential Models',
    page: 'https://smolhub.com/models/28-rnns/',
    code: `${CODE_BASE}RNNs`,
    line: 'Vanilla RNN from scratch. 16 neurons, 50 epochs. Train loss 0.51 / val loss 0.50.',
  },
  seq2seq: {
    name: 'Seq2Seq',
    category: 'Sequential Models',
    page: 'https://smolhub.com/models/29-seq2seq/',
    code: `${CODE_BASE}Seq2Seq`,
    line: 'GRU-based Seq2Seq with both Bahdanau and Luong attention from scratch. 128 hidden units, 50 epochs.',
  },
  siglip: {
    name: 'SigLIP',
    category: 'Vision-Language',
    page: 'https://smolhub.com/models/30-siglip/',
    code: `${CODE_BASE}SigLip`,
    line: 'Sigmoid-loss vision-language pretraining replicated from scratch on Flickr8K — avoids global softmax normalisation.',
  },
  simplepo: {
    name: 'SimplePO',
    category: 'Fine-tuning',
    page: 'https://smolhub.com/models/31-simplepo/',
    code: `${CODE_BASE}SimplePO`,
    line: 'Reference-free preference optimization (SimplePO) on OPT-330M. Batch size 128, lr=2e-5, beta=2 on UltraFeedback.',
  },
  tts: {
    name: 'TTS',
    category: 'Audio/Speech',
    page: 'https://smolhub.com/models/32-tts/',
    code: `${CODE_BASE}TTS`,
    line: 'Tacotron-style transformer TTS from scratch — 512-dim phoneme encoder, mel spectrogram decoder, 16kHz on GigaSpeech.',
  },
  transformer: {
    name: 'Transformer',
    category: 'Language Models',
    page: 'https://smolhub.com/models/33-transformer/',
    code: `${CODE_BASE}Transformer`,
    line: 'Encoder-decoder transformer for English→Hindi translation on Samanantar (~25M params). Published on HuggingFace.',
  },
  vae: {
    name: 'VAE',
    category: 'Generative Models',
    page: 'https://smolhub.com/models/34-vae/',
    code: `${CODE_BASE}VAE`,
    line: 'VAE on CelebA (128×128). 4-layer conv encoder, 32D latent, ConvTranspose decoder. Reconstruction + KL loss over 200 epochs.',
  },
  vit: {
    name: 'ViT',
    category: 'Computer Vision',
    page: 'https://smolhub.com/models/35-vit/',
    code: `${CODE_BASE}ViT`,
    line: 'ViT-B/16 from scratch on a 3-class Food-101 subset. Train loss 1.20 / test loss 1.52.',
  },
  wgans: {
    name: 'WGANs',
    category: 'Generative Models',
    page: 'https://smolhub.com/models/36-wgans/',
    code: `${CODE_BASE}WGANs`,
    line: 'Wasserstein GAN and WGAN-GP implemented from scratch on MNIST — gradient penalty for stable training.',
  },
  whisper: {
    name: 'Whisper',
    category: 'Audio/Speech',
    page: 'https://smolhub.com/models/37-whisper/',
    code: `${CODE_BASE}Whisper`,
    line: 'Whisper ASR from scratch — CNN on 80-channel mel spectrograms + 6-layer transformer decoder. Trained on GigaSpeech.',
  },
  lstm: {
    name: 'LSTM',
    category: 'Sequential Models',
    page: 'https://smolhub.com/models/38-lstm/',
    code: `${CODE_BASE}lstm`,
    line: 'LSTM from scratch (~128K params). 128 hidden units, 50 epochs. Train loss 0.49 / val loss 0.48.',
  },
};

export const BY_LESSON = {
  '1.7': ['kimik2'],
  '2.4': ['attention', 'transformer'],
  '2.5': ['transformer', 'gpt'],
  '2.8': ['gpt', 'llama'],
  '2.10': ['llama'],
  '2.13': ['gemma', 'llama', 'deepseekv3'],
  '2.14': ['gemma3', 'difftransformer'],
  '2.15': ['mixtral'],
  '2.16': ['deepseekv3'],
  '2.17': ['deepseekv3', 'llama4', 'kimik2'],
  '6.2': ['ddp'],
  '6.4': ['ddp'],
  '8.7': ['lora'],
  '8.17': ['dpo'],
  '8.18': ['orpo', 'simplepo'],
  '8.27': ['dpo'],
  '11.1': ['vit', 'clip', 'siglip'],
  '11.2': ['vae'],
  '11.3': ['whisper', 'moonshine', 'clap', 'tts'],
  '11.4': ['llava', 'paligemma'],
};

// One project as a line: its page, what it is, and its code.
export const buildLine = (p) => `<a href="${esc(p.page)}" target="_blank" rel="noopener">${esc(p.name)}</a>: ${esc(p.line)} <a href="${esc(p.code)}" target="_blank" rel="noopener">code</a>`;

// The "Build it yourself" box under a lesson; it stays empty (and so hidden) for lessons without a rebuild.
export function buildsBox(el, number) {
  const ids = BY_LESSON[number];
  if (!ids) return;
  el.innerHTML = `<p class="lead">Rebuilt from scratch and trained by Yuvraj Singh (<a href="${esc(SMOLHUB)}" target="_blank" rel="noopener">SmolHub</a>). Read his code after this lesson.</p>` +
    `<ul class="links">${ids.map((id) => `<li>${buildLine(PROJECTS[id])}</li>`).join('')}</ul>`;
}
