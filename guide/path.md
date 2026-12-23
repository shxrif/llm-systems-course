## What seven university courses assign

The seven course lists: [UCSD CSE 234](https://hao-ai-lab.github.io/cse234-w25/) (Hao Zhang, W25), [CMU 11-868](https://llmsystem.github.io/llmsystem2025spring/docs/Syllabus) (Lei Li), [CMU 15-779](https://www.cs.cmu.edu/~zhihaoj2/15-779/schedule.html) (Zhihao Jia, F25), [Stanford CS336 lecture 10](https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_10.py) (Percy Liang), [UCSD CSE 291A](https://cseweb.ucsd.edu/~yiying/cse291a-fall26/reading/) (F26) (read 25 Nov; did not load on 26 Nov), [UIUC CS598HSA](https://courses.grainger.illinois.edu/CS598HSA/fa2026/reading-list/) (F26), [Tuebingen seminar](https://jonasgeiping.github.io//teaching/llm-inference-seminar) (Jonas Geiping, S26).

| # | Resource | Who recommends it | What exactly to read |
|---|---|---|---|
| 1 | [PagedAttention, arXiv 2309.06180](https://arxiv.org/abs/2309.06180) | All 7 course lists; required at CSE 234, CMU 15-779, CSE 291A; anchor at UIUC | Abstract; KV fragmentation, block table, copy-on-write sharing, scheduler. Then CS336 `paged_attention()` |
| 2 | [Leviathan et al., speculative decoding, 2211.17192](https://arxiv.org/abs/2211.17192) | All 7 course lists; required at CMU 15-779 | Algorithm, the distribution-preserving proof, acceptance-rate analysis |
| 3 | [FlashAttention, 2205.14135](https://arxiv.org/abs/2205.14135) | 6 of 7 (Tuebingen lists FA3/FA4); required at CSE 234, CMU 15-779 | IO-complexity argument and tiling; for inference add FA3 (2407.08608) and FlashInfer (2501.01005) |
| 4 | [SGLang paper, 2312.07104](https://arxiv.org/abs/2312.07104) | 5 of 7; required at CMU 15-779 | RadixAttention and the compressed FSM for structured output |
| 5 | [Orca, OSDI 2022](https://www.usenix.org/system/files/osdi22-yu.pdf) | 5 of 7 (CSE 234, CMU 11-868, CS336, CSE 291A (required), Tuebingen) | Iteration-level scheduling, selective batching |
| 6 | [DistServe, 2401.09670](https://arxiv.org/abs/2401.09670) | 5 of 7; Mooncake 4; Splitwise 2. DistServe vote at CSE 234 is not independent (Hao Zhang co-wrote it) | TTFT/TPOT goodput and placement; then Splitwise 2311.18677, Mooncake 2407.00079 |
| 7 | [Triton paper (MAPL 2019)](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf) | 4 of 7; required at CSE 234, CMU 15-779 | Tile-based model; then write softmax and matmul in Triton |
| 8 | [EAGLE 2401.15077 and Medusa 2401.10774](https://arxiv.org/abs/2401.15077) | EAGLE 4 of 7; Medusa 3 | After Leviathan; EAGLE-3 is 2503.01840 |
| 9 | [Sarathi-Serve, 2403.02310](https://arxiv.org/abs/2403.02310) | CSE 291A, UIUC (anchor), Tuebingen | Chunked prefills, stall-free scheduling |
| 10 | [Mini-SGLang](https://github.com/sgl-project/mini-sglang) | SGLang maintainers ([contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide.md)), [Jonas Geiping](https://jonasgeiping.github.io//teaching/llm-inference-seminar) (topics 2 and 11), [AER Labs list](https://github.com/aerlabsAI/ai-inference-resources/blob/master/README.md) | `docs/structures.md`, then `python/minisgl`; run the overlap ablation |
| 11 | [CacheGen, CacheBlend, LMCache](https://arxiv.org/abs/2310.07240) | 3 of 7 (CMU 11-868, UIUC, Tuebingen) | 2310.07240, 2405.16444, 2510.09665 |
| 12 | [Hazy "Look Ma, No Bubbles!"](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) and megakernel | CMU 15-779 (required), CSE 291A | Sections "Separate Kernels Kill the Vibe", "How to Megakernel" |
| 13 | [Scaling Book: Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) | CS336 L10, CSE 291A | Do worked problems 1-3 |
| 14 | [AWQ and LLM.int8()](https://arxiv.org/abs/2306.00978) | AWQ: CSE 234, CS336; LLM.int8: CMU 11-868 F26, CS336 | 2306.00978, 2208.07339, then MARLIN 2408.11743 |
| 15 | [Programming Massively Parallel Processors, 4th ed.](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/) | CMU 11-868 (ch 2-6) and two HN threads | Ch 2-6 first |
| 16 | [Databricks best practices (MBU)](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) | Databricks/MosaicML authors; extra reading at CSE 291A | MBU section; compute your own |
| 17 | vLLM profiling and SGLang profiling docs | vLLM maintainers; SGLang maintainers (both docs say what to run); NVIDIA TensorRT-LLM has the same idea | [vLLM profiling](https://docs.vllm.ai/en/latest/contributing/profiling/), [SGLang benchmark and profiling](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling.md), [TensorRT-LLM perf analysis](https://nvidia.github.io/TensorRT-LLM/developer-guide/perf-analysis.html) |

What the 10 job posts ask for ([hand count](https://jobs.ashbyhq.com/baseten/7cb19a05-8e5b-44cf-b3e7-19949e2eff04)): GPU profiling or roofline 5 of 10; quantization 4; speculative decoding 3; vLLM/SGLang/TensorRT-LLM 3; disaggregation 2; Python 6; Rust 5; C++ 4. Small sample, serving-company bias.

## A path in five stages

Five stages. Each stage has Read, Build and Check. A GPU is not needed for stages 1 and 2 (use [tiny-llm](https://skyzh.github.io/tiny-llm/) on a Mac) or for the first part of stage 3 (use [popcorn-cli](https://github.com/gpu-mode/popcorn-cli)). Stage 2 onward is faster with an NVIDIA GPU.

### Stage 1. Arithmetic and GPU basics

**Read**
- [Horace He, Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html): the three regimes (compute, bandwidth, overhead).
- [Scaling Book: All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/): Basics, Tricks for Throughput/Latency; worked problems 1-3.
- [CS336 lecture 10](https://cs336.stanford.edu/lectures/?trace=lecture_10): `arithmetic_intensity_of_inference`, `throughput_and_latency`, `reduce_kv_cache_size`.
- [Databricks (MosaicML): LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices): the MBU section and Table 1.
- Papers: [PagedAttention](https://arxiv.org/abs/2309.06180), [Orca](https://www.usenix.org/system/files/osdi22-yu.pdf), [Leviathan](https://arxiv.org/abs/2211.17192).

**Build**
1. Compute MBU for a decode step by hand. Use the Databricks example: 7B model, 16-bit, TPOT 14 ms, GPU with 2 TB/s. Expected: 14 GB moved in 14 ms = 1 TB/s = 50% MBU. Then redo it for your own model and GPU numbers.
2. Run Horace He's two tests on any PyTorch step: achieved FLOPS as a percent of peak, and doubling the data size. Expected: if runtime does not double, the step is overhead-bound.
3. Copy CS336 `lecture_10.py` and change the model and batch (the lecture uses Llama 2 13B on an H100, batch 1, 64, 256). Expected: batch 1 is memory-limited; the lecture says compute-limited only above B = 295 on its H100.

**Check**
- You can state, with numbers, why decode is memory-bound and prefill is compute-bound (Geiping's seminar page says the same).
- You can compute KV bytes per token and the largest batch that fits for one model on one GPU (Scaling Book problems 1-3).

### Stage 2. One engine, end to end

Pick one engine and stay with it until you can trace a request. Small engines first.

**Read**
- [Mini-SGLang: a 5,000-line SGLang you can read in a day](https://github.com/sgl-project/mini-sglang): `docs/structures.md`, then `python/minisgl`.
- [Ubicloud, Life of an inference request (vLLM V1)](https://www.ubicloud.com/blog/life-of-an-inference-request-vllm-v1) (page states 10 min) and [Inside vLLM](https://www.aleksagordic.com/blog/vllm).
- [vLLM engine core map](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py), [scheduler map](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py), [KV cache map](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_manager.py) (section 3).
- [SGLang Code Walk-through](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/tree/main/sglang/code-walk-through) for the request path (v0.4.0 commit), then [the v0.5.23 scheduler map](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py).
- [Sarathi-Serve (Agrawal et al., OSDI 2024): chunked prefill](https://arxiv.org/abs/2403.02310) for chunked prefill.

**Build** (pick one)
1. On a Linux NVIDIA box: run `python -m minisgl --model Qwen/Qwen3-0.6B`, then run `benchmark/offline/bench.py` twice, once normally and once with `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`. Expected: a measurable throughput difference you can attribute to overlap scheduling. LMSYS reported 1.1x for the zero-overhead scheduler on its own setup; yours will differ.
2. On a Mac: do [tiny-llm](https://skyzh.github.io/tiny-llm/) week 1, then week 3 (continuous batching, chunked prefill, paged KV cache). Expected: `pdm run test-refsol -- -- -k week_1` passes, and the week 3 tests pass against the reference.
3. Read [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) (about 1,200 lines per its README), run `example.py` and `bench.py`.

**Check**
- Draw the vLLM process layout (API process, engine core, one worker per GPU) and mark where a request waits.
- Explain why vLLM's scheduler comment says there is no prefill phase or decode phase.
- Explain a prefix-cache hit: hash chain, lookup, refcount, free-list order, eviction.

### Stage 3. Kernels

**Read**
- [GPU MODE lecture 1 and 8 code](https://github.com/gpu-mode/lectures/tree/main/lecture_008); [Programming Massively Parallel Processors, 4th edition](https://learning.oreilly.com/library/view/programming-massively-parallel/9780323984638/) ch 2-6.
- [Simon Boehm, CUDA matmul worklog](https://siboehm.com/articles/22/CUDA-MMM): kernels 1-6, 9, 10.
- [Modal, reverse-engineering FlashAttention 4](https://modal.com/blog/reverse-engineer-flash-attention-4) and [the FlashAttention paper](https://arxiv.org/abs/2205.14135).
- [Triton paper](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf); [Hazy megakernel post](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles).
- [HN: staged CUDA learning](https://news.ycombinator.com/item?id=44216123) (korbip's workflow: harness first).

**Build**
1. No GPU: [GPU MODE: submit to the kernel leaderboard with popcorn-cli (start with pmpp_v2)](https://github.com/gpu-mode/popcorn-cli). Submit the `grayscale_py` example to `grayscale_v2` on an A100. Expected: a correct submission and a rank on the leaderboard (the problem set stays open).
2. With a CUDA GPU: run the `lecture_008` files with `nvcc` and `ncu`; compare Nsight Compute numbers before and after each fix (coalescing, coarsening, divergence, occupancy, privatization, tiling).
3. Reproduce Boehm's worklog against cuBLAS. His claim: naive to 94% of cuBLAS on an A6000 in float32; your GPU will give different percentages.
4. Optional: [KernelBench](https://github.com/ScalingIntelligence/KernelBench) level 2 problem 40 to see what a fusion problem looks like.

**Check**
- For one kernel you wrote, name its limit (bandwidth, compute, occupancy) with an `ncu` number.
- Read the vLLM [attention backend map](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backend.py) and say what metadata the builder makes from a scheduler batch.

### Stage 4. Scale-out: parallelism, MoE, disaggregation

**Read**
- [Meta, TP, CP and EP in production](https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/); [Snowflake Shift Parallelism](https://arxiv.org/abs/2507.11830).
- [DeepSeek V3/R1 inference system overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) and [Perplexity MoE communication](https://www.perplexity.ai/hub/blog/efficient-and-portable-mixture-of-experts-communication).
- [DistServe, Splitwise, Mooncake](https://arxiv.org/abs/2401.09670) and [Mooncake docs](https://kvcache-ai.github.io/Mooncake/design/architecture.html); [Alibaba HiCache](https://www.alibabacloud.com/blog/alibaba-cloud-tair-partners-with-sglang-to-build-hicache-constructing-a-new-cache-paradigm-for-agentic-inference_602767).
- [SGLang PD disaggregation map](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/disaggregation/prefill.py) and [vLLM KV connectors map](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py).
- [Kimi-K2 deployment guide](https://github.com/MoonshotAI/Kimi-K2/blob/main/docs/deploy_guidance.md) for real flags.

**Build**
1. Paper exercise from Meta's numbers: for one model, list where TP allreduce, CP and EP all-to-all fall in a step, and compare with Meta's figures (allreduce up to 30% of latency, all-to-all 10-30%; Meta's own numbers).
2. Read SGLang `disaggregation/base/conn.py` and `fake/conn.py`. Expected: you can write the request states (bootstrap, preallocate, transfer, decode) and match each to a class in `prefill.py` and `decode.py`.
3. With 16 H200 or H20 GPUs (rent): follow the Kimi-K2 SGLang DP+EP section. Expected: the server starts and answers a request; note which flags set DP attention and DeepEP.

**Check**
- You can say why DeepSeek ran prefill at EP32 and decode at EP144, and what its dual-batch overlap hides.
- You can argue when not to disaggregate. vLLM's own doc says disaggregated prefill does not improve throughput.

### Stage 5. Production: profiling, benchmarking, tuning

**Read**
- [SGLang benchmark and profiling](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling.md), [vLLM profiling](https://docs.vllm.ai/en/latest/contributing/profiling/), [TensorRT-LLM docs: Performance Analysis (NVTX markers, Nsight Systems, iteration ranges)](https://nvidia.github.io/TensorRT-LLM/developer-guide/perf-analysis.html), [PyTorch Profiler recipe (Shivam Raikundalia)](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html), [NVIDIA Nsight Systems User Guide (CLI: profile, stats, capture ranges)](https://docs.nvidia.com/nsight-systems/UserGuide/index.html).
- [Modal: how to benchmark an engine](https://modal.com/llm-almanac/how-to-benchmark); [TensorRT-LLM tuning guide](https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/index.html).
- [Baseten: why be skeptical about benchmarks](https://www.baseten.co/blog/how-we-made-the-fastest-gpt-oss-on-nvidia-gpus-60-percent-faster/); [Modal speculative-decoding roofline](https://modal.com/llm-almanac/spec-dec-roofline).
- [llama.cpp CONTRIBUTING](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md) for the quality-and-speed evidence bar.

**Build**
1. Start an SGLang server and run `python3 -m sglang.benchmark.serving --backend sglang --max-concurrency 16 --num-prompts 80 --random-input-len 256 --random-output-len 32 --dataset-name random`. Expected: TTFT, TPOT and ITL numbers. Keep num-prompts at least 5 times max-concurrency for steady state (the doc's rule).
2. Capture a trace: set `SGLANG_TORCH_PROFILER_DIR`, rerun with `--profile`, open it in Perfetto. Repeat in vLLM with `--profiler-config` and `nsys`. Expected: you can name the top kernels (vLLM's doc sample table puts GEMMs first) and spot idle gaps between kernels.
3. Write a benchmark plan using the Modal page: model and quantization, input/output tokens, engine, latency target; bound single-replica throughput; sweep request rate. Expected: a table of latency vs request rate, not one tokens/s number.
4. Use the Modal roofline tool to predict a speculative-decoding gain, then measure it. The page says it tends to underestimate when overhead dominates.

**Check**
- You can say, for a trace, whether the step is GPU-bound or CPU-bound.
- You can judge a vendor's speed claim with Baseten's checklist (which benchmark, which input length, what load).

## Where to look in the code

File maps are for vLLM v0.34.0 and SGLang v0.5.23. Line numbers are at those tags. Older blog posts and tutorials use paths that return 404 at these tags; the path changes are listed first. Open the files at the tag, not on main.

**Paths that moved**
- vLLM: `vllm/v1/worker/gpu_model_runner.py` and `block_table.py` are now under `vllm/v1/worker/gpu/`. `vllm/v1/spec_decode/eagle.py`, `ngram_proposer.py`, `medusa.py` and `vllm/v1/sample/rejection_sampler.py` are gone (now `worker/gpu/spec_decode/`). `nixl_connector.py` is now a `nixl/` folder.
- SGLang: `model_executor/cuda_graph_runner.py` is split into `runner/` and `runner_backend/`. `speculative/eagle_worker.py` is replaced by `eagle_worker_v2.py`. `cache_finished_req` and `cache_unfinished_req` are not in `radix_cache.py`.

| Topic | vLLM v0.34.0 | SGLang v0.5.23 | What to look for |
|---|---|---|---|
| Request loop | [engine/core.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py): `EngineCore.step` 713, `run_busy_loop` 1794 | `managers/scheduler.py`: `event_loop_normal` 2026, `event_loop_overlap` 2061 ([map](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py)) | Ingest, pick batch, run, process result. In SGLang's overlap loop the CPU prepares the next batch while the GPU runs |
| Scheduler | [core/sched/scheduler.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py): `schedule` 716, `_preempt_request` 1853 | `get_next_batch_to_run` 3894, `get_new_batch_prefill` 4052, `schedule_policy.py` `PrefillAdder` 607 | vLLM: one token budget, no phases. SGLang: policy (lpm, fcfs, ...) orders the queue by prefix match |
| KV and prefix cache | [core/kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_manager.py): `get_computed_blocks` 288, `allocate_slots` 401; `block_pool.py` `evict_blocks` 841 | [mem_cache/radix_cache.py](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/README.md): `match_prefix` 364, `insert` 428, `evict` 552, `_split_node` 677 | vLLM hashes blocks with the parent hash and keeps an LRU free list. SGLang keeps a radix tree with `lock_ref` to protect nodes in use |
| Model runner | [worker/gpu/model_runner.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/model_runner.py): `prepare_inputs` 1458, `execute_model` 1826, `sample_tokens` 2216 | [model_executor/model_runner.py](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_executor/model_runner.py): `forward` 1813, `sample` 2103, `init_cuda_graphs` 1170 | How a scheduler batch becomes input tensors, block tables and slot mappings |
| CUDA graphs | [compilation/cuda_graph.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/compilation/cuda_graph.py): `CUDAGraphWrapper.__call__` 234 | `runner/decode_cuda_graph_runner.py`: `can_run_graph` 845, `capture_one_shape` 1368 | Which batch sizes get graphs; capture at startup, replay in the request path |
| Attention backends | [v1/attention/backend.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backend.py): `AttentionMetadataBuilder` 586; `backends/flash_attn.py` | [layers/attention/base_attn_backend.py](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/layers/attention/base_attn_backend.py); `flashinfer_backend.py` `forward_extend` 1357, `forward_decode` 1521 | Metadata built from the batch; extend (prefill) vs decode paths |
| Speculative decoding | [worker/gpu/spec_decode/](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/spec_decode/speculator.py): `speculator.py`, `eagle/`, `rejection_sampler.py` 152 | [speculative/eagle_worker_v2.py](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/speculative/eagle_worker_v2.py): `draft` 660; `eagle_utils.py` 138, 305 | Draft, reserve slots, one verify pass, accept |
| Disaggregation | [kv_connector/v1/base.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py): `get_num_new_matched_tokens` 534, `start_load_kv` 351, `save_kv_layer` 382 | [disaggregation/prefill.py and decode.py](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/disaggregation/prefill.py); `base/conn.py` | Scheduler asks a connector for computed tokens; worker moves KV layer by layer. Start with `example_connector.py` (vLLM) and `fake/conn.py` (SGLang) |

Teaching-sized versions of the same ideas: [Mini-SGLang: a 5,000-line SGLang you can read in a day](https://github.com/sgl-project/mini-sglang), [Nano-vLLM repo and the Neutree walkthrough](https://github.com/GeeeekExplorer/nano-vllm), [Alex Chi Z: tiny-llm (build an LLM serving stack on MLX, Qwen3)](https://skyzh.github.io/tiny-llm/), [Jedrzej Maczan: tiny-vllm (C++ and CUDA engine course)](https://github.com/jmaczan/tiny-vllm), [Andrew Chan: Fast LLM Inference From Scratch (yalm, C++ and CUDA)](https://andrewkchan.dev/posts/yalm.html).

Design docs shipped in the vLLM tag: `docs/design/arch_overview.md`, `prefix_caching.md`, `model_runner_v2.md`, `cuda_graphs.md`, `attention_backends.md`, `docs/features/disagg_prefill.md`. SGLang: `mem_cache/README.md`, `docs/docs/advanced_features/pd_disaggregation.mdx`, `speculative_decoding.mdx`, `hicache_design.mdx`.

## What teams learned in production

Every number is the author's own claim, with the setup we could see.

| Write-up | Setup | Reusable lesson |
|---|---|---|
| [Databricks/MosaicML (Oct 2023)](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) | TensorRT-LLM-based server; MPT-7B, Llama-2-70B; A100-40GB, H100-80GB; 512-token inputs; batch 1-16 | Judge decode by MBU. 4 to 8 GPUs gave latency of only 0.7x at small batch; batch 64 on one A100 raised latency 4x and throughput 14x |
| [Character.AI (Jun 2024)](https://web.archive.org/web/2024/https://research.character.ai/optimizing-inference/) | No model or GPU given | Chat cache: hash prefixes, keep KV in host memory, route a conversation to one server (95% cache rate claimed). KV cut 20x by MQA, local attention, layer sharing |
| [Cursor with Fireworks (May-Jun 2024)](https://cursor.com/blog/instant-apply) | Fine-tuned Llama-3-70b on Fireworks | Use the old file as the draft for edits; verify with the target model. About 1000 tokens/s, about 13x over vanilla (their claim) |
| [Roblox (Sep 2024)](https://about.roblox.com/newsroom/2024/09/running-ai-inference-at-scale-in-the-hybrid-cloud) | No model or GPU given | A gateway that throttles by token count and balances by latency sits around the engine. Almost 2x after moving to vLLM (not reproducible) |
| [DeepSeek V3/R1 (Feb 2025)](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) | H800; 226.75 average nodes of 8 GPUs; prefill EP32, decode EP144 | A 256-expert MoE needs cross-node EP and a large batch. 56.3% KV-cache hit rate. 545% margin is theoretical (R1 prices, $2 per GPU hour) |
| [Perplexity MoE kernels (Apr 2025)](https://www.perplexity.ai/hub/blog/efficient-and-portable-mixture-of-experts-communication) | 128 tokens/GPU; EP128 on ConnectX-7 InfiniBand; EP8 on NVLink | GPU-initiated RDMA (IBGDA) 902 us vs CPU proxy 3223 us. 2.5x faster than DeepEP on one node (186 vs 481 us), about 2x slower across nodes |
| [Snowflake Shift Parallelism (Jul 2025)](https://arxiv.org/abs/2507.11830) | See paper | Switch between TP (small batch) and sequence parallel (large batch) with the same KV layout. Up to 3.4x request completion (abstract) |
| [Baseten GPT-OSS-120B (Aug 2025)](https://www.baseten.co/blog/sota-performance-for-gpt-oss-120b-on-nvidia-gpus/) and [60% faster (Oct 2025)](https://www.baseten.co/blog/how-we-made-the-fastest-gpt-oss-on-nvidia-gpus-60-percent-faster/) | 8xB200, TensorRT-LLM, TP8 EP1; Artificial Analysis | Try vLLM, SGLang and TensorRT-LLM in parallel on day 0. TP-only gave lowest latency. EAGLE-3: +60%. Be skeptical of OpenRouter and AA numbers |
| [Together ATLAS (Oct 2025)](https://www.together.ai/blog/adaptive-learning-speculator-system-atlas) | B200; DeepSeek-V3.1 batch 1 on 4 B200 (105 to 501 tokens/s) | A fixed speculator decays when traffic shifts; add an adaptive one and a confidence controller |
| [Meta (Oct 2025)](https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/) | Llama 3 405B; targets first token under 350 ms, per token under 25 ms | Allreduce up to 30% of latency; all-to-all 10-30%; CP prefill 128K in 3.8 s on 16 nodes |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | Q4_K_M 671B on Xeon + 1 TB DDR5 + one RTX 4090D; Qwen3-Next-80B on 4x RTX 4090 | Experts in CPU RAM, attention on GPU. Decode 8.73-13.69 tokens/s for 671B; 53 to 112 tokens/s as GPU experts go 0% to 100% |
| [Alibaba Tair HiCache (Dec 2025)](https://www.alibabacloud.com/blog/alibaba-cloud-tair-partners-with-sglang-to-build-hicache-constructing-a-new-cache-paradigm-for-agentic-inference_602767) | Novita AI production; no model or GPU given | 3-tier KV cache (GPU, host, remote). Hit rate 40% to 80%, average TTFT down 56%, QPS doubled |
| [Together kernels team (Apr 2026)](https://together.ai/blog/inside-the-together-ai-kernels-team) | Voice customer, Llama-3.2-1B, B200 baseline | Megakernel 77 ms vs 281 ms (their claim); ThunderKittens cut kernel code from 1,000+ lines to 100-200 |

## Chinese sources, by people who do this work

Original title, English title, who wrote it, what to read, what you get. "Language" is the language of the source.

| Original title | English title | Author and role | What to read | What you get | Language |
|---|---|---|---|---|---|
| [从 KV Cache 到 Zero Overhead Scheduling，一文读懂 SGLang 的调度巧思](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/scheduler/readme.md) | From KV Cache to Zero Overhead Scheduling | Chenyang Zhao (赵晨阳), SGLang contributor, RadixArk | Key classes, KV cache management, normal scheduler, overlap scheduler | Why a serial loop leaves GPU bubbles; how overlap hides CPU time | zh |
| [SGLang 后端代码解析](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/code-walk-through/readme-CN.md) | SGLang backend code walk-through | Chenyang Zhao | One request from server to detokenizer at commit f8b0326934 | A breakpoint list for each hop | zh |
| [DP Attention 与 Zero-Overhead Batch Scheduler 笔记](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/dp-attention/readme.md) | DP attention and zero-overhead scheduler notes | Chenyang Zhao's repo (community authors, Pending Review) | `sglang/dp-attention/readme.md`; zero-overhead note | Why MLA with one KV head wastes KV under TP; future token ids | zh |
| [sglang源码解析：从nanosglang开始](https://www.bilibili.com/video/BV1ocU9BwEsq/) | SGLang source analysis: starting from nano-sglang | gogongxt, independent learner (not a verified SGLang developer) | 8 episodes, about 188 minutes; not watched | Radix tree, chunked prefill, AWQ, overlap, speculative decoding in a small engine | zh |
| [AIInfra 大模型系统课程](https://github.com/Infrasys-AI/AIInfra) | AIInfra open course | ZOMI 酱, org Infrasys-AI (employer not verified) | `05. 分布式推理`; Attention variants (GQA, MLA) notebook | A Chinese topic outline plus hand-written MHA, MQA, GQA, MLA | zh |
| [KuiperLLama 从零实现大模型推理框架](https://github.com/zjhellofss/KuiperLLama) | KuiperLLama: LLM inference framework from scratch | zjhellofss (employer not stated) | README build and run steps; course is behind enrollment | A small C++/CUDA engine with Int8 and tests; no continuous batching seen | zh |
| [LeetCUDA](https://github.com/xlite-dev/LeetCUDA) | LeetCUDA | DefTruth, AI Infra engineer at vipshop | `kernels/` by difficulty; HGEMM and FA2-MMA benchmarks | 200+ CUDA kernels to write and benchmark | zh/en |
| [how-to-optim-algorithm-in-cuda](https://github.com/BBuf/how-to-optim-algorithm-in-cuda) | How to optimize algorithms in CUDA | Xiaoyu Zhang (BBuf), self-described SGLang core developer at RadixArk | Repository map: cuda-kernels, cutlass, triton, ptx-isa | Annotated kernels and CUTLASS/CuTe notes | en (older notes zh) |
| [LMDeploy README_zh-CN](https://github.com/InternLM/lmdeploy) | LMDeploy (TurboMind and PyTorch engines) | InternLM project; recommended by DeepSeek-V3 README | Quick start; `turbomind.md` | A second engine to compare with vLLM; the project's benchmarks are its own | zh |
| [DeepSeek-V3/R1 Inference System Overview (Day 6 of Open-Source Week)](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) | DeepSeek V3/R1 inference system overview | DeepSeek team (org post) | EP, overlap, load balancers, statistics | EP sizes, dual-batch overlap, honest cost table | en |
| [Kimi-K2 Deployment Guide (vLLM, SGLang, KTransformers, TensorRT-LLM)](https://github.com/MoonshotAI/Kimi-K2/blob/main/docs/deploy_guidance.md) | Kimi-K2 deployment guide | Moonshot AI Kimi team | vLLM, SGLang (4P12D on H200), KTransformers, TensorRT-LLM sections | Working flags for a 1T MoE on 16 GPUs | en |
| [Mooncake docs and paper: KVCache-centric disaggregated serving (Moonshot AI and Tsinghua)](https://kvcache-ai.github.io/Mooncake/design/architecture.html) | Mooncake: KVCache-centric disaggregated serving | Moonshot AI and Tsinghua (Ruoyu Qin, Weiran He, Mingxing Zhang, Xinran Xu) | arXiv 2407.00079; `hicache-design.html` | KV pool plus RDMA transfer; HiCache tiers | en |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | KTransformers (README_ZH.md) | MADSys Lab Tsinghua; speaker Dr. Mingxing Zhang | DeepSeek tutorial; expert scheduling tutorial; SOSP'25 paper | Run a large MoE with experts in CPU RAM | en/zh |
| [xLLM 技术报告](https://arxiv.org/abs/2510.14686) | xLLM technical report | JD.com (Tongxuan Liu, Ke Zhang) with universities | arXiv 2510.14686; `README_zh.md` | PD and EPD disaggregation on Ascend and other accelerators | en |
| [Alibaba Cloud Tair x SGLang HiCache](https://www.alibabacloud.com/blog/alibaba-cloud-tair-partners-with-sglang-to-build-hicache-constructing-a-new-cache-paradigm-for-agentic-inference_602767) | Same | Alibaba Cloud Tair team | Sections II and III | 3-tier KV cache with prefetch overlap | en |
| [vLLM 北京 Meetup (2 Aug 2025)](https://pytorch.org/blog/vllm-beijing-meetup-advancing-large-scale-llm-deployment/) | vLLM Beijing Meetup | Speakers from Tencent, Huawei Ascend, Ant Group, ByteDance, Moonshot, Xiaomi | Slides folder and recording (not opened) | Map of Chinese production vLLM use | zh |
| [PyTorch Day China 2025](https://pytorch.org/blog/pytorch-day-china-recap/) | Same | PyTorch Foundation and BAAI | Playlist PL_lsbAsL_o2B2ZOK4Lb2V03-O9YlHFJgY | SGLang, vLLM and KTransformers developers on design goals | en |

### Zhihu articles by people who build these systems

| Article | Author (role, how checked) | Date, likes | What to read, what you get |
|---|---|---|---|
| [Mooncake (2)：Kimi "泼天的流量"怎么接，分离架构下基于预测的调度策略](https://zhuanlan.zhihu.com/p/706204757) — Mooncake (2): handling Kimi's flood of traffic, prediction-based scheduling | 章明星 Mingxing Zhang (Tsinghua MADSys; co-author of the Mooncake paper, arXiv 2407.00079) | 2024-11-28, 289 | Overload in a disaggregated system and early rejection by predicted load. You learn why PD-split serving needs admission control. |
| [Mooncake (4)：月饼的皮和馅是怎样制成的，Mooncake 传输引擎开源以及后续的计划](https://zhuanlan.zhihu.com/p/9461861451) — Mooncake (4): the open-source Transfer Engine | 章明星 Mingxing Zhang (as above) | 2024-11-28, 246 | Topology-aware path selection, endpoint management, failure handling, vLLM integration, P2P Store. You learn what a KV transfer layer must do. |
| [关于 Mooncake 的碎碎念](https://zhuanlan.zhihu.com/p/705910725) — Random thoughts on Mooncake | 许欣然 Xinran Xu (Moonshot AI / Kimi; co-author of the Mooncake paper) | 2024-06-28, 724 | Short, from the team running it: why Kimi went KVCache-centric. |
| [SGLang 2025-8月性能优化技巧记录](https://zhuanlan.zhihu.com/p/1943463615320555663) — SGLang performance tricks, Aug 2025 | BBuf (SGLang contributor; GitHub BBuf, how-to-optim-algorithm-in-cuda) | 2025-08-25, 143 | 10 merged optimizations: allreduce+RMSNorm fusion, PDL for quant/RoPE kernels, FP4 MoE, FA3 attention sinks, Blackwell FP8 CUTLASS dispatch. You see what real kernel work in an engine looks like, PR by PR. |
| [记录下SGLang 开发，debug的几个技巧第二弹](https://zhuanlan.zhihu.com/p/1984750078074839122) — SGLang dev and debug tips, part 2 | BBuf (as above) | 2025-12-17, 152 | Multi-threaded weight loading, debugging serve crashes (instant and long-run), layer-by-layer NVTX profiling, fixed-batch decode timing. Directly usable on any engine. |
| [我与vLLM的2025：开源项目的成长与归宿](https://zhuanlan.zhihu.com/p/1962222805228708699) — My 2025 with vLLM | 游凯超 Kaichao You (vLLM core contributor; Inferact co-founder per news coverage) | 2026-01-24, 2,060 | Not a tutorial: how the project is run and why decisions were made. |

### Zhihu walkthroughs whose authors we could not confirm

| Article | Author | Date, likes | What to read |
|---|---|---|---|
| [图解大模型计算加速系列：vLLM源码解析2，调度器策略(Scheduler)](https://zhuanlan.zhihu.com/p/692540949) (+ the series index on that page: PagedAttention, 源码解析1–3, Prefix Caching, DistServe, chunked prefill, FlashAttention V1/V2, CUDA GEMM) | 猛猿 (WeChat 大猿搬砖简记) | 2024-07-22, 605 | Best illustrated walkthrough of the scheduler and block manager. Caveat: vLLM V0 code (swapped queue, BlockSpaceManagerV1); concepts hold, code is gone. |
| [vLLM PD分离KV cache传递机制详解与演进分析](https://zhuanlan.zhihu.com/p/1906741007606878764) | kaiyuan | 2025-12-23, 561 | How KV moves between prefill and decode, with TP layouts, and V0 vs V1 connector design. |
| [手撕SGLang KV Cache核心逻辑：快速理解RadixAttention](https://zhuanlan.zhihu.com/p/1994495318197305400) | kaiyuan | 2026-03-18, 230 | Build a radix-tree KV manager yourself in about 300 lines (notebook). |
| [vLLM源码分析：V1调度器与KV Cache管理](https://zhuanlan.zhihu.com/p/2063985651540923063) | not shown | 2026-07-24, 9 | Current V1 code: EngineCore loop, allocate_slots, free queue as LRU, partial prefix hits with copy-on-write. Recent, low likes. |
| [vLLM Hybrid KV Cache Manager 深度解析](https://zhuanlan.zhihu.com/p/2048915980471087909) | 小力龙虾 | 2026-06-12, 34 | Manager / Coordinator / SingleTypeManager / BlockPool layers for hybrid models. |
| [详解 vllm 中 CudaGraph 的实现机制](https://zhuanlan.zhihu.com/p/2028098816998393207) | 鸡汤来咯 | 2026-04-16, 55 | Call chain, cudagraph keys, CudagraphDispatcher. |
| [vLLM 设计与实现](https://zhuanlan.zhihu.com/p/2055380016108664523) | not shown | 2026-06-30, 9 | Book-length, chapter by chapter via nano-vllm. |
| [AI Infra学习路线](https://zhuanlan.zhihu.com/p/2021970155182326008) | 草帽路飞 (runs AIInfraGuide; self-promotes) | 2026-11-01, 1,297 | A learning path where each level has knowledge points, recommended material and a 检验标准 (a pass test). |
| [【深度解读FAST'25最佳论文Mooncake】](https://zhuanlan.zhihu.com/p/27872556474) | 存储前沿技术评论 | 2025-03-04 | Chinese walk through the Mooncake paper: Conductor, RDMA engine, prefill parallelism. |


## Advice in their own words

Short quotes, each from the linked page. Roles are as stated on the page unless marked.

- **SGLang maintainers**, on starting: "Documentation is a good way for new contributors to learn the SGLang codebase." ([contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide.md)). The same page points to Mini-SGLang, the Code Walk-through and a hands-on profiling lab.
- **Brian Dellabetta**, Senior ML Engineer, Red Hat AI Inference team: "find ways to contribute." Start with good first issues in the open repos and keep the PRs as your portfolio. ([Red Hat](https://www.redhat.com/en/blog/senior-machine-learning-engineer-red-hats-ai-inference-team))
- **Horace He**, works on PyTorch at Meta: "knowing what regime you're in allows you to narrow in on optimizations that matters." ([horace.io](https://horace.io/brrr_intro.html))
- **Databricks/MosaicML engineers**: "we recommend always measuring end-to-end server performance." ([post](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices))
- **Modal engineers**, on benchmarking: "you first need to know the workload (or loads) that you want to test." ([Almanac](https://modal.com/llm-almanac/how-to-benchmark))
- **vLLM docs**: "Use Nsight Systems for low-overhead, performance-critical profiling." ([profiling](https://docs.vllm.ai/en/latest/contributing/profiling/))
- **NVIDIA CCCL authors Daniel Rodriguez and Nader Al Awar**, on kernel leaderboards: "your first move should be a proven, high-performance implementation". ([NVIDIA blog](https://developer.nvidia.com/blog/topping-the-gpu-mode-kernel-leaderboard-with-nvidia-cuda-compute))
- **Together kernels team article** (Dan Fu quoted): "You're understanding all the pieces so you know how they work together". Per the article, ML people and GPU people each need to learn the other half. ([Together](https://together.ai/blog/inside-the-together-ai-kernels-team))
- **Cade Daniel**, Anyscale, vLLM speculative decoding: his slides open with recommended reading, starting from Karpathy's tweet on speculative decoding. ([slides](https://docs.google.com/presentation/d/1p1xE-EbSAnXpTSiSI0gmy_wdwxN5XaULO3AnCWWoRe4/export?format=txt))
- **Baseten authors** (names only in the byline), on a new model: "One engineer tried vLLM, another SGLang, and a third worked on TensorRT-LLM." ([Baseten](https://www.baseten.co/blog/sota-performance-for-gpt-oss-120b-on-nvidia-gpus/))
- **Percy Liang**, Stanford CS336: "Inference is huge. Important to make it fast." ([lecture](https://cs336.stanford.edu/lectures/?trace=lecture_10))
- **korbip** (HN handle, not matched to a person), on learning CUDA: "First create an environment so that you can actually test your kernels against baselines". ([HN](https://news.ycombinator.com/item?id=44216793))
- **GPU MODE**, on its leaderboard: "for beginners we will always keep open the PMPP_v2 problem set". ([popcorn-cli](https://github.com/gpu-mode/popcorn-cli))
- **Anthropic** job post, what the role wants: "Hands-on performance engineering experience: profiling, roofline analysis, latency/throughput optimization". ([posting](https://job-boards.greenhouse.io/anthropic/jobs/5224564008))
- **Perplexity** job post: "Understanding of common LLM architectures and inference optimization techniques (e.g. quantization, speculative decoding, prefill-decode disaggregation)." ([posting](https://jobs.ashbyhq.com/Perplexity/8a976851-9bef-4b07-8d36-567fa9540aef))
- **Baseten** job post: "Contributed to vLLM, SGLang, TensorRT-LLM, or another inference engine." ([posting](https://jobs.ashbyhq.com/baseten/7cb19a05-8e5b-44cf-b3e7-19949e2eff04))
- **Chenyang Zhao**, SGLang contributor (Chinese): 在我看来，Scheduling 算法本身早已收敛，最大的创新还是 24 年 12 月时 ... 的 zero-overhead batch scheduler. Our paraphrase: the scheduling algorithm has converged; the main innovation is the Dec 2024 zero-overhead batch scheduler. ([notes](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/scheduler/readme.md))
- **llama.cpp maintainers**: before a PR, run llama-perplexity and llama-bench before and after, and for a new quantization type show perplexity against FP16/BF16. ([CONTRIBUTING](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md))
