# How it works

Technical notes on fitting MOSS-Image-SFT to the NPU of Ryzen AI 300-series processors. Numbers come from a Ryzen AI 7 PRO 350 with Ryzen AI Software 1.8.0.

## The model

The MOSS-Image-SFT transformer has 42 blocks of width 3072, 24 attention heads of 128 channels and an FFN of width 8192 with the activation `4·tanh(g/4)·sigmoid(g)`. The 4-step LoRA (rank 128) adds to the q, k, v, o and both FFN projections. The text encoder is Qwen3.5 and gives 4096-channel features per token. A 512² image is 1024 latent tokens (32×32), a 1024² image 4096 (64×64); text and image tokens go through the blocks together.

## Why DynamicDispatch

Ryzen AI Software 1.8.0 offers two ways to put such a model on the NPU:

- **VAIML**: the VitisAI execution provider compiles a general ONNX graph.
- **DynamicDispatch (DD)**: AMD's `onnx_utils` finds patterns in the graph (matrix products, attention with RoPE, RMSNorm, elementwise operations) and replaces them with hand-built BFP16 operators. AMD's SD 3.5 and FLUX.2-klein NPU releases use this path.

On block 0 at 512², DD took 0.7–0.8× the time of VAIML for the same part and compiled in under 2 seconds instead of 24–140 seconds. VAIML had about half the error on q/k and attention (0.6% against 1.2% for q/k), the FFN was about the same on both. DD was chosen.

A DD operator runs only if the instruction stream for its exact shape ships with Ryzen AI Software; there is no tool to make new ones. The shipped shapes are those of AMD's own models, so the model was rearranged to fit them:

| Need | Shipped shape used |
|---|---|
| Attention at 512² | sequence 1216 = 1024 image + 192 text rows |
| Attention at 1024² | sequence 4352 = 4096 image + 256 text rows |
| FFN | matrix products of 256 rows, 3072 → 9216 and 9216 → 3072 |
| RoPE | interleaved channel pairs |

## Two parts per block

Each block is two ONNX models, each mostly one DD region:

- **A (attention)**: normalization and modulation, the q/k/v projections, q/k normalization, RoPE and attention. 18–19 small operators stay on the CPU (normalization, modulation, the division described below).
- **T (FFN tile)**: for 256 rows, the o projection, residual, normalization and modulation, the FFN and its residual. Parts of the FFN activation stay on the CPU.

A runs once per block and step; T runs as many times as needed to cover all rows. The 42 blocks are 84 NPU sessions. At 1024², A is a separate part with the longer sequence; T is the same file for both sizes.

### Text of any length up to the frame

The text tokens sit in a fixed frame of 192 rows (512²) or 256 rows (1024²). Real tokens are marked 1, unused rows 0. After modulation the unused rows are multiplied by the mark, so they are exactly 0 going into the projections. They still take part in softmax, so attention is computed twice: once normally (y), and once with the mark in place of V, which gives the share of attention weight that fell on real tokens (a). The output is y ÷ a per query and head. On block 0, a stayed at 0.30 or above.

T only processes real rows, so its work grows with the prompt: at 512², up to 176 tokens fit in 5 tiles and 177–192 need 6; at 1024², up to 224 tokens fit in 18 tiles and 225–256 need 19.

### Rectangular grids

Height and width are multiples of 16. The image token count is `(height / 16) × (width / 16)`. A 640×384 image uses a grid of 40 columns by 24 rows, so its 960 image tokens fit in the 512 frame. Text begins at row 960. The remaining rows after the text are masked. At 768×1280 the grid has 3,840 tokens and needs the 1024 frame.

RoPE uses the requested height and width, with the two image axes centered separately. The compiled attention graph concatenates the two position tables at a fixed boundary of 1,024 or 4,096. [Frame construction](../src/dit_layer.py) fills one table for the entire real sequence, pads the suffix with identity rotations, then splits it at the compiled boundary. This works even if the text crosses that boundary. The FFN skips all unused rows. The output head and CPU decoder keep the requested rectangular grid.

### FFN width

The FFN width 8192 has no shipped operator, 9216 does. The up and gate projections are padded to 9216 outputs with zero weights, and the down projection to 9216 inputs.

### Discarded rows

When many sessions were loaded, T occasionally returned values about 1% off in the first 8 rows of a tile, and sometimes in row 160. Repeated runs with the same seed then gave different images. The cause is unknown. Rows 0–7 and 160–167 of every tile are now filled with dummy rows and their results discarded; each tile carries 240 real rows. Since every FFN row is computed independently, the real rows are unaffected. After the change, 4,000 calls of one layer and 30 passes through layers 21–41 showed no differing rows in the original tests. The check below concerns the separate attention session.

## Weights and precision

The LoRA is merged into the weights in fp32, then `onnx_utils` packs the fp32 weights into BFP16 directly (no bf16 step). BFP16 groups 8 values under one 8-bit exponent with an 8-bit mantissa each, so all but the largest value in a group are coarser than bf16. Activations inside the DD operators are BFP16 too.

Error of one block's output against fp32, with the block's real input at 512²:

| Block | NPU vs fp32 | Official bf16 vs fp32 |
|---|---|---|
| 0 | 1.2% | 0.5% |
| 20 | 0.20–0.25% | 0.19–0.33% |
| 41 | 3.2–6.6% | 1.1–2.2% |

Chained through 42 blocks, these differences grow. The transformer's output at each step (the velocity, which the scheduler uses to move the latent) differs from the official bf16 run by 26–65% at 512² and 32–64% at 1024²; the fp32 run differs from the official bf16 run by 1.9–9.6%. In fp32 alone, adding 0.3% noise at block 0 moves the velocity by 7–15%: the later blocks amplify small changes. The images are complete, but their composition differs from the official pipeline for the same seed.

## Processes

`gen.ps1` runs text encoding, the transformer and decoding in separate processes. Image-to-image runs a VAE encoder first. The text encoder and CPU VAE use the text environment. The transformer and NPU decoder use the Ryzen AI environment.

Freeing DD sessions and creating them again in the same process crashed with an access violation, so when the blocks do not fit in one process, each step and each group of blocks runs in its own child process that creates its sessions once. The 512 frame uses one process for all 84 sessions when at least 15,724 MiB is free. This estimate includes 350 MiB for each of the 42 pairs plus a 1,024 MiB reserve. Below that threshold the default is two groups of 21 blocks. The 1024 frame uses three groups of 14 blocks and budgets 750 MiB per pair, counting the first run. Each configuration checks the memory estimate for its largest group before loading.

PyTorch, the text encoder and the CPU decoder default to one thread each. Parallel session loading can use several cores at once.

Windows takes a kernel live dump when a single NPU call runs longer than about 3 seconds. Each DD call here is much shorter, and no live dumps were recorded in the test runs.

## Reducing worker overhead

A grouped 1024×1024 run starts 12 workers (three groups per step, four steps). In the two-group 512×512 path it starts eight. The parent still uses PyTorch for the transformer inputs, scheduler and output projection. The [worker](../src/stage_dit_worker.py) and the hardware probe now import the [session code](../src/dit_runtime.py) directly. This avoids importing PyTorch in every worker. The default NPU call order and the memory checks stay the same.

[Both sizes use the same tile loop](../src/dit_layer.py). It gathers only the next 256 rows of the hidden state and attention output into two reusable float32 arrays. The two arrays together hold 6 MiB. With 24 text tokens the previous implementation reserved 30 MiB at 512×512 and 108 MiB at 1024×1024 for those arrays. These sizes describe the two temporary buffers alone. The row map is checked before the first gather, and the same 16 filler rows per tile are discarded as before.

The launcher reads the instantaneous Windows `Available MBytes` counter through CIM before and after each stage. This avoids waiting for six sampling intervals. It falls back to `Get-Counter` if CIM is unavailable.

For the two [single-image comparisons](../README.md#single-image-with-cached-text) at 1024×1024, the mean time outside the workers’ own timers fell from 35.83 s to 15.34 s. This is the sum of the parent’s elapsed time for each child process minus that child’s reported wall time. It includes imports and process shutdown. At 512×512 the same measure fell from 22.25 s to 9.95 s.

For `cafe-board` at 1024×1024, each of the 12 workers produced one burst of NPU activity. The median gap between bursts went from 7.20 s to 5.22 s. The 11 gaps totaled 78.9 s before and 58.2 s after. To measure a gap, sample the NPU adapter’s per-process `GPU Engine` Compute running time about every 140 ms. Divide the counter delta by elapsed time in the same units. Take the end of the last interval above 5% in one worker and the start of the first interval above 5% in the next. This covers more than session creation, including process teardown and exchanges with the parent.

### Parallel session loading

With `-DitExtra '--load-threads 4'`, each grouped worker uses the [C API binding](../src/ort_dd.py) instead of the Python session constructor. The binding calls `CreateSession` through `ctypes`, which lets other Python threads proceed while the native constructor runs. It loads `deployment/onnxruntime.dll` from the configured Ryzen AI installation and expects 64-bit ORT 1.27.0, API 27. The function indices correspond to `offsetof(OrtApi, member) / sizeof(void*)` in the SDK's `onnxruntime_c_api.h`. Use the default serial loader if the versions differ.

The worker selects the highest available CPU efficiency class on a hybrid processor where possible. The first attention and FFN sessions initialize serially. Subsequent groups of up to four session loads finish before the next group starts. The existing free-memory checks still apply. Inference begins only after all loader threads have joined. Both loading paths use identical DD caches, run layers in order and accept `--verify-attention`. A single resident process at 512 uses the standard loader.

The [parallel loading measurements](../README.md#parallel-session-loading) compare this combination with the default path, including CPU placement and the binding. Sum `worker_runs[].create_s` in `dit_log.json` to measure elapsed session preparation. Individual session timers overlap. Repeat with the same populated text cache and swap the order of the two versions between prompts.

In the repeat of `cafe-board` with the parallel loader first, both traces covered steps 2–4 of 4. Across these nine bursts the median of the eight gaps fell from 5.64 to 5.01 s. The gaps totaled 45.35 s with the default and 40.06 s with four threads. The spans from first to last activity in each burst grew from 45.3 to 50.1 s in total. The final PNGs matched. The full invocations took essentially the same time, 160.02 and 160.37 s. This is one comparison with NPU counters enabled.

### Checking the results

Run `python validation/test_dit_worker.py` and `python validation/test_image_inputs.py` in the NPU environment for CPU-only tests. They cover every supported text length at both sizes, compare each FFN input with a whole-frame gather at representative lengths, and check worker imports, parallel loading, the low-memory stop, the optional attention check, rectangular masks, VAE layout and the noise schedule.

For a hardware comparison, use the same NPU parts and input JSON in both checkouts. Copy the same populated `cache/` into two new output folders, one per version. Use `-DitExtra '--group g2'` at 512×512 to hold the group size constant. Time the complete `gen.ps1` invocation. The stage totals in `gen_summary.json` exclude time spent in the launcher. Check that `text_manifest.json` reports a cache hit, then run `python validation/compare_outputs.py <old-output> <new-output>` to compare the final latents and pixels.

### Attention repeatability

On driver 32.0.20102.4480, a stress test repeated the same 512×512 `short-mug` input from step 0 through layers 0–20 with all 42 sessions of the group open. Both the previous and updated layer loops occasionally produced a different output in the same process. In one trace the first difference was in attention rows 0–7 at layer 13, before the FFN. The underlying cause is unknown. Setting `RYZENAI_EP_ASYNC=0` before starting a worker still gave 2 mismatches in 16 passes.

Use `-DitExtra '--verify-attention'` to run each attention call twice and compare all output bytes. If they differ, the runtime logs the layer and runs it once more. The third result must match one of the first two or the run fails. This costs extra time. It cannot detect a repeatable error or a discrepancy in the FFN.

In two 16-item runs of that group with the check enabled, 7 of 672 attention calls needed a third pass. All 32 group outputs matched the reference. This is a group-level stress test.

In one complete 512×512 run of `short-mug` with the check enabled, layer 40 needed a third call in step 3 of 4. The eight worker output hashes, final latents and PNG matched the baseline. The checked run took 141.82 s. The updated runtime took 112.49 s in a separate run with the check off. These individual runs also reflect variations in system load. At 1024×1024 the optional check was tested on block 0 only. The timings in the README use the default single call.

## Image-to-image

The CPU [image encoder](../src/stage_encode.py) orients the source using EXIF, converts to RGB and fits it to the output dimensions. It takes the mode of the MOSS VAE posterior. [Packing](../src/image_latents.py) rearranges each 2×2 patch into channels and normalizes with the VAE running statistics, reversing the decoder input transform. The initial latent is stored under the run ID and checked before the first transformer call. Each prompt uses its own seeded fp32 noise.

The strength is the starting flow noise level. For strength `s`, the scheduler mixes the image and noise as `(1 - s) × image + s × noise`. The first Euler step starts there, then follows the lower noise levels of the four-step schedule. For example, `0.57` runs at approximately 0.57 and 0.024 before reaching zero. At `1` the input contributes no signal. This is an experimental use of the four-step text-to-image weights. A prompt describes the desired result. There is no spatial edit mask.

For the [mug comparison](../README.md#image-to-image), generate the 640×384 source with `examples/one.json` and use that same source for all three strengths with `examples/blue-mug.json`. Use a separate output folder per strength. All four invocations used `-TextThreads 2 -VaeThreads 3 -DitExtra '--group g2 --load-threads 4 --verify-attention'`. The 768×1280 portrait test used `examples/cafe.json` and `-TextThreads 2 -VaeThreads 3 -DitExtra '--load-threads 4'`. The sign read “COFFEE 450円”. That single run took 196.79 seconds, including 38.19 seconds for the CPU decoder stage.

## The 1024² decoder

MOSS-Image-SFT uses the FLUX.2 VAE design. At 1024² the decoder is AMD's compiled one from `amd/FLUX.2-klein-4B-amdnpu`, fed the latents after MOSS's batch-norm inverse and 2×2 unpacking ([1, 32, 128, 128]). Against the MOSS decoder on the CPU, over 6 images, PSNR is 39.3–46.3 dB. One decode takes about 1 second on the NPU and about 46 seconds on one CPU thread. AMD's compiled decoder is for 1024² only.

This decoder crashes during process shutdown. The decoder stage writes the images and a completion file, then ends its own process with `TerminateProcess`; `gen.ps1` checks the completion file.
