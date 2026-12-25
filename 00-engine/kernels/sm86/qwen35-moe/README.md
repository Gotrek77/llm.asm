# Qwen3.5 on SM86

This directory builds a static x86-64 Linux inference executable for single-file Qwen3.5 dense and sparse MoE GGUF v3 text models. The host uses NASM and Linux syscalls. The GPU kernels use hand-assembled SM86 instructions. Phase 07 supplies the NVIDIA driver transport, instruction definitions and shared math kernels. The build and runtime require no CUDA compiler, CUDA runtime or C library.

```sh
make
make verify DISASM=/usr/bin/nvdisasm
build/qwen35 -m "$MODEL" --inspect
build/qwen35 -m "$MODEL" --gpu 1 -p "Name the capital of France." --no-think -n 24
build/qwen35 -m "$MODEL" --gpu 1 --kv-fp16 --max-seq 65536 --chat
build/qwen35 -m "$MODEL" --gpu 1 -p "Invent a flower name." -n 20 \
  --temp 0.7 --top-k 40 --top-p 0.9 --seed 42 --repeat-penalty 1.1
```

On one RTX 3090 the 35B model averaged 5,609.52 tok/s at pp512 and 224.55 tok/s at tg64, compared with 5,111 and 154 tok/s for the pinned CUDA build. The 0.8B model averaged 28,936 tok/s at pp512.

The GPU ordinal follows PCI bus order. On the test rig, GPU 1 is the RTX 3090 at `0000:41:00.0`. NASM, GNU ld and awk build the executable. The verification target also uses binutils, Python 3 and `nvdisasm`. The same-device throughput, per-stage timings and numerical results are in [REPORT.md](REPORT.md).

## Inference

The loader uploads the native GGUF blocks and builds an aligned signed-byte view of supported Q8 layer weights once. Prefill processes up to 512 tokens per chunk. Dense Q8 projections use `IMMA.16832.S8.S8` with per-block activation scales. The dispatcher chooses 64x128, 64x64 or 16x16 split-K tiles according to the available work. The scaled shared-expert residual and small batches can use FP16 HMMA or GEMV.

A three-pass GPU router groups selected tokens into compact expert descriptors. For Q4_K Gate and Up, two groups of four warps share an activation tile, accumulate both projections in FP32 and combine their results with SwiGLU in shared memory. The grouped Q5_K Down kernel applies router weights. A separate scatter adds the outputs in rank order. Expert tiles with up to 16 assigned tokens use a narrower HMMA path.

On SM86, `make BUILD=build/walk SASS_DEFINES=-DQ4_MOE_WALK all` groups IQ4_XS Gate and Up
routes for 3–15 rows. It accepts contiguous
256-column blocks, up to 256 experts and top-4, 8 or 16 routing. Up to
four activations share weights for an expert. Results go back to the original
token and rank before Down. Single-token decode and two-row MTP verification use the existing path.
Use `--prefill-chunk 8` to exercise this path on longer inputs. Compare
against a stock build at the same chunk size. Grouping can reduce time to
first token when rows share experts.
Run `make test-iq4-walk` to check the grouping and outputs on CPU.

With `-DQ4_MOE_WALK -DQ4_MOE_X4`, extra blocks in the grouping launch
transpose each 4×32 tile of FP32 inputs into 32 four-value vectors.
Gate and Up reuse those vectors for every route. This trades an extra
read and write per input for fewer load instructions in the walk.
The assembler rejects X4 without the walk. To compare with the
walk above, keep the prompt and chunk size fixed (for example,
`--prefill-chunk 12 --no-mtp`) and measure time to the first token.
The single-token decode path is unchanged.

```sh
make BUILD=build/x4 SASS_DEFINES="-DQ4_MOE_WALK -DQ4_MOE_X4" all
make test-iq4-x4
```

The CPU test checks the transpose, route order and FP32 results
against the scalar path.

Gated DeltaNet prefill keeps eight state columns per warp in registers. Convolution and recurrent state remain FP32. Full attention stores FP16 K and V by default. The 256-channel FP16 attention kernel evaluates complete aligned 16-query tiles with causal HMMA and online softmax. The vector path handles offsets and tails outside that geometry. Both apply the model's partial RoPE and sigmoid gate. For a single query at position 1,024 or later, eight CTAs split the FP16 cache across 32 warps per head, then merge their online softmax results.

Decode reuses a persistent on-device graph with a single submission per token. Compatible Q8 projections, routed Q4_K Gate and Up, and the Q6_K output head consume per-block Q8 activations with signed DP4A. The router preserves lower expert IDs on ties.

## Experimental Qwen4-35B-A3B GSQ-RCO (SM86)

The opt-in build reads the original `qwen4exp` first split, not a Strata
repack. Only the routed experts gain IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS and IQ3_S support. Gate and Up must use the same format per layer.
Each CTA handles four rows, one warp per row. Each warp expands a 256-value
block from GGUF in registers, consumes FP32 activations and accumulates in
FP32. Both prefill and decode use indexed expert rows, not a grouped tensor
core GEMM. IQ3_S issues the activation, index and scale loads together and
uses exact byte-to-float conversion before applying the sign and scale.
The fixed GGML codebooks are extracted
at build time (llama.cpp, MIT); the static executable does not link GGML.

From this directory, set `LLAMA` to a llama.cpp checkout with Qwen4 support,
`FIRST` to the GSQ-RCO IQ3_S 911-tensor first split, `NGRAM` to the
standalone BF16 ngram_embedding.safetensors, and `WORK` to an empty scratch
directory with at least 58 GB free. The converter checks the head ranges
and multipliers against the first split and copies all 128 shards by index.
It does not requantize the table. Both engines must use the same two files.

```sh
make -j4 GGML_COMMON="$LLAMA/ggml/src/ggml-common.h" verify test-gguf-ple build/gsq_probe build/gsq_panel
python3 -B ../dense/audit_sass.py build/kernels.o build/qwen35
A="$WORK/model-00001-of-00002.gguf"
B="$WORK/model-00002-of-00002.gguf"
cp "$FIRST" "$A"
python3 -B tests/pack_qwen4_ple.py "$NGRAM" "$A" "$B"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
python3 -B tests/test_gsq.py build/gsq_probe "$A" "$LLAMA/build/bin/libggml-base.so" --gpu 0
build/qwen35 -m "$A" --ple-gguf "$B" --gpu 0 --no-mtp --kv-fp16 --tokens -p 'Name the capital of France.' -n 16
```

The IQ profile requires PLE for inference and defaults to MTP off. With the
40-layer split layout (head, BF16 token table, trunk, unused MTP tail),
the host gathers only the requested embedding rows alongside PLE. The
four output descriptors are rebased for upload, so all trunk offsets
and slice views stay unchanged. Other layouts retain full upload. The
PLE convolution reads the GGUF tap type independently of the host table.

For indexed Qwen4-35B-A3B GSQ-RCO IQ3_S, build with `SASS_DEFINES=-DGSQ_MMQ`
and the same `GGML_COMMON` as above. Replace `--no-mtp` with `--mtp` to
opt in to greedy speculative decode (`--temp 0 --kv-fp16`, CLI or chat).
The engine uploads the full first shard including its BF16 token table and
Q4_K next-token block 40. Do not replace either trunk tensor with a separate
draft GGUF. `make test-mtp` with the same build variables plus `MODEL="$A"
PLE="$B" GPU=0` checks IDs against trunk-only decode. Unsupported MTP
geometry, sampling and the serving ABI are rejected.

One next-token block is reused autoregressively. The default is one
proposal and two verify rows. A clean build with `-DMTP_K=2` or `-DMTP_K=3`
uses three or four verify rows, respectively. For B=2..4 the SM86 verifier
shares weight loads across rows for planar Q8_0, Q4_K/Q5_K/Q6_K, IQ4_XS
and K=2048 BF16. A flat Q8_1 grid quantizes all rows of each new input.
Routed IQ experts expand a weight row once for the slots in its bucket;
the MMVQ path keeps the integer scale truncations and original slot order.
Unsupported shapes retain the per-token fallback. The GSQ test includes
a 4096-token sparse case; pass `--long-ids long.u32` directly to
`tests/test_mtp.py` to replay a particular 4096-ID fixture.
Verify preserves the single-row reduction
order, updates index pools at each live position and selects pools per
causal row from 2052 KV entries on. The optional prefill Stream-K plan is
not the decode schedule. Near capacity the engine commits one token at
a time. In chat, `/stats` reports accepted proposals / draft rounds;
divide by K as well for the fraction of proposals accepted.

The Q4_K/Q5_K Stream-K minimum term now zeros both operands of unused
TF32 lanes on an odd tail: zero times an
uninitialized NaN is not zero. To test that path add
`SASS_DEFINES=-DGSQ_PACKED_K` to the build. The default remains
`--no-kq-gemm` because the two paths choose different greedy IDs even
after fixing the nonfinite values. This is a short-context text path;
there is no long-context QSA selection. The 16-token France probe keeps
the original logits, including the sub-threshold cosine against llama.cpp.
Matching expert probes or greedy IDs alone do not establish parity.

### Short-batch MMQ experiment (SM86 only)

This is an opt-in alternative, not the default and not a parity pass. Use
the same first split, BF16 PLE shard and GPU environment as above:

```sh
make -j4 GGML_COMMON="$LLAMA/ggml/src/ggml-common.h" SASS_DEFINES=-DGSQ_MMQ verify test-gguf-ple build/gsq_probe build/gsq_panel build/gsq_group_probe build/gsq_layout_probe
python3 -B ../dense/audit_sass.py build/kernels.o build/qwen35
python3 -B tests/test_gsq.py build/gsq_probe "$A" "$LLAMA/build/bin/libggml-base.so" --gpu 0 --q8
python3 -B tests/test_gsq.py build/gsq_layout_probe "$A" "$LLAMA/build/bin/libggml-base.so" --gpu 0 --q8
build/gsq_group_probe "$A" 0
```

The flag enables packed K projections and a separate per-32 Q8 view for
IQ projections. The Q4_K/Q5_K minimum correction uses a second TF32
fragment for the bits lost from the scaled minimum. At B=16 the 2048
to 256 router uses TF32 HMMA; batched BF16 projections round inputs to
BF16, using HMMA on aligned 2048-wide rows. Single columns keep FP32 X.
Aligned IQ4_XS projections expand once into the inactive scatter
workspace as signed LUT bytes and separate half-precision subblock
multipliers and block scales. Apply the latter only after all eight
32-wide subblock dots have accumulated. This does not
convert the GGUF file or persist a second copy of IQ4_XS weights.
For B=2..16, top-8 of 256, width 2048 and expert width 512, warp
ballots group slots by expert. Each active warp expands one weight row
once, reuses it across matching slots and writes results by original
slot. IQ3_S uses this path for gate/up and down; IQ3_XXS, IQ2_XXS,
IQ2_XS and IQ2_S support grouped gate/up when the types match. Other
shapes and projections retain the indexed path. The down reduction keeps
router rank order. The group probe compares grouped and indexed IQ3_S
outputs bit for bit for every supported batch size.

At B=16, adjacent HC down and inject views share an IMMA projection.
Four CTAs per output tile walk pairs of 256-weight blocks and their
partials are added in order. The four-row tail reads only valid rows.
HC up uses one warp per 16x16 tile; shared down uses two 256-wide
partials per tile. HC norm uses 512 threads per 2048-element stream.
The fused 128-wide DeltaNet path uses float4 Q/K and output reductions
and eight lanes per state column. These paths require SM86 and GSQ_MMQ.
With MTP off only the last row needs the last FFN after attention has
updated the state for every token.

Use `--q8` only with this probe build: it checks the gate/up result
against CPU-dequantized weights on a rounded input, then checks down
independently on the rounded GPU gate/up output. Keep the original probe
without `--q8` for the unrounded build. Q8 rounds half steps away from
zero. The approximate reciprocals and floating-point reduction order
are not guaranteed bit-exact against CUDA. This build still misses the
short-probe cosine and perplexity targets. Rebuild without `-DGSQ_MMQ`
to restore the prior path.

`build/gsq_panel FIRST PLE IDS.u32 GPU` and the test adapter
`reference FIRST --panel16 < IDS.u32` each warm up once, reset state and
emit one little-endian `<QQ16I` record: time through first greedy ID (ns),
time for 15 more IDs (ns), then the 16 IDs. Prompt size: 1 to 512 tokens.

For a teacher-forced check, run `build/gsq_panel FIRST PLE IDS.u32 GPU ppl`
and `reference FIRST --ppl < IDS.u32` on the same 17 to 512 raw IDs. Both
condition on the first 16 and emit one full FP32 logit vector for each
subsequent target, in order, with no sampling. Compute mean negative log
likelihood with log-sum-exp and report exp(mean SASS NLL - mean reference
NLL). Do not include this diagnostic in the throughput measurements.

## Options

| Option | Behavior |
| --- | --- |
| `--kv-fp16`, `--kv-fp32` | Select the precision of the attention cache. FP16 is the default. |
| `--max-seq N` | Allocate up to 65,536 positions. The default is 4,096. If the attention cache does not fit, the error names the largest `--max-seq` that fits in the free VRAM. |
| `--prefill-chunk N` | Set the maximum prompt chunk from 1 to 512 tokens. |
| `--prefill-imma`, `--prefill-hmma` | Select the default packed Q8 path or the original floating-point projection path. |
| `--no-kq-gemm` | SM86/SM89: run K-quant projections on the previous kernels, without the int8 GEMMs and GEMVs on the stored GGUF blocks, the combined alpha and beta projection, or the Q8_1 copy from general-width norms. For comparisons. |
| `--temp T` | Zero selects device greedy argmax. Positive values enable sampling. |
| `--top-k K`, `--top-p P` | Keep the highest K logits, then the shortest prefix whose mass reaches P. Defaults are 40 and 1. K=0 includes the entire vocabulary. |
| `--seed N` | Repeat a sampling stream with a seed from 0 to 4,294,967,295. The unseeded sampler uses Linux `getrandom`. |
| `--repeat-penalty R` | Apply a positive sign-aware penalty once per distinct ID in the last 64 committed tokens, including the prompt. The default is 1. |

Chat accepts one user message per line. `/stats` prints the position, capacity, layer counts and allocated state bytes. `/clear` resets the conversation and recurrent state. `/quit` exits. The default template opens a reasoning block. `--no-think` closes it before generation. `--raw` accepts preformatted text and Qwen control tokens.

## Prefill without generating a token

With `--serve-abi`, send `BEGIN` with a zero token limit and the usual
temperature and prompt. The engine tokenizes and prefills as usual, then
returns `READY` with prompt and cached token counts. It skips the output
head and leaves the sampler's random stream untouched. `NEXT` returns
`END`. A new `BEGIN` can replace the request directly, or `CANCEL` can
release it.

Build with `-DSERVE_PREFIX` to warm the Qwen4 prompt checkpoint for a
later request. Without a checkpoint, prefill alone does not enable KV
reuse. This is a pipe operation; HTTP requires a positive token limit.
Run `make test-serve-replay` on Linux x86-64 without a GPU.

## Paired and windowed Down projection

On SM86, each warp can reuse one activation vector for two adjacent output
rows of the Qwen4 routed Q4_K Down projection. Both kernels preserve the
top-8 accumulation order. Choose either flag or build with both:

```sh
make SASS_DEFINES="-DQ4_DOWN_PAIR -DQ4_DOWN_WINDOWS"
```

- `-DQ4_DOWN_PAIR` handles batches of 2–8 tokens, including two-token MTP verification.
- `-DQ4_DOWN_WINDOWS` handles 9–12 and 14–15 tokens. Two windows process
  alternating groups of four tokens. The input and output addresses must
  be aligned to 16 and 8 bytes, respectively.

Both paths require 8 of 256 experts, N=2048, K=512, a 288-byte weight
row and a 16-byte aligned weight address. Single-token decode, batches of
13 or 16+ tokens, other shapes and the shared expert keep their existing
dispatch. Run `make test-q4-down-pair test-down-windows` to compare
output bits and activation reads against the stock kernel on CPU.

## Greedy pipe lookahead

Build with `SASS_DEFINES=-DABI_AHEAD`. The engine can submit one more
greedy step before detokenizing and writing the current piece.
It fences before processing any new command, including cancellation and
EOF. Cancellation can waste one step. MTP and sampling stay synchronous.
Run `python3 -B tests/test_serve_replay.py` for the host protocol test.

## Repeat a raw serving prompt

Build with `make BUILD=build/replay SASS_DEFINES=-DSERVE_REPLAY` and use
`--serve-abi`. An identical, nonempty BEGIN reuses the last prompt's token
IDs after an exact byte comparison. Temperature and generation limits are
read on every request. This saves tokenization only: the model still runs
prefill and READY reports zero cached KV tokens.

The process retains up to 128 KiB of raw prompt data. Use one process per
trust boundary. Run `python3 -B tests/test_serve_replay.py` without a GPU
to compare prefill IDs, encoder calls and reply bytes with the default path.

## Optional GPU sampling shortlist

Build with `make BUILD=build/sample SASS_DEFINES="-DGPU_SAMPLE"` (add
`-DSASS_SM120` for Blackwell). For a vocabulary divisible by 64, the GPU
ranks each group of 64 logits. The CPU picks the strongest groups and
includes any group affected by the repeat penalty. A second launch copies
these groups into cached host memory. The existing CPU sampler still
applies the penalty, breaks ties by token ID, computes the nucleus and
advances the RNG. K=0, a partial group or a shortlist covering all groups
uses the dense streaming copy, as does a token veto gate. If allocation
fails, all subsequent draws use the same dense fallback. Unlike a resident
top-two reduction, this also supports larger K, top-p and repeat penalties.

Run `make test-gpu-sample` without a GPU. For a separate audit, disassemble as in `tests/check_p20_prefill.py` for
the target architecture and run `python3 tests/test_gpu_sample.py build/sample`.

## Optional SM120 DeltaNet tails

Build with `make BUILD=build/wy-tail SASS_DEFINES="-DSASS_SM120 -DWY_MASK_TAIL"`
to keep WY prefill for eligible batches of at least 64 tokens that end
between 32-token records. For batches of 64–127 tokens, C2 resumes from the
WY state for 1–6 leftover rows; for 128–255 tokens it takes 1–9 rows.
Otherwise the last WY record masks missing rows. These cutoffs were measured
on an RTX 5060 Ti. The default build still uses C2 for the entire partial batch.

Run `make test-wy-tail` with NumPy and nvdisasm to check the assembled kernels
against the reference recurrence and verify the paired gate projection without a GPU.

## Optional GPU top-2 sampling

Build with `make SASS_DEFINES=-DRESIDENT_TOP2`. For CLI generation only, with
top-k 2, top-p 1, repeat penalty 1 and temperatures from 2^-12 through
2^12, two GPU passes replace decode argmax and also sample the first
prompt logits. The device keeps the two best finite logits in host heap
order, advances xorshift64* and writes only the selected ID to host memory.

The draw uses the high 24 random bits and FP32 exponential. Within 2^-17
of the cumulative mass boundary, the device returns a retry marker without
advancing its state. The original FP64 host sampler then handles that draw
and restores the advanced state to the device. Other distributions, the
serving ABI and failed scratch allocation use the original path.

`make test-resident-top2` exercises both assembled passes with NumPy and
nvdisasm. For a model comparison, add `-DRESIDENT_TRACE` to the enabled
build to report the first completed device draw on stderr. Compare stdout
with a default build using identical arguments, for example:

```sh
build/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu "$GPU" --no-mtp --kv-fp16 \
  --max-seq 4096 --token 42 -n 2048 --temp 0.7 --top-k 2 --top-p 1 --seed 42
```

## Diagnostics

```sh
build/qwen35 -m "$MODEL" --tokenize --raw -p "Hello"
build/qwen35 -m "$MODEL" --gpu 1 --input-ids prompt.u32 --dump-logits > logits.f32
build/qwen35 -m "$MODEL" --input-ids response.u32 --detokenize
build/qwen35 -m "$MODEL" --gpu 1 --bench
python3 tests/test_model.py build/qwen35 --gpu 1
python3 tests/test_parity.py build/qwen35 "$MODEL" --gpu 1 --kv-fp16 --dense "$DENSE_MODEL"
python3 tests/test_chat.py build/qwen35 "$MODEL" --gpu 1 --kv-fp16 --long-tokens 8192
python3 tests/test_sampling.py build/qwen35 "$MODEL" --gpu 1
make test-long-prefill MODEL="$MODEL" GPU=1 [PLE="$PLE"]
make test-mtp MODEL="$QWEN4" PLE="$PLE" GPU=1
make SASS_DEFINES=-DSASS_SM120 test-mtp MODEL="$QWEN4" PLE="$PLE" GPU=1
```

`--tokenize` emits decimal IDs. Token-ID files use little-endian unsigned 32-bit integers. `--tokens` prints generated IDs and `--dump-logits` writes the final full-vocabulary FP32 vector. Tokenization and detokenization run on the host. `--bench` times prompt processing at 128 and 512 tokens and generation at 64 and 128 tokens after warmup. The report includes the commands for hardware timestamps and pinned CUDA reference checks.

Add `--check-repeat` to `tests/test_long_prefill.py` to require bit-identical logits
across three fresh runs with the default chunk before comparing chunk sizes.

For Qwen4-35B-A3B on SM86, `make SASS_DEFINES=-DQ4_WIDE_PLE`
batches the two BF16 PLE projections and fuses the gate with normalization
during two-row MTP verification. Ordinary prefill keeps its own arithmetic,
even for two rows. Run `make test-ple-rows` to compare projection, gate and
convolution inputs against the per-row path on CPU.

## Qwen4 resident prompt checkpoint

Build with `make BUILD=build/prefix SASS_DEFINES=-DSERVE_PREFIX` and launch
`build/prefix/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --serve-abi`.
BEGIN retains up to two checkpoints on one token path: the latest prompt
and its most recently extended chunk-aligned ancestor. READY reports the
longest reusable token count. An exact match skips prefill. A divergent
suffix can reuse the ancestor without changing prefill chunk boundaries.
Returning to the ancestor invalidates its old child before decode can
overwrite the shared KV rows. NEXT and CANCEL preserve the remaining path.

Both endpoints share the original KV rows. Each checkpoint requires an extra
`nlinear * (conv_bytes + ssm_bytes) + 40 * hc_dim` bytes of VRAM before
allocator rounding for DeltaNet, PLE history and the final residual.
The second allocation is lazy: if it fails, only the latest prompt is
saved. Failure of the first disables reuse. A hit runs the head only for
a positive token limit.
Use one process per trust boundary: timings and cached counts reveal reuse.

Run the controller test without a GPU:

```sh
mkdir -p build
nasm -Werror -felf64 -I./ tests/test_serve_prefix.asm -o build/prefix-test.o
ld -z noexecstack build/prefix-test.o -o build/prefix-test
build/prefix-test
```

For hardware verification, send the same greedy BEGIN twice in one process,
consuming NEXT through END each time. Check the second READY for a full hit
and compare every TOKEN frame with a stock cold run using identical MTP,
context and prefill options.

## Demand-backed KV planes

Build with `SASS_DEFINES=-DPAGED_KV` and run with `--no-mtp`. Reserve the
full virtual address range but populate K and V in 1 MiB increments before
issuing a graph. Cover a known multi-chunk prompt before its first
chunk, mapping up to eight increments per plane at once. Decode still
grows the cache on demand. Only a backing allocation rejected before mapping
is retried in 1 MiB pieces. The last mapping is rounded to 4 KiB. Chat /stats includes
the mapped KV bytes. Mappings are retained across /clear; no eviction or
cross-request sharing. With MTP the engine normally allocates the full
cache at startup. To grow the target cache on demand during speculation,
build with `SASS_DEFINES="-DPAGED_KV -DPAGED_MTP"`. Each new round maps
the input and all potential verify rows before launching the draft. The
draft layer still uses a separate eager cache; rejected rows stay mapped.
The state counter in /stats reports the base model. Demand backing can run out of
VRAM during prefill or generation: `fail_gpu` terminates the process before
launching the next graph. These runs use 4 KiB GPU pages, even for
long contexts where eager allocation can use 2 MiB pages.

Run `make test-kv-cover` on Linux x86-64 to check coverage and handle cleanup without a GPU.

## Coalesce decodes on mixed steps

Add `-DQ4_DECODE_FIRST` to a mixed slot build to join separated decode
runs. Leading prompts keep their place. An intervening prompt moves
behind the chain and no longer splits it.
The scheduler still charges the original chunks in round-robin order.
Read completions by slot ID: the first token of an intervening prompt can
wait for the decode chain. This changes ordering, not the STEP budget.

## Stream completed slots during a decode chain

On SM86 and SM89, add `-DQ4_SLOT_ASYNC` to `-DQ4_MIXED`. Use
`--slot-stream` for token IDs or add `-DQ4_HTTP` for `--slot-http` pieces.

```sh
make BUILD=async SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DQ4_SLOT_ASYNC"
python3 -B tests/test_slot_stream.py async/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --no-think --kv-fp16
```

For two or more consecutive decode rows, the engine submits one linked
chain in reply order, last planned row first. Each argmax signals its own
completion. The CPU can record and send that slot's result while the GPU
runs the remaining rows. The engine waits for the last release before it
restores the links and sends the STEP mask or ACK. A failed write also
drains the chain. CANCEL and EOF take effect between commands.

This can reduce the wait for the first piece of a STEP. Each intermediate
row adds a semaphore write. The bundled HTTP server still waits for ACK before
it finishes a response. This option never starts a future STEP. Single
rows and prefill stay synchronous. The shared output head in
`-DQ4_BATCH_HEAD` does not support separate releases. Omit `GGML_COMMON`
because the GSQ build can stage input embeddings in a shared buffer.

Run `make test-slot-async` on Linux x86-64 without a GPU. The fixture
advances one simulated argmax at a time and checks pipe writes between
releases, including slot reuse and output failure.

## Two-row Q6_K projection (SM86/89)

Build with `-DQ4_BATCH_HEAD` to assemble `k_gemm_q6_k_q8_1_b2`.
It uses the Q6_K matvec parameter layout with flags set to zero.
Pass two contiguous Q8_1 activation rows and their scales, a shared Q6_K
matrix, and space for two contiguous FP32 result rows. The input width
must be divisible by 256. This adds the kernel only; single-request
dispatch is unchanged.

Check the output bounds and compare both rows bit for bit against separate
matvec launches, including a zero input in either slot:

```sh
make test-batch-head
```

## Continuous batching across resident requests

Build with `-DQ4_MIXED`. A trusted parent drives two private histories by
default. On SM86/89 choose `--slots 2`, `4`, `8` or `16` at startup.
SM120 and builds with `-DQ4_BATCH_HEAD` accept only two slots.
Slot mode disables MTP and defaults to greedy decoding. For seeded
top-2 draws on the token stream, see [Slot sampling](#slot-sampling).

Choose the smallest width that can hold the active requests. Extra slots
let a parent admit work while other requests decode, and cancel one
request without restarting its neighbors. They do not parallelize the
transformer layers. With a backlog of long prompts, interleaving chunks
can bring forward the first token for queued requests at the expense of
the first request. For a single stream, use normal decode with MTP when
the model provides it. For sporadic traffic, start with two slots and
compare both queue time and completion latency before reserving more.

```sh
make BUILD=multi SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP" verify
multi/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --no-think --kv-fp16 \
  --max-seq 2048 --slot-stream --slots 16 -n 32 --slot-trace
```

Each STEP advances every decoding slot by one token and processes at
most one chunk of prompt tokens in total when more than two slots are
configured. With two slots each can prefill one full chunk (default 512). Whole prompt
chunks that do not fit wait until the next STEP, starting with the first
deferred slot. SM86/89 links consecutive decode graphs in scheduler order and
waits for the last argmax. Layers run in sequence and share scratch.
The model weights are shared. Each slot owns its recurrent state, KV,
PLE history, and decode graph. VRAM grows linearly with configured slots,
even when idle: full KV per slot costs 2 × attention layers × max-seq ×
KV width × bytes per element (2 for FP16, 4 for FP32), before alignment.
On the host the 16-slot build reserves 4 MiB of .bss for prompt IDs and
another 4 MiB with SERVE_REPLAY for raw prompts (8 MiB total).

`--slot-trace` writes one line to stderr after each STEP. For example,
`Q4_SLOTS completed slots=16 prefill=00 decode=16 chain=16` reports 16
completed decode rows in one submission. `chain` is the largest linked
group that completed in that STEP, or zero for unlinked work.

Add `-DQ4_ADAPTIVE` to `-DQ4_MIXED` to reduce prefill work when slots
are decoding. With a mix of prompts and decoders, the budget is the
chunk limit times the share of configured slots not decoding, rounded
down. For example, two decoders in four slots leave 256 of 512 tokens.
The first whole chunk always fits, so a long prompt still makes progress.
This can spread short prompts across more steps, delaying their first
token. Steps without decoders keep the normal budget. The optional
one-step deferral below still takes priority.

Add `-DQ4_BUDGET` to `-DQ4_MIXED` to let **all** planned decode rows
advance once before the first pending non-final prefill chunk. The next
STEP that grants this slot must run that entire chunk before any further
deferral. A masked-out slot keeps its turn while peers run. Cancelling
the deferred request clears its turn; cancelling a peer does not. Final
chunks at the front and prefill-only steps use the normal budget.
This can bring forward the next token on an active stream at the cost
of a later first token for the newcomer. It does not bound the longest
gap between tokens. Run `make test-slots` for all four slot counts.

Add `-DSERVE_REPLAY` to skip tokenization and the ID copy when BEGIN
repeats the last admitted prompt byte for byte in the same slot. This
retains up to 256 KiB of raw bytes per slot. Use one process per trust
boundary. Context limits are rechecked and model state is reset even
on a hit. Run `make test-slot-replay` without a GPU to check cancellation,
slot reuse and context overflow through the slot HTTP protocol.

With the demand-backed KV implementation installed, add `-DPAGED_KV` to
map each slot independently as its context grows. Each slot retains its
own mappings on cancellation. When `kv_cover.inc` is present, `make test-slots`
also checks K and V addresses as 16 slots grow in different orders.

Write little-endian u32 triples (operation, zero-based slot, payload length).
Use a slot below the configured count for every command, including STEP.
BEGIN (1) admits a free slot with UTF-8 prompt bytes. STEP (2) runs
one scheduler round. CANCEL (3) releases one. STEP and CANCEL take no payload.
Graph initialization caps max-seq at 65,536. Admission also checks the
65,536-ID slot capacity and requires prompt plus generation to fit max-seq.
A rejected command emits (0xfffffffe, requested slot) before the normal
live mask. The engine consumes the declared payload and keeps active
requests intact. Truncated frames and transport failures remain fatal.
Read (slot, token ID) u32 pairs through (0xffffffff, live mask) at startup
and after every command. Bit `i` marks slot `i` as live. Match tokens by slot
ID regardless of reply order. Drain each reply before sending another command.
Close stdin to exit.

Run `make test-slots` for the CPU fixture. For real weights run
`python3 tests/test_slot_stream.py multi/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --no-think --kv-fp16`.
Insert `compare-prefill` before the engine path to compare each slot's
token IDs alone and together, on fresh slots and after reuse. Use
`--max-seq 4096` and the default 512-token prefill chunk.

For independent output limits and stop IDs on `--slot-stream`, send
`(6, slot, payload_bytes)` instead of BEGIN. The payload contains a
limit (1–65,536), a stop count (0–8), that many token IDs and the
nonempty prompt bytes. Integers are little-endian u32s. For example,
`struct.pack('<5I', 6, 0, 8 + len(prompt), 32, 0) + prompt` requests
up to 32 tokens in slot 0. Admission reserves space using that limit
instead of `-n`. A matching ID retires the slot without emitting the ID,
just like EOS. BEGIN (1) and BEGIN_SEEDED (4) use `-n` and clear any
prior stop IDs.

On a sampling worker, opcode 6 uses the same default seed as BEGIN (1):
the CLI `--seed` value or a fresh seed from `getrandom` if you omit it.
Opcode 6 has no seed field. It never reuses a seed override from
BEGIN_SEEDED (4), even when you reuse the same slot.

### Slot sampling

Build with `-DQ4_MIXED -DQ4_SLOT_SAMPLE`. Start the worker with a positive
temperature, `--top-k 2` and the default `--top-p 1`. These settings and the
repeat penalty apply to every request. Other sampled distributions and
sampling on `--slot-http` are rejected.

```sh
make BUILD=build/slot-sample SASS_DEFINES="-DQ4_MIXED -DQ4_SLOT_SAMPLE"
build/slot-sample/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 \
  --no-think --kv-fp16 --max-seq 1024 --slot-stream --slots 2 -n 16 \
  --temp 0.8 --top-k 2 --seed 42 --repeat-penalty 1.1
```

BEGIN (1) starts each request at the CLI seed, or draws a fresh seed with
`getrandom` if you omit `--seed`. To override the seed for one request, send
BEGIN_SEEDED (4). Its payload is a little-endian u32 seed followed by the
nonempty prompt. Count the four seed bytes in the payload length:

```python
prompt = b"List five flowers."
frame = struct.pack("<IIII", 4, slot, 4 + len(prompt), seed) + prompt
```

Replies use the same token and mask pairs. The host sampler draws once
after the final prompt chunk and once per decode. Each request has its own
RNG and repeat window over the last 64 committed IDs, including prompt IDs.
Cancel and reuse restart both, even on a prompt replay hit.

Sampled rows run one at a time because they share the logits buffer.
`--temp 0` keeps the greedy path and rejects operation 4.
Run `make test-slot-sampling` for the CPU fixture and CLI checks.

### Slot HTTP

Add `-DQ4_HTTP` to enable a piece stream with per-request limits for
a local serving process. No HTTP server is required to use the protocol.

The parent supplies `--slot-http --no-think`. A custom parent can set
`--slots` as above. The bundled HTTP server drives two slots.
The separate `--slot-stream` protocol still returns token IDs.
Slot HTTP uses little-endian (operation, slot, byte count) u32 triples.
BEGIN (1) adds a u32 generation limit (1 to 2048) followed by the counted prompt.
STEP (2) runs one scheduler round; CANCEL (3) releases one. Both have
zero byte count. Replies reuse the 16-byte header from engine ABI v1:
TOKEN has the slot index as ID and one decoded piece as payload.
An ACK at startup and after each command carries the live bitmask as ID.
Only BEGIN ACK has a payload: u32 prompt tokens, zero for any rejected
BEGIN (including context overflow). Other invalid commands send an empty
ERROR with the requested slot as ID before ACK.
The parent waits for ACK before issuing another command.

### Backpressure on individual slots

A trusted parent can pause a slow reader without canceling its request.
Instead of STEP, write four little-endian u32s: `5, 0, 4, ready_mask`.
Only the slots with a set bit can prefill or decode in this round. The
reply ends with the usual live mask, including the paused requests. An
empty mask advances nothing. Bits outside the configured width reject
the command. An ordinary STEP resumes all requests. This works with
both slot protocols. Pausing retains the slot and its KV reservation;
cancel a disconnected reader to return that capacity.

### Continuous batching across layers

Run `make test-wide-plan` on Linux x86-64 to inspect the real scheduler's
launch chain against a host allocation and submission fixture. Build the
same path for inference in a fresh directory:

```sh
make BUILD=build/wide SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE" all
```

Use `--slot-stream --slots 4`, `8` or `16` with `--kv-fp16`. A wide plan
needs at least three live decode rows. With fewer, the worker submits
the private chains even if more slots are resident.

Each round packs the live decode rows, keeping a per-request state table.
Compatible Q5_K, Q8_0 and Q6_K projections share weights. Independent
recurrent states and attention positions are preserved. The expert stage
still visits individual rows. The plan cache uses membership and attention
geometry. Layout or capacity mismatches retain the private chain.

`Q4_BATCH_WIDE` enables the full plan, including the cache, reductions,
recurrent state, attention and QKV projections. It requires `Q4_MIXED`,
contiguous K/V planes and synchronous submission. It cannot be built
with `Q4_BLOCKS`, `Q4_SLOT_ASYNC` or `GSQ_MMQ`. Leave
`Q4_BATCH_TRACE` off for timings. With an indexed model, BEGIN rejects
requests needing more than 2,051 KV rows; the dense plan does not
maintain a private sparse index for each row. The shared projection path requires
the checked hybrid layer and tensor layouts. Layer counts come from GGUF.

### Batch the Qwen4 output head on SM86 and SM89

With the two-row Q6_K kernel installed, add `-DQ4_BATCH_HEAD` to `-DQ4_MIXED` for greedy slot streams with a Q6_K
output matrix, width divisible by 256, and default Q8_1 activation quantization.
Other heads and `--prefill-hmma` keep the original chained graphs.

Each slot runs its own layers and final hyper-connection read. Position, KV,
DeltaNet and PLE histories stay private. Two decode rows share one quantizer
launch and one projection. Each warp unpacks a weight block once for both
dot products. Separate argmax reductions write the two slot IDs. Single rows
and mixed prefill rounds use the original projection.

Compare IDs and live masks on a Linux GPU with a Q6_K head, such as
Qwen4-35B-A3B UD-IQ4_XS. The test also checks that stderr reports exactly
one completed batch. Omit `-DQ4_BATCH_TRACE` for timing runs.

```sh
make BUILD=pair SASS_DEFINES="-DQ4_MIXED -DQ4_BATCH_HEAD -DQ4_BATCH_TRACE"
make BUILD=mixed SASS_DEFINES=-DQ4_MIXED
python3 -B tests/test_slot_stream.py compare-heads mixed/qwen35 pair/qwen35 \
  -m main.gguf --ple-gguf ple.gguf --gpu 0 --no-think --kv-fp16
```

## Reusable KV blocks (SM86/89)

Build with `make BUILD=blocks SASS_DEFINES="-DQ4_MIXED -DQ4_BLOCKS"`
and run `--slot-stream --slots 16 --kv-fp16 --no-think`. The allocator
uses the same slot limit as the scheduler. For single-request use,
disable MTP with `--no-mtp`. This allocator is exclusive with `PAGED_KV`.

Each 256-token block holds both planes of every attention layer. A stable
per-slot table allows the decode graph to follow noncontiguous blocks.
Dense QSA prefill resolves each logical K/V row through its plane table,
including tail rows whose physical blocks may differ within one tile.
Masked lanes use a valid table entry and skip the data load. Vector,
striped, flash and SIMT attention also follow the tables. Indexed models
reject requests needing 2,052 or more KV rows before admission: sparse
QSA requires contiguous planes.

After the last fence a finished or canceled request drops its references.
The last reference releases the block. Only `Q4_RADIX` shares blocks.

Before reporting ready, the slot server allocates
`slots * ceil(max_seq / 256)` blocks. Set e.g. `-DQ4_POOL_BLOCKS=64` to
cap this pool below full capacity. Each block costs
`256 * 2 * kvwidth * attention_layers * bytes_per_element` bytes.
The default trades memory for guaranteed capacity. A mapping failure
exits at startup; no GPU allocation is attempted by block admission.
The pool retains the reserved blocks until process exit.

In slot mode BEGIN reserves enough blocks for prompt tokens plus the
generation limit minus one (the final output is never fed back). A failed
reservation rejects only that BEGIN before touching the table or free list:
the stream error or zero-count HTTP ACK leaves the live mask unchanged.
A generous limit can reserve more memory than an early stop needs.
Standalone inference still grows on demand and exits on allocation failure.

Run `make test-kv-blocks` for allocation, pool exhaustion, retry and peer isolation.
To exercise the same pressure on a Qwen4 GPU, cap the process at two blocks.
The test rejects a two-block peer while slot 0 is live, then admits and reuses
the remaining block for a smaller prompt.

```sh
make BUILD=cap SASS_DEFINES="-DQ4_MIXED -DQ4_BLOCKS -DQ4_POOL_BLOCKS=2"
python3 tests/test_slot_stream.py check-pool ./cap/qwen35 -m "$MODEL" \
  --ple-gguf "$PLE" --gpu 0 --kv-fp16 --no-think --slots 2 --max-seq 1024
```

For prefill cost compare `--bench --no-mtp --prefill-chunk 512` on the same
model and GPU with and without Q4_BLOCKS. The pp128 case fits in one block;
pp512 crosses the boundary without switching attention algorithms.
Run `make test-block-attention` for a bitwise comparison of the contiguous
and paged kernels on shuffled physical pages. It covers FP16 and FP32
prefill and vector and striped decode without a GPU.

### PagedAttention and the slot radix cache

Add `-DQ4_RADIX` to `-DQ4_MIXED -DQ4_BLOCKS` for SM86/89 slot streams.
For per-row completions, use `-DQ4_RADIX_ASYNC` **instead of** both
`-DQ4_RADIX` and `-DQ4_SLOT_ASYNC`. The combined mode reserves completion
values after the last copy-on-write in a chain. A copy between queued
rows cannot satisfy a wait for a pending token. The original pair of
flags remains a build error.
Add `-DQ4_HTTP` for slot HTTP. BEGIN checks the same worst-case capacity
as above, but takes credits only. Prefill and decode map physical blocks
as they reach them. The pool still reserves VRAM at startup. Set
`Q4_POOL_BLOCKS` to limit it. By default, an expected cache hit cannot pay for admission.
Once two live slots share a full block, the duplicate credit becomes
available to later requests. Each writable tail keeps its own credit.

Add `-DQ4_RADIX_CREDIT` to retry a shortfall at BEGIN. The engine walks
exact cached chunks from the root until it can cover the shortfall.
Each chunk must end on a 256-token boundary and every block must still
belong to a live slot. Use `--prefill-chunk 256` or `512`. An incomplete
block or a cache entry alone cannot supply credit. For example, two
300-token prompts with the same first 256 IDs and an eight-token limit
fit in three blocks once the first slot finishes its first 256-token STEP.

BEGIN attaches those blocks immediately and pins the checkpoint path
until the slot consumes the last attached chunk or cancels. This can
leave fewer nodes for other prompts. Each STEP still restores one
checkpoint per matching row. `--slot-trace` reports `Q4_RADIX credit`
once per admission that needed shared blocks.

Each radix edge matches one complete prefill chunk under its parent,
including the exact token IDs and count. A shorter last chunk cannot
match the start of a longer one. A hit attaches the cached K/V blocks
and restores DeltaNet convolution and recurrent state, PLE history,
both previous IDs and the last residual. The engine still runs the head
and commits the same scheduler row. Before appending to a shared partial
block, it copies the block into a private mapping. Decode never publishes
new edges.

Check shared-tail copies, cancellation and refill without a GPU:

```sh
make -sj2 test-slot-radix
nasm -Werror -f elf64 -I../../../runtime/http-server/ -DQ4_RADIX -DQ4_SLOT_ASYNC -o build/async-radix.o tests/slot_radix.asm
ld -static -nostdlib -z noexecstack -o build/async-radix build/async-radix.o build/slot-scheduler.o build/syscalls.o
python3 -B tests/test_slot_radix.py async build/cold build/async-radix
```

The cache holds up to `Q4_RADIX_NODES` checkpoints (default 4, range 1–256).
Each needs `nlinear * (conv_bytes + ssm_bytes) + 40 * hc_dim` extra VRAM
bytes before rounding. If allocation fails, the engine uses fewer nodes
or runs cold. A path longer than the node budget runs its suffix cold.
Node pressure evicts the least recently used leaf. Page pressure prefers
the oldest leaf that frees a page immediately, falling back to ordinary
leaf LRU if all leaves are pinned. Live slots retain their references.
For repeated prefixes interleaved with one-off scans, add
`-DQ4_RADIX_HOT`. A hit advances that leaf's eviction rank by the number
of checkpoints actually allocated. Further hits refresh the window
without accumulating credit. A miss can still displace it, and physical
page pressure still prefers a leaf that releases storage immediately.
This can retain a previously hot prefix over a more recent unique one.
Eviction can also make a tail private without copying it. Cancellation
returns unused credits and drops slot references. Cached prompts can
outlive cancellation. Use one process per trust boundary.
`--slot-trace` reports `Q4_RADIX map`, `hit`, `cow` and
`evict` events on stderr.

Compare greedy IDs and live masks on a GPU with the same weights and
prefill settings. The test uses two slots and 192-token chunks.

```sh
flags="-DQ4_MIXED -DQ4_BLOCKS"
make BUILD=build/cold SASS_DEFINES="$flags"
make BUILD=build/paged SASS_DEFINES="$flags -DQ4_RADIX"
python3 -B tests/test_slot_radix.py gpu build/cold/qwen35 build/paged/qwen35 \
  -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --no-think --kv-fp16
```

Run `make test-slot-radix` on Linux x86-64 to exercise the real scheduler and page
tables with a CPU copy backend, six physical blocks and a no-snapshot fallback.
