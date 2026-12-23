# runtime/ops: the op runtime

One model engine for every model family written as a graph program. A family
is data (a graph program), the op runtime runs any program, a kernel pack
says which kernel serves each op on one ISA, and an encoder records and
submits the graphs on one kind of hardware. A new family is a new program, a
new kernel a new pack row, a new ISA or vendor a new pack and encoder; none
of them edits the others.

| part | where | knows |
|---|---|---|
| graph programs | `families/<family>.asm`: NASM source that the macros of `opg.inc` assemble into program bytes | GGUF metadata keys, tensor names and types, the forward pass as op calls; never kernels or GPUs |
| op runtime | `prog.asm` (runs a program), `graph.asm` (records graphs), `tok.asm` (tokenizers), `ops.inc` (the interface) | ops, activation formats, weight layouts; picks rows from the pack; never a kernel's arguments |
| kernel pack | `../../kernels/sm86/ops_pack.asm` (Qwen3.5's rows: `ops_qwen35_rows.inc`, `ops_qwen35.inc`) | one table per ISA: op x weight type x layout x B class x family (x condition, predicate) -> kernel and its argument writer; each weight type's device layout |
| encoder | `encoders/qmd3.asm` (NVIDIA, QMD v3) | launch descriptors, chains, submit, wait |
| host | `main.asm` (`asm-llm-ops`) | the command line; calls the runtime through `hal/llm_ops.inc`'s table and gives it the GPU through `bm_env` |

The runtime sits between the two contracts the engines already have:
`baremetal/hal/llm_ops.inc` above it (reset, encode, piece, prefill, head,
step, commit, info) and the GPU calls of `bm_env` below it (allocate, copy,
submit, wait, fill a launch descriptor; `nvrm.o` on Linux). On sm86 it runs
the dense engine's kernels (`kernels/sm86/dense`, `kernels_sm86.o`) and the
qwen35 engine's (`kernels/sm86/qwen35-moe`, assembled again with `--gprefix
q35_`: `q35_kernels.o`) with the launches those engines make.

## asm-llm-ops

```sh
make -C 00-engine linux            # bin/asm-llm-ops, beside the engines
bin/asm-llm-ops -m Qwen3-4B-Q4_K_M.gguf --gpu 0 --kv-fp16 --raw --tokens -n 64 -p "The capital of France is"
```

`asm-llm-ops` takes `asm-llm-gpu`'s command line: `-m`, `-p`, `-f`, `-n`,
`--gpu`, `--max-seq`, `--raw`, `--think`, `--tokens`, `--kv-fp16`,
`--bench-pp`, `--bench-tg`. It first asks the runtime, without the GPU,
whether a graph program serves the file (`ops_probe`: the file's
`general.architecture` is one a program names, and every tensor the program
reads is there, of a type the program and the pack serve). If one does, the
op runtime runs it as `asm-llm-gpu --kv-fp16` would: the same prompt ids, the
same launches, the same output lines. The op runtime's KV cache is FP16, so
`--kv-fp16` is required; without it (`asm-llm-gpu`'s default is FP32) the
file's engine runs. It also runs when no program serves the file, when the
file is not a GGUF the probe can read (a truncated or malformed one: the
engine reports it), or when the command line has anything else (`--chat`,
`--serve-abi`, sampling, `--kv-fp32`, `-n 0`, ...): `asm-llm-gpu` (qwen2,
qwen3, llama and anything else), `qwen35` (qwen35, qwen35moe, qwen4exp) or `multi-arch`
(qwen3moe) by the file's `general.architecture` (`-m` is found wherever it
is on the command line, also after options the op runtime does not take),
with the same arguments, from `$LLM_OPS_DENSE`, `$LLM_OPS_HYBRID` or
`$LLM_OPS_MULTI`, else beside `asm-llm-ops`, else in its build directory. A
GPU timeout ends the run (exit 1), `--bench-tg` included: nothing more is
submitted after it, and one while the runtime starts (its relayout launches,
the first cache flush) is a failed start. `make -C 00-engine/runtime/ops
test-probe` checks the probe on malformed GGUFs and the engine it picks.

`asm-llm-ops` is built with the dense engine's default kernels: with
`Q4K_VEC=0` (another Q4_K row layout) `make linux` leaves it out.

A Qwen3.5 file (`qwen35`) takes `qwen35`'s command line instead: `-m`,
`-p`, `-n`, `--gpu`, `--max-seq`, `--raw`, `--no-think`, `--tokens`,
`--kv-fp16`, `--prefill-imma`, `--dump-logits`, `--bench`, `--temp 0`. A
file the `qwen35` program serves runs as `qwen35` would (its defaults, the
same launches, the same output); `--kv-fp16` is accepted and not required,
since `qwen35`'s KV cache is FP16 too. Anything else (another option, no
`--gpu`, a file the program does not serve or the probe cannot read) goes
by the rules above: the file's engine runs it (`qwen35`, when the probe
read the file's architecture). A GPU timeout exits 1 here too.

Today there are three programs on sm86: `qwen3` and `qwen2` with the dense
family's rows, Q4_K and Q6_K projections (Qwen3, Qwen2 and Qwen2.5 Q4_K_M
files with a head dim of 128, as the dense engine takes), and `qwen35` with
the qwen35 engine's rows, Q8_0, Q4_K, Q5_K and Q6_K projections (Qwen3.5
dense Q8_0 and Q4_K_M files). A Qwen3 or Qwen2 file with Q8_0 projections, a
Qwen3.5 file with other types, and MoE files go to their engines.
`llm-asm` is unchanged; `LLM_ASM_DENSE=bin/asm-llm-ops` routes its dense runs
here.

## Ops

One id, one meaning, over the B token rows of the graph being recorded
(B = 1: a decode step). Operand slots: IN (A0), IN2 (A1), OUT (A2), A3..A7
activations; W0 (`w`), W1, W2 weights; op parameters in AUX (`ops.inc`).

| id | op | semantics |
|---|---|---|
| 1 | `embed` | OUT[b] = row `ids[b]` of W0 (dequantized), K columns |
| 2 | `norm` | OUT = rmsnorm(IN) * weight (eps) |
| 3 | `matmul` | OUT[b, 0..M) (+)= IN[b] W0^T (ADD), row stride LDY. Stacked: W1, W2 continue W0's output columns (q\|k\|v) |
| 4 | `rope_kv` | per-head q/k RMS norm, RoPE, K and V stored to the layer's cache (FP16), q written out |
| 5 | `attention` | causal GQA of q over the cache up to each row's position |
| 6 | `swiglu` | OUT = silu(IN) * IN2 (M, LDY) |
| 7 | `argmax` | the state block's out token = argmax of IN[0..M) |
| 8 | `last_row` | OUT = IN[B-1] (in a head: the forward's rows) |
| 9 | `quant` | runtime only: an activation's f32 rows into the form a consumer reads |
| 10 | `conv_l2` | Qwen3.5's DeltaNet: the causal conv (kernel 4, state in `state`) + SiLU over IN, q and k heads L2-normed, into OUT (q), IN2 (k), A3 (v) |
| 11 | `delta` | the gated delta rule over q, k, v with the gates from A4 (alpha) and A5 (beta), state in `state` |
| 12 | `gated_norm` | OUT = rmsnorm per head (hdim) of IN * weight * silu(IN2) |
| 13 | `ffn_glu` | OUT = silu(IN W0^T) * (IN W1^T): an FFN's gate and up, A3 their scratch |

A pack may serve a call and up to four that follow it with one kernel
(`PE_FUSE`: the op that follows and how many: the dense decode's `rope_kv`
+ `attention`; qwen35's decode qkv \| z \| alpha \| beta in one Q8_0
GEMV). Adjacent stacked matrices of one type merge into one call (q\|k; a
prompt chunk's gate\|up).

## Graph programs

A family's source is NASM: after `%include "opg.inc"`, one statement a line
from `family NAME ID` to `endfamily`. The macros read each statement and at
`endfamily` write the program's bytes, so the build needs nasm only
(`families/programs.asm` includes each family; `nasm -f bin -I. -o
qwen3.opb families/qwen3.asm` makes the file alone). `opg.inc`'s header has
the syntax and the byte format (`TIEOPG1`): scalars from GGUF metadata,
tensors with the types served, activations (`rows`: one per token of a
chunk), per-layer state (the KV cache), RoPE tables, the context's size, and
the `forward` and `head` graphs (op calls, `for L in ...`, `if ... else ...
end`; `B` is the graph's rows, `CHUNK` 1 in a prompt chunk's graph).
`qwen2` is `qwen3` with q, k and v biases and no q / k norm.

`tests/opdump.py PROGRAM.opb` prints a program with every expression written
out and checks every count, offset and reference; `make test-programs`
assembles each family and `tests/sample.asm` (every statement and expression
form), compares the sample's dump with `tests/sample.dump`, and gives the
macros sources with errors, which they must refuse.

## The runtime

`ops_entry(bm_env)`: index the GGUF; pick the program whose `arch` names the
file's; the tokenizer; scalars; plan the tensors (types checked, the pack's
layouts, layer-major), size the context (the host's, or from free VRAM),
upload; allocate activations (a chunk buffer of 512 rows and a one-row
buffer each), per-layer state, RoPE tables and the scratch forms the pack's
rows read; record the decode graph (forward(1) + head) once; fill `llm_ops`.
A pack may ask for one buffer per activation instead (`PF_ONE_ACTS`, from
`pack_forms`: qwen35 runs a chunk and a decode step on the same buffers),
and for the weights' derived copies (`pack_derive`: qwen35's planar Q8_0
rows) to be made by one graph at load.

`prefill(ids, n)`: chunks of at most 512 rows, each recorded at each run
(its kernels and grids depend on B and the start position): forward(B) on
the chunk buffers, and for the last chunk the head on the one-row buffers.
The encoder sends a chunk's first 24 launches to the GPU while the host
records the rest. `step(token)` runs the recorded decode graph; the host
writes only the state block (token, position, B). A one-token last chunk
runs as a decode step, or (`pack_tail_batch` 2: qwen35) as the forward
alone, recorded with the decode graph, and then the head as a graph of its
own.

Recording a call: its fields are evaluated (weights resolve to device VA,
type, stride, layout, M and K; activations to handles) and `ops_record`
takes the first pack row whose op, weight type, layout, mode, B class,
family, condition and predicate match. Activation formats are settled
between producer and consumer: a producer the pack lists in
`pack_hold_ops` (norm, attention, swiglu) is held until its consumer's row
says which form it reads (`PE_IN_FMT`), and is then emitted in the row that
writes that form, or followed by `quant` rows.

## Kernel packs

A row (`ops.inc` `PE_*`, 96 bytes): op, weight type, input form, output
forms, mode, condition on M/K, kernel, registers, shared memory, block,
launch slots, argument writer, per-chunk shape function, predicate, fused
op, layout, B class, family (0: any; else the family whose reference
engine's numerics the row reproduces), carveout and prefetch. The argument
writers are the only code that knows a kernel's constant bank. A row may
emit more launches than one (the IMMA GEMM and its stream-K fixup).

sm86's rows are the dense engine's choices (`gpu_model.asm`): the decode
GEMVs on the Q4_K header plane and Q6_K rows, the fused decode attention,
the prompt chunk's int8 IMMA GEMMs on the repacked rows with block sums and
stream-K, the FP16 HMMA GEMMs for shapes the IMMA tiles do not take, the
batched norms, RoPE, attention and SwiGLU. The `qwen35` family's rows are
the qwen35 engine's (`host_graph.asm`): the Q8_0 multi-projection decode
GEMVs (planar or dp4a), the K-quant GEMVs and pack GEMMs, the Q8_0 IMMA and
HMMA GEMMs, the fused SwiGLU GEMVs, the DeltaNet conv, delta rule and gated
norm, gated attention with its striped decode past 512 positions. That
engine keeps one argument buffer for all its launches, so a launch's
constant bank carries what the launches before it left there; its writers
keep the same buffer (`ops_qwen35.inc`), and the launches match qwen35's to
the last dword. A new ISA (sm70, an RDNA pack) is
a new pack file with its own table and layouts; a new vendor also a new
encoder.

## Verification

`make -C 00-engine/runtime/ops test-trace` (CI, engine job) links
`asm-llm-ops` against `tools/trace`'s tracing NVRM and compares its launch
stream with `asm-llm-gpu --kv-fp16` on the same synthetic Qwen3-4B and
Qwen2.5-3B Q4_K_M files, and with `qwen35` on a synthetic Qwen3.5-0.8B Q8_0 file (`--bench`
too): kernel, grid, block, registers, shared memory, carveout, prefetch and
every constant-bank dword, pointers mapped one to one; and checks that the
runs it does not take give their engine's own trace: a Qwen3-0.6B Q8_0 file
(asm-llm-gpu), Qwen3-4B without `--kv-fp16` (asm-llm-gpu, FP32 KV), the
Qwen3.5 file with `--kv-fp32` (qwen35).
