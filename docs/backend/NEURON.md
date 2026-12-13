# MediaTek NeuroPilot backend

This backend runs 2D `GGML_OP_MUL_MAT` nodes on the MediaTek MDLA through the
NeuroPilot adapter. It loads the adapter with `dlopen`, so the build does not
need NeuroPilot headers or libraries.

Prefill matrices are compiled as 1x1 `CONV_2D` graphs. Decode matrices with
fewer than 16 rows are not claimed by the backend and stay on CPU or Vulkan.
The input and output layouts are kept row-major:

```text
input  [1, 1, M, K]  (NHWC)
filter [N, 1, 1, K]
bias   [N]
output [1, 1, M, N]  (NHWC)
```

This layout uses the same row-major order as `ggml_mul_mat(src0[K, N],
src1[K, M]) -> dst[N, M]`, so activations and results need no transpose.

## Build

Static registration:

```sh
cmake -B build -DGGML_NEURON=ON
cmake --build build --target llama-app
```

Dynamic backend loading:

```sh
cmake -B build -DGGML_NEURON=ON -DGGML_BACKEND_DL=ON
cmake --build build --target llama-app
```

The backend builds on Android and Linux. On Android, build from native Termux.

## Runtime

The backend tries `libneuronusdk_adapter.9.mtk.so`, then
`libneuronusdk_adapter.mtk.so`, then `libneuronusdk_adapter.so`. Set
`GGML_NEURON_LIBRARY` to override the name or path.

If no adapter can be loaded, the device stays registered but claims no
operations, so the rest of llama.cpp still runs on the CPU.

Select the backend explicitly:

```sh
llama-app -m model.gguf -dev Neuron
```

Decode steps automatically return to the CPU or Vulkan because `M < 16` is
rejected by `supports_op()`.

## Execution model

Every MDLA execution streams the whole filter again, so splitting a batch into
several small executions multiplies filter traffic. Measured on MT6899, one
2048x2048 filter applied to 2048 rows:

```text
16 executions of M=128     84.8 ms
 8 executions of M=256     38.1 ms
 4 executions of M=512     34.8 ms
 2 executions of M=1024    27.2 ms
 1 execution  of M=2048    21.7 ms
```

The backend therefore keeps a bucket ladder

```text
32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096
```

and picks the smallest bucket that still holds all rows of the batch. Rows
after the batch are zero-padded, which is much cheaper than a second filter
stream. Batches above `GGML_NEURON_MAX_M` are sliced, and the tail uses the same
rule.

A bucket also has to fit the staging limit `GGML_NEURON_IO_LIMIT_MB`, which caps
`bucket * k * 2` and `bucket * n * 2`. Filters with a very large `n`, such as
the output projection, therefore use a smaller bucket or stay on the CPU.

A batch of 4096 rows runs in one execution instead of two 2048 executions. On
MT6899 that is 1.1x faster for 2048x2048 filters and about 2.4x for 4096x4096
filters, because the cost grows sublinear with the row count. A bucket of 8192
was measured too and is slower than two 4096 executions, so the ladder stops at
4096.

The runtime does not scale smoothly across shapes. For square-ish filters with
`k >= 4096` and `n` below `2 * k`, a bucket of 2048 costs 1.7x to 2x more per
row than a bucket of 1024, while wide filters such as 4096x11008 prefer 2048.
Measured on MT6899:

| filter | bucket 1024 | bucket 2048 |
| --- | --- | --- |
| 4096x4096 | 36 ms per 1024 rows | 127 ms per 2048 rows |
| 11008x4096 | 73 ms per 1024 rows | 291 ms per 2048 rows |
| 4096x11008 | 164 ms per 1024 rows | 156 ms per 2048 rows |

The planner caps those square-ish filters at 1024 and keeps 2048 elsewhere.
Measured alternatives on a 4096x4096 filter with 2048 rows: cap 1024 gives
86 ms, 1536 gives 84 to 90 ms, 768 gives 101 ms, no cap gives 127 ms.
`GGML_NEURON_TILE_CAP` changes the cap and `GGML_NEURON_NO_TILE_HEURISTIC=1`
disables it.

Each execution worker owns one input and one output staging buffer, so buffers
are shared across weights instead of being copied per compiled graph. The
number of slots, and the memory held for staging, follows
`GGML_NEURON_EXEC_THREADS`. Activations are converted with NEON instructions; a
2048x2048 tile converts in 1.5 to 4.6 ms depending on direction and thread
count, against 4.6 and 6.3 ms serial. Conversions are split across
`GGML_NEURON_IO_THREADS` helpers above one million elements.

Nodes are executed by a dependency aware scheduler with
`GGML_NEURON_EXEC_THREADS` workers. Independent matrix multiplications of a
layer, for example query/key/value or gate/up, run at the same time, and the
MDLA overlaps them. Results are numerically identical to a serial run.

`NeuronExecution` keeps the buffers from `setInput` and `setOutput`, so the
backend only binds them again when the staging pointer changes. The data is read
at compute time, so the cached binding stays valid.

## Compilation and cache

Weights stay in host memory. The first prefill for a weight and bucket converts
the weight to FP16 or INT8, compiles it, and then frees the temporary buffer.
Compiled graphs are cached in memory and on disk:

```text
$GGML_NEURON_CACHE_DIR, $XDG_CACHE_HOME/ggml-neuron, or $HOME/.cache/ggml-neuron
```

The disk token is a 32 byte hash over the tensor name, shape, bucket, precision,
tensor type, runtime version, and full weight bytes. The hash runs at several
GB/s so model load is not dominated by hashing. Tokens from earlier backend
revisions do not collide, but stale entries stay on disk; remove the cache
directory after an upgrade to reclaim the space.

Compilation is the slowest part of a cold run. The backend scans the whole
graph before the first node runs and compiles all filters in parallel with
`GGML_NEURON_COMPILE_THREADS` workers. `GGML_NEURON_COMPILE_BUDGET_MB` limits
the temporary memory of the conversions; a filter larger than the budget runs
alone. The first compilation of a process stays on the calling thread, because
the runtime initializes global state there and concurrent first compilations
abort inside the runtime.

With 16 filters of 2048x2048 and a cold cache, the first graph took 7156 ms with
one compile thread and 2511 ms with six.

## Precision

FP16 is the default and matches the device math best.

INT8 uses per-output-channel symmetric weights and per-tensor signed
activations:

```sh
GGML_NEURON_PRECISION=int8 llama-app ...
```

This runtime rejects per-channel quantization on the output operand, so the
whole output tile shares one scale. The backend derives that scale from the norm
of each filter row, which keeps the int8 result inside the accumulator range.

The activation scale is fixed at compile time, so the backend normalizes every
batch to the full int8 range before quantizing and divides the gain out of the
result. Without that step a batch whose range differs from
`GGML_NEURON_INT8_ACT_SCALE` either clips or uses a few quantization levels:
the relative error drops from 3.9% to 1.0% on MT6899.

INT8 is still not accurate enough for generation. On MT6899 with
stories15M-q4_0 and four chunks the perplexity is 145.3 on the CPU, 145.6 with
FP16 and 1530 with INT8. The output operand alone loses about 1% because the
accumulator range is covered by 8 bits. Treat INT8 as experimental until there
is a real quantization pipeline.

INT8 is faster on compute bound shapes: 2.9x on a 7B feed forward matrix
(k=4096, n=11008, 2048 rows) and about 1.1x on 2048x2048. Decode stays on the
CPU either way, because int8 weights still move twice the bytes of the q4_K
weights the CPU reads.

The runtime exposes no 4 bit operand type. Its compiler contains int4 weight
quantization (`AsymInt4`, `SymInt4`, `use-int4-wt`), but that belongs to the
TFLite delegate flow: the NNAPI extension API has no registered int4 type, and
`MTKNN_ADAPTER_COMPILER_OPTIONS` does not change the result.

## Memory

Every compiled network keeps a private copy of its filter, so a model needs
about twice its parameter count in bytes as FP16 networks. The planner stops
claiming filters once the next one would not fit the budget, and the rest of the
model keeps running on the CPU.

The default budget is 30% of `MemAvailable` at the first graph, which leaves
room for the model, the runtime scratch space and the rest of the system.
`GGML_NEURON_MEMORY_BUDGET_MB` overrides it and `0` disables the limit.

On MT6899 with qwen3.5-4B IQ4_NL the budget decides how much of the model can
run on the MDLA:

| budget | filters compiled | prompt 64 t/s |
| --- | --- | --- |
| off | fails at layer 11 | - |
| 1536 MiB | 1.5 GiB | 14.4 |
| default (about 1600 MiB) | 1.7 GiB | 18.3 |

Without the limit the compilation of filter 12 runs the process out of memory
and the whole graph fails.

## Environment variables

```text
GGML_NEURON_LIBRARY            adapter library name or path
GGML_NEURON_PRECISION          f16 (default) or int8
GGML_NEURON_INT8_ACT_SCALE     fixed activation scale for int8
GGML_NEURON_DEVICE             device name substring, default mdla, auto for the default device
GGML_NEURON_CACHE_DIR          compilation cache directory
GGML_NEURON_NO_CACHE           disable the compilation cache
GGML_NEURON_MAX_M              largest compiled bucket, up to 4096, default 4096
GGML_NEURON_IO_LIMIT_MB        staging buffer size limit, default 64
GGML_NEURON_COMPILE_THREADS    parallel compilations, default 6
GGML_NEURON_COMPILE_BUDGET_MB  temporary memory for compilations, default 1024
GGML_NEURON_IO_THREADS         helpers for activation conversion, default 2
GGML_NEURON_EXEC_THREADS       concurrent MDLA executions, default 2
GGML_NEURON_MEMORY_BUDGET_MB   limit for compiled filters, default 30% of MemAvailable, 0 for no limit
GGML_NEURON_NO_TILE_HEURISTIC  keep the full bucket for square-ish large filters
GGML_NEURON_TILE_CAP           bucket cap for those filters, default 1024
GGML_DISABLE_NEURON            disable static registration
```

## Measured performance

MT6899 (Dimensity 8500), MDLA, FP16 filters, m=2048, warm compilation cache.
Numbers are the best of several runs because the device clock is noisy.

| workload | old fixed buckets | bucket ladder |
| --- | --- | --- |
| 8 filters of 2048x2048 | 786 to 810 ms | 191 to 281 ms |
| one filter k=4096, n=11008 (7B feed forward) | 581 ms (318 GFLOPS) | 218 ms (847 GFLOPS) |

Compilation of 8 filters of 2048x2048 with a cold cache took 8821 ms with one
compile thread and 3172 ms with six.

Fusing two filters that share the input into one network, the gate and up pair
of a feed forward block, runs 1.55x to 1.8x faster than two networks when the
staging buffers are bound on every call. With the binding cache that advantage
disappears: 79 to 83 t/s against 70 to 88 t/s on TinyLlama pp512, and the
perplexity is 6.7221 against 6.6446. The fused path is not enabled.

A graph with 14 matrix multiplications over two layers, k=n=2048 and m=2048,
took 578 ms with one execution thread and 278 ms with two.

End to end on MT6899 with `llama-bench`, TinyLlama-1.1B Q4_K_M, 8 threads and a
warm cache. All 22 layers fit the MDLA (1.1 GB of compiled networks), so the
only CPU work left is attention and the output layer.

| test | CPU | Neuron | ratio |
| --- | --- | --- | --- |
| pp512 | 94.9 and 81.9 t/s | 99.0 and 94.8 t/s | 1.04 to 1.16 |
| pp2048 | 45.2 and 37.0 t/s | 49.5 and 44.7 t/s | 1.10 to 1.21 |
| tg64 | about equal | | 1.0 |

The pairs are measured back to back. The spread comes from the CPU side: a
sustained run throttles it by up to 40% while the MDLA clock holds, so the ratio
depends on the thermal state, not only on the batch size.

A graph call carries one or two matrix multiplications, so the per call setup
dominates at short batches. Binding the staging buffers on every call cost about
5 ms per matrix multiplication, which alone was the difference between 0.92 and
1.10 at 512 rows.

The same test with qwen3.5-4B IQ4_NL does not fit: the FP16 networks need about
8.7 GB and only 5 to 6 GB are free, so the memory budget leaves part of the
model on the CPU and the prompt speed stays below the CPU.

## Tests

```sh
test-backend-ops test -b Neuron -o MUL_MAT -p 'm=100,n=33'
test-backend-ops test -b Neuron -o MUL_MAT -p 'q4_K.*m=48'
```

Only 2D cases with at least 16 rows are claimed. The filter must be a constant
leaf tensor, because it is converted and compiled once. Batched, `MUL_MAT_ID`,
and matmuls with a computed left operand stay on the CPU.

Filters with more than 32768 columns or more than 128M elements stay on the CPU
too. The FP16 copy of such a filter alone reaches gigabytes; the 248320 column
output layer of a 4B model would need 1.27 GB for one graph.

A 32000 column output layer of a 1B model still fits and runs 7x faster than the
CPU (124 ms against about 900 ms for 512 rows). Generation only asks for the
last token, so this shows up in scoring runs that compute every position, like
`llama-perplexity`: 33 s against 34 s for four chunks of TinyLlama-1.1B.

## Vendor extension operators

The adapter exports the NNAPI extension entry points
(`NeuronModel_addOperationExtension`, `NeuronModel_getExtensionOperationType`,
`NeuronModel_getExtensionOperandType`, `NeuronDevice_getExtensionSupport`), and
its strings list extension operators such as `MTKEXT_SOFTMAX`,
`MTKEXT_BATCH_MATMUL` and `MTKEXT_CONV_2D`.

The public NeuroPilot documentation explains why they are out of reach: the
`MTKEXT_` operators are TFLite custom operators emitted by MediaTek's converter,
not NNAPI extension operations, and they only run through the TFLite path with
`NeuronDelegate` from NeuroPilot 5.0 onwards. `NeuronModel_getExtensionOperationType`
answers with an error for `MTKEXT_SOFTMAX` and `MTKEXT_BATCH_MATMUL` for every one
of the 9227 identifier shaped strings in the library, which matches that reading.

The same documentation describes "post-training dynamic quantization": weights
are quantized ahead of time and the activation range is taken from the current
batch. That is what the INT8 path here does since the per batch scaling was
added.

Attention therefore stays on the CPU. That bounds the speedup: the backend owns
about 40% of a 512 token prefill of TinyLlama-1.1B and the rest is CPU work,
so an infinitely fast MDLA would still only reach 1.6x.

## Limitations

- On this device the adapter lives in `/system_ext/lib64`, which is not in the
  linker path of every process. Add that directory to `LD_LIBRARY_PATH` and let
  the backend load the adapter by bare name. Pointing `GGML_NEURON_LIBRARY` at
  the absolute path crashed inside the adapter during load in a llama.cpp
  process.
- In this proot-distro the adapter aborts inside `NeuronCompilation_finish`
  with `map::at` when the executable lives on the container rootfs (`/root`,
  `/var/tmp`). The same binary copied to `/tmp` (tmpfs) or to the Termux prefix
  works, so run the tools from one of those paths.
- INT8 quality depends on the activation scale. The output quantization is per
  tensor, not per channel.
- Compiled graphs are kept for the lifetime of the backend, one per filter and
  bucket. Removing entries needs an eviction policy and is not implemented.
