# Apple Silicon NEON matmuls for the CPU trainer

This fork adds an optional fast path for the matrix multiplies in the CPU
reference trainer, [train_gpt2.c](train_gpt2.c), aimed at Apple Silicon. The
original code is unchanged and remains the default build. Two switches select
an alternative implementation at compile time:

| build | matmuls run on |
|---|---|
| `make train_gpt2` | the original reference loops (unchanged) |
| `make train_gpt2 NEON=1` | a packed, register-blocked NEON SGEMM (8x12 micro-kernel), threaded with OpenMP |
| `make train_gpt2 ACCELERATE=1` | Apple Accelerate `cblas_sgemm`, kept as the reference ceiling |

The NEON kernel is adapted from my own SGEMM project,
[neon-gemm](https://github.com/Developer1010x/neon-gemm) (packed panels,
`vfmaq_laneq_f32` 8x12 micro-kernel, dynamic work queue). Here it has been
generalised to strided operands so that the transposes in llm.c's layers are
absorbed by the packing step.

## What changed

- [llmc/matmul_cpu.h](llmc/matmul_cpu.h) (new): the NEON GEMM, the
  Accelerate wrappers, and a small dispatcher. With neither switch defined it
  compiles to nothing.
- [train_gpt2.c](train_gpt2.c): one `#include` after the original
  `matmul_backward`, and a few `#ifdef LLMC_MATMUL_PROFILE` lines in `main`
  that print a per-step time breakdown. No model code was modified; the
  function-like macros `matmul_forward(...)` / `matmul_backward(...)` route the
  existing call sites to the selected implementation.
- [Makefile](Makefile): `NEON=1`, `ACCELERATE=1`, `PROFILE=1` switches and a
  `test_matmul_cpu` target.
- [dev/test/test_matmul_cpu.c](dev/test/test_matmul_cpu.c) (new): unit test
  comparing the fast path against the original loops.

## Build and run

Prerequisites as for upstream: `./dev/download_starter_pack.sh`, and
`brew install libomp` for OpenMP (the Makefile detects Homebrew's libomp in
`/opt/homebrew/opt/libomp`; without it everything runs single-threaded).

```bash
# correctness against the PyTorch reference (logits, loss, all 16 gradient tensors, 10 steps)
make test_gpt2 NEON=1 && ./test_gpt2
make test_gpt2 ACCELERATE=1 && ./test_gpt2

# matmul unit test on awkward shapes, against the original loops
make test_matmul_cpu NEON=1 && ./test_matmul_cpu

# training, with a per-step breakdown of where the time goes
make train_gpt2 NEON=1 PROFILE=1 && ./train_gpt2
```

Each `make` invocation rebuilds the binary (the targets are phony), so the
switch you pass is the one you get.

## Results

### Conditions

Apple M4 (4 performance + 6 efficiency cores), 24 GB, macOS 26.7.3, AC power,
Low Power Mode off (`pmset -g`: `lowpowermode 0`), Apple clang 21.0.0,
Homebrew libomp 22.1.1, default Makefile flags (`-Ofast -march=native`, OpenMP
on). Workload: the stock `train_gpt2` loop, GPT-2 124M, `B=4, T=64`
(256 tokens per step), 41 training steps on tiny Shakespeare. All builds used
`PROFILE=1` (a few dozen `clock_gettime` calls per step).

Each run started only when no other benchmark was running and the 1-minute
load average was below 2.0 (recorded at 1.64-1.99 at the start of every run).
The load at the end of a run is mostly the trainer's own threads (up to 8.6
for the original, which keeps 10 threads busy for longest). Per run, the figure
is the median step time over steps 1-40 (step 0 is warm-up). Runs were
interleaved original / NEON / Accelerate, four rounds at 10 threads (the
OpenMP default here) and one round at `OMP_NUM_THREADS=4` (P-cores only).

### Step time (10 threads, four runs each)

| matmuls | median ms/step | tokens/s | fastest run | slowest run | speed-up vs original (median) |
|---|---:|---:|---:|---:|---:|
| original loops | 2149.5 | 119.1 | 1823.6 | 4253.8 | 1.0x |
| NEON (this fork) | 852.4 | 300.3 | 846.4 | 866.0 | 2.5x |
| Accelerate | 586.3 | 436.6 | 568.1 | 611.6 | 3.7x |

The original build is much noisier than the others (one run at 4254 ms/step,
two at about 1840): its memory-bound loops are sensitive to whatever else the
memory system and scheduler are doing. Against its best run the NEON build is
2.1x faster and Accelerate 3.1x.

At 4 threads (one run each): original 2734.1, NEON 1032.5, Accelerate
625.0 ms/step. Going from 4 to 10 threads speeds the NEON build up by only
1.2x, which is the efficiency-core effect described under limitations.
Accelerate barely changes because it does not use the OpenMP threads.

### Where the time goes (median of the four 10-thread runs, ms per step)

| matmuls | matmul forward | matmul backward | AdamW update | everything else |
|---|---:|---:|---:|---:|
| original loops | 253.7 | 1181.2 | 86.2 (42.7-121.3) | 636.5 (507.4-966.4) |
| NEON | 139.0 | 269.6 | 37.0 | 406.2 |
| Accelerate | 48.6 | 105.2 | 53.3 (35.3-78.7) | 378.9 |

Ranges in brackets are shown where the four runs disagreed by more than about
10%. The AdamW update is the same code in all three builds; its spread is
run-to-run noise, not an effect of the matmuls.

At about 63 GFLOP of matmul in the forward and 127 GFLOP in the backward per
step, that is roughly:

| matmuls | forward GFLOP/s | backward GFLOP/s |
|---|---:|---:|
| original loops | 249 | 107 |
| NEON | 455 | 469 |
| Accelerate | 1302 | 1203 |

The NEON numbers match the threaded kernel in neon-gemm (about 475-485 GFLOP/s
on square matrices on the same machine). The original backward is 4.4x slower
than the NEON backward, whereas the original forward is only 1.8x slower: the
backward is where the reference code loses most, for the memory-traffic reason
explained below. After the change, "everything else" (non-matmul layers, mostly
single-threaded) is about half of the NEON step and two thirds of the
Accelerate step. A `sample` profile of the NEON build attributes most of it to
`attention_backward` and the GELU forward/backward (`tanhf`, `coshf`), which
run on one thread in the reference trainer.

### Correctness evidence

- `test_gpt2` (logits, loss and all 16 gradient tensors against PyTorch, then
  10 training steps against the PyTorch losses) prints `overall okay: 1` for
  all three builds. Logits max difference: 1.31e-3 original, 7.78e-4 NEON,
  7.78e-4 Accelerate (tolerance 1e-2).
- `test_matmul_cpu` passes for NEON and Accelerate on 9 shapes x with/without
  bias (from `1x1x1x1` up to the real `qkv` layer `256x768x2304`). The
  backward results (`dinp`, `dweight`, `dbias`) come out bit-identical to the
  original loops (max difference 0), because both accumulate over the reduction
  dimension in the same order with fused multiply-adds. The forward differs by
  at most 6.5e-5, because the compiler reassociates the original's reduction
  under `-Ofast`. To check that the test can fail, I broke the NEON backward on
  purpose (dropped one row of the reduction, and overwrote instead of
  accumulating); it reported 37 failures.
- ASan + UBSan build (`-fsanitize=address,undefined`) of `test_matmul_cpu`
  (NEON and Accelerate) and of `test_gpt2` with NEON: all pass, no reports.
- Training-loss trajectory over the 41 training steps: in every NEON and
  Accelerate run the train loss differs from the original's by at most 6e-6 at
  any step, the validation loss by at most 3e-6, and every run ends at the same
  step-40 loss, 3.953056. The original itself is run-to-run deterministic (0
  difference across its five runs).

## Limitations

- **CPU only, fp32 only.** This touches the reference CPU trainer, not the CUDA
  code. No bf16/fp16 path.
- **Only the matmuls.** After this change the matmuls are no longer the
  largest cost. The remaining time is in llm.c code that is single-threaded in
  the reference trainer (attention backward, GELU forward/backward, layernorm,
  the AdamW update and so on); see the profile above. Parallelising those is a
  separate, easy change that I deliberately left out to keep this diff about
  the matmuls.
- **Efficiency cores.** The M4 has 4 performance and 6 efficiency cores. The
  dynamic schedule lets the P-cores take more strips, but the E-cores add much
  less than their count suggests, and macOS offers no hard core pinning, so
  run-to-run variation is a few percent.
- **Accelerate is not a fair NEON comparison.** On M-series chips
  `cblas_sgemm` runs on Apple's matrix coprocessor (AMX on earlier chips, SME
  on M4), a separate outer-product unit with far more throughput than the NEON
  pipes. It is included as the ceiling for what this machine can do, not as a
  kernel to beat with NEON.
- **Packing is repeated per strip.** Each OpenMP strip packs the operand it
  does not own; strips are kept at least 48 rows/columns wide so this stays a
  few per cent of the work, but a production BLAS packs once into a shared
  buffer.
- **Small batch.** The default `B=4, T=64` gives only 256 rows, so the
  activation side of every GEMM is thin; larger `B*T` would raise the
  arithmetic intensity and the NEON/Accelerate gap would change.

---

## Explained

### How the matmul maps onto llm.c's layers

Every linear layer in GPT-2 is `out = inp @ weight^T + bias`, with
`inp` of shape `(B,T,C)`, `weight` of shape `(OC,C)` and `out` of shape
`(B,T,OC)`. Flattening batch and time gives a plain GEMM of
`(BT x C) @ (C x OC)`. Per transformer block there are four:

| layer | C -> OC | GFLOP (forward, BT=256) |
|---|---|---:|
| `qkv` (attention input projection) | 768 -> 2304 | 0.91 |
| `attproj` (attention output projection) | 768 -> 768 | 0.30 |
| `fc` (MLP up) | 768 -> 3072 | 1.21 |
| `fcproj` (MLP down) | 3072 -> 768 | 1.21 |

That is 3.6 GFLOP per block, 43.5 GFLOP for 12 blocks, plus 19.8 GFLOP for the
LM head (`768 -> 50304`, tied to the token embedding `wte`). The forward pass
is about 63 GFLOP of matmul per step at `B=4, T=64`, and a full training step
about 190 GFLOP. The attention scores (`Q @ K^T`, `att @ V`) are separate,
small loops in `attention_forward` and are not routed through these matmuls.

### Why the backward pass dominates

For each forward GEMM the backward pass needs two GEMMs of the same size:

- `dinp += dout @ weight` (`(BT x OC) @ (OC x C)`), to keep propagating the
  gradient to earlier layers;
- `dweight += dout^T @ inp` (`(OC x BT) @ (BT x C)`), the gradient you
  actually update the parameters with;
- plus `dbias += sum over BT of dout`, which is cheap.

So the backward is 2x the forward's FLOPs by construction. In the reference
code it is worse than 2x in time, because its loops are memory-bound: the
`dinp` loop streams the whole weight matrix once per row of `BT` (for the LM
head that is a 154 MB matrix, far larger than any cache, read 256 times per
step), and the `dweight` loop walks every activation row once per output
channel while reading `dout` with a stride of `OC` floats. A packed GEMM reads
each operand block once into cache and then does all the arithmetic it can on
it, which is the whole game.

### How packing absorbs the transpose

The GEMM here is written over strided views: element `(i,j)` of a view is
`p[i*rs + j*cs]`. A row-major matrix has `cs = 1`; its transpose is the same
memory with `rs` and `cs` swapped, so no data is moved to "transpose" it.

The Goto/BLIS algorithm copies blocks of `A` and `B` into small contiguous
buffers before the micro-kernel runs, in exactly the order the kernel reads
them (8-row panels of `A`, 12-column panels of `B`). Since we copy anyway,
the copy can read from any layout. In the forward pass `B = weight^T`, so
`pack_B` walks along a row of `weight` (contiguous) and scatters it into a
column of the panel. In `dweight` the left operand is `dout^T`, and the 8
values `pack_A` needs for each step are already adjacent in memory, so it is
two vector loads. After packing, the micro-kernel cannot tell which operands
were transposed. The transpose cost is paid once per block, inside a copy we
were doing for cache reasons anyway.

### Why split by columns as well as rows

neon-gemm split `C` into row strips. In llm.c the row dimension is `BT = 256`,
while `OC` can be 50304. Splitting 256 rows over 10 threads gives tiny strips
that each re-pack the entire weight matrix. So the driver here splits along
whichever dimension of `C` is larger, and hands strips out through an OpenMP
`schedule(dynamic, 1)` loop, which is the same idea as neon-gemm's atomic
work queue (faster cores simply take more strips). Using OpenMP rather than
a separate pthread pool also means the matmuls share the thread pool the
rest of llm.c already uses, instead of oversubscribing the cores.

### The micro-kernel in one paragraph

The kernel keeps an 8x12 tile of `C` in 24 of the 32 NEON registers. Each step
loads 8 values of `A` (2 registers) and 12 of `B` (3 registers) and issues 24
`vfmaq_laneq_f32` instructions, each multiplying a 4-wide slice of `B` by one
lane of `A` and adding into an accumulator: 96 multiply-adds per 5 loads. That
ratio is what moves the kernel from memory-bound to compute-bound.

### Interview questions

1. **Why does the backward pass of a linear layer cost about twice the
   forward?**
   Because it needs two GEMMs of the same size, one for the input gradient
   (`dout @ W`) and one for the weight gradient (`dout^T @ X`). The bias
   gradient is a cheap reduction.

2. **Your forward computes `X @ W^T` with `W` stored `(out, in)`. Do you need
   to transpose `W` first?**
   No. Packing copies blocks of `W` into a kernel-friendly layout anyway, so
   it reads `W` along its contiguous rows and writes them as panel columns. A
   separate transpose would cost an extra full pass over memory for nothing.

3. **What is packing for, besides absorbing transposes?**
   It turns strided reads into perfectly sequential ones (good for the
   prefetcher and TLB), avoids cache-set conflicts from power-of-two leading
   dimensions, and zero-pads edge tiles so the inner kernel needs no bounds
   checks.

4. **Why an 8x12 register tile?**
   It uses 24 accumulator registers plus 5 for operands, out of 32, and gives
   96 FMAs per 5 loads. A bigger tile would spill registers; a smaller one
   would do fewer FMAs per load and be limited by load bandwidth.

5. **How did you make sure the fast path is correct?**
   Three layers: a unit test against the original loops on odd shapes (sizes
   not divisible by the tile or the K-block, with and without bias, with
   non-zero gradient buffers to check accumulation), checked once with a
   deliberately broken backward to prove the test can fail; `test_gpt2`, which
   compares logits, loss and all 16 gradient tensors with PyTorch and runs 10
   training steps; and an ASan/UBSan build of both.

6. **Why is Accelerate so much faster than your NEON kernel?**
   It is not using NEON. On Apple Silicon `cblas_sgemm` runs on the matrix
   coprocessor (AMX, exposed as SME on M4), a dedicated outer-product unit.
   NEON is capped by the per-core FMA pipes.

7. **After speeding up the matmuls, the step only got about two to three times
   faster. Why?**
   Amdahl's law. Once the matmuls are fast, the remaining time is the
   single-threaded parts of the reference trainer (attention backward, GELU,
   layernorm, AdamW). The profile line separates matmul time from the rest
   precisely to show this.

8. **How do you deal with performance and efficiency cores?**
   Dynamic scheduling: work is cut into several strips per thread and threads
   pull strips until none are left, so P-cores do more strips than E-cores. A
   static even split would make the P-cores wait for the slowest E-core. I
   also measured 4 threads against 10 to see what the E-cores actually add.
