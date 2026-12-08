/*
Optional fast CPU matmuls for train_gpt2.c (Apple Silicon fork, see NEON.md).

train_gpt2.c defines the reference matmul_forward() / matmul_backward() and then
includes this header. Depending on compile-time switches, the calls made by
gpt2_forward() / gpt2_backward() are redirected to:

  (default)          the original reference loops, untouched
  -DLLMC_NEON        a packed, register-blocked NEON SGEMM (8x12 micro-kernel),
                     adapted from the neon-gemm project, threaded with OpenMP
  -DLLMC_ACCELERATE  Apple Accelerate cblas_sgemm (reference ceiling)

  -DLLMC_MATMUL_PROFILE  additionally accumulates wall time spent in matmul
                         forward/backward so train_gpt2 can print a breakdown

Shapes (as in train_gpt2.c): inp is (B,T,C), weight is (OC,C), bias is (OC),
out is (B,T,OC). Write BT = B*T. The three products are

  forward:   out     = inp  @ weight^T + bias      (BT x OC) = (BT x C)(C x OC)
  backward:  dinp   += dout @ weight               (BT x C)  = (BT x OC)(OC x C)
             dweight += dout^T @ inp               (OC x C)  = (OC x BT)(BT x C)
             dbias  += column sums of dout

All three are expressed as one strided GEMM, C (+)= op(A) * op(B), where the
transposes are absorbed by the packing routines rather than materialised.
*/
#ifndef LLMC_MATMUL_CPU_H
#define LLMC_MATMUL_CPU_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(LLMC_NEON) && defined(LLMC_ACCELERATE)
#error "choose at most one of LLMC_NEON and LLMC_ACCELERATE"
#endif

// ----------------------------------------------------------------------------
// optional timing of matmul calls (wall clock, summed over calls)

#ifdef LLMC_MATMUL_PROFILE
static double matmul_prof_fwd_ms = 0.0;
static double matmul_prof_bwd_ms = 0.0;
static inline double matmul_prof_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
#endif

// ----------------------------------------------------------------------------
// NEON path

#ifdef LLMC_NEON
#include <arm_neon.h>
#ifdef OMP
#include <omp.h>
#endif

/*
Register block: the micro-kernel keeps an MR x NR tile of C in 24 NEON
registers (8 rows x 3 vectors of 4), plus 2 for A and 3 for B.
Cache blocks (Goto/BLIS naming): a KC x NR panel of packed B (12 KiB) lives in
L1, an MC x KC block of packed A (128 KiB) in L2.
*/
#define NG_MR 8
#define NG_NR 12
#define NG_KC 256
#define NG_MC 128
#define NG_NC 1536

static inline int ng_imin(int a, int b) { return a < b ? a : b; }

/*
A strided matrix view: element (i, j) is at p[i*rs + j*cs]. A row-major matrix
has cs == 1; its transpose is the same memory with rs and cs swapped.
*/
typedef struct { const float* p; long rs; long cs; } ng_view;

/*
Pack an mc x kc block of A into MR-row micro-panels, column-major within a
panel: for each p the MR values A(ir..ir+7, p) are contiguous. Rows past mc
are zero-padded so the kernel never needs bounds checks.
*/
static void ng_pack_A(int mc, int kc, ng_view A, float* restrict Ap) {
    for (int ir = 0; ir < mc; ir += NG_MR) {
        const int mr = ng_imin(NG_MR, mc - ir);
        float* restrict dst = Ap + (long)ir * kc;
        if (mr == NG_MR && A.rs == 1) {
            // transposed source (e.g. dout^T): the 8 values we need per p are
            // already contiguous in memory, two vector loads
            for (int p = 0; p < kc; p++) {
                const float* src = A.p + ir + (long)p * A.cs;
                vst1q_f32(dst + (long)p * NG_MR, vld1q_f32(src));
                vst1q_f32(dst + (long)p * NG_MR + 4, vld1q_f32(src + 4));
            }
            continue;
        }
        for (int i = 0; i < mr; i++) {
            const float* src = A.p + (long)(ir + i) * A.rs;
            for (int p = 0; p < kc; p++) {
                dst[(long)p * NG_MR + i] = src[(long)p * A.cs];
            }
        }
        for (int i = mr; i < NG_MR; i++) {
            for (int p = 0; p < kc; p++) { dst[(long)p * NG_MR + i] = 0.0f; }
        }
    }
}

/*
Pack a kc x nc block of B into NR-column micro-panels, row-major within a
panel: for each p the NR values B(p, jr..jr+11) are contiguous. Columns past
nc are zero-padded. When B is a transposed view (weight^T in the forward pass)
this is where the transpose happens, once per block, for free in practice.
*/
static void ng_pack_B(int kc, int nc, ng_view B, float* restrict Bp) {
    for (int jr = 0; jr < nc; jr += NG_NR) {
        const int nr = ng_imin(NG_NR, nc - jr);
        float* restrict dst = Bp + (long)jr * kc;
        if (B.cs == 1) {
            for (int p = 0; p < kc; p++) {
                const float* src = B.p + (long)p * B.rs + jr;
                if (nr == NG_NR) {
                    vst1q_f32(dst + 0, vld1q_f32(src + 0));
                    vst1q_f32(dst + 4, vld1q_f32(src + 4));
                    vst1q_f32(dst + 8, vld1q_f32(src + 8));
                } else {
                    int j = 0;
                    for (; j < nr; j++) { dst[j] = src[j]; }
                    for (; j < NG_NR; j++) { dst[j] = 0.0f; }
                }
                dst += NG_NR;
            }
        } else {
            // general / transposed source: walk each column of B (a contiguous
            // row of weight when rs == 1) and scatter it into the panel
            for (int j = 0; j < nr; j++) {
                const float* src = B.p + (long)(jr + j) * B.cs;
                for (int p = 0; p < kc; p++) { dst[(long)p * NG_NR + j] = src[(long)p * B.rs]; }
            }
            for (int j = nr; j < NG_NR; j++) {
                for (int p = 0; p < kc; p++) { dst[(long)p * NG_NR + j] = 0.0f; }
            }
        }
    }
}

/*
The micro-kernel: C[0:8, 0:12] (+)= Ap(8 x kc) * Bp(kc x 12).
Each step p is an outer product of an 8-vector of A and a 12-vector of B:
24 FMAs x 4 lanes = 96 multiply-adds from 5 vector loads. vfmaq_laneq_f32(acc,
b, a, L) computes acc + b * a[L], broadcasting lane L inside the FMA.
*/
static inline void ng_kernel_8x12(int kc, const float* restrict a, const float* restrict b,
                                  float* restrict c, long ldc, int accumulate) {
    float32x4_t acc[NG_MR][3];
    if (accumulate) {
        for (int i = 0; i < NG_MR; i++)
            for (int v = 0; v < 3; v++) acc[i][v] = vld1q_f32(c + i * ldc + 4 * v);
    } else {
        for (int i = 0; i < NG_MR; i++)
            for (int v = 0; v < 3; v++) acc[i][v] = vdupq_n_f32(0.0f);
    }
    for (int p = 0; p < kc; p++) {
        const float32x4_t a_lo = vld1q_f32(a);
        const float32x4_t a_hi = vld1q_f32(a + 4);
        const float32x4_t b0 = vld1q_f32(b);
        const float32x4_t b1 = vld1q_f32(b + 4);
        const float32x4_t b2 = vld1q_f32(b + 8);
#define NG_FMA_ROW(i, areg, lane)                                \
        acc[i][0] = vfmaq_laneq_f32(acc[i][0], b0, areg, lane);  \
        acc[i][1] = vfmaq_laneq_f32(acc[i][1], b1, areg, lane);  \
        acc[i][2] = vfmaq_laneq_f32(acc[i][2], b2, areg, lane);
        NG_FMA_ROW(0, a_lo, 0)
        NG_FMA_ROW(1, a_lo, 1)
        NG_FMA_ROW(2, a_lo, 2)
        NG_FMA_ROW(3, a_lo, 3)
        NG_FMA_ROW(4, a_hi, 0)
        NG_FMA_ROW(5, a_hi, 1)
        NG_FMA_ROW(6, a_hi, 2)
        NG_FMA_ROW(7, a_hi, 3)
#undef NG_FMA_ROW
        a += NG_MR;
        b += NG_NR;
    }
    for (int i = 0; i < NG_MR; i++)
        for (int v = 0; v < 3; v++) vst1q_f32(c + i * ldc + 4 * v, acc[i][v]);
}

// partial tiles at the matrix edge go through a scratch tile so the kernel
// never reads or writes outside C
static void ng_micro_tile(int kc, const float* a, const float* b, float* c, long ldc,
                          int mr, int nr, int accumulate) {
    if (mr == NG_MR && nr == NG_NR) {
        ng_kernel_8x12(kc, a, b, c, ldc, accumulate);
        return;
    }
    float tmp[NG_MR * NG_NR];
    memset(tmp, 0, sizeof(tmp));
    if (accumulate) {
        for (int i = 0; i < mr; i++) memcpy(tmp + i * NG_NR, c + i * ldc, sizeof(float) * nr);
    }
    ng_kernel_8x12(kc, a, b, tmp, NG_NR, accumulate);
    for (int i = 0; i < mr; i++) memcpy(c + i * ldc, tmp + i * NG_NR, sizeof(float) * nr);
}

// per-thread packing buffers, allocated on first use and reused for the life
// of the (OpenMP pool) thread, so no allocation happens inside the training loop
typedef struct { float* Ap; float* Bp; } ng_workspace;
static _Thread_local ng_workspace ng_ws = { NULL, NULL };

static ng_workspace* ng_get_workspace(void) {
    if (ng_ws.Ap == NULL) {
        // 128-byte alignment = one Apple Silicon cache line; sizes are multiples of 128
        ng_ws.Ap = (float*)aligned_alloc(128, sizeof(float) * NG_MC * NG_KC);
        ng_ws.Bp = (float*)aligned_alloc(128, sizeof(float) * NG_KC * NG_NC);
        if (ng_ws.Ap == NULL || ng_ws.Bp == NULL) {
            fprintf(stderr, "matmul_cpu: out of memory for packing buffers\n");
            exit(EXIT_FAILURE);
        }
    }
    return &ng_ws;
}

/*
Single-threaded strided GEMM over one block of C (row-major, leading dim ldc):
  C = A*B (accumulate == 0) or C += A*B (accumulate == 1), A is M x K, B is K x N.
The five Goto/BLIS loops around the micro-kernel.
*/
static void ng_gemm_block(int M, int N, int K, ng_view A, ng_view B,
                          float* C, long ldc, int accumulate) {
    if (M <= 0 || N <= 0) { return; }
    if (K <= 0) {
        if (!accumulate) {
            for (int i = 0; i < M; i++) memset(C + (long)i * ldc, 0, sizeof(float) * N);
        }
        return;
    }
    ng_workspace* ws = ng_get_workspace();
    for (int jc = 0; jc < N; jc += NG_NC) {
        const int nc = ng_imin(NG_NC, N - jc);
        for (int pc = 0; pc < K; pc += NG_KC) {
            const int kc = ng_imin(NG_KC, K - pc);
            // the first K-block overwrites C (unless accumulating), later ones add
            const int acc = accumulate || pc > 0;
            ng_view Bblk = { B.p + (long)pc * B.rs + (long)jc * B.cs, B.rs, B.cs };
            ng_pack_B(kc, nc, Bblk, ws->Bp);
            for (int ic = 0; ic < M; ic += NG_MC) {
                const int mc = ng_imin(NG_MC, M - ic);
                ng_view Ablk = { A.p + (long)ic * A.rs + (long)pc * A.cs, A.rs, A.cs };
                ng_pack_A(mc, kc, Ablk, ws->Ap);
                for (int jr = 0; jr < nc; jr += NG_NR) {
                    const int nr = ng_imin(NG_NR, nc - jr);
                    for (int ir = 0; ir < mc; ir += NG_MR) {
                        const int mr = ng_imin(NG_MR, mc - ir);
                        ng_micro_tile(kc, ws->Ap + (long)ir * kc, ws->Bp + (long)jr * kc,
                                      C + (long)(ic + ir) * ldc + jc + jr, ldc,
                                      mr, nr, acc);
                    }
                }
            }
        }
    }
}

/*
Threaded driver. C is cut into strips along its larger dimension and the strips
are handed out dynamically (OpenMP schedule(dynamic) plays the role of
neon-gemm's atomic work queue), so the faster P-cores simply take more strips
than the E-cores. Each strip is an independent GEMM writing disjoint parts of
C, so no locks. The operand not being split is re-packed once per strip; strips
are kept at least 48 wide so that redundant packing stays a few % of the FLOPs.
In llm.c the batch dimension BT is small (256 at B=4,T=64) while OC can be 50304
(the LM head), which is why splitting by columns as well as rows matters here.
*/
static void ng_gemm(int M, int N, int K, ng_view A, ng_view B,
                    float* C, long ldc, int accumulate) {
    int nthreads = 1;
#ifdef OMP
    nthreads = omp_get_max_threads();
#endif
    const int split_cols = N > M;
    const int dim = split_cols ? N : M;
    const int align = split_cols ? NG_NR : NG_MR;
    int chunk = (dim + 4 * nthreads - 1) / (4 * nthreads); // ~4 strips per thread
    chunk = (chunk + align - 1) / align * align;
    if (chunk < 48) { chunk = 48; }
    const int nstrips = (dim + chunk - 1) / chunk;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < nstrips; s++) {
        const int start = s * chunk;
        const int len = ng_imin(chunk, dim - start);
        if (split_cols) {
            ng_view Bs = { B.p + (long)start * B.cs, B.rs, B.cs };
            ng_gemm_block(M, len, K, A, Bs, C + start, ldc, accumulate);
        } else {
            ng_view As = { A.p + (long)start * A.rs, A.rs, A.cs };
            ng_gemm_block(len, N, K, As, B, C + (long)start * ldc, ldc, accumulate);
        }
    }
}

void matmul_forward_neon(float* out,
                         const float* inp, const float* weight, const float* bias,
                         int B, int T, int C, int OC) {
    const int BT = B * T;
    if (bias != NULL) {
        // start from the bias and accumulate the product on top of it
        #pragma omp parallel for
        for (int bt = 0; bt < BT; bt++) { memcpy(out + (long)bt * OC, bias, sizeof(float) * OC); }
    }
    ng_view A  = { inp, C, 1 };     // inp (BT x C), row-major
    ng_view Bw = { weight, 1, C };  // weight^T (C x OC): element (c, o) = weight[o*C + c]
    ng_gemm(BT, OC, C, A, Bw, out, OC, bias != NULL);
}

void matmul_backward_neon(float* dinp, float* dweight, float* dbias,
                          const float* dout, const float* inp, const float* weight,
                          int B, int T, int C, int OC) {
    const int BT = B * T;
    // dinp (BT x C) += dout (BT x OC) @ weight (OC x C)
    ng_view dO = { dout, OC, 1 };
    ng_view W  = { weight, C, 1 };
    ng_gemm(BT, C, OC, dO, W, dinp, C, 1);
    // dweight (OC x C) += dout^T (OC x BT) @ inp (BT x C)
    ng_view dOt = { dout, 1, OC };  // element (o, bt) = dout[bt*OC + o]
    ng_view X   = { inp, C, 1 };
    ng_gemm(OC, C, BT, dOt, X, dweight, C, 1);
    // dbias (OC) += column sums of dout, parallel over chunks of OC, same
    // summation order over bt as the reference so results match bit for bit
    if (dbias != NULL) {
        const int OCB = 256;
        #pragma omp parallel for
        for (int o0 = 0; o0 < OC; o0 += OCB) {
            const int o1 = ng_imin(OC, o0 + OCB);
            for (int bt = 0; bt < BT; bt++) {
                const float* row = dout + (long)bt * OC;
                for (int o = o0; o < o1; o++) { dbias[o] += row[o]; }
            }
        }
    }
}
#endif // LLMC_NEON

// ----------------------------------------------------------------------------
// Accelerate path (cblas_sgemm), the reference ceiling

#ifdef LLMC_ACCELERATE
#include <Accelerate/Accelerate.h>

void matmul_forward_accelerate(float* out,
                               const float* inp, const float* weight, const float* bias,
                               int B, int T, int C, int OC) {
    const int BT = B * T;
    if (bias != NULL) {
        for (int bt = 0; bt < BT; bt++) { memcpy(out + (long)bt * OC, bias, sizeof(float) * OC); }
    }
    // out (BT x OC) = inp (BT x C) @ weight^T (C x OC) [+ out]
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, BT, OC, C,
                1.0f, inp, C, weight, C, bias != NULL ? 1.0f : 0.0f, out, OC);
}

void matmul_backward_accelerate(float* dinp, float* dweight, float* dbias,
                                const float* dout, const float* inp, const float* weight,
                                int B, int T, int C, int OC) {
    const int BT = B * T;
    // dinp (BT x C) += dout (BT x OC) @ weight (OC x C)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, BT, C, OC,
                1.0f, dout, OC, weight, C, 1.0f, dinp, C);
    // dweight (OC x C) += dout^T (OC x BT) @ inp (BT x C)
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, OC, C, BT,
                1.0f, dout, OC, inp, C, 1.0f, dweight, C);
    if (dbias != NULL) {
        for (int bt = 0; bt < BT; bt++) {
            const float* row = dout + (long)bt * OC;
            for (int o = 0; o < OC; o++) { dbias[o] += row[o]; }
        }
    }
}
#endif // LLMC_ACCELERATE

// ----------------------------------------------------------------------------
// dispatch: pick the implementation at compile time, optionally time it.
// With none of the switches defined nothing below is compiled and train_gpt2.c
// calls its original functions directly.

#if defined(LLMC_NEON) || defined(LLMC_ACCELERATE) || defined(LLMC_MATMUL_PROFILE)
void matmul_forward_dispatch(float* out,
                             const float* inp, const float* weight, const float* bias,
                             int B, int T, int C, int OC) {
#ifdef LLMC_MATMUL_PROFILE
    double t0 = matmul_prof_now_ms();
#endif
#if defined(LLMC_NEON)
    matmul_forward_neon(out, inp, weight, bias, B, T, C, OC);
#elif defined(LLMC_ACCELERATE)
    matmul_forward_accelerate(out, inp, weight, bias, B, T, C, OC);
#else
    matmul_forward(out, inp, weight, bias, B, T, C, OC);
#endif
#ifdef LLMC_MATMUL_PROFILE
    matmul_prof_fwd_ms += matmul_prof_now_ms() - t0;
#endif
}

void matmul_backward_dispatch(float* dinp, float* dweight, float* dbias,
                              const float* dout, const float* inp, const float* weight,
                              int B, int T, int C, int OC) {
#ifdef LLMC_MATMUL_PROFILE
    double t0 = matmul_prof_now_ms();
#endif
#if defined(LLMC_NEON)
    matmul_backward_neon(dinp, dweight, dbias, dout, inp, weight, B, T, C, OC);
#elif defined(LLMC_ACCELERATE)
    matmul_backward_accelerate(dinp, dweight, dbias, dout, inp, weight, B, T, C, OC);
#else
    matmul_backward(dinp, dweight, dbias, dout, inp, weight, B, T, C, OC);
#endif
#ifdef LLMC_MATMUL_PROFILE
    matmul_prof_bwd_ms += matmul_prof_now_ms() - t0;
#endif
}

// From here on, calls written as matmul_forward(...) in the model code go to
// the dispatchers. Because these are function-like macros, the original
// reference functions stay reachable as (matmul_forward)(...), which the
// unit test (dev/test/test_matmul_cpu.c) uses as its ground truth.
#define matmul_forward(...) matmul_forward_dispatch(__VA_ARGS__)
#define matmul_backward(...) matmul_backward_dispatch(__VA_ARGS__)
#endif

#endif // LLMC_MATMUL_CPU_H
