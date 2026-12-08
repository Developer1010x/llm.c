/*
Unit test for the optional fast CPU matmuls in llmc/matmul_cpu.h.

Compares the selected fast path (NEON or Accelerate) against the original
reference loops in train_gpt2.c on awkward shapes: sizes that are not
multiples of the 8x12 register tile, of the 256 K-block, or of the 8-row
unroll in the reference forward; with and without bias; and with non-zero
gradient buffers to check that the backward accumulates (+=) like the original.

Build and run from the repo root:
  make test_matmul_cpu NEON=1 && ./test_matmul_cpu
  make test_matmul_cpu ACCELERATE=1 && ./test_matmul_cpu
*/
#define TESTING
#include "../../train_gpt2.c"

#if !defined(LLMC_NEON) && !defined(LLMC_ACCELERATE)
#error "build with NEON=1 or ACCELERATE=1 (otherwise there is nothing to compare)"
#endif

// xorshift64* (same generator as train_gpt2.c's random_u32, which is compiled out under TESTING)
static uint64_t test_rng = 42;
static float rand_pm1(void) {
    test_rng ^= test_rng >> 12; test_rng ^= test_rng << 25; test_rng ^= test_rng >> 27;
    unsigned int r = (unsigned int)((test_rng * 0x2545F4914F6CDD1Dull) >> 32);
    return 2.0f * ((r >> 8) / 16777216.0f) - 1.0f;
}
static void fill(float* x, long n) { for (long i = 0; i < n; i++) { x[i] = rand_pm1(); } }

// |a - b| <= atol + rtol*|b|; atol grows with the reduction length because
// both sides round differently when they sum K products in a different order
static int compare(const char* what, const float* got, const float* ref, long n, int K) {
    const float atol = 2e-6f * (float)K, rtol = 1e-5f;
    float maxdiff = 0.0f;
    long bad = 0;
    for (long i = 0; i < n; i++) {
        float d = fabsf(got[i] - ref[i]);
        if (d > maxdiff) { maxdiff = d; }
        if (!(d <= atol + rtol * fabsf(ref[i]))) { bad++; }
    }
    printf("    %-8s maxdiff %.3e %s\n", what, maxdiff, bad ? "FAIL" : "ok");
    return bad == 0;
}

static int run_case(int B, int T, int C, int OC, int use_bias) {
    const long BT = (long)B * T;
    float* inp = (float*)mallocCheck(BT * C * sizeof(float));
    float* weight = (float*)mallocCheck((long)OC * C * sizeof(float));
    float* bias = (float*)mallocCheck(OC * sizeof(float));
    float* dout = (float*)mallocCheck(BT * OC * sizeof(float));
    float* out_ref = (float*)mallocCheck(BT * OC * sizeof(float));
    float* out_got = (float*)mallocCheck(BT * OC * sizeof(float));
    float* dinp_ref = (float*)mallocCheck(BT * C * sizeof(float));
    float* dinp_got = (float*)mallocCheck(BT * C * sizeof(float));
    float* dw_ref = (float*)mallocCheck((long)OC * C * sizeof(float));
    float* dw_got = (float*)mallocCheck((long)OC * C * sizeof(float));
    float* db_ref = (float*)mallocCheck(OC * sizeof(float));
    float* db_got = (float*)mallocCheck(OC * sizeof(float));

    fill(inp, BT * C); fill(weight, (long)OC * C); fill(bias, OC); fill(dout, BT * OC);
    // poison the outputs so a missed write shows up
    for (long i = 0; i < BT * OC; i++) { out_ref[i] = out_got[i] = 1e30f; }
    // non-zero gradient buffers: the backward must accumulate into them
    fill(dinp_ref, BT * C); memcpy(dinp_got, dinp_ref, BT * C * sizeof(float));
    fill(dw_ref, (long)OC * C); memcpy(dw_got, dw_ref, (long)OC * C * sizeof(float));
    fill(db_ref, OC); memcpy(db_got, db_ref, OC * sizeof(float));

    const float* b = use_bias ? bias : NULL;
    float* dbr = use_bias ? db_ref : NULL;
    float* dbg = use_bias ? db_got : NULL;

    // (matmul_forward)(...) is the original function; matmul_forward(...) the fast path
    (matmul_forward)(out_ref, inp, weight, b, B, T, C, OC);
    matmul_forward(out_got, inp, weight, b, B, T, C, OC);
    (matmul_backward)(dinp_ref, dw_ref, dbr, dout, inp, weight, B, T, C, OC);
    matmul_backward(dinp_got, dw_got, dbg, dout, inp, weight, B, T, C, OC);

    printf("  B=%d T=%d C=%d OC=%d bias=%d\n", B, T, C, OC, use_bias);
    int ok = 1;
    ok &= compare("out", out_got, out_ref, BT * OC, C);
    ok &= compare("dinp", dinp_got, dinp_ref, BT * C, OC);
    ok &= compare("dweight", dw_got, dw_ref, (long)OC * C, (int)BT);
    if (use_bias) { ok &= compare("dbias", db_got, db_ref, OC, (int)BT); }

    free(inp); free(weight); free(bias); free(dout); free(out_ref); free(out_got);
    free(dinp_ref); free(dinp_got); free(dw_ref); free(dw_got); free(db_ref); free(db_got);
    return ok;
}

int main(void) {
#if defined(LLMC_NEON)
    printf("testing NEON matmuls against the reference loops\n");
#else
    printf("testing Accelerate matmuls against the reference loops\n");
#endif
    // B, T, C, OC: odd sizes, sizes straddling the 8/12 tile and the 256 K-block,
    // a tall-thin and a short-wide case, and the real GPT-2 qkv layer shape
    const int cases[][4] = {
        {1, 1, 1, 1},
        {1, 3, 5, 7},
        {3, 5, 7, 13},
        {2, 4, 255, 257},
        {1, 9, 513, 77},
        {2, 37, 129, 300},
        {1, 8, 64, 2000},
        {5, 61, 31, 9},
        {4, 64, 768, 2304},
    };
    const int ncases = sizeof(cases) / sizeof(cases[0]);
    int allok = 1;
    for (int i = 0; i < ncases; i++) {
        for (int use_bias = 0; use_bias <= 1; use_bias++) {
            allok &= run_case(cases[i][0], cases[i][1], cases[i][2], cases[i][3], use_bias);
        }
    }
    printf(allok ? "ALL MATMUL TESTS OK\n" : "MATMUL TESTS FAILED\n");
    return allok ? 0 : 1;
}
