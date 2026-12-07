// AVX-512 scan microbenchmark for x86 (Ice Lake and newer): the ssm_row recurrence, 16 channels per zmm.
// Layout [NS][DI]: B[n] and C[n] are broadcasts, y accumulates per lane (no horizontal add). Two exp2 variants:
//   E5:  the NEON engine's degree-5 poly (reuse_engine.c v_exp2_fast), n = roundscale(t), 2^n by scalef.
//   L16: 2^(j/16) from a 16-entry table (vpermps), degree 3 poly, scalef (XNNPACK lut16-p3-perm-scalef, as exp2).
// FTZ+DAZ: scalef underflow flushes to 0, so the NEON clamp / vlim guard is not needed.
// dt is taken as already softplus'd and the silu(z) gate is left out (both stay a per-row pre-pass, as on NEON).
// Windows (llvm-mingw): clang -O3 -ffast-math -march=icelake-client native/lab/scan_bench_x86.c -o scan_bench_x86.exe
// Exit code 0 = PASS (SNR 110..150 dB for every case at Fm = 481, decaying <= 1.10x normal).
// Measured 2026-12-07, i3-1005G1 on AC (Balanced), 1 thread, Fm = 481 freq-style, 256 channels:
//   E5  0.492 ms (4.00 ns/ch-step), SNR 137.0 dB.  L16 0.455-0.485 ms (3.70-3.94 ns/ch-step), SNR 139.6 dB. L16 is faster.
//   FTZ works: decaying/normal 1.00x (E5), 0.94x (L16). Without FTZ the decaying case is 10.26x / 10.56x slower.
//   Extreme (19.1% of state-steps have t < -126): no NaN, SNR 140.6 / 141.2 dB.
//   Time-style (own state per row, larger than L3): 1.352-1.822 ms, memory-bound.
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#ifndef __AVX512F__
#error "build with -march=icelake-client (or any AVX-512F target)"
#endif
#define DI 256
#define NS 16
#define LMAX 481
#define ALWAYS static inline __attribute__((always_inline))

static double now_ms(void) {
    static LARGE_INTEGER f; LARGE_INTEGER t;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t); return t.QuadPart * 1e3 / f.QuadPart;
}

static float *A2, *dt, *u, *Bm, *Cm, *D, *h, *H, *y, lut[16];
static double *ref;
static int g_ftz = 1;

ALWAYS __m512 exp2_e5(__m512 t) {
    __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), r = _mm512_sub_ps(t, n);
    __m512 q = _mm512_fmadd_ps(_mm512_set1_ps(0x1.564378p-10f), r, _mm512_set1_ps(0x1.3d273cp-7f));
    q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(0x1.c6ca50p-5f));
    q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(0x1.ebf8f2p-3f));
    q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(0x1.62e40ap-1f));
    return _mm512_scalef_ps(_mm512_fmadd_ps(q, r, _mm512_set1_ps(1.f)), n);
}
// t + 0x1.8p19 rounds t to a multiple of 1/16; the low 4 mantissa bits are j = 16 * frac(n). scalef uses floor(n).
// The _round_ forms are opaque to -ffast-math, which would fold (t + M) - M to t.
ALWAYS __m512 exp2_l16(__m512 t) {
    const __m512 M = _mm512_set1_ps(0x1.8p19f);
    __m512 z = _mm512_add_round_ps(t, M, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 n = _mm512_sub_round_ps(z, M, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), r = _mm512_sub_ps(t, n);
    __m512 l = _mm512_permutexvar_ps(_mm512_castps_si512(z), _mm512_loadu_ps(lut));
    __m512 q = _mm512_fmadd_ps(_mm512_set1_ps((float)(M_LN2 * M_LN2 * M_LN2 / 6)), r, _mm512_set1_ps((float)(M_LN2 * M_LN2 / 2)));
    q = _mm512_mul_ps(_mm512_fmadd_ps(q, r, _mm512_set1_ps((float)M_LN2)), r);  // 2^r - 1, |r| <= 1/32: Taylor err ~1e-8
    return _mm512_scalef_ps(_mm512_fmadd_ps(l, q, l), n);
}

// One recurrence step for row r: h = 2^(dt*A2) * h + B[n]*dt*u, y = sum_n h*C[n] + D*u.
ALWAYS void ssm_row(int l16, int r, float *hr) {
    if (g_ftz) _mm_setcsr(_mm_getcsr() | 0x8040);  // FTZ | DAZ, on the calling thread
    const float *sp = dt + r * DI, *ur = u + r * DI, *B = Bm + r * NS, *C = Cm + r * NS;
    for (int d = 0; d < DI; d += 16) {
        __m512 v = _mm512_load_ps(sp + d), uu = _mm512_load_ps(ur + d), du = _mm512_mul_ps(v, uu);
        __m512 acc = _mm512_mul_ps(_mm512_load_ps(D + d), uu);
        for (int n = 0; n < NS; n++) {
            float *hn = hr + n * DI + d;
            __m512 t = _mm512_mul_ps(v, _mm512_load_ps(A2 + n * DI + d)), e = l16 ? exp2_l16(t) : exp2_e5(t);
            __m512 s = _mm512_fmadd_ps(e, _mm512_load_ps(hn), _mm512_mul_ps(_mm512_set1_ps(B[n]), du));
            _mm512_store_ps(hn, s);
            acc = _mm512_fmadd_ps(s, _mm512_set1_ps(C[n]), acc);
        }
        _mm512_store_ps(y + r * DI + d, acc);
    }
}
// time = 0: freq style (one state, L steps). time = 1: time style (own state per row).
static __attribute__((noinline)) void scan_e5(int time, int L) { for (int r = 0; r < L; r++) ssm_row(0, r, time ? H + (long)r * NS * DI : h); }
static __attribute__((noinline)) void scan_l16(int time, int L) { for (int r = 0; r < L; r++) ssm_row(1, r, time ? H + (long)r * NS * DI : h); }

static void scan_ref(int L) {  // float64, exact exp2, freq style
    static double hd[NS * DI]; memset(hd, 0, sizeof hd);
    for (int r = 0; r < L; r++)
        for (int d = 0; d < DI; d++) {
            double v = dt[r * DI + d], uu = u[r * DI + d], acc = D[d] * uu;
            for (int n = 0; n < NS; n++) {
                double *s = hd + n * DI + d; *s = exp2(v * A2[n * DI + d]) * *s + Bm[r * NS + n] * v * uu; acc += *s * Cm[r * NS + n];
            }
            ref[r * DI + d] = acc;
        }
}
static double best_ms(void (*fn)(int, int), int time, int L) {
    double best = 1e9;
    for (int it = 0; it < 50; it++) {
        if (time) memset(H, 0, (size_t)L * NS * DI * 4); else memset(h, 0, NS * DI * 4);
        double t0 = now_ms(); fn(time, L); best = fmin(best, now_ms() - t0);
    }
    return best;
}
static float fr(void) { return rand() / (float)RAND_MAX; }
static float *al(long n) { return _mm_malloc(n * 4, 64); }

int main(void) {
    for (int j = 0; j < 16; j++) lut[j] = (float)exp2(j / 16.0);
    A2 = al(NS * DI); dt = al(LMAX * DI); u = al(LMAX * DI); Bm = al(LMAX * NS); Cm = al(LMAX * NS); D = al(DI);
    h = al(NS * DI); H = al((long)LMAX * NS * DI); y = al(LMAX * DI); ref = malloc(LMAX * DI * 8);
    srand(1);
    for (int i = 0; i < NS * DI; i++) A2[i] = -expf(-2.f + 6.3f * fr()) * (float)M_LOG2E;  // A = -0.13 .. -73, as scan_bench.c
    for (int i = 0; i < DI; i++) D[i] = fr();
    for (int i = 0; i < LMAX * NS; i++) { Bm[i] = 2 * fr() - 1; Cm[i] = 2 * fr() - 1; }
    // normal: dt as scan_bench.c (t down to ~-210). decaying: u = 0 after step 50 (states sink through the denormal range).
    // extreme: dt 3..5 (t down to ~-530, scalef underflow). decaying-noFTZ: control, shows what denormal assists cost.
    const char *cases[] = {"normal", "decaying", "extreme", "decaying-noFTZ"};
    const char *xn[] = {"E5", "L16"};
    void (*fn[])(int, int) = {scan_e5, scan_l16};
    double ns481[4][2] = {0}, snr481[4][2] = {0};
    for (int k = 0; k < 4; k++) {
        srand(2);
        for (int i = 0; i < LMAX * DI; i++) {
            dt[i] = k == 2 ? 3 + 2 * fr() : log1pf(expf(-6 + 8 * fr()));
            u[i] = (k == 1 || k == 3) && i >= 50 * DI ? 0 : 2 * fr() - 1;
        }
        long low = 0;
        for (long i = 0; i < (long)LMAX * DI; i++) for (int n = 0; n < NS; n++) low += dt[i] * A2[n * DI + i % DI] < -126;
        printf("%s: %.1f%% of state-steps have t < -126 (2^t underflows to 0)\n", cases[k], 100.0 * low / ((long)LMAX * DI * NS));
        g_ftz = k != 3;
        for (int L = 161; L <= LMAX; L += 320) {
            _mm_setcsr(_mm_getcsr() & ~0x8040);  // reference without FTZ; the kernel sets it again when g_ftz
            scan_ref(L);
            for (int x = 0; x < 2; x++) {
                double ft = best_ms(fn[x], 0, L), tt = best_ms(fn[x], 1, L);
                memset(h, 0, NS * DI * 4); fn[x](0, L);  // fresh freq-style run for the SNR
                double se = 0, sr = 0;
                for (int i = 0; i < L * DI; i++) { double e = y[i] - ref[i]; se += e * e; sr += ref[i] * ref[i]; }
                double snr = 10 * log10(sr / se);
                printf("%-3s %-8s Fm=%d freq-style %.3f ms (%.2f ns/ch-step), time-style %.3f ms (%.2f ns/ch-step), SNR %.1f dB\n",
                       xn[x], cases[k], L, ft, ft * 1e6 / (L * DI), tt, tt * 1e6 / (L * DI), snr);
                if (L == LMAX) { ns481[k][x] = ft * 1e6 / (L * DI); snr481[k][x] = snr; }
            }
        }
    }
    int fail = 0;
    for (int x = 0; x < 2; x++) {
        double ratio = ns481[1][x] / ns481[0][x];
        printf("%s: decaying/normal %.2fx (bar <= 1.10), no-FTZ decaying/normal %.2fx\n", xn[x], ratio, ns481[3][x] / ns481[0][x]);
        fail |= ratio > 1.10;
        for (int k = 0; k < 3; k++) fail |= !(snr481[k][x] >= 110 && snr481[k][x] <= 150);  // > 150: reference not independent
    }
    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
