/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Runs cof_classify on the GPU and on the host, over cofactor-shaped inputs,
 * and compares every verdict. The host side compiles prp.cuh UNMODIFIED, so
 * the reference is the code the CUDA build runs.
 */
#include "prp.cuh"
#include "metal/metal_rt.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

static uint64_t rs = 0xC0FFEE1234567ull;
static uint64_t rnd(void)
{ rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 0x2545F4914F6CDD1Dull; }

/* What cof_classify does with one input before the PRP test, mirrored from
 * prp.cuh so the gate can COUNT which Montgomery width each arm reached: 0 if
 * the input never reaches m_sprp2, else 3 (mz<3>, under 97 bits), 4 (mz<4>,
 * 97-127 bits) or 128 (the m128 fallback, bit 127 set). Counting, not
 * classifying -- the verdict itself always comes from prp.cuh. */
static int prp_width(int want, const bn_t *n, int bits, unsigned lpb)
{
    if (want == COF_REJECT_PRIME) goto reached;
    if (want == COF_ACCEPT && (unsigned)bits > lpb && (n->v[0] & 1u)) goto reached;
    return 0;
reached:
    return bits <= 96 ? 3 : bits <= 127 ? 4 : 128;
}

/* One arm: N inputs from GEN, classified on both sides, every verdict
 * compared. Returns the number that differ; fills reached[3] with how many
 * inputs reached the PRP at each width. */
template <typename Gen>
static long run_arm(const char *label, uint32_t N, uint32_t lpb, uint32_t mfb, double lim,
                    uint32_t *d_limbs, uint8_t *d_bits, uint8_t *d_out, Gen gen,
                    long reached[3])
{
    std::vector<bn_t> host(N);
    for (uint32_t i = 0; i < N; i++) {
        memset(&host[i], 0, sizeof(bn_t));
        gen(&host[i]);
        /* bits = true bit length */
        int b = 0;
        for (int k = BN_LIMBS - 1; k >= 0; k--)
            if (host[i].v[k]) { b = k * 32 + (32 - __builtin_clz(host[i].v[k])); break; }
        d_bits[i] = (uint8_t)b;
        memcpy(&d_limbs[i * BN_LIMBS], &host[i], sizeof(bn_t));
    }

    mtlError_t e = mtl_launch_begin("k_classify_probe", 0, N / 256, 256, 0, 0u);
    if (e != mtlSuccess) { printf("launch: %s\n", mtlGetErrorString(e)); return -1; }
    mtl_bind_buffer(d_out, 0); mtl_bind_buffer(d_limbs, 1); mtl_bind_buffer(d_bits, 2);
    mtl_bind_bytes(&lpb, 4, 3); mtl_bind_bytes(&mfb, 4, 4);
    mtl_bind_bytes(&lim, 8, 5); mtl_bind_bytes(&N, 4, 6);
    if (mtl_launch_end() != mtlSuccess) { printf("launch_end failed\n"); return -1; }
    mtlDeviceSynchronize();

    long bad = 0; long hist[8] = {0};
    reached[0] = reached[1] = reached[2] = 0;
    for (uint32_t i = 0; i < N; i++) {
        int want = cof_classify(&host[i], (int)d_bits[i], lpb, mfb, lim);
        hist[want & 7]++;
        int w = prp_width(want, &host[i], (int)d_bits[i], lpb);
        if (w) reached[w == 3 ? 0 : w == 4 ? 1 : 2]++;
        if (d_out[i] != (uint8_t)want) {
            if (bad < 6)
                printf("  [%s %u] bits=%u gpu=%u host=%d\n", label, i, d_bits[i], d_out[i], want);
            bad++;
        }
    }
    static const char *nm[6] = {"REJECT_MFB","REJECT_GAP","REJECT_PRIME",
                                "ACCEPT","SPLIT","DEGENERATE"};
    printf("%s (lpb %u, mfb %u) host verdicts:", label, lpb, mfb);
    for (int k = 0; k < 6; k++) printf(" %s=%ld", nm[k], hist[k]);
    printf("\n%s reached the PRP at: mz<3> %ld, mz<4> %ld, m128 %ld\n",
           label, reached[0], reached[1], reached[2]);
    printf("%s: %ld of %u verdicts differ\n", label, bad, N);
    return bad;
}

int main(int argc, char **argv)
{
    if (mtlInit(argc > 1 ? argv[1] : "bench.metallib") != mtlSuccess) return 1;
    const uint32_t N = 1u << 16;
    const double lim = 134200000.0;

    uint32_t *d_limbs; uint8_t *d_bits, *d_out;
    mtlMalloc((void **)&d_limbs, (size_t)N * BN_LIMBS * 4);
    mtlMalloc((void **)&d_bits, N);
    mtlMalloc((void **)&d_out, N);
    long rA[3], rB[3];

    /* ARM A, unchanged from the original gate (same RNG sequence, same
     * verdicts): cofactor-shaped, 1 to 4 limbs, at the production lpb 32 /
     * mfb 92. Every input that reaches the PRP here is under 97 bits -- mfb 92
     * rejects the rest first -- so this arm exercises ONLY mz<3>. */
    long badA = run_arm("arm A", N, 32, 92, lim, d_limbs, d_bits, d_out,
        [](bn_t *x) {
            int limbs = 1 + (int)(rnd() % 4);
            for (int k = 0; k < limbs; k++) x->v[k] = (uint32_t)rnd();
        }, rA);

    /* ARM B: the 4-limb side (mfb > 96, the C208-style configuration) and the
     * m128 fallback, which arm A cannot reach. Added after review, 2026-12-13:
     * the gate passed with m_sprp2_mz<4> unexercised. Inputs are ODD (an even
     * one is accepted before the PRP) and at least 2^108, because lim^3 is
     * about 2^81 * 2^27 and anything below it is rejected by the gap test.
     * Bit 127 is set on a quarter of them, which is the m128 path. */
    long badB = run_arm("arm B", N, 32, 128, lim, d_limbs, d_bits, d_out,
        [](bn_t *x) {
            for (int k = 0; k < 4; k++) x->v[k] = (uint32_t)rnd();
            if ((rnd() & 3u) == 0u) {
                x->v[3] |= 0x80000000u;                     /* 128 bits: m128 */
            } else {
                int top = 108 + (int)(rnd() % 20);          /* 108..127 bits */
                if (top > 127) top = 127;
                for (int b = top; b < 128; b++) x->v[b >> 5] &= ~(1u << (b & 31));
                x->v[(top - 1) >> 5] |= 1u << ((top - 1) & 31);
            }
            x->v[0] |= 1u;
        }, rB);

    /* Coverage floors, so an arm that silently stops reaching its path fails
     * rather than passes. Generous: arm B reaches each path thousands of
     * times, and a probable prime among them is about 1 in 40.
     *
     * What they prove, exactly: that the INPUTS reach each width in prp.cuh's
     * dispatch -- prp_width is computed on the host. They cannot show which
     * width the DEVICE took. If prp_msl.h lost that dispatch and sent every
     * input down the generic path, the verdicts would still agree and these
     * floors would still pass; that would be a speed regression, not a wrong
     * verdict, and verdicts are what this gate is for. (Second review,
     * 2026-12-13.) */
    int cov = 1;
    if (rA[0] < 1000) { printf("arm A reached mz<3> only %ld times\n", rA[0]); cov = 0; }
    if (rB[1] < 10000) { printf("arm B reached mz<4> only %ld times\n", rB[1]); cov = 0; }
    if (rB[2] < 5000) { printf("arm B reached m128 only %ld times\n", rB[2]); cov = 0; }

    int ok = badA == 0 && badB == 0 && cov;
    printf("%s\n", ok ? "CLASSIFY GATE: PASS" : "CLASSIFY GATE: FAIL");
    mtlShutdown();
    return ok ? 0 : 1;
}
