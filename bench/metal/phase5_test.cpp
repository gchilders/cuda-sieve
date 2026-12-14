/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Phase 5 gate: the Metal sieve against the tree's own CPU ground truth.
 *
 * Two independent references, both already in the tree as plain host C, and
 * neither written for this port:
 *
 *   verify_count_updates()  -- walks the whole factor base single-threaded and
 *                              counts, PER REGION, how many updates the
 *                              lattice walk produces. bench_kernels.cu:2617
 *                              explains why per-region and not just the total:
 *                              "every placement bug this project has hit
 *                              (transposed basis, projective reciprocal) had
 *                              exactly the right total".
 *   verify_apply_region()   -- replays one region's bucket records on the CPU
 *                              into a 16-bit cell array, including the norm
 *                              initialisation and the threshold test, and is
 *                              the ground truth for k_apply.
 *
 * The factor base comes from afb_build_gpu -- our own Phase 4 code, already
 * gated byte-identical against the CPU generator -- so this harness needs no
 * input files beyond the polynomial.
 *
 * The special-q is the oracle's: q = 120000053, rho = 112625526, the pair the
 * recorded CADO run used, so the geometry being sieved is a real one.
 */
#include "bench.h"
#include "plattice.cuh"
#include "slab.h"
#include "bigint.cuh"
#include "td.cuh"          /* ss_needs_tail: the predicate every launch site uses */
#include "metal/metal_rt.h"
#include <string>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cstddef>

#define CK(call) do { mtlError_t _e = (call); if (_e != mtlSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, mtlGetErrorString(_e)); return 1; } } while (0)

int main(int argc, char **argv)
{
    const char *poly_path = "../oracle/c183.poly";
    uint64_t q = 120000053, rho = 112625526;
    int logI = 13; uint32_t J = 2048; int log_region = 13;
    uint32_t lim = 300000; int maxbits = 15; double scale = 1.925;
    uint32_t BOUND = 150; uint32_t ncheck = 16;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--poly") && i + 1 < argc) poly_path = argv[++i];
        else if (!strcmp(argv[i], "--lim") && i + 1 < argc) lim = (uint32_t)strtoul(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--logI") && i + 1 < argc) logI = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--J") && i + 1 < argc) J = (uint32_t)strtoul(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--region") && i + 1 < argc) log_region = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bound") && i + 1 < argc) BOUND = (uint32_t)strtoul(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--ncheck") && i + 1 < argc) ncheck = (uint32_t)strtoul(argv[++i], 0, 10);
    }

    poly_t P;
    if (poly_load(poly_path, &P)) { fprintf(stderr, "cannot load %s\n", poly_path); return 1; }

    qlat_t L;
    qlat_build(&L, q, rho, P.skew);

    norm_t N;
    memset(&N, 0, sizeof N);
    norm_setup(&N, &P, &L, logI, J, scale, /*is_sqside=*/1);

    fb_t fb;
    memset(&fb, 0, sizeof fb);
    printf("building the factor base on the GPU (lim=%u, maxbits=%d)...\n", lim, maxbits);
    if (afb_build_gpu(&P, lim, maxbits, scale, 0, 0, 0, &fb)) {
        fprintf(stderr, "afb_build_gpu failed\n"); return 1;
    }
    printf("factor base: %u ideals\n", fb.n);

    /* The unified tree carries a record's log increment IN the record (fill
     * reads fb.logp per ideal), so there is no slice table to build. */
    const uint32_t xmax = (1u << logI) * J;
    const uint32_t nregion = xmax >> log_region;
    const uint32_t ncell = 1u << log_region;
    /* k_apply_smem(log_region, 16, 0) in bench_kernels.cu: 16-bit cells and no
     * --tiny-table tables, which need a small sieve this gate does not run
     * (nsmall = 0). Spelled out rather than shared because that function is
     * static in a CUDA translation unit; a length that disagreed with what the
     * kernel indexes is caught by validationcheck, not by this gate. */
    const size_t smem = (size_t)ncell * 16u / 8u;
    printf("geometry: logI %d, J %u, xmax %u, %u regions of %u cells;"
           " %zu B threadgroup memory\n", logI, J, xmax, nregion, ncell, smem);
    /* The instances the bench_kernels harness itself launches for this
     * configuration (16-bit cells, atomic, Horner, unslabbed, and no two-step
     * tail since ss_needs_tail(0, 0) is false; k_fill_atomic at 4 B records),
     * named the way metal_rt names every templated kernel. */
    const std::string kn_apply = mtlKernelName("k_apply",
        {16, 1, NORM_HORNER, 0, (long)ss_needs_tail(0, 0), 0});
    const std::string kn_fill = mtlKernelName("k_fill_atomic", {4, 0, 0, 0});
    const std::string kn_trans = mtlKernelName("k_transform", {0});
    CK(mtlFuncSetMaxThreadgroupMemory(kn_apply.c_str(), smem));

    /* ---- CPU reference for the fill, first: it also sizes the buckets ---- */
    std::vector<uint32_t> ref(nregion);
    printf("CPU reference (single-threaded) for %u regions...\n", nregion);
    const uint64_t ref_total = verify_count_updates(&fb, &L, logI, J, log_region, ref.data());

    /* A SECOND CPU reference, walking in 64 bits.
     *
     * verify_count_updates uses pl_first/pl_next, the 32-bit walk, whose
     * pl_add32_sat saturates to UINT32_MAX whenever an increment's high word
     * is nonzero -- which ENDS the walk. k_fill_atomic uses pl_first64 /
     * pl_next64, where the same increment wraps and the walk continues. They
     * are therefore different walks, and on this factor base they disagree.
     * That is a property of the CUDA tree, not of this port, so the gate
     * compares against both and says which the GPU reproduces. */
    std::vector<uint32_t> ref64(nregion, 0);
    uint64_t ref64_total = 0;
    {
        const uint32_t Imask = (1u << logI) - 1;
        for (uint32_t k = 0; k < fb.n; k++) {
            uint32_t rt, g;
            uint32_t m = pl_transform_enc(fb.primes[k], fb.roots[k],
                                          L.a0, L.a1, L.b0, L.b1, &rt, &g);
            if (g > 1) continue;
            plat_t Q = pl_make(m, rt, logI);
            for (uint64_t x = pl_first64(&Q, logI); x < xmax; x = pl_next64(x, &Q, Imask)) {
                ref64_total++;
                ref64[(uint32_t)x >> log_region]++;
            }
        }
    }
    printf("reference (64-bit walk): %llu updates\n", (unsigned long long)ref64_total);
    uint32_t refmax = 0;
    for (uint32_t i = 0; i < nregion; i++) if (ref[i] > refmax) refmax = ref[i];
    const uint32_t cap = refmax + (refmax >> 2) + 64;      /* 25% headroom */
    /* The uniform layout, as run_bench uses: region b at b*cap. Addressed
     * through bklay_base anyway, so the CPU replay reads exactly the slots
     * the kernels wrote. */
    const bklay_t lay = bklay_uniform(cap);
    if (!bklay_fits(lay, nregion)) { fprintf(stderr, "bucket array too large\n"); return 1; }
    printf("reference: %llu updates, max region %u -> bucket cap %u\n",
           (unsigned long long)ref_total, refmax, cap);

    /* ---- device buffers ---- */
    uint32_t *d_primes, *d_roots, *d_nproj, *d_nlost, *d_cursor, *d_overflow, *d_nsurv;
    uint16_t *d_dbg;
    uint8_t  *d_out, *d_logp;
    void     *d_plat;
    uint32_t *d_dummy; uint16_t *d_dummy16; uint32_t *d_probe;
    const size_t plat_sz = 24;    /* sizeof(plat_t): 2 x uint64 + 2 x uint32 */
    CK(mtlMalloc((void **)&d_primes, (size_t)fb.n * 4));
    CK(mtlMalloc((void **)&d_roots,  (size_t)fb.n * 4));
    CK(mtlMalloc((void **)&d_plat,   (size_t)fb.n * plat_sz));
    CK(mtlMalloc((void **)&d_logp,   (size_t)fb.n));
    CK(mtlMalloc((void **)&d_nproj, 4));
    CK(mtlMalloc((void **)&d_nlost, 8));
    CK(mtlMalloc((void **)&d_cursor, (size_t)nregion * 4));
    CK(mtlMalloc((void **)&d_out, (size_t)nregion * cap * 4));
    CK(mtlMalloc((void **)&d_overflow, 4));
    CK(mtlMalloc((void **)&d_nsurv, 4));
    CK(mtlMalloc((void **)&d_dbg, (size_t)ncell * 2));
    CK(mtlMalloc((void **)&d_probe, 8));
    CK(mtlMalloc((void **)&d_dummy, 16));
    CK(mtlMalloc((void **)&d_dummy16, 16));
    memcpy(d_primes, fb.primes, (size_t)fb.n * 4);
    memcpy(d_roots,  fb.roots,  (size_t)fb.n * 4);
    memcpy(d_logp,   fb.logp,   (size_t)fb.n);
    CK(mtlMemset(d_nproj, 0, 4));
    CK(mtlMemset(d_nlost, 0, 8));
    CK(mtlMemset(d_cursor, 0, (size_t)nregion * 4));
    CK(mtlMemset(d_overflow, 0, 4));
    CK(mtlMemset(d_nsurv, 0, 4));
    CK(mtlMemset(d_probe, 0, 8));

    int fails = 0;

    /* ---- layout cross-check, before anything depends on it ---- */
    {
        uint32_t *lay = NULL;
        CK(mtlMalloc((void **)&lay, 16));
        CK(mtlMemset(lay, 0, 16));
        CK(MTL_LAUNCH(k_layout_check, 1, 1, 0, 0, lay));
        CK(mtlDeviceSynchronize());
        const uint32_t h_norm = (uint32_t)sizeof(norm_t), h_plat = (uint32_t)plat_sz;
        const uint32_t h_dd = (uint32_t)offsetof(norm_t, dd);
        const uint32_t h_a0 = (uint32_t)offsetof(norm_t, a0);
        printf("layout: sizeof(norm_t) host %u device %u; offsetof(dd) %u/%u;"
               " offsetof(a0) %u/%u; sizeof(plat_t) host %u device %u\n",
               h_norm, lay[0], h_dd, lay[2], h_a0, lay[3], h_plat, lay[1]);
        if (lay[0] != h_norm || lay[1] != h_plat || lay[2] != h_dd || lay[3] != h_a0) {
            printf("  FAIL: host and device disagree on a shared struct layout\n");
            fails++;
        } else {
            printf("  PASS: shared struct layouts agree\n");
        }
    }

    /* ---- stage 1: transform ---- */
    CK(MTL_LAUNCH_NAMED(kn_trans.c_str(), 256, 256, 0, 0,
                  (const uint32_t *)d_primes, (const uint32_t *)d_roots, d_plat,
                  fb.n, logI, J, L.a0, L.a1, L.b0, L.b1,
                  d_nproj, d_nlost, nullptr /* walk_cur */,
                  nullptr /* rt_out */, 0u /* n_rt */));
    CK(mtlDeviceSynchronize());
    printf("\ntransform: %u projective, %llu positions lost to them\n",
           *d_nproj, *(unsigned long long *)d_nlost);

    /* ---- stage 2: fill, then the per-region gate ---- */
    /* Arguments in the kernel's own order, defaults spelled out (Metal binds
     * every parameter). sieve_skip 0: the reference walks visit every
     * position, so the gate must too. index/index_ovf/out_u2 are read only by
     * the INDEX/U2 instances, so null is what the harness passes as well. */
    CK(MTL_LAUNCH_NAMED(kn_fill.c_str(), 1024, 32, 0, 0,
                  (const void *)d_plat, (const uint8_t *)d_logp,
                  fb.n, xmax, logI, log_region, d_cursor, d_out, lay, d_overflow,
                  nullptr /* walk_cur */, nullptr /* walk_next */,
                  0 /* sieve_skip */, 0u /* j_base */,
                  nullptr /* gate */, 0 /* gate_shift */,
                  nullptr /* index */, 0u /* icap */, 0u /* ibase */,
                  nullptr /* index_ovf */, 0 /* skip57 */, nullptr /* out_u2 */));
    CK(mtlDeviceSynchronize());

    if (*d_overflow) {
        printf("  FAIL: %u records overflowed their bucket\n", *d_overflow);
        fails++;
    }
    {
        uint64_t gpu_total = 0; uint32_t bad = 0, first = 0;
        for (uint32_t i = 0; i < nregion; i++) {
            gpu_total += d_cursor[i];
            if (d_cursor[i] != ref[i]) { if (!bad) first = i; bad++; }
        }
        uint32_t bad64 = 0, first64 = 0;
        for (uint32_t i = 0; i < nregion; i++)
            if (d_cursor[i] != ref64[i]) { if (!bad64) first64 = i; bad64++; }

        printf("fill: GPU %llu updates; CPU 32-bit walk %llu; CPU 64-bit walk %llu\n",
               (unsigned long long)gpu_total, (unsigned long long)ref_total,
               (unsigned long long)ref64_total);
        printf("  vs verify_count_updates (32-bit walk): %u of %u regions differ\n",
               bad, nregion);
        if (bad64 || gpu_total != ref64_total) {
            printf("  FAIL vs the 64-bit walk: %u of %u regions differ"
                   " (first region %u: gpu %u ref %u)\n",
                   bad64, nregion, first64, d_cursor[first64], ref64[first64]);
            fails++;
        } else {
            printf("  PASS: all %u regions match the 64-bit CPU walk EXACTLY,\n"
                   "        which is the walk k_fill_atomic actually performs\n", nregion);
            if (bad)
                printf("        (the 32-bit reference differs because pl_add32_sat\n"
                       "         saturates and ends the walk where pl_next64 wraps\n"
                       "         and continues -- a CUDA-tree property, see notes)\n");
        }
    }

    /* ---- stage 3: apply, then the per-cell gate ---- */
    const uint32_t CINIT = 4096u;
    float t = norm_target_host(&N, 0, J / 2);
    int ti = (int)(t + 0.5f);
    const uint32_t tconst = (ti < 1) ? 1u : ((uint32_t)ti > 255u ? 255u : (uint32_t)ti);
    const uint32_t THRESH = CINIT - BOUND;
    const uint32_t dbgreg = nregion / 2;
    printf("\napply: T(i=0,j=J/2) = %u, CINIT %u, threshold %u, debug region %u\n",
           tconst, CINIT, THRESH, dbgreg);

    CK(MTL_LAUNCH_NAMED(kn_apply.c_str(), nregion, 256, smem, 0,
                  (const uint32_t *)d_out, (const uint32_t *)d_cursor, lay,
                  logI, log_region, N, CINIT, THRESH, tconst,
                  nullptr /* dump */, d_nsurv, d_dbg, dbgreg,
                  /* the small-sieve tables: nsmall = 0, so never indexed, but
                   * the loops over them are not compiled away, so bound */
                  (const uint32_t *)d_dummy, (const uint32_t *)d_dummy,
                  (const uint32_t *)d_dummy, (const uint16_t *)d_dummy16,
                  (const uint32_t *)d_dummy,
                  0u /* nsmall */, 0u /* nblk */, 0u /* nwrp */, 0u /* nsplit */,
                  0u /* nfold */, 0u /* ntab */, 0xFFFFFFFFu /* probe_x */, d_probe,
                  nullptr /* survbits */, 0 /* not_both_even */,
                  0 /* sieve_skip */, 0u /* j_base */,
                  nullptr /* ngate: read only by NGATE */, 0 /* rec_shift */));
    CK(mtlDeviceSynchronize());
    printf("survivors: %u of %u positions\n", *d_nsurv, xmax);

    {
        /* Many regions, not one. A single region is 8192 cells, far too small
         * a sample for the log2 question Phase 7 has to answer, and region 0
         * is the j=0 row and legitimately almost empty. */
        if (ncheck > nregion) ncheck = nregion;
        std::vector<uint16_t> href(ncell);
        uint64_t cells = 0, bad = 0, surv_cpu = 0, surv_gpu_cells = 0; long worst = 0;
        uint32_t badregions = 0, firstreg = 0, firstcell = 0;
        for (uint32_t r = 0; r < ncheck; r++) {
            const uint32_t reg = 1 + (uint32_t)((uint64_t)r * (nregion - 1) / ncheck);
            uint32_t capb = 0;
            const uint32_t base = bklay_base(lay, reg, &capb);
            uint32_t nr = d_cursor[reg] > capb ? capb : d_cursor[reg];
            /* k_apply only writes dbg_cells for its dbg_region, so re-run it
             * pointed at this one. */
            CK(mtlMemset(d_dbg, 0, (size_t)ncell * 2));
            CK(mtlMemset(d_nsurv, 0, 4));
            CK(MTL_LAUNCH_NAMED(kn_apply.c_str(), nregion, 256, smem, 0,
                          (const uint32_t *)d_out, (const uint32_t *)d_cursor, lay,
                          logI, log_region, N, CINIT, THRESH, tconst,
                          nullptr /* dump */, d_nsurv, d_dbg, reg,
                          /* the small-sieve tables: nsmall = 0, so never indexed, but
                           * the loops over them are not compiled away, so bound */
                          (const uint32_t *)d_dummy, (const uint32_t *)d_dummy,
                          (const uint32_t *)d_dummy, (const uint16_t *)d_dummy16,
                          (const uint32_t *)d_dummy,
                          0u /* nsmall */, 0u /* nblk */, 0u /* nwrp */, 0u /* nsplit */,
                          0u /* nfold */, 0u /* ntab */, 0xFFFFFFFFu /* probe_x */, d_probe,
                          nullptr /* survbits */, 0 /* not_both_even */,
                          0 /* sieve_skip */, 0u /* j_base */,
                          nullptr /* ngate: read only by NGATE */, 0 /* rec_shift */));
            CK(mtlDeviceSynchronize());
            /* verify_apply_region's OWN return value counts cells >= Cinit,
             * i.e. survivors at BOUND = 0, so it is not comparable with a run
             * at any other bound. Ignore it and derive both counts from the
             * cell arrays at the threshold this run actually used. */
            (void)verify_apply_region(
                (const uint32_t *)(d_out + (size_t)base * 4), nr, &N,
                logI, log_region, reg, NORM_HORNER, CINIT, tconst,
                NULL, NULL, NULL, NULL, 0, href.data());
            for (uint32_t i = 0; i < ncell; i++) {
                if (href[i]   >= THRESH) surv_cpu++;
                if (d_dbg[i]  >= THRESH) surv_gpu_cells++;
            }
            uint32_t rbad = 0;
            for (uint32_t i = 0; i < ncell; i++)
                if (d_dbg[i] != href[i]) {
                    if (!bad) { firstreg = reg; firstcell = i; }
                    rbad++;
                    long d = (long)d_dbg[i] - (long)href[i];
                    if (labs(d) > labs(worst)) worst = d;
                }
            if (rbad) badregions++;
            bad += rbad;
            cells += ncell;
        }
        printf("apply parity: %llu cells over %u regions;"
               " cells over threshold: gpu %llu, cpu %llu\n",
               (unsigned long long)cells, ncheck,
               (unsigned long long)surv_gpu_cells, (unsigned long long)surv_cpu);
        if (surv_gpu_cells != surv_cpu) {
            printf("  FAIL: the two disagree on how many cells pass the threshold\n");
            fails++;
        }
        if (!surv_gpu_cells)
            printf("  WARNING: no cell in the checked regions passes the"
                   " threshold, so this run does not exercise the survivor"
                   " path at all -- raise --bound\n");
        if (bad) {
            printf("  %llu cells differ (%.5f%%) across %u regions;"
                   " first region %u cell %u; largest difference %ld\n",
                   (unsigned long long)bad, 100.0 * (double)bad / (double)cells,
                   badregions, firstreg, firstcell, worst);
            printf("  This is the PHASE 7 MEASUREMENT, not necessarily a bug: the\n"
                   "  GPU uses portable_log2.h's pl_log2f and this CPU reference\n"
                   "  uses libm's log2f, which Phase 2 measured disagreeing on\n"
                   "  ~1%% of inputs by up to 3 ULP.\n");
            fails++;
        } else {
            printf("  PASS: every one of %llu cells matches the CPU reference\n"
                   "        exactly -- including the soft-fp64 norm fallback and,\n"
                   "        at this geometry, pl_log2f against libm's log2f\n",
                   (unsigned long long)cells);
        }
    }

    mtlShutdown();
    printf("\n%s\n", fails ? "PHASE 5 GATE: FAIL" : "PHASE 5 GATE: PASS");
    return fails ? 1 : 0;
}
