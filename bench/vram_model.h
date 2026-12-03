/* vram_model.h -- what a band's one-time device allocations cost, as a
 * function of the slab size, so run_pipeline can pick the slab size from free
 * VRAM instead of from a constant.
 *
 * WHY THERE IS A MODEL AT ALL. SLAB_PERF_REGIONS was tuned on factor bases of
 * a few million entries. Every slab re-walks every bucketed entry's lattice
 * state, so with a large factor base that per-slab cost dominates: on the
 * 2,1147+ SNFS job (31M entries a side, I16, RTX 4090) going from four 2^29
 * slabs to one 2^31 slab cut fill 120.8 -> 79.9 ms/q and resieve 47.5 ->
 * 33.3 ms/q, byte-identical relations, for 5.5 -> 9.4 GB of device memory.
 * Small cards cannot pay that, so the target is chosen at run time rather than
 * compiled in.
 *
 * HOST-ONLY ON PURPOSE. Nothing here touches the CUDA runtime, so slabtest
 * gates it on any machine -- which is the only way the arithmetic below gets
 * checked at all, since its errors show up on the device as "the chooser left
 * memory on the table" or "the up-sized plan did not fit", neither of which
 * fails anything.
 *
 * ERR HIGH, NEVER LOW. Three of this build's optimisations -- --q-pipeline,
 * --resieve-scan and the two --fill-ahead forms -- are granted against free
 * VRAM at start-up and turn themselves OFF rather than failing when it is
 * short. So a slab size chosen without counting them does not fail: it
 * silently spends their memory and they quietly do not run, trading a
 * measured 11-15x saving on side 0's resieve for a bigger slab that was never
 * compared against it. Every one of them is therefore counted here as though
 * it will be granted. The slab grows only when the slab AND the features both
 * fit.
 *
 * The caller still has a net: run_pipeline_impl returns PIPE_RC_NOVRAM if an
 * up-sized plan fails to allocate, and the band is retried at the default
 * plan rather than refused. */
#ifndef CUDA_SIEVE_VRAM_MODEL_H
#define CUDA_SIEVE_VRAM_MODEL_H

#include "bench.h"
#include "slab.h"
#include "plattice.cuh"   /* plat_t's size is a per-entry term */
#include <stdint.h>
#include <stddef.h>

/* Records the fill will store over `xmax` positions: sum over the bucketed
 * factor base of xmax/p, with the margin the bucket capacity is built from.
 * ONE definition -- pipeline.cuh sizes the real array from this same call, so
 * the model cannot drift from the allocation it is modelling. */
static inline uint64_t pipe_est_records(const fb_t *fb, uint32_t xmax)
{
    double acc = 0;
    for (uint32_t i = 0; i < fb->n; i++) acc += (double)xmax / fb->primes[i];
    return (uint64_t)(acc * 1.15) + 4096;
}

/* Entries of an ASCENDING factor base below `bound`; pipe_side_init's row-tier
 * prefix (S->nrow, S->nrow_fill). fb_validate guarantees the ordering. */
static inline uint32_t vram_count_below(const fb_t *fb, uint64_t bound)
{
    uint32_t lo = 0, hi = fb->n;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if ((uint64_t)fb->primes[mid] < bound) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/* The row tier's two prefixes for one side, as pipe_side_init derives them. */
static inline void vram_rows(const fb_t *fb, const bench_cfg_t *cfg,
                             int slabbed, uint32_t *nrow, uint32_t *nrow_fill)
{
    *nrow = *nrow_fill = 0;
    if (!cfg->fill_rows) return;
    *nrow = vram_count_below(fb, (uint64_t)cfg->fill_rows << cfg->logI);
    *nrow_fill = *nrow;
    if (!slabbed && cfg->fill_merge) {
        const int d = cfg->fill_merge_cut ? cfg->fill_merge_cut
                                          : FILL_MERGE_CUT_DEFAULT;
        const int cut = d > cfg->fill_rows ? d : cfg->fill_rows;
        *nrow_fill = vram_count_below(fb, (uint64_t)cut << cfg->logI);
    }
}

/* The bucket array's bytes at this geometry, through the SAME row-class
 * layout the allocation uses (bklay_make / bklay_slots_max), not an estimate
 * of it. --row-cap makes the per-region capacity depend on the row class, so
 * `nregion * cap * 4` is not the size of anything. 0 if the geometry does not
 * admit a 32-bit array, which the caller reads as "do not choose this". */
static inline size_t pipe_bucket_bytes(const fb_t *fb1, const fb_t *fb0,
                                       const bench_cfg_t *cfg, uint32_t jmax)
{
    const uint64_t X = ((uint64_t)1 << cfg->logI) * jmax;
    const uint64_t nregion = X >> cfg->log_region;
    uint64_t est1, est0, est;
    uint32_t cap;
    bklay_t lay;
    if (X > 0xffffffffull || !nregion || nregion > 0xffffffffull) return 0;
    est1 = pipe_est_records(fb1, (uint32_t)X);
    est0 = pipe_est_records(fb0, (uint32_t)X);
    est = est1 > est0 ? est1 : est0;
    cap = (uint32_t)(est / nregion) + BKLAY_MARGIN;
    lay = bklay_make(cap, cfg->row_cap, cfg->sieve_skip, cfg->logI,
                     cfg->log_region);
    if (!bklay_fits(lay, (uint32_t)nregion)) return 0;
    return (size_t)bklay_slots_max(lay, (uint32_t)nregion) * 4;
}

/* Slack for everything sized from the WORK rather than from the geometry:
 * pipe_td_grow's survivor buffers (set from the first q's actual count and
 * rarely grown after), the cofactor queue and its --cof-async spare (CQ_FLUSH
 * records, so cross-q and independent of the slab), the per-q lists and the
 * small tables. Measured against the real footprint on a 4090 at I16 and left
 * deliberately generous: this term is the model's whole margin for error, and
 * the error that matters is the one that makes a slab look affordable. */
#define PIPE_VRAM_SLACK ((size_t)768 << 20)

/* Device bytes a band needs with `jmax` rows to a slab. `slabbed` is whether
 * the plan has more than one slab, which decides the walk-cursor arrays. */
static inline size_t pipe_vram_model(const fb_t *fb1, const fb_t *fbs1,
                                     const fb_t *fb0, const fb_t *fbs0,
                                     const bench_cfg_t *cfg, uint32_t jmax,
                                     int slabbed)
{
    const uint64_t X = ((uint64_t)1 << cfg->logI) * jmax;
    const uint64_t nregion = X >> cfg->log_region;
    const uint64_t nbitword = X >> 5;
    const size_t bucket = pipe_bucket_bytes(fb1, fb0, cfg, jmax);
    /* A bucket workspace is its array, its per-region cursors and its
     * overflow counter; the whole set is allocated or none of it is. */
    const size_t ws = bucket + (size_t)nregion * 4 + 4;
    size_t b = 0;
    int nws = 1;                         /* the array both sides share       */
    int fa;                              /* a --fill-ahead form is possible  */

    if (!bucket) return (size_t)-1;      /* unrepresentable: never choose it */

    /* --fill-concurrent gives each side its own workspace. */
    if (cfg->fill_concurrent) nws++;
    /* --fill-ahead (one slab a q) and --slab-fill-ahead (several) are the two
     * forms of the same thing, both need --q-pipeline, and both take a
     * workspace. Which one a geometry admits is decided by `slabbed`, so
     * up-sizing the slab to a single slab a q SWAPS them rather than losing
     * one -- the memory is owed either way. */
    fa = cfg->q_pipeline && !cfg->fill_concurrent &&
         (slabbed ? cfg->slab_fill_ahead > 0 : cfg->fill_ahead != 0);
    if (fa) nws++;
    b += (size_t)nws * ws;

    /* --resieve-scan's index shares the bucket array's layout, so it is the
     * array's size again, plus the pair list it copies into. It needs the
     * fill gate and is excluded by --fill-concurrent. */
    if (cfg->resieve_scan && cfg->fill_gate && !cfg->fill_concurrent) {
        const uint32_t pc = cfg->resieve_scan_pairs ? cfg->resieve_scan_pairs
                                                    : (1u << 20);
        b += bucket + (size_t)pc * 8 + 8;
    }

    /* Bitmaps over the slab's positions: a survivor map a side, the two-sided
     * map, and --fill-gate's folded copy of it. */
    b += 2 * (size_t)nbitword * 4;                      /* S1, S0 survbits  */
    b += (size_t)nbitword * 4;                          /* d_two            */
    if (cfg->fill_gate && cfg->fill_gate_shift) {
        const uint64_t w = (nbitword + (1ull << cfg->fill_gate_shift) - 1)
                           >> cfg->fill_gate_shift;
        b += (size_t)w * 4;
    }

    /* Per factor-base entry, both sides. These do not move with the slab
     * size, so they do not decide between two candidates -- only whether
     * either of them fits at all. */
    for (int side = 0; side < 2; side++) {
        const fb_t *fb = side ? fb1 : fb0;
        const fb_t *fbs = side ? fbs1 : fbs0;
        uint32_t nrow = 0, nrow_fill = 0;
        vram_rows(fb, cfg, slabbed, &nrow, &nrow_fill);
        b += (size_t)fb->n * (4 + 4 + sizeof(plat_t) + 1); /* primes roots plat logp */
        if (slabbed) b += (size_t)fb->n * 2 * sizeof(uint64_t); /* walk_cur/next */
        b += (size_t)nrow_fill * 4;                       /* rowrt          */
        if (fbs) b += (size_t)fbs->n * (4 + 4 + 4 + 2 + 4); /* sp srt sg slp smag */
        /* --q-pipeline's alternate transform set, and the third walk cursor a
         * slabbed plan then needs. */
        if (cfg->q_pipeline && !cfg->fill_concurrent) {
            b += (size_t)fb->n * sizeof(plat_t) + (size_t)nrow_fill * 4;
            if (slabbed) b += (size_t)fb->n * sizeof(uint64_t);
        }
        /* --fill-ahead's third transform set; --slab-fill-ahead's fourth walk
         * cursor is side 1's alone, counted once below. */
        if (fa && !slabbed)
            b += (size_t)fb->n * sizeof(plat_t) + (size_t)nrow_fill * 4;
    }
    if (fa && slabbed) b += (size_t)fb1->n * sizeof(uint64_t);  /* walk_x */

    b += PIPE_VRAM_SLACK;
    return b;
}

/* What run_pipeline decided, and the numbers it reports. */
typedef struct {
    slab_plan_t plan;           /* the plan to run                         */
    uint32_t    regions;        /* its target; SLAB_PERF_REGIONS if kept   */
    size_t      model;          /* modelled bytes for `plan`               */
    size_t      model_default;  /* modelled bytes for the default plan     */
    int         fits;           /* n footprints + headroom fit free memory */
} pipe_slab_choice_t;

/* What the chooser keeps free: the display, the model's own error, and
 * whatever else the host is running. N instances need N footprints and share
 * ONE headroom -- the margin is not a per-pipeline cost, so it does not
 * multiply. */
static inline size_t pipe_vram_headroom(size_t totalB)
{
    const size_t gib = (size_t)1 << 30;
    return totalB / 10 > gib ? totalB / 10 : gib;
}

/* Whether the caller should consult free memory for the slab target at all.
 *
 * HERE RATHER THAN AT THE CALL SITE so it is host-testable: the call site is
 * in pipeline.cuh and needs a GPU to reach, and "the chooser is off by
 * default" is a policy that must not be able to flip back silently. The
 * default is OFF because it was measured -- see bench.h's slab_vram comment.
 *
 * --slab-j is the operator's own plan and a saved tuning entry is a
 * measurement of this job on this card; a model must not overrule either. */
static inline int pipe_slab_vram_enabled(const bench_cfg_t *cfg)
{
    return cfg->slab_vram && !cfg->slab_j && cfg->tuned_nslab <= 0;
}

/* Pick the slab target from free memory: the largest of 4x, 2x the default
 * whose modelled footprint fits with headroom, else the default. Returns 1 if
 * it up-sized, 0 if it kept the default.
 *
 * TAKES free/total RATHER THAN CALLING cudaMemGetInfo, so the decision is
 * host-testable at any memory size -- the behaviour that matters here (which
 * candidate wins at which free figure) is otherwise only observable on the
 * one card you happen to have.
 *
 * The caller must still gate on pipe_slab_vram_enabled() before calling:
 * this function does not know what else measured the plan, and a model must
 * not overrule a measurement. */
static inline int pipe_slab_choose(const fb_t *fb1, const fb_t *fbs1,
                                   const fb_t *fb0, const fb_t *fbs0,
                                   const bench_cfg_t *cfg, uint32_t pmax,
                                   const slab_plan_t *base, int ninst,
                                   size_t freeB, size_t totalB,
                                   pipe_slab_choice_t *out)
{
    const size_t headroom = pipe_vram_headroom(totalB);
    const size_t n = (size_t)(ninst > 0 ? ninst : 1);
    out->plan = *base;
    out->regions = SLAB_PERF_REGIONS;
    out->model_default = pipe_vram_model(fb1, fbs1, fb0, fbs0, cfg,
                                         base->jmax, base->enabled);
    out->model = out->model_default;
    /* The default is the fallback whether or not it fits: one pipeline ran it
     * before any of this existed. `fits` only says whether it does, for
     * --instances auto and for the warning at the call site. */
    out->fits = out->model_default != (size_t)-1 &&
                out->model_default * n + headroom <= freeB;
    for (int k = 2; k >= 1; k--) {
        slab_plan_t P2;
        size_t m;
        const uint32_t r = (uint32_t)SLAB_PERF_REGIONS << k;
        if (slab_make_plan_r(cfg->logI, cfg->log_region, cfg->J, pmax, 0u, r,
                             &P2))
            continue;
        if (P2.jmax <= base->jmax) continue;   /* a safety cap already binds */
        m = pipe_vram_model(fb1, fbs1, fb0, fbs0, cfg, P2.jmax, P2.enabled);
        if (m == (size_t)-1 || m * n + headroom > freeB) continue;
        out->plan = P2;
        out->regions = r;
        out->model = m;
        out->fits = 1;
        return 1;
    }
    return 0;
}

#endif  /* CUDA_SIEVE_VRAM_MODEL_H */
