/* slabcal.cuh -- ask the card what slab size it wants, at startup.
 *
 * Included from pipeline.cuh AFTER pipe_impl_any and BEFORE run_pipeline,
 * since it calls the former and is called by the latter.
 *
 * ---- why this exists -------------------------------------------------- *
 *
 * slab.h's auto policy is one constant, SLAB_PERF_REGIONS, for every GPU.
 * It was measured on an RTX 3090 and an RTX 5070, and its own comment already
 * records that an L40 wanted twice it and calls the question "a per-card
 * autotune candidate". A sweep of twelve cards (2026-12-12, c183 at logI 15,
 * 288 q, the ladder 1..64 slabs, every arm byte-identical at 13,438 relations
 * / sha 51d61b75) settled it: the policy resolves to ONE slab per q on every
 * card measured, and one slab is optimal on four of twelve.
 *
 *   card          L2      best    auto costs
 *   GTX 1080 Ti   2.75 MB  8 slabs   60.7%
 *   TITAN Xp      3 MB     4         46.9%
 *   Tesla T4      4 MB     4         44.6%
 *   Quadro RTX 6000 6 MB   2         16.6%
 *   RTX 2080 Ti   5.5 MB   4         14.9%
 *   V100 32GB     6 MB     4         12.9%
 *   RTX A5000     6 MB     2          4.7%
 *   A10           6 MB     2          3.2%
 *   RTX 3090      6 MB     1          0%
 *   A100-SXM4    40 MB     1          0%
 *   H200         60 MB     1          0.2%
 *   RTX 4090     72 MB     1          0%
 *
 * NO CONSTANT CAN SERVE THAT TABLE, in either direction. Pinning 4 slabs --
 * right for five of the twelve -- costs the A100 40%, the 4090 52% and the
 * 3090 14%. Pinning 1 is what shipped. The large-cache cards are punished by
 * over-slabbing as hard as the small-cache ones are by under-slabbing.
 *
 * NOR IS A COMPILED TABLE HONEST YET. Total L2 orders the penalty and
 * nothing else computable does: SM count inverts it (the 64-SM A5000 beats
 * the 80-SM V100 and the 72-SM RTX 6000), and L2 per SM is refuted outright
 * (the 3090 has the smallest share of any card in the table and the smallest
 * penalty). But the three 6 MB Ampere parts still want 2, 2 and 1 slabs with
 * no mechanism separating them, and twelve points with two confounded
 * parameters predicts nothing about a card nobody has run. A
 * tuned_card_defaults entry would be silently wrong for every GPU not in it,
 * which on a volunteer project is most of them.
 *
 * So ask the hardware. It costs a handful of special-q at startup, against a
 * work unit measured in hours, and it answers for the card in front of it.
 *
 * ---- what makes the search safe --------------------------------------- *
 *
 * EVERY ONE OF THE TWELVE CURVES IS UNIMODAL: monotone down to its optimum
 * and monotone up after it, no local minima anywhere, at every rung from 1 to
 * 64 slabs. That is what lets a directional walk stop at the first rung that
 * does not pay and still be right. A fixed three-point probe -- what the HIP
 * and Metal ports do -- cannot reach 8 slabs from 1, which is where the
 * 1080 Ti's 60.7% lives.
 *
 * It also bounds the cost of a wrong answer. Near the optimum the curve is
 * flat (the 2080 Ti's best two rungs differ by 1.6%, the RTX 6000's by 0.5%),
 * so a noise-induced one-rung miss costs a few percent; far from it the curve
 * is steep, so the rungs that matter announce themselves (the 1080 Ti's first
 * step down is 21.8%). The measured per-card noise floor in that sweep was
 * 0.2-1.0%, taken for free from `--slab-j auto` against `--slab-j 16384`,
 * which resolve to the same configuration.
 *
 * ---- and what it measures --------------------------------------------- *
 *
 * PER-Q WALL OF A PROBE BAND, with the cofactoriser off. Not the sieve stage:
 * trial division, resieve and classify run once per slab, so the cost of a
 * finer plan does not stop at the sieve, and the sieve figure also credits a
 * multi-slab probe with slab-under-TD overlap that a one-slab probe cannot
 * earn -- ranked on it, rungs near a tie lean toward more slabs. The usual
 * objection to wall, that it carries the cofactoriser, does not apply: the
 * probe runs without one. The 12-card sweep ranked rungs on wall, so this is
 * also the quantity the table above was validated on. (The first version of
 * this file ranked on the sieve and argued against wall; review caught it.)
 *
 * BEST OF TWO PER RUNG, because the first time anything runs it is slow for
 * reasons that have nothing to do with the plan: the GPU ramping out of idle
 * clocks, CUDA 12's lazy module loading (on first launch of each kernel, and
 * the unslabbed and slabbed paths are DIFFERENT instantiations, so both the
 * one-slab and the first multi-slab rung pay it), a cold L2, a cold
 * allocator. Measured on a T4, the one-slab base read 320.6 ms in one
 * process and 294.2 in the next -- a 9% spread on the rung every later one
 * is compared against. Inflating the base is the dangerous direction: it
 * makes the first step down look like a gain, and on a big-cache card the
 * first step down costs 27-32% (A100, RTX 4090). The second reading of each
 * rung is warm; the minimum is the honest one.
 *
 * Every rung is timed on the SAME special-q -- the run's real first one -- so
 * nothing about which q it is enters the comparison.
 *
 * KNOWN RESIDUAL BIAS, bounded: a real one-slab band keeps two special-q in
 * flight under --q-pipeline, and a one-q probe cannot, while a multi-slab
 * probe still overlaps its own slabs. So one slab is slightly handicapped
 * here. The sweep bounds what that can cost: the only card where the top two
 * rungs were within the 2% margin is the RTX 3090 (40.29 vs 40.66 ms/q), so
 * the worst case is a ~1% miss on a knife-edge card, against 3-61% won
 * elsewhere.
 */
#ifndef CUDA_SIEVE_SLABCAL_CUH
#define CUDA_SIEVE_SLABCAL_CUH

/* A step must beat the incumbent by this much to be taken.
 *
 * Twice the 0.2-1.0% run-to-run spread the sweep measured on 288-q bands, and
 * the tie goes to the incumbent on purpose: fewer slabs is less bucket memory
 * and one fewer walk of every bucketed entry's lattice state, so a dead heat
 * is not a draw. A one-q probe is noisier than a 288-q band, which is what
 * best-of-two is for (see "BEST OF TWO" above); the margin is not asked to
 * absorb a cold first reading. On the sweep's twelve cards the narrowest real
 * gain was the A10's first step, 3.0-3.3% of wall depending on the round, and
 * the RTX 3090's top two rungs (40.29 vs 40.66) are the one pair inside it. */
#define SLABCAL_MIN_GAIN 0.02

/* A ceiling on RUNGS, not on probes (each rung is probed SLABCAL_REPEATS
 * times): the walk stops itself at the first rung that does not pay, so this
 * only bounds a pathological curve. 8 reaches 128 slabs from one, well past
 * the 64 the sweep found monotonically awful.
 *
 * What a probe costs, measured on a T4 (the expensive case: four rungs, the
 * walk down to 4 slabs and the one beyond it): 1.4-1.5 s for four single
 * probes, ~0.37 s each, so ~3 s at best of two, against a work unit
 * measured in hours. */
#define SLABCAL_MAX_RUNGS 8
#define SLABCAL_REPEATS   2

/* One throwaway band of one special-q at `rows` rows/slab. Returns its wall
 * clock per q in ms, or -1 if that rung could not be planned or did not
 * finish.
 * `*jmax_out` is the plan that ACTUALLY ran, which near a clamp is not
 * `rows`; it is what must be reported and, if it wins, reused. */
static double slabcal_probe(const fb_t *fb1, const fb_t *fbs1,
                            const fb_t *fb0, const fb_t *fbs0,
                            const qsel_t *qlist, const poly_t *POLY,
                            const bench_cfg_t *cfg, uint32_t pmax,
                            uint32_t rows, uint32_t *jmax_out, int *rc_out)
{
    slab_plan_t cplan;
    bench_cfg_t ccfg = *cfg;
    int rc;

    *rc_out = PIPE_RC_OK;
    if (!rows || slab_make_plan(cfg->logI, cfg->log_region, cfg->J, pmax,
                                rows, &cplan))
        return -1.0;
    *jmax_out = cplan.jmax;

    /* A probe must not be able to write. Every output path is cleared rather
     * than relied upon to stay shut: with no --relations there is no .part
     * and so no checkpoint, which is the one that would otherwise let a
     * discarded q into a resumable file. --cofgate and --qlist are read-only
     * and stay.
     *
     * cofactor OFF is not merely an output question. Inline ECM/rho runs
     * whether or not a relation path is set, it does not depend on the slab
     * plan, and it is the single most expensive thing in a band -- paying for
     * it once per rung would multiply the calibration's cost for a number
     * nothing here reads.
     *
     * inst NULL so a probe cannot recurse into --instances; nq_max 1 and a
     * NULL generator so the band is exactly qlist[0] and stops. */
    ccfg.relations = NULL; ccfg.candidates = NULL; ccfg.emit = NULL;
    ccfg.emit_cof  = NULL; ccfg.dump       = NULL; ccfg.survbits = NULL;
    ccfg.other_bits = NULL;
    ccfg.stopfile  = NULL; ccfg.logpath    = NULL;
    ccfg.cofactor  = 0;    ccfg.td_verify  = 0;
    ccfg.target_rels = 0;  ccfg.nq_max     = 1;
    ccfg.resume    = 0;    ccfg.restart    = 0;
    ccfg.inst      = NULL; ccfg.instances  = 1;
    ccfg.slab_j    = cplan.jmax;
    ccfg.calib_pass = 1;

    /* Dispatched through pipe_impl_any exactly as the real band is, NOT
     * forced to <true>: near a clamp a rung can resolve to an unslabbed plan,
     * and the run that used it would take the <false> specialisation. Timing
     * it as <true> would charge it slab overhead the real run never pays and
     * bias the rung it is being compared against. */
    /* stdout muted as well as the log: a probe prints a band's whole setup --
     * bucket sizing, grids, the q-pipeline decision -- at a plan the real band
     * will not run, and scripts read that output with grep. tune.sh decides
     * whether --slab-fill-ahead can run from "--q-pipeline: each slab's
     * sieve...", which any multi-slab probe prints even on a job whose real
     * plan is one slab. stderr stays: see slabcal_why below. */
    {
        const int muted = bench_stdout_mute();
        runlog_quiet(1);
        bench_boinc_progress_suspend(1);
        rc = pipe_impl_any(&cplan, fb1, fbs1, fb0, fbs0, qlist, 1u, NULL, POLY,
                           &ccfg);
        bench_boinc_progress_suspend(0);
        runlog_quiet(0);
        bench_stdout_restore(muted);
    }

    *rc_out = rc;
    if (rc != PIPE_RC_OK || g_pipe_band_wall_ms < 0.0) return -1.0;
    return g_pipe_band_wall_ms;
}

/* Why a probe did not finish, for the one line the calibrator prints. The
 * probe ran with the run log quiet, so this line is the only record a BOINC
 * project gets of a fault inside one: it names the band's own outcome and,
 * where the runtime holds one, the CUDA error, so a probe that hit a device
 * fault does not read like a curve that turned. */
static const char *slabcal_why(int rc, char *buf, size_t n)
{
    const cudaError_t e = cudaPeekAtLastError();
    const char *what =
        rc == PIPE_RC_NOVRAM      ? "did not fit in memory" :
        rc == PIPE_RC_STOPPED     ? "stopped by a signal or stop file" :
        rc == PIPE_RC_DEGRADED    ? "it skipped slabs or lost records past the degrade limit" :
        rc == PIPE_RC_UNSUPPORTED ? "the build is too narrow for this q" :
        rc == PIPE_RC_OK          ? "it reported no special-q" :
                                    "it failed";
    if (e != cudaSuccess)
        snprintf(buf, n, "%s; CUDA: %s", what, cudaGetErrorString(e));
    else
        snprintf(buf, n, "%s", what);
    return buf;
}

/* Walk the slab ladder downward from the auto plan and return the rows/slab
 * to force, or 0 to keep auto. `auto_plan` is the plan slab.h just built.
 *
 * DOWNWARD ONLY, and that is a boundary rather than a shortcut. The auto
 * plan's jmax is the performance policy's memory intent; above it, bucket
 * memory is a free-VRAM question and --slab-vram is the mechanism that owns
 * it (vram_model.h). A probe also allocates less than the real band will --
 * it runs with the cofactoriser off -- so a rung that fitted here and not
 * there would be the worst possible way to learn the difference. On all
 * twelve cards of the sweep auto resolved to one slab, the top of the
 * ladder, so there was nowhere above it to go in any case. */
static uint32_t slabcal_rows(const fb_t *fb1, const fb_t *fbs1,
                             const fb_t *fb0, const fb_t *fbs0,
                             const qsel_t *qlist, uint32_t nq,
                             const poly_t *POLY, const bench_cfg_t *cfg,
                             uint32_t pmax, const slab_plan_t *auto_plan)
{
    const uint32_t quantum = slab_row_quantum(cfg->logI);
    const double t_start = host_ms();
    double best_ms = -1.0, base_ms = -1.0;
    uint32_t best_rows = 0, cur = 0;
    int nprobe = 0, rc = PIPE_RC_OK;

    if (!cfg->slab_calib || cfg->slab_j || !quantum || !nq || !qlist)
        return 0;
    /* --slab-vram is the operator asking for the OTHER slab policy, which
     * sizes from free memory rather than from speed. Two mechanisms moving
     * one number is how the HIP fork's calibration came to be overridden on
     * every calibrated run; this build refuses to run both. */
    if (pipe_slab_vram_enabled(cfg)) return 0;
    /* DOES run under an applied saved-tuning entry. tune.sh calibrates once
     * and pins every arm it times to that plan (it reads the slab-calib line
     * printed below), so an entry's knobs were timed on the plan calibration
     * picks -- and production calibrating again is what lands it back there.
     * Declining here would do the opposite: run the knobs on the built-in
     * plan they were never timed on, and lose the calibration's gain on
     * exactly the cards someone cared enough to tune. If the two runs land in
     * different slab classes, run_pipeline's tuned-plan note says so. */

    /* DELIBERATELY NOT gated on the performance trigger having fired.
     *
     * The HIP and Metal ports skip calibration when slab_perf_jmax() reports
     * that the geometry sits inside the hysteresis band and should not be
     * split for performance alone. That gate would have skipped EVERY CARD IN
     * THE TABLE ABOVE: at logI 15 with J 16384 and --region 14 the area is
     * exactly one target, under the two-target split trigger, which is
     * precisely why auto returns one slab -- and one slab is the answer that
     * costs the 1080 Ti 60.7%. The case the gate excludes is the case worth
     * measuring. */

    cur = auto_plan->jmax;
    printf("\n  slab calibration: walking down from %u rows/slab against"
           " q=%llu, this run's first special-q (wall ms/q, best of %d)\n",
           cur, (unsigned long long)qlist[0].q, SLABCAL_REPEATS);

    for (int rung = 0; rung < SLABCAL_MAX_RUNGS; rung++) {
        uint32_t jmax = 0;
        double ms = -1.0;

        /* Best of SLABCAL_REPEATS: see "BEST OF TWO" above. A failure on any
         * repeat makes the rung unusable -- a plan that faults one time in
         * two is not one to run a work unit on. */
        for (int k = 0; k < SLABCAL_REPEATS; k++) {
            const double t = slabcal_probe(fb1, fbs1, fb0, fbs0, qlist, POLY,
                                           cfg, pmax, cur, &jmax, &rc);
            nprobe++;
            if (t < 0.0) { ms = -1.0; break; }
            if (ms < 0.0 || t < ms) ms = t;
        }
        if (ms < 0.0) {
            /* A rung that cannot be planned or does not finish is a stop, not
             * a failure of the run: the real band has not started and keeps
             * whatever was best so far, or auto. Named, with its reason,
             * because a silent stop here reads exactly like a curve that
             * turned. To stderr, which a BOINC project gets back. */
            char why[256];
            fprintf(stderr, "    %6u rows/slab: not usable (%s); slab"
                    " calibration stops here\n", cur,
                    slabcal_why(rc, why, sizeof why));
            break;
        }
        {
            const uint32_t nsl = ((uint32_t)cfg->J + jmax - 1u) / jmax;
            if (best_ms < 0.0) {
                base_ms = best_ms = ms;
                best_rows = jmax;
                printf("    %6u rows/slab, %2u slab%s: %8.2f  (the built-in"
                       " default)\n", jmax, nsl, nsl == 1 ? " " : "s", ms);
            } else {
                const double d = 100.0 * (ms - best_ms) / best_ms;
                const int better = ms < best_ms * (1.0 - SLABCAL_MIN_GAIN);
                printf("    %6u rows/slab, %2u slab%s: %8.2f  %+6.1f%%%s\n",
                       jmax, nsl, nsl == 1 ? " " : "s", ms, d,
                       better ? "" : "   <- no gain; stopping");
                if (!better) break;
                best_ms = ms; best_rows = jmax;
            }
        }
        /* The next rung down, quantised. Halving a row count that is already
         * at the quantum floors at zero and slab_make_plan refuses it, so the
         * ladder ends itself. */
        {
            uint32_t next = jmax / 2u;
            next -= next % quantum;
            if (!next || next >= jmax) break;
            cur = next;
        }
    }

    if (best_rows == 0 || best_rows == auto_plan->jmax || base_ms <= 0.0) {
        printf("  slab calibration: keeping the built-in default, %u"
               " rows/slab (%.1f s, %d probe%s)\n", auto_plan->jmax,
               (host_ms() - t_start) / 1000.0, nprobe,
               nprobe == 1 ? "" : "s");
        runlog_note("slab-calib", "default %u rows/slab kept, %d probes",
                    auto_plan->jmax, nprobe);
        /* For tune.sh, which pins every arm it times to this plan with
         * --slab-j: one fixed format, printed whatever the outcome. */
        printf("slab-calib: %u rows/slab\n", auto_plan->jmax);
        return 0;
    }
    {
        const uint32_t nsl = ((uint32_t)cfg->J + best_rows - 1u) / best_rows;
        printf("  slab calibration: %u rows/slab, %u slab%s -- %.1f%%"
               " faster than the built-in default (%.1f s, %d probes)\n",
               best_rows, nsl, nsl == 1 ? "" : "s",
               100.0 * (base_ms - best_ms) / base_ms,
               (host_ms() - t_start) / 1000.0, nprobe);
        runlog_note("slab-calib", "%u rows/slab (%u slabs), %.2f ms/q"
                    " against %.2f at the default %u, %d probes",
                    best_rows, nsl, best_ms, base_ms, auto_plan->jmax, nprobe);
        printf("slab-calib: %u rows/slab\n", best_rows);
    }
    return best_rows;
}

#endif  /* CUDA_SIEVE_SLABCAL_CUH */
