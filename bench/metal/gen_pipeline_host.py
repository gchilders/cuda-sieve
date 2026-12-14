#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Porting aid, NOT part of the build. Produces pipeline_host.inc from
# pipeline.cuh -- ~4,000 lines of host orchestration with no device code in it
# at all. This is the file the Phase 3 shim was built for: with metal_rt.h
# presenting CUDA's names and CUDA's blocking semantics, the port is close to
# a rename pass.
#
# The one thing renaming cannot do is the kernel names. Every launch here sits
# inside a function templated on `bool SLABBED`, so the mangled name cannot be
# formed textually -- the same problem cf_run_rounds<L> had. Those become a
# ternary over the two concrete names, which the compiler folds.
import re, sys
sys.path.insert(0, "bench/metal")
from portlib import (_split_args, rewrite_host, apply_renames,
                     kernel_param_defaults, kernel_param_types, pad_launch_defaults, KERNEL_SRCS,
                     COFQ_METAL_FIELDS)

SRC = 'bench/pipeline.cuh'
OUT = 'bench/metal/pipeline_host.inc'
src = open(SRC).read()

# ---- upstream's slab calibration (main 101cbfc) ---------------------------
# pipeline.cuh #includes slabcal.cuh between pipe_impl_any and run_pipeline.
# It is host code, but it names cudaPeekAtLastError/cudaGetErrorString, so it
# must pass through the same rename table as the rest of this file rather than
# be #included as CUDA source. Inlined here, BEFORE rewrite_launches and
# apply_renames, so it is transformed exactly as the code around it is.
#
# This REPLACES the Metal port's own calibrator (plan 8g, metal/slab_calib.inc,
# deleted). Upstream's is the same idea measured better: a directional walk
# down the whole slab ladder, best of two per rung, ranked on wall with the
# cofactoriser off, where 8g timed three fixed sizes once each and was gated
# off below the performance trigger. Its probes are silenced with upstream's
# own runlog_quiet / bench_stdout_mute / bench_boinc_progress_suspend, which
# retires the g_runlog_quiet drift-ledger row.
_SLABCAL_INC = '#include "slabcal.cuh"'
assert src.count(_SLABCAL_INC) == 1, 'pipeline.cuh: slabcal.cuh include not unique'
src = src.replace(_SLABCAL_INC,
                  '/* ---- inlined from bench/slabcal.cuh by gen_pipeline_host.py ---- */\n'
                  + open('bench/slabcal.cuh').read(), 1)

# Every launch, and every kernel template-id used as a value (pipe_apply_kern's
# returns, cudaFuncSetAttribute and occupancy arguments), becomes a run-time
# name via mtlKernelName -- the same rewrite the device generators run to
# decide which instances to BUILD, so the two cannot disagree.
src, nl, nv = rewrite_host(src)
print('  %d launches and %d kernel values rewritten' % (nl, nv))

# The apply threadgroup width: every site, see portlib.retune_apply_threads.
from portlib import retune_apply_threads
src, n_athr = retune_apply_threads(src, 'pipeline.cuh')
print('  apply threads default 512 -> 192 at all %d sites' % n_athr)

src = apply_renames(src)

# ---- pipeline.cuh holds no device code -----------------------------------
# upstream 2a3dfb0 once put k_resieve_bucket and rb_mod here; the unified tree
# (42d7a52) removed both, so the file is host orchestration only again -- the
# premise in the header above. ASSERTED, on code only (a message quoting
# __ballot_sync is prose): device code here would be compiled into the host
# translation unit, where `__global__` and `__shared__` mean nothing.
from portlib import _code_mask
_cm = _code_mask(src)
for _gone in ('__global__', '__device__', '__shared__', '__ballot_sync', '__syncthreads'):
    _hits = [m.start() for m in re.finditer(re.escape(_gone), src) if _cm[m.start()]]
    assert not _hits, ('device code in the host file: %s at offset %d -- move it to'
                       ' a kernel generator' % (_gone, _hits[0]))


# ---- k_apply needs no special case any more -------------------------------
# This generator used to carry four: a regex turning cudaFuncSetAttribute on
# k_apply into a hand-spelled name, the SSTAIL instance chosen through a
# hand-written ternary of four literal names, its launch rewritten by hand
# because the callee was a variable, and a threadgroup length that dropped
# the slice-log table. All four are gone:
#   - pipe_apply_kern / pipe_apply_ovf_kern RETURN kernel template-ids, which
#     rewrite_host turns into mtlKernelName(...) like every other kernel value,
#     so the attribute, occupancy and launch sites name exactly the instance
#     the device generators build -- no name is spelled twice;
#   - the launch through the `apply_kern` variable is rewritten generically;
#   - the unified tree's k_apply_smem (bench_kernels.cu) is the ONE definition
#     of the length and has no slice-log term (the table left shared memory in
#     main itself, MERGE_PLAN 4.1), so there is nothing to subtract.

# ---- --instances auto never picks 2 on Metal -----------------------------
# upstream 00e2c8a makes `auto` the default, and auto can choose two whole
# pipelines on two host threads. NOTHING in this port has ever run that: the
# only two-thread path here is --cof-async, and the one experiment that let two
# threads into metal_rt more deeply (dropping g_lock across the GPU wait)
# produced a 288-q band with 3,054 of 13,485 relations WRONG while every gate
# passed, because every gate is single-threaded or single-q.
#
# So auto resolves to one here. An explicit `--instances N` is left working --
# this is "untested", not "known broken", and the way to test it is to ask for
# it -- but it warns, because the failure mode demonstrated above is silent
# wrong relations rather than a crash.
_inst_old = "            ninst = c2.fits && (!want || c2.regions == c1.regions) ? 2 : 1;"
_inst_new = chr(10).join([
    "            /* METAL: one. See metal/gen_pipeline_host.py -- two host",
    "             * threads against the shim is an untested path whose",
    "             * demonstrated failure mode is silently wrong relations,",
    "             * and no gate in this tree exercises it. */",
    "            ninst = 1;",
    "            (void)c2; (void)want;"])
assert src.count(_inst_old) == 1, '--instances auto choice shape changed'
src = src.replace(_inst_old, _inst_new, 1)

_warn_old = "    if (IP && ninst >= 2) {"
_warn_new = chr(10).join([
    "    if (IP && ninst >= 2)",
    "        fprintf(stderr, \"  warning: --instances %d runs %d pipelines on %d host\"",
    "                        \" threads, which this Metal port has never tested; the\"",
    "                        \" failure mode to watch for is wrong relations, not a\"",
    "                        \" crash. --instances 1 is the tested path.\\n\",",
    "                ninst, ninst, ninst);",
    "    if (IP && ninst >= 2) {"])
assert src.count(_warn_old) == 1, 'instances dispatch shape changed'
src = src.replace(_warn_old, _warn_new, 1)
print('  --instances auto resolves to 1; an explicit N warns')

# HIP's fleet-aggregation line, ported. stderr, because stderr.txt is the only
# per-task output a real BOINC client keeps (upstream's "slab-calib:" line is
# stdout and its runlog note needs --log) -- the point is to learn, across many
# volunteers' actual Apple GPUs, which plan each one's calibration picks,
# without having to reproduce every machine by hand. Unconditional now:
# upstream's calibrator runs at every geometry, so every task has a decision.
_boinc_marker = "    /* The A/B record path leaves no other trace"
assert src.count(_boinc_marker) == 1, 'run_pipeline body shape changed'
src = src.replace(_boinc_marker, """#ifdef HAVE_BOINC
    fprintf(stderr, "BOINC: slab plan: %u rows/slab, %u slab%s%s\\n",
            plan.jmax, plan.nslab, plan.nslab == 1 ? "" : "s",
            calib_rows ? " (calibrated on this GPU)"
            : cfg->slab_j ? " (--slab-j forced)" : " (built-in default)");
#endif
""" + _boinc_marker, 1)
print('  status line reports who decided; BOINC slab-plan line added')

# ---- NO curves-per-round derivation any more (8n is dropped) --------------
# This port used to pass cofq_init two extra arguments and run every flush on
# a derived Q->ecm_rounds, aiming at 2 curves per round (plan 8n/8o). That was
# validated at B1 2000, far past ECM saturation, where WHICH sigmas run cannot
# change the relation set. The unified tree's defaults (bench.h,
# COF_AUTO_CURVES 8 x 4 rounds on a low B1 ladder) sit BELOW saturation --
# upstream's own measurement is that 6 curves instead of 8 costs relations --
# and CLAUDE.md already records 8n losing 0.18% of relations at B1 200. So the
# Metal build runs upstream's schedule unchanged, and its relations can be
# compared byte for byte with the CUDA build's. Any re-shaping is a 6.5
# measurement against that reference, not a default carried forward.

# upstream dae6cca's three new messages name CUDA, and this binary is not
# CUDA. 9z-g scanned every fprintf(stderr, ...) in the port and got the count
# to zero; these are the first regression of that since, and they arrived
# through shared code rather than through anything written here. Metal-side
# only -- pipeline.cuh keeps its own wording. Anchored on fragments with no
# escapes in them: the message is split across source lines and spelling the
# join needs a backslash-n that has to survive being written BY a generator
# INTO a generator, which it did not the first time.
# (The flush thread's own message was reworded upstream, "cannot select the
# assigned device", and needs nothing.) slabcal.cuh, inlined above, adds one.
for _o, _n in [("%s; CUDA: %s", "%s; Metal: %s"),
               ("cannot read the current CUDA device",
                "cannot read the current Metal device"),
               ("instance %d: cannot select CUDA device %d",
                "instance %d: cannot select Metal device %d")]:
    assert src.count(_o) == 1, 'device-selection message shape changed: ' + _o
    src = src.replace(_o, _n, 1)
print('  device-selection messages say Metal, not CUDA')

# ---- cofa_wait copies back the Metal-only cofq_t fields ------------------
# Under --cof-async (the default) the flush runs on A->F, a copy of Q, and
# cofa_wait copies back only the fields upstream names. Every field the Metal
# build adds to cofq_t (portlib.COFQ_METAL_FIELDS, declared by
# gen_cofac_host.py from the same list) was therefore reset after every flush:
# the no-progress park could never latch and the over-bound report's
# high-water dedupe never held, so the line could repeat every flush into a
# volunteer's stderr.txt.
#
# mix_seen too, though it is upstream's: without it the once-per-process
# "cofactor mixed-width: side N schedule" line prints every flush under async.
# Upstream has the same omission (and width_prev_valve's, which only its valve
# reads; this build's valve keeps no such branch). Log noise only -- no
# relation depends on either -- so carried back here and reported, not fixed
# in shared code.
_cw = "    Q->valve_parked = A->F.valve_parked;\n"
assert src.count(_cw) == 1, 'cofa_wait copy-back shape changed'
src = src.replace(_cw, _cw
    + "    /* Metal: see metal/gen_pipeline_host.py and portlib.COFQ_METAL_FIELDS. */\n"
    + ''.join('    Q->%s = A->F.%s;\n' % (n, n) for _t, n, _c in COFQ_METAL_FIELDS)
    # cofq_t declares mix_seen only under CF_LMAX >= 4 (cofac.cuh), and
    # CF_LMAX=3 is a shippable build: guard it exactly as its declaration is.
    + "#if CF_LMAX >= 4\n"
    + "    memcpy(Q->mix_seen, A->F.mix_seen, sizeof Q->mix_seen);\n"
    + "#endif\n", 1)
_decl = re.search(r'#if CF_LMAX >= 4\n(?:[^#\n]*\n)*?\s*uint8_t\s+mix_seen\[2\];', open('bench/cofac.cuh').read())
assert _decl, 'cofq_t.mix_seen is no longer declared under #if CF_LMAX >= 4: match the guard above'
print('  cofa_wait copies back %d Metal-only cofq_t fields and mix_seen'
      % len(COFQ_METAL_FIELDS))

# ---- pay_e14's inline flush joins an in-flight async flush first ----------
# The deferred E[14] join (--q-pipeline --td-ahead, multi-slab, --cofactor)
# grows the candidate capacity mid-q and, when that overfills the queue,
# flushes it INLINE on the q-loop thread. Every other band-thread flush site
# joins an in-flight --cof-async flush first ("Every band-thread use of Q.n or
# Q.nrel joins an in-flight flush first", pipeline.cuh); this one does not.
# So two flushes could run at once on the same QO -- its device buffers, host
# readback arrays and relation writer -- the inline one's relations could
# reach the file AHEAD of the in-flight batch (breaking the byte-identity with
# the inline path the handover comment promises), and the next cofa_wait would
# copy the in-flight flush's stale nrel/nseen/steering over what the inline
# flush had just added, so the checkpoint's relation count would undercount.
# Rare (capacity growth coinciding with a full queue) and present in the CUDA
# build too -- reported upstream; fixed here in the generator. The join is a
# no-op when nothing is in flight.
_pe_old = """                    if (Q.n + pnacc > Q.cap) {
                        const double j0 = host_ms();
                        if (pipe_td_record_join(&C, &tm)) return -1;
"""
_pe_new = """                    if (Q.n + pnacc > Q.cap) {
                        /* Metal: join an in-flight --cof-async flush before
                         * flushing inline (metal/gen_pipeline_host.py). Under
                         * the flush's watchdog phase, or a stall here would
                         * be reported as trial division. */
                        wd_phase("slab.cofq_flush");
                        if (cof_async && A.busy && cofa_wait(&A, &Q)) return -1;
                        const double j0 = host_ms();
                        if (pipe_td_record_join(&C, &tm)) return -1;
"""
assert src.count(_pe_old) == 1, 'pay_e14 inline-flush shape changed'
src = src.replace(_pe_old, _pe_new, 1)
print('  pay_e14 joins an in-flight async flush before its inline flush')

# ---- the cofactor HANDOVER BARRIER: upstream's now, and asserted ---------
# This generator used to insert one inside cofa_start, carry its result to the
# flush thread (bar_rc) and bail there. Upstream e8480db now runs the same
# barrier in the q loop, immediately before cofa_wait/cofa_start, and fails
# the band with `rc = -1; break` BEFORE any flush thread exists -- so there is
# nothing left to carry, and the insertion, the capture and the bail are gone
# (with them the PIPE_BARRIER_FORCE_FAIL hook, which no gate referenced).
#
# On Metal mtlStreamSynchronize(0) is sync(&g_default), the identical
# operation the insertion performed. But METAL DEPENDS ON THIS BARRIER MORE
# THAN CUDA DOES: two MTLCommandQueues have no ordering at all and hazard
# tracking is per queue, so without it the flush thread reads whatever
# k_cof_enqueue has managed to write -- silently, exit 0, wrong relation
# count. So its presence is ASSERTED: if upstream ever moves or drops it,
# this generator fails here rather than the port losing relations.
_bar = """                    if (cof_async) {
                        /* THE HAND-OVER BARRIER."""
assert src.count(_bar) == 1, 'upstream cofactor handover barrier moved or gone'
_bi = src.index(_bar)
_bseg = src[_bi:src.index('cofa_start(&A, &Q, &QO, cfg, blocks, fr);', _bi)]
assert 'if (CUDA_CHECKED(mtlStreamSynchronize(0))) {' in _bseg and \
       'rc = -1; break;' in _bseg, 'handover barrier no longer syncs stream 0 and fails the band'
print('  upstream cofactor handover barrier present before cofa_start (asserted)')



assert 'ecm_rounds' not in src, 'a curves-per-round derivation survives in the host file'

# ---- widen the warm-up launch's integer literals --------------------------
# k_transform declares a0/a1/b0/b1 as int64_t. CUDA's launch converts the
# literals `1, 0, 0, 1` implicitly at the call site, so the CUDA build is
# correct as written; Metal binds by VALUE and takes the literal's own width,
# so it bound 4 bytes for an argument the kernel reads as 8 -- the upper half
# being whatever followed. Harmless in practice only because this warm-up
# passes n = 0u and the loop never runs, but it is a real host/device type
# mismatch and Metal's validation layer refuses to dispatch it:
#
#   Compute Function(k_transform_1): argument a0[0] from Buffer(6) with
#   offset(0) and length(4) has space for 4 bytes, but argument has a
#   length(8).
#
# Metal-side only; pipeline.cuh is untouched.
_w_old = "cfg->logI, cfg->J, 1, 0, 0, 1, S1.d_nproj, S1.d_nlost, S1.walk_cur);"
_w_new = ("cfg->logI, cfg->J, (int64_t)1, (int64_t)0, (int64_t)0, (int64_t)1,"
          " S1.d_nproj, S1.d_nlost, S1.walk_cur);")
assert _w_old in src, 'warm-up launch shape changed'
src = src.replace(_w_old, _w_new, 1)
print('  warm-up k_transform literals widened to int64_t')

# The memory-diagnostic warning names the API too.
_md_old = '"warning: CUDA memory diagnostic \'%s\' unavailable: %s\\n"'
_md_new = '"warning: Metal memory diagnostic \'%s\' unavailable: %s\\n"'
assert _md_old in src, 'memory-diagnostic warning shape changed'
src = src.replace(_md_old, _md_new, 1)
print('  memory-diagnostic warning names Metal')

# --fill-s0-dyn is off by THIS BUILD's policy (gen_bench_main.py), not by
# upstream's per-card choice, so the banner's reason says so. Only the
# fill_s0_dyn branch: the other "this card's default" reasons are still
# upstream's per-card decisions and stay as they are.
_s0b_old = '(cfg->fill_s0_dyn_default ? "this card\'s default"'
_s0b_new = '(cfg->fill_s0_dyn_default ? "this build\'s default"'
assert src.count(_s0b_old) == 1, 'fill-s0-dyn banner reason shape changed'
src = src.replace(_s0b_old, _s0b_new, 1)
print('  --fill-s0-dyn banner names this build\'s default')

# The resume fix for pipe_progress_fraction used to live here, as a Metal-only
# rewrite. It is now in pipeline.cuh itself (plan 9z-n) because the bug was
# reported against the CUDA build and belongs to every port, so there is
# nothing left for this generator to do about it.
#
# There is no compile-time control either: this tree treats ANY non-empty DEFS
# as a PRICING build and refuses --relations from it, which a resume gate needs
# -- so a deliberately-broken control binary cannot be built that way, and
# should not be. progresscheck.sh discriminates without one.


# ---- defaulted kernel arguments become explicit ones ----------------------
# See portlib.pad_launch_defaults: Metal has no default argument: every
# parameter a kernel declares must be bound at dispatch, so each omitted
# trailing argument is filled in here from the KERNEL'S own default rather
# than retyped per call site. The assert inside also checks that no launch
# passes more arguments than the kernel declares -- which is how a kernel
# gaining a parameter in the middle would be caught.
_sigs = kernel_param_defaults(KERNEL_SRCS)
src, _npad, _bad = pad_launch_defaults(src, _sigs, types=kernel_param_types(KERNEL_SRCS))
assert not _bad, 'launch through a name this cannot resolve: %s' % ', '.join(sorted(_bad))
print('  %d launch(es) had defaulted arguments filled in' % _npad)

# Launches through a variable (apply_kern, fill_kern, s0_kern, ...) are
# resolved by the padder from the variable's assignment, and their argument
# count is checked like any other launch's.


# A cuda* identifier left in CODE is an API this port has no mapping for --
# it would fail to compile, or worse, resolve to something else. Comments may
# name CUDA freely. Asserted, not printed: a printed warning is a line nobody
# reads in a generator that otherwise reports success.
_cm = _code_mask(src)
left = sorted(set(m.group(0) for m in re.finditer(r'\bcuda[A-Z]\w*', src) if _cm[m.start()]))
assert not left, 'UNRENAMED cuda* in code: ' + ' '.join(left)

open(OUT, 'w').write(src)
print('wrote %s (%d lines, %d launches rewritten)' % (OUT, src.count('\n'), nl))
