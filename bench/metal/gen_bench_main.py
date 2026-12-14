#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Porting aid, NOT part of the build. Produces bench_main_metal.cpp from
# bench_main.cu, which contains no device code and no launches at all -- only
# CLI parsing, band driving, and the device-selection and version-reporting
# calls this rewrites.
import re, sys
sys.path.insert(0, 'bench/metal')
from portlib import apply_renames, retune_apply_threads, _code_mask

SRC = 'bench/bench_main.cu'
OUT = 'bench/metal/bench_main_metal.cpp'
src = open(SRC).read()

# ---- device initialisation ----------------------------------------------
# CUDA's dance here exists to get cudaDeviceScheduleBlockingSync onto a device
# that is not necessarily 0, across a CUDART_VERSION split. Metal has no
# scheduling-flags concept at all: waitUntilCompleted already blocks the
# calling thread, which is exactly what --blocking-sync asks for. So the whole
# block reduces to selecting the device and saying so.
i0 = src.index('        if (blocking_sync) {\n#if CUDART_VERSION >= 12000')
j0 = src.index('    }\n\n    /* Grid width is 6 resident blocks per SM', i0)
src = src[:i0] + '''        /* CUDA needs cudaInitDevice/cudaSetDeviceFlags here to put
         * cudaDeviceScheduleBlockingSync on a device that is not necessarily
         * 0, across a CUDART_VERSION split. Metal has no scheduling-flags
         * concept: a command buffer's waitUntilCompleted already blocks the
         * calling thread, which is what --blocking-sync is asking for. So
         * there is nothing to configure and nothing to verify -- select the
         * device and carry on. */
        err = mtlSetDevice(selected_device);
        if (err != mtlSuccess) {
            fprintf(stderr, "bench: cannot select Metal device %d: %s\\n",
                    selected_device, mtlGetErrorString(err));
            return 1;
        }
        if (blocking_sync)
            printf("  --blocking-sync: implicit on Metal"
                   " (waitUntilCompleted already blocks)\\n");
''' + src[j0:]

# ---- version reporting ---------------------------------------------------
# Metal publishes no driver/runtime version pair. This used to add a
# runlog_note naming the GPU -- placed BEFORE runlog_open, so it never wrote
# anything (runlog_note returns at once with no log open), and upstream's own
# device record a few lines on already carries the name. What remains is the
# fallback text, which read "driver/runtime version unavailable": a failed
# query, to anyone reading a task's log, about a query that does not exist.
_vr_old = ('            const int drv_ok = cudaDriverGetVersion(&drv) == cudaSuccess;\n'
           '            const int rt_ok = cudaRuntimeGetVersion(&rt) == cudaSuccess;')
assert src.count(_vr_old) == 1, 'version query shape changed'
src = src.replace(_vr_old,
    '            /* Metal publishes no driver/runtime version pair. Not const:\n'
    '             * upstream tests `drv_ok && rt_ok`, which warns on constants. */\n'
    '            int drv_ok = 0, rt_ok = 0;\n'
    '            (void)drv; (void)rt;', 1)
_vu_old = '                snprintf(ver, sizeof ver, "driver/runtime version unavailable");'
assert src.count(_vu_old) == 1, 'version fallback text changed'
src = src.replace(_vu_old,
    '                snprintf(ver, sizeof ver, "Metal (no driver/runtime version)");', 1)

# THE DEFAULT BUCKET REGION: 13, not CUDA's 14.
#
# Originally forced: k_apply at region 14 wanted 32,896 B against Apple's hard
# 32,768 B threadgroup ceiling. Plan 8e/8f removed the slice-log copy, after
# which region 14 needed exactly 32,768 B and ran -- SLOWER (apply ~393 ms
# against ~342 at 13, 10-core M3), because one 32 KB threadgroup per core is
# an occupancy cliff that costs more than halving the region count saves.
#
# IN THE UNIFIED TREE 14 IS A LIMIT AGAIN at default settings. Upstream's
# k_apply_smem adds --tiny-table's two tables (SS_TAB_WORDS * 4 = 208 B) to
# the cells whenever the small sieve is on, and both are on by default: region
# 14 asks for 32,976 B, and pipe_side_init refuses it ("apply needs 32976 B of
# shared memory; selected device supports at most 32768 B"). It runs only with
# --no-tiny-table, which is not the configuration 8e/8f measured. Plan 6.5
# re-measures 13 against 14 that way. --region overrides; 14 fails closed.
_geo_old = '    cfg.log_region = 14;\n'
assert src.count(_geo_old) == 1, 'bench_main.cu default region line changed'
src = src.replace(_geo_old,
    '    cfg.log_region = 13;  /* 13, not CUDA\'s 14: the measured optimum on a'
    ' 10-core M3, and 14 overflows Apple\'s 32 KB threadgroup limit with'
    ' --tiny-table on (metal/gen_bench_main.py) */\n', 1)
# The claim above rests on these two numbers; recompute rather than trust.
_bk = open('bench/bench_kernels.cu').read()
_tw = lambda n: int(re.search(r'#define ' + n + r'\s+(\d+)', _bk).group(1))
assert re.search(r'#define SS_TAB_WORDS\s+\(SS_TAB_A_WORDS \+ SS_TAB_B_WORDS\)', _bk), \
    'SS_TAB_WORDS is no longer A + B: re-derive the region-14 note'
# Evaluate k_apply_smem's OWN body, not a hand copy of it: a recomputation
# from the constants alone stays green if upstream drops the table term or
# changes the cell width, while the note keeps saying 14 overflows.
_ks = re.search(r'static inline size_t k_apply_smem\(int log_region, int cellbits, int tables\)'
                r'\s*\{\s*return\s+(.*?);\s*\}', _bk, re.S)
assert _ks, 'k_apply_smem changed shape: re-derive the region-14 note'
_pl = open('bench/pipeline.cuh').read()
_cb = int(re.search(r'#define PIPE_CELLBITS\s+(\d+)', _pl).group(1))
_expr = re.sub(r'\(size_t\)', '', ' '.join(_ks.group(1).split()))
_expr = re.sub(r'(\d+)u\b', r'\1', _expr)
_expr = re.sub(r'(\w+)\s*\?\s*([^:]+?)\s*:\s*([^)]+)', r'(\2 if \1 else \3)', _expr)
_need14 = eval(_expr, {'log_region': 14, 'cellbits': _cb, 'tables': 1,
                      'SS_TAB_WORDS': _tw('SS_TAB_A_WORDS') + _tw('SS_TAB_B_WORDS')})
assert _need14 > 32768, \
    'region 14 with --tiny-table now needs %d B and FITS 32 KB: the region-14 note is wrong' % _need14
_rh_old = ('"  --region N       log2 bucket region size    [14]'
           '  (16384 16-bit cells, 32 KB)\\n"')
assert src.count(_rh_old) == 1, '--region help line changed'
src = src.replace(_rh_old,
    '"  --region N       log2 bucket region size    [13 in this build, the measured\\n"\n'
    '"                   optimum on a 10-core M3; upstream\'s is 14]  (8192 16-bit cells)\\n"', 1)

# --mode twolevel FAILS CLOSED on Metal.
#
# The two-level fill kernels now compile and fit -- L1_CAP/L2_CAP retuned from
# 64 to 61 for Apple's 32 KB threadgroup ceiling -- but they MISPLACE RECORDS
# ACROSS REGIONS: the per-region gate reports ~350-500 of 2048 regions off by
# about one, with the grand total exactly right. That is precisely the failure
# bench_kernels.cu:2617 warns about ("every placement bug this project has hit
# had exactly the right total"), and the cause is not yet found.
#
# It is not the production path -- apply requires single-level 4-byte records
# (bench_kernels.cu:2660), so --pipeline never reaches it -- so refusing costs
# nothing today. Refusing rather than warning is the tree's own convention for
# a path known to compute the wrong thing.
old_mode = """            if (!strcmp(m, "atomic")) cfg.fill_mode = FILL_ATOMIC;
            else if (!strcmp(m, "twolevel")) cfg.fill_mode = FILL_TWOLEVEL;"""
new_mode = (
    '            if (!strcmp(m, "atomic")) cfg.fill_mode = FILL_ATOMIC;' + chr(10) +
    '            else if (!strcmp(m, "twolevel")) {' + chr(10) +
    '                fprintf(stderr, "--mode twolevel is refused on Metal: '
    'the two-level fill kernels compile and fit, but they misplace records '
    'across regions (right total, wrong distribution -- run with --verify to '
    'see it). Not the production path; apply needs single-level 4 B records. '
    'See METAL_PORT_PLAN.md section 8.\\n");' + chr(10) +
    '                return 1;' + chr(10) +
    '            }')
assert old_mode in src, 'bench_main.cu --mode parsing changed'
src = src.replace(old_mode, new_mode)

src = apply_renames(src)

# ---- names with no Metal analogue ---------------------------------------
# CUDA_VISIBLE_DEVICES renumbers CUDA devices, and upstream's out-of-range
# message explains that when it is set. This used to rename it to
# CUDA_SIEVE_METAL_DEVICE -- a variable NOTHING reads, so the message told an
# operator about an environment setting with no effect. Metal has one device
# and no visibility mask; there is nothing to explain, so the clause goes.
_vis_old = chr(10).join([
    '                    getenv("CUDA_VISIBLE_DEVICES")',
    '                        ? " CUDA_VISIBLE_DEVICES is set, which renumbers"',
    '                          " devices from 0."',
    '                        : "");'])
assert src.count(_vis_old) == 1, 'device-ordinal message shape changed'
src = src.replace(_vis_old, '                    "");', 1)
_cm_vis = _code_mask(src)
assert not [m for m in re.finditer('CUDA_VISIBLE_DEVICES', src) if _cm_vis[m.start()]], \
    'CUDA_VISIBLE_DEVICES still read in code'

# nvcc supplies cuda_runtime.h implicitly; upstream includes only bench.h.
_inc = '#include "bench.h"\n'
assert src.count(_inc) == 1, 'bench.h include changed'
src = src.replace(_inc, _inc + '#include "metal/metal_rt.h"\n', 1)

# ---- help lines that describe NVIDIA behaviour this build does not have ---
for _o, _n, _why in [
    ('"  --blocks N       0 = auto (6 per SM)        [0]\\n"',
     '"  --blocks N       0 = auto: the larger of 6 per GPU core and one thread\\n"\n'
     '"                   per record of a full cofactor flush  [0]\\n"',
     'the auto grid is sized from CQ_FLUSH here (below)'),
    ('"  --apply-threads N  threads per apply block  [512] (max 512)\\n"',
     '"  --apply-threads N  threads per apply block  [192 in this build, the\\n"\n'
     '"                   measured optimum on a 10-core M3; upstream\'s is 512] (max 512)\\n"',
     'portlib.APPLY_THREADS_METAL'),
    ('"                   in q order at the end -- the same file. auto: two when two\\n"'
     '\n"                   fit in VRAM at the slab one would get alone and the band\\n"'
     '\n"                   holds >= " BENCH_STR(PIPE_INST_AUTO_MIN_Q) " special-q, else one. A band under way\\n"',
     '"                   in q order at the end -- the same file. auto: ONE in this\\n"\n'
     '"                   build -- several host threads driving the Metal shim at\\n"\n'
     '"                   once are untested here; an explicit N warns. A band under way\\n"',
     'gen_pipeline_host.py resolves auto to 1'),
    ('printf("grid: %d blocks on %d SMs (dev %d: %s, %d MB L2)  [--blocks;"',
     'printf("grid: %d blocks on %d GPU cores (dev %d: %s, %d MB L2)  [--blocks;"',
     'an Apple GPU core is not an SM'),
]:
    assert src.count(_o) == 1, 'help/report shape changed (%s): %s' % (_why, _o[:60])
    src = src.replace(_o, _n, 1)
print('  --blocks, --apply-threads, --instances help and the grid line describe this build')

# ---- k_apply's width: 192 at every site that spells the default ----------
# Not only cosmetics. bench_main computes the default three times -- the norm
# interp shape test, the sparse-apply shape test and the --norm default -- and
# each tests `athr == 512`. Left at 512, an explicit --sparse-apply or
# --norm interp would PASS those tests and then run dense / Horner at the 192
# the launch actually uses, while the banner and run log claimed otherwise.
# At 192 the tests are honest: those modes are refused with upstream's message.
src, _na = retune_apply_threads(src, 'bench_main.cu')
assert _na == 3, 'expected 3 apply-threads defaults in bench_main.cu, got %d' % _na
print('  k_apply default width %d at all %d sites' % (192, _na))

# ---- cofactor grid: size it from the WORK, not from the core count --------
# multiProcessorCount * 6 is an NVIDIA-shaped rule. It works there because SM
# counts are large -- a 4090 gets 768 blocks, 196,608 threads, which cofac.cuh
# notes "exceed CQ_FLUSH outright". Apple reports 10-40 GPU cores, so the same
# formula gives a 10-core M3 sixty blocks: 15,360 threads against a flush of
# 131,072 records, a grid 8.5x smaller than its own work, with every thread
# walking ~8.5 records end to end.
#
# Plan 8i measured the cost at --nq 72: 465.3 ms/q of cofactor time at 60
# blocks against 357.0 at 512, and 512 is indistinguishable from 576 because
# this is a THRESHOLD -- clear CQ_FLUSH and you are done, since threads past
# the record count have no records to take.
#
# max(), not replacement: the core-count rule stays as a floor and takes over
# on a hypothetical very large Apple GPU. Uses the live cfg.threads, since
# --threads moves and a literal 256 would silently mis-size the grid with it --
# clamped to COFAC_THREADS_MAX exactly as cf_run_rounds clamps the launch, or
# --threads 512 sizes a grid for 512-thread blocks the kernel never runs.
_kth = re.search(r'const int kth = \((\w+) < COFAC_THREADS_MAX\) \? \1 : COFAC_THREADS_MAX;',
                 open('bench/cofac.cuh').read())
assert _kth, 'cf_run_rounds no longer clamps threads to COFAC_THREADS_MAX: re-derive ab_kth'

# ---- --fill-rows at logI 16: the threshold is an NVIDIA SM count ----------
# upstream 2a3dfb0 turns the row tier on at logI 16 when the card has at least
# FILL_ROWS_I16_MIN_SMS (64) SMs, measured off-side at 48 (RTX 5070) and
# on-side at 128 (RTX 4090). `prop.multiProcessorCount` here is Apple's GPU
# CORE count -- 10 on this M3, 40 on an M3 Max -- which is not the same unit
# at all, so no Apple GPU will ever reach 64 and the tier is effectively off
# at logI 16 on every Apple part.
#
# LEFT THAT WAY ON PURPOSE, for now: off is upstream's own answer for the
# smaller of the two cards it measured, this port's own geometry is logI 13-15
# where the tier is on by the logI rule regardless, and inventing an
# Apple-shaped threshold without measuring one would be the 9z-j mistake --
# picking a device-independent-looking unit that is not. What is fixed here is
# the MESSAGE, which said "SMs" out of a Metal binary about a number that is
# not an SM count.
_fr_old = chr(10).join([
    '            printf("--fill-rows %d at logI 16 (%d SMs; on from %d)\\n",',
    "                   cfg.fill_rows, prop.multiProcessorCount,",
    "                   FILL_ROWS_I16_MIN_SMS);"])
_fr_new = chr(10).join([
    '            printf("--fill-rows %d at logI 16 (%d GPU cores; the %d-SM"',
    '                   " threshold is an NVIDIA measurement and no Apple part"',
    '                   " reaches it -- unmeasured here)\\n",',
    "                   cfg.fill_rows, prop.multiProcessorCount,",
    "                   FILL_ROWS_I16_MIN_SMS);"])
assert _fr_old in src, 'the --fill-rows logI 16 message shape changed'
src = src.replace(_fr_old, _fr_new, 1)
print('  --fill-rows logI 16 message says GPU cores, and that the threshold is NVIDIA\'s')

# ---- --fill-rows defaults OFF on Metal -------------------------------------
# A user decision on record (2026-10-16), from a measurement on this 10-core
# M3: the row tier cost 3.7% of wall and 15.3% of fill, interleaved and
# repeated, every arm emitting the identical relation file. Upstream's own
# account of why (2a3dfb0): the tier removes a fixed single-thread tail, which
# pays off the MORE cores finish the rest early -- neutral-to-negative on a
# 48-SM RTX 5070, positive on a 128-SM 4090, and ten Apple cores is far below
# the smaller card.
#
# RE-MEASURED ON THE UNIFIED TREE (plan 6.5, 2026-12-14), where the row tier
# also drives --resieve-rows and --fill-merge (fill_rows_dependents): on
# upstream's A1 band (input.job, 288 q, --slab-j 2048) --fill-rows 4 cost
# 19.7 ms/q, 5.4% of wall, fill +20 ms/q, relations identical. The decision
# stands. Output-identical either way, so this is policy about speed, not
# about relations.
#
# Consequences, all deliberate: resieve_rows resolves to 0 (it requires
# fill_rows > 0), and --resieve-rows, --fill-merge or --fill-row-bands given
# ALONE is refused by fill_rows_dependents. Upstream's refusals for the last
# two list the causes upstream can have -- "--fill-rows 0, logI > 16, or logI
# 16 on a card with fewer than 64 SMs" -- none of which is this build's
# default, so the reader is sent hunting for a flag they never passed. Both
# are rewritten (below) to name the real cause and the fix. `--fill-rows N`
# turns the tier back on, and the dependents with it. (The bucket resieve this
# block also used to turn off no longer exists upstream.)
_fr_old = chr(10).join([
    "        cfg.fill_rows = !cfg.pipeline ? 0",
    "                      : cfg.logI <= 15 ? 4",
    "                      : cfg.logI == 16 ? FILL_ROWS_CARD : 0;"])
_fr_new = chr(10).join([
    "        /* 0 at every geometry, not upstream's 4 below logI 16: the row",
    "         * tier cost 5.4% of wall on a 10-core M3 (re-measured on the",
    "         * unified tree). `--fill-rows N` turns it back on. See",
    "         * metal/gen_bench_main.py. */",
    "        cfg.fill_rows = 0;"])
assert src.count(_fr_old) == 1, 'fill_rows default resolution shape changed'
src = src.replace(_fr_old, _fr_new, 1)

# ...and the help states what this build does. Printf text, so %% doubled.
_h2_old = chr(10).join([
    '"                   [4 at logI <= 15; at logI 16 the card decides, 4 from\\n"',
    '"                   " BENCH_STR(FILL_ROWS_I16_MIN_SMS) " SMs and 0 below;\\n"',
    '"                   0 above logI 16]\\n"'])
_h2_new = chr(10).join([
    '"                   [0 in this build at EVERY geometry: the tier cost\\n"',
    '"                   5.4%% of wall on a 10-core M3. Upstream: 4 at logI <= 15,\\n"',
    '"                   the card decides at 16, 0 above]\\n"'])
assert src.count(_h2_old) == 1, 'fill-rows help shape changed'
src = src.replace(_h2_old, _h2_new, 1)
_rr_old = ('"                   row too         [on at logI <= " BENCH_STR(RESIEVE_ROWS_LOGI_MAX)'
           ' ", else off]\\n"')
_rr_new = chr(10).join([
    '"                   row too         [off in this build unless --fill-rows N\\n"',
    '"                   is given; then on at logI <= " BENCH_STR(RESIEVE_ROWS_LOGI_MAX) "]\\n"'])
assert src.count(_rr_old) == 1, 'resieve-rows help shape changed'
src = src.replace(_rr_old, _rr_new, 1)
print('  --fill-rows defaults OFF, and the help says so (and for --resieve-rows)')

_frd_old = ('" (--fill-rows 0, logI > 16, or logI 16 on a card with"\n'
            '                    " fewer than %d SMs)\\n", FILL_ROWS_I16_MIN_SMS);')
# In this build the tier is off only because --fill-rows is 0, by default or
# given: the default no longer resolves per logI or per card (see above).
_frd_new = ('" (--fill-rows is 0, which is this build\'s default at every"\n'
            '                    " geometry; give --fill-rows N to turn it on)\\n");')
assert src.count(_frd_old) == 2, 'fill_rows_dependents refusal shape changed (want 2)'
src = src.replace(_frd_old, _frd_new)
print('  --fill-merge / --fill-row-bands refusals name this build\'s default')

# ---- --fill-s0-dyn defaults OFF on Metal -----------------------------------
# A user decision on record (2026-12-14, plan 6.5 of the unification port),
# from a measurement on this 10-core M3, upstream's A1 band (input.job, 288 q,
# --slab-j 2048): with side 0's gated fill on k_fill_atomic instead of
# k_fill_s0_dyn, fill is 12 ms/q (11%) faster in all four runs and the band
# 11.4 ms/q (3.1%) faster in the clean ones, every run emitting the identical
# relation file. Output-identical either way, so this is policy about speed.
#
# Why it loses here (read from the code, not instrumented): upstream sizes
# k_fill_s0_dyn's "confined 1-wave" grid as nsm * (maxthr >= 1536 ? 8 : 4)
# blocks of FILL_S0_THREADS. metal_rt answers MaxThreadsPerMultiProcessor
# with maxThreadsPerThreadgroup (1024) -- a per-threadgroup limit, not a
# residency figure -- so it takes the 4-block branch: 40 x 128 = 5,120
# threads, against k_fill_atomic's 4608 x 32 = 147,456. A latency-bound fill
# with ~29x fewer chains in flight starves, and the stream-0 TD co-residence
# the confinement exists to buy is not established on Metal. Upstream's own
# sm_86/logI-16 exception (an RTX 3060, finding 179/186) is the same trade.
#
# Upstream's s0_grid_timed guard keeps side 0 off an UNTIMED fill grid when a
# tuned entry or a flag moves --fill-blocks/--fill-threads. Dropped here: this
# build's default IS k_fill_atomic, so those flags now move side 0 as well as
# side 1 (speed only). `--fill-s0-dyn` still sets 1 at parse time, skips this
# block, and turns the kernel back on; validationcheck runs that arm, since no
# default path reaches k_fill_s0_dyn any more. fill_s0_dyn_default stays 1 so
# the banner can say the choice was a default, not a flag.
_s0_old = chr(10).join([
    "        if (cfg.fill_s0_dyn < 0) {",
    "            const int s0_grid_timed =",
    "                fill_blocks_auto(&cfg) == TUNED_CARD_FILL_BLOCKS &&",
    "                (cfg.fill_threads ? cfg.fill_threads : FILL_THREADS_DEFAULT) ==",
    "                    FILL_THREADS_DEFAULT;",
    "            cfg.fill_s0_dyn_default = 1;",
    "            cfg.fill_s0_dyn = (cfg.pipeline && card_def.fill_s0_atomic &&",
    "                               s0_grid_timed) ? 0 : 1;",
    "        }"])
_s0_new = chr(10).join([
    "        if (cfg.fill_s0_dyn < 0) {",
    "            /* Metal: side 0's gated fill runs k_fill_atomic at every",
    "             * geometry, not upstream's per-card k_fill_s0_dyn: its 40 x 128",
    "             * grid lost 3.1% of wall on a 10-core M3. `--fill-s0-dyn` turns",
    "             * it back on. See metal/gen_bench_main.py. */",
    "            cfg.fill_s0_dyn_default = 1;",
    "            cfg.fill_s0_dyn = 0;",
    "        }"])
assert src.count(_s0_old) == 1, 'fill_s0_dyn default resolution shape changed'
src = src.replace(_s0_old, _s0_new, 1)

# ...and the help states what this build does. Printf text, so %% doubled;
# msgcheck forbids naming the other vendor here, so sm_86 stays a bare arch.
_hs0_old = chr(10).join([
    '"                   stream-0 TD co-resides inside it [on, but off on sm_86\\n"',
    '"                   at logI 16 when k_fill_atomic runs the card\'s 589824 x 32\\n"',
    '"                   grid, which wins there; --no-fill-s0-dyn restores\\n"',
    '"                   k_fill_atomic]\\n"'])
_hs0_new = chr(10).join([
    '"                   stream-0 TD co-resides inside it [off in this build:\\n"',
    '"                   k_fill_atomic\'s wider grid was 3.1%% faster on a 10-core\\n"',
    '"                   M3. Upstream: on, but off on sm_86 at logI 16]\\n"'])
assert src.count(_hs0_old) == 1, 'fill-s0-dyn help shape changed'
src = src.replace(_hs0_old, _hs0_new, 1)
print('  --fill-s0-dyn defaults OFF, and the help says so')

_ab_old = "            const uint64_t ab = (uint64_t)prop.multiProcessorCount * 6u;"
_ab_new = (
    "            const uint64_t ab_cores = (uint64_t)prop.multiProcessorCount * 6u;" + chr(10) +
    "            /* One record per thread for a full CQ_FLUSH batch, at the width the" + chr(10) +
    "             * cofactor kernels actually launch: cf_run_rounds clamps --threads" + chr(10) +
    "             * to COFAC_THREADS_MAX, so dividing by the raw value would halve the" + chr(10) +
    "             * grid at --threads 512. */" + chr(10) +
    "            const uint64_t ab_kth = (uint64_t)(cfg.threads < COFAC_THREADS_MAX" + chr(10) +
    "                                               ? cfg.threads : COFAC_THREADS_MAX);" + chr(10) +
    "            const uint64_t ab_work = (mtl_cof_flush_capacity() + ab_kth - 1) / ab_kth;" + chr(10) +
    "            const uint64_t ab = ab_cores > ab_work ? ab_cores : ab_work;")
assert _ab_old in src, 'auto_blocks shape changed'
src = src.replace(_ab_old, _ab_new, 1)

_pr_old = (
    '            printf("grid: %d SMs x 6 = %d blocks (dev %d: %s, %d MB L2)' + chr(92) + 'n",' + chr(10) +
    "                   prop.multiProcessorCount, cfg.blocks, dev, prop.name," + chr(10) +
    "                   prop.l2CacheSize >> 20);")
_pr_new = (
    '            printf("grid: %d blocks = max(%d cores x 6, %u records / %d threads)"' + chr(10) +
    '                   " (dev %d: %s, %d MB L2)' + chr(92) + 'n",' + chr(10) +
    "                   cfg.blocks, prop.multiProcessorCount," + chr(10) +
    "                   (unsigned)mtl_cof_flush_capacity()," + chr(10) +
    "                   cfg.threads < COFAC_THREADS_MAX ? cfg.threads : COFAC_THREADS_MAX," + chr(10) +
    "                   dev, prop.name," + chr(10) +
    "                   prop.l2CacheSize >> 20);")
assert _pr_old in src, 'grid report shape changed'
src = src.replace(_pr_old, _pr_new, 1)
print('  cofactor grid sized from CQ_FLUSH, core count kept as a floor')

# Hand the chunk floor its own, core-derived notion of a loaded device, so it
# does NOT inherit the work-sized grid above. Without this the floor would
# equal a whole flush and auto chunking could never subdivide on any Apple GPU
# -- see gen_cofac_host.py for why that protection has to survive.
_set_old = "            auto_blocks = (int)ab;"
_set_new = (
    "            auto_blocks = (int)ab;" + chr(10) +
    "            mtl_set_cof_floor_blocks((int)ab_cores);")
assert _set_old in src, 'auto_blocks assignment shape changed'
src = src.replace(_set_old, _set_new, 1)

_decl_anchor = '#include "metal/metal_rt.h"'
assert _decl_anchor in src, 'metal_rt.h include not found'
src = src.replace(
    _decl_anchor,
    _decl_anchor + chr(10) +
    "/* metal/cofac_host.inc, compiled into bench_host.cpp. Declared rather than" + chr(10) +
    " * included: this file needs the one setter, not the cofactor host. */" + chr(10) +
    "void mtl_set_cof_floor_blocks(int b);" + chr(10) +
    "uint32_t mtl_cof_flush_capacity(void);", 1)
print('  chunk floor given its core-derived blocks at init')

# A build marker in --help, mirroring the HIP port's "select HIP device".
# cofcheck.sh needs to tell the builds apart to handle the one case that is
# refused here, and grepping for anything less deliberate would be fragile.
_dev_old = '"  --device N       select CUDA device N  [CUDA\'s default device]\\n"'
_dev_new = '"  --device N       select Metal device N  [the system default device]\\n"'
assert _dev_old in src, '--device help line shape changed'
src = src.replace(_dev_old, _dev_new, 1)
print('  --help marks this as the Metal build')

# ---- the SAME marker under HAVE_BOINC ------------------------------------
# The rewrite above touches only the #else branch. A -DHAVE_BOINC build takes
# the other one, so `--help` would say "select CUDA device" and cofcheck.sh
# would classify this binary as the CUDA build -- and then run the
# `--ecm-b1 400000` case that crashed WindowServer twice (plan 8k). The
# detection marker has to hold in BOTH branches or it is not a marker.
_devb_old = chr(10).join([
    '"  --device N       select CUDA device N, used only when the BOINC client did\\n"',
    '"                   not assign one; its assignment wins  [CUDA\'s default]\\n"'])
_devb_new = chr(10).join([
    '"  --device N       select Metal device N, used only when the BOINC client did\\n"',
    '"                   not assign one; its assignment wins  [the system default]\\n"'])
assert _devb_old in src, 'BOINC --device help line shape changed'
src = src.replace(_devb_old, _devb_new, 1)
print('  --help marks this as the Metal build under HAVE_BOINC too')

# ---- the two runtime lines that name the wrong API ------------------------
# Both are stderr, which is what a BOINC client keeps; a volunteer's log
# saying "running on CUDA device 0" out of a Metal binary is a support ticket.
_gpu_old = chr(10).join([
    '                    "BOINC: no usable GPU assignment in init_data.xml; using"',
    '                    " CUDA\'s default device\\n");'])
_gpu_new = chr(10).join([
    '                    "BOINC: no usable GPU assignment in init_data.xml; using"',
    '                    " the system default Metal device\\n");'])
assert _gpu_old in src, 'BOINC no-assignment message shape changed'
src = src.replace(_gpu_old, _gpu_new, 1)

_run_old = '        fprintf(stderr, "BOINC: running on CUDA device %d of %d: %s\\n",'
_run_new = '        fprintf(stderr, "BOINC: running on Metal device %d of %d: %s\\n",'
assert _run_old in src, 'BOINC device-report message shape changed'
src = src.replace(_run_old, _run_new, 1)

# The comment above the first of those explains the field in terms of an
# NVIDIA coprocessor, which is the wrong vendor for this build and the wrong
# advice for a project packaging it.
_nv_old = "version's plan class actually declares an NVIDIA coprocessor."
_nv_new = "version's plan class actually declares a GPU coprocessor at all."
assert _nv_old in src, 'BOINC assignment comment shape changed'
src = src.replace(_nv_old, _nv_new, 1)
print('  BOINC stderr lines name Metal, not CUDA')

# ---- the rest of the device-facing messages ------------------------------
# A field run on an M4 Max (plan 9z-g) showed the earlier pass had fixed only
# the lines it had seen fire. These are the rest of the class in this file:
# every message a volunteer or a project admin can read that names the wrong
# API. Two of them (the "client assigned" pair) could not fire at all until
# the assignment rejection in boinc_support.cpp was fixed, which is exactly
# why grepping for what appears in a log is not the same as grepping for the
# class.
for _old, _new in [
    ('" task CUDA device %d\\n", cuda_device, boinc_device);',
     '" task Metal device %d\\n", cuda_device, boinc_device);'),
    ('"BOINC: client assigned CUDA device %d\\n"',
     '"BOINC: client assigned Metal device %d\\n"'),
    ('"bench: cannot enumerate CUDA devices: %s\\n"',
     '"bench: cannot enumerate Metal devices: %s\\n"'),
    ('"bench: this process sees no CUDA device\\n"',
     '"bench: this process sees no Metal device\\n"'),
    ('"bench: CUDA device %d requested, but this process sees"',
     '"bench: Metal device %d requested, but this process sees"'),
    ('"bench: cannot query the CUDA device -- refusing to"',
     '"bench: cannot query the Metal device -- refusing to"'),
]:
    assert _old in src, 'message shape changed: ' + _old[:48]
    src = src.replace(_old, _new, 1)
print('  six more device messages name Metal')

# (The resume qmin save used to be applied here; it is in bench_main.cu now --
# plan 9z-n.)

# ---- a missing GPU is TRANSIENT on macOS, not an error --------------------
# A field task (client 8.2.9) exited 1 seconds after starting with "this
# process sees no Metal device", on a host whose client had already assigned
# an apple_gpu -- so the hardware was there and the PROCESS could not reach
# it. On macOS that is what happens outside a GUI login session, and a retry
# once somebody logs in simply works. boinc_finish(1) instead burns the
# workunit and charges the host with a failure.
#
# mtlGetDeviceCount now returns mtlErrorNoDevice for exactly this case and
# something else for a refused GPU or an unloadable shader library, both of
# which ARE permanent and must keep erroring out. That distinction is the
# whole point: before it, all three shared one message and one exit path.
_nd_old = chr(10).join([
    "        if (ndev < 1) {",
    '            fprintf(stderr, "bench: this process sees no Metal device\\n");',
    "            return 1;",
    "        }"])
_nd_new = chr(10).join([
    "        if (err == mtlErrorNoDevice || ndev < 1) {",
    "            /* metal_rt has already said WHY on stderr. Ask the client to",
    "             * try again later rather than recording a permanent error;",
    "             * this returns only when BOINC is not managing the run. */",
    "            bench_boinc_temporary_exit(BENCH_NO_GPU_RETRY_S,",
    '                                       "no Metal device is visible to this'
    ' process");',
    '            fprintf(stderr, "bench: this process sees no Metal device\\n");',
    "            return 1;",
    "        }"])
assert _nd_old in src, 'no-device block shape changed'
src = src.replace(_nd_old, _nd_new, 1)

# The generic "cannot enumerate" test sits BEFORE the block above and would
# swallow mtlErrorNoDevice, leaving the new branch unreachable. Let that one
# through; it is handled, and handled differently.
_ee_old = chr(10).join([
    "        if (err != mtlSuccess) {",
    '            fprintf(stderr, "bench: cannot enumerate Metal devices: %s\\n",',
    "                    mtlGetErrorString(err));",
    "            return 1;",
    "        }"])
_ee_new = chr(10).join([
    "        if (err != mtlSuccess && err != mtlErrorNoDevice) {",
    "            /* A refused GPU or an unloadable shader library: permanent,",
    "             * so error out. mtlErrorNoDevice is transient and is handled",
    "             * just below -- do not collapse the two again. */",
    '            fprintf(stderr, "bench: cannot enumerate Metal devices: %s\\n",',
    "                    mtlGetErrorString(err));",
    "            return 1;",
    "        }"])
assert _ee_old in src, 'enumerate-error block shape changed'
src = src.replace(_ee_old, _ee_new, 1)

# The retry delay. Long enough not to spin against a host nobody is using,
# short enough that a task is not parked for an evening after a login.
_rt_old = "static int bench_main_impl(int argc, char **argv, enum bench_outcome *outcome)"
_rt_new = chr(10).join([
    "/* Seconds to ask BOINC to wait before retrying a task that found no GPU.",
    " * The cause is usually a login session, which can change at any time, so",
    " * this is a compromise: 10 minutes is six retries an hour rather than a",
    " * busy loop, and does not park a task all evening after somebody logs",
    " * in. Nothing has measured how long the condition typically lasts. */",
    "#define BENCH_NO_GPU_RETRY_S 600",
    "",
    "static int bench_main_impl(int argc, char **argv, enum bench_outcome *outcome)"])
assert src.count(_rt_old) == 1, 'bench_main_impl signature not unique'
src = src.replace(_rt_old, _rt_new, 1)
print('  no Metal device: temporary exit rather than a burnt workunit')

# ---- drop the allowance advisory ------------------------------------------
# Two stderr notes, emitted once per run, saying an --allowance is looser than
# the derived value. Useful at a terminal, noise in a BOINC log: under
# HAVE_BOINC every one of them lands in the volunteer's uploaded stderr.txt,
# and this build's parity settings (--allowance 101.6 --allowance0 68.1) fire
# BOTH of them on every single q. The advice is also unactionable there --
# the allowance comes from the job file the project sent.
#
# The whole braced block goes: sl1/sl0/d1/d0 exist only to produce those two
# notes, so leaving the block would trade two messages for four unused
# variables under -Wall -Wextra. m0/m1 stay live in the printf above it.
# CUDA's own behaviour is unchanged -- this is a Metal-side removal, and the
# stdout line above still reports the allowance in force.
_a0 = src.index("            {" + chr(10) +
                "                const double sl1 = cfg.allowance")
_a1 = src.index("                (void)sl1; (void)sl0;" + chr(10) +
                "            }" + chr(10), _a0)
_a1 += len("                (void)sl1; (void)sl0;" + chr(10) +
           "            }" + chr(10))
src = src[:_a0] + chr(10).join([
    "            /* CUDA warns here when an --allowance is looser than the",
    "             * derived value. Dropped in this build: under HAVE_BOINC it",
    "             * lands in the volunteer's uploaded stderr.txt, where it is",
    "             * noise and unactionable -- the allowance came from the job",
    "             * file the project sent. The stdout line above still reports",
    "             * the value in force. */",
    ""]) + src[_a1:]
print('  allowance advisory dropped (Metal-side only)')

# ---- lift the 24-round cap for ECM ----------------------------------------
# The cap's own message says why it exists: "budget << r overflows beyond
# that". That is RHO's iteration budget. ECM never shifts it -- the ECM
# launches pass S->curves unshifted, and the round index reaches the device
# only as c0 = r+1, which selects a 1000-wide sigma block
# (`sigma = c0*1000 + cv + 6`).
#
# The overflow it guards is also already guarded exactly, and only where it
# applies: bench_main's own check tests `(uint64_t)budget << (rounds-1) >
# 0xFFFFFFFF` against the ACTUAL budget, gated on a side actually using rho.
# That is why `--cof-rho --cof-rounds 20` is refused at the default budget of
# 65536 while `--cof-rounds 16` is accepted. The blanket 24 adds nothing for
# rho and costs ECM the only axis that holds the 400 ms interactivity bound
# (MTL_INTERACTIVITY_BOUND_MS) as B1 grows: a launch runs all of a round's
# curves back to back per record, so keeping a curve budget in shorter
# launches needs MORE rounds of FEWER curves. It is also what the
# gen_cofac_host.py refusal advises when curves x one curve is too long.
# (The 8n schedule that once derived this automatically is gone: the default
# follows upstream's COF_AUTO_CURVES x 4 rounds for byte-identity.)
#
# 1000 rounds, not unbounded: sigma must stay in uint32 (it would take ~4.3M
# rounds to break that) and each round costs five small kernels plus its
# launches, so a cap that is generous without being meaningless is the useful
# shape. Rho keeps 24 and its exact budget check underneath.
_r1_old = chr(10).join([
    "    if (cof_rounds < 1 || cof_rounds > 24) {",
    '        fprintf(stderr, "--cof-rounds %d: must be 1..24 (budget << r overflows"',
    '                " beyond that, and < 1 splits nothing)\\n", cof_rounds);',
    "        bad = 1;",
    "    }",
    "    if (cfg->cof_rounds < 1 || cfg->cof_rounds > 24) {",
    '        fprintf(stderr, "pipeline cof-rounds %d: must be 1..24\\n", cfg->cof_rounds);',
    "        bad = 1;",
    "    }"])
_r1_new = chr(10).join([
    "    {",
    "        /* 24 is rho's bound, not ECM's -- see metal/gen_bench_main.py. The",
    "         * exact `budget << (rounds-1)` test below still gates rho. */",
    "        const int rho_in_use = (cfg->cof_meth0 == COF_METHOD_RHO ||",
    "                                cfg->cof_meth1 == COF_METHOD_RHO);",
    "        const int ecm_in_use = (cfg->cof_meth0 == COF_METHOD_ECM ||",
    "                                cfg->cof_meth1 == COF_METHOD_ECM);",
    "        const int rmax = rho_in_use ? 24 : 1000;",
    "        if (cof_rounds < 1 || cof_rounds > rmax) {",
    '            fprintf(stderr, "--cof-rounds %d: must be 1..%d (%s)\\n",',
    "                    cof_rounds, rmax, rho_in_use",
    '                    ? "budget << r overflows beyond that for rho, and < 1'
    ' splits nothing"',
    '                    : "ECM does not shift the budget; this bound is the'
    ' sigma-block space, and < 1 splits nothing");',
    "            bad = 1;",
    "        }",
    "        if (cfg->cof_rounds < 1 || cfg->cof_rounds > rmax) {",
    '            fprintf(stderr, "pipeline cof-rounds %d: must be 1..%d\\n",',
    "                    cfg->cof_rounds, rmax);",
    "            bad = 1;",
    "        }",
    "        /* Sigma is c0*1000 + cv + 6 with c0 = round + 1 and cv < curves",
    "         * (cofac.cuh, k_cofac_ecm), so round c0 spans c0*1000 + 6 ..",
    "         * c0*1000 + curves + 5 and the next starts at (c0+1)*1000 + 6:",
    "         * they first meet at 1001 curves. Past that a round repeats the",
    "         * next round's sigmas -- harmless arithmetically, but it silently",
    "         * spends curves that cannot find anything new. Only an ECM side",
    "         * computes a sigma, so a rho-only run is not refused for it. */",
    "        if (ecm_in_use && cfg->ecm_curves > 1000) {",
    '            fprintf(stderr, "--ecm-curves %u: must be <= 1000, or a round\'s"',
    '                    " sigmas (c0*1000 + cv + 6) run into the next round\'s"',
    '                    " and repeat them\\n", cfg->ecm_curves);',
    "            bad = 1;",
    "        }",
    "    }"])
assert _r1_old in src, 'cof-rounds validation shape changed'
src = src.replace(_r1_old, _r1_new, 1)
print('  cof-rounds cap lifted to 1000 for ECM; rho keeps 24; curves bounded to 1000 on an ECM side')

# ---- two user-facing strings that still named CUDA ------------------------
# 9z-g scanned fprintf(stderr, ...) and got the port to zero CUDA-named
# messages. These two were never in that scan's scope -- one is printf (the
# --help text) and one is runlog_note -- and both are read by exactly the
# people the scan was for: --help is what cofcheck.sh classifies a build from,
# and the run log's device record is what a project reads off a task.
#
# The help text was only STALE, not a behaviour difference: the build already
# answers "--blocking-sync: implicit on Metal (waitUntilCompleted already
# blocks)" at runtime, so the flag is handled and only its description was
# left describing CUDA's spin-wait.
#
# Anchored on sentence fragments carrying no escapes. Spelling a join across
# these split literals needs a backslash-n that must survive being written BY
# a generator INTO a generator, and twice now it has not.
for _o, _n in [
    ("CUDA busy-waits by default, so a host thread that is 90%%",
     "Metal's waitUntilCompleted already blocks rather than"),
    ("idle still pegs a core; this frees it, at the cost of a",
     "spinning, so this flag is accepted, reported at startup,"),
    ("wakeup latency per synchronisation",
     "and changes nothing here"),
    ('runlog_note("device", "CUDA %d of %d: %s [%s], %s"',
     'runlog_note("device", "Metal %d of %d: %s [%s], %s"'),
]:
    assert src.count(_o) == 1, 'CUDA-named user-facing string shape changed: ' + _o[:50]
    src = src.replace(_o, _n, 1)
print('  --help and the run log name Metal, not CUDA')

# A live cuda* call fails the generator; comments may still name them.
_cm = _code_mask(src)
left = sorted(set(m.group(0) for m in re.finditer(r'\bcuda[A-Z]\w*|CUDART_VERSION', src)
                  if _cm[m.start()]))
assert not left, 'UNRENAMED cuda* in code: ' + ' '.join(left)
open(OUT, 'w').write(src)
print('wrote %s (%d lines)' % (OUT, src.count('\n')))
