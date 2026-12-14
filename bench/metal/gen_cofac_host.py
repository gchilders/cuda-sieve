#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Porting aid, NOT part of the build. Produces cofac_metal.cpp (standalone,
# for the Phase 6a run_cofac gate) and cofac_host.inc (the same body, for
# bench_host.cpp) from cofac.cuh: the __global__ kernels are removed (they are
# in the metallib, from gen_cofac_metal.py), the CUDA runtime calls are
# renamed onto metal_rt.h, and the Metal-only behaviour below is added. The
# mz<L> arithmetic STAYS -- it is CF_FN, host and device alike, and the host
# half parses and verifies with it.
#
# REWORKED for the unified tree (2026-12-13), after an audit of every step
# against upstream. What changed, and why, in one place:
#   - launches go through portlib.rewrite_host, the SAME rewrite the device
#     generators use to choose what to build, so host names equal device names
#     by construction. This file used to carry its own name-builder (cf_kname)
#     and its own rename table; both were forks, and the rename fork had
#     silently fallen nine identifiers behind;
#   - the 8n curves-per-round derivation is GONE: unified main runs
#     COF_AUTO_CURVES (8) x 4 rounds at a B1 below ECM saturation, where the
#     curve count changes relations, and this build matches CUDA byte for
#     byte. Dropping it is what makes the refusal below bound a whole LAUNCH;
#   - the steering is upstream's shape (scale from the SLICE that ran, park on
#     an affine proof, never on a 10% ratio) at this build's tighter bound,
#     with every Metal-only field now surviving an async flush;
#   - the cofq_t argument struct is bound BY VALUE, removing a shared buffer
#     two threads rewrote under --cof-async.
import re, sys
sys.path.insert(0, 'bench/metal')
import portlib
from portlib import _split_args, _code_mask

SRC = 'bench/cofac.cuh'
OUT = 'bench/metal/cofac_metal.cpp'
src = open(SRC).read()
TPARAMS = portlib.kernel_template_params(portlib.KERNEL_SRCS)

def no_token(text, tok, why):
    """Assert a whole-word token is absent from CODE (comments may name it)."""
    cm = _code_mask(text)
    hits = [m.start() for m in re.finditer(r'\b%s\b' % re.escape(tok), text) if cm[m.start()]]
    assert not hits, '%s survives at line %d: %s' % (tok, text.count('\n', 0, hits[0]) + 1, why)

# ---- remove every __global__ definition ---------------------------------
def strip_kernels(text):
    out, i, names = [], 0, []
    while True:
        # `__global__ __launch_bounds__(N, M)` then `void` on the NEXT line is
        # a shape upstream introduced (2bc1c6e). Without the optional group
        # this pattern silently stopped matching k_cofac and left its whole
        # device definition in the HOST file -- hence the name check below.
        m = re.search(r'(?:template\s*<[^>]*>\s*)?__global__\s+'
                      r'(?:__launch_bounds__\([^)]*\)\s*)?void\s+(\w+)\s*\(', text[i:])
        if not m:
            out.append(text[i:]); break
        s0 = i + m.start()
        b = text.index('{', i + m.end() - 1)
        d = 0; j = b
        while j < len(text):
            if text[j] == '{': d += 1
            elif text[j] == '}':
                d -= 1
                if d == 0: break
            j += 1
        out.append(text[i:s0])
        out.append('/* kernel moved to the metallib (gen_cofac_metal.py) */\n')
        names.append(m.group(1))
        i = j + 1
    return ''.join(out), names

src, _stripped = strip_kernels(src)
nk = len(_stripped)
# The NAME SET, not a count: a count once went 9 -> 8 and the only signal was
# a number in this generator's output line. Derived from cofac.cuh's own
# kernels, so a kernel upstream adds cannot silently stay in the host file.
_want = set(portlib.kernel_template_params([SRC]))
assert set(_stripped) == _want, ('kernels not stripped from the host file: %s'
                                 % ', '.join(sorted(_want - set(_stripped))))
print('  %d __global__ definitions removed' % nk)

# ---- one message names a CUDA error and AMD ------------------------------
# Before the renames, because apply_renames is a plain substring replace and
# would otherwise turn cudaErrorLaunchTimeout inside this string into
# `mtlErrorLaunchTimeout ... on AMD`, which means nothing to anyone. On Apple
# silicon the kill is the interactivity watchdog (9z-j/9z-k).
_amd = ('                " (cudaErrorLaunchTimeout, or \\"unspecified launch"\n'
        '                " failure\\" on AMD). Lower --ecm-b2 if tasks fail that"')
assert src.count(_amd) == 1, 'stage-2 watchdog warning text changed'
src = src.replace(_amd,
        '                " (a command buffer failed with \\"Impacting Interactivity\\""\n'
        '                " or a timeout). Lower --ecm-b2 if tasks fail that"', 1)

# ---- launches and kernel values, through portlib --------------------------
# THE SAME REWRITE the device generators run to decide which instances to
# build, so a name asked for here is a name the metallib has. k_cofac<L,0,0>,
# k_cofac_ecm<L,S2> and CF_ENQ's k_cof_enqueue<A,B> become mtlKernelName(...)
# at run time; the six kernels passed to the occupancy query become names.
src, nl, nv = portlib.rewrite_host(src, TPARAMS)
assert src.count('MTL_LAUNCH') == nl, 'a launch the rewriter did not count'
assert nv == 6, ('expected the 6 occupancy-query kernel values, got %d' % nv)
assert 'mtlKernelName("k_cof_enqueue", {(long)(A), (long)(B)})' in src, \
    'CF_ENQ launch shape changed'

# EVERY cofactor launch names its stream, and losing one is silent. upstream
# a025c32 put them on g_cof_stream for the async flush; a forked rewriter here
# dropped it and a 288-q band lost 5,000 relations, exit 0. Inside
# cf_run_rounds_stream they are on its `stream` parameter (M->s3/M->s4 in
# mixed-width mode). k_cof_enqueue is the ONE launch on the default stream, by
# design: it runs in the q loop, ordered against the sieve by the sieve's
# stream. Both MTL_LAUNCH forms are scanned and the count is asserted, or a
# change of form would make this check examine nothing and pass.
_scanned, _exempt, _on_default = 0, 0, []
for _m in re.finditer(r'\bMTL_LAUNCH(?:_NAMED)?\(', src):
    _a = _m.end() - 1; _d = 0; _b = _a
    while _b < len(src):
        if src[_b] == '(': _d += 1
        elif src[_b] == ')':
            _d -= 1
            if _d == 0: break
        _b += 1
    _p = _split_args(src[_a + 1:_b], '([{', ')]}')
    _scanned += 1
    if _p[4].strip() == '0':
        if '"k_cof_enqueue"' in _p[0]: _exempt += 1
        else: _on_default.append(_p[0].strip())
assert _scanned == nl, 'stream scan saw %d launches of %d' % (_scanned, nl)
assert _exempt == 1, 'expected exactly one default-stream launch (k_cof_enqueue), got %d' % _exempt
assert not _on_default, ('cofactor launch(es) rewritten onto the default stream: %s'
                         % ', '.join(sorted(set(_on_default))))
print('  %d launches, %d kernel values; all but k_cof_enqueue on a cofactor stream'
      % (nl, nv))

# ---- a bool argument at an int parameter ---------------------------------
# k_cof_selflags(..., int only_part) is launched with `part && r >= ...`, a
# C++ bool. CUDA converts at the call site; metal_rt binds the ARGUMENT'S type
# by value, so the kernel's 4-byte int got a 1-byte setBytes -- on every
# round of every flush. The class is checked generically below (the padder's
# `types`); this is the one site, cast where it stands.
_sf = 'part, part && r >= S->abort_after);'
assert src.count(_sf) == 1, 'k_cof_selflags launch shape changed'
src = src.replace(_sf, 'part,\n                                                       (int)(part && r >= S->abort_after));', 1)

# Defaulted kernel arguments made explicit (Metal binds every parameter), the
# argument count checked against each kernel, and the bool-width class above
# refused wherever it appears.
src, _npad, _bad = portlib.pad_launch_defaults(
    src, portlib.kernel_param_defaults(portlib.KERNEL_SRCS),
    types=portlib.kernel_param_types(portlib.KERNEL_SRCS))
assert not _bad, 'launch through a name this cannot resolve: %s' % ', '.join(sorted(_bad))
print('  %d launch(es) had defaulted arguments filled in' % _npad)

# ---- renames: portlib's table, the only one ------------------------------
src = portlib.apply_renames(src)
_cm = _code_mask(src)
_left = sorted(set(m.group(0) for m in re.finditer(r'\bcuda[A-Z]\w*', src) if _cm[m.start()]))
assert not _left, 'UNRENAMED cuda* in code: ' + ' '.join(_left)

# ---- the __CUDACC__ guards ----------------------------------------------
# cofac.cuh wraps its GPU host driver -- run_cofac included -- in
# `#if defined(__CUDACC__)`; compiled as plain C++ that block vanishes, builds
# with ZERO errors, and fails to link. That guard must be ENABLED. The other
# one wraps mz_ecm_stage2_pass's threadgroup baby table, and the host wants
# its #else (bx_loc), so it is left alone. (The CF_FN/CF_HD guard moved to
# cofac_arith.cuh, which a host compile reads with its non-CUDA branch.)
assert src.count('#if defined(__CUDACC__)') == 2, '__CUDACC__ guard count changed'
_g = '#if defined(__CUDACC__)\n\n/* ---- the kernel'
assert src.count(_g) == 1, 'the driver-region guard moved'
src = src.replace(_g, '#if 1  /* was __CUDACC__: this fork is the GPU build */\n\n/* ---- the kernel', 1)
_ge = '#endif  /* __CUDACC__ */'
assert src.count(_ge) == 1, "the driver region's #endif moved"
src = src.replace(_ge, '#endif  /* was __CUDACC__ */', 1)
assert 'auto load_bx = [&](int k) -> mz<L> { return bx_loc[k]; };' in src, \
    'the stage-2 guard left alone is not the one expected'
print('  enabled the __CUDACC__ driver guard; stage-2 guard left on its host branch')

hdr = '''/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * cofac.cuh's HOST half, on metal_rt.h. Generated by
 * metal/gen_cofac_host.py; the generator is a porting aid, not part of the
 * build, and this file is committed and reviewed like any other source.
 *
 * The mz<L> arithmetic stays: it is CF_FN (host and device alike) and the
 * host half parses, narrows and verifies cofactors with it. Only the
 * __global__ definitions are gone -- @NK@ of them, now in the metallib.
 */
#include "bench.h"
#include "platform.h"
#include "bigint.cuh"
#include "td.cuh"
#include "metal/metal_rt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <errno.h>
#include <algorithm>

/* cofac.cuh is a header: bench_kernels.cu supplies these before including it.
 * A standalone translation unit has to supply them itself. */
static int mtl_check_impl(mtlError_t err, const char *expr,
                          const char *file, int line)
{
    if (err == mtlSuccess) return 0;
    fprintf(stderr, "Metal %s: %s at %s:%d\\n",
            expr, mtlGetErrorString(err), file, line);
    return -1;
}
#define CUDA_CHECKED(x) mtl_check_impl((x), #x, __FILE__, __LINE__)
#define CK(x) do { if (CUDA_CHECKED(x)) return -1; } while (0)

/* td.cuh keeps its TD_* bounds inside its own __CUDACC__ guard, so a host
 * translation unit never sees them. td_host.h is generated from td.cuh by
 * metal/gen_td_host.py and lifts them by name -- no hand copies. */
#include "metal/td_host.h"

'''.replace('@NK@', str(nk))
# ---- two host helpers cofac.cuh borrows from its including TU ------------
# bench_kernels.cu defines host_ms() and td_build_poly() above its
# #include of cofac.cuh. EXTRACTED, not hand-copied.
bk = open('bench/bench_kernels.cu').read()
borrowed = []
for fn in ('static double host_ms(void)', 'static int td_build_poly('):
    assert bk.count(fn) == 1, 'borrowed helper moved: ' + fn
    i = bk.index(fn)
    d = 0; j = bk.index('{', i)
    k = j
    while k < len(bk):
        if bk[k] == '{': d += 1
        elif bk[k] == '}':
            d -= 1
            if d == 0: break
        k += 1
    borrowed.append(bk[i:k + 1])

# ---- cofq_t to the GPU, BY VALUE -----------------------------------------
# CUDA passes cofq_t to k_cof_enqueue and k_rel_pack by value. A host pointer
# means nothing to a shader, so the device gets cofq_dev_t, a struct of GPU
# ADDRESSES (metal/cofac.metal declares the mirror; order and types must
# match), and every buffer reached through it must be made resident.
#
# It used to live in ONE static device buffer, rewritten before each launch
# and bound by reference -- so the GPU read it at EXECUTION time. Under
# --cof-async two buffer sets are live at once (the q loop enqueueing into the
# spare set while the flush thread packs relations from the other), each
# launch rewrote the shared struct, and a k_rel_pack could execute with the
# enqueue's addresses or the reverse. Inferred from the code, never caught by
# a band hash; the window is small. Bound by value now: setBytes copies at
# ENCODE time, so there is no shared state left at all (the refs array rides
# in the value too, so nothing points at a dead stack frame).
ARGBUF = '''/* ---- cofq_t as a by-value argument -------------------------------------
 * See metal/gen_cofac_host.py: GPU addresses of the queue's buffers, copied
 * into the command at encode time (setBytes), plus the residency each
 * pointer needs -- mtl_argbytes_t binds both, so a call site cannot do one and
 * forget the other. The member order and types must match cofq_dev_t in
 * metal/cofac.metal exactly. */
struct cofq_dev_t {
    uint64_t d_c0, d_c1, d_st0, d_st1, d_sm0, d_sm1, d_a, d_b,
             d_f0, d_f1, d_fn0, d_fn1, d_sp0, d_sp1, d_nsp0, d_nsp1, d_ovf;
};
static_assert(sizeof(cofq_dev_t) == 17 * 8, "cofq_dev_t mirror changed size");
typedef mtl_argbytes_t<sizeof(cofq_dev_t), 17> cofq_arg_t;

/* Called as a launch ARGUMENT, i.e. before mtl_launch takes its lock, which
 * is the only place mtlDeviceAddress may be called. */
static cofq_arg_t cofq_argbuf(const cofq_t *Q)
{
    const void *p[17] = { Q->d_c0, Q->d_c1, Q->d_st0, Q->d_st1, Q->d_sm0,
                          Q->d_sm1, Q->d_a, Q->d_b, Q->d_f0, Q->d_f1,
                          Q->d_fn0, Q->d_fn1, Q->d_sp0, Q->d_sp1,
                          Q->d_nsp0, Q->d_nsp1, Q->d_ovf };
    cofq_dev_t d;
    uint64_t *a = (uint64_t *)&d;
    cofq_arg_t r;
    for (int i = 0; i < 17; i++) { a[i] = mtlDeviceAddress(p[i]); r.refs[i] = p[i]; }
    memcpy(r.bytes, &d, sizeof d);
    return r;
}
'''
_anchor = '} cofq_t;'
assert src.count(_anchor) == 1, 'cofq_t definition not found'
src = src.replace(_anchor, _anchor + '\n\n' + ARGBUF, 1)

# The two by-value launches take it. ASSERTED, and the anchors name nothing
# they do not have to: an anchor that once spelled out the stream as `0, 0`
# stopped matching when the stream changed, the replace became a no-op, and
# 400 bytes of HOST pointers went to the GPU -- every relation `0,0::`, the
# count still right, exit 0.
for _a, _b in [(', lpb0, lpb1, *Q, dn);', ', lpb0, lpb1, cofq_argbuf(Q), dn);'),
               ('nr, Q->d_idx, *Q,', 'nr, Q->d_idx, cofq_argbuf(Q),')]:
    assert src.count(_a) == 1, 'by-value cofq_t launch anchor: ' + _a
    src = src.replace(_a, _b, 1)
_byval = [m.group(0) for m in re.finditer(r'MTL_LAUNCH[^;\n]*\*Q[,)]', src)]
assert not _byval, 'a launch still passes cofq_t by value: %s' % _byval[0][:90]
print('  cofq_t reaches the GPU by value (setBytes), not through a shared buffer')

src = (hdr
       + '/* ---- borrowed verbatim from bench_kernels.cu, which defines these\n'
         ' * above its #include of cofac.cuh. Extracted by the generator so they\n'
         ' * track the originals rather than drifting as hand copies. */\n'
       + '\n\n'.join(borrowed) + '\n\n'
       + src)

# ---- the chunk floor: one WAVE, decoupled from the launch grid -----------
# cof_chunk_floor() is blocks * threads upstream: one record per thread, a
# fully loaded slice, so subdividing below it buys nothing. Here the grid is
# sized from the WORK (gen_bench_main.py: blocks * threads >= CQ_FLUSH), so
# that floor would equal the whole flush and auto could never subdivide again
# -- on any Apple GPU, by construction, removing the watchdog protection on
# exactly the slow parts that need it.
#
# So the floor is the device's own notion of loaded, set once at init, and is
# ONE WAVE of it (an eighth): it only stops the controller asking for fewer
# records than the device can run at once. It is also where auto OPENS. It
# used to open at one core-derived grid, and after the 2026-10-15 rebase that
# opening slice measured 975-1211 ms -- the first flush of every band was a
# command buffer 2.5-3x the bound, and it took WindowServer down here. A
# controller whose probe is itself the hazard is the wrong shape; fbgen had
# the same one and 9z-o replaced it with "start safe and measure".
_floor_old = (
    "static uint32_t cof_chunk_floor(int blocks, int threads)\n"
    "{\n"
    "    /* The width k_cofac actually launches at (cf_run_rounds clamps it to\n"
    "     * COFAC_THREADS_MAX), or the floor would promise one record per thread on\n"
    "     * threads that never run. */\n"
    "    if (threads > COFAC_THREADS_MAX) threads = COFAC_THREADS_MAX;\n"
    "    const uint64_t f = (uint64_t)(blocks > 0 ? blocks : 1)\n"
    "                     * (uint64_t)(threads > 0 ? threads : 1);\n"
    "    return f > 0xffffffffull ? 0xffffffffu : (uint32_t)f;\n"
    "}")
_floor_new = (
    "/* Blocks the DEVICE keeps loaded, independent of the grid actually\n"
    " * launched (which is sized from the work here). Zero until\n"
    " * mtl_set_cof_floor_blocks() runs, in which case the floor falls back to\n"
    " * the caller's grid -- the safe direction if initialisation order moves. */\n"
    "static int g_cof_floor_blocks;\n"
    "\n"
    "void mtl_set_cof_floor_blocks(int b) { g_cof_floor_blocks = b > 0 ? b : 0; }\n"
    "\n"
    "/* The queue capacity, for bench_main's grid sizing. An ACCESSOR, not a\n"
    " * second #define: CQ_FLUSH has exactly one definition. */\n"
    "uint32_t mtl_cof_flush_capacity(void) { return CQ_FLUSH; }\n"
    "\n"
    "static uint32_t cof_chunk_floor(int blocks, int threads)\n"
    "{\n"
    "    /* Upstream's clamp, kept: k_cofac launches at COFAC_THREADS_MAX or\n"
    "     * narrower. */\n"
    "    if (threads > COFAC_THREADS_MAX) threads = COFAC_THREADS_MAX;\n"
    "    /* One WAVE, not one grid: the smallest slice that still fills the\n"
    "     * device once, so auto's opening launch is the shortest useful one\n"
    "     * this device can run. See metal/gen_cofac_host.py. */\n"
    "    const int fbb = g_cof_floor_blocks ? g_cof_floor_blocks : blocks;\n"
    "    const int fb = fbb > 8 ? fbb / 8 : 1;\n"
    "    const uint64_t f = (uint64_t)fb * (uint64_t)(threads > 0 ? threads : 1);\n"
    "    return f > 0xffffffffull ? 0xffffffffu : (uint32_t)f;\n"
    "}")
assert src.count(_floor_old) == 1, 'cof_chunk_floor shape changed'
src = src.replace(_floor_old, _floor_new, 1)
print('  chunk floor: one wave of the device, not the launch grid')

# ---- ONE cofactor launch per command buffer ------------------------------
# macOS's interactivity watchdog judges a COMMAND BUFFER, and a stream batches
# every launch into one until something forces a commit: 50 rounds of a 244 ms
# launch once became a single 3,180 ms submission (9z-k). Upstream's peak
# bracket hid it -- an event record commits, so the one launch MEASURED was
# the one launch not batched. CUDA has no command-buffer object and needs
# nothing here.
#
# ON THIS LAUNCH'S OWN STREAM. It flushed stream 0 until the launches moved to
# g_cof_stream, after which it committed an empty queue while the cofactor
# queue batched as before -- cbtimecheck caught 2,561.69 ms in ONE buffer of
# 23 dispatches, and that is what took WindowServer down. In
# cf_run_rounds_stream the launches are on its `stream` parameter: g_cof_stream
# normally, M->s3 or M->s4 in mixed-width co-resident mode.
#
# Placed before the peak's closing event, the order the measurements were
# taken in: flush, then record peak->b. (A blit -- the d_next memset -- does
# NOT commit; ensure_blit reuses the current buffer. So the memset and the
# launch share one command buffer, which is what is wanted.)
_fa = "            if (_peak) {\n                mtlEventRecord(peak->b, stream);"
assert src.count(_fa) == 1, 'cf_run_rounds_stream slice-loop shape changed'
src = src.replace(_fa,
    "            /* ONE launch per command buffer, on this launch's own stream:\n"
    "             * the watchdog judges a command buffer, not a dispatch. See\n"
    "             * metal/gen_cofac_host.py (9z-k). */\n"
    "            mtlStreamFlush(stream);   /* cannot fail; sync() reports the work */\n"
    + _fa, 1)
assert src.count('mtlStreamFlush(stream);') == 1
assert 'mtlStreamFlush(0)' not in src and 'mtlStreamFlush(g_cof_stream)' not in src, \
    'a cofactor flush names a stream the launches are not on'
print('  per-launch command-buffer flush on the launch\'s own stream')

# ---- the measured launch, at function scope ------------------------------
# Upstream computes launch_ms inside its valve, only in auto mode, and only
# after its mixed-width fold. Here it is computed ONCE, before the valve, as
# the max over ALL FOUR peaks -- pk0/pk1 and the L=3 partners pk0_3/pk1_3 --
# independent of the fold's gate. That is upstream's post-fold max(pm0, pm1)
# exactly (the fold only swaps, and reading an event twice is idempotent), and
# it also holds with a pinned --cof-chunk, where the fold never runs: in
# CF_MIX_SINGLE3 mode only pk0_3 fires, so reading pk0/pk1 alone measured 0.
_h_old = "    float t0 = 0, t1 = 0;"
assert src.count(_h_old) == 1, 'cofq_flush declarations changed'
src = src.replace(_h_old,
    "    float t0 = 0, t1 = 0;\n"
    "    /* Metal: the measured longest launch of this flush, the slice it ran\n"
    "     * and (side << 4) | limbs -- function scope, declared before any\n"
    "     * COF_FLUSH_CK's hidden goto. */\n"
    "    float launch_ms = 0.0f;\n"
    "    uint32_t peak_slice_m = 0;\n"
    "    int peak_width_m = 0;", 1)

# Report an OVER-BOUND launch -- the condition the bound exists for, invisible
# from anywhere else, and the line a project reads off a stalled task (9c).
# Gated on a new maximum (copied back across async flushes now, so it holds),
# NOT on auto mode: a pinned --cof-chunk that overruns matters more, since
# nothing will adapt. Records/launch is the slice that RAN, not the chunk.
_vh = "    /* ---- the safety valve: an over-bound LAUNCH may descend past the floor -"
assert src.count(_vh) == 1, 'valve header moved'
src = src.replace(_vh, '\n'.join([
    "    /* ---- Metal: the measured launch (see metal/gen_cofac_host.py) ---- */",
    "    {",
    "        const cof_peak_t *pks[4] = { &pk0, &pk0_3, &pk1, &pk1_3 };",
    "        for (int k = 0; k < 4; k++) {",
    "            if (!pks[k]->fired) continue;",
    "            float m = 0.0f;",
    "            COF_FLUSH_CK(mtlEventElapsedTime(&m, pks[k]->a, pks[k]->b));",
    "            if (m > launch_ms) {",
    "                launch_ms = m;",
    "                peak_slice_m = pks[k]->slice;",
    "                peak_width_m = pks[k]->width",
    "                             ? ((k < 2 ? 0 : 16) | pks[k]->width) : 0;",
    "            }",
    "        }",
    "    }",
    "    if (launch_ms > COF_CHUNK_TARGET_MS && launch_ms > Q->ms_launch_max) {",
    "        uint32_t ran = Q->chunk_cur < n ? Q->chunk_cur : n;",
    "        if (peak_slice_m && peak_slice_m < ran) ran = peak_slice_m;",
    "        Q->ms_launch_max = launch_ms;",
    "        fprintf(stderr,",
    "                \"  cofactor: kernel launch %.0f ms is over this build's\"",
    "                \" %.0f ms bound (%u records/launch, %u in flush)\\n\",",
    "                (double)launch_ms, (double)COF_CHUNK_TARGET_MS, ran, n);",
    "    }",
    "",
    _vh]), 1)

# Upstream's own launch_ms goes, so its valve reads the one above (same value).
_ul = "        const float launch_ms = use0 ? pm0 : pm1;\n"
assert src.count(_ul) == 1, "upstream's valve no longer computes launch_ms that way"
src = src.replace(_ul, "", 1)

# ---- THE VALVE KEEPS ONLY ITS CEILING -------------------------------------
# Upstream's valve is a backstop for a floor this port does not have (the
# floor here is one wave), and its three branches -- descend, park having
# stopped paying, park at the floor -- PRE-EMPTED the steering: a launch over
# its 1000 ms bound was corrected toward 0.8x1000 instead of 0.8x this build's
# 400, and the steering's own guard did not run. Measured: ~134 special-q
# steered at the looser bound. So the valve says the one thing only it can --
# that a measured launch disproved the floor -- and the steering does the
# arithmetic. Spliced by index; the asserts name what is discarded and what
# must survive.
_va = src.index("            /* IS THE BOUND REACHABLE AT ALL?")
_vz = src.index("\n        } else if (Q->eff_prev_valve) {", _va)
_valve_old = src[_va:_vz]
assert 'so the launch is not chunk-bound' in _valve_old, 'unreachable park missing'
assert 'parking here rather than giving' in _valve_old, 'floor park missing'
assert 'Q->chunk_ceiling = next;' in _valve_old, "the valve's ceiling missing"
assert _valve_old.count('valve_acted = 1;') == 3, 'not three valve branches'
assert 'eff_prev_valve = 0;' not in _valve_old, \
    'the splice reached past the valve into the history reset'
src = src[:_va] + '\n'.join([
    "            /* THE CEILING ONLY, AND ONLY EVER DOWNWARD. The steering below",
    "             * measures this same launch against a tighter bound and owns",
    "             * the descent and the park; all that is needed from here is",
    "             * that the floor stop applying. See metal/gen_cofac_host.py. */",
    "            if (!Q->chunk_ceiling || next < Q->chunk_ceiling) {",
    "                fprintf(stderr,",
    "                        \"  cofactor: kernel launch %.0f ms is over this build's\"",
    "                        \" %.0f ms valve bound; the chunk floor no longer holds\"",
    "                        \" above %u records/launch\\n\",",
    "                        (double)launch_ms, (double)COF_LAUNCH_TARGET_MS, next);",
    "                Q->chunk_ceiling = next;",
    "            }"]) + src[_vz:]
# peak_w / peak_width were read only inside the region just removed.
_pw = ("        const int peak_w = use0 ? pk0.width : pk1.width;\n"
       "        const int peak_width = peak_w ? ((use0 ? 0 : 16) | peak_w) : 0;\n")
assert src.count(_pw) == 1, 'peak width lines changed'
src = src.replace(_pw, "", 1)
no_token(src, 'peak_width', 'read only by the removed valve branches')
no_token(src, 'peak_w', 'read only by the removed valve branches')

_va_old = "    int valve_acted = 0;   /* declared here: COF_FLUSH_CK hides a goto done */\n"
assert src.count(_va_old) == 1, 'valve_acted declaration changed'
src = src.replace(_va_old, "", 1)
_vu_old = "    if (!chunk && !valve_acted) {"
assert src.count(_vu_old) == 1, 'the steering gate changed'
src = src.replace(_vu_old, "    if (!chunk) {", 1)
no_token(src, 'valve_acted', 'the valve no longer claims a flush')
print('  the valve records a ceiling; the steering owns the flush')

# ---- THE STEERING ---------------------------------------------------------
# Upstream steers on `stage = t0 + t1` -- a whole side's device time summed
# over every round and slice -- and deliberately left it so (its valve is the
# separate one-way path). Here that sum exceeds the bound at every reachable
# chunk, so the test is always true and parked at the floor forever (8j). So
# this build steers on the MEASURED longest launch, at its own 400 ms bound,
# in upstream's corrected shape:
#
#  - SCALED FROM THE SLICE THAT RAN (eff), not from chunk_cur. A partial,
#    checkpoint- or stop-driven flush runs min(chunk, n) records, and under
#    mixed width the slice is cut against hn3/hn4; scaling chunk_cur divides
#    the wrong quantity. Worst case, growth: 2,000 records measured at 100 ms
#    with chunk_cur 20,000 used to give a next launch ~32x what was measured.
#  - PARK ON PROOF, NOT ON A RATIO. Two over-bound measurements at different
#    slices give the affine response 8h documents (a serial ECM-chain term plus
#    a per-record term); park only when the serial term alone is over the
#    bound. The old 10%-ratio test parked where a smaller slice would have met
#    it. PARKS IN PLACE, never restoring a larger chunk -- the reduction is the
#    safest launch this device has been shown to run.
#  - NOTHING TIMED, NOTHING STEERED. A flush in which no launch was bracketed
#    says nothing about launch length; upstream falls back to the side sum,
#    which is exactly the always-true signal above.
#  - GROWTH AIMS AT HALF THE BOUND (COF_CHUNK_GROW_AIM_MS), descent at 0.8:
#    growth extrapolates and the response is superlinear near full lane
#    occupancy (measured; see the constant). At 0.8 it oscillated.
#  - GROWTH IS CAPPED AT 2x THE MEASURED SLICE PER FLUSH. k_cofac_ecm gives a
#    record G lanes (up to 8) when few records are live, so a SMALL slice runs
#    several times faster per record than a large one. Proportional growth
#    from a G>1 measurement would extrapolate past the G=1 boundary and could
#    land several times over the bound -- the command-buffer range macOS
#    kills. 2x keeps every step within what the last measurement can vouch
#    for; the cost is one or two more flushes of ramp per process.
#  - A park is LIFTED by ANY in-bound launch, not only by growth: an
#    in-bound measurement refutes "no slice can meet the bound" directly, and
#    the interactivity watchdog is contention-dependent (9z-p), so a park can
#    be taken under conditions that pass. Lifting it only on growth (< half
#    the bound) left a park standing through in-bound flushes, after which a
#    real overrun was neither descended nor reported (2026-12-13 review).
#  - At the floor and still over the bound, nothing changes and nothing is
#    printed per flush: the over-bound report above already says it, once per
#    new maximum. Parking there would only stop a later recovery.
_ss = "        const float stage = t0 + t1;\n"
_se = "        if (Q->chunk_cur != was) cof_report_chunk(Q->chunk_cur, n, 0);"
_i0 = src.index(_ss); _i1 = src.index(_se, _i0)
_steer_old = src[_i0:_i1]
assert src.count(_ss) == 1 and src.count(_se) == 1, 'steering region anchors not unique'
assert 'const uint32_t half = Q->chunk_cur / 2;' in _steer_old, 'upstream halving moved'
assert ': Q->chunk_cur * 2;' in _steer_old, 'upstream doubling moved'
assert 'NOT clamped by chunk_ceiling' in _steer_old, 'upstream growth note moved'
src = src[:_i0] + '\n'.join([
    "        /* METAL STEERING on the measured launch; see metal/gen_cofac_host.py",
    "         * for the design and the measurements behind each rule. */",
    "        const float stage = launch_ms;",
    "        uint32_t eff = Q->chunk_cur < n ? Q->chunk_cur : n;",
    "        if (peak_slice_m && peak_slice_m < eff) eff = peak_slice_m;",
    "        /* In bound: the descent history is spent, AND any park is lifted.",
    "         * A park says no slice can meet the bound; an in-bound launch",
    "         * refutes that directly. Clearing it only on growth (< half the",
    "         * bound) let a park taken under transient contention outlive the",
    "         * contention, after which a real overrun (thermal throttling) was",
    "         * neither descended nor, below the earlier peak, reported. A device",
    "         * that truly cannot meet the bound never measures in bound, so it",
    "         * stays parked. */",
    "        if (stage > 0.0f && stage <= COF_CHUNK_TARGET_MS) {",
    "            Q->eff_prev_m = 0; Q->ms_prev_m = 0.0f; Q->width_prev_m = 0;",
    "            Q->chunk_parked = 0;",
    "        }",
    "        if (stage <= 0.0f || !eff) {",
    "            /* Nothing was timed: no evidence about launch length. */",
    "        } else if (stage > COF_CHUNK_TARGET_MS) {",
    "            if (!Q->chunk_parked) {",
    "                /* Proportional, at 0.8x the bound, from the slice that ran. */",
    "                const double want = (double)eff",
    "                                  * ((double)COF_CHUNK_TARGET_MS * 0.8)",
    "                                  / (double)stage;",
    "                uint32_t next = want < 1.0 ? 1u : (uint32_t)want;",
    "                if (next >= eff) next = eff / 2;           /* always shrink */",
    "                if (next < floor_ch) next = floor_ch;",
    "                if (next > Q->chunk_cur) next = Q->chunk_cur;  /* never raise */",
    "                /* Is the bound reachable at all? Same-width pair only. */",
    "                int unreachable = 0;",
    "                if (Q->eff_prev_m > eff && Q->ms_prev_m > 0.0f &&",
    "                    (!Q->width_prev_m || !peak_width_m ||",
    "                     Q->width_prev_m == peak_width_m)) {",
    "                    if (stage >= Q->ms_prev_m) {",
    "                        unreachable = 1;   /* smaller slice, no faster */",
    "                    } else {",
    "                        const double slope = (double)(Q->ms_prev_m - stage)",
    "                                           / (double)(Q->eff_prev_m - eff);",
    "                        if ((double)stage - slope * (double)eff",
    "                            >= (double)COF_CHUNK_TARGET_MS)",
    "                            unreachable = 1;",
    "                    }",
    "                }",
    "                if (unreachable) {",
    "                    fprintf(stderr,",
    "                            \"  cofactor: %u -> %u records/launch moved\"",
    "                            \" %.0f -> %.0f ms, so the launch is not\"",
    "                            \" chunk-bound and no slice can meet this build's\"",
    "                            \" %.0f ms bound; parking at %u records/launch\\n\",",
    "                            Q->eff_prev_m, eff, (double)Q->ms_prev_m,",
    "                            (double)stage, (double)COF_CHUNK_TARGET_MS,",
    "                            Q->chunk_cur);",
    "                    Q->chunk_parked = 1;",
    "                } else if (next < Q->chunk_cur) {",
    "                    Q->eff_prev_m = eff; Q->ms_prev_m = stage;",
    "                    Q->width_prev_m = peak_width_m;",
    "                    Q->chunk_cur = next;",
    "                }",
    "                /* else: at the floor and still over -- reported above. */",
    "            }",
    "        } else if (stage < COF_CHUNK_GROW_AIM_MS && Q->chunk_cur < Q->cap) {",
    "            /* Proportional toward COF_CHUNK_GROW_AIM_MS (half the bound, not",
    "             * descent's 0.8: growth EXTRAPOLATES), at most 2x the slice that",
    "             * was measured, never below the current chunk, never above the",
    "             * queue. Not clamped by chunk_ceiling, by design (upstream's",
    "             * reasoning; a measurement-driven controller corrects growth). */",
    "            double want = (double)eff * (double)COF_CHUNK_GROW_AIM_MS",
    "                        / (double)stage;",
    "            if (want > 2.0 * (double)eff) want = 2.0 * (double)eff;",
    "            uint64_t next = (uint64_t)want;",
    "            if (next > Q->cap) next = Q->cap;",
    "            if (next > Q->chunk_cur) {",
    "                Q->chunk_cur = (uint32_t)next;",
    "                Q->chunk_parked = 0;",
    "                Q->eff_prev_m = 0; Q->ms_prev_m = 0.0f; Q->width_prev_m = 0;",
    "            }",
    "        }",
    ""]) + src[_i1:]
print('  steering: measured launch, slice-scaled, park on proof, growth aims 0.5x, capped 2x')

# ---- the Metal-only cofq_t fields (one list: portlib.COFQ_METAL_FIELDS) --
# Anchored on cofac.cuh's OWN timing declaration, which this generator neither
# adds nor removes; nothing else may hang off it. gen_pipeline_host.py copies
# exactly these back in cofa_wait, from the same list.
_hw = "    double ms_rat, ms_alg, ms_host;"
assert src.count(_hw) == 1, 'cofq_t timing fields missing'
src = src.replace(_hw, _hw + ''.join(
    '\n    %-8s %-14s /* Metal: %s */' % (t, n_ + ';', c)
    for t, n_, c in portlib.COFQ_METAL_FIELDS), 1)
for _t, _n, _c in portlib.COFQ_METAL_FIELDS:
    assert re.search(r'\bQ->%s\b' % _n, src), 'Metal field %s declared and never used' % _n

# ---- the bound: MTL_INTERACTIVITY_BOUND_MS, and the growth gate ----------
_t_old = "#define COF_CHUNK_TARGET_MS   250.0f"
assert src.count(_t_old) == 1, 'target shape changed'
src = src.replace(_t_old, '\n'.join([
    "/* The port's interactivity bound, defined ONCE in metal_rt.h and shared",
    " * with the fbgen root finder. CUDA keeps 250 ms against a whole-side sum;",
    " * this is 400 against a MEASURED launch, one command buffer (9z-k), half",
    " * the ~800 ms at which macOS has been seen killing them on M1/M2. The true",
    " * threshold is undocumented and unmeasured. */",
    "#ifndef COF_CHUNK_TARGET_MS",
    "#define COF_CHUNK_TARGET_MS   MTL_INTERACTIVITY_BOUND_MS",
    "#endif",
    "",
    "/* Where a GROWTH step aims, and therefore also its gate: growth needs",
    " * want > chunk, which needs a launch under this. (There used to be a",
    " * separate 0.6x gate; once growth aimed lower it could never bind, and a",
    " * knob that cannot act makes a control build that silently tests",
    " * nothing.) Not lower than this: a quarter-bound gate would strand auto",
    " * one wave wide (the opening launch measured ~125 ms on a 10-core M3).",
    " *",
    " * Where a GROWTH step aims. Descent aims at 0.8x the bound because it",
    " * interpolates down from a launch measured over it; growth extrapolates",
    " * up past anything measured, and two errors compound there (10-core M3,",
    " * --ecm-b1 2000, 2026-12-13): the launch is SUPERLINEAR near full lane",
    " * occupancy -- 3584 -> 4981 records, both G = 2, cost 230 -> 439 ms, 1.9x",
    " * the time for 1.39x the records -- and the bracket times round 0 slice 0",
    " * only, which read 230 ms in a flush whose worst launch was 274 (1.19x).",
    " * Aimed at 0.8x, growth landed at 439-445 ms, 26 command buffers over the",
    " * bound, then descended, then would grow back: a two-flush oscillation.",
    " * Half the bound absorbs a 2x combined error. Net effect, the dead band",
    " * is [0.5, 1.0] times the bound; it costs launch count (~2 ms each, 9z)",
    " * only on a device where the bound binds. */",
    "#ifndef COF_CHUNK_GROW_AIM_MS",
    "#define COF_CHUNK_GROW_AIM_MS (0.5f * COF_CHUNK_TARGET_MS)",
    "#endif"]), 1)

# ---- REFUSE A LAUNCH NO CHUNK SIZE CAN BOUND ------------------------------
# --ecm-b1 400000 took this machine down TWICE (WindowServer crash, userspace
# watchdog timeout, ~1m47s into cofcheckgate). On Apple silicon the GPU drives
# the display, so a launch a discrete card merely fails is one the compositor
# does not survive. --cof-chunk splits RECORDS, never a record's chain.
#
# WHAT IS BOUNDED IS A LAUNCH, AND A LAUNCH IS curves x one curve. At G = 1 a
# record runs its round's whole curve budget back to back on one lane
# (cofac.cuh, "GROUPS FOR THE LATE ROUNDS"), and round 0 has every record
# live, so G = 1. This used to test ONE curve, which was sound only while the
# 8n derivation cut the default to 1-2 curves per round. With 8n gone the
# default is COF_AUTO_CURVES (8), and a one-curve test would pass
# --ecm-b1 100000 at ~8 x 3.5 s -- past the 15.9 s that killed the box.
#
# The cost model, per side: 0.0413 ms per (prime power + giant step x
# NBABY/4), measured on a 10-core M3 at one curve, 3 limbs, when NBABY was 4
# (the /4 keeps that calibration: s2nv * NBABY is the baby-pair count, ~B2 *
# NBABY / D, which D=30/4 and D=60/8 give alike). Points then: B1 32000 ->
# 1,167 ms (est 1,237), 100000 -> 3,520 (3,819), 400000 -> 10,371 (12,727).
# The kernel has changed since (PRAC stage 1, D=60), which should make it
# faster, i.e. this more conservative -- NOT YET RE-MEASURED on the unified
# build. A side wider than 3 limbs is scaled by (L/3)^2, the multiply's
# cost; narrower sides are NOT scaled down, so the estimate only errs high.
#
# Also applied to the standalone --cofac path (run_cofac), which builds the
# same plans with no guard and runs one launch per round over the whole batch.
_c_old = "#define COF_S2_B2_WATCHDOG_WARN  600000u"
assert src.count(_c_old) == 1, 'stage-2 watchdog warn constant moved'
src = src.replace(_c_old, '\n'.join([
    _c_old,
    "",
    "/* Metal: refuse above this much estimated work in ONE LAUNCH (curves x",
    " * one curve), because no chunking divides a chain. 10 s: launches of 3.6",
    " * and 6.9 s have run here without incident, 15.9 s took the session",
    " * down. A judgement between the two, not a measured line.",
    " *",
    " * THE THRESHOLD IS ONLY AS GOOD AS THE ESTIMATE. It once fired on nothing",
    " * at all for a whole rebase because the estimate stopped counting stage 2",
    " * properly -- a guard that cannot fire reads exactly like one that never",
    " * needs to. cofcheck.sh asserts that --ecm-b1 400000 is refused. */",
    "#ifndef COF_LAUNCH_REFUSE_MS",
    "#define COF_LAUNCH_REFUSE_MS  10000.0",
    "#endif"]), 1)
for _need in ('uint32_t  nprac, ns;', 'uint32_t  s2vmin, s2nv;', '#define CF_ECM_NBABY'):
    assert _need in src, 'refusal estimator input moved: ' + _need

_refuse_fn = '\n'.join([
    "/* ---- Metal: refuse a launch no chunk size can bound ----------------------",
    " * See COF_LAUNCH_REFUSE_MS and metal/gen_cofac_host.py. Returns 1 (and",
    " * says why) when one side's launch would exceed the threshold. */",
    "static int cof_refuse_long_launch(const cf_ecm_dev_t ecm[2], const int meth[2],",
    "                                  const int limbs[2], uint32_t curves)",
    "{",
    "    for (int s = 0; s < 2; s++) {",
    "        if (!meth[s]) continue;",
    "        const double lw = limbs[s] > 3 ? (double)limbs[s] / 3.0 : 1.0;",
    "        const double ms_curve = 0.0413 * lw * lw *",
    "            ((double)ecm[s].ns + (double)ecm[s].s2nv * (double)CF_ECM_NBABY / 4.0);",
    "        const double ms_launch = ms_curve * (double)curves;",
    "        if (ms_launch <= COF_LAUNCH_REFUSE_MS) continue;",
    "        fprintf(stderr,",
    "                \"  cofactor queue: REFUSED -- one ECM curve on side %d is\"",
    "                \" about %.0f ms of work (%u prime powers + %u giant steps at\"",
    "                \" %d limbs), and a record runs all %u curves of a round back\"",
    "                \" to back in ONE kernel launch: roughly %.1f s, which\"",
    "                \" --cof-chunk cannot shorten because it splits records,\"",
    "                \" never the chain.\\n\",",
    "                s, ms_curve, ecm[s].ns, ecm[s].s2nv, limbs[s], curves,",
    "                ms_launch / 1000.0);",
    "        fprintf(stderr,",
    "                \"  On Apple silicon the GPU also drives the display, so a\"",
    "                \" launch that long does not merely fail the task -- it\"",
    "                \" hangs WindowServer and takes the session down. Lower\"",
    "                \" --ecm-b1/--ecm-b2, or cut --ecm-curves and raise\"",
    "                \" --cof-rounds to keep the curve budget in shorter\"",
    "                \" launches.\\n\");",
    "        return 1;",
    "    }",
    "    return 0;",
    "}",
    "",
    ""])
_ci = "static int cofq_init(cofq_t *Q, cofq_out_t *O, uint32_t cap,"
assert src.count(_ci) == 1, 'cofq_init moved'
src = src.replace(_ci, _refuse_fn + _ci, 1)

# In cofq_init: after both per-side plans exist, before the method banner.
_ga = '    {\n        static const char *nm[2] = { "rho", "ECM" };'
assert src.count(_ga) == 1, 'cofactor method banner shape changed'
src = src.replace(_ga, '\n'.join([
    "    {   /* Metal: see cof_refuse_long_launch. */",
    "        const int lw[2] = { Q->L0, Q->L1 };",
    "        if (cof_refuse_long_launch(Q->ecm, Q->meth, lw, Q->ecm_curves)) goto done;",
    "    }",
    _ga]), 1)
# In run_cofac: same place, same cleanup as its own plan-failure branch.
_ra = ('    if (meth0 || meth1)\n'
       '        printf("  ECM: %d rounds; abort after round %d (side 0)')
assert src.count(_ra) == 1, 'run_cofac ECM banner shape changed'
src = src.replace(_ra, '\n'.join([
    "    {   /* Metal: the standalone path builds the same plans; same guard. */",
    "        const int mm[2] = { meth0, meth1 }, lw[2] = { limbs0, limbs1 };",
    "        if (cof_refuse_long_launch(ecm, mm, lw, ecm_curves)) {",
    "            cf_ecm_dev_free(&ecm[0]); cf_ecm_dev_free(&ecm[1]);",
    "            free(buf); free(rest); free(j0); free(j1); free(i0); free(i1);",
    "            free(small0); free(small1); free(side0ok); free(alg_job);",
    "            free(st0); free(nf0); free(fac0);",
    "            return -1;",
    "        }",
    "    }",
    _ra]), 1)
# The cleanup above is COPIED from run_cofac's own failure branch, so it must
# still be that branch's list -- asserted, or a new allocation upstream would
# leak only on the refusal path.
_rf = ('        cf_ecm_dev_free(&ecm[0]); cf_ecm_dev_free(&ecm[1]);\n'
       '        free(buf); free(rest); free(j0); free(j1); free(i0); free(i1);\n'
       '        free(small0); free(small1); free(side0ok); free(alg_job);\n'
       '        free(st0); free(nf0); free(fac0);\n'
       '        return -1;')
assert src.count(_rf) == 1, "run_cofac's plan-failure cleanup changed; update the refusal's"
print('  refuses a launch (curves x one curve) no chunk size can bound, in both paths')

# ---- report a change in what is PRINTED, not in the internal slice --------
# step is min(chunk, n), so when the old and new chunk both exceed n the
# internal value changes and the rendered line does not: one q printed the same
# line twice. Compare what goes out.
_rc_old = '\n'.join([
    "    fprintf(stderr, \"  cofactor chunk: %u records/launch, %u launch%s per\"",
    "            \" round over %u records (%s)\\n\", step, nl, nl == 1 ? \"\" : \"es\", n,",
    "            pinned ? \"pinned by --cof-chunk\" : \"auto\");"])
assert src.count(_rc_old) == 1, 'cof_report_chunk shape changed'
src = src.replace(_rc_old, '\n'.join([
    "    static uint32_t last_step, last_nl, last_n;",
    "    static int last_pinned = -1;",
    "    if (step == last_step && nl == last_nl && n == last_n",
    "        && pinned == last_pinned) return;",
    "    last_step = step; last_nl = nl; last_n = n; last_pinned = pinned;",
    _rc_old]), 1)

# ---- nothing removed may survive half-removed ----------------------------
for _tok, _why in [('ecm_rounds', '8n is dropped'), ('curves_set', '8n is dropped'),
                   ('rounds_in', '8n is dropped'), ('cf_kname', 'portlib names kernels'),
                   ('g_cofq_dev', 'cofq_t is bound by value'),
                   ('g_cofq_refs', 'cofq_t is bound by value')]:
    no_token(src, _tok, _why)

# ---- write, only after every assert -------------------------------------
_marker = '#ifndef CUDA_SIEVE_COFAC_CUH'
assert src.count(_marker) == 1, 'include-guard marker moved'
open(OUT, 'w').write(src)
print('wrote %s: %d kernels removed, %d launches rewritten' % (OUT, nk, nl))
# The same body without the standalone prelude, for bench_host.cpp, which
# supplies those includes itself -- as bench_kernels.cu includes cofac.cuh.
open('bench/metal/cofac_host.inc', 'w').write(
    '/* cofac.cuh host half, for inclusion by bench_host.cpp. Generated by\n'
    ' * metal/gen_cofac_host.py; cofac_metal.cpp is the standalone form used by\n'
    ' * the Phase 6a run_cofac gate. */\n' + src[src.index(_marker):])
print('wrote bench/metal/cofac_host.inc')
