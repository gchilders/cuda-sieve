#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Porting aid, NOT part of the build. Transforms bench_kernels.cu's device
# halves into bench_kernels_body.metal.inc. Same contract as
# gen_fbgen_metal.py: the .inc is committed and reviewed like any other
# source; this exists so a later CUDA-side change can be re-diffed.
import os, re

SRC = 'bench/bench_kernels.cu'
OUT = 'bench/metal/bench_kernels_body.metal.inc'
lines = open(SRC).read().split('\n')

def span(first_marker, last_marker):
    b = next(i for i, l in enumerate(lines) if first_marker in l)
    e = next(i for i, l in enumerate(lines) if last_marker in l)
    d = 0; started = False
    for i in range(e, len(lines)):
        d += lines[i].count('{') - lines[i].count('}')
        if '{' in lines[i]: started = True
        if started and d == 0: return b, i
    raise SystemExit('unterminated ' + last_marker)

b1, e1 = span('template <bool SLABBED>', 'void k_fill_l2(')          # sieve core
# Ends at k_intersect_bitmap, not k_intersect_compact: the unified tree added
# that kernel (and its helper isect_filter_word) AFTER the old end marker, where
# it was invisible to a coverage check that only looked inside this region.
b2, e2 = span('uint32_t bgcd(', 'void k_intersect_bitmap(')
# The reciprocal gate's device half. bench_kernels.cu:1992's own comment says
# it exists so "a CUDA-codegen/device-only regression cannot hide behind the"
# CPU check -- which is exactly the class of thing a port should keep.
k3 = next(i for i, l in enumerate(lines)
          if l.startswith('__global__ void k_verify_td_mod_cases'))
_d, _seen, e3 = 0, False, k3
for _i in range(k3, len(lines)):
    _d += lines[_i].count('{') - lines[_i].count('}')
    if '{' in lines[_i]: _seen = True
    if _seen and _d == 0: e3 = _i; break
b3 = k3
while not lines[b3].startswith('typedef struct'): b3 -= 1   # carry td_mod_case_t

# Same gate for ss_first's two magic forms (upstream 2a3dfb0). Worth the same
# as the reciprocal gate and for the same reason: the two-step path exists
# because the one-step numerator can overflow, and only the device runs it.
k4 = next(i for i, l in enumerate(lines)
          if l.startswith('__global__ void k_verify_ss_first_cases'))
_d, _seen, e4 = 0, False, k4
for _i in range(k4, len(lines)):
    _d += lines[_i].count('{') - lines[_i].count('}')
    if '{' in lines[_i]: _seen = True
    if _seen and _d == 0: e4 = _i; break
b4 = k4
while not lines[b4].startswith('typedef struct'): b4 -= 1   # carry ss_first_case_t
assert 'ss_first_case_t' in '\n'.join(lines[b4:e4 + 1]), 'ss_first_case_t not carried'
body = ('\n'.join(lines[b1:e1 + 1]) + '\n\n' + '\n'.join(lines[b2:e2 + 1])
        + '\n\n' + '\n'.join(lines[b3:e3 + 1])
        + '\n\n' + '\n'.join(lines[b4:e4 + 1]))

import portlib

# ---- HOST functions inside the device region, dropped by RULE ------------
# The spans this generator takes as "the device half" also contain host code
# written between device helpers. Two of those were rescued BY NAME
# (build_slices_b, then ss_tiers after it compiled into the metallib as dead
# code); the unified tree adds six more in one cluster (ss_folds, ss_tabled,
# k_apply_smem, ss_group, ss_order_before, ss_fold_count, ss_tab_count). By
# name does not scale and misses the next one, so: in the CUDA source, a
# function defined `static ...` with no __device__/__global__/__host__ is host
# code, full stop -- CUDA itself would refuse to call it from a kernel. It is
# dropped here, and any CALL to one that survives is an error.
BK_SRC_BODY = body
body, HOST_DROPPED = portlib.strip_host_functions(body)
print('  dropped %d host functions from the device region: %s'
      % (len(HOST_DROPPED), ', '.join(HOST_DROPPED)))
_KSRC = portlib.KERNEL_SRCS          # one list, shared with the host generators
TPARAMS = portlib.kernel_template_params(_KSRC)

# Kernel heads whose __launch_bounds__ is chosen by #if (k_fill_s0_dyn,
# k_intersect_bitmap). Collapsed to one __global__ BEFORE anything else reads
# the head: the later __launch_bounds__ strip consumes a newline, and would
# otherwise leave `__global__ #else` -- a directive no longer at line start.
_IFHEAD = re.compile(r'#if[^\n]*\n[ \t]*__global__[ \t]+__launch_bounds__\([^)]*\)[ \t]*\n'
                     r'#else[ \t]*\n[ \t]*__global__[ \t]+__launch_bounds__\([^)]*\)[ \t]*\n'
                     r'#endif[ \t]*\n')
_nifhead_src = len(re.findall(r'#if[^\n]*\n[ \t]*__global__', body))
body, _nifhead = _IFHEAD.subn('__global__\n', body)
assert _nifhead == _nifhead_src, ('%d #if-chosen kernel heads, %d collapsed: a new'
                                  ' shape' % (_nifhead_src, _nifhead))
print('  collapsed %d #if-chosen kernel heads' % _nifhead)

# COVERAGE AGAINST THE WHOLE FILE, not the extracted region. A kernel outside
# the region is invisible to a region-only check, and k_intersect_bitmap -- new
# in the unified tree, launched by pipeline.cuh -- was exactly that. Anything
# deliberately not ported goes in EXCLUDED with its reason.
EXCLUDED = {}
_file_kernels = set(portlib.kernel_template_params(['bench/bench_kernels.cu']))
_declared = sorted(set(re.findall(r'\bvoid\s+(k_\w+)\s*\(', portlib._strip_comments(body)))
                   & _file_kernels)
_missing = sorted(_file_kernels - set(_declared) - set(EXCLUDED))
assert not _missing, ('bench_kernels.cu kernels outside the extracted region and not'
                      ' in EXCLUDED: %s' % ', '.join(_missing))

# K is DERIVED, not typed. Template parameters come from each kernel's own
# declaration; instantiations are the closure of what the host can REQUEST
# (portlib.instantiation_closure over the rewritten host code), so the device
# side builds exactly the names mtlKernelName will ask for -- off-default ones
# included, which are the ones no run would otherwise exercise.
_MACROS = portlib.lift_macros(['bench/bench.h', 'bench/pipeline.cuh'],
                              ['PIPE_CELLBITS', 'NORM_CONST', 'NORM_HORNER', 'NORM_INTERP'])
_host = []
for _f in ['bench/pipeline.cuh', 'bench/bench_main.cu', 'bench/bench_kernels.cu']:
    _t, _ = portlib.rewrite_launches(open(_f).read(), TPARAMS)
    _t, _ = portlib.kernels_as_values(_t, TPARAMS)
    _host.append(_t)
_host.append(open('bench/metal/phase5_test.cpp').read())   # hand-written gate
CLOSURE = portlib.instantiation_closure(_host, TPARAMS, _MACROS, {'SLABBED': ['false', 'true']})
K, _unreq = portlib.derive_K(_declared, TPARAMS, CLOSURE)
for _k in _unreq:
    print('  note: %s is templated and nothing requests it -- no instance built' % _k)

# `__host__ __device__` helpers (ss_tab_of, ...): the host half is meaningless here.
body = re.sub(r'\b__host__\s+', '', body)
body = body.replace('__device__ __forceinline__ ', 'static inline ')
body = body.replace('__device__ ', 'static inline ')
body = body.replace('__restrict', '')
# MSL has no `long long`; its `long` is already 64-bit.
body = body.replace('unsigned long long', 'ulong').replace('long long', 'long')

# ---- the two-level fill buffer depth ------------------------------------
# k_fill_l1 and k_fill_l2 declare L1_NBUF*L1_CAP uint32 plus two NBUF-word
# counters, and on Metal one more word for the __syncthreads_or vote:
#
#     128 * CAP * 4  +  128*4  +  128*4  +  4
#
# At CUDA's CAP = 64 that is 33,796 B against Apple's HARD 32,768 B ceiling,
# which has no opt-in tier to raise the way CUDA's ~100 KB does. 61 is the
# largest value that fits (32,260 B, 508 B spare) -- MEASURED against the
# driver's own refusal, not estimated. The cap is a pure buffering depth:
# L1_FLUSH is derived from it and every store is bounds-checked against it,
# so this changes how often a buffer flushes and nothing about what the
# kernel produces.
#
# Rewritten HERE rather than #defined in the wrapper, because the extracted
# region carries CUDA's own #define and would override anything set earlier.
for _nm in ('L1_CAP', 'L2_CAP'):
    body, _n = re.subn(r'#define ' + _nm + r'(\s+)64\b',
                       '#define ' + _nm + r'\g<1>61', body)
    if _n: print('retuned %s 64 -> 61 for the 32 KB threadgroup ceiling' % _nm)

# __launch_bounds__(N, M): the second argument is CUDA's
# minBlocksPerMultiprocessor and has no Metal analogue; the first becomes
# MSL's own attribute, which the shim applies at the kernel head instead.
body = re.sub(r'__global__\s+__launch_bounds__\([^)]*\)\s*\n?', '__global__ ', body)

# ---- optional buffer arguments ------------------------------------------
# Buffer indices the HOST sometimes passes nullptr for. Metal has no "unbound
# argument": setBuffer:nil is an UNSET argument and the validation layer
# refuses to dispatch (plan 9z-c). So these are declared under an MSL function
# constant instead -- when the constant is false the argument does not exist
# and Metal asks for nothing.
#
# metal_rt sets ONE constant, a uint bitmask at index 0, bit i meaning
# "argument i is bound"; the per-argument booleans are derived from it below.
#
# The list was first taken from the audit in plan 9z-c, and is now DERIVED
# and checked both ways against the CUDA sources (below the table). An entry
# missing here that the host passes nullptr for is refused by metal_rt at the
# launch, naming the kernel and the argument.
#
# BY PARAMETER NAME, not by index. They were indices until upstream 2a3dfb0
# inserted `nsplit` in the middle of k_apply's list and shifted the last two by
# one: the names 24 and 25 then meant `probe_x` (a scalar) and `probe_out`.
# That particular shift happened to stop compiling, because a scalar cannot be
# declared `device T *`. Had the inserted parameter landed one place further
# along, the mask would simply have described the wrong two buffers, and the
# only symptom would have been a validation abort on a path that passes null.
OPTIONAL_BUFFERS = {
    'k_apply':             ['dbg_cells', 'dump', 'probe_out', 'survbits',   # ngate: in the tail
                            'sp', 'srt', 'sg', 'slp', 'smag'],
    'k_apply_ovf_dense':   ['sp', 'srt', 'sg', 'slp', 'smag'],
    'k_apply_sparse':      ['sp', 'srt', 'sg', 'slp', 'smag'],
    'k_fill_atomic':       ['gate', 'walk_cur', 'walk_next'],
    'k_fill_merged':       ['gate'],
    'k_fill_rows':         ['gate'],
    'k_intersect_bitmap':  ['nrow0'],
    'k_intersect_compact': ['nqb', 'nrow0', 'out_a', 'out_b', 'out_x', 'twosided'],
    'k_transform':         ['rt_out', 'walk_cur'],
    # k_resieve_scatter and k_resieve_rows are NOT emitted here: they come from
    # td.cuh/pipeline.cuh through gen_td_metal.py, which carries its own table.
}
# Checked BOTH ways against the CUDA sources (portlib.derive_optional_buffers,
# fourth review 2026-12-13; this table was hand-written and missed ten
# parameters unified main can pass null). The one entry the CUDA scan cannot
# see is phase5_test.cpp's, a Metal-only gate that passes survbits null.
#
# Derived-nullable but NOT optional (portlib.check_optional_buffers explains
# why optional would be wrong). Each was classified by reading the kernel and
# every launch, then adversarially re-verified, 2026-12-13; k_fill_atomic's
# index was measured to crash Apple's compiler service when made optional.
_TWO = ('GUARDED: the only launch is inside `if (d_two && hn && hn <= icap)`'
        ' (bench_kernels.cu recovery block, mirrored in metal/bench_host.cpp)')
_U2 = ('UNREAD: touched only under `if constexpr (U2)`; the one U2 launch'
       ' passes (uint2*)bk->index, which use_u2 requires non-null')
_IX = ('UNREAD: touched only under `if constexpr (INDEX)` (dead after the U2'
       ' branch continues); every INDEX=true, U2=false launch passes bk->index,'
       ' which selects INDEX by being non-null')
_SP = ('GUARDED: the only launch is under `if (sp_mode)`, which needs'
       ' can_sparse, which needs ngate != NULL (pipeline.cuh)')
_GF = ('GUARDED: the only launch is under `if (gate_bits && gshift)`, the'
       ' exact condition under which d_gate is allocated and passed')
# The small-sieve tables under --no-smallsieve. The derivation cannot see
# these: the launches pass MEMBERS (D.sp in bench_host, S->sp in the
# pipeline), and portlib._may_be_null follows bare identifiers only. Both
# structs are memset 0 and the tables are allocated only under
# `if (cfg->small_sieve && fbs && fbs->n)`, so the flag leaves them null --
# which metal_rt refused ("argument(s) 13 14 15 16 17 passed null"), so a
# documented CUDA option did not run here. Optional is right, not merely
# convenient: every read in all three bodies sits under nsmall, nfold, ntab
# or `nsplit > nwrp`, and each of those is 0 when the tables are absent.
# validationcheck's --no-smallsieve arm runs the path.
_SSWHY = ('NULL under --no-smallsieve (a member of a memset-0 struct, allocated'
          ' only with the small sieve); read only under nsmall/nfold/ntab/nsplit,'
          ' all 0 then')
_SS = {k: _SSWHY for k in ('sp', 'srt', 'sg', 'slp', 'smag')}
NOT_OPTIONAL = {
    'k_apply_ovf_dense': {'ngate': _SP},
    'k_apply_sparse':    {'ngate': _SP},
    'k_build_summary':   {'bits': _TWO},
    'k_fill_atomic':     {'index': _IX, 'index_ovf': _IX, 'out_u2': _U2},
    'k_fill_s0_dyn':     {'index': _IX, 'out_u2': _U2,
                          'gate': 'GUARDED: both launches sit under use_s0_dyn,'
                                  ' which requires gate_bits != NULL'},
    'k_gate_fold':       {'bits': _GF, 'gate': _GF},
    'k_purge':           {'bits': _TWO},
    'k_purge_prime':     {'bits': _TWO},
    'k_resieve_rewalk':  {'bits': _TWO},
}
print('  ' + portlib.derive_optional_buffers(
    OPTIONAL_BUFFERS, _declared,
    allow_extra={'k_apply': dict({'survbits': 'metal/phase5_test.cpp passes it null'}, **_SS),
                 'k_apply_ovf_dense': _SS,
                 'k_apply_sparse': {k: v for k, v in _SS.items() if k != 'smag'}},
    not_optional=NOT_OPTIONAL))

body, OPT_INDICES, _opt_seen = portlib.emit_kernels(body, K, TPARAMS, OPTIONAL_BUFFERS)

assert not portlib.re.search(r'\bbuild_slices_b\s*\(', ''.join(
    c if k else ' ' for c, k in zip(body, portlib._code_mask(body)))), \
    'host helper build_slices_b reached the device half'

# k_fill_l1 / k_fill_l2 are BACK. They wanted 33,792 B of static threadgroup
# memory against Apple's 32,768 B ceiling; metal/bench_kernels.metal now
# overrides L1_CAP/L2_CAP from 64 to 62, which brings the footprint to exactly
# 32,768 B. The cap is a pure buffering depth -- L1_FLUSH is derived from it
# and every store is bounds-checked against it -- so the change is
# functionally neutral, not an approximation.

# (ss_tiers and its neighbours are host code dropped by _strip_host_functions
#  near the top of this file, by rule rather than by name.)

# ---- address spaces ------------------------------------------------------
head_re = re.compile(r'(static inline[^;{()]*?\b(\w+)\s*\()([^{;]*?)(\)\s*\n?\s*\{)', re.S)
# Address spaces on device-helper parameters are a per-parameter decision, not
# a blanket one, and getting it wrong would be silent: `S` is the THREADGROUP
# sieve array, while the small-prime tables passed beside it are device
# buffers. Every helper in this region that takes a pointer is spelled out
# here rather than guessed, and the assert below REFUSES to guess for one that
# is not -- upstream 6997d77 added ss_setup, which the old default sent to
# `thread` and which then failed as an MSL overload error 600 lines into a
# generated file, with nothing pointing back to this table.
HELPER_SPACES = {
    'ss_add':                  {'S': 'threadgroup'},
    'ss_setup':                {'sp': 'device', 'srt': 'device', 'sg': 'device',
                                'smag': 'device', 'mm_out': 'thread'},
    'sieve_small':             {'S': 'threadgroup', 'sp': 'device', 'srt': 'device',
                                'sg': 'device', 'slp': 'device', 'smag': 'device'},
    'apply_cell_side_effects': {'probe_out': 'device', 'dump': 'device'},
    # upstream 2a3dfb0's --fill-gate: the side-1 survivor bitmap, folded, as a
    # device buffer the fill kernels read per candidate record.
    'fill_gate_drops':         {'gate': 'device'},
}

# ---- address spaces INFERRED from the call sites --------------------------
# The unified tree split the hot kernels into a dozen pointer-taking helpers
# (~60 parameters). Each one's space is decided by what its callers PASS -- a
# kernel buffer (device), a shared array (threadgroup) or a local (thread) --
# so that is what is read, rather than ~60 entries typed by hand and retyped
# at every rebase. HELPER_SPACES above stays, as a CROSS-CHECK: an entry that
# disagrees with what the callers pass is an error, and so is a parameter that
# receives two different spaces at two call sites.
HELPER_SPACES, _n_inf, _n_conf = portlib.infer_helper_spaces(body, HELPER_SPACES)
print('  inferred %d helper pointer address spaces from their call sites;'
      ' %d hand entries confirmed by them' % (_n_inf, _n_conf))
body, nq, _unspecified, _hs_used = portlib.apply_helper_spaces(body, HELPER_SPACES)
_hs_dead = sorted('%s(%s)' % (f, n) for f, d in HELPER_SPACES.items()
                  for n in d if (f, n) not in _hs_used)
assert not _hs_dead, (
    'HELPER_SPACES entries that matched no device helper pointer parameter: %s.\n'
    'The helper or the parameter was renamed; the address space it names is no\n'
    'longer being applied to anything.' % ', '.join(_hs_dead))
assert not _unspecified, (
    'device helper pointer parameters with no entry in HELPER_SPACES: %s.\n'
    'Add each one explicitly -- defaulting to `thread` is a guess, and a wrong\n'
    'guess surfaces as an MSL overload error in the generated file rather than\n'
    'here.' % ', '.join(sorted(set(_unspecified))))

# nlost is this file's only 64-bit atomic counter. Metal has no 64-bit atomics
# at all (Phase 0), so it becomes a PAIR of uint32 words and
# cuda_msl_compat.h's atomicAdd(device uint*, ulong) folds the carry across
# them. Two little-endian uint32 words at one address ARE a little-endian
# uint64, so the host's existing 8-byte readback needs no change at all.
# Every 64-bit counter in this region is a DIAGNOSTIC written with atomicAdd:
# nlost (records the walk could not place), and the resieve/purge/intersect
# probe counters. Metal has no 64-bit atomics at all (Phase 0), so each
# becomes a pair of uint32 words with the carry folded across them by
# cuda_msl_compat.h's atomicAdd64. Because two little-endian uint32 words at
# one address ARE a little-endian uint64, the host's existing 8-byte readback
# of each counter is unchanged -- there is no host-side edit at all.
#
# This is only sound because they are diagnostics: the pair is eventually
# consistent rather than atomic as a unit. Nothing computes from them.
COUNTERS64 = portlib.ull_counters(BK_SRC_BODY)   # derived, not listed
print('  64-bit diagnostic counters as uint32 pairs: %s' % ' '.join(COUNTERS64))
body, _c64 = portlib.counters64(body, COUNTERS64)
_dead = [c for c, n in _c64.items() if not n]
assert not _dead, '64-bit counters that no longer occur: %s' % ', '.join(_dead)

# ---- k_apply's slice-log table: GONE in the unified tree ------------------
# This port used to strip k_apply's 128-byte shared copy of the slice-log LUT,
# because those 128 bytes were exactly what put region 14 over Apple's 32 KB
# threadgroup ceiling. main adopted Kyle's record format (MERGE_PLAN 4.1):
# a bucket record is `offset | logp << 16`, apply decodes `r >> 16`, and there
# is no LUT at all. Asserted rather than assumed, so a future upstream that
# brings a table back is noticed here instead of mis-handled.
assert not re.search(r'\blut\s*\[', body), 'k_apply has a LUT again; see the note above'

# ---- pointer address spaces on LOCALS and CASTS, by rule ------------------
# MSL needs an address space on every pointer type, locals and casts
# included. This used to be a handful of hand-placed replacements -- some
# unasserted, so they did nothing silently once their text moved -- and the
# unified tree adds more (out32, Tb, T, rec ...). Now: inside each function,
# with every parameter already qualified, a local pointer or cast takes the
# space of what it points at. Anything left unqualified afterwards is an error.
# Run for what they REFUSE as much as what they do: none of the sieve
# kernels uses a void lambda or a width-limited shuffle today, and either
# arriving upstream should be transformed here, not met as an MSL error.
body, _lam = portlib.inline_lambdas(body)
assert not _lam, _lam
body, _ws = portlib.width_shuffles(body)
assert not _ws, _ws
body = portlib.qualify_locals(body)
body, _rr = portlib.rename_msl_reserved(body)
body, _il = portlib.inline_degree_lambdas(body)
body, _idh = portlib.thread_ids_to_helpers(body)
print('  launch ids passed to %d helpers: %s' % (len(_idh), ' '.join(_idh)))
assert _il == {'init_words': 10, 'init_sparse': 2}, _il
print('  inlined degree lambdas: %s' % _il)
if _rr: print('  renamed MSL-reserved identifiers: %s' % _rr)
print('  qualified local pointers and casts by what they point at')
# ---- the fp64 norm fallback ----------------------------------------------
# The one place in the sieve that genuinely needs binary64. Rewritten onto
# softfp64.h, which Phase 2 proved bit-exact against hardware fp64 -- so this
# is the same computation, not an approximation.
#
# CONTRACTION: the CUDA line is `accd = accd * ud + N.dd[k] * vpd;` and nvcc
# contracts a*b+c into an fma by default (-fmad=true), as does clang for C at
# its default -ffp-contract. sf_fma is genuinely single-rounded, so it
# reproduces that. Flip NORM_FP64_NO_FMA if a comparison against a real nvcc
# build ever shows otherwise -- that determination belongs to Phase 7.
# The unified tree carries this block THREE times (the dense apply, its
# overflow path, and the apply_eval_norm helper), indented differently, with
# the degree spelled `N.deg` or `deg`, and one copy also takes the sign in
# fp64. So it is matched as a COMPUTATION -- indent and degree captured -- and
# counted against the source, not as one block of exact text.
_FP64 = re.compile(
    r'^(?P<i>[ \t]*)const double a = \(double\)\(\(int64_t\)ii \* N\.a0 \+ \(int64_t\)jj \* N\.b0\);\n'
    r'(?P=i)const double b = \(double\)\(\(int64_t\)ii \* N\.a1 \+ \(int64_t\)jj \* N\.b1\);\n'
    r'(?P=i)const double ud = a / N\.A, vd = b / N\.B;\n'
    r'(?P=i)double accd = N\.dd\[(?P<deg>N\.deg|deg)\], vpd = 1\.0;\n'
    r'(?P=i)#pragma unroll\n'
    r'(?P=i)for \(int k = BENCH_MAX_DEGREE - 1; k >= 0; k--\)\n'
    r'(?P=i)    if \(k < (?P=deg)\) \{ vpd \*= vd; accd = accd \* ud \+ N\.dd\[k\] \* vpd; \}\n'
    r'(?P=i)s = \(float\)fabs\(accd\);\n'
    r'(?P<sign>(?P=i)sign = \(accd < 0\.0\) \? 1u : 0u;\n)?', re.M)
def _fp64_sub(m):
    i, deg = m.group('i'), m.group('deg')
    out = (i + '/* Apple GPUs have no `double`; softfp64.h is bit-exact binary64 in\n'
           + i + ' * integer ops (Phase 2 gate). Same computation, same rounding. */\n'
           + i + 'const sf64 a = sf_from_i64((long)ii * N.a0 + (long)jj * N.b0);\n'
           + i + 'const sf64 b = sf_from_i64((long)ii * N.a1 + (long)jj * N.b1);\n'
           + i + 'const sf64 ud = sf_div(a, N.A), vd = sf_div(b, N.B);\n'
           + i + 'sf64 accd = N.dd[%s], vpd = SF_ONE_D;\n' % deg
           + i + '#pragma unroll\n'
           + i + 'for (int k = BENCH_MAX_DEGREE - 1; k >= 0; k--)\n'
           + i + '    if (k < %s) {\n' % deg
           + i + '        vpd = sf_mul(vpd, vd);\n'
           + '#ifdef NORM_FP64_NO_FMA\n'
           + i + '        accd = sf_add(sf_mul(accd, ud), sf_mul(N.dd[k], vpd));\n'
           + '#else\n'
           + i + '        accd = sf_fma(accd, ud, sf_mul(N.dd[k], vpd));\n'
           + '#endif\n'
           + i + '    }\n'
           + i + 's = sf_to_f32(sf_abs(accd));\n')
    if m.group('sign'):
        # IEEE `accd < 0.0`: false for -0.0 and for NaN, which a bare sign-bit
        # test would get wrong in exactly those two cases. sf_lt is IEEE.
        out += i + 'sign = sf_lt(accd, sf_zero(0u)) ? 1u : 0u;\n'
    return out
_n_src = body.count('const double a = (double)((int64_t)ii * N.a0')
body, _n_fp64 = _FP64.subn(_fp64_sub, body)
assert _n_fp64 == _n_src and _n_src > 0, (
    'fp64 norm fallback: %d in the source, %d rewritten' % (_n_src, _n_fp64))
_masked = ''.join(c if k else ' ' for c, k in zip(body, portlib._code_mask(body)))
assert not re.search(r'\bdouble\b', _masked), 'a `double` survives in device code'
print('fp64 fallback rewritten onto softfp64 (%d sites)' % _n_fp64)

# The function-constant declarations every optional argument derives from.
# One uint from the host, booleans derived here, so a kernel never needs the
# host to know which constant indices it declares -- which matters because
# Metal REJECTS a constant value for an index a function does not declare.
body = portlib.mask_decl(OPT_INDICES) + body

# Constants from bench.h the device code uses: lifted by name, never retyped.
_already = ''.join(open(os.path.join('bench/metal', h)).read() for h in
                   ('cuda_msl_compat.h', 'softfp64.h', 'portable_log2.h', 'plattice_msl.h',
                    'td_msl.h', 'slab_msl.h', 'bench_kernels.metal'))
_lifted, _names = portlib.lift_used_defines(body, ['bench/bench.h'], _already)
_hdfn, _hdnames = portlib.lift_used_hd_functions(body, 'bench/bench.h')
print('  lifted %d host/device functions from bench.h: %s' % (len(_hdnames), ' '.join(_hdnames)))
print('  lifted %d constants from bench.h: %s' % (len(_names), ' '.join(_names)))
body = ('/* ---- constants from bench.h, lifted by name (portlib.lift_used_defines) ---- */\n'
        + _lifted + '\n' + _hdfn + body)
open(OUT, 'w').write(body + '\n')
print('wrote %s (%d lines, %d heads qualified)' % (OUT, body.count('\n'), nq))
