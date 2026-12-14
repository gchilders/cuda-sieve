#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Porting aid, NOT part of the build. Produces td_body.metal.inc from td.cuh's
# device half. Forking td.cuh properly is what lets bench_kernels.metal and
# cofac_metal.cpp drop their copies of td_mod_magic, SS_KSHIFT, TD_SCAN_BLK
# and TD_FMAX -- td.cuh calls SS_KSHIFT "the single source of truth for the
# bias shift", and a duplicated single source of truth is a contradiction
# waiting to rot.
#
# The kernel emitter, the address-space inference and the rest of the
# CUDA->MSL transformation are portlib's, shared with gen_bench_kernels.py.
# Until the 2026-12-10 rebase this file carried its own copy of the emitter,
# and it had already drifted from the sieve's: no closure-derived instances,
# no shared-union hoisting, hand-placed local-pointer fixes. What remains here
# is only what is genuinely td's.
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portlib

SRC = 'bench/td.cuh'
OUT = 'bench/metal/td_body.metal.inc'
lines = open(SRC).read().split('\n')

b = next(i for i, l in enumerate(lines) if l.startswith('#if defined(__CUDACC__)'))
e = next(i for i in range(len(lines) - 1, 0, -1)
         if lines[i].startswith('#endif  /* __CUDACC__ */'))
body = '\n'.join(lines[b + 1:e])
TD_SRC_BODY = body
# tdpoly_t and tdsmall_t are declared above td.cuh's __CUDACC__ guard, so they
# come from td_msl.h -- generated from that same section -- rather than being
# prepended here. bench_kernels.metal needs them too.

# pipeline.cuh used to carry one kernel (k_resieve_bucket), which this file
# pulled in because it called td_rank. The unified tree removed it; pipeline.cuh
# is host orchestration again. Asserted, so a kernel added there later is
# noticed instead of silently missing from the metallib.
assert '__global__' not in portlib._strip_comments(open('bench/pipeline.cuh').read()), (
    'pipeline.cuh declares a kernel again; decide which generator emits it')

body, HOST_DROPPED = portlib.strip_host_functions(body)
if HOST_DROPPED:
    print('  dropped %d host functions from the device region: %s'
          % (len(HOST_DROPPED), ', '.join(HOST_DROPPED)))

_KSRC = portlib.KERNEL_SRCS          # one list, shared with the host generators
TPARAMS = portlib.kernel_template_params(_KSRC)

# Kernel heads whose __launch_bounds__ is chosen by #if: one __global__ first.
_IFHEAD = re.compile(r'#if[^\n]*\n[ \t]*__global__[ \t]+__launch_bounds__\([^)]*\)[ \t]*\n'
                     r'#else[ \t]*\n[ \t]*__global__[ \t]+__launch_bounds__\([^)]*\)[ \t]*\n'
                     r'#endif[ \t]*\n')
_nifhead_src = len(re.findall(r'#if[^\n]*\n[ \t]*__global__', body))
body, _nifhead = _IFHEAD.subn('__global__\n', body)
assert _nifhead == _nifhead_src, '%d #if-chosen kernel heads, %d collapsed' % (_nifhead_src, _nifhead)

# COVERAGE against td.cuh as a whole: every kernel it declares is emitted.
_file_kernels = set(portlib.kernel_template_params(['bench/td.cuh']))
_declared = sorted(set(re.findall(r'\bvoid\s+(k_\w+)\s*\(', portlib._strip_comments(body)))
                   & _file_kernels)
_missing = sorted(_file_kernels - set(_declared))
assert not _missing, 'td.cuh kernels outside the extracted region: %s' % ', '.join(_missing)

# K DERIVED from what the host can request -- see gen_bench_kernels.py.
_MACROS = portlib.lift_macros(['bench/bench.h', 'bench/pipeline.cuh'],
                              ['PIPE_CELLBITS', 'NORM_CONST', 'NORM_HORNER', 'NORM_INTERP'])
_host = []
for _f in ['bench/pipeline.cuh', 'bench/bench_main.cu', 'bench/bench_kernels.cu',
           'bench/td.cuh', 'bench/cofac.cuh']:
    _t, _ = portlib.rewrite_launches(open(_f).read(), TPARAMS)
    _t, _ = portlib.kernels_as_values(_t, TPARAMS)
    _host.append(_t)
# cofac.cuh launches from host templates over the limb count L, which takes
# every value CF_LMIN..CF_LMAX -- read from bench.h, not typed.
_LR = portlib.lift_macros(['bench/bench.h'], ['CF_LMIN', 'CF_LMAX'])
_ENCL = {'SLABBED': ['false', 'true'],
         'L': [str(v) for v in range(int(_LR['CF_LMIN']), int(_LR['CF_LMAX']) + 1)]}
CLOSURE = portlib.instantiation_closure(_host, TPARAMS, _MACROS, _ENCL)
K, _unreq = portlib.derive_K(_declared, TPARAMS, CLOSURE)
for _k in _unreq:
    print('  note: %s is templated and nothing requests it -- no instance built' % _k)

body = re.sub(r'\b__host__\s+', '', body)
body = body.replace('__device__ __forceinline__ ', 'static inline ')
body = body.replace('__device__ ', 'static inline ')
body = body.replace('__restrict', '')
body = body.replace('unsigned long long', 'ulong').replace('long long', 'long')
body = body.replace('__umulhi(', 'mulhi(').replace('__umul64hi(', 'mulhi(')
body = re.sub(r'__global__\s+__launch_bounds__\([^)]*\)\s*\n?', '__global__ ', body)

# Parameters the host may pass nullptr for, BY NAME, checked BOTH ways against
# the CUDA sources by portlib.derive_optional_buffers -- every one listed must
# be either tested for null in the kernel body or possibly passed null by some
# launch, and every such one must be listed.
#
# This table was hand-written until the fourth review (2026-12-13) and had gone
# stale: unified main's verify q calls queue_record(nacc, NULL), which reaches
# k_gather_ab, k_td_record_warp and k_cand_stats as a null `dn` through a lambda
# and a function parameter, and k_scatter_sel's tdflags/spec are padded in as
# nullptr defaults. None was listed, and metal_rt now REFUSES a null for an
# argument the kernel reads, so q 1 of every band would have died. Some entries
# are over-approximations the static scan cannot rule out (k_record_scan's
# buffers are null only when rs_on is off, which also skips the launch); an
# extra entry costs one function constant and no correctness.
OPTIONAL_BUFFERS = {
    'k_cand_stats':             ['dn'],
    'k_gather_ab':              ['dn'],
    'k_resieve_rows':           ['ispow'],
    'k_resieve_scatter':        ['ispow', 'walk_cur'],
    'k_resieve_scatter_coarse': ['ispow'],
    'k_scatter_sel':            ['spec', 'tdflags'],
    'k_td':                     ['fac', 'faccnt', 'nhit', 'sel', 'sm'],
    # sm / sm_fast: NULL for a side whose line-sieved factor base is empty
    # (nsmcap 0 -- an incomplete --cadofb file can do it on side 1), and
    # queue_record launches this kernel for both sides unguarded. The kernel
    # reads them only inside loops bounded by nfast/nsm, which are then 0, so
    # CUDA is fine; Metal needs the binding to be optional. Found by the
    # 2026-12-13 member-argument audit (127 of 129 member pointers SAFE).
    'k_td_record_warp':         ['dn', 'sm', 'sm_fast'],
    'k_tdsmall_advance':        ['sm_fast'],
}
# Derived-nullable but NOT optional: see portlib.check_optional_buffers. Each
# reason was classified by reading the kernel and every launch, then
# adversarially re-verified (2026-12-13). Making any of these optional was
# measured to crash Apple's compiler service for the record scans.
_RS = ('GUARDED: launched only under `if (rs_on)` (pipeline.cuh, the scan'
       ' launch), and rs_on is set only after d_ridx/d_rsc/rp_x/rp_p all'
       ' allocate and is cleared where they are freed')
NOT_OPTIONAL = {
    'k_record_scan':    {'index': _RS, 'npair': _RS, 'pp': _RS, 'px': _RS},
    'k_record_scan_u2': {'npair': _RS, 'pp': _RS, 'px': _RS},
    'k_resieve_scatter_coarse': {
        'walk_cur': 'UNREAD: read only under `if constexpr (SLABBED)` in'
                    ' rs_walk_one; the host passes null only to SLABBED=false'},
}
# Optional for a reason the derivation cannot see: the null arrives through a
# STRUCT MEMBER (C->d_sm[side]), and portlib follows only bare identifiers.
_EMPTY_SIDE = ('MEMBER NULL: C->d_sm/d_sm_fast[side] stay NULL when that'
               ' side\'s line-sieved FB is empty (pipe_td_init skips nsmcap 0),'
               ' and pipe_td_queue_record launches for both sides unguarded')
print('  ' + portlib.derive_optional_buffers(OPTIONAL_BUFFERS, _declared,
                                             not_optional=NOT_OPTIONAL,
                                             allow_extra={'k_td_record_warp':
                                                 {'sm': _EMPTY_SIDE,
                                                  'sm_fast': _EMPTY_SIDE}}))
body, OPT_INDICES, _ = portlib.emit_kernels(body, K, TPARAMS, OPTIONAL_BUFFERS)

# Address spaces inferred from call sites; these hand entries are CROSS-CHECKS.
HELPER_SPACES = {'td_rank': {'bits': 'device', 'gbase': 'device'},
                 'td_divide_out': {'fac': 'device'}}
HELPER_SPACES, _n_inf, _n_conf = portlib.infer_helper_spaces(body, HELPER_SPACES)
print('  inferred %d helper pointer address spaces; %d hand entries confirmed'
      % (_n_inf, _n_conf))
body, nq, _unspecified, _hs_used = portlib.apply_helper_spaces(body, HELPER_SPACES)
_hs_dead = sorted('%s(%s)' % (f, n) for f, d in HELPER_SPACES.items()
                  for n in d if (f, n) not in _hs_used)
assert not _hs_dead, 'HELPER_SPACES entries that matched nothing: %s' % ', '.join(_hs_dead)
assert not _unspecified, ('helper pointer parameters no caller determines: %s'
                          % ', '.join(sorted(set(_unspecified))))

# Derived from the source's `unsigned long long *` parameters, not listed.
COUNTERS64 = portlib.ull_counters(TD_SRC_BODY)
print('  64-bit diagnostic counters as uint32 pairs: %s' % ' '.join(COUNTERS64))
body, _c64 = portlib.counters64(body, COUNTERS64)
_dead = [c for c, n in _c64.items() if not n]
assert not _dead, '64-bit counters that no longer occur: %s' % ', '.join(_dead)

# k_classify takes the factor-base bound as a `double` because CADO's gap test
# is written against doubles and prp.cuh matches it deliberately. Apple GPUs
# have no double, so it arrives as its 64-bit pattern and cof_classify
# (prp_msl.h) consumes it through softfp64. The HOST passes the same 8 bytes.
n_lim = body.count('constant double &lim')
assert n_lim, 'k_classify no longer takes `double lim`; revisit the softfp64 carriage'
body = body.replace('constant double &lim', 'constant sf64 &lim')
print('  k_classify: lim carried as a binary64 bit pattern (softfp64), %d site(s)' % n_lim)

# ---- k_td's congruence test: one struct load, not six field loads ---------
# Profiled against a GTX 1080 with identical work (17,625,929 hits): the
# small-prime congruence test was 324.2 ms on the M3 against 81.2, and copying
# the 32-byte tdsmall_t once instead of reading six fields of tile[e] from
# threadgroup memory cut it to 223.4 (-31%), TD -18% in the pipeline, identical
# relations (CLAUDE.md, plan 8q). Applied to every block that opens with the
# field-by-field read, scoped to that block.
_TILE = re.compile(r'^(?P<i>[ \t]*)const uint32_t m = tile\[e\]\.m, g = tile\[e\]\.g;\n', re.M)
_nte = 0
while True:
    mt = _TILE.search(body)
    if not mt: break
    # the end of the block this line sits in
    d, z = 0, mt.end()
    while True:
        if body[z] == '{': d += 1
        elif body[z] == '}':
            if d == 0: break
            d -= 1
        z += 1
    blk = body[mt.end():z].replace('tile[e].', 'te.')
    body = (body[:mt.start()] + mt.group('i') + 'const tdsmall_t te = tile[e];\n'
            + mt.group('i') + 'const uint32_t m = te.m, g = te.g;\n' + blk + body[z:])
    _nte += 1
assert _nte >= 1, 'k_td congruence-test tile read shape changed'
print('  tile[e] loaded once per prime, not field by field (%d site(s))' % _nte)

# MSL has no lambdas: k_td_scan_subwarp*'s void [&] helpers (two `do_slow`s
# and `flush`) are inlined at each call -- BEFORE qualify_locals, so the local
# pointers inside the copies are qualified in their new home. Pinned, so a new
# lambda upstream is reported here rather than as an MSL syntax error.
body, _lam = portlib.inline_lambdas(body)
assert _lam == {'do_slow': 4, 'flush': 2}, _lam
print('  inlined void lambdas at their calls: %s' % _lam)
# width-limited shuffles -> compat helpers taking the lane; BEFORE
# thread_ids_to_helpers, which then carries threadIdx wherever they landed
body, _ws = portlib.width_shuffles(body)
assert _ws == {'__shfl_up_sync': 2, '__shfl_sync': 2}, _ws   # one each, in flush, inlined twice
print('  width-limited shuffles rewritten: %s' % _ws)
body = portlib.qualify_locals(body)
body, _rr = portlib.rename_msl_reserved(body)
if _rr: print('  renamed MSL-reserved identifiers: %s' % _rr)
body, _il = portlib.inline_degree_lambdas(body)
assert not _il, _il
body, _idh = portlib.thread_ids_to_helpers(body)
if _idh: print('  launch ids passed to %d helpers: %s' % (len(_idh), ' '.join(_idh)))
_masked = ''.join(c if k else ' ' for c, k in zip(body, portlib._code_mask(body)))
assert not re.search(r'\bdouble\b', _masked), 'a `double` survives in td device code'

body = portlib.mask_decl(OPT_INDICES) + body
_already = ''.join(open(os.path.join('bench/metal', h)).read() for h in
                   ('cuda_msl_compat.h', 'softfp64.h', 'sf_sites.h', 'bigint_msl.h',
                    'prp_msl.h', 'plattice_msl.h', 'slab_msl.h', 'td_msl.h', 'td.metal'))
_lifted, _names = portlib.lift_used_defines(body, ['bench/bench.h'], _already)
_hdfn, _hdnames = portlib.lift_used_hd_functions(body, 'bench/bench.h')
print('  lifted %d constants and %d host/device functions from bench.h: %s'
      % (len(_names), len(_hdnames), ' '.join(_names + _hdnames)))
body = ('/* ---- constants from bench.h, lifted by name (portlib.lift_used_defines) ---- */\n'
        + _lifted + '\n' + _hdfn + body)
open(OUT, 'w').write(body + '\n')
print('wrote %s (%d lines, %d heads qualified)' % (OUT, body.count('\n'), nq))
