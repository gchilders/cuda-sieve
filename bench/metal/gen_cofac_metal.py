#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Porting aid, NOT part of the build. Produces cofac_body.metal.inc from
# cofac.cuh's device half: the ECM/rho helpers that follow
# `#include "cofac_arith.cuh"`, and every __global__ kernel in the file. The
# .inc is committed and reviewed like any other source.
#
# The kernel emitter, the address-space inference, the lambda inliner and the
# constant lifter are portlib's, shared with gen_bench_kernels.py and
# gen_td_metal.py. Until the unified-main port this file carried its own
# emitter, parameter builder and address-space table -- the third copy of a
# transformation CLAUDE.md says must have one (Phase 3: "two copies of that
# transformation would drift, and a drifting transformation produces a file
# that compiles and computes something else"). What remains here is only what
# is genuinely the cofactoriser's.
#
# The Montgomery arithmetic itself (mz<L> and the per-width products) is NOT
# emitted here: it lives in cofac_arith.cuh upstream, and gen_msl_headers.py
# turns that into cofac_arith_msl.h, which prp_msl.h shares. A second copy in
# this file would be a duplicate definition at best and a drifting one at
# worst.
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portlib

SRC = 'bench/cofac.cuh'
OUT = 'bench/metal/cofac_body.metal.inc'

raw = open(SRC).read()

# __launch_bounds__(N, M) (k_cofac and k_cofac_ecm carry (256, 2)). Its second
# argument is a CUDA register directive with no MSL equivalent. Its FIRST is a
# correctness ceiling here, not only a performance hint: the stage-2 baby table
# is striped at a fixed COFAC_THREADS_MAX stride, s_bx[(k*L + l)*256 + tid], so
# a threadgroup wider than 256 would read another thread's baby X-coordinates --
# no fault, just missed stage-2 splits (third review, 2026-12-13). CUDA refuses
# such a launch outright; on Metal the same refusal comes from
# [[max_total_threads_per_threadgroup(N)]], which caps the pipeline's
# maxTotalThreadsPerThreadgroup, and metal_rt fails closed on any launch above
# that (mtlErrorLaunchOutOfResources). So N is TRANSLATED onto each instance's
# wrapper below, not dropped. It is also a compiler hint, so it may move
# register allocation: a performance effect to measure, not assume.
# Stripped from the source in its declaration form only -- the word also appears
# in cofac.cuh's prose.
LAUNCH_BOUNDS = {}
def _lb_strip(m):
    LAUNCH_BOUNDS[m.group(2)] = int(m.group(1))
    return '__global__ void %s(' % m.group(2)
raw, _nlb = re.subn(r'__global__[ \t]+__launch_bounds__\(\s*(\d+)\s*(?:,[^)]*)?\)[ \t]*\n?[ \t]*'
                    r'void\s+(\w+)\s*\(', _lb_strip, raw)
assert _nlb == 2 and sorted(LAUNCH_BOUNDS) == ['k_cofac', 'k_cofac_ecm'], (
    'expected __launch_bounds__ on k_cofac and k_cofac_ecm, found %s;'
    ' check which kernels carry one now' % LAUNCH_BOUNDS)
assert not re.search(r'__launch_bounds__\s*\(', portlib._blank(raw)), (
    'a __launch_bounds__ in a shape the strip did not recognise')
print('  __launch_bounds__ -> max_total_threads_per_threadgroup: %s' % LAUNCH_BOUNDS)

# ---- the regions ----------------------------------------------------------
# Helpers: from cofac_arith.cuh's include to the top-level `#if
# defined(__CUDACC__)` that opens the kernel-and-host-driver region. "Top
# level" is load-bearing: mz_ecm_stage2_pass has a `#if defined(__CUDACC__)`
# of its own, inside its body.
_INC = '#include "cofac_arith.cuh"\n'
assert raw.count(_INC) == 1, 'cofac.cuh no longer includes cofac_arith.cuh exactly once'
_h0 = raw.index(_INC) + len(_INC)
_blank_raw = portlib._blank(raw)
_depth, _h1 = 0, None
for _m in re.finditer(r'[{}]|^#if defined\(__CUDACC__\)[ \t]*$', _blank_raw[_h0:], re.M):
    _t = _m.group(0)
    if _t == '{': _depth += 1
    elif _t == '}': _depth -= 1
    elif _depth == 0: _h1 = _h0 + _m.start(); break
assert _h1, 'no top-level #if defined(__CUDACC__) after the arithmetic include'
helpers = raw[_h0:_h1]

# Kernels: every __global__ in the file, by brace matching. Nothing else from
# the __CUDACC__ region is device code -- it is cf_run_rounds, the queue and the
# relation writer, which gen_cofac_host.py ports.
_kernels, _kstart_of = [], {}
for _m in re.finditer(r'^(?:template\s*<[^>]*>\s*\n)?__global__\b', _blank_raw, re.M):
    assert _m.start() > _h1, 'a kernel above the device region: %s' % raw[_m.start():_m.start() + 60]
    # the body must follow the parameter list directly: a prototype would
    # otherwise take the NEXT function's body (third review)
    _pa0 = raw.index('(', _m.end())
    _pz0 = portlib._close_paren(_blank_raw, _pa0)
    _ob = portlib._skip_ws(_blank_raw, _pz0 + 1)
    assert _blank_raw[_ob] == '{', ('a __global__ declaration without a body: %s'
                                    % raw[_m.start():_m.start() + 80])
    # on BLANKED text, like the head: a `}` in a comment would otherwise end
    # the kernel early, and the generator succeeded (fourth review)
    _z = portlib._close_brace(_blank_raw, _ob)
    _kstart_of[re.search(r'__global__\s+void\s+(\w+)', raw[_m.start():_ob]).group(1)] = _m.start()
    _kernels.append(raw[_m.start():_z + 1])
_file_kernels = set(portlib.kernel_template_params([SRC]))
_found_l = [re.search(r'__global__\s+void\s+(\w+)', k).group(1) for k in _kernels]
_found = set(_found_l)
assert len(_found_l) == len(_found), 'a kernel extracted twice: %s' % sorted(
    k for k in _found if _found_l.count(k) > 1)
assert _found == _file_kernels, ('kernel extraction disagrees with kernel_template_params:'
                                 ' extra %s, missing %s' % (sorted(_found - _file_kernels),
                                                            sorted(_file_kernels - _found)))
print('  %d kernels: %s' % (len(_kernels), ' '.join(sorted(_found))))

# Extraction keeps each kernel's text and drops the conditionals AROUND it. That
# is sound only for conditionals that are TRUE in this build, so the enclosing
# stack of every kernel is computed and each entry must be one of these. A
# kernel in an #else branch, or under a condition not listed, fails here rather
# than being compiled as if its guard held.
_LMAX = int(portlib.lift_macros(['bench/bench.h'], ['CF_LMAX'])['CF_LMAX'])
_TRUE_GUARDS = {'#if defined(__CUDACC__)': True, '#if CF_LMAX >= 4': _LMAX >= 4}
_ig = re.search(r'^#ifndef (\w+)\n#define \1\b', raw, re.M)    # the include guard
assert _ig, 'cofac.cuh include guard not found'
_TRUE_GUARDS['#ifndef ' + _ig.group(1)] = True
_stack, _ctx = [], {}
# at the offset the extraction USED -- the first textual `void NAME(` can be a
# comment quoting it, which gave that comment's stack (fourth review)
_kstarts = {o: k for k, o in _kstart_of.items()}
assert sorted(_kstarts.values()) == sorted(_found), 'extraction offsets incomplete'
_pos = 0
for _ln in raw.split('\n'):
    for _o in [o for o in _kstarts if _pos <= o < _pos + len(_ln) + 1]:
        _ctx[_kstarts[_o]] = list(_stack)
    _pp = re.match(r'[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)', _ln)
    if _pp:
        _d = _pp.group(1)
        if _d in ('if', 'ifdef', 'ifndef'): _stack.append(re.sub(r'\s+', ' ', _ln.strip()))
        elif _d == 'endif': _stack.pop()
        else: _stack[-1] = '#%s (of %s)' % (_d, _stack[-1])
    _pos += len(_ln) + 1
assert not _stack, 'unbalanced conditionals in cofac.cuh'
for _k, _st in sorted(_ctx.items()):
    for _g in _st:
        _g = re.sub(r'\s*/\*.*$|\s*//.*$', '', _g)
        assert _TRUE_GUARDS.get(_g), ('%s sits under `%s`, which this generator does not know'
                                      ' to be true in this build' % (_k, _g))

# ---- the stage-2 baby table: hoist mz_ecm_stage2_pass's two lambdas -----
# cofac.cuh picks the table's home by `#if defined(__CUDACC__)`: on CUDA it is
# striped through the kernel's shared s_bx (24 KB at L = 3, 32 KB at L = 4 per
# 256-thread block); off CUDA it is a thread-local mz<L>[CF_ECM_NBABY] and
# s_bx is ignored. The CUDA branch is taken: it is what the CUDA build runs,
# and at L = 4 it needs exactly 32,768 B -- Apple's whole threadgroup budget,
# which it fits with nothing to spare (and which therefore allows one
# threadgroup per core: whether the thread-local branch is faster on this GPU
# is a measurement, not a reading).
#
# The branch's two lambdas -- load_bx RETURNS a value, which
# portlib.inline_lambdas does not handle -- are hoisted to file-scope templates
# that take their captures as leading parameters. The captures are computed,
# not listed: the identifiers the bodies name that are parameters of the
# enclosing function, which is everything a lambda at the top of a body can
# capture. Asserted, so a new capture fails here instead of compiling against
# a file-scope name.
_ifm = list(re.finditer(r'^#if defined\(__CUDACC__\)[ \t]*\n', helpers, re.M))
assert len(_ifm) == 1, 'expected one in-function __CUDACC__ branch in the helpers, found %d' % len(_ifm)
_if = _ifm[0]
_else = helpers.index('\n#else', _if.end())
_endif = helpers.index('\n#endif', _else)
_cuda_branch = helpers[_if.end():_else + 1]
_tmpl = re.search(r'(template\s*<[^>]*>)\s*\n\s*CF_NOINLINE\s+int\s+mz_ecm_stage2_pass\s*\(',
                  helpers)
assert _tmpl, 'mz_ecm_stage2_pass head changed'
_pa = _tmpl.end() - 1
_pz = portlib._close_paren(portlib._blank(helpers), _pa)
_fa = helpers.index('{', _pz) + 1                       # body, after its brace
_fb = portlib._close_brace(helpers, _fa - 1)            # its closing brace
assert _fa <= _if.start() < _fb, 'the __CUDACC__ branch is not in mz_ecm_stage2_pass'
_encl_params = [p.strip() for p in portlib._split_args(helpers[_pa + 1:_pz]) if p.strip()]
_encl_names = {portlib.param_name(p): p for p in _encl_params}
# the branch is the body's first statement, so nothing local precedes it
assert not portlib._blank(helpers[_fa:_if.start()]).strip(), (
    'mz_ecm_stage2_pass has code before its __CUDACC__ branch; the hoist assumes'
    ' the lambdas can capture only parameters')
_LAM = re.compile(r'auto\s+(\w+)\s*=\s*\[&\]\s*\(([^()]*)\)\s*(?:->\s*([^{]+?))?\s*\{')
_hoisted, _rest, _i = [], [], 0
for _lm in _LAM.finditer(portlib._blank(_cuda_branch)):
    _z = portlib._close_brace(_cuda_branch, _lm.end() - 1)
    assert _cuda_branch[_z + 1] == ';', _lm.group(1)
    _rest.append(_cuda_branch[_i:_lm.start()]); _i = _z + 2
    _nm, _ps, _ret = _lm.group(1), _lm.group(2), (_lm.group(3) or 'void').strip()
    _lbody = _cuda_branch[_lm.end() - 1:_z + 1]
    _pn = set(portlib.param_name(p) for p in portlib._split_args(_ps) if p.strip())
    _caps = sorted(set(re.findall(r'(?<![\w.>])[A-Za-z_]\w*', portlib._blank(_lbody)))
                   & set(_encl_names) - _pn)
    _hoisted.append((_nm, _ps, _ret, _lbody, _caps))
_rest.append(_cuda_branch[_i:])
assert not portlib._blank(''.join(_rest)).strip(), (
    'the __CUDACC__ branch holds more than its lambdas: %r' % ''.join(_rest).strip()[:80])
assert [h[0] for h in _hoisted] == ['load_bx', 'save_bx'], [h[0] for h in _hoisted]
for _nm, _ps, _ret, _lbody, _caps in _hoisted:
    assert _caps == ['s_bx', 'tid'], ('%s captures %s; the hoist passes s_bx and tid'
                                      % (_nm, _caps))
_fdefs = ''
_fn_text = helpers[_fa:_fb]
for _nm, _ps, _ret, _lbody, _caps in _hoisted:
    _hn = 'mz_ecm_stage2_pass_' + _nm
    _fdefs += ('/* %s: mz_ecm_stage2_pass\'s `%s` lambda (CUDA branch), hoisted to a\n'
               ' * function because MSL has no lambdas; it captured %s. */\n'
               '%s\nCF_FN %s %s(%s, %s)\n%s\n\n'
               % (_hn, _nm, ' and '.join(_caps), _tmpl.group(1), _ret, _hn,
                  ', '.join(_encl_names[c] for c in _caps), _ps.strip(), _lbody))
    _fn_text, _nc = re.subn(r'\b%s\s*\(' % _nm, '%s<L>(%s, ' % (_hn, ', '.join(_caps)), _fn_text)
    print('  hoisted lambda %s -> %s (%d calls)' % (_nm, _hn, _nc))
    assert _nc >= 3, '%s: only %d calls' % (_nm, _nc)
# splice: the function text with calls rewritten, minus the branch; the hoisted
# definitions go immediately before the template head.
_off_if, _off_end = _if.start() - _fa, _endif + len('\n#endif') - _fa
_branch_len = _off_end - _off_if
_fn_text_orig = helpers[_fa:_fb]
# the branch text is unchanged by the call rewrite (calls live outside it)
assert _fn_text[_off_if:_off_if + _branch_len] == _fn_text_orig[_off_if:_off_end], (
    'a lambda call inside its own branch?')
_fn_text = (_fn_text[:_off_if] + '/* the stage-2 baby table: CUDA branch taken, its two lambdas\n'
            '     * hoisted above this function (gen_cofac_metal.py) */'
            + _fn_text[_off_if + _branch_len:])
# ...above the function's own doc comment, which belongs to the function
_doc = re.search(r'/\*(?:(?!\*/).)*\*/\s*$', helpers[:_tmpl.start()], re.S)
_ins = _doc.start() if _doc else _tmpl.start()
helpers = (helpers[:_ins] + _fdefs + helpers[_ins:_fa] + _fn_text + helpers[_fb:])
assert 'defined(__CUDACC__)' not in portlib._blank(helpers)

# ---- mz_rho's goto ----------------------------------------------------------
# MSL rejects goto and labels outright. mz_rho's outer loop is `for (;;)`, left
# only by `return 0` or by `goto found` from inside its inner `while`, so the
# jump becomes a flag and two breaks -- the while's, then the for's, placed
# before the `r <<= 1` the jump skipped. The same control flow, written the way
# MSL allows. Every anchor asserted: an unasserted replace is a silent no-op.
_RHO = [
    ('    uint32_t steps = 0, r = 1;\n',
     '    uint32_t steps = 0, r = 1;\n'
     '    bool rho_found = false;   /* stands in for the CUDA source\'s goto */\n'),
    ('if (!mz_is_one<L>(&g)) goto found;',
     'if (!mz_is_one<L>(&g)) { rho_found = true; break; }'),
    ('        }\n        r <<= 1;\n        if (steps >= budget) { *acc += steps; return 0; }\n'
     '    }\n\nfound:\n',
     '        }\n        if (rho_found) break;\n        r <<= 1;\n'
     '        if (steps >= budget) { *acc += steps; return 0; }\n    }\n\n'),
]
for _a, _b in _RHO:
    assert helpers.count(_a) == 1, 'mz_rho goto rewrite anchor: %r' % _a[:60]
# The flag-and-two-breaks translation is right only if the goto sits DIRECTLY in
# the inner while -- one `break` must leave that while and nothing else. Moved a
# loop deeper, every anchor above would still match and the break would leave
# the wrong loop (third review). So: between the goto and the `}` that anchor 3
# opens with, braces balance, and no for/while/do/switch is entered.
_g0 = helpers.index(_RHO[1][0]) + len(_RHO[1][0])
_g1 = helpers.index(_RHO[2][0])
_between = portlib._blank(helpers[_g0:_g1])
assert _between.count('{') == _between.count('}') and not re.search(
    r'\b(?:for|while|do|switch)\b', _between), (
    'mz_rho: the goto is no longer directly inside the inner while; the'
    ' flag-and-two-breaks rewrite would leave the wrong loop')
for _a, _b in _RHO:
    helpers = helpers.replace(_a, _b)
print('  rewrote mz_rho\'s goto as a flag and two breaks')

# ---- assemble and port ----------------------------------------------------
body = helpers + '\n\n' + '\n\n'.join(_kernels) + '\n'
body, HOST_DROPPED = portlib.strip_host_functions(body)
print('  dropped %d host functions from the helpers: %s' % (len(HOST_DROPPED), ', '.join(HOST_DROPPED)))

# cofq_t travels BY VALUE in CUDA and carries device pointers a shader cannot
# use as host values; the device sees cofq_dev_t (metal/cofac.metal), a struct
# of GPU addresses bound as one argument buffer whose pointers metal_rt makes
# resident (mtl_argbuf_t). Both by-value launches, asserted.
body, _ncq = re.subn(r'\bcofq_t\s+Q\b', 'cofq_dev_t Q', body)
assert _ncq == 2, 'expected cofq_t by value in k_cof_enqueue and k_rel_pack, found %d' % _ncq

# CF_MASKED_L3 is a namespace-scope constexpr in the host region; lifted by
# NAME into program-scope `constant` (MSL's home for a file-scope constant).
_cm = re.findall(r'^static constexpr (uint8_t) (CF_MASKED_L3) = ([^;]+);', raw, re.M)
assert len(_cm) == 1, 'CF_MASKED_L3 definition changed'
CONSTS = '/* lifted from cofac.cuh by name */\nconstant %s %s = %s;\n\n' % _cm[0]

TPARAMS = portlib.kernel_template_params(['bench/bench_kernels.cu', 'bench/td.cuh',
                                          'bench/pipeline.cuh', SRC])
_MACROS = portlib.lift_macros(['bench/bench.h', 'bench/pipeline.cuh'],
                              ['PIPE_CELLBITS', 'NORM_CONST', 'NORM_HORNER', 'NORM_INTERP'])
_host = []
for _f in ['bench/pipeline.cuh', 'bench/bench_main.cu', 'bench/bench_kernels.cu',
           'bench/td.cuh', SRC]:
    _t, _ = portlib.rewrite_launches(open(_f).read(), TPARAMS)
    _t, _ = portlib.kernels_as_values(_t, TPARAMS)
    _host.append(_t)
# cofac.cuh's host templates range over the limb count L, CF_LMIN..CF_LMAX,
# read from bench.h rather than typed. CF_ENQ(A, B) is a macro the closure
# cannot see through, so its pairs come from cof_enqueue's own switch.
_LR = portlib.lift_macros(['bench/bench.h'], ['CF_LMIN', 'CF_LMAX'])
_LV = [str(v) for v in range(int(_LR['CF_LMIN']), int(_LR['CF_LMAX']) + 1)]
CLOSURE = portlib.instantiation_closure(_host, TPARAMS, _MACROS,
                                       {'SLABBED': ['false', 'true'], 'L': _LV})
_enq = re.findall(r'case (\d) \* 8 \+ (\d): CF_ENQ\(\1, \2\);', raw)
assert len(_enq) == len(_LV) ** 2, 'cof_enqueue switch: %d pairs for %d widths' % (len(_enq), len(_LV))
CLOSURE.setdefault('k_cof_enqueue', set()).update(_enq)
K, _unreq = portlib.derive_K(sorted(_file_kernels), TPARAMS, CLOSURE)
assert not _unreq, 'templated kernels nothing instantiates: %s' % _unreq
for _k in sorted(K):
    if K[_k][0]:
        print('  %s: %s' % (_k, ' '.join('<%s>' % ','.join(i) for i in sorted(K[_k][1]))))

body = re.sub(r'\b__host__\s+', '', body)
body = body.replace('CF_NOINLINE ', 'static inline ')
body = body.replace('CF_FN ', 'static inline ')
body = body.replace('CF_HD ', 'static inline ')
body = body.replace('__device__ __forceinline__ ', 'static inline ')
body = body.replace('__device__ ', 'static inline ')
body = body.replace('__restrict', '')
body = body.replace('unsigned long long', 'ulong').replace('long long', 'long')
body = body.replace('__umulhi(', 'mulhi(').replace('__umul64hi(', 'mulhi(')

# Parameters the host may pass nullptr for, BY NAME (seventh review: an index
# table let a new kernel go unlisted). Checked BOTH ways below against what the
# sources say: k_cofac's rho launch passes literal NULL prac/s2mask (which only
# mz_split, never reading them, receives); k_cofac_ecm<L,0> passes NULL s2mask,
# and never a null prac (cf_ecm_dev_init fails on an empty plan) -- the old
# table listed prac there too, copied from k_cofac (third review).
OPTIONAL_BUFFERS = {
    'k_cofac':            ['iters', 'prac', 's2mask', 'part'],
    'k_cofac_ecm':        ['iters', 's2mask', 'part'],
    'k_cof_selflags':     ['part'],
    'k_cof_part_flags3':  ['d_n4'],     # never null today; the body tests it
    'k_cof_part_unpack3': ['part3', 'iters3', 'part', 'iters'],
    'k_cof_enqueue':      ['dn'],
}
# Checked BOTH ways against what the CUDA sources say (portlib.
# derive_optional_buffers): every pointer a kernel body tests for null, and
# every one some launch may pass a null for -- literally, through a local, a
# parameter default, or a caller several levels up -- must be listed, and
# nothing else may be. One copy of that derivation serves all three kernel
# generators; this file used to carry its own, which was how td's table went
# stale without anything noticing (fourth review, 2026-12-13).
print('  ' + portlib.derive_optional_buffers(OPTIONAL_BUFFERS, [k for k in K]))
body, OPT_INDICES, _ = portlib.emit_kernels(body, K, TPARAMS, OPTIONAL_BUFFERS)
_COFAC_TMAX = int(portlib.lift_macros(['bench/bench.h'], ['COFAC_THREADS_MAX'])['COFAC_THREADS_MAX'].rstrip('uU'))
for _k, _n in sorted(LAUNCH_BOUNDS.items()):
    # the stripe stride is COFAC_THREADS_MAX: a bound above it would not protect it
    assert _n <= _COFAC_TMAX, ('%s: __launch_bounds__(%d) exceeds COFAC_THREADS_MAX %d'
                               % (_k, _n, _COFAC_TMAX))
    _ninst = len(K[_k][1]) if K[_k][0] else 1
    body, _nb = re.subn(r'^kernel void (%s(?:_\w+)?)\s*\(' % _k,
                        lambda m, _k=_k, _n=_n: (
                            ('[[max_total_threads_per_threadgroup(%d)]]\n' % _n + m.group(0))
                            if (m.group(1) == _k or re.fullmatch(_k + r'(?:_\d+)+', m.group(1)))
                            else m.group(0)),
                        body, flags=re.M)
    _got = len(re.findall(r'^\[\[max_total_threads_per_threadgroup\(%d\)\]\]\nkernel void %s(?:_\d+)*\s*\('
                          % (_n, _k), body, re.M))
    assert _got == _ninst, ('%s: bounded %d wrappers, %d instances' % (_k, _got, _ninst))

# Address spaces, inferred from call sites (portlib); no hand entries needed
# unless inference cannot tell.
HELPER_SPACES = {}
HELPER_SPACES, _n_inf, _n_conf = portlib.infer_helper_spaces(body, HELPER_SPACES)
print('  inferred %d helper pointer address spaces' % _n_inf)
body, nq, _unspecified, _hs_used = portlib.apply_helper_spaces(body, HELPER_SPACES)
assert not _unspecified, ('helper pointer parameters no caller determines: %s'
                          % ', '.join(sorted(set(_unspecified))))

# 64-bit counters. `out` (k_cof_status_hist, k_cof_abandon_count) is a real
# atomic counter and becomes a uint32 PAIR -- Metal has no 64-bit atomics, and
# two little-endian words at one address ARE the little-endian uint64 the host
# reads back. `iters`/`iters3` are per-record arrays written without atomics,
# which Metal's plain 64-bit loads and stores already do; they stay ulong.
# Derived and asserted rather than listed.
# (kernel, parameter) pairs, derived: every 64-bit pointer parameter (either
# spelling) that is an atomicAdd target. Each such parameter must be used ONLY
# as an atomicAdd target -- the uint32-pair emulation is eventually consistent,
# not atomic as a unit, so a plain load/store through it would read a torn value
# and a plain 64-bit store would land on two words the device now treats as
# 32-bit (third review: retyping by name with nothing checking the uses).
_KPARAMS = {k: v['params'] for k, v in portlib.cuda_kernels([SRC]).items()}
_C64 = []
for _k in _kernels:
    _nm = re.search(r'__global__\s+void\s+(\w+)', _k).group(1)
    _code = portlib._blank(_k[_k.index('{', _k.index(')')):])
    for _p in _KPARAMS[_nm]:
        if not re.search(r'\b(?:unsigned\s+long\s+long|uint64_t)\s*\*', _p): continue
        _n = portlib.param_name(_p)
        _uses = [m.start() for m in re.finditer(r'\b%s\b' % _n, _code)]
        _atom = [m.start() for m in re.finditer(r'\batomicAdd\(\s*&?\s*%s\b' % _n, _code)]
        if not _atom: continue
        _atom_at = set(m.end() - len(_n) for m in re.finditer(r'\batomicAdd\(\s*&?\s*%s\b' % _n, _code))
        assert set(_uses) == _atom_at, ('%s uses its 64-bit counter %s other than as an'
                                        ' atomicAdd target; the uint32-pair emulation'
                                        ' cannot carry that' % (_nm, _n))
        _C64.append((_nm, _n))
assert sorted(_C64) == [('k_cof_abandon_count', 'out'), ('k_cof_status_hist', 'out')], (
    '64-bit atomic counters are now %s; revisit the uint32-pair emulation' % _C64)
# Converted INSIDE the owning kernels only: counters64 works by name, and
# mz_split has an unrelated `uint64_t *out` of its own.
_n64 = 0
for _nm, _n in _C64:
    assert not K[_nm][0], '%s is templated; scope its counter by instance' % _nm
    _km = re.search(r'^kernel void %s\s*\(' % _nm, body, re.M)
    assert _km, 'wrapper for %s not found' % _nm
    _kz = portlib._close_brace(body, body.index('{', _km.end()))
    _seg, _h = portlib.counters64(body[_km.start():_kz + 1], [_n])
    assert not re.search(r'\batomicAdd\(\s*&?\s*%s\b' % _n, _seg), (
        '%s: a 64-bit add on %s survived the conversion' % (_nm, _n))
    assert _h[_n] == 2, ('%s: expected the declaration and one add on %s, converted %d'
                         % (_nm, _n, _h[_n]))
    body = body[:_km.start()] + _seg + body[_kz + 1:]
    _n64 += _h[_n]
print('  64-bit atomic counters as uint32 pairs: %s (%d sites)'
      % (' '.join('%s.%s' % c for c in _C64), _n64))

# MSL has no lambdas: k_cofac_ecm's `finish` is a void [&] lambda, inlined at
# each call. Pinned, so a new lambda upstream is reported here.
body, _lam = portlib.inline_lambdas(body)
assert set(_lam) == {'finish'}, _lam
print('  inlined void lambdas at their calls: %s' % _lam)
body, _ws = portlib.width_shuffles(body)
print('  width-limited shuffles rewritten: %s' % _ws)
body = portlib.qualify_locals(body)
body, _rr = portlib.rename_msl_reserved(body)
if _rr: print('  renamed MSL-reserved identifiers: %s' % _rr)
body, _il = portlib.inline_degree_lambdas(body)
assert not _il, _il
body, _idh = portlib.thread_ids_to_helpers(body)
if _idh: print('  launch ids passed to %d helpers: %s' % (len(_idh), ' '.join(_idh)))
_masked = ''.join(c if k else ' ' for c, k in zip(body, portlib._code_mask(body)))
assert not re.search(r'\bdouble\b', _masked), 'a `double` survives in cofac device code'
# (the helper region's host functions use goto too; they are gone by here)
assert not re.search(r'\bgoto\b|^[ \t]*(?!default\b)\w+:[ \t]*$', _masked, re.M), 'MSL rejects goto and labels'

body = portlib.mask_decl(OPT_INDICES) + CONSTS + body
_already = ''.join(open(os.path.join('bench/metal', h)).read() for h in
                   ('cuda_msl_compat.h', 'softfp64.h', 'bigint_msl.h', 'cofac_arith_msl.h',
                    'td_msl.h', 'cofac.metal'))
# `body` is in `already` too: the helper region carries its own #defines
# (CF_BATCH, the ECM geometry), and lifting a second copy of each is noise.
_lifted, _names = portlib.lift_used_defines(body, ['bench/cofac.cuh', 'bench/bench.h'],
                                            _already + body)
_hdfn, _hdnames = portlib.lift_used_hd_functions(body, 'bench/bench.h')
print('  lifted %d constants and %d host/device functions: %s'
      % (len(_names), len(_hdnames), ' '.join(_names + _hdnames)))
body = ('/* ---- constants from cofac.cuh / bench.h, lifted by name'
        ' (portlib.lift_used_defines) ---- */\n' + _lifted + '\n' + _hdfn + body)

# metal/cofac.metal must not carry a hand copy of any cofactoriser constant: a
# copy there wins the #ifndef and silently restores whatever value it was typed
# with. (It did once: `#define CF_ECM_D 30u` survived upstream's move to 210.)
# Any name cofac.metal #defines (comments stripped, `#  define` too) that
# cofac.cuh or bench.h also defines is a hand copy, whatever its prefix --
# COFAC_THREADS_MAX sizes and strides the baby table (third review).
_upstream = set()
for _f in ('bench/cofac.cuh', 'bench/bench.h'):
    _upstream |= set(re.findall(r'^[ \t]*#[ \t]*define[ \t]+(\w+)',
                                portlib._strip_comments(open(_f).read()), re.M))
# Every HAND-WRITTEN file cofac.metal includes ahead of the body, not only
# cofac.metal itself: a copy in cuda_msl_compat.h wins the #ifndef just the
# same (fourth review). The generated headers (bigint_msl.h, td_msl.h,
# cofac_arith_msl.h) carry LIFTED copies by design, #ifndef-wrapped and taken
# from the source by name, so they are not hand copies.
for _hw in ('cuda_msl_compat.h', 'softfp64.h', 'cofac.metal'):
    _mine = re.findall(r'^[ \t]*#[ \t]*define[ \t]+(\w+)',
                       portlib._strip_comments(open('bench/metal/' + _hw).read()), re.M)
    _copies = sorted(set(_mine) & _upstream)
    assert not _copies, ('bench/metal/%s hand-copies %s, defined upstream; it is lifted'
                         ' here' % (_hw, ', '.join(_copies)))

# No CUDA-only conditional may survive into MSL, in any spelling: the compiler
# would silently take its non-CUDA branch (third review).
# Checked on the FINAL body, after the bench.h functions are lifted in (a
# guard inside one of those was missed when this ran on the pre-lift text),
# and in every spelling the CUDA toolkit defines (fourth review).
_cu = re.search(r'\b(__CUDACC\w*|__CUDA_ARCH\w*|__NVCC__|CUDART_VERSION|CUDA_VERSION'
                r'|__CUDA_RUNTIME_H__|__HIPCC__|__HIP_DEVICE_COMPILE__)\b',
                ''.join(c if k else ' ' for c, k in zip(body, portlib._code_mask(body))))
assert not _cu, ('a CUDA-only conditional (%s) survives in cofac device code; MSL would'
                 ' silently take its non-CUDA branch' % _cu.group(1))
open(OUT, 'w').write(body + '\n')
print('wrote %s (%d lines, %d heads qualified)' % (OUT, body.count('\n'), nq))
