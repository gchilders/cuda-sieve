#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Porting aid, NOT part of the build. Produces bench_host.cpp from
# bench_kernels.cu's HOST half -- the TU that, in the CUDA build, also pulls in
# td.cuh, cofac.cuh and pipeline.cuh. Same shape here, with the ported
# versions.
import re, sys
sys.path.insert(0, 'bench/metal')
from portlib import (rewrite_host, apply_renames, strip_device_code, retune_apply_threads,
                     kernel_param_defaults, kernel_param_types, pad_launch_defaults, KERNEL_SRCS, _code_mask)

SRC = 'bench/bench_kernels.cu'
OUT = 'bench/metal/bench_host.cpp'

# ---- the host half, by RULE ----------------------------------------------
# This used to cut hand-listed spans (from `template <bool SLABBED>` to
# k_fill_l2, from bgcd to k_intersect_compact, ...) and then RESCUE host
# functions that sat inside them by name -- build_slices_b, then ss_tiers, and
# the unified tree adds ss_folds, ss_tabled, ss_group, ss_order_before,
# ss_fold_count, ss_tab_count, k_apply_smem and the __host__ __device__ helpers
# host code calls. Listing by hand misses the next one. portlib's
# strip_device_code removes exactly the __global__ / __device__ definitions
# and keeps everything else where it was.
# Self-check, before trusting it with the real file: three heads the real
# file does not have today and could tomorrow, each of which an earlier
# version got silently wrong (a dropped continuation turned a multi-line
# #define into an empty macro; a '#' line inside a comment came back as a
# live directive; an unbalanced #if around __launch_bounds__).
def _strip_selftest():
    _ml = ('int a;\n#define SS_CK(x) \\\n    do { if (x) return -1; } while (0)\n'
           '__device__ int f(int v) { return v; }\nint g() { SS_CK(h()); return 0; }\n')
    r, rem, _ = strip_device_code(_ml)
    assert rem == ['f'] and '#define SS_CK(x) \\\n    do { if (x) return -1; } while (0)\n' in r, \
        'strip_device_code lost a multi-line #define in a removed head:\n' + r
    _cm = ('int a;\n/* old:\n#define BAR 3\n*/\n__device__ int f(int v) { return v; }\n'
           'int g() { return 0; }\n')
    r, rem, _ = strip_device_code(_cm)
    assert rem == ['f'] and '#define BAR' not in r, \
        'strip_device_code resurrected a commented-out directive:\n' + r
    _lb = ('int a;\n#if X\n__launch_bounds__(256, 2)\n#endif\n__global__ void k(int v) { }\n'
           'int g() { return 0; }\n')
    r, rem, _ = strip_device_code(_lb)
    assert rem == ['k'] and r.count('#if X\n') == 1 and r.count('#endif\n') == 1, \
        'strip_device_code unbalanced an #if in a removed head:\n' + r
    # The ';' branch (a declaration, no placeholder): a continued #define
    # above it is kept whole and does not lend the removal its name ...
    _sd = ('int a;\n#define M(x) \\\n    g(x)\n__device__ int f(int);\n'
           'int h() { return M(1); }\n')
    r, rem, _ = strip_device_code(_sd)
    assert rem == ['f'] and '#define M(x) \\\n    g(x)\n' in r and '\nint h()' in r, \
        'strip_device_code mishandled a declaration after a multi-line #define:\n' + r
    # ... and a block comment opened on a kept directive line is kept whole,
    # or the host code after it becomes comment text.
    _sb = ('int a;\n#endif /* closes X\n   still the comment */\n'
           '__device__ __constant__ int tab[4];\nint g() { return 0; }\n')
    r, rem, _ = strip_device_code(_sb)
    assert rem == ['tab'] and 'still the comment */\n' in r and \
        portlib_code_mask(r)[r.index('int g()')], \
        'strip_device_code cut a comment opened on a kept directive:\n' + r
from portlib import _code_mask as portlib_code_mask
_strip_selftest()

src, _removed, _hd = strip_device_code(open(SRC).read())
_kern = set(__import__('portlib').kernel_template_params([SRC]))
assert _kern <= set(_removed), 'kernels left in the host half: %s' % sorted(_kern - set(_removed))
print('  host half: %d device definitions removed, %d __host__ __device__ kept (%s)'
      % (len(_removed), len(_hd), ', '.join(_hd)))

# L1_CAP / L2_CAP stay in the host half as CUDA wrote them (64), while the
# DEVICE build retunes them to 61 for Apple's 32 KB threadgroup ceiling
# (gen_bench_kernels.py). Harmless only while no host code reads them -- the
# host sizes two-level fill by L1_NBUF/L2_NBUF -- so that is asserted: a host
# read of a cap would size something for a kernel that is not the one built.
_cm0 = _code_mask(src)
for _cap in ('L1_CAP', 'L2_CAP', 'L1_FLUSH'):
    _uses = [m.start() for m in re.finditer(r'\b%s\b' % _cap, src) if _cm0[m.start()]
             and not re.match(r'[ \t]*#[ \t]*define', src[src.rfind('\n', 0, m.start()) + 1:])]
    assert not _uses, ('host code reads %s, which the device build retunes: line %d'
                       % (_cap, src.count('\n', 0, _uses[0]) + 1))

# Launches and kernel values, the same rewrite the device generators run to
# decide which instances to build (portlib.rewrite_host). This covers what
# used to be special cases: LAUNCH_APPLY's macro-parameter kernel (now
# mtlKernelName over the macro arguments, expanded per call site by the
# device side's instantiation_closure), its cudaFuncSetAttribute, and
# run_device_cases' launch through a parameter.
src, nl, nv = rewrite_host(src)
print('  %d launches and %d kernel values rewritten' % (nl, nv))
src, n_athr = retune_apply_threads(src, SRC)
print('  apply threads default 512 -> 192 at all %d sites' % n_athr)

src = apply_renames(src)

# the CUDA TU's own includes become the ported ones
for _o, _n in [('#include <cuda_runtime.h>', '#include "metal/metal_rt.h"\n#include "metal/td_host.h"'),
               ('#include "cofac.cuh"', '#include "cofac_host.inc"'),
               ('#include "pipeline.cuh"', '#include "pipeline_host.inc"')]:
    assert src.count(_o) == 1, 'include shape changed: ' + _o
    src = src.replace(_o, _n, 1)

# error-check helper, renamed with everything else
src = src.replace('static int cuda_check_impl', 'static int mtl_check_impl')
src = src.replace('cuda_check_impl(', 'mtl_check_impl(')

# cuda_optin_smem_limit is ported AS UPSTREAM WROTE IT: after the renames it
# asks mtlDeviceGetAttribute for mtlDevAttrMaxSharedMemoryPerBlockOptin, which
# metal_rt answers with maxThreadgroupMemoryLength (32 KB on Apple silicon;
# there is no separate opt-in tier). This used to swap the whole body out with
# an unasserted re.sub. Only its device message is reworded.
_om = '"CUDA device %d reported an invalid opt-in shared-memory limit"'
assert src.count(_om) == 1, 'opt-in limit message shape changed'
src = src.replace(_om, '"Metal device %d reported an invalid threadgroup-memory limit"', 1)

# (Launch-shape #defines used to be LIFTED back in by name, because the hand
# spans removed them with the kernels around them. strip_device_code keeps
# every file-scope directive where it was, so there is nothing to lift.)

# (cudaDeviceGetAttribute(..., cudaDevAttrMaxGridDimX, ...) needs nothing:
# metal_rt implements that attribute, and refuses one it was never taught.)


# ---- run_device_cases: a kernel passed as a FUNCTION POINTER -------------
# upstream 2a3dfb0 factored the two --verify device gates onto a template that
# takes the kernel as `void (*kern)(const Case *, uint32_t, uint32_t *)`.
# Metal reaches a kernel by NAME, not by address -- there is no device
# function pointer to take -- so the parameter becomes the name and the two
# callers pass a string. The kernels themselves go to the metallib
# (gen_bench_kernels.py carries both case structs and both kernels).
_rdc_old = """static int run_device_cases(void (*kern)(const Case *, uint32_t, uint32_t *),
                            const Case *h, uint32_t n, uint32_t blocks,
                            uint32_t *first_bad)"""
_rdc_new = """static int run_device_cases(const char *kern,
                            const Case *h, uint32_t n, uint32_t blocks,
                            uint32_t *first_bad)"""
assert src.count(_rdc_old) == 1, 'run_device_cases signature shape changed'
src = src.replace(_rdc_old, _rdc_new, 1)
# The launch through `kern` and the two callers' kernel arguments are
# rewritten by rewrite_host (a launch through a parameter, and kernels used as
# values); asserted here so a change of shape fails rather than compiles.
assert src.count('MTL_LAUNCH_NAMED(kern, blocks, 256, 0, 0, d, n, d_bad)') == 1, \
    'run_device_cases launch shape changed'
for _k in ('k_verify_td_mod_cases', 'k_verify_ss_first_cases'):
    assert src.count('run_device_cases("%s",' % _k) == 1, 'run_device_cases call site for %s' % _k
print('  run_device_cases takes a kernel NAME (2 call sites)')


# The NAME is kept as upstream's too: pipeline.cuh calls cuda_optin_smem_limit
# from another generated file, and renaming it here once broke that link. It is
# lowercase-underscore, so the cuda[A-Z] checks do not (and need not) see it.
assert src.count('cuda_optin_smem_limit') == 2, 'cuda_optin_smem_limit definition/use count changed'

# The harness's apply threadgroup length is upstream's k_apply_smem, the same
# single definition the pipeline uses -- nothing to rewrite.
assert 'k_apply_smem(log_region, CB,' in src, 'harness apply smem no longer via k_apply_smem'

# The harness's own error macro prints "CUDA <expr>: <error>". Benchmark-only,
# but it is the same class and costs one line.
_eh_old = '"CUDA %s: %s at %s:%d\\n"'
_eh_new = '"Metal %s: %s at %s:%d\\n"'
assert _eh_old in src, 'harness error message shape changed'
src = src.replace(_eh_old, _eh_new, 1)
print('  harness error message names Metal')


# ---- defaulted kernel arguments become explicit ones ----------------------
# See portlib.pad_launch_defaults: Metal has no default argument: every
# parameter a kernel declares must be bound at dispatch, so each omitted
# trailing argument is filled in here from the KERNEL'S own default rather
# than retyped per call site. The assert inside also checks that no launch
# passes more arguments than the kernel declares -- which is how a kernel
# gaining a parameter in the middle would be caught.
_sigs = kernel_param_defaults(KERNEL_SRCS)
src, _npad, _bad = pad_launch_defaults(src, _sigs, allow_unresolved=('kern',), types=kernel_param_types(KERNEL_SRCS))
assert not _bad, 'launch through a name this cannot resolve: %s' % ', '.join(sorted(_bad))
print('  %d launch(es) had defaulted arguments filled in' % _npad)

_cm = _code_mask(src)
left = sorted(set(m.group(0) for m in re.finditer(r'\bcuda[A-Z]\w*', src) if _cm[m.start()]))
assert not left, 'UNRENAMED cuda* in code: ' + ' '.join(left)

open(OUT, 'w').write(src)
print('wrote %s (%d lines, %d launches rewritten)' % (OUT, src.count('\n'), nl))
