#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Porting aid, NOT part of the build. Emits metal/td_host.h: the bounds td.cuh
# keeps INSIDE its own `#if defined(__CUDACC__)` guard, which a host
# translation unit therefore never sees.
#
# This is the host counterpart of td_msl.h and it exists to kill the last
# hand-copied constants in the port. Lifted BY NAME from td.cuh, so the values
# track the original instead of drifting.
#
# The cleaner fix is a CUDA-side change -- move these defines above the guard,
# where they belong, since they are not device-only in any meaningful sense.
# That needs a drift-ledger row, so it is deliberately not done here.
import re

SRC = 'bench/td.cuh'
OUT = 'bench/metal/td_host.h'
NAMES = ('TD_GROUP_W', 'TD_GROUP_X', 'TD_SCAN_BLK', 'TD_TILE', 'TD_MAXHIT',
         'TD_FMAX', 'TDF_NORM_OVERFLOW', 'TDF_LIST_TRUNCATED',
         # the unified tree: the host builds the small-prime hit table
         'TD_SMHIT_K')
# HOST FUNCTIONS that also sit inside the guard. The unified tree's host
# (td_pre_build, bench_kernels.cu) calls td_inv_odd32 to precompute the
# fast-path inverse, and under nvcc it simply sees the guarded definition.
# Lifted verbatim by name, with an assert that the body is plain C -- a lifted
# function that touched a device construct would be a host compile error at
# best and a silently different computation at worst.
FUNCS = ('td_inv_odd32',)

src = open(SRC).read()
HOSTSRC = 'bench/bench_kernels.cu'   # what gen_bench_host.py makes bench_host.cpp from
picked = []
for nm in NAMES:
    m = re.search(r'^#define\s+' + nm + r'\b[^\n]*$', src, re.M)
    if not m:
        raise SystemExit('td.cuh no longer defines ' + nm)
    # Guarded, not bare -- see gen_msl_headers.py: an unguarded lifted define
    # overrides a -D of the same name and desyncs host from device.
    picked.append('#ifndef %s\n%s\n#endif' % (nm, m.group(0)))

for fn in FUNCS:
    m = re.search(r'^static inline [\w ]+?\b' + fn + r'\s*\(', src, re.M)
    if not m:
        raise SystemExit('td.cuh no longer defines ' + fn)
    a = src.index('{', m.end()); d = 0; b = a
    while b < len(src):
        if src[b] == '{': d += 1
        elif src[b] == '}':
            d -= 1
            if d == 0: break
        b += 1
    body = src[m.start():b + 1]
    assert not re.search(r'__\w+__|threadIdx|blockIdx|__shfl|__ballot', body), \
        fn + ' is no longer plain host C'
    # Lifted because td.cuh keeps it inside its __CUDACC__ guard, where a host
    # TU cannot see it. If upstream moves it out, td.cuh would define it for
    # the host too and this copy becomes a redefinition: say so here.
    g = src.rfind('#if defined(__CUDACC__)', 0, m.start())
    assert g >= 0 and '#endif  /* __CUDACC__ */' not in src[g:m.start()], \
        fn + ' is no longer inside td.cuh\'s __CUDACC__ guard: drop it from FUNCS'
    # And a lift nobody calls is dead config: the host source the host
    # generator works from must still use it.
    assert re.search(r'\b' + fn + r'\s*\(', open(HOSTSRC).read()), \
        fn + ' is no longer called by ' + HOSTSRC + ': drop it from FUNCS'
    picked.append(body)

open(OUT, 'w').write(
'''/* SPDX-License-Identifier: LGPL-2.1-or-later
 *
 * Bounds that td.cuh keeps inside its own `#if defined(__CUDACC__)` guard, so
 * a host translation unit never sees them. Generated from td.cuh by
 * metal/gen_td_host.py -- lifted by name, so they track the original rather
 * than drifting as hand copies. The MSL side gets the same values through
 * td_msl.h.
 *
 * The cleaner fix is a CUDA-side change: move these above the guard, since
 * nothing about them is device-only. That needs a drift-ledger row and is
 * deliberately not done here.
 */
#ifndef CUDA_SIEVE_TD_HOST_H
#define CUDA_SIEVE_TD_HOST_H

''' + '\n'.join(picked) + '''

#endif  /* CUDA_SIEVE_TD_HOST_H */
''')
print('wrote %s (%d defines and %d functions lifted from td.cuh)'
      % (OUT, len(picked) - len(FUNCS), len(FUNCS)))
