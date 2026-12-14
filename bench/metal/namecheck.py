#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# namecheck: every kernel name the HOST can ask for exists in the BUILT
# metallib.
#
# Why a gate. The device generators decide which template instances to build
# from the RAW CUDA host sources (portlib.instantiation_closure over
# pipeline.cuh, bench_main.cu, ...). The host side is generated from the same
# sources by the same rewrite, so the two agree by construction -- until a
# host generator makes a Metal-only edit that asks for a kernel the raw
# sources never did (a hand-spelled name, a retuned template argument, a new
# launch). Nothing then fails at build time: metal_rt fails CLOSED by name,
# but only when that path first runs, and the paths most likely to carry such
# a name are the off-default ones no gate runs. Hand-spelled names in
# phase5_test.cpp went stale exactly this way when k_apply gained a template
# parameter.
#
# So this reads the GENERATED host sources (what is actually compiled into
# bench), computes every name they can request -- templated ones through the
# same closure the device side uses, literal ones directly -- and checks each
# against the library's own function list, i.e. against the artifact rather
# than against another computation from the same inputs.
#
# Usage: namecheck.py PSOCHECK_LIST_FILE HOST_SOURCE...
#   PSOCHECK_LIST_FILE is `psocheck LIB --list` output (the library's names).
# Exit 1 on any requested name the library lacks, or if no names are found.
import os, re, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import portlib

def main(argv):
    if len(argv) < 3:
        print('usage: namecheck.py PSOCHECK_LIST HOST_SOURCE...', file=sys.stderr)
        return 2
    have = set()
    for ln in open(argv[1]):
        m = re.match(r'\s*(?:ok|FAIL)\s+(k_\w+)\s', ln)
        if m: have.add(m.group(1))
    if not have:
        print('namecheck: FAIL -- the library list is empty; wrong path?')
        return 1

    texts = [open(f).read() for f in argv[2:]]     # before the chdir: caller's paths
    os.chdir(os.path.dirname(os.path.dirname(_HERE)))   # repo root: portlib's paths
    tparams = portlib.kernel_template_params(portlib.KERNEL_SRCS)
    macros = portlib.lift_macros(['bench/bench.h', 'bench/pipeline.cuh'],
                                 ['PIPE_CELLBITS', 'NORM_CONST', 'NORM_HORNER', 'NORM_INTERP'])
    lr = portlib.lift_macros(['bench/bench.h'], ['CF_LMIN', 'CF_LMAX'])
    lv = [str(v) for v in range(int(lr['CF_LMIN']), int(lr['CF_LMAX']) + 1)]

    want = {}        # name -> first file that asks for it
    # templated: the device side's own closure, over the GENERATED text
    closure = portlib.instantiation_closure(texts, tparams, macros,
                                            {'SLABBED': ['false', 'true'], 'L': lv})
    for base, tups in closure.items():
        for t in tups:
            want.setdefault('_'.join([base] + list(t)), 'closure')
    # literal names, in CODE only
    lit = re.compile(r'\b(?:MTL_LAUNCH_NAMED|mtl_launch_begin|mtl_launch|'
                     r'mtlFuncSetMaxThreadgroupMemory|mtlKernelName)\s*\(\s*"(k_\w+)"\s*[,)]')
    ident = re.compile(r'\bMTL_LAUNCH\s*\(\s*(k_\w+)\s*,')
    # Every string literal in CODE that is exactly a kernel-like name. The
    # call-shaped `lit` pattern above only knows the shim's own entry points,
    # and a name handed through a helper -- bench_host.cpp's
    # run_device_cases("k_verify_td_mod_cases", ...) -- is invisible to it. A
    # literal that is a templated BASE is the closure's job (below); any other
    # must name a function the library has, whatever call it is passed to.
    anylit = re.compile(r'"(k_[A-Za-z0-9_]+)"')
    strict = portlib.KNAME_CALL          # the closure's own pattern
    loose = re.compile(r'\bmtlKernelName\s*\(\s*"(k_\w+)"')
    paste_def = re.compile(r'#[ \t]*define[ \t]+(\w+)\(([^)]*)\)((?:[^\n]*\\\n)*[^\n]*)')
    pasted_templates = set()
    for f, t in zip(argv[2:], texts):
        cm = portlib._code_mask(t)
        for m in ident.finditer(t):
            if cm[m.start()]: want.setdefault(m.group(1), f)
        for m in lit.finditer(t):
            if not cm[m.start()]: continue
            nm = m.group(1)
            # mtlKernelName("base", {...}) for a TEMPLATED base is the closure's job
            if m.group(0).startswith('mtlKernelName') and tparams.get(nm): continue
            want.setdefault(nm, f)
        # The closure matches ONE spelling of mtlKernelName (the one
        # portlib.kname_expr emits). A site spelled any other way is skipped
        # by it silently, and its instance goes unchecked while every other
        # request keeps the gate green. So every templated request in code,
        # found by a deliberately loose pattern, must ALSO be one the
        # closure's own pattern matches at the same place -- per SITE, since
        # a per-base test passes whenever some other site names that base.
        for m in loose.finditer(t):
            if (cm[m.start()] and tparams.get(m.group(1)) and
                    not strict.match(t, m.start())):
                print('namecheck: FAIL -- %s:%d requests templated %s in a form the'
                      ' closure does not read: its call pattern has drifted'
                      % (f, t.count('\n', 0, m.start()) + 1, m.group(1)))
                return 1

        # Where the closure's own pattern puts a templated base literal: the
        # opening quote of each strict mtlKernelName("base", {...}) match.
        closure_quotes = set(m.start(1) - 1 for m in strict.finditer(t) if cm[m.start()])
        for m in anylit.finditer(t):
            # _code_mask marks a string's own characters as non-code, in code
            # and in a comment alike; what tells them apart is the character
            # BEFORE the opening quote, which is code only for a literal in
            # code. (Not the one after the closing quote: a // comment's mask
            # stops short of its newline, so a quoted name ending a comment
            # read as code.)
            if not (m.start() > 0 and cm[m.start() - 1]):
                continue
            nm = m.group(1)
            if not tparams.get(nm):
                want.setdefault(nm, f)
            elif m.start() not in closure_quotes:
                # A templated base anywhere but where the closure reads it --
                # through a variable, a ternary, a helper -- has instances the
                # closure never computes, so none of them would be checked.
                print('namecheck: FAIL -- %s:%d names templated base %s outside a'
                      ' mtlKernelName("%s", {...}) call the closure reads; its'
                      ' instances would go unchecked'
                      % (f, t.count('\n', 0, m.start()) + 1, nm, nm))
                return 1
        # Token-pasted names: fbgen's LAUNCH_FIXED(CAP, MONTBIT) builds
        # MTL_LAUNCH(k_alg_roots_fixed_##CAP##_##MONTBIT##_0, ...), which the
        # `ident` pattern above stops reading at the first '#'. Expand each
        # such macro at each of its call sites.
        for dm in paste_def.finditer(t):
            mname, params, body = dm.group(1), dm.group(2), dm.group(3)
            lm = re.search(r'\bMTL_LAUNCH\s*\(\s*(k_[\w#]*##[\w#]*)\s*,', body)
            if not lm: continue
            pnames = [x.strip() for x in params.split(',')]
            tmpl = lm.group(1)
            ncall = 0
            for cm2 in re.finditer(r'\b%s\s*\(([^()]*)\)' % re.escape(mname), t):
                if cm2.start() >= dm.start() and cm2.start() < dm.end(): continue
                if not cm[cm2.start()]: continue
                args = [x.strip() for x in cm2.group(1).split(',')]
                assert len(args) == len(pnames), (mname, args)
                nm = tmpl
                for pn, av in zip(pnames, args):
                    nm = re.sub(r'(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])' % re.escape(pn), av, nm)
                nm = nm.replace('##', '')
                want.setdefault(nm, f)
                ncall += 1
            pasted_templates.add((f, lm.start(1) + dm.start(3)))
            if not ncall:
                print('namecheck: FAIL -- %s: macro %s pastes a kernel name and is'
                      ' never invoked in a form this gate reads' % (f, mname))
                return 1
        # And fail closed on any MTL_LAUNCH whose kernel argument is neither a
        # plain name nor one of the pasted templates just expanded.
        for m in re.finditer(r'\bMTL_LAUNCH\s*\(\s*([^,()]*?)\s*,', t):
            if not cm[m.start()] or ident.match(t, m.start()): continue
            if (f, m.start(1)) in pasted_templates: continue
            if t[max(0, t.rfind('\n', 0, m.start())):m.start()].lstrip().startswith('#define MTL_LAUNCH'):
                continue
            print('namecheck: FAIL -- %s:%d MTL_LAUNCH(%s, ...) names its kernel in a'
                  ' form this gate cannot read' % (f, t.count('\n', 0, m.start()) + 1, m.group(1)))
            return 1
    if not want:
        print('namecheck: FAIL -- no kernel requests found in the host sources')
        return 1
    missing = sorted(n for n in want if n not in have)
    for n in missing:
        print('namecheck: FAIL  %-40s requested by %s, not in the library' % (n, want[n]))
    print('namecheck: %d names requested, %d in the library, %d missing'
          % (len(want), len(have), len(missing)))
    print('namecheck: %s' % ('FAIL' if missing else 'PASS'))
    return 1 if missing else 0

if __name__ == '__main__':
    sys.exit(main(sys.argv))
