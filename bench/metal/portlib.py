#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Shared by the host-side porting aids (gen_pipeline_host.py,
# gen_bench_host.py). NOT part of the build.
#
# One copy of the launch rewriter and the cuda* -> mtl* table, because two
# copies of a transformation this fiddly would drift -- and a drifting
# transformation produces a file that compiles and computes something else.
import re

def kernel_template_params(paths):
    """name -> list of (param_decl, default_or_None) for TEMPLATED kernels,
    or None for a non-templated one, for every __global__ in paths.

    Anchored on the FUNCTION NAME and read backwards to the previous statement,
    not matched forwards from `template`: main puts `#if/#else/#endif` between
    the template head and the name to choose between two __launch_bounds__
    (k_fill_s0_dyn), and places __launch_bounds__ after __global__ elsewhere.
    A forward pattern silently skipped such a kernel, which then could not be
    named at all.

    A typename parameter is REFUSED rather than rendered: mtlKernelName builds
    names from (long) values, and a type has none."""
    out = {}
    for path in paths:
        t = _strip_comments(open(path).read())
        for m in re.finditer(r'\bvoid\s+(\w+)\s*\(', t):
            name = m.group(1)
            lo = max(t.rfind(';', 0, m.start()), t.rfind('}', 0, m.start())) + 1
            head = t[lo:m.start()]
            if '__global__' not in head:
                continue
            tm = re.search(r'\btemplate\s*<', head)
            if not tm:
                out[name] = None; continue
            lt = lo + tm.end() - 1
            ps = []
            for d in _split_args(t[lt + 1:_close_of(t, lt)]):
                d = d.strip()
                assert not re.match(r'(typename|class)\b', d), (
                    'kernel %s has a type template parameter (%s); mtlKernelName'
                    ' cannot name it' % (name, d))
                ps.append((d.split('=', 1)[0].strip(),
                           d.split('=', 1)[1].strip() if '=' in d else None))
            prev = out.get(name, 'absent')
            assert prev == 'absent' or prev == ps, (
                'kernel %s declared twice with different template parameters' % name)
            out[name] = ps
    return out


def kname_expr(base, targs, tparams):
    """The run-time name of `base<targs>`: mtlKernelName with EVERY argument,
    omitted trailing ones filled from the kernel's own defaults, so one
    instantiation has one name however a call site spells it."""
    ps = tparams[base]
    if ps is None:
        assert not targs, '%s is not templated but was given <%s>' % (base, targs)
        return '"%s"' % base
    a = [x.strip() for x in targs]
    assert len(a) <= len(ps), '%s<%s>: more arguments than parameters' % (base, targs)
    for k in range(len(a), len(ps)):
        assert ps[k][1] is not None, ('%s<%s>: parameter %d (%s) has no default'
                                      % (base, ', '.join(a), k, ps[k][0]))
        a.append(ps[k][1])
    return 'mtlKernelName("%s", {%s})' % (base, ', '.join('(long)(%s)' % x for x in a))


def inst_suffix(base, inst, tparams):
    """The DEVICE-side spelling of one instantiation: the [[host_name]] suffix
    a kernel generator gives `base<inst>`. It must equal what mtlKernelName
    builds on the host at run time, so it follows the same two rules --
    omitted trailing arguments are filled from the kernel's own defaults, and
    every value is the decimal of (long)(value). One function for every device
    generator, because two spellings of one name is a missing kernel at run
    time (fail-closed, but only once something launches it)."""
    ps = tparams[base]
    assert ps is not None, '%s is not templated' % base
    a = [x.strip() for x in inst]
    assert len(a) <= len(ps), '%s<%s>: more arguments than parameters' % (base, ', '.join(a))
    for k in range(len(a), len(ps)):
        assert ps[k][1] is not None, ('%s<%s>: parameter %d (%s) has no default'
                                      % (base, ', '.join(a), k, ps[k][0]))
        a.append(ps[k][1])
    out = []
    for v in a:
        if v == 'true': out.append('1')
        elif v == 'false': out.append('0')
        else:
            assert re.fullmatch(r'-?\d+[uUlL]*', v), (
                '%s<%s>: %r is not a literal, so its run-time name cannot be'
                ' known here; write the number in the K table' % (base, ', '.join(a), v))
            out.append(str(int(re.sub(r'[uUlL]+$', '', v))))
    return '_'.join(out), a


def lift_macros(paths, names):
    """{NAME: literal} for each object-like #define NAME <integer> in paths.
    Lifted by name, never retyped; a name not found is an error."""
    out = {}
    for path in paths:
        for m in re.finditer(r'^\s*#\s*define\s+(\w+)\s+(-?\d+)[uUlL]*\b', open(path).read(), re.M):
            if m.group(1) in names: out[m.group(1)] = m.group(2)
    missing = sorted(set(names) - set(out))
    assert not missing, 'macros not found as integer #defines: %s' % ', '.join(missing)
    return out


# The ONE spelling of a templated kernel-name request the closure reads (what
# kname_expr emits). namecheck.py checks every request in code against this
# same object, so a site spelled any other way fails there instead of being
# skipped here.
KNAME_CALL = re.compile(r'mtlKernelName\("(\w+)", \{([^{}]*)\}\)')

def instantiation_closure(host_texts, tparams, macros, enclosing):
    """{kernel: set of full-arity literal tuples} the host code can REQUEST,
    read from the mtlKernelName(...) calls left by rewrite_launches and
    kernels_as_values. Each argument is resolved to a literal: true/false and
    integers as themselves, `macros` by value, and identifiers in `enclosing`
    (an enclosing template's parameter, e.g. SLABBED) expanded over every value
    listed for it. A function-like macro whose body names a kernel is expanded
    at each of its call sites. ANY other identifier is an error: an argument
    whose value is not known here is an instantiation the device side would
    not build, which is a missing kernel the first time that path runs -- and
    off-default paths are exactly the ones nothing runs."""
    import itertools
    want = {}
    call = KNAME_CALL
    def resolve(tok):
        tok = tok.strip()
        tok = re.sub(r'^\(long\)\((.*)\)$', r'\1', tok).strip()
        if tok == 'true': return ['1']
        if tok == 'false': return ['0']
        if re.fullmatch(r'-?\d+[uUlL]*', tok): return [str(int(re.sub(r'[uUlL]+$', '', tok)))]
        if tok in macros: return resolve(macros[tok])
        if tok in enclosing: return [v for e in enclosing[tok] for v in resolve(e)]
        raise AssertionError('cannot resolve kernel template argument %r; add it to'
                             ' the macros lifted or to `enclosing`' % tok)
    def add(base, argtext):
        args = [a for a in _split_args(argtext, '([{', ')]}') if a.strip()]
        for combo in itertools.product(*[resolve(a) for a in args]):
            want.setdefault(base, set()).add(tuple(combo))
    for t in host_texts:
        # function-like macros carrying a kernel name: expand per call site
        fdefs = {}
        for m in re.finditer(r'^[ \t]*#[ \t]*define[ \t]+(\w+)\(([^)]*)\)((?:[^\n]*\\\n)*[^\n]*)', t, re.M):
            if 'mtlKernelName(' in m.group(3):
                fdefs[m.group(1)] = ([x.strip() for x in m.group(2).split(',')], m.group(3), m.span())
        spans = [v[2] for v in fdefs.values()]
        for name, (params, body, span) in fdefs.items():
            for inv in re.finditer(r'\b' + name + r'\s*\(', t):
                if any(a <= inv.start() < b for a, b in spans): continue
                a = inv.end() - 1; d = 0; b = a
                while b < len(t):
                    if t[b] == '(': d += 1
                    elif t[b] == ')':
                        d -= 1
                        if d == 0: break
                    b += 1
                actual = [x.strip() for x in _split_args(t[a + 1:b], '([{', ')]}')]
                assert len(actual) == len(params), 'macro %s called with %d args' % (name, len(actual))
                for m2 in call.finditer(body):
                    txt = m2.group(2)
                    for pn, av in zip(params, actual):
                        txt = re.sub(r'\b' + re.escape(pn) + r'\b', av, txt)
                    add(m2.group(1), txt)
        for m in call.finditer(t):
            if any(a <= m.start() < b for a, b in spans): continue
            add(m.group(1), m.group(2))
    for base, tups in want.items():
        n = len(tparams[base])
        assert all(len(x) == n for x in tups), '%s: an instantiation of the wrong arity' % base
    return want


def _code_mask(text):
    """True for each character that is CODE -- not in a comment, string or
    character literal. Every rewrite here must leave prose and printf text
    alone: "k_fill_s0_dyn %u" in a message is not a kernel reference."""
    mask = [True] * len(text); i = 0; n = len(text)
    while i < n:
        c = text[i]
        if text.startswith('/*', i):
            j = text.find('*/', i + 2); j = n if j < 0 else j + 2
            for k in range(i, j): mask[k] = False
            i = j; continue
        if text.startswith('//', i):
            j = text.find('\n', i); j = n if j < 0 else j
            for k in range(i, j): mask[k] = False
            i = j; continue
        if c in '"\'':
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == '\\' else 1
            for k in range(i, min(j + 1, n)): mask[k] = False
            i = j + 1; continue
        i += 1
    return mask


def _close_of(text, lt):
    """Index of the `>` matching the `<` at lt."""
    d = 0; j = lt
    while j < len(text):
        if text[j] == '<': d += 1
        elif text[j] == '>':
            d -= 1
            if d == 0: return j
        j += 1
    raise AssertionError('unbalanced template argument list at %d' % lt)


def kernels_as_values(text, tparams):
    """Every kernel template-id used as a VALUE -- a ternary arm, a helper's
    return, a cudaFuncSetAttribute or occupancy argument -- becomes its name.
    Launches must already have been rewritten (they no longer contain <<<).
    Returns (text, count)."""
    assert '<<<' not in ''.join(c for c, m in zip(text, _code_mask(text)) if m), \
        'kernels_as_values runs AFTER rewrite_launches'
    names = sorted(tparams, key=len, reverse=True)
    pat = re.compile(r'\b(' + '|'.join(re.escape(x) for x in names) + r')\b')
    mask = _code_mask(text); out = []; i = 0; n = 0
    for m in pat.finditer(text):
        if m.start() < i or not mask[m.start()]: continue
        base = m.group(1); j = m.end()
        while j < len(text) and text[j] in ' \t': j += 1
        # a declaration or definition of the kernel itself is not a value
        before = text[max(0, m.start() - 40):m.start()]
        if re.search(r'\bvoid\s*$', before): continue
        if tparams[base] is not None and j < len(text) and text[j] == '<':
            close = _close_of(text, j)
            targs = _split_args(text[j + 1:close])
            out.append(text[i:m.start()]); out.append(kname_expr(base, targs, tparams))
            i = close + 1; n += 1
        elif tparams[base] is None:
            out.append(text[i:m.start()]); out.append('"%s"' % base)
            i = m.end(); n += 1
    out.append(text[i:])
    return ''.join(out), n


def rewrite_launches(text, tparams):
    """Every `callee<<<cfg>>>(args)` in CODE becomes an MTL_LAUNCH form:
      a templated kernel  -> MTL_LAUNCH_NAMED(mtlKernelName(...), ...)
      a plain kernel      -> MTL_LAUNCH(k_name, ...)
      a POINTER VARIABLE  -> MTL_LAUNCH_NAMED(var, ...) -- the variable holds a
                             name once kernels_as_values has run.
    `<<<` in a comment or string is prose and is left alone. Returns
    (text, count)."""
    mask = _code_mask(text)
    out, i, n = [], 0, 0
    while True:
        j = text.find('<<<', i)
        if j < 0:
            out.append(text[i:]); break
        if not mask[j]:
            out.append(text[i:j + 3]); i = j + 3; continue
        k = j
        while k > i and text[k - 1].isspace(): k -= 1
        targs = None
        if text[k - 1] == '>':
            d = 0; lt = k - 1
            while lt >= 0:
                if text[lt] == '>': d += 1
                elif text[lt] == '<':
                    d -= 1
                    if d == 0: break
                lt -= 1
            targs = _split_args(text[lt + 1:k - 1]); k = lt
        e = k
        while e > 0 and (text[e - 1].isalnum() or text[e - 1] == '_'): e -= 1
        base = text[e:k]
        assert base, 'a launch with no callee at %d' % j
        # Scan to the closing >>>. The configuration can contain `->`
        # (S->apply_smem) and std::min<T>(...); at depth 0 a `>` closes
        # nothing and is an operator (`xmax >> log_region`).
        d = 0; m = j + 3
        while m < len(text):
            c = text[m]
            if c == '>' and text[m - 1] == '-':
                m += 1; continue
            if c in '<(': d += 1
            elif c in ')': d -= 1
            elif c == '>':
                if d == 0:
                    if text[m:m + 3] == '>>>': break
                else:
                    d -= 1
            m += 1
        assert text[m:m + 3] == '>>>', 'unterminated launch configuration at %d' % j
        parts = _split_args(text[j + 3:m])
        grid, block = parts[0].strip(), parts[1].strip()
        smem = parts[2].strip() if len(parts) > 2 else '0'
        stream = parts[3].strip() if len(parts) > 3 else '0'
        a = text.index('(', m); d = 0; b = a
        while b < len(text):
            if text[b] == '(': d += 1
            elif text[b] == ')':
                d -= 1
                if d == 0: break
            b += 1
        args = ' '.join(text[a + 1:b].replace('\\\n', ' ').replace('\\', ' ').split())
        # NULL is 0L in C++, not a pointer: it would bind as an INTEGER and hand
        # the kernel a non-nil address for an argument it tests with `if (p)`.
        args = re.sub(r'\bNULL\b', 'nullptr', args)
        out.append(text[i:e])
        if base in tparams:
            if tparams[base] is None:
                # NAMED with a string literal, not MTL_LAUNCH(k_x, ...):
                # kernels_as_values runs next and quotes every bare kernel
                # identifier in code, and MTL_LAUNCH stringifies its argument
                # (#kern), so `MTL_LAUNCH("k_x", ...)` asked metal_rt for a
                # kernel named "\"k_x\"" -- 41 launches across two generated
                # files, each failing closed only when its path first ran
                # (fourth review, 2026-12-13). A literal is masked from
                # kernels_as_values and is the name itself.
                assert targs is None, '%s is not templated' % base
                out.append('MTL_LAUNCH_NAMED("%s", %s, %s, %s, %s, %s)'
                           % (base, grid, block, smem, stream, args))
            else:
                out.append('MTL_LAUNCH_NAMED(%s, %s, %s, %s, %s, %s)'
                           % (kname_expr(base, targs or [], tparams),
                              grid, block, smem, stream, args))
        else:
            assert targs is None, ('%s<...> is launched but is not a kernel this'
                                   ' generator was told about' % base)
            out.append('MTL_LAUNCH_NAMED(%s, %s, %s, %s, %s, %s)'
                       % (base, grid, block, smem, stream, args))
        n += 1
        i = b + 1
    return ''.join(out), n


# The CUDA files that define __global__ kernels this port builds into the
# metallib. ONE list: the device generators derive which instances to build by
# rewriting host code with the template parameters read from these files, and
# the host generators must rewrite with the SAME parameters, or a host name and
# a device name for one instantiation could be spelled differently -- a
# missing kernel at run time, on whatever path first launches it.
KERNEL_SRCS = ['bench/bench_kernels.cu', 'bench/td.cuh', 'bench/pipeline.cuh',
               'bench/cofac.cuh']


def rewrite_host(text, tparams=None):
    """The host side of a launch rewrite, in the one order that is correct:
    launches first (rewrite_launches), then kernel template-ids used as values
    (kernels_as_values, which refuses to run while a `<<<` remains), with the
    template parameters of every kernel in KERNEL_SRCS. Returns
    (text, nlaunch, nvalue)."""
    tparams = tparams or kernel_template_params(KERNEL_SRCS)
    text, nl = rewrite_launches(text, tparams)
    text, nv = kernels_as_values(text, tparams)
    # MTL_LAUNCH stringifies its first argument, so a quoted one is a name with
    # quote marks in it: a missing kernel at run time. Code only.
    cm = _code_mask(text)
    bad = [m.start() for m in re.finditer(r'\bMTL_LAUNCH\s*\(\s*"', text) if cm[m.start()]]
    assert not bad, ('MTL_LAUNCH given a string literal at line %d; MTL_LAUNCH_NAMED takes a'
                     ' name, MTL_LAUNCH an identifier' % (text.count('\n', 0, bad[0]) + 1))
    return text, nl, nv


# ---- cofq_t fields that exist only in the Metal build ------------------------
# gen_cofac_host.py DECLARES these in cofq_t and gen_pipeline_host.py COPIES
# THEM BACK in cofa_wait. One list, because the two must agree: under
# --cof-async (the default) the flush runs on a copy, A->F = *Q, and cofa_wait
# copies back only the fields upstream names -- so every Metal-only steering
# field used to reset after every flush, the no-progress park could never
# latch, and the over-bound report's high-water dedupe never held. A field
# declared and not copied back is that bug again; both generators assert.
COFQ_METAL_FIELDS = [
    ('float',    'ms_launch_max', 'longest OVER-BOUND launch reported, ms'),
    ('float',    'ms_prev_m',     'measured launch before the last descent'),
    ('uint32_t', 'eff_prev_m',    'the SLICE that launch ran, in records'),
    ('int',      'width_prev_m',  '(side << 4) | limbs of that launch'),
    ('int',      'chunk_parked',  'descent proved unable to meet the bound'),
]


# ---- the HOST half of a CUDA translation unit, by rule ----------------------
def strip_device_code(text):
    """Remove the device half of a mixed CUDA file, by RULE rather than by
    hand-listed spans. At file scope:
      - a definition or declaration whose head says __global__, or __device__
        without __host__, is removed, body and all (and its template head);
      - a __host__ __device__ one is KEPT with those qualifiers removed
        (__forceinline__ -> inline): host code calls them (ss_tabled ->
        ss_tab_of), and spans listed by hand removed them, which is why host
        functions had to be "rescued by name" one at a time;
      - preprocessor lines inside a removed head are kept, so an #if-chosen
        __launch_bounds__ leaves an empty #if/#else/#endif, never an
        unbalanced one, and a #define between two kernels survives.
    Everything else -- host functions written between kernels, typedefs,
    case structs the host verifiers share -- stays where it was.
    Returns (text, removed_names, host_device_names). Asserts that no device
    construct remains in CODE afterwards."""
    # LF only: both continuation tests below look for backslash-NEWLINE, and a
    # CRLF file would truncate multi-line macros in silence.
    assert '\r' not in text, 'strip_device_code: CRLF input; convert to LF first'
    mask = _code_mask(text)
    out, i, n = [], 0, len(text)
    removed, hd = [], []
    stmt = 0                 # start of the current file-scope statement
    depth = 0
    j = 0
    def directive_lines(lo, hi):
        """The (start, end) spans of the preprocessor directives in
        text[lo:hi], each WITH its backslash continuation lines. Selected through the code mask, so a line inside a
        comment that merely starts with '#' (a commented-out #define) is not
        resurrected as a live directive, and a multi-line #define keeps its
        body: picking raw '#' lines used to drop the continuations, after
        which the placeholder comment became the macro's body and the macro
        expanded to nothing."""
        got, p = [], lo
        while p < hi:
            e = text.find('\n', p, hi)
            e = hi if e < 0 else e + 1
            q = p
            while q < e and text[q] in ' \t': q += 1
            if q < e and text[q] == '#' and mask[q]:
                d = e
                # Continue past a backslash-newline, and past a newline that
                # is inside a block comment opened on the directive line
                # (`#endif /* ... \n ... */`): cutting there left the comment
                # unterminated, and in the ';' branch, which emits no
                # placeholder, it swallowed the host code that followed.
                while d < hi and (text[d - 2:d] == '\\\n' or not mask[d - 1]):
                    nx = text.find('\n', d, hi)
                    d = hi if nx < 0 else nx + 1
                got.append((p, d)); p = d; continue
            p = e
        return got
    def directive_text(lo, hi):
        return ''.join(text[a:b] for a, b in directive_lines(lo, hi))
    def emit_removed(seg_before, head, placeholder, lo, hi):
        """What replaces a removed head: the text before it, the head's
        LEADING whitespace (the newline that ended the previous statement
        lives there -- dropping it put a kept `#ifndef` after `);` on one
        line, which the preprocessor does not see as a directive), then the
        head's directives and the placeholder, each starting a line."""
        out.append(seg_before)
        lead = head[:len(head) - len(head.lstrip())]
        out.append(lead)
        tail = ''.join(out[-2:])
        at_bol = (tail.endswith('\n') or (not tail and (not out[:-2] or ''.join(out[:-2]).endswith('\n'))))
        for piece in (directive_text(lo, hi), placeholder):
            if not piece: continue
            if not at_bol: out.append('\n')
            out.append(piece if piece.endswith('\n') else piece + '\n')
            at_bol = True
    while j < n:
        c = text[j]
        if not mask[j]:
            j += 1; continue
        if c == '#' and (j == 0 or text[text.rfind('\n', 0, j) + 1:j].strip() == ''):
            # a directive: skip to its (continued) end; not a statement boundary
            e = j
            while True:
                e = text.find('\n', e)
                if e < 0: e = n; break
                if text[e - 1] == '\\': e += 1; continue
                break
            j = e; continue
        if c == ';' and depth == 0:
            head = text[stmt:j]
            code = ''.join(ch for ch, m in zip(head, mask[stmt:j]) if m)
            if re.search(r'\b(__global__|__device__|__constant__)\b', code) and \
               not re.search(r'\b__host__\b', code):
                emit_removed(text[i:stmt], head, '', stmt, j)
                # Name it from the head WITHOUT its kept directives: a
                # function-like #define above a forward declaration was
                # reported in place of the declaration.
                spans = directive_lines(stmt, j)
                decl = ''.join(ch for k2, ch in enumerate(head)
                               if mask[stmt + k2]
                               and not any(a2 <= stmt + k2 < b2 for a2, b2 in spans))
                mm = re.search(r'(\w+)\s*(?:\[|\(|=|$)', decl.strip())
                removed.append(mm.group(1) if mm else '?')
                i = j + 1
            stmt = j + 1; j += 1; continue
        if c == '{' and depth == 0:
            head = text[stmt:j]
            code = ''.join(ch for ch, m in zip(head, mask[stmt:j]) if m)
            # find the matching close
            d, e = 0, j
            while e < n:
                if mask[e]:
                    if text[e] == '{': d += 1
                    elif text[e] == '}':
                        d -= 1
                        if d == 0: break
                e += 1
            is_init = re.search(r'=\s*$', code) is not None
            dev = re.search(r'\b(__global__|__device__)\b', code) and \
                  not re.search(r'\b__host__\b', code)
            if dev and not is_init:
                name = re.findall(r'(\w+)\s*\(', code)
                removed.append(name[-1] if name else '?')
                emit_removed(text[i:stmt], head, '/* device code: see the metallib */\n', stmt, j)
                i = e + 1
                k = e + 1
                while k < n and text[k] in ' \t': k += 1
                if k < n and text[k] == ';': i = k + 1
                stmt = i; j = i; continue
            if re.search(r'\b__host__\b', code) and re.search(r'\b__device__\b', code):
                name = re.findall(r'(\w+)\s*\(', code)
                hd.append(name[-1] if name else '?')
                out.append(text[i:stmt])
                h2 = re.sub(r'\b__host__\s+', '', head)
                h2 = re.sub(r'\b__device__\s+', '', h2)
                h2 = re.sub(r'\b__forceinline__\b', 'inline', h2)
                out.append(h2); i = j
            # an initializer, a struct, a host function: skip its body
            j = e + 1
            if not is_init and not re.search(r'\b(struct|union|enum|class)\b[^()]*$', code):
                stmt = j
            continue
        j += 1
    out.append(text[i:])
    res = ''.join(out)
    m2 = _code_mask(res)
    for tok in ('__global__', '__device__', '__shared__', '__constant__',
                '__syncthreads', '__launch_bounds__', '__ballot_sync', '__shfl'):
        hits = [m.start() for m in re.finditer(re.escape(tok), res) if m2[m.start()]]
        assert not hits, ('device construct %s survives strip_device_code at line %d'
                          % (tok, res.count('\n', 0, hits[0]) + 1))
    return res, removed, hd


# ---- the k_apply threadgroup width -----------------------------------------
# 192, not CUDA's 512. MEASURED on a 10-core M3 (fanless MacBook Air), three
# runs per point at logI 14 / J 8192 / region 13 on oracle/c183, apply ms:
#     threads   64      128     192     256     512
#     apply    83.9    56.2    54.6    57.8    77.4
# Spread under 1% per point; 192 is 6 SIMD groups and keeps (athr & 31) == 0,
# which k_apply's warp-ballot path requires. Measured on the PRE-UNIFICATION
# k_apply; the unified kernel (Kyle's record format) is owed a re-measurement
# (plan 6.5), as is 512 itself, which --sparse-apply requires -- moot on Metal
# today because tuned_card_defaults enables sparse-apply only for sm_86/89/120
# and metal_rt reports major/minor 0.
#
# EVERY site that spells the default is rewritten, not just the launch: the
# unified tree also computes the default for an occupancy query, the norm
# interp shape test and the sparse-apply refusal, and one left at 512 beside a
# launch at 192 is a wrong answer about the launch that actually runs.
APPLY_THREADS_METAL = 192
_ATHR = re.compile(r'(\bcfg(?:->|\.)apply_threads\s*\?\s*cfg(?:->|\.)apply_threads\s*:\s*)512\b')


def retune_apply_threads(src, what):
    """Rewrite every `cfg->apply_threads ? cfg->apply_threads : 512` (or the
    `cfg.` spelling) to APPLY_THREADS_METAL. Asserts that every occurrence of
    the ternary was rewritten -- a site spelled some other way would keep 512
    silently. Returns (src, count)."""
    total = len(re.findall(r'\bcfg(?:->|\.)apply_threads\s*\?', src))
    src, n = _ATHR.subn(r'\g<1>%d /* Metal: portlib.APPLY_THREADS_METAL */'
                        % APPLY_THREADS_METAL, src)
    assert n == total, ('%s: %d apply-threads defaults, %d rewritten -- one is spelled'
                        ' differently and would keep 512' % (what, total, n))
    return src, n


REN = [('cudaDeviceSynchronize','mtlDeviceSynchronize'), ('cudaGetLastError','mtlGetLastError'),
       ('cudaGetErrorString','mtlGetErrorString'), ('cudaMemcpyDeviceToHost','mtlMemcpyDeviceToHost'),
       ('cudaMemcpyHostToDevice','mtlMemcpyHostToDevice'),
       ('cudaMemcpyDeviceToDevice','mtlMemcpyDeviceToDevice'),
       ('cudaEventElapsedTime','mtlEventElapsedTime'), ('cudaEventSynchronize','mtlEventSynchronize'),
       ('cudaEventDestroy','mtlEventDestroy'), ('cudaEventCreate','mtlEventCreate'),
       ('cudaEventRecord','mtlEventRecord'), ('cudaEventQuery','mtlEventQuery'),
       ('cudaEvent_t','mtlEvent_t'),
       ('cudaStreamCreateWithFlags','mtlStreamCreateWithFlags'),
       ('cudaStreamCreateWithPriority','mtlStreamCreateWithPriority'),
       ('cudaDeviceGetStreamPriorityRange','mtlDeviceGetStreamPriorityRange'),
       ('cudaStreamNonBlocking','mtlStreamNonBlocking'),
       ('cudaEventDisableTiming','mtlEventDisableTiming'),
       ('cudaErrorMemoryAllocation','mtlErrorMemoryAllocation'),
       ('cudaStreamCreate','mtlStreamCreate'), ('cudaStreamDestroy','mtlStreamDestroy'),
       ('cudaStreamSynchronize','mtlStreamSynchronize'), ('cudaStreamWaitEvent','mtlStreamWaitEvent'),
       ('cudaStream_t','mtlStream_t'),
       ('cudaMemcpyAsync','mtlMemcpyAsync'), ('cudaMemsetAsync','mtlMemsetAsync'),
       ('cudaMemcpy2D','mtlMemcpy2D'), ('cudaMemcpy','mtlMemcpy'), ('cudaMemset','mtlMemset'),
       ('cudaMalloc','mtlMalloc'), ('cudaFreeHost','mtlFreeHost'),
       ('cudaHostAllocDefault','mtlHostAllocDefault'), ('cudaHostAlloc','mtlHostAlloc'),
       ('cudaFree','mtlFree'), ('cudaError_t','mtlError_t'), ('cudaSuccess','mtlSuccess'),
       ('cudaErrorLaunchTimeout','mtlErrorLaunchTimeout'), ('cudaErrorNotReady','mtlErrorNotReady'),
       ('cudaMemGetInfo','mtlMemGetInfo'), ('cudaDeviceProp','mtlDeviceProp'),
       ('cudaGetDeviceProperties','mtlGetDeviceProperties'),
       ('cudaGetDeviceCount','mtlGetDeviceCount'),
       ('cudaSetDevice','mtlSetDevice'), ('cudaGetDevice','mtlGetDevice'),
       # main's new host calls (the unified tree). Longest first where one is a
       # prefix of another, since apply_renames is a plain substring replace.
       ('cudaFuncAttributeMaxDynamicSharedMemorySize','mtlFuncAttributeMaxDynamicSharedMemorySize'),
       ('cudaFuncSetAttribute','mtlFuncSetAttribute'),
       ('cudaOccupancyMaxActiveBlocksPerMultiprocessor','mtlOccupancyMaxActiveBlocksPerMultiprocessor'),
       ('cudaDevAttrMaxSharedMemoryPerBlockOptin','mtlDevAttrMaxSharedMemoryPerBlockOptin'),
       ('cudaDevAttrMaxThreadsPerMultiProcessor','mtlDevAttrMaxThreadsPerMultiProcessor'),
       ('cudaDevAttrMultiProcessorCount','mtlDevAttrMultiProcessorCount'),
       ('cudaDevAttrMaxGridDimX','mtlDevAttrMaxGridDimX'),
       ('cudaDeviceGetAttribute','mtlDeviceGetAttribute'),
       ('cudaPeekAtLastError','mtlPeekAtLastError')]


def apply_renames(text):
    for a, b in REN: text = text.replace(a, b)
    return text


# ---- default kernel arguments -------------------------------------------
#
# CUDA kernels may declare defaulted trailing parameters (upstream 2a3dfb0
# added them to k_transform, k_fill_atomic, k_fill_rows and k_apply), and a
# launch that omits one is legal. Metal has no such thing: every argument a
# kernel declares is a binding the dispatch must set, and an unset one is a
# validation abort, not a default.
#
# So the DEFAULT IS MOVED TO THE CALL SITE. Each launch's argument list is
# padded from the declaration's own defaults, which keeps one definition of
# each default -- the kernel's -- rather than retyping it per call site, and
# fails loudly if a parameter gains a default this cannot supply.
def _strip_comments(t):
    """T with every comment removed and every string/character literal kept,
    newlines preserved (a block comment leaves its line breaks, so line-anchored
    patterns still see one directive per line). One left-to-right scan, the same
    lexing as _code_mask: two regex passes -- block comments first, then line
    comments, neither aware of literals -- let a `/*` inside a `//` comment or a
    string open a "comment" running to the next `*/`, and every #define in
    between vanished from lift_used_defines (third review, 2026-12-13)."""
    out, i, n = [], 0, len(t)
    while i < n:
        if t.startswith('/*', i):
            j = t.find('*/', i + 2); j = n if j < 0 else j + 2
            out.append('\n' * t.count('\n', i, j)); i = j; continue
        if t.startswith('//', i):
            j = t.find('\n', i); i = n if j < 0 else j; continue
        c = t[i]
        if c == "'" and i and (t[i - 1].isalnum() or t[i - 1] == '_'):
            out.append(c); i += 1; continue     # C++14 digit separator: 1'000
        if c in '"\'':
            j = i + 1
            while j < n and t[j] != c and t[j] != '\n':
                j += 2 if t[j] == '\\' else 1
            out.append(t[i:j + 1]); i = j + 1; continue
        out.append(c); i += 1
    return ''.join(out)


def _split_args(s, opens='(<[', closes=')>]'):
    out, cur, d, q = [], '', 0, ''
    i = 0
    while i < len(s):
        ch = s[i]
        if q:
            cur += ch
            if ch == '\\': cur += s[i + 1:i + 2]; i += 2; continue
            if ch == q: q = ''
            i += 1; continue
        if ch in '"\'': q = ch; cur += ch; i += 1; continue
        if ch in opens: d += 1
        elif ch in closes: d -= 1 if d > 0 else 0
        if ch == ',' and d == 0: out.append(cur); cur = ''
        else: cur += ch
        i += 1
    out.append(cur)
    return out


def kernel_param_defaults(paths):
    """name -> [default expression or None] for every __global__ in paths.
    Anchored on the function name, for the reason kernel_template_params
    gives: a forward search from `__global__` mis-read k_fill_s0_dyn's
    #if-chosen __launch_bounds__ as a function named __launch_bounds__."""
    out = {}
    for path in paths:
        t = _strip_comments(open(path).read())
        for m in re.finditer(r'\bvoid\s+(\w+)\s*\(', t):
            lo = max(t.rfind(';', 0, m.start()), t.rfind('}', 0, m.start())) + 1
            if '__global__' not in t[lo:m.start()]:
                continue
            a = m.end() - 1; d, b = 0, a
            while b < len(t):
                if t[b] == '(': d += 1
                elif t[b] == ')':
                    d -= 1
                    if d == 0: break
                b += 1
            out[m.group(1)] = [x.split('=', 1)[1].strip() if '=' in x else None
                               for x in _split_args(t[a + 1:b])]
    return out


def _kernel_bases_of(text, expr, depth=0):
    """The kernel BASE names an expression can evaluate to, after
    rewrite_host: every mtlKernelName("base", ...) in it, plus those returned
    by any helper it calls that is defined in `text` (pipe_apply_kern<...>(...)
    returns mtlKernelName arms)."""
    out = set(re.findall(r'mtlKernelName\("(\w+)"', expr))
    if depth < 3:
        for f in set(re.findall(r'\b(\w+)\s*(?:<[^<>;()]*>)?\s*\(', expr)):
            if f in ('mtlKernelName', 'sizeof'): continue
            m = re.search(r'^[ \t]*(?:static\s+)?(?:inline\s+)?(?:auto|const\s+char\s*\*)\s*'
                          + re.escape(f) + r'\s*\(', text, re.M)
            if not m: continue
            a = text.index('{', m.end()); d, b = 0, a
            while b < len(text):
                if text[b] == '{': d += 1
                elif text[b] == '}':
                    d -= 1
                    if d == 0: break
                b += 1
            out |= _kernel_bases_of(text, text[a:b], depth + 1)
    return out


def _resolve_kernel_var(text, pos, name):
    """Which kernel(s) a launch through the variable `name` at pos calls: read
    from the nearest preceding assignment to it. Empty if there is none."""
    last = None
    for m in re.finditer(r'\b' + re.escape(name) + r'\s*=(?!=)', text[:pos]):
        last = m
    if last is None:
        return set()
    e = last.end(); d = 0
    while e < len(text):
        c = text[e]
        if c in '([{': d += 1
        elif c in ')]}': d -= 1
        elif c == ';' and d == 0: break
        e += 1
    return _kernel_bases_of(text, text[last.end():e])


def kernel_param_types(paths):
    """name -> [declaration text of each parameter, default stripped], for
    every __global__ in paths. Same anchoring as kernel_param_defaults."""
    out = {}
    for path in paths:
        t = _strip_comments(open(path).read())
        for m in re.finditer(r'\bvoid\s+(\w+)\s*\(', t):
            lo = max(t.rfind(';', 0, m.start()), t.rfind('}', 0, m.start())) + 1
            if '__global__' not in t[lo:m.start()]:
                continue
            a = m.end() - 1; d, b = 0, a
            while b < len(t):
                if t[b] == '(': d += 1
                elif t[b] == ')':
                    d -= 1
                    if d == 0: break
                b += 1
            out[m.group(1)] = [' '.join(x.split('=', 1)[0].split())
                               for x in _split_args(t[a + 1:b])]
    return out


def _is_bool_valued(arg):
    """True when a launch argument's C++ type is bool: a logical or
    comparison expression at top level, a leading `!`, or true/false. A cast
    in front -- `(int)(...)`, `static_cast<...>` -- makes it not bool."""
    x = arg.strip()
    while x.startswith('(') and x.endswith(')'):
        d = 0
        for k, c in enumerate(x):
            if c in '([{': d += 1
            elif c in ')]}':
                d -= 1
                if d == 0 and k != len(x) - 1: break
        else:
            x = x[1:-1].strip(); continue
        break
    if x in ('true', 'false'): return True
    if re.match(r'\((?:unsigned |signed |const )*\w+[\w\s\*]*\)\s*\S', x) or \
       x.startswith('static_cast<'):
        return False
    # A conditional takes its branches' type, not its condition's.
    d = 0
    for c in x:
        if c in '([{': d += 1
        elif c in ')]}': d -= 1
        elif c == '?' and d == 0: return False
    if x.startswith('!') and not x.startswith('!='): return True
    d = 0; k = 0
    while k < len(x):
        c = x[k]
        if c in '([{': d += 1
        elif c in ')]}': d -= 1
        elif d == 0:
            two = x[k:k + 2]
            if two in ('&&', '||', '==', '!=', '<=', '>='): return True
            if c in '<>' and two not in ('<<', '>>') and x[k - 1:k + 1] != '->' \
               and x[k - 1:k + 1] not in ('<<', '>>'):
                return True
        k += 1
    return False


def pad_launch_defaults(text, sigs, allow_unresolved=(), types=None):
    """Append each launch's omitted trailing arguments. Returns (text, n, bad).

    A launch through a VARIABLE (MTL_LAUNCH_NAMED(fill_kern, ...)) is resolved
    from the variable's nearest preceding assignment: every kernel its arms or
    its helper's returns can name. All of them must take the same arguments,
    or one padding cannot be right for all of them -- asserted."""
    names = sorted(sigs, key=len, reverse=True)
    out, i, npad, unresolved = [], 0, 0, set()
    while True:
        m = re.search(r'\bMTL_LAUNCH(_NAMED)?\s*\(', text[i:])
        if not m:
            out.append(text[i:]); break
        s = i + m.start(); a = i + m.end() - 1
        out.append(text[i:a + 1])
        d, b = 0, a
        while b < len(text):
            if text[b] == '(': d += 1
            elif text[b] == ')':
                d -= 1
                if d == 0: break
            b += 1
        parts = _split_args(text[a + 1:b], '([{', ')]}')
        who = parts[0].strip()
        lit = re.search(r'"([A-Za-z_][A-Za-z_0-9]*)', who)
        base = lit.group(1) if lit else who
        hit = next((k for k in names if base.startswith(k)), None)
        if hit is None and not lit and re.fullmatch(r'\w+', who):
            bases = _resolve_kernel_var(text, s, who)
            known = [x for x in bases if x in sigs]
            if known and len(known) == len(bases):
                assert all(sigs[x] == sigs[known[0]] for x in known), (
                    'launch through %s may call %s, whose arguments differ:'
                    ' one padding cannot fit all of them' % (who, sorted(known)))
                hit = known[0]
        if hit is None:
            unresolved.add(who)
        else:
            defs = sigs[hit]
            have = len(parts) - 5          # name, grid, block, smem, stream
            if have < len(defs):
                add = defs[have:]
                assert all(x is not None for x in add), (
                    '%s: launch passes %d of %d arguments and parameter %d has '
                    'no default' % (hit, have, len(defs), have))
                parts += [' ' + x for x in add]
                npad += 1
            assert len(parts) - 5 == len(defs), (
                '%s: launch passes %d arguments, the kernel declares %d'
                % (hit, len(parts) - 5, len(defs)))
            # A bool-valued argument at a non-bool parameter. CUDA converts at
            # the call site; metal_rt binds the ARGUMENT'S type by value, so
            # `part && r >= abort_after` -- one byte -- reaches k_cof_selflags'
            # 4-byte `int only_part` as a 1-byte setBytes. The validation layer
            # rejects it; without the layer the kernel reads three bytes of
            # whatever followed. 9z-c found the int64 case of this class.
            #
            # This is a TEXTUAL early warning and it has false negatives: a
            # leading parenthesised term (`(a) == b`), `(bool)x`, a bool
            # variable, member or call all read as non-bool here. The sound
            # check is in C++, where the type is known: metal_rt.h's
            # mtl_bind_one and tail packer static_assert that no argument is a
            # bool or any other scalar narrower than 4 bytes. Neither catches
            # an int reaching an int64_t parameter (9z-c); that needs the
            # parameter's type, and the launch sites cast explicitly. This one exists to name the site at generation time, when
            # the generator can still say which launch and which parameter.
            if types is not None and hit in types:
                for k, (arg, decl) in enumerate(zip(parts[5:], types[hit])):
                    if _is_bool_valued(arg) and not re.search(r'\bbool\b', decl):
                        raise AssertionError(
                            '%s argument %d is bool-valued (%s) but the parameter'
                            ' is `%s`: Metal would bind 1 byte. Cast it at the'
                            ' launch.' % (hit, k, arg.strip(), decl))
        out.append(','.join(parts) + ')')
        i = b + 1
    return ''.join(out), npad, unresolved - set(allow_unresolved)


# ===========================================================================
# DEVICE-SIDE transformations, shared by every kernel generator
# (gen_bench_kernels, gen_td_metal, gen_cofac_metal). Moved here from
# gen_bench_kernels.py when the unified tree made all three need them: three
# copies of an address-space inference would drift exactly the way two copies
# of the launch rewriter did.
# ===========================================================================

def strip_host_functions(text):
    """Drop HOST functions from a CUDA device region, by rule: a function
    defined `static ...` with no __device__/__global__/__host__ is host code
    (CUDA itself would refuse to call it from a kernel). Returns (text, names).
    The caller asserts no call to a dropped name survives."""
    mask = _code_mask(text)
    found = []
    for m in re.finditer(r'^static\b[^;{}()]*?\b(\w+)\s*\(', text, re.M):
        if not mask[m.start()]: continue
        head_end = text.find('{', m.end())
        semi = text.find(';', m.end())
        if head_end < 0 or (0 <= semi < head_end): continue       # a declaration
        head = text[m.start():head_end]
        if re.search(r'__device__|__global__|__host__|__forceinline__', head): continue
        d, j = 0, head_end
        while j < len(text):
            if text[j] == '{': d += 1
            elif text[j] == '}':
                d -= 1
                if d == 0: break
            j += 1
        found.append((m.start(), j + 1, m.group(1)))
    for a, b, nm in reversed(found):
        text = text[:a] + '/* %s: host code, see the CUDA source */' % nm + text[b:]
    names = [nm for _, _, nm in found]
    masked = ''.join(c if k else ' ' for c, k in zip(text, _code_mask(text)))
    calls = [n for n in names if re.search(r'\b' + n + r'\s*\(', masked)]
    assert not calls, 'device code calls host-only functions: %s' % ', '.join(calls)
    return text, names


def param_name(p):
    p = re.sub(r'\[\[.*?\]\]', '', p)            # MSL attributes: [[buffer(3)]]
    p = p.split('=', 1)[0]                       # `T *x = nullptr` -> x
    fp = re.search(r'\(\s*\*\s*(\w+)\s*\)\s*\(', p)   # `void (*kern)(..)` -> kern
    if fp:
        return fp.group(1)
    return re.sub(r'.*?(\w+)\s*(\[[^\]]*\])?\s*$', r'\1', p.replace('*', ' ').strip())


def call_args(s):
    """Call arguments, split on PARENTHESES only: in an argument a `>>` is a
    shift, and a splitter that counts <> as brackets lets one swallow every
    comma after it (fill_rows_warp's first argument did). A call with no
    arguments has none -- not one empty one, which made inline_lambdas refuse a
    nullary lambda with a misleading arity message (third review)."""
    if not _strip_comments(s).strip(): return []   # NOT _blank: f('a') has one
    return _split_args(s, '([{', ')]}')


MSL_FN = re.compile(r'(?:static inline|kernel)[^;{}()]*?\b(\w+)\s*\(([^{;]*?)\)\s*\n?\s*\{', re.S)
MSL_HELPER_HEAD = re.compile(r'(static inline[^;{()]*?\b(\w+)\s*\()([^{;]*?)(\)\s*\n?\s*\{)', re.S)
_SPACE = r'\b(thread|constant|device|threadgroup)\b'


def _blank(body):
    """BODY with every comment and string blanked to spaces (newlines kept), so
    the regexes below match CODE at the same offsets. Matching on the raw text
    let a head regex start at the word `kernel` in a comment and swallow the
    next real function head as its parameter list -- rs_walk_one, invisible to
    address-space inference for exactly that reason."""
    mask = _code_mask(body)
    return ''.join(c if (k or c == '\n') else ' ' for c, k in zip(body, mask))


def function_spans(body):
    """[(name, [param decls], body_start, body_end)] for every MSL function."""
    out = []
    for m in MSL_FN.finditer(_blank(body)):
        d, j = 0, m.end() - 1
        while j < len(body):
            if body[j] == '{': d += 1
            elif body[j] == '}':
                d -= 1
                if d == 0: break
            j += 1
        out.append((m.group(1), _split_args(body[m.start(2):m.end(2)]), m.end(), j))
    return out


def _base_space(expr, tab, caller, inferred):
    """The address space of what EXPR points at: strip casts, parentheses and
    `&`, take the base identifier (`s_buf.sum` -> s_buf, `rec + k` -> rec)."""
    # `c ? x : y` points where its non-null branches point, and they must agree
    # (k_td_record_warp: `myfac = leader ? fac + t * fmax : NULL`). Without
    # this the CONDITION was read as the base, and `leader` is a thread bool.
    d, q, col = 0, -1, -1
    for k, ch in enumerate(expr):
        if ch in '([{': d += 1
        elif ch in ')]}': d -= 1
        elif ch == '?' and d == 0 and q < 0: q = k
        elif ch == ':' and d == 0 and q >= 0 and col < 0 and expr[k - 1:k + 1] != '::' \
                and expr[k:k + 2] != '::': col = k
    if q >= 0 and col > q:
        sps = {sp for sp in (_base_space(expr[q + 1:col], tab, caller, inferred),
                             _base_space(expr[col + 1:], tab, caller, inferred)) if sp}
        assert len(sps) <= 1, 'the branches of %r point into different address spaces' % expr
        return sps.pop() if sps else None
    # A C-style pointer cast says nothing about the space; strip it -- including
    # one qualify_locals has ALREADY given a space (`(device const uint8_t *)in`),
    # which the reinterpret_cast pass below then sees as its operand.
    x = re.sub(r'\(\s*(?:(?:const|volatile|device|thread|threadgroup|constant)\s+)*'
               r'[\w:]+\s*\*\s*(?:const\s*)?\)', '', expr).strip()
    x = x.lstrip('&( ').strip()
    # reinterpret_cast<T *>(OPERAND) + k points where OPERAND points (nested
    # casts recurse; the outer one is resolved before the inner is rewritten).
    cm = re.match(r'(?:reinterpret_cast|static_cast|const_cast)\s*<([^<>]*)>\s*\(', x)
    if cm:
        # a cast to a NON-pointer type (`static_cast<int>(k) + buf`) has no
        # space; recursing into it read the SCALAR's default `thread` and
        # emitted a wrong-space pointer that failed far from here (second
        # review). Unknown, so the caller asserts.
        if '*' not in cm.group(1): return None
        a, d = cm.end() - 1, 0
        for z in range(a, len(x)):
            if x[z] == '(': d += 1
            elif x[z] == ')':
                d -= 1
                if d == 0: break
        return _base_space(x[a + 1:z], tab, caller, inferred)
    if x in ('nullptr', 'NULL', '0') or not x: return None
    m = re.match(r'\w+', x)
    if not m: return None
    # `s.m` / `q->m` is taken to live where the base points. Right for an
    # ARRAY member, which decays to a pointer into the base's storage
    # (`s_buf.sum`, sparse_add's real call); wrong for a POINTER member, which
    # points wherever it was declared to. Telling them apart needs the struct
    # definition, and the wrong case is loud -- MSL rejects the wrong-space
    # initialisation (second review, 2026-12-13) -- so it is left at that.
    sp = tab.get(m.group(0))
    if sp == '?ptr': sp = inferred.get((caller, m.group(0)))
    return None if sp == '?ptr' else sp


def _symtab(params, text, caller, inferred):
    t = {}
    for q in params:
        nm = param_name(q)
        sp = re.search(_SPACE, q)
        t[nm] = sp.group(1) if sp else ('?ptr' if re.search(r'[*&]', q.split('=', 1)[0]) else 'thread')
    # shared declarations of ANY shape: arrays, scalars, structs and unions
    for kw in (r'threadgroup', r'__shared__'):
        for m in re.finditer(r'\b' + kw + r'\s+(?:(?:struct|union)\s*(?:\w+\s*)?\{[^{}]*\}|[\w:<>]+)'
                             r'\s+(\w+)\s*[\[;]', text):
            t[m.group(1)] = 'threadgroup'
    for m in re.finditer(r'(?:^\s*|[;{(]\s*)(?:const\s+)?[\w:<>]+\s+(\w+)\s*(\[[^\]]*\])?\s*[;=,)]',
                         text, re.M):
        t.setdefault(m.group(1), 'thread')
    # ...and EVERY declarator of a list, not only the first: cofac.cuh declares
    # `mz<L> one, sig, u, v, t, w, an, ad, a24, g;`, and `&g` passed to a helper
    # was an unknown base, so the helper's parameter had no space at all. A
    # pointer declarator (`*p`) is skipped -- its space is its initialiser's,
    # found below -- and a keyword is not a type (`return a, b;`).
    for m in re.finditer(r'(?:^\s*|[;{]\s*)(?:const\s+)?([\w:<>]+)\s+\w+\s*(?:\[[^\]]*\])?\s*'
                         r'(?:=[^;,]*)?,', text, re.M):
        if m.group(1) in _CXX_NOT_A_TYPE: continue
        semi = text.find(';', m.end())
        if semi < 0: continue
        for item in _split_args(text[m.end():semi], '([{', ')]}'):
            dm = re.match(r'\s*(\w+)\s*(?:\[[^\]]*\])?\s*(?:=|$)', item)
            if dm: t.setdefault(dm.group(1), 'thread')
    # a local pointer that NAMES its space (`device const T *x = nullptr;`, the
    # forwarding local emit_kernels writes for an optional buffer) has it
    for m in re.finditer(r'(?:^\s*|[;{]\s*)(device|constant|threadgroup|thread)\s+(?:const\s+)?'
                         r'[\w:<>]+\s*\*\s*(?:const\s+)?(\w+)\s*=', text, re.M):
        t[m.group(2)] = m.group(1)
    # local POINTERS take the space of their initialiser, in declaration order
    for m in re.finditer(r'(?:^\s*|[;{]\s*)(?:const\s+)?[\w:<>]+\s*\*\s*(?:const\s+)?(\w+)\s*=\s*([^;]+);',
                         text, re.M):
        sp = _base_space(m.group(2), t, caller, inferred)
        t[m.group(1)] = sp if sp else '?ptr'
    return t


def infer_helper_spaces(body, explicit):
    """Infer each device helper pointer parameter's address space from what its
    CALLERS pass, to a fixpoint (helpers call helpers). A parameter receiving
    two spaces is an error; so is an `explicit` entry its callers contradict.
    Returns (spaces {helper: {param: space}}, n_inferred, n_confirmed)."""
    spans = function_spans(body)
    funcs = {}
    code = _blank(body)       # a call written in a comment is not a call
    for name, ps, a, b in spans: funcs.setdefault(name, []).append((ps, code[a:b]))
    helpers = {m.group(2) for m in MSL_HELPER_HEAD.finditer(_blank(body))} & set(funcs)
    inferred, whence = {}, {}
    if helpers:
        call = re.compile(r'\b(' + '|'.join(sorted(helpers, key=len, reverse=True))
                          + r')\s*(?:<[^<>()]*>)?\s*\(')
        changed = True
        while changed:
            changed = False
            for caller, defs in funcs.items():
                for ps, text in defs:
                    tab = _symtab(ps, text, caller, inferred)
                    for cm in call.finditer(text):
                        h = cm.group(1)
                        a = cm.end() - 1; d, b = 0, a
                        while b < len(text):
                            if text[b] == '(': d += 1
                            elif text[b] == ')':
                                d -= 1
                                if d == 0: break
                            b += 1
                        for q, arg in zip(funcs[h][0][0], call_args(text[a + 1:b])):
                            # pointers AND references: a reference needs an address
                            # space exactly as a pointer does, and gets it the same way
                            if not re.search(r'[*&]', q.split('=', 1)[0]) or re.search(_SPACE, q): continue
                            sp = _base_space(arg, tab, caller, inferred)
                            if sp is None: continue
                            key = (h, param_name(q)); old = inferred.get(key)
                            assert old in (None, sp), (
                                '%s(%s) receives %s from %s but %s from %s; one helper'
                                ' cannot serve two address spaces without a template'
                                % (key[0], key[1], old, whence[key], sp, caller))
                            if old is None:
                                inferred[key] = sp; whence[key] = caller; changed = True
    spaces = {h: dict(t) for h, t in explicit.items()}
    n_confirmed = sum(1 for h, t in explicit.items() for p in t if (h, p) in inferred)
    for h, t in explicit.items():
        for p, sp in t.items():
            assert inferred.get((h, p), sp) == sp, (
                'explicit %s(%s) is %s, but its callers pass %s (from %s)'
                % (h, p, sp, inferred[(h, p)], whence[(h, p)]))
    for (h, p), sp in inferred.items():
        spaces.setdefault(h, {}).setdefault(p, sp)
    return spaces, len(inferred), n_confirmed


def apply_helper_spaces(body, spaces):
    """Write each helper pointer parameter's address space into its head.
    Returns (body, n_heads, unspecified, used) -- the caller asserts
    `unspecified` is empty and that every entry of `spaces` was used."""
    unspecified, used = [], set()
    def qual(params, fname):
        res = []
        sp_of = spaces.get(fname, {})
        for p in _split_args(params):
            if not re.search(r'[*&]', p.split('=', 1)[0]) or re.search(_SPACE, p):
                res.append(p); continue
            nm = param_name(p); used.add((fname, nm))
            if nm not in sp_of: unspecified.append('%s(%s)' % (fname, nm))
            space = sp_of.get(nm, 'thread') + ' '
            st = p.lstrip(); pad = p[:len(p) - len(st)]
            res.append(pad + ('const ' + space + st[6:] if st.startswith('const ') else space + st))
        return ','.join(res)
    ms = list(MSL_HELPER_HEAD.finditer(_blank(body)))
    for m in reversed(ms):
        body = body[:m.start(3)] + qual(body[m.start(3):m.end(3)], m.group(2)) + body[m.end(3):]
    return body, len(ms), sorted(set(unspecified)), used


def qualify_locals(body):
    """Every local pointer declaration and pointer cast in every function takes
    the address space of what it points at (MSL needs one on every pointer
    type). Run AFTER all parameters are qualified. Anything left unqualified
    is an error."""
    def one(text, params):
        tab = _symtab(params, text, None, {})
        out, i = [], 0
        # the type may be a template-id: cofac's `const mpt<L> *G = vi ? &cur : &prev;`
        pat = re.compile(r'((?:^\s*|[;{]\s*))((?:const\s+)?)([\w:]+(?:\s*<[^<>;(){}]*>)?)'
                         r'(\s*\*\s*(?:const\s+)?)(\w+)(\s*=\s*)([^;]+;)', re.M)
        for m in pat.finditer(text):
            if re.search(_SPACE, m.group(2) + m.group(3)): continue
            if m.group(3) in ('return', 'else', 'case'): continue
            sp = _base_space(m.group(7).rstrip(';'), tab, None, {})
            assert sp, ('cannot tell what local pointer %s points at: %s'
                        % (m.group(5), m.group(7).strip()[:60]))
            tab[m.group(5)] = sp
            out.append(text[i:m.start()])
            out.append(m.group(1) + sp + ' ' + m.group(2) + m.group(3) + m.group(4)
                       + m.group(5) + m.group(6) + m.group(7))
            i = m.end()
        out.append(text[i:]); text = ''.join(out)
        out, i = [], 0
        for m in re.finditer(r'\(\s*((?:const\s+)?)([\w:]+)\s*\*\s*\)', text):
            if m.group(2) in ('thread', 'device', 'threadgroup', 'constant'): continue
            sp = _base_space(text[m.end():m.end() + 200].split(';')[0].split(',')[0], tab, None, {})
            if not sp: continue
            out.append(text[i:m.start()]); out.append('(%s %s%s *)' % (sp, m.group(1), m.group(2)))
            i = m.end()
        out.append(text[i:]); text = ''.join(out)
        # reinterpret_cast<T *>(x): the operand is right there, so the space is
        # the operand's. One it cannot tell is an error, not a guess.
        out, i = [], 0
        for m in re.finditer(r'\breinterpret_cast\s*<\s*((?:const\s+)?)([\w:]+)\s*\*\s*>\s*\(', text):
            if re.search(_SPACE, m.group(1) + m.group(2)): continue
            a = m.end() - 1; d, z = 0, a
            while True:
                if text[z] == '(': d += 1
                elif text[z] == ')':
                    d -= 1
                    if d == 0: break
                z += 1
            sp = _base_space(text[a + 1:z], tab, None, {})
            assert sp, 'cannot tell what %s points at' % text[m.start():z + 1]
            out.append(text[i:m.start()])
            out.append('reinterpret_cast<%s %s%s *>(' % (sp, m.group(1), m.group(2)))
            i = m.end()
        out.append(text[i:])
        return ''.join(out)
    for _, ps, a, b in reversed(function_spans(body)):
        body = body[:a] + one(body[a:b], ps) + body[b:]
    masked = ''.join(c if k else ' ' for c, k in zip(body, _code_mask(body)))
    left = re.findall(r'(?:^\s*|[;{(,]\s*)(?:const\s+)?(?!device|threadgroup|thread|constant)'
                      r'(?:uint8_t|uint16_t|uint32_t|uint64_t|int|uint2|uint4|float|ulong|uint)\s*\*\s*\w+\s*=',
                      masked, re.M)
    assert not left, 'unqualified local pointers remain: %s' % left[:6]
    return body


def derive_K(declared, tparams, closure):
    """{kernel: (template param decls or None, sorted full-arity instances)}
    for the kernels a device region declares: parameters from each kernel's
    own declaration, instances from what the host can request."""
    K, unrequested = {}, []
    for k in declared:
        if tparams[k] is None:
            K[k] = (None, None)
        else:
            inst = sorted(closure.get(k, ()))
            if not inst: unrequested.append(k)
            K[k] = ([d for d, _ in tparams[k]], inst)
    return K, unrequested


# MSL type names that CUDA code may use as ordinary IDENTIFIERS. `half` is the
# one the unified tree hit (`const uint32_t half = 1u << (logI - 1);`, a
# syntax error in MSL). CUDA's own 16-bit type is `__half`, so in CUDA source
# `half` can only ever be an identifier and a word rename is safe.
MSL_RESERVED_IDENTIFIERS = ('half',)

def rename_msl_reserved(body):
    """Rename MSL-reserved identifiers in CODE (comments and strings untouched).
    Returns (body, {name: count})."""
    counts = {}
    for w in MSL_RESERVED_IDENTIFIERS:
        mask = _code_mask(body); out, i, n = [], 0, 0
        for m in re.finditer(r'\b' + w + r'\b', body):
            if not mask[m.start()]: continue
            out.append(body[i:m.start()]); out.append(w + '_v'); i = m.end(); n += 1
        out.append(body[i:]); body = ''.join(out)
        if n: counts[w] = n
    return body, counts


# ---- kernels over Metal's 31 buffer bindings ------------------------------
MTL_MAX_BUFFER_ARGS = 31
MTL_TAIL_INDEX = 30

def tail_struct(kernel, params, tnames=()):
    """For a kernel declaring more than 31 parameters, the struct that carries
    parameters MTL_TAIL_INDEX.. at buffer(MTL_TAIL_INDEX) -- the device half of
    metal_rt.h's tail rule, built from the kernel's OWN declaration so the
    layout is never typed by hand. Returns None when the kernel fits, else
    (struct_name, struct_definition, [field names in order]).

    Field order is the parameter order and every field is at its natural
    alignment, which is exactly what mtl_launch packs; a pointer is a device
    address (`device T *`), so the host's mtlDeviceAddress + mtlUseResource
    pair is what makes it valid."""
    if len(params) <= MTL_MAX_BUFFER_ARGS:
        return None
    sname = kernel + '_tail_t'
    fields, names = [], []
    for p in params[MTL_TAIL_INDEX:]:
        p = re.sub(r'\[\[.*?\]\]', '', p).split('=', 1)[0].strip()
        p = p.replace('__restrict', '')
        for t in tnames:
            assert not re.search(r'\b' + t + r'\b', p), (
                '%s: tail parameter %r depends on template parameter %s -- the tail'
                ' struct would differ per instance' % (kernel, p, t))
        nm = param_name(p)
        if '*' in p and not re.search(_SPACE, p):
            p = 'device ' + p
        fields.append('    %s;' % ' '.join(p.split()))
        names.append(nm)
    text = ('/* %s has %d parameters, more than Metal\'s %d buffer bindings, so\n'
            ' * parameters %d.. travel together at buffer(%d): metal_rt.h mtl_launch,\n'
            ' * "THE TAIL". Generated from the kernel\'s own declaration. */\n'
            'struct %s {\n%s\n};\n' % (kernel, len(params), MTL_MAX_BUFFER_ARGS,
                                       MTL_TAIL_INDEX, MTL_TAIL_INDEX, sname, '\n'.join(fields)))
    return sname, text, names


def lift_used_defines(body, paths, already=''):
    """The object-like #defines from `paths` that `body` USES and that nothing in
    `already` (the text of the headers the TU includes first) defines -- closed
    over the macros those values themselves name. Returned as #ifndef-wrapped
    text, each line copied from its source, so a constant upstream adds to
    bench.h reaches the device by name instead of by someone retyping it.
    Only single-line numeric/expression values are taken; anything else used
    and not found is left to the compiler to name."""
    defs = {}
    for path in paths:
        # Comments are stripped FIRST, line-preserving. The pattern used to drop
        # only a comment that CLOSES on the define's own line, so
        # `#define CF_MAXFAC 4   /* ceil(mfb/lpb) ...` -- whose comment runs on
        # for twenty lines -- was taken with an unclosed `/*` in its value, and
        # the lifted copy would have commented out everything after it.
        for m in re.finditer(r'^[ \t]*#[ \t]*define[ \t]+([A-Z_][A-Z0-9_]*)[ \t]+([^\n]*?)[ \t]*$',
                             _strip_comments(open(path).read()), re.M):
            val = re.sub(r'//.*$', '', m.group(2)).strip()
            if val and '\\' not in val and '"' not in val and m.group(1) not in defs:
                defs[m.group(1)] = val
    # a commented-out define in ALREADY is not a definition (third review: cofac.metal's
    # own header comment named CF_ECM_D, which would have suppressed its lift)
    have = set(re.findall(r'#\s*define\s+([A-Za-z_]\w*)', _strip_comments(already)))
    code = ''.join(c if keep else ' ' for c, keep in zip(body, _code_mask(body)))
    want, order = set(), []
    todo = [w for w in dict.fromkeys(re.findall(r'\b[A-Z_][A-Z0-9_]{2,}\b', code))]
    while todo:
        w = todo.pop(0)
        if w in want or w in have or w not in defs: continue
        want.add(w); order.append(w)
        todo += re.findall(r'\b[A-Z_][A-Z0-9_]{2,}\b', defs[w])
    order.sort()
    return ''.join('#ifndef %s\n#define %s %s\n#endif\n' % (w, w, defs[w]) for w in order), order


def _close_brace(text, a):
    d = 0
    for j in range(a, len(text)):
        if text[j] == '{': d += 1
        elif text[j] == '}':
            d -= 1
            if d == 0: return j
    raise AssertionError('unbalanced braces')


def inline_degree_lambdas(body):
    """MSL has no lambdas. The unified tree specialises k_apply's word init per
    polynomial degree with a generic lambda,
        auto init_words = [&](auto degc) { constexpr int DEG = decltype(degc)::value; ... };
        switch (N.deg) { case 1: init_words(deg_c<1>{}); break; ... }
    so each call is replaced by its own copy of the body with the degree
    spelled as a literal -- exactly the per-degree code CUDA's compiler
    instantiates, so the specialisation (5-11% of k_apply there) is kept.
    The copy is wrapped in do { } while (0) and a `return;` -- which left the
    LAMBDA -- becomes `break;` (_rewrite_returns, which asserts it is not
    inside a loop or switch of the lambda's own).
    Returns (body, {lambda: copies})."""
    done = {}
    pat = re.compile(r'auto\s+(\w+)\s*=\s*\[&\]\s*\(\s*auto\s+(\w+)\s*\)\s*\{')
    while True:
        mask = _code_mask(body)
        m = next((m for m in pat.finditer(body) if mask[m.start()]), None)
        if not m: break
        name, par = m.group(1), m.group(2)
        a = m.end() - 1; z = _close_brace(body, a)
        assert body[z + 1] == ';', name
        inner = _rewrite_returns(body[a + 1:z], name)
        calls = list(re.finditer(r'\b' + name + r'\s*\(\s*deg_c<\s*(\d+)\s*>\s*\{\s*\}\s*\)\s*;', body))
        calls = [c for c in calls if c.start() > z and mask[c.start()]]
        assert calls, name
        uses = [u for u in re.finditer(r'\b' + name + r'\b', body) if u.start() > z and mask[u.start()]]
        assert len(uses) == len(calls), (
            '%s is used other than as `%s(deg_c<K>{});`' % (name, name))
        out = body[:m.start()] + '/* %s: inlined per degree below (portlib.inline_degree_lambdas) */' % name
        i = z + 2
        for c in calls:
            copy = re.sub(r'decltype\(\s*' + par + r'\s*\)::value', c.group(1), inner)
            assert not re.search(r'\b' + par + r'\b', copy), '%s: %s used otherwise' % (name, par)
            out += body[i:c.start()] + 'do { /* %s, degree %s */%s} while (0);' % (name, c.group(1), copy)
            i = c.end()
        body = out + body[i:]
        done[name] = len(calls)
    if done:
        mask = _code_mask(body)
        left = [m for m in re.finditer(r'\bdeg_c\b', body) if mask[m.start()]]
        dm = re.search(r'template\s*<\s*int\s+D\s*>\s*struct\s+deg_c\s*\{[^{}]*\}\s*;\n?', body)
        if dm and len(left) == 1:
            body = body[:dm.start()] + body[dm.end():]
    return body, done


_CXX_NOT_A_TYPE = {'return', 'else', 'case', 'goto', 'delete', 'new', 'sizeof',
                   'throw', 'typedef', 'using', 'do', 'if', 'while', 'for', 'switch'}

def _kw_at(code, j, kw):
    return (code.startswith(kw, j) and (j == 0 or not (code[j - 1].isalnum() or code[j - 1] == '_'))
            and not (j + len(kw) < len(code) and (code[j + len(kw)].isalnum() or code[j + len(kw)] == '_')))


def _skip_ws(code, j):
    while j < len(code) and code[j].isspace(): j += 1
    return j


def _close_paren(code, a):
    assert a < len(code) and code[a] == '(', 'expected ( at %d: %r' % (a, code[a:a + 30])
    d = 0
    for j in range(a, len(code)):
        if code[j] == '(': d += 1
        elif code[j] == ')':
            d -= 1
            if d == 0: return j
    raise AssertionError('unbalanced parentheses')


_STMT_PREFIX = re.compile(r'(?:case\b[^;{}?]*?|default\s*|(?!(?:case|default|public|private|protected)\b)'
                          r'[A-Za-z_]\w*\s*)(?<!:):(?!:)')


def _stmt_end(code, j, raw=None):
    """Offset just past the C++ statement starting at J (blanked CODE): a
    braced block, an if/else chain, a for/while/switch with its body, a
    do/while, or a simple statement up to its `;` at depth 0. A label, a
    `case`/`default` label or an `[[attribute]]` prefixes the statement it
    labels and is skipped.

    RAW, when given, is CODE before _blank_pp (same offsets, preprocessor lines
    intact). A conditional directive (#if/#else/...) where a statement STARTS
    is refused: CODE has it blanked, so `for (...)` + `#if 0 / x; / #else /
    y; / #endif` would look like a body of `x;` followed by an unrelated `y;`
    -- the wrong end, silently (third review, 2026-12-13). #pragma is allowed;
    it is not a statement. Every caller passes RAW."""
    j0 = j
    j = _skip_ws(code, j)
    if raw is not None:
        for pl in re.finditer(r'^[ \t]*#[ \t]*(\w+)', raw[j0:j], re.M):
            assert pl.group(1) == 'pragma', (
                'a #%s line where a statement starts: its extent cannot be found on'
                ' preprocessor-blanked text: %r' % (pl.group(1), raw[j0:j0 + 80]))
    assert j < len(code), 'statement runs off the end'
    if code[j] == '{': return _close_brace(code, j) + 1
    if code.startswith('[[', j):
        z = code.find(']]', j)
        assert z > 0, 'unterminated attribute'
        return _stmt_end(code, z + 2, raw)
    lm = _STMT_PREFIX.match(code, j)
    assert lm or not (_kw_at(code, j, 'case') or _kw_at(code, j, 'default')), (
        'a case label this scan does not understand (a `?` in it?): %r' % code[j:j + 60])
    if lm and not any(_kw_at(code, j, kw) for kw in
                      ('for', 'while', 'switch', 'if', 'do', 'else', 'return')):
        return _stmt_end(code, lm.end(), raw)
    for kw in ('for', 'while', 'switch'):
        if _kw_at(code, j, kw):
            k = _close_paren(code, _skip_ws(code, j + len(kw)))
            return _stmt_end(code, k + 1, raw)
    if _kw_at(code, j, 'if'):
        k = _skip_ws(code, j + 2)
        if _kw_at(code, k, 'constexpr'): k = _skip_ws(code, k + 9)
        e = _stmt_end(code, _close_paren(code, k) + 1, raw)
        t = _skip_ws(code, e)
        if raw is not None:      # an #else between the if's body and an else
            for pl in re.finditer(r'^[ \t]*#[ \t]*(\w+)', raw[e:t], re.M):
                assert pl.group(1) == 'pragma', (
                    'a #%s line after an if body: cannot tell whether an else'
                    ' follows: %r' % (pl.group(1), raw[e:e + 80]))
        return _stmt_end(code, t + 4, raw) if _kw_at(code, t, 'else') else e
    if _kw_at(code, j, 'do'):
        e = _skip_ws(code, _stmt_end(code, j + 2, raw))
        assert _kw_at(code, e, 'while'), 'do without while'
        k = _close_paren(code, _skip_ws(code, e + 5))
        t = _skip_ws(code, k + 1)
        assert code[t] == ';', 'do/while not terminated'
        return t + 1
    d = 0
    for t in range(j, len(code)):
        c = code[t]
        if c in '([{': d += 1
        elif c in ')]}':
            d -= 1
            assert d >= 0, 'statement at %d leaves its block: %r' % (j, code[j:j + 40])
        elif c == ';' and d == 0: return t + 1
    raise AssertionError('statement not terminated: %r' % code[j:j + 40])


def _breakable_extents(code, raw=None):
    """[(start, end)] of every for/while/switch/do BODY in blanked CODE -- the
    regions where a `break` means that construct, not the enclosing do/while(0).
    The 'body' of a do-while's trailing `while (c);` is the empty `;`, harmless.
    RAW: see _stmt_end."""
    out = []
    for m in re.finditer(r'\b(for|while|switch|do)\b', code):
        kw, j = m.group(1), m.end()
        # NOT skipped here for `do`: _stmt_end skips the whitespace itself, and
        # only then does RAW see a directive in it (fourth review: a #else
        # do-body was measured silently while the same for-body was refused)
        st = j if kw == 'do' else _close_paren(code, _skip_ws(code, j)) + 1
        out.append((st, _stmt_end(code, st, raw)))
    return out


def _rewrite_returns(inner, name):
    """`return;` in a void lambda becomes `break;` out of the do { } while (0)
    that replaces the call -- the same thing only when the return is not inside
    a for/while/do/switch of the lambda's own, which is ASSERTED by walking the
    statement structure (_stmt_end): braced and brace-less bodies, if/else
    chains. A return AFTER a finished loop is allowed (the real init_words has
    one); a return INSIDE one is refused. Metal has no goto, so there is no
    exact alternative to this test.

    Located on the comment-blanked text and rewritten at THOSE offsets, from
    `return` through its `;`. Rewriting the raw text with a regex missed
    `return /* done */ ;`, which then survived as a KERNEL return (second
    review, 2026-12-13: the check saw blanked text, the rewrite raw text).
    The first version of the loop test took each `{`'s header as the text
    after the last `;`, which for `for (a; b; c) {` is ` c) `: every early
    return in a classic for loop became a loop break with no assert."""
    code = _blank_pp(_blank(inner))
    ext = _breakable_extents(code, _blank(inner))
    spans = []
    for r in re.finditer(r'\breturn\b', code):
        t = _skip_ws(code, r.end())
        assert t < len(code) and code[t] == ';', (
            '%s: a value-returning lambda cannot be inlined' % name)
        inside = [e for e in ext if e[0] <= r.start() < e[1]]
        assert not inside, ('%s: a `return` inside a loop/switch of the lambda cannot'
                            ' become `break`: %r' % (name, code[inside[0][0]:inside[0][0] + 50]))
        spans.append((r.start(), t + 1))
    for a2, z2 in reversed(spans):
        inner = inner[:a2] + 'break;' + inner[z2:]
    assert not re.search(r'\breturn\b', _blank(inner)), name
    return inner


# ---- declarations, by tokens --------------------------------------------
# What inline_lambdas needs to know about names: which identifiers a body
# DECLARES (so they are not captures) and which captured names are re-declared
# between a lambda and a call. Regexes over one declaration shape missed the
# others -- after `}`, after an #endif line, second declarators
# (`uint32_t c = 0, mask = 7u;`, house style here), `unsigned int`,
# address-space qualifiers, brace-init -- and read `(k0 * stride,` as declaring
# `stride` and `(lane & gm)` as declaring `gm` (review 2026-12-13).

_DECL_QUALS = {'const', 'volatile', 'static', 'register', 'constexpr', 'typename',
               'struct', 'union', 'thread', 'device', 'threadgroup', 'constant',
               '__restrict__', '__restrict', 'restrict',
               'unsigned', 'signed', 'long', 'short'}
_SIZE_QUALS = {'unsigned', 'signed', 'long', 'short'}
_DECLARATOR_QUALS = {'const', 'volatile', '__restrict__', '__restrict', 'restrict'}
_NOT_A_DECL_TYPE = _CXX_NOT_A_TYPE | {'break', 'continue', 'default', 'true', 'false',
                                      'nullptr', 'NULL', 'this', 'operator', 'template'}
_TOKEN = re.compile(r'[A-Za-z_]\w*|\d[\w.]*|::|->|&&|\|\||<<=|>>=|<<|>>|[<>=!+\-*/%&|^]=|'
                    r'\+\+|--|\S')


def _blank_pp(code):
    """CODE (already comment-blanked) with every preprocessor line -- and its
    backslash continuations -- blanked to spaces, offsets kept."""
    out, cont = [], False
    for line in code.split('\n'):
        pp = cont or line.lstrip().startswith('#')
        cont = pp and line.rstrip().endswith('\\')
        out.append(' ' * len(line) if pp else line)
    return '\n'.join(out)


def _declarations(code):
    """[(name, offset, header_paren_offset_or_None)] for every variable CODE
    declares. CODE must already be blanked (_blank). A statement may start at
    the beginning, after `;` `{` `}`, after a label's `:` (not a ternary's),
    after `else`, at the start of a line (statements after a macro such as
    CUDA_KERNEL_IDS have no `;` before them), or just inside the `(` of a
    for/if/while/switch header -- the last reported with that paren's offset,
    since its scope is the statement, not the block.

    Errs towards finding a declaration that is not one (`x = a +\n b * m;`
    reads the line start `b * m` as one), which for its one caller -- the
    shadow pre-check -- is a loud refusal. It is NOT complete (direct-init,
    decltype, attributes, structured bindings, typedefs and macros all escape
    it): it is an early warning, and the sound check is the compiler's
    -Wshadow in metal/shadowcheck.py."""
    code = _blank_pp(code)
    toks = [(m.group(0), m.start()) for m in _TOKEN.finditer(code)]
    n = len(toks)
    T = lambda j: toks[j][0] if j < n else ''
    isid = lambda t: bool(re.fullmatch(r'[A-Za-z_]\w*', t))

    def skip_to(j, opens, closes):
        d = 0
        while j < n:
            if T(j) in opens: d += 1
            elif T(j) in closes:
                d -= 1
                if d == 0: return j + 1
            j += 1
        return n

    def ternary_colon(i):
        d = 0
        for k in range(i - 1, -1, -1):
            t = T(k)
            if t in (')', ']'): d += 1
            elif t in ('(', '['): d -= 1
            elif t in (';', '{', '}') and d <= 0: return False
            elif t == '?' and d == 0: return True
        return False

    out = []
    for i in range(n):
        prev = T(i - 1) if i else ''
        hdr = None
        if i >= 2 and prev == '(' and (T(i - 2) in ('for', 'if', 'while', 'switch') or (
                i >= 3 and T(i - 2) == 'constexpr' and T(i - 3) == 'if')):
            hdr = toks[i - 1][1]     # `if constexpr (` too: S12 of the third review's probes
        elif not (i == 0 or prev in (';', '{', '}', 'else')
                  or (prev == ':' and not ternary_colon(i - 1))
                  or code.rfind('\n', 0, toks[i][1]) >= toks[i - 1][1]):
            continue
        j, sized = i, False
        while T(j) in _DECL_QUALS:
            sized |= T(j) in _SIZE_QUALS; j += 1
        if isid(T(j)) and T(j) not in _NOT_A_DECL_TYPE and not (
                sized and T(j + 1) in ('=', ';', ',', '{', '[')):
            j += 1                                  # the type name
            while T(j) == '::' and isid(T(j + 1)): j += 2
            if T(j) == '<':
                k, d = j, 0
                while k < n and T(k) not in (';', '{', '}'):
                    if T(k) == '<': d += 1
                    elif T(k) == '>':
                        d -= 1
                        if d == 0: break
                    elif T(k) == '>>':
                        d -= 2
                        if d <= 0: break
                    k += 1
                if k >= n or T(k) not in ('>', '>>'): continue
                j = k + 1
        elif not sized:
            continue                                # `unsigned x`: the size words were the type
        while True:
            while T(j) in ('*', '&', '&&') or T(j) in _DECLARATOR_QUALS: j += 1
            if not isid(T(j)) or T(j) in _NOT_A_DECL_TYPE or T(j) in _DECL_QUALS: break
            name, pos = T(j), toks[j][1]; j += 1
            while T(j) == '[': j = skip_to(j, ('[',), (']',))
            f = T(j)
            if f not in ('=', ';', ',', '{') and not (hdr is not None and f in (':', ')')):
                break
            out.append((name, pos, hdr))
            if f in ('=', '{'):                     # skip the initialiser
                d = 0
                while j < n:
                    t = T(j)
                    if t in ('(', '[', '{'): d += 1
                    elif t in (')', ']', '}'):
                        if d == 0: break
                        d -= 1
                    elif t in (',', ';') and d == 0: break
                    j += 1
                f = T(j)
            if f != ',': break
            j += 1
    return out


def _block_end(code, pos):
    """Offset of the `}` closing the innermost {} block that contains POS (or
    len(code)). For a for-header declaration this is the block enclosing the
    whole `for` -- an OVER-approximation of its scope."""
    d = 0
    for k in range(pos, len(code)):
        if code[k] == '{': d += 1
        elif code[k] == '}':
            if d == 0: return k
            d -= 1
    return len(code)


def _scope_over(code, pos, hdr, raw=None):
    """The end (offset of its last character) of the scope of a declaration at
    POS: the enclosing block for a block declaration, and the whole statement
    for a for/while/switch/if header declaration -- an `if`'s else branch
    included, which the first version missed. Given RAW (CODE before
    _blank_pp, same offsets), _stmt_end REFUSES the shapes it can see it
    cannot measure on preprocessor-blanked text (a conditional directive where
    a statement starts or between an if body and its else) instead of
    returning a short scope. NOT exact: a brace duplicated across #if/#else
    arms INSIDE a braced extent is still miscounted, since _close_brace runs
    on blanked text and RAW is consulted only at statement starts (fourth
    review; -Wshadow in shadowcheck is the backstop). It also skips
    labels and [[attributes]] (third review, 2026-12-13: all three made the
    scope SHORT, which turned a shadow refusal into a silent pass -- the
    deliberate over-approximation this replaced had refused all three)."""
    # A header declaration's scope is its whole STATEMENT -- for an `if`, the
    # entire if/else chain -- and _stmt_end finds exactly that, braced body or
    # not. Falling back to the enclosing block made k_cofac_ecm's
    # `for (int i = 0; i < L; i++) g.v[i] = ...;` (unbraced) appear to reach the
    # later `finish(...)` call, whose own loop also names `i`.
    if hdr is not None:
        km = re.search(r'\b(?:for|while|switch|if)\s*(?:constexpr\s*)?$', code[:hdr])
        assert km, 'a header declaration with no for/while/switch/if before its paren'
        return _stmt_end(code, km.start(), raw) - 1
    return _block_end(code, pos)


def _lambda_captures(icode, pnames):
    """Every identifier the lambda body names, except its parameters and member
    names (`.x`, `->x`) -- deliberately OVER-approximate. Subtracting the
    body's own declarations was tried and is the SILENT direction: any
    spurious "declaration" (`if (lane & mask)`, a continuation line
    `stride * mask;`) removed a real capture from the shadow check (second
    review, 2026-12-13). An extra name here can only cause a loud refusal.
    This pre-check is an early warning; the sound check is the compiler's
    -Wshadow (metal/shadowcheck.py)."""
    code = _blank_pp(icode)
    caps = set()
    for m in re.finditer(r'(?<![\w.])[A-Za-z_]\w*', code):
        if code[:m.start()].rstrip().endswith('->'): continue
        if m.group(0) not in pnames: caps.add(m.group(0))
    return caps


def inline_lambdas(body):
    """MSL has no lambdas. Every VOID by-reference lambda called only as a
    statement,
        auto NAME = [&](T1 p1, T2 &p2, ...) { BODY };
        ...  NAME(a1, a2, ...);
    has each call replaced by a scope of its own,
        do { T1 p1 = (a1); SPACE T2 &p2 = (a2); ... BODY } while (0);
    which is what a [&] lambda means: by-value parameters are fresh copies,
    reference parameters alias the argument, and everything else in BODY names
    the enclosing function's variables -- now by being in their scope rather
    than by capture. A `return;` becomes `break;` (asserted to be outside any
    loop/switch of the lambda's own). Generic (`auto`) lambdas are
    inline_degree_lambdas' business, and value-returning ones (`-> T`) are left
    alone for their generator to refuse.

    Two ways the substitution could silently mean something else, both
    ASSERTED rather than assumed:
      * SELF-INITIALISATION: an argument naming a lambda parameter.
        `do_slow(t, ...)` with a parameter `t` would emit `uint32_t t = (t);`,
        which compiles and reads the uninitialised new `t`.
      * SHADOWING: a name the lambda captures, re-declared between the lambda
        and a call. A capture binds at the lambda; an inlined copy binds at the
        call, so a declaration in between would be silently picked up instead.
    A reference parameter's address space is the argument's, found the way
    qualify_locals finds a pointer's; one it cannot tell is an error.
    Returns (body, {lambda: copies})."""
    done = {}
    # `const auto` included: matching from `auto` left the `const` glued to
    # whatever statement followed the removed lambda.
    head = re.compile(r'(?:\bconst\s+)?auto\s+(\w+)\s*=\s*\[&\]\s*\(([^()]*)\)\s*\{')
    start = 0
    while True:
        code = _blank(body)
        m = next((m for m in head.finditer(code, start)
                  if not re.search(r'\bauto\b', m.group(2))), None)
        if not m: break
        name = m.group(1)
        a = m.end() - 1; z = _close_brace(code, a)
        assert code[z + 1] == ';', '%s: lambda not terminated by `};`' % name
        params = [q.strip() for q in _split_args(m.group(2)) if q.strip()]
        pnames = [param_name(q) for q in params]
        inner = _rewrite_returns(body[a + 1:z], name)
        # the enclosing block: the lambda's scope ends where it does
        d, scope_end = 0, None
        for k in range(z + 2, len(code)):
            if code[k] == '{': d += 1
            elif code[k] == '}':
                if d == 0: scope_end = k; break
                d -= 1
        assert scope_end is not None, name
        fn = [(nm, ps, fa, fb) for nm, ps, fa, fb in function_spans(body) if fa <= m.start() < fb]
        assert len(fn) == 1, '%s: not inside exactly one function' % name
        tab = _symtab(fn[0][1], body[fn[0][2]:fn[0][3]], None, {})
        # the identifiers the body reads from the enclosing scope
        captures = _lambda_captures(_blank(inner), set(pnames))
        uses = [u for u in re.finditer(r'\b%s\b' % re.escape(name), code[z:scope_end])]
        out, i, n = body[:m.start()], z + 2, 0
        out += '/* %s: inlined at each call (portlib.inline_lambdas) */' % name
        for u in uses:
            c = z + u.start()
            cm = re.match(r'%s\s*\(' % re.escape(name), code[c:])
            assert cm, '%s is used other than as a call' % name
            pa = c + cm.end() - 1
            dd, pz = 0, pa
            while True:
                if code[pz] == '(': dd += 1
                elif code[pz] == ')':
                    dd -= 1
                    if dd == 0: break
                pz += 1
            semi = re.match(r'\s*;', code[pz + 1:])
            assert semi, '%s: a call whose value is used cannot be inlined' % name
            args = [x.strip() for x in call_args(body[pa + 1:pz])]
            assert len(args) == len(params), ('%s: called with %d arguments, declares %d'
                                              % (name, len(args), len(params)))
            for x in args:
                hit = [p for p in pnames if re.search(r'\b%s\b' % re.escape(p), _blank(x))]
                assert not hit, ('%s(%s): argument %r names lambda parameter %s -- inlined it'
                                 ' would initialise the parameter from itself'
                                 % (name, ', '.join(args), x, hit))
            # A declaration between the lambda and this call whose scope (over-
            # approximated, _scope_over) reaches the call would be what the
            # inlined copy binds.
            pcode = _blank_pp(code)
            for w, dpos, hdr in _declarations(pcode[z + 2:c]):
                if w in captures and _scope_over(
                        pcode, z + 2 + dpos, None if hdr is None else z + 2 + hdr, code) > c:
                    raise AssertionError(
                        '%s captures %s, which is re-declared at offset %d before the call at'
                        ' offset %d; inlined, the call would bind the new %s'
                        % (name, w, z + 2 + dpos, c, w))
            decls = []
            for q, x in zip(params, args):
                q = q.split('=', 1)[0].strip()
                if re.search(r'&', q) and not re.search(_SPACE, q):
                    sp = _base_space(x, tab, None, {})
                    if not sp and re.fullmatch(r'\w+', x) and re.search(
                            r'(?:^|[;{(]\s*)(?:const\s+)?(?!(?:return|else|case|goto|delete|throw)\b)[\w:<>]+\s+(?:\w+\s*(?:=\s*[^,;*&]+)?,\s*)*'
                            + x + r'\s*[=,;]', _blank(body[fn[0][2]:fn[0][3]]), re.M):
                        sp = 'thread'   # a later name in `T a = 0, b = 0;`, a non-pointer local
                    assert sp, '%s: cannot tell the address space of reference argument %r' % (name, x)
                    q = ('const %s %s' % (sp, q[6:])) if q.startswith('const ') else '%s %s' % (sp, q)
                decls.append('%s = (%s);' % (q, x))
            out += body[i:c] + 'do { /* %s(%s) */ %s%s} while (0);' % (
                name, ', '.join(args), ' '.join(decls), inner)
            i = pz + 1 + semi.end(); n += 1
        assert n, '%s is never called' % name
        body = out + body[i:]
        done[name] = done.get(name, 0) + n
        start = m.start()
    return body, done


_PURE_MASK_CALLS = ('__activemask', 'uint', 'uint32_t', 'unsigned')


def width_shuffles(body):
    """CUDA's WIDTH-limited shuffles, which MSL has no form of:
        __shfl_up_sync(m, v, d, w)  ->  cu_shfl_up_w(v, d, w, threadIdx.x & 31u)
        __shfl_sync(m, v, s, w)     ->  cu_shfl_idx_w(v, s, w, threadIdx.x & 31u)
    (cuda_msl_compat.h). The lane is passed in because MSL exposes it only as a
    kernel attribute; `threadIdx.x & 31u` is thread_index_in_simdgroup for the
    1-D threadgroups this tree launches (metal-probe/lanemap.metal), and
    thread_ids_to_helpers -- which must run AFTER this -- carries threadIdx
    into any helper the call sits in. The three-argument forms are untouched
    (compat macros); a four-argument __shfl_down_sync has no rewrite and is
    refused rather than left to a macro arity error.

    A 2-D threadgroup, where `threadIdx.x & 31u` would not be the lane, cannot
    reach this: cuda_msl_compat.h's cu_dim has only `x`, so threadIdx.y does
    not compile. The mask is dropped (the helper reads only the caller's own
    group, so CUDA's group mask is implied); it is asserted to be free of side
    effects, so dropping it cannot drop an effect.
    Returns (body, {form: count})."""
    counts = {}
    for cu, fn in (('__shfl_up_sync', 'cu_shfl_up_w'), ('__shfl_sync', 'cu_shfl_idx_w'),
                   ('__shfl_down_sync', None)):
        out, i, n = [], 0, 0
        code = _blank(body)
        for m in re.finditer(r'\b%s\s*\(' % cu, code):
            a = m.end() - 1; d, z = 0, a
            while True:
                if code[z] == '(': d += 1
                elif code[z] == ')':
                    d -= 1
                    if d == 0: break
                z += 1
            args = [x.strip() for x in call_args(body[a + 1:z])]
            if len(args) == 3: continue
            assert len(args) == 4 and fn, '%s with %d arguments has no MSL rewrite: %s' % (
                cu, len(args), body[m.start():z + 1])
            mk = _blank(args[0])
            # Side effects: increments, any assignment (`<<=`/`>>=` included --
            # the old lookbehind exempted them), and any call, templated or not,
            # except a few known to be pure. A false refusal is loud.
            calls = [c.group(1) for c in re.finditer(
                r'([A-Za-z_]\w*)\s*(?:<[^<>()]*>)?\s*\(', mk)]
            assert not (re.search(r'\+\+|--|<<=|>>=|(?<![=!<>])=(?!=)', mk) or
                        [c for c in calls if c not in _PURE_MASK_CALLS]), (
                '%s: mask %r may have a side effect, and the rewrite drops it' % (cu, args[0]))
            out.append(body[i:m.start()])
            out.append('%s(%s, %s, %s, threadIdx.x & 31u)' % (fn, args[1], args[2], args[3]))
            i = z + 1; n += 1
        out.append(body[i:]); body = ''.join(out)
        if n: counts[cu] = n
    return body, counts


IDS_NAMES = ('_tid', '_ntid', '_bid', '_lid', '_bdim', '_gdim')

def thread_ids_to_helpers(body):
    """CUDA reads threadIdx/blockIdx/blockDim/gridDim anywhere; MSL has them only
    as kernel parameters. Kernel bodies already receive them (CUDA_KERNEL_IDS);
    a HELPER that reads them -- or calls one that does -- now gets the same six
    parameters appended and every call to it passes them on. Closed over the
    call graph, so a helper three calls deep is reached too.
    Returns (body, [helper names])."""
    ids_re = re.compile(r'\b(threadIdx|blockIdx|blockDim|gridDim)\b')
    def spans():
        out = []
        for m in MSL_HELPER_HEAD.finditer(_blank(body)):
            if m.group(2).endswith('_body'): continue
            a = m.end() - 1
            out.append((m.group(2), m, a, _close_brace(body, a)))
        return out
    mask = _code_mask(body)
    sp = spans()
    code = lambda a, z: ''.join(c if mask[k] else ' ' for k, c in enumerate(body[a:z], a))
    texts = {}
    for nm, m, a, z in sp: texts.setdefault(nm, []).append(code(a, z))
    need = {nm for nm, ts in texts.items() if any(ids_re.search(t) for t in ts)}
    while True:
        more = {nm for nm, ts in texts.items() if nm not in need
                and any(re.search(r'\b%s\s*(?:<[^;(){}]*>)?\s*\(' % re.escape(c), t)
                        for t in ts for c in need)}
        if not more: break
        need |= more
    if not need: return body, []
    edits = []   # (pos, kind, payload)
    heads = set()
    for nm, m, a, z in sp:
        if nm not in need: continue
        heads.add(m.start(2))
        # FIRST, not last: a helper may end in defaulted parameters, and the
        # ids have no meaningful default
        plist = body[m.start(3):m.end(3)]
        sep = ', ' if plist.strip() else ''
        edits.append((m.start(3), 'ins', ', '.join('uint ' + x for x in IDS_NAMES) + sep))
        edits.append((a + 1, 'ins', '\n    CUDA_KERNEL_IDS'))
    for nm in need:
        for c in re.finditer(r'\b%s\s*(?:<[^;(){}]*>)?\s*\(' % re.escape(nm), body):
            if not mask[c.start()] or c.start() in heads: continue
            o = c.end() - 1; d = 0; j = o
            while True:
                if body[j] == '(': d += 1
                elif body[j] == ')':
                    d -= 1
                    if d == 0: break
                j += 1
            sep = ', ' if body[o + 1:j].strip() else ''
            edits.append((o + 1, 'ins', ', '.join(IDS_NAMES) + sep))
    for pos, _, txt in sorted(edits, key=lambda e: -e[0]):
        body = body[:pos] + txt + body[pos:]
    return body, sorted(need)


def lift_used_hd_functions(body, path):
    """bench.h's host+device inline functions, written as
        #ifdef __CUDACC__ / static __host__ __device__ __forceinline__ /
        #else / static inline / #endif / <ret> name(<scalars>) { ... }
    that the device body CALLS, copied as `static inline` by name. Pointer
    parameters are refused: they would need an address space chosen here."""
    src = open(path).read()
    pat = re.compile(r'#ifdef __CUDACC__\s*\n\s*static __host__ __device__ __forceinline__\s*\n'
                     r'\s*#else\s*\n\s*static inline\s*\n\s*#endif\s*\n'
                     r'([^\n{;]*?\b(\w+)\s*\(([^)]*)\)\s*)\{')
    mask = _code_mask(body)
    out, names = '', []
    for m in pat.finditer(src):
        nm = m.group(2)
        if not any(mask[c.start()] for c in re.finditer(r'\b%s\s*\(' % nm, body)): continue
        assert '*' not in m.group(3), '%s takes a pointer; lift it by hand' % nm
        z = _close_brace(src, m.end() - 1)
        out += 'static inline ' + m.group(1).strip() + '\n' + src[m.end() - 1:z + 1] + '\n\n'
        names.append(nm)
    return out, names


# ===========================================================================
# THE KERNEL EMITTER -- one copy for every generated .metal body.
# gen_bench_kernels.py and gen_td_metal.py each carried their own until the
# 2026-12-10 rebase, and they had already drifted: only the sieve copy knew
# the >31-argument tail, shared unions and scalars, or closure-derived
# instances. CLAUDE.md, Phase 3: "two copies of that transformation would
# drift, and a drifting transformation produces a file that compiles and
# computes something else."
# ===========================================================================
IDS = ['uint _tid [[thread_position_in_grid]]', 'uint _ntid [[threads_per_grid]]',
       'uint _bid [[threadgroup_position_in_grid]]', 'uint _lid [[thread_position_in_threadgroup]]',
       'uint _bdim [[threads_per_threadgroup]]', 'uint _gdim [[threadgroups_per_grid]]']
IDS_PLAIN = [x.split(' [[')[0] for x in IDS]
IDS_ARGS = list(IDS_NAMES)

MASK_DECL = """/* Optional buffer arguments: see metal/portlib.py, emit_kernels.
 * metal_rt supplies bit i = "kernel argument i is bound". */
constant uint mtl_bound_mask [[function_constant(0)]];
"""

def bound_name(i):
    return 'mtl_bound_%d' % i

def _split_params(s):
    out, cur, d = [], '', 0
    for ch in s:
        if ch in '(<[': d += 1
        if ch in ')>]': d -= 1
        if ch == ',' and d == 0: out.append(cur); cur = ''
        else: cur += ch
    out.append(cur); return out

def _bufparam(p, i, opt=()):
    p = p.strip()
    fc = (', function_constant(%s)' % bound_name(i)) if i in opt else ''
    if '*' in p: return 'device %s [[buffer(%d)%s]]' % (p, i, fc)
    return 'constant %s [[buffer(%d)%s]]' % (re.sub(r'(\w+)$', r'&\1', p), i, fc)

def _plainparam(p):
    p = p.strip()
    return ('device ' + p) if '*' in p else ('constant ' + re.sub(r'(\w+)$', r'&\1', p))

def _argname(p):
    return re.sub(r'.*?(\w+)\s*$', r'\1', p.strip().replace('*', ' '))


def mutated_scalar_params(params, inner):
    """Names of the non-pointer parameters the kernel body ASSIGNS to or takes
    the ADDRESS of. CUDA's by-value parameters are ordinary mutable locals
    (`if (dn) n = min(n, *dn);`); MSL binds a scalar as `constant T &`, which is
    read-only, and `&p` of it is a `constant` pointer no thread-space helper
    accepts (k_cofac's `mz_cmp<L>(&m, &lim2)`). Over-detection is harmless (a
    needless copy); a miss is a loud compile error."""
    code = _blank(inner)
    out = []
    for p in params:
        if '*' in p or '&' in p: continue
        nm = _argname(p)
        if re.search(r'(?<![.\w>])%s\s*(?:\.\w+|\[[^\]]*\])*\s*(?:[-+*/%%&|^]|<<|>>)?=(?!=)'
                     % re.escape(nm), code) \
                or re.search(r'&\s*\w+\s*=\s*%s\b' % re.escape(nm), code) \
                or re.search(r'(?<![.\w>])%s\s*(?:\+\+|--)|(?:\+\+|--)\s*%s\b'
                             % (re.escape(nm), re.escape(nm)), code) \
                or _address_taken(nm, code):
            out.append(nm)
    return out


def _address_taken(nm, code):
    """Is there a UNARY `&NAME` (or `&(NAME)`) in CODE? Binary `a & NAME`
    follows an operand (identifier, number, `)` or `]`); unary follows anything
    else -- or a keyword, or the `)` of a pointer cast."""
    for m in re.finditer(r'(?<!&)&(?!&)[\s(]*%s\b' % re.escape(nm), code):
        pre = code[:m.start()].rstrip()
        if not pre or not (pre[-1].isalnum() or pre[-1] in '_)]'):
            return True
        if re.search(r'\b(?:return|case|sizeof)$', pre):
            return True
        # `(const uint32_t *)&n`: a `)` that closes a CAST makes `&` unary
        if re.search(r'\(\s*[\w\s:<>,]*\*\s*\)$', pre):
            return True
    return False


def emit_kernels(body, K, tparams_all, optional_buffers):
    """Turn every CUDA kernel named in K ({name: (tparams|None, [inst tuples])},
    portlib.derive_K) into MSL. A plain kernel becomes a `kernel` function; a
    templated one becomes a `<name>_body` template plus one concrete wrapper per
    instance, named by inst_suffix -- the spelling mtlKernelName builds on the
    host. Returns (body, opt_indices, opt_seen).

    What a wrapper does that the body cannot:
      * declares the kernel's static shared memory (MSL forbids threadgroup
        declarations outside kernel functions) and passes it in;
      * forwards optional buffers through a local that is null when the
        function constant says the argument does not exist;
      * unpacks arguments 30.. from the tail struct (metal_rt.h, THE TAIL)."""
    opt_indices, opt_seen = set(), set()
    for name, (tparams, insts) in K.items():
        # A comment block can sit between `template <...>` and `__global__`
        # (k_apply has a long one), and between __global__ and void (k_fill_l1
        # carries the occupancy note there), so skip comments on both sides.
        COMMENT = r'(?:/\*.*?\*/\s*|//[^\n]*\n\s*)*'
        pre = (r'(?:template\s*<[^>]*>\s*' + COMMENT + r')?') if tparams else ''
        m = re.search(pre + r'__global__\s*' + COMMENT + r'\s*(?:void\s*)?'
                      + COMMENT + name + r'\s*\(', body, re.S)
        assert m, 'emit_kernels: no __global__ head for %s' % name
        a = body.index('(', m.end() - 1)
        d = 0; i = a
        while i < len(body):
            if body[i] == '(': d += 1
            elif body[i] == ')':
                d -= 1
                if d == 0: break
            i += 1
        # MSL has no default kernel argument -- every parameter is a binding the
        # dispatch must set -- so the default is dropped here and filled in at
        # the call site instead (portlib.pad_launch_defaults).
        params = [p.split('=', 1)[0].rstrip() for p in _split_params(body[a + 1:i])]
        brace = body.index('{', i)
        j = _close_brace(body, brace)
        end = j + 1
        inner = body[brace + 1:j]
        # `extern __shared__ T name[];` becomes a threadgroup buffer parameter
        smem = re.search(r'extern\s+__shared__\s+(\w+)\s+(\w+)\[\];', inner)
        smem_param = []
        if smem:
            inner = inner.replace(smem.group(0), '')
            smem_param = ['threadgroup %s *%s [[threadgroup(0)]]' % (smem.group(1), smem.group(2))]
            smem_plain = ['threadgroup %s *%s' % (smem.group(1), smem.group(2))]
            smem_args  = [smem.group(2)]
        else:
            smem_plain = []; smem_args = []
        # static __shared__ arrays are ordinary threadgroup declarations in MSL
        inner = re.sub(r'\b__shared__\s+', 'threadgroup ', inner)

        # A kernel that votes with __syncthreads_or needs the scratch word the
        # compat macro names. Declared as a one-element array so a plain kernel
        # and a templated one spell the call site identically.
        if '__syncthreads_or' in inner:
            inner = '    threadgroup uint _sync_or_flag[1];\n' + inner

        # MSL forbids a threadgroup declaration inside a non-kernel function, so
        # a templated kernel's static shared arrays move to the WRAPPER, which is
        # kernel-qualified, and the body takes pointers. Making them
        # [[threadgroup(n)]] PARAMETERS instead is the trap: a parameter is
        # zero-length unless the host sets its length, and these were static
        # __shared__ arrays in CUDA with no host involvement at all. That mistake
        # cost a band that ran to completion and produced 125 cofactorisation
        # candidates where the oracle has 1,851.
        tg_decls = re.findall(r'^\s*threadgroup\s+([\w<>]+)\s+(\w+)\[([^\]]+)\];\s*$',
                              inner, re.M)
        tg_params, tg_args, tg_decl_lines = [], [], []
        if tparams is not None and tg_decls:
            for ty, nm, dim in tg_decls:
                inner = re.sub(r'^\s*threadgroup\s+' + ty + r'\s+' + nm + r'\[[^\]]+\];\s*$',
                               '', inner, flags=re.M)
                tg_params.append('threadgroup %s *%s' % (ty, nm))
                tg_decl_lines.append('    threadgroup %s %s[%s];' % (ty, nm, dim))
                tg_args.append(nm)
        # The other two shapes MSL forbids in a body: a shared UNION/STRUCT
        # (k_apply_sparse's s_buf, sized by a template parameter) and a shared
        # SCALAR. The aggregate gets a named type templated like the kernel, so
        # the body can take it by reference and the wrapper declare its instance.
        tg_types = ''
        if tparams is not None:
            _tn = [tp.split()[-1] for tp in tparams]
            while True:
                um = re.search(r'^[ \t]*threadgroup\s+(union|struct)\s*\{', inner, re.M)
                if not um: break
                z = _close_brace(inner, um.end() - 1)
                tm = re.match(r'\s*(\w+)\s*;[ \t]*\n?', inner[z + 1:])
                assert tm, '%s: shared %s without a single declarator' % (name, um.group(1))
                nm = tm.group(1); tyn = '%s_%s_tg' % (name, nm)
                tg_types += ('template <%s>\n%s %s %s;\n\n'
                             % (', '.join(tparams), um.group(1), tyn, inner[um.end() - 1:z + 1]))
                inner = inner[:um.start()] + inner[z + 1 + tm.end():]
                targs = '%s<%s>' % (tyn, ', '.join(_tn))
                tg_params.append('threadgroup %s &%s' % (targs, nm))
                tg_decl_lines.append('    threadgroup %s %s;' % (targs, nm))
                tg_args.append(nm)
            for sm_ in list(re.finditer(r'^[ \t]*threadgroup\s+([\w:<>]+)\s+(\w+)\s*;[ \t]*\n',
                                        inner, re.M))[::-1]:
                ty, nm = sm_.group(1), sm_.group(2)
                inner = inner[:sm_.start()] + inner[sm_.end():]
                tg_params.append('threadgroup %s &%s' % (ty, nm))
                tg_decl_lines.append('    threadgroup %s %s;' % (ty, nm))
                tg_args.append(nm)
            assert not re.search(r'^[ \t]*threadgroup\b', inner, re.M), (
                '%s: a threadgroup declaration of a shape the hoister does not know is'
                ' left in the body' % name)

        assert tparams is not None or tail_struct(name, params) is None, (
            '%s is not templated and has more than 31 parameters; give the plain-kernel'
            ' path the tail too' % name)
        # A scalar parameter the body assigns to: CUDA's is a mutable copy, MSL's
        # `constant T &` is not. A plain kernel binds it as NAME_arg and copies it
        # into a local of the CUDA name; a _body template takes it BY VALUE, so
        # the wrapper's binding is copied at the call.
        mut = mutated_scalar_params(params, inner)
        if mut: print('  %s: mutable copies of scalar parameter(s) %s' % (name, ', '.join(mut)))
        if tparams is None:
            # An optional buffer of a PLAIN kernel has no wrapper to forward it,
            # so the kernel forwards it itself: the binding is NAME_arg, declared
            # under its function constant, and the body gets a local of the CUDA
            # name that is null when the argument does not exist -- the same
            # local the templated path builds in its wrapper, built in place.
            # (A function-constant argument may be NAMED only where it exists,
            # and the `if` makes the only reference conditional on it.)
            _names = [_argname(p) for p in params]
            _want = optional_buffers.get(name, ())
            if _want: opt_seen.add(name)
            for _w in _want:
                assert _w in _names, ('%s has no parameter named %s' % (name, _w))
                assert '*' in params[_names.index(_w)], (
                    '%s: optional %s is not a pointer' % (name, _w))
            opt = set(_names.index(w) for w in _want)
            opt_indices |= opt
            kp = []
            for k, p in enumerate(params):
                q = _bufparam(p, k, opt)
                if _argname(p) in mut:
                    q = re.sub(r'&(\w+)(\s*\[\[)', r'&\1_arg\2', q, count=1)
                if k in opt:
                    q, _nr = re.subn(r'\b(\w+)(\s*\[\[)', r'\1_arg\2', q, count=1)
                    assert _nr == 1, q
                kp.append(q)
            copies = ''.join('    %s = %s_arg;\n' % (p.strip(), _argname(p))
                             for p in params if _argname(p) in mut)
            for k in sorted(opt):
                pk = params[k].strip(); an = _argname(pk)
                copies += ('    device %s = nullptr;\n    if (%s) %s = %s_arg;\n'
                           % (pk, bound_name(k), an, an))
            head = 'kernel void %s(\n    %s)\n{\n    CUDA_KERNEL_IDS\n%s' % (
                name, ',\n    '.join(kp + smem_param + IDS), copies)
            newtext = head + inner + '}\n'
        else:
            head = tg_types + ('template <%s>\nstatic inline void %s_body(\n    %s)\n{\n    CUDA_KERNEL_IDS\n'
                    % (', '.join(tparams), name,
                       ',\n    '.join([(p.strip() if _argname(p) in mut else _plainparam(p))
                                         for p in params] + smem_plain
                                        + tg_params + IDS_PLAIN)))
            wrappers = []
            _names = [_argname(p) for p in params]
            _want = optional_buffers.get(name, ())
            opt_seen.add(name)
            for _w in _want:
                assert _w in _names, ('%s has no parameter named %s' % (name, _w))
            opt = set(_names.index(w) for w in _want)
            opt_indices |= opt
            args = [_argname(p) for p in params] + smem_args + tg_args + IDS_ARGS
            kps = [_bufparam(p, k, opt) for k, p in enumerate(params)] + smem_param + IDS
            # More than 31 parameters: 30.. travel as one struct (metal_rt.h, THE TAIL)
            _tail = tail_struct(name, params, [tp.split()[-1] for tp in tparams])
            tail_def = ''
            if _tail:
                _sname, tail_def, _tfields = _tail
                assert not any(k >= MTL_TAIL_INDEX for k in opt), (
                    '%s: an optional buffer falls in the tail, where it is a field, not'
                    ' a binding' % name)
                kps = (kps[:MTL_TAIL_INDEX]
                       + ['constant %s &_tail [[buffer(%d)]]' % (_sname, MTL_TAIL_INDEX)]
                       + kps[len(params):])
                args = (args[:MTL_TAIL_INDEX] + ['_tail.' + f for f in _tfields]
                        + args[len(params):])
                print('  %s: %d parameters, %d sent as a tail struct at buffer(%d)'
                      % (name, len(params), len(_tfields), MTL_TAIL_INDEX))
            decls = ('\n'.join(tg_decl_lines) + '\n') if tg_decl_lines else ''
            # A function-constant argument may be NAMED only where it exists, so
            # the forward goes through a local that is null when it does not.
            # The _body template is untouched: it still receives a possibly-null
            # pointer and still tests it.
            optdecl = ''
            for k in sorted(opt):
                pk = params[k].strip(); an = _argname(pk)
                optdecl += ('    device %s = nullptr;\n' % re.sub(r'(\w+)\s*$', an + '_opt', pk))
                optdecl += ('    if (%s) %s_opt = %s;\n' % (bound_name(k), an, an))
                args[k] = an + '_opt'
            # A wrapper is a concrete kernel, so a parameter declared with a
            # template TYPE has to be spelled with that instance's type.
            # Instances are the closure's FULL-arity decimal tuples; the suffix
            # is inst_suffix, and a bool parameter is spelled true/false in the
            # call (an integer to a bool non-type parameter is a narrowing
            # conversion a C++17 compiler is entitled to reject).
            tnames = [tp.split()[-1].strip() for tp in tparams]
            tbool = [tp.split()[0] == 'bool' for tp in tparams]
            for inst in insts:
                suffix, _ = inst_suffix(name, list(inst), tparams_all)
                vals = [('true' if v == '1' else 'false') if bl else v
                        for v, bl in zip(inst, tbool)]
                def subst(t, vals=vals):
                    for nm, v in zip(tnames, vals):
                        t = re.sub(r'\b' + nm + r'\b', v, t)
                    return t
                wrappers.append('kernel void %s_%s(\n    %s)\n{\n%s%s    %s_body<%s>(%s);\n}\n'
                                % (name, suffix,
                                   ',\n    '.join(subst(k) for k in kps),
                                   subst(decls), subst(optdecl),
                                   name, ', '.join(vals), ', '.join(args)))
            newtext = head + inner + '}\n\n' + tail_def + '\n'.join(wrappers)
        body = body[:m.start()] + newtext + body[end:]
    dead = sorted(set(optional_buffers) - opt_seen)
    assert not dead, (
        'OPTIONAL_BUFFERS names kernels this generator never emitted: %s.\n'
        'A renamed or removed kernel leaves the entry dead, its buffers stop being\n'
        'declared under a function constant, and a null binding comes back.'
        % ', '.join(dead))
    return body, opt_indices, opt_seen


def mask_decl(opt_indices):
    """The function-constant declarations every optional argument derives from.
    One uint from the host, booleans derived here, so a kernel never needs the
    host to know which constant indices it declares -- which matters because
    Metal REJECTS a constant value for an index a function does not declare."""
    assert opt_indices, 'no optional buffer was resolved -- emit_kernels did not run'
    return MASK_DECL + ''.join(
        'constant bool %s = (mtl_bound_mask & (1u << %d)) != 0;\n' % (bound_name(i), i)
        for i in sorted(opt_indices)) + '\n'


def counters64(body, names):
    """64-bit DIAGNOSTIC counters become uint32 pairs: Metal has no 64-bit
    atomics at all (Phase 0). Two little-endian uint32 words at one address ARE
    a little-endian uint64, so the host's 8-byte readback is unchanged. Sound
    only because nothing computes from them. The `(_opt|_arg)?` covers the names
    an optional-buffer wrapper forwards through -- `NAME_opt` (templated kernels)
    and the `NAME_arg` binding (plain kernels, third review) -- since `_` is a
    word character and a bare \\b would miss both. `atomicAdd(&NAME[i], v)`
    becomes `atomicAdd64(&NAME[2u * i], v)`. Returns (body, {name: sites}).
    By NAME across the whole text: a caller with an unrelated pointer of the same
    name elsewhere must pass only the kernels that own the counter."""
    hit = {}
    for c in names:
        # code only: a comment or string quoting the add is prose, and counting
        # it would let a missed real site hide behind it (fourth review)
        mask = _code_mask(body)
        n1 = n2 = 0
        def _ty(m, c=c):
            nonlocal n1
            if not mask[m.start()]: return m.group(0)
            n1 += 1
            return 'device uint32_t *' + m.group(1) + c + (m.group(2) or '')
        body = re.sub(r'device ulong \*( ?)' + c + r'(_opt|_arg)?\b', _ty, body)
        mask = _code_mask(body)
        def _ad(m, c=c):
            nonlocal n2
            if not mask[m.start()]: return m.group(0)
            n2 += 1
            return 'atomicAdd64(' + c + ','
        body = re.sub(r'\batomicAdd\(\s*' + c + r'\s*,', _ad, body)
        # the ELEMENT form, atomicAdd(&c[i], v): an element is now TWO words, so
        # the index doubles. Matching only the pointer form left any element add
        # resolving to compat's 32-bit atomicAdd through an implicit narrowing --
        # the wrong word and no carry, silently (third review, 2026-12-13).
        out, i, n3 = [], 0, 0
        mask = _code_mask(body)
        for m in re.finditer(r'\batomicAdd\(\s*&\s*' + c + r'\s*\[', body):
            if m.start() < i or not mask[m.start()]: continue
            z = _close_of_bracket(body, m.end() - 1)
            idx = body[m.end():z].strip()
            idx = idx if re.fullmatch(r'[\w.]+', idx) else '(%s)' % idx
            out.append(body[i:m.start()] + 'atomicAdd64(&%s[2u * %s]' % (c, idx))
            i = z + 1; n3 += 1
        body = ''.join(out) + body[i:]
        # Any add on the counter NOT in one of the two forms above -- `NAME + i`,
        # `atomicAdd (NAME, ..)`, `&(NAME[i])` -- would now resolve to compat's
        # 32-bit atomicAdd through an implicit narrowing, since the declaration
        # was retyped regardless: the wrong word and no carry, and MSL compiles
        # it without a diagnostic (measured). Refused instead (fourth review).
        res = re.search(r'\batomicAdd\s*\(\s*&?\s*\(?\s*%s(?:_opt|_arg)?\b' % c, _blank(body))
        assert not res, ('counters64: an add on %s in a form this cannot convert: %r'
                         % (c, body[res.start():res.start() + 60]))
        hit[c] = n1 + n2 + n3
    return body, hit


def _close_of_bracket(text, lb):
    """Index of the `]` matching the `[` at LB, counting () and [] (an index
    may call a function or index another array)."""
    d = 0
    for j in range(lb, len(text)):
        if text[j] in '([': d += 1
        elif text[j] in ')]':
            d -= 1
            if d == 0:
                assert text[j] == ']', 'unbalanced index at %d: %r' % (lb, text[lb:lb + 40])
                return j
    raise AssertionError('unterminated index at %d: %r' % (lb, text[lb:lb + 40]))


def ull_counters(src_body):
    """Names of the `unsigned long long *` parameters in CUDA device code --
    derived, so a counter upstream adds or removes needs no edit here. Each
    must be used ONLY as `atomicAdd(name, ...)` (or passed on, or tested for
    null): the uint32-pair emulation is eventually consistent, not atomic as a
    unit, so it is sound for a diagnostic counter and for nothing else."""
    code = _blank(src_body)
    names = sorted(set(re.findall(r'unsigned long long\s*\*\s*(?:__restrict\s+)?(\w+)', code)))
    for nm in names:
        for u in re.finditer(r'\b%s\b' % nm, code):
            pre = code[max(0, u.start() - 12):u.start()]
            post = code[u.end():u.end() + 3]
            ok = (re.search(r'atomicAdd\(\s*$', pre) or re.search(r'\*\s*(?:__restrict\s+)?$', pre)
                  or re.match(r'\s*[,)]', post) or re.match(r'\s*&&|\s*\)', post)
                  or re.search(r'if\s*\(\s*$', pre))
            if not ok:
                line = code[:u.start()].count('\n') + 1
                raise AssertionError('64-bit counter %s is used other than atomically at'
                                     ' line %d: %r' % (nm, line, code[u.start() - 30:u.end() + 20].strip()))
    return names


# ---- which kernel parameters can be null: derived, both ways ------------
# Metal has no unbound argument. A parameter the host may pass null for must be
# declared under a function constant (emit_kernels' optional_buffers), or the
# launch is undefined -- the validation layer aborts, and metal_rt now refuses
# it outright when the kernel reads the argument. So each generator's
# OPTIONAL_BUFFERS table must contain every parameter that CAN be null and
# should contain nothing else. Both sets are derived here from the CUDA sources
# (third review, 2026-12-13): the tables had been written from memory, and
# unified main's queue_record(nacc, NULL) path passed NULL to four td kernels
# whose table entries nobody had added.

def cuda_kernels(paths):
    """name -> {'params': [decl, ...], 'body': blanked body text, 'file': path}
    for every __global__ DEFINITION in PATHS (prototypes skipped). Anchored on
    the function name, as kernel_template_params is. A kernel defined twice
    (in two files) is refused."""
    out = {}
    for path in paths:
        raw = open(path).read()
        t = _blank(raw)
        for m in re.finditer(r'\bvoid\s+(\w+)\s*\(', t):
            lo = max(t.rfind(';', 0, m.start()), t.rfind('}', 0, m.start())) + 1
            if '__global__' not in t[lo:m.start()]:
                continue
            a = m.end() - 1
            b = _close_paren(t, a)
            ob = _skip_ws(t, b + 1)
            if t[ob] != '{':
                continue                       # a prototype
            z = _close_brace(t, ob)
            name = m.group(1)
            assert name not in out, 'kernel %s defined twice (%s, %s)' % (
                name, out[name]['file'], path)
            out[name] = {'params': [p.strip() for p in _split_args(_strip_comments(raw[a + 1:b]))
                                    if p.strip()],
                         'body': t[ob:z + 1], 'file': path}
    return out


def _launch_at(text, j):
    """Parse the launch whose `<<<` is at J in TEXT. Returns (e, base, targs,
    m, parts, a, b): callee start, callee name, template-argument list (or
    None), the `>>>` offset, the configuration parts, and the argument list's
    parentheses. The ONE launch parser: rewrite_launches and kernel_launches
    both use it."""
    k = j
    while k > 0 and text[k - 1].isspace(): k -= 1
    targs = None
    if text[k - 1] == '>':
        d = 0; lt = k - 1
        while lt >= 0:
            if text[lt] == '>': d += 1
            elif text[lt] == '<':
                d -= 1
                if d == 0: break
            lt -= 1
        targs = _split_args(text[lt + 1:k - 1]); k = lt
    e = k
    while e > 0 and (text[e - 1].isalnum() or text[e - 1] == '_'): e -= 1
    base = text[e:k]
    assert base, 'a launch with no callee at %d' % j
    # Scan to the closing >>>. The configuration can contain `->`
    # (S->apply_smem) and std::min<T>(...); at depth 0 a `>` closes
    # nothing and is an operator (`xmax >> log_region`).
    d = 0; m = j + 3
    while m < len(text):
        c = text[m]
        if c == '>' and text[m - 1] == '-':
            m += 1; continue
        if c in '<(': d += 1
        elif c in ')': d -= 1
        elif c == '>':
            if d == 0:
                if text[m:m + 3] == '>>>': break
            else:
                d -= 1
        m += 1
    assert text[m:m + 3] == '>>>', 'unterminated launch configuration at %d' % j
    parts = _split_args(text[j + 3:m])
    a = text.index('(', m); d = 0; b = a
    while b < len(text):
        if text[b] == '(': d += 1
        elif text[b] == ')':
            d -= 1
            if d == 0: break
        b += 1
    return e, base, targs, m, parts, a, b


_CTRL = {'if', 'for', 'while', 'switch', 'catch', 'return', 'sizeof', 'defined',
         'constexpr', 'alignof', 'decltype'}


def _enclosing_callable(t, pos):
    """The innermost function or lambda whose body encloses POS in blanked T:
    (kind, name, param text, body start, body end), kind 'func' or 'lambda'
    (name: the `auto NAME = [..]` it is stored in, or '' if none). None at
    file scope."""
    d, j = 0, pos - 1
    while j >= 0:
        c = t[j]
        if c == '}': d += 1
        elif c == '{':
            if d: d -= 1
            else:
                k = j - 1
                while k >= 0 and t[k].isspace(): k -= 1
                hm = re.search(r'(?:->\s*[\w:<>*&\s]+?|\bmutable|\bconst|\bnoexcept)\s*$', t[max(0, k - 80):k + 1])
                if hm and t[k] != ')':
                    k = max(0, k - 80) + hm.start() - 1
                    while k >= 0 and t[k].isspace(): k -= 1
                if k >= 0 and t[k] == ')':
                    dd, pa = 0, k
                    while pa >= 0:
                        if t[pa] == ')': dd += 1
                        elif t[pa] == '(':
                            dd -= 1
                            if dd == 0: break
                        pa -= 1
                    b = pa - 1
                    while b >= 0 and t[b].isspace(): b -= 1
                    if b >= 0 and t[b] == ']':
                        lm = re.search(r'\bauto\s+(?:const\s+)?(\w+)\s*=\s*\[[^\[\]]*$', t[max(0, b - 200):b])
                        return ('lambda', lm.group(1) if lm else '', t[pa + 1:k], j, _close_brace(t, j))
                    e = b + 1
                    while b >= 0 and (t[b].isalnum() or t[b] == '_'): b -= 1
                    nm = t[b + 1:e]
                    if nm and nm not in _CTRL:
                        return ('func', nm, t[pa + 1:k], j, _close_brace(t, j))
        j -= 1
    return None


def _call_sites(name, kind, scope, files):
    """(text, offset of `(`, file) for each call of NAME: a function anywhere
    in FILES (blanked texts), a lambda only after its own definition inside
    the function SCOPE=(text, start, end) that holds it. The definition's own
    parameter list is excluded."""
    if kind == 'lambda':
        t, a, z = scope
        for m in re.finditer(r'(?<![\w.>])%s\s*\(' % re.escape(name), t[a:z]):
            yield t, a + m.end() - 1
        return
    for t in files:
        for m in re.finditer(r'(?<![\w.>:])%s\s*(?:<[^;{}()]*?>)?\s*\(' % re.escape(name), t):
            pa = m.end() - 1
            nx = _skip_ws(t, _close_paren(t, pa) + 1)
            if re.match(r'(?:const\s*|noexcept\s*|->\s*[\w:<>*&\s]+?)?\{', t[nx:nx + 60]):
                continue                        # the definition (a `:` would be a ternary)
            pre = t[max(0, m.start() - 40):m.start()]
            if re.search(r'(?:\bstatic|\binline|\bint|\bvoid|\bauto|[*&])\s*$', pre):
                continue                        # a declaration
            yield t, pa


def _strip_casts(x):
    """X without enclosing parentheses and pointer casts: `(T *)(e)`,
    `static_cast<T *>(e)`, `reinterpret_cast<..>(e)`, `const_cast<..>(e)`."""
    while True:
        x = x.strip()
        y = x
        if x.startswith('(') and _close_paren(x, 0) == len(x) - 1:
            y = x[1:-1]
        else:
            cm = re.match(r'\((?:const\s+)?[\w:\s<>,]*\*[\s*const]*\)\s*', x)
            if cm and cm.end() < len(x):
                y = x[cm.end():]
            else:
                sm = re.match(r'(?:static|reinterpret|const)_cast\s*<', x)
                if sm:
                    lt = sm.end() - 1
                    gt = _close_of(x, lt)
                    pa = _skip_ws(x, gt + 1)
                    if pa < len(x) and x[pa] == '(' and _close_paren(x, pa) == len(x) - 1:
                        y = x[pa + 1:-1]
        if y == x:
            return x
        x = y


def null_expr(x):
    """True if the expression X is, or may be, a null pointer: a literal null
    (NULL, nullptr, 0, `{}`), possibly cast or parenthesised, or a
    conditional with such an arm."""
    x = _strip_casts(_blank(x))
    if re.fullmatch(r'NULL|nullptr|0[lLuU]*|\{\s*\}', x):
        return True
    d, q = 0, -1
    for i, c in enumerate(x):              # a top-level ?: splits into arms
        if c in '([{': d += 1
        elif c in ')]}': d -= 1
        elif c == '?' and d == 0 and q < 0: q = i
        elif c == ':' and d == 0 and q >= 0 and x[i - 1] != ':' and (i + 1 >= len(x) or x[i + 1] != ':'):
            return null_expr(x[q + 1:i]) or null_expr(x[i + 1:])
    return False


def null_tested(p, code):
    """True if blanked kernel CODE uses pointer P as a truth value: `if (p)`,
    `!p`, `p && ..`, `.. || p`, `p ? ..`, `p == nullptr`, `NULL != p`,
    `(p)` in a condition. A use as a value -- p[i], p->x, *p, an argument
    f(.., p) -- is not a test."""
    v = r'(?!\s*(?:\[|\.|->|\())'             # not indexed/dereferenced/called
    nd = r'(?<![\w.>\]*&])'                     # not *p, &p, a member, a longer name
    return bool(re.search('|'.join([
        r'\bif\s*\(\s*!?\s*\(?\s*%s\s*\)' % p,
        r'!\s*\(?\s*%s\b%s' % (p, v),
        r'(?:&&|\|\|)\s*\(?\s*%s\b%s' % (p, v),
        nd + r'%s\s*\)?\s*(?:&&|\|\||\?)' % p,
        nd + r'%s\s*[!=]=\s*(?:\(\s*[\w:\s]+\*\s*\)\s*)?(?:nullptr|NULL|0)\b' % p,
        r'\b(?:nullptr|NULL)\s*[!=]=\s*%s\b' % p,
        r'\bbool\s+\w+\s*=\s*!?\s*%s\s*;' % p]), code))


def _kernel_candidates(var, fn_body, t, kernels, depth=0):
    """Kernel names a kernel-POINTER variable VAR may hold, from its
    assignments in FN_BODY: kernel names on the right-hand side, or the kernel
    names a helper function on the right returns (pipe_apply_kern)."""
    out = set()
    for am in re.finditer(r'(?<![\w.>])%s\s*=(?!=)\s*([^;]+);' % re.escape(var), fn_body):
        rhs = am.group(1)
        ks = set(re.findall(r'\b(k_\w+)\b', rhs)) & set(kernels)
        if ks:
            out |= ks; continue
        cm = re.match(r'\s*(\w+)\s*(?:<[^()]*>)?\s*\(', rhs)
        if cm and depth < 2:
            fm = re.search(r'\b%s\s*\(' % cm.group(1) + r'[^;{}]*\)\s*\{', t)
            if fm:
                fb = t[fm.end() - 1:_close_brace(t, fm.end() - 1) + 1]
                out |= set(re.findall(r'\b(k_\w+)\b', fb)) & set(kernels)
    return out


def kernel_launches(paths, kernels):
    """Every launch in PATHS of a kernel in KERNELS (from cuda_kernels):
    yields dicts {file, kernels (candidate set), args (raw strings), fn}.
    A launch through a kernel-pointer variable is resolved to the kernels it
    may hold; one that cannot be resolved is yielded with an EMPTY candidate
    set, so a caller can refuse rather than skip it."""
    for path in paths:
        raw = open(path).read()
        t = _blank(raw)
        for lm in re.finditer('<<<', t):
            e, base, targs, m, parts, a, b = _launch_at(t, lm.start())
            fn = _enclosing_callable(t, lm.start())
            if base in kernels:
                cands = {base}
            else:
                cands = _kernel_candidates(base, t[fn[3]:fn[4]] if fn else '', t, kernels)
                pnames = [param_name(q) for q in _split_args(fn[2])] if fn else []
                if not cands and fn and fn[0] == 'func' and base in pnames:
                    # a kernel passed in as a function-pointer PARAMETER
                    # (run_device_cases): the kernels its callers pass
                    i = pnames.index(base)
                    for ct, pa in _call_sites(fn[1], 'func', None, [t]):
                        args = call_args(ct[pa + 1:_close_paren(ct, pa)])
                        if i < len(args):
                            cands |= set(re.findall(r'\b(k_\w+)\b', args[i])) & set(kernels)
            yield {'file': path, 'callee': base, 'kernels': cands, 'fn': fn, 'text': t,
                   'pos': lm.start(),
                   'args': [x.strip() for x in call_args(raw[a + 1:b].replace('\\\n', '\n'))]}


def _allocations(name, t, fs, fz):
    """Offsets in T[FS:FZ] of every allocation of NAME: a call whose name
    contains `alloc` taking `&NAME` (possibly cast) as its first argument."""
    return [fs + am.start() for am in re.finditer(
        r'\b\w*[Aa]lloc\w*\s*\(\s*(?:\([^()]*\)\s*)?&\s*%s\b' % re.escape(name), t[fs:fz])]


def _null_killed(name, t, fn, q, pos):
    """True if a null stored into NAME at Q cannot reach a launch at POS: an
    allocation of NAME lies in a block enclosing POS, before POS, and after Q
    -- or, for a store AFTER the launch (a loop-carried `x = NULL;` following
    a free), anywhere before POS in such a block, since the loop passes
    through it again. This is the declare-then-cudaMalloc idiom; a store the
    allocation does not dominate stays a possible null."""
    params, fs, fz = fn
    for a in _allocations(name, t, fs, pos):
        if _block_end(t, a) >= pos and (q > pos or a > q):
            return True
    return False


def _rhs_at(t, k):
    """The assigned expression starting at K: up to the first top-level `,`
    or `;` (a multi-declarator `T *a = NULL, *b = NULL;` is two stores), with
    any chained `x = y = ` prefix dropped."""
    d, e = 0, k
    while e < len(t):
        c = t[e]
        if c in '([{': d += 1
        elif c in ')]}':
            if d == 0: break
            d -= 1
        elif c in ',;' and d == 0: break
        e += 1
    rhs = t[k:e]
    while True:
        m = re.match(r'\s*[A-Za-z_]\w*\s*=(?!=)', rhs)
        if not m: return rhs
        rhs = rhs[m.end():]


def _may_be_null(x, t, pos, files, depth=0, seen=None):
    """True if expression X, evaluated at POS in blanked T, may be a null
    pointer: a null literal or conditional arm (null_expr), or an identifier
    some store in its enclosing function or lambda makes null (stores an
    allocation dominates excepted, _null_killed), or a parameter of that
    function or lambda whose default is null or that some CALLER passes a
    possibly-null value for -- followed through FILES, to depth 4."""
    if null_expr(x):
        return True
    xs = _blank(x).strip()
    if depth > 4 or not re.fullmatch(r'[A-Za-z_]\w*', xs):
        return False
    seen = seen if seen is not None else set()
    key = (id(t), pos, xs)
    if key in seen:
        return False
    seen.add(key)
    fn = _enclosing_callable(t, pos)
    if not fn:
        return False
    kind, name, params, fs, fz = fn
    for am in re.finditer(r'(?<![\w.>])%s\s*=(?!=)' % re.escape(xs), t[fs:fz]):
        q = fs + am.start()
        rhs = _rhs_at(t, fs + am.end())
        if null_expr(rhs):
            if not _null_killed(xs, t, (params, fs, fz), q, pos):
                return True
        elif _may_be_null(rhs, t, q, files, depth + 1, seen):
            return True
    ps = _split_args(params)
    if kind == 'lambda' and xs not in [param_name(p) for p in ps]:
        # not the lambda's own: a capture, so its value is the enclosing
        # function's at the point the lambda is defined (or later, by reference)
        if _may_be_null(xs, t, fs, files, depth + 1, seen):
            return True
    for i, p in enumerate(ps):
        if param_name(p) != xs:
            continue
        if '=' in p and null_expr(p.split('=', 1)[1]):
            return True
        if kind == 'lambda' and not name:
            return False                       # an anonymous lambda: callers unknown
        outer = _enclosing_callable(t, fs - 1) if kind == 'lambda' else None
        scope = (t, outer[3], outer[4]) if outer else (t, fs, len(t))
        for ct, pa in _call_sites(name, kind, scope, files):
            args = call_args(ct[pa + 1:_close_paren(ct, pa)])
            if i < len(args) and _may_be_null(args[i], ct, pa, files, depth + 1, seen):
                return True
    return False


def nullable_params(kernels, host_paths):
    """{kernel: {'tested': set, 'launch': set}} -- the pointer parameters each
    kernel tests for null in its body, and those some launch in HOST_PATHS may
    pass a null for (_may_be_null on the argument, or an omitted argument
    whose default is null). Also returns the launches that could not be
    resolved to a kernel (callee names), which a caller should refuse."""
    res = {k: {'tested': set(), 'launch': set()} for k in kernels}
    for k, kv in kernels.items():
        for p in kv['params']:
            if '*' in p.split('=', 1)[0] and null_tested(param_name(p), kv['body']):
                res[k]['tested'].add(param_name(p))
    files = [_blank(open(f).read()) for f in host_paths]
    unresolved = []
    for L in kernel_launches(host_paths, kernels):
        if not L['kernels']:
            unresolved.append('%s:%s' % (L['file'], L['callee']))
            continue
        t = files[host_paths.index(L['file'])]
        for k in L['kernels']:
            ps = kernels[k]['params']
            assert len(L['args']) <= len(ps), ('%s launched with %d arguments, declares %d (%s)'
                                               % (k, len(L['args']), len(ps), L['file']))
            for i, p in enumerate(ps):
                decl, _, dflt = p.partition('=')
                if '*' not in decl:
                    continue
                if i >= len(L['args']):
                    if dflt and null_expr(dflt):
                        res[k]['launch'].add(param_name(p))
                elif _may_be_null(L['args'][i], t, L['pos'], files):
                    res[k]['launch'].add(param_name(p))
    return res, unresolved


def check_optional_buffers(table, derived, kernels_emitted, allow_extra=None, params=None,
                           not_optional=None):
    """Assert TABLE (a generator's OPTIONAL_BUFFERS) equals what nullable_params
    derived, for every kernel this generator emits. ALLOW_EXTRA: {kernel:
    {param: reason}} for an entry the derivation cannot see (each must still
    be listed in TABLE, and must NOT be derivable -- a stale exemption fails)."""
    allow_extra = allow_extra or {}
    not_optional = not_optional or {}
    for k in sorted(kernels_emitted):
        need = derived[k]['tested'] | derived[k]['launch']
        # NOT OPTIONAL although the scan finds a null that can reach the
        # launch's argument. The scan is flow-insensitive and per kernel BASE
        # name, so it cannot see two things a reader can:
        #   GUARDED -- the host launches only once the buffer is allocated,
        #              under a flag the scan cannot follow (e.g. rs_on);
        #   UNREAD  -- null reaches only template instances that never touch
        #              the parameter (e.g. INDEX=false).
        # Either way the parameter must NOT be optional: psocheck builds every
        # optional kernel with all its optional buffers absent, and a touching
        # instance specialised against a constant null is a kernel that faults
        # by construction -- for an unconditional atomic, Apple's compiler
        # service crashes outright (k_record_scan npair, k_fill_atomic index;
        # psocheck, 2026-12-13). Left non-optional, a host path that DOES pass
        # null to a touching instance is refused by metal_rt, by name.
        # Each entry carries its reason (a verified host guard or template
        # parameter), must still be derived (else it is stale and is dropped),
        # and must not be body-tested (a tested parameter tolerates null, so
        # it is optional, not guarded).
        g = set(not_optional.get(k, {}))
        assert g <= derived[k]['launch'], ('%s: not_optional lists %s, which no launch may pass'
                                          ' null any more -- drop it' % (k, sorted(g - derived[k]['launch'])))
        assert not (g & derived[k]['tested']), ('%s: not_optional lists %s, which the body tests'
                                                ' for null -- that is optional'
                                                % (k, sorted(g & derived[k]['tested'])))
        assert not (g & set(table.get(k, ()))), ('%s: %s both not_optional and optional'
                                                 % (k, sorted(g & set(table.get(k, ())))))
        for prm, why in not_optional.get(k, {}).items():
            assert isinstance(why, str) and why.split(':')[0] in ('GUARDED', 'UNREAD'), (
                '%s.%s: a not_optional reason must start GUARDED: or UNREAD:' % (k, prm))
        need -= g
        if params and k in params and len(params[k]) > MTL_MAX_BUFFER_ARGS:
            # parameters MTL_TAIL_INDEX.. travel as fields of one struct (THE
            # TAIL), not as bindings: a null there is address 0, which the body
            # tests exactly as CUDA's does, and needs no function constant
            tail = set(param_name(p) for p in params[k][MTL_TAIL_INDEX:])
            need -= tail
            assert not (set(table.get(k, ())) & tail), (
                '%s: OPTIONAL_BUFFERS lists %s, which travel in the tail struct and are'
                ' not bindings' % (k, sorted(set(table.get(k, ())) & tail)))
        have = set(table.get(k, ()))
        extra = set(allow_extra.get(k, {}))
        assert need <= have, ('%s: %s may be null (body-tested %s, passed null by a launch %s)'
                              ' but OPTIONAL_BUFFERS does not list it'
                              % (k, sorted(need - have), sorted(derived[k]['tested']),
                                 sorted(derived[k]['launch'])))
        assert not (extra & need), ('%s: allow_extra lists %s, which the derivation now'
                                    ' finds; drop the exemption' % (k, sorted(extra & need)))
        assert have <= need | extra, ('%s: OPTIONAL_BUFFERS lists %s, which no body tests and'
                                      ' no launch passes null -- stale, or say why in allow_extra'
                                      % (k, sorted(have - need - extra)))
        # An exemption justifies a TABLE entry; without the entry it is a
        # justification for a fix that is no longer there, and reverting the
        # fix (dropping the table entry) would otherwise pass in silence --
        # exactly the member-null case the derivation cannot see.
        assert extra <= have, ('%s: allow_extra justifies %s, which OPTIONAL_BUFFERS no'
                               ' longer lists -- restore it or drop the exemption'
                               % (k, sorted(extra - have)))
    stale = sorted(k for k in table if k not in kernels_emitted)
    assert not stale, 'OPTIONAL_BUFFERS keys this generator does not emit: %s' % stale
    stale_x = sorted(k for k in allow_extra if k not in kernels_emitted)
    assert not stale_x, 'allow_extra keys this generator does not emit: %s' % stale_x


_NULLABLE_CACHE = {}

def derive_optional_buffers(table, emitted, allow_extra=None, srcdir='bench', not_optional=None):
    """The one call a generator makes: derive which parameters of the kernels
    it EMITS may be null, from every CUDA source in SRCDIR, and assert its
    OPTIONAL_BUFFERS TABLE matches (check_optional_buffers). Every source is
    scanned, not only the generator's own, because a kernel defined in one
    file is launched from others (k_td from pipeline.cuh and bench_kernels.cu).
    Refuses a launch it cannot resolve to a kernel. Returns a one-line
    summary for the generator to print."""
    import glob, os
    srcs = sorted(glob.glob(os.path.join(srcdir, '*.cu')) + glob.glob(os.path.join(srcdir, '*.cuh')))
    key = tuple(srcs)
    if key not in _NULLABLE_CACHE:
        kernels = cuda_kernels(srcs)
        derived, unresolved = nullable_params(kernels, srcs)
        assert not unresolved, ('launches whose kernel could not be resolved, so their null'
                                ' arguments cannot be checked: %s' % ', '.join(unresolved))
        _NULLABLE_CACHE[key] = (kernels, derived)
    kernels, derived = _NULLABLE_CACHE[key]
    missing = sorted(k for k in emitted if k not in kernels)
    assert not missing, 'emitted kernels with no CUDA definition in %s: %s' % (srcdir, missing)
    check_optional_buffers(table, derived, set(emitted), allow_extra,
                           {k: kernels[k]['params'] for k in emitted}, not_optional)
    stale = sorted(k for k in (not_optional or {}) if k not in emitted)
    assert not stale, 'not_optional keys this generator does not emit: %s' % stale
    nt = sum(len(derived[k]['tested']) for k in emitted)
    nl = sum(len(derived[k]['launch']) for k in emitted)
    return ('optional buffers derived for %d kernels: body-tested %d, may be passed null %d,'
            ' listed %d' % (len(emitted), nt, nl, sum(len(v) for v in table.values())))
