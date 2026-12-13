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
    call = re.compile(r'mtlKernelName\("(\w+)", \{([^{}]*)\}\)')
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
                assert targs is None, '%s is not templated' % base
                out.append('MTL_LAUNCH(%s, %s, %s, %s, %s, %s)'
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
    t = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group(0).count('\n'), t, flags=re.S)
    return re.sub(r'//[^\n]*', '', t)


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


def pad_launch_defaults(text, sigs, allow_unresolved=()):
    """Append each launch's omitted trailing arguments. Returns (text, n, bad)."""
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
    return re.sub(r'.*?(\w+)\s*(\[[^\]]*\])?\s*$', r'\1', p.replace('*', ' ').strip())


def call_args(s):
    """Call arguments, split on PARENTHESES only: in an argument a `>>` is a
    shift, and a splitter that counts <> as brackets lets one swallow every
    comma after it (fill_rows_warp's first argument did)."""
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
    x = re.sub(r'\(\s*(?:const\s+)?[\w:]+\s*\*\s*(?:const\s*)?\)', '', expr).strip()
    x = x.lstrip('&( ').strip()
    if x in ('nullptr', 'NULL', '0') or not x: return None
    m = re.match(r'\w+', x)
    if not m: return None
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
        pat = re.compile(r'((?:^\s*|[;{]\s*))((?:const\s+)?)([\w:]+)(\s*\*\s*(?:const\s+)?)(\w+)(\s*=\s*)([^;]+;)', re.M)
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
        for m in re.finditer(r'^[ \t]*#[ \t]*define[ \t]+([A-Z_][A-Z0-9_]*)[ \t]+([^\n]*?)[ \t]*(?:/\*.*?\*/)?[ \t]*$',
                             open(path).read(), re.M):
            val = re.sub(r'//.*$', '', m.group(2)).strip()
            if val and '\\' not in val and '"' not in val and m.group(1) not in defs:
                defs[m.group(1)] = val
    have = set(re.findall(r'#\s*define\s+([A-Za-z_]\w*)', already))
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
    LAMBDA -- becomes `break;`. That is only the same thing when the return is
    not inside a loop or switch of the lambda's own, so that is asserted.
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
        inner = body[a + 1:z]
        # every return must be outside any loop/switch of the lambda's own
        for r in re.finditer(r'\breturn\b', inner):
            assert inner[r.end():].lstrip().startswith(';'), (
                '%s: a value-returning lambda cannot be inlined' % name)
            depth_heads, st = [], []
            for k in range(r.start()):
                c = inner[k]
                if c == '{':
                    h = inner[max(inner.rfind(';', 0, k), inner.rfind('}', 0, k),
                                  inner.rfind('{', 0, k)) + 1:k]
                    st.append(h)
                elif c == '}': st.pop()
            bad = [h for h in st if re.search(r'\b(for|while|switch|do)\b', h)]
            assert not bad, ('%s: a `return` inside a loop/switch of the lambda'
                             ' cannot become `break`' % name)
        inner = re.sub(r'\breturn\s*;', 'break;', inner)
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
        if tparams is None:
            assert name not in optional_buffers, (
                '%s is not templated, so it has no wrapper to forward an optional'
                ' buffer through; give it one or drop the entry' % name)
            head = 'kernel void %s(\n    %s)\n{\n    CUDA_KERNEL_IDS\n' % (
                name, ',\n    '.join([_bufparam(p, k) for k, p in enumerate(params)]
                                     + smem_param + IDS))
            newtext = head + inner + '}\n'
        else:
            head = tg_types + ('template <%s>\nstatic inline void %s_body(\n    %s)\n{\n    CUDA_KERNEL_IDS\n'
                    % (', '.join(tparams), name,
                       ',\n    '.join([_plainparam(p) for p in params] + smem_plain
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
    only because nothing computes from them. The `(_opt)?` covers the local an
    optional-buffer wrapper forwards through (`_` is a word character, so a bare
    \\b would miss it). Returns (body, {name: sites})."""
    hit = {}
    for c in names:
        body, n1 = re.subn(r'device ulong \*( ?)' + c + r'(_opt)?\b',
                           lambda m, c=c: 'device uint32_t *' + m.group(1) + c + (m.group(2) or ''),
                           body)
        body, n2 = re.subn(r'\batomicAdd\(\s*' + c + r'\s*,', 'atomicAdd64(' + c + ',', body)
        hit[c] = n1 + n2
    return body, hit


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
