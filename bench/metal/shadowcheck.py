#!/usr/bin/env python3
"""shadowcheck: the SOUND check behind portlib's lambda inlining.

MSL has no lambdas, so portlib.inline_lambdas / inline_degree_lambdas paste a
`[&]` lambda's body at each call site.  A pasted body resolves every name it
uses AT THE CALL SITE, where CUDA resolved it where the lambda was DEFINED.
The two differ exactly when a declaration between the two hides a name the
body uses -- and then the generated kernel compiles and computes something
else.

portlib refuses the shapes it can see, but its declaration scanner is a
heuristic: two adversarial reviews (2026-12-13) produced direct-init
`T x(v);`, `decltype(...) x`, attributes, structured bindings, `if (T x = ...)
... else`, typedefs and macro-expanded declarations that it does not see.
The compiler sees all of them.  So this gate compiles each generated
translation unit with -Wshadow and classifies every warning:

  inside an inlined copy     -- a lambda parameter or local hiding a call-site
                                name.  It hid the same name in CUDA (where it
                                hid the capture), so it is benign.
  outside, no copy affected  -- ordinary shadowing in the upstream source,
                                same meaning on both compilers.  Benign.
  outside, a LATER copy in its scope uses the name, and the lambda was
  defined BEFORE the declaration (or outside its scope)
                             -- the pasted body now binds the inner
                                declaration.  FAIL.

plus two things -Wshadow does not report:

  * `T p = (p ...)` -- the parameter prologue of a copy initialising a
    parameter from a same-named argument reads itself: -Wuninitialized's
    "within its own initialization".  FAIL wherever it occurs.
  * a block-scope `typedef ... N;` / `using N = ...;` hiding a variable the
    copy uses (sizeof(N) changes meaning).  Checked textually, by the same
    scope rule as above.

Scopes are over-approximated (a declaration's scope is taken as its whole
enclosing block), so every approximation errs towards a FAIL, never a pass.
Any warning this script cannot place is itself a FAIL.

usage: shadowcheck.py LOG SOURCE...   (LOG is the compiler's stderr)
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import portlib as P  # noqa: E402  (the same blanking the inliner uses)

WARN = re.compile(r'^(?P<f>[^:\s][^:]*):(?P<l>\d+):(?P<c>\d+): warning: (?P<m>.*)$')
NOTE = re.compile(r'^(?P<f>[^:\s][^:]*):(?P<l>\d+):(?P<c>\d+): note: previous declaration is here')
COPY = re.compile(r'do \{ /\* (\w+)(?:\(|, degree \d+ \*/)')


def offset(text, line, col):
    """0-based offset of 1-based LINE:COL (clang columns count bytes; TEXT
    is read as latin-1, one character per byte)."""
    starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == '\n']
    return starts[line - 1] + col - 1


def enclosing_block_end(code, pos):
    """End offset of the innermost { } block containing POS (blanked code)."""
    d = 0
    for j in range(pos - 1, -1, -1):
        if code[j] == '}': d += 1
        elif code[j] == '{':
            if d == 0:
                return P._close_brace(code, j)
            d -= 1
    return len(code)


class Source:
    def __init__(self, path):
        self.path = path
        # latin-1 maps each BYTE to one character, so clang's byte columns
        # index this text directly (the sources carry UTF-8 in comments)
        self.text = open(path, encoding='latin-1').read()
        self.code = P._blank_pp(P._blank(self.text))
        # every inlined copy: (lambda name, start, end) -- end is the copy's `}`
        self.copies = []
        for m in COPY.finditer(self.text):
            if self.code[m.start()] != 'd':  # inside a blanked comment/string
                continue
            a = m.start() + 3
            assert self.text[a] == '{'
            self.copies.append((m.group(1), m.start(), P._close_brace(self.code, a)))
        # where each lambda was DEFINED: the marker the inliner leaves there
        self.defs = {}
        for m in re.finditer(r'/\* (\w+): inlined (?:at each call|per degree below)', self.text):
            self.defs.setdefault(m.group(1), []).append(m.start())

    def def_site(self, name, before):
        sites = [d for d in self.defs.get(name, []) if d < before]
        assert sites, '%s: no definition marker for lambda %s before offset %d' % (
            self.path, name, before)
        return sites[-1]

    def hazards(self, name, pos):
        """Copies that a declaration of NAME at POS would rebind."""
        end = enclosing_block_end(self.code, pos)
        out = []
        for lam, a, z in self.copies:
            if not (pos < a < end):
                continue
            if not re.search(r'(?<![\w.>])' + re.escape(name) + r'\b', self.code[a:z + 1]):
                continue
            d = self.def_site(lam, a)
            if pos <= d < end:
                continue  # defined inside the same scope, after it: same binding
            out.append((lam, a))
        return out

    def inside_copy(self, pos):
        return [c for c in self.copies if c[1] <= pos <= c[2]]

    def line_of(self, pos):
        return self.text.count('\n', 0, pos) + 1


def main(argv):
    log_path, paths = argv[1], argv[2:]
    srcs = {os.path.realpath(p): Source(p) for p in paths}
    assert srcs, 'no sources given'
    ncopies = sum(len(s.copies) for s in srcs.values())
    assert ncopies, 'no inlined copies found in %s -- the gate would be vacuous' % paths
    lines = open(log_path).read().splitlines()
    fails, benign_in, benign_out, other_files = [], 0, 0, 0
    for i, ln in enumerate(lines):
        m = WARN.match(ln)
        if not m:
            continue
        f = os.path.realpath(m.group('f'))
        msg = m.group('m')
        is_shadow = '[-Wshadow' in msg
        is_selfinit = 'within its own initialization' in msg
        if not (is_shadow or is_selfinit):
            continue
        if f not in srcs:
            # a shared header (td_msl.h, ...) -- no copies live there, so
            # shadowing in it cannot rebind a pasted body
            other_files += 1
            continue
        s = srcs[f]
        pos = offset(s.text, int(m.group('l')), int(m.group('c')))
        where = '%s:%s' % (s.path, m.group('l'))
        if is_selfinit:
            fails.append('%s: %s' % (where, msg))
            continue
        nm = re.match(r'\w+', s.text[pos:])
        if not nm:
            fails.append('%s: cannot read the declared name at column %s: %r'
                         % (where, m.group('c'), s.text[pos:pos + 30]))
            continue
        name = nm.group(0)
        if s.inside_copy(pos):
            benign_in += 1
            continue
        hz = s.hazards(name, pos)
        if hz:
            for lam, a in hz:
                fails.append('%s: `%s` hides the %s the inlined copy of %s at line %d '
                             'uses -- the pasted body now binds THIS one, where CUDA '
                             'bound the one the lambda saw' % (
                                 where, name, 'variable', lam, s.line_of(a)))
        else:
            benign_out += 1
    # typedef / using: invisible to -Wshadow
    for s in srcs.values():
        for m in re.finditer(r'\btypedef\b[^;{}]*?\b(\w+)\s*;|\busing\s+(\w+)\s*=', s.code):
            name = m.group(1) or m.group(2)
            if enclosing_block_end(s.code, m.start()) == len(s.code):
                continue  # file scope: visible where every lambda was defined too
            for lam, a in s.hazards(name, m.start()):
                fails.append('%s:%d: block-scope type `%s` hides a name the inlined '
                             'copy of %s at line %d uses' % (
                                 s.path, s.line_of(m.start()), name, lam, s.line_of(a)))
    print('shadowcheck: %d inlined copies in %d file(s); -Wshadow: %d inside a copy '
          '(benign), %d elsewhere touching no copy (benign), %d in shared headers'
          % (ncopies, len(srcs), benign_in, benign_out, other_files))
    if fails:
        for f in fails:
            print('FAIL  ' + f)
        print('shadowcheck: %d FAIL' % len(fails))
        return 1
    print('shadowcheck: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
