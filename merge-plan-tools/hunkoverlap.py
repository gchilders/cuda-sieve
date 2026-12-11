#!/usr/bin/env python3
"""Why `git merge` is unsafe between two divergent forks of this tree.

MERGE_PLAN.md section 2 records a merge that produced no conflict marker and
silently redefined a field: Kyle changed `sl` from a slice id to a prime log,
we changed the shift it is packed with, and git took one line from each.  The
result compiled and wrote the wrong value.

A conflict is the SAFE case -- git stops and a human looks.  The dangerous
case is two edits close enough to be about the same code and far enough apart
that git merges both without comment.  This counts each kind.

Both diffs are taken against the common base, so the hunk line numbers are in
the same coordinate system and can be compared directly.

  python3 hunkoverlap.py <base> <ref-a> <ref-b> [near-lines]

e.g. python3 hunkoverlap.py fd8094f main kyle/main 25
"""
import re
import subprocess
import sys


def run(*args):
    p = subprocess.run(["git", *args], capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def changed_files(base, ref):
    return set(run("diff", "--name-only", f"{base}..{ref}").split())


def hunks(base, ref, path):
    """Line ranges this ref changed, in BASE coordinates."""
    out = run("diff", "-U0", f"{base}..{ref}", "--", path)
    r = []
    for line in out.splitlines():
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? ", line)
        if m:
            start, n = int(m.group(1)), int(m.group(2) or 1)
            # a pure insertion reports length 0 at the line it follows
            r.append((start, start + max(n, 1) - 1))
    return r


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    base, ra, rb = sys.argv[1:4]
    near = int(sys.argv[4]) if len(sys.argv) > 4 else 25

    both = sorted(changed_files(base, ra) & changed_files(base, rb))
    if not both:
        print("no file was changed on both sides")
        return 0

    print(f"base {base}   a={ra}   b={rb}   near={near} lines\n")
    print(f"{'file':34} {'a':>5} {'b':>5} {'conflict':>9} {'SILENT':>7}")
    tot_c = tot_s = 0
    silent = []
    for f in both:
        A, B = hunks(base, ra, f), hunks(base, rb, f)
        c = s = 0
        for aa, ab in A:
            for ba, bb in B:
                if aa <= bb and ba <= ab:
                    c += 1
                elif min(abs(ba - ab), abs(aa - bb)) <= near:
                    s += 1
                    silent.append((f, aa, ab, ba, bb))
        tot_c += c
        tot_s += s
        print(f"{f:34} {len(A):>5} {len(B):>5} {c:>9} {s:>7}")

    print(f"\n{tot_c} overlapping hunk pairs -- git CONFLICTS, a human looks")
    print(f"{tot_s} pairs within {near} lines but not overlapping -- git merges SILENTLY")
    if tot_s > tot_c:
        print(f"\nThe silent kind outnumbers the visible kind {tot_s / max(tot_c,1):.0f}:1.")
        print("Port, do not merge.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
