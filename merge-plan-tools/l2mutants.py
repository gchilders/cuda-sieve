#!/usr/bin/env python3
"""Single-instruction mutants of the L = 2 PTX chains in cofac_arith.cuh.

Each drops exactly one carry or borrow -- the class work/eomul/mutants.py was
built for, and the class random moduli do not catch.  multest must FAIL on
every one of them; a mutant that passes means the gate is not testing the
chain it is named for.

  l2mutants.py list                 -> one "index name" per line
  l2mutants.py <file> <i> <out>     -> write mutant i of <file> to <out>
"""
import sys

# (name, old, new, which occurrence inside the L = 2 region, 1-based)
MUT = [
 ("mul: h loses the odd chain's carry (loop reduce)",
  r'"addc.u32       %4, %4, 0;\n\t"', r'"add.u32        %4, %4, 0;\n\t"', 1),
 ("mul: position 2 loses the even chain's carry (first reduce)",
  '        ' + r'"addc.cc.u32    %3, %3, 0;\n\t"',
  '        ' + r'"add.cc.u32     %3, %3, 0;\n\t"', 1),
 ("mul: hi(a1*x) drops the incoming carry (row add)",
  r'"madc.hi.cc.u32 %3, %9, %11, %8;\n\t"',
  r'"mad.hi.cc.u32  %3, %9, %11, %8;\n\t"', 1),
 ("mul: the final collapse loses the carry into position 2",
  r'"addc.u32    %2, %6, 0;"', r'"add.u32     %2, %6, 0;"', 1),
 ("add_mod: the sum's carry-out word is always 0",
  r'"addc.u32    %2, 0, 0;"', r'"add.u32     %2, 0, 0;"', 1),
 ("half_mod: the (x + n) carry is dropped",
  r'"addc.u32    %2, 0, 0;"', r'"add.u32     %2, 0, 0;"', 2),
 ("sub_mod: the borrow mask is always 0",
  r'"subc.u32    %2, 0, 0;"', r'"sub.u32     %2, 0, 0;"', 1),
 ("sub_fast: the high word drops the borrow",
  r'"subc.u32    %1, %3, %5;"', r'"sub.u32     %1, %3, %5;"', 1),
]

if sys.argv[1] == "list":
    for i, m in enumerate(MUT):
        print("%d %s" % (i, m[0]))
    sys.exit(0)

src, idx, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
s = open(src).read()
lo = s.index("CF_FN void mz_mul<2>(")
hi = s.index("CF_FN void mz_mul<3>(")
assert lo < hi, "the L = 2 region is not where it should be"
name, old, new, nth = MUT[idx]
region = s[lo:hi]
n = region.count(old)
assert n >= nth, "mutant %d: %r appears %d times in the L = 2 region, wanted #%d" % (idx, old, n, nth)
pos = -1
for _ in range(nth):
    pos = region.index(old, pos + 1)
region = region[:pos] + new + region[pos + len(old):]
open(out, "w").write(s[:lo] + region + s[hi:])
print("mutant %d: %s" % (idx, name))
