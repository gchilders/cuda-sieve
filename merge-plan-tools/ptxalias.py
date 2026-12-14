#!/usr/bin/env python3
"""Stand-in for work/earlyclobber/aliascheck.py, which is not in this tree.

The blocks in cofac_arith.cuh declare their outputs "=r", not "=&r" (nvcc
rejects the early-clobber "&").  That is safe only if nvcc never gives an
output the same virtual register as an input the block reads AFTER writing
that output.  This reads the generated PTX, finds every inline-asm block, and
reports any block whose written registers intersect the registers it reads
from a later instruction without having written them first.
"""
import re, sys

reg = re.compile(r'%[a-z]+\d+')
start = re.compile(r'^\s*//\s*begin inline asm\s*$')
end   = re.compile(r'^\s*//\s*end inline asm\s*$')

lines = open(sys.argv[1]).read().splitlines()
blocks, cur, inside = [], [], False
for i, l in enumerate(lines):
    if start.match(l): inside, cur, first = True, [], i + 1; continue
    if end.match(l):
        if inside and cur: blocks.append((first, cur))
        inside = False; continue
    if inside and l.strip(): cur.append(l.strip())

bad = 0
for first, b in blocks:
    written = set()
    for ins in b:
        rs = reg.findall(ins)
        if not rs: continue
        dst, srcs = rs[0], rs[1:]
        for s in srcs:
            if s in written and s != dst:
                print("line %d: %s reads %s, written earlier in the same block" % (first, ins, s))
                bad += 1
        written.add(dst)
print("%d inline-asm blocks, %d suspicious reads" % (len(blocks), bad))
sys.exit(1 if bad else 0)
