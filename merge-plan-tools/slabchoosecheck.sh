#!/bin/bash
# Item 8's GPU gate: the free-VRAM slab chooser.
#
# GEOMETRY MATTERS AND IS THE WHOLE REASON THIS IS c143 AT logI 16.
# The chooser can only act on a plan that is ALREADY SLABBED -- it raises
# SLAB_PERF_REGIONS, which raises jmax, which is capped at J.  c183 at logI 15
# has area 2^29 against a 2^30 split trigger, so its plan is a single slab and
# the chooser has nothing to up-size: that arm would compare two identical
# plans and report PASS while testing nothing.  c143 at logI 16 is 4 slabs of
# 8192 rows by default, and its small factor base (alim 18M) leaves room on a
# mid-sized card for the up-sized plan to fit.  Any up-size passes 2: the 2x
# rung counts as well as the 4x one.
#
# Asserts, in order:
#   0  the chooser is OFF unless --slab-vram asks for it.  That is the
#      default this port ships: the up-size costs 37% of wall on a V100 and
#      56% on an A10 with identical relations.  A silent default-on is the
#      regression this assertion exists to catch.
#   1  under --slab-vram it ran and SAID what it did (a silent run proves
#      nothing)
#   2  it actually up-sized                  (else VACUOUS, not PASS)
#   3  the default reproduces the pre-change plan, against a control binary
#      built from the parent commit
#   4  the relations are byte-identical between the two plans
#   5  the chooser does NOT up-size an unslabbed plan (c183, logI 15)
#   6  the PIPE_RC_NOVRAM retry runs and the band still finishes
#
# bench.pre is built from the commit BEFORE the chooser (1c6a9d4), which has
# no slab policy flag at all -- the old policy is simply what it does.  So it
# is run bare, and that is the point of assertion 3: HEAD's default must be
# that binary's only behaviour, plan and relation file alike.
#
# No --fb1: the factor base is generated on the GPU at start-up, which is how
# a field task runs and removes the oracle file from the dependency.
set -u
cd /tmp/bench || exit 2
J=../oracle/c143.job
NQ=${NQ:-4}
Q0=${Q0:-2200000}
COMMON="--pipeline --cofactor --poly $J --lambda0 1.905 --lambda1 1.94 --logI 16 --qrange $Q0: --nq $NQ"
pass=0; fail=0; vac=0
ok(){ echo "PASS   $*"; pass=$((pass+1)); }
no(){ echo "FAIL   $*"; fail=$((fail+1)); }
vc(){ echo "VACUOUS $*"; vac=$((vac+1)); }
rows(){ grep "j-slabbing" "$1" | grep -o "up to [0-9]* rows/slab" | head -1 | tr -dc 0-9; }

echo "=== gpu ==="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo; echo "=== A: --slab-vram (chooser live) ==="
./bench $COMMON --slab-vram --relations /tmp/A.rel > /tmp/A.log 2>&1; ea=$?
grep -E "slab size from VRAM|j-slabbing|total relations" /tmp/A.log | head -6

echo; echo "=== B: the default ==="
./bench $COMMON --relations /tmp/B.rel > /tmp/B.log 2>&1; eb=$?
grep -E "slab size from VRAM|j-slabbing|total relations" /tmp/B.log | head -6

# 1 ------------------------------------------------------------------
if grep -q "slab size from VRAM:" /tmp/A.log; then
    ok "the chooser reported its decision"
else
    no "no 'slab size from VRAM' line under --slab-vram"
fi
if grep -q "slab size from VRAM:" /tmp/B.log; then
    no "THE CHOOSER IS ON BY DEFAULT -- it must need --slab-vram"
else
    ok "the chooser is off by default"
fi

# 2 ------------------------------------------------------------------
ja=$(rows /tmp/A.log); jb=$(rows /tmp/B.log)
[ -z "$ja" ] && ja=unslabbed
[ -z "$jb" ] && jb=0
echo "rows/slab: --slab-vram=$ja  default=$jb"
if grep -q "keeping it" /tmp/A.log; then
    vc "the chooser kept the default on this card: 2 and 4 compare identical plans"
elif [ "$ja" = unslabbed ] && [ "$jb" != 0 ]; then
    ok "the chooser up-sized to a single unslabbed plan (from $jb rows)"
elif [ "$ja" -gt "$jb" ] 2>/dev/null; then
    ok "the chooser up-sized the slab ($jb -> $ja rows)"
else
    no "the chooser claims to have up-sized but the plans match ($ja vs $jb)"
fi

# 3 ------------------------------------------------------------------
if [ -x ./bench.pre ]; then
    ./bench.pre $COMMON --relations /tmp/C.rel > /tmp/C.log 2>&1; ec=$?
    jc=$(rows /tmp/C.log); [ -z "$jc" ] && jc=unslabbed
    echo "pre-change build: $jc rows/slab, exit $ec"
    if [ "$jc" = "$jb" ]; then
        ok "the default reproduces the pre-change plan ($jc rows/slab)"
    else
        no "default plan $jb, pre-change build $jc"
    fi
    if [ -s /tmp/B.rel ] && cmp -s /tmp/B.rel /tmp/C.rel; then
        ok "the default is byte-identical to the pre-change build"
    else
        no "the default differs from the pre-change build"
    fi
else
    no "no control binary ./bench.pre"
fi

# 4 ------------------------------------------------------------------
echo "exit codes: A=$ea B=$eb"
if [ $ea -ne 0 ] || [ $eb -ne 0 ]; then
    no "a band did not exit 0 (A=$ea B=$eb)"
elif [ ! -s /tmp/A.rel ] || [ ! -s /tmp/B.rel ]; then
    no "a band wrote no relations"
elif cmp -s /tmp/A.rel /tmp/B.rel; then
    ok "relations byte-identical across the two slab plans ($(wc -l < /tmp/A.rel) lines)"
else
    no "relations DIFFER between the chosen and the fixed slab plan"
fi

# 5 ------------------------------------------------------------------
echo; echo "=== E: unslabbed plan, c183 logI 15 (the chooser must not act) ==="
./bench --pipeline --cofactor --poly ../oracle/c183.poly --logI 15 \
        --slab-vram --qrange 120000000: --nq 1 > /tmp/E.log 2>&1; ee=$?
grep -E "slab size from VRAM|j-slabbing|total relations" /tmp/E.log | head -4
if grep -q "j-slabbing" /tmp/E.log; then
    vc "c183 logI 15 is slabbed here after all; 5 tests nothing"
elif grep -q "keeping it" /tmp/E.log && [ $ee -eq 0 ]; then
    ok "the chooser left the unslabbed plan alone (exit 0)"
elif grep -q "slab size from VRAM" /tmp/E.log; then
    no "the chooser up-sized a plan that was already one slab"
else
    no "no chooser line at all on the unslabbed run (exit $ee)"
fi

# 6 ------------------------------------------------------------------
echo; echo "=== D: forced PIPE_RC_NOVRAM (no --relations: pricing build) ==="
if [ -x ./bench.novram ]; then
    ./bench.novram $COMMON --slab-vram --nq 1 > /tmp/D.log 2>&1; ed=$?
    grep -E "forcing PIPE_RC_NOVRAM|no longer fits|j-slabbing|total relations" /tmp/D.log | head -5
    if grep -q "retrying at the default" /tmp/D.log && [ $ed -eq 0 ]; then
        ok "the NOVRAM retry ran and the band still finished (exit 0)"
    else
        no "forced NOVRAM did not retry cleanly (exit $ed)"
    fi
else
    no "no ./bench.novram"
fi

echo; echo "### done; $pass PASS, $fail FAIL, $vac VACUOUS"
exit $(( fail > 0 ))
