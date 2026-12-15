#!/bin/sh
# hipcheck.sh -- HIP-only gate for what main's gates stop covering once the
# HIP build's own defaults differ from main's. Run it after cofcheck,
# fillcheck, instcheck and calibcheck, from bench/, with the HIP binary:
#
#     sh hipcheck.sh [./bench_hip.exe]
#
# HIPCHECK_SECTIONS="2 3" runs only those sections (section 1 is the long
# one: a whole fillcheck, ~20 minutes on gfx1103).
#
# Three sections, each a gap that review found after the 2026-12-13 retune
# (CLAUDE.md, "HIP default retune after the 101cbfc sync"):
#
# 1. k_fill_s0_dyn. The HIP default is --no-fill-s0-dyn on the default fill
#    grid, and no gate script passes --fill-s0-dyn, so without this section
#    nothing runs that kernel at all. It re-runs fillcheck.sh unmodified,
#    with every --pipeline run forced to --fill-s0-dyn by a wrapper `bench`
#    in a scratch directory beside bench/ (so fillcheck's ../oracle paths
#    still resolve). fillcheck's own byte-identity checks then apply to it.
# 2. The --instances default, and auto's short-band rule. The default is auto
#    only in a per-thread-default-stream build (bench_main_hip.cpp keys it on
#    clang's HIP_API_PER_THREAD_DEFAULT_STREAM); a legacy-stream build, or a
#    ROCm that stopped defining that macro, defaults to 1, and instcheck's
#    "default on a short band" case passes either way. So this section first
#    requires --help to show [auto] as the default, then asks for auto by name
#    on a one-q band, which must say it ran one.
# 3. --sym in THIS binary. sym.c uses __int128, so the HIP build compiles it
#    with ROCm's clang-cl, not the compiler symcheck.sh's own build used.
#    --sym is on by default for symmetric polynomials, and its relations are
#    not byte-identical to --no-sym, so each arm is checked on its own with
#    --check-relations, and the default arm must report the shared sieve.
#
# fillcheck's c194-i16 job needs oracle/c194.roots1.m16; when that file is
# absent its base run fails, and that one failure is reported as SKIP.
set -u
REAL=${1:-./bench_hip.exe}
SECTIONS=" ${HIPCHECK_SECTIONS:-1 2 3} "
want() { case "$SECTIONS" in *" $1 "*) return 0 ;; esac; return 1; }
[ -x "$REAL" ] || { echo "hipcheck: no $REAL -- build it first"; exit 1; }
case "$REAL" in /*) ;; *) REAL="$(pwd)/$REAL" ;; esac
fail=0
pass() { printf 'PASS   %-40s %s\n' "$1" "$2"; }
bad()  { printf 'FAIL   %-40s %s\n' "$1" "$2"; fail=1; }
skip() { printf 'SKIP   %-40s %s\n' "$1" "$2"; }
TMP=$(mktemp -d) || exit 1
WD="$(cd .. && pwd)/.hipcheck.$$"
trap 'rm -rf "$TMP" "$WD"' EXIT INT TERM

# ---- 1. fillcheck with --fill-s0-dyn forced -------------------------------
if want 1; then
mkdir -p "$WD" || exit 1
cp fillcheck.sh "$WD/" || exit 1
cat > "$WD/bench" <<EOF
#!/bin/sh
case " \$* " in
    *" --pipeline "*) exec "$REAL" "\$@" --fill-s0-dyn ;;
    *)                exec "$REAL" "\$@" ;;
esac
EOF
chmod +x "$WD/bench"
# fillcheck keeps each run's output in its own temp dir, so first show that
# the flag really reaches the kernel on one of its slabbed jobs.
"$WD/bench" --pipeline --cofactor --poly ../oracle/input.job --fb1 ../oracle/c183.fb1 \
    --logI 15 --slab-j 4095 --qrange 130000000: --nq 1 \
    --relations "$TMP/s0.rel" > "$TMP/s0.out" 2>&1
if grep -q -- "--fill-s0-dyn: slabbed gated side-0 fill runs k_fill_s0_dyn" "$TMP/s0.out"; then
    pass "wrapper reaches k_fill_s0_dyn" "$(grep -o 'k_fill_s0_dyn ([^)]*)' "$TMP/s0.out" | head -1)"
else
    bad "wrapper reaches k_fill_s0_dyn" "banner missing"; grep -h -- "--fill-s0-dyn" "$TMP/s0.out"
fi
(cd "$WD" && sh fillcheck.sh) > "$TMP/fill.log" 2>&1
fst=$?
nok=$(grep -c '^  ok ' "$TMP/fill.log")
fails=$(grep -E '^ *FAIL' "$TMP/fill.log")
real_fails=""
if [ -n "$fails" ]; then
    real_fails=$(printf '%s\n' "$fails" | while read -r _ job what _; do
        if [ "$what" = base: ]; then
            files=$(grep "^$job|" fillcheck.sh | grep -oE '\.\./oracle/[^ ]+')
            missing=""
            for f in $files; do [ -f "$f" ] || missing="$missing $f"; done
            if [ -n "$missing" ]; then
                echo "SKIPPED $job:$missing" >&2; continue
            fi
        fi
        echo "FAIL $job $what"
    done 2>"$TMP/fill.skips")
fi
[ -s "$TMP/fill.skips" ] && skip "fillcheck --fill-s0-dyn: missing input" "$(tr '\n' ' ' < "$TMP/fill.skips")"
if [ -z "$real_fails" ] && [ "$nok" -gt 0 ]; then
    pass "fillcheck with --fill-s0-dyn forced" "$nok arms ok (exit $fst)"
else
    bad "fillcheck with --fill-s0-dyn forced" "$nok ok; $real_fails"
    grep -E 'FAIL' -A5 "$TMP/fill.log" | head -20
fi
fi

# ---- 2. the --instances default, and auto on a one-q band -----------------
if want 2; then
"$REAL" --help > "$TMP/help.out" 2>&1
if grep -q "keeps its N (NAME.instances) *\[auto\]" "$TMP/help.out"; then
    pass "--instances defaults to auto" "per-thread default stream build"
else
    bad "--instances defaults to auto" "--help shows another default (legacy-stream build?)"
    grep -A1 "keeps its N (NAME.instances)" "$TMP/help.out" | head -2
fi
"$REAL" --pipeline --cadofb ../oracle/c183.fb1 --poly ../oracle/c183.poly \
    --qrange 120000053:120000053 --cofactor --instances auto \
    --relations "$TMP/auto.rel" > "$TMP/auto.out" 2>&1
ast=$?
if [ $ast -eq 0 ] && grep -q "instances auto: 1 (.*too short for two" "$TMP/auto.out" &&
   [ ! -f "$TMP/auto.rel.instances" ] && ! grep -q "=== --instances" "$TMP/auto.out"; then
    pass "--instances auto, one-q band" "$(grep -o 'instances auto: 1[^)]*' "$TMP/auto.out" | head -1)"
else
    bad "--instances auto, one-q band" "exit $ast"; grep -i instances "$TMP/auto.out" | head -5
fi
fi

# ---- 3. --sym in this binary ----------------------------------------------
want 3 && for job in sym4e sym4r; do
    J=../oracle/sym/$job.job
    [ -f "$J" ] || { skip "--sym $job" "no $J"; continue; }
    # --region 13: a region must fit in one j-row at logI 13
    ARGS="--pipeline --poly $J --logI 13 --J 8192 --region 13 --sq-side 1 --qrange 2000000: --nq 10 --cofactor"
    # shellcheck disable=SC2086
    "$REAL" $ARGS --relations "$TMP/$job.sym.rel" > "$TMP/$job.sym.out" 2>&1; s1=$?
    # shellcheck disable=SC2086
    "$REAL" $ARGS --no-sym --relations "$TMP/$job.nosym.rel" > "$TMP/$job.nosym.out" 2>&1; s0=$?
    n1=$(grep -vc '^#' "$TMP/$job.sym.rel" 2>/dev/null); n0=$(grep -vc '^#' "$TMP/$job.nosym.rel" 2>/dev/null)
    "$REAL" --poly "$J" --check-relations "$TMP/$job.sym.rel" > "$TMP/$job.sym.chk" 2>&1; c1=$?
    "$REAL" --poly "$J" --check-relations "$TMP/$job.nosym.rel" > "$TMP/$job.nosym.chk" 2>&1; c0=$?
    if [ $s1 -eq 0 ] && [ $s0 -eq 0 ] && [ $c1 -eq 0 ] && [ $c0 -eq 0 ] &&
       [ "${n1:-0}" -gt 0 ] && [ "${n0:-0}" -gt 0 ] &&
       grep -q -- "--sym: .*algebraic polynomial -- one algebraic" "$TMP/$job.sym.out"; then
        pass "--sym $job" "sym $n1 / no-sym $n0 relations, all verified"
    else
        bad "--sym $job" "exit $s1/$s0, check $c1/$c0, rels ${n1:-0}/${n0:-0}"
        grep -h -- "--sym" "$TMP/$job.sym.out" | head -3
        tail -n 3 "$TMP/$job.sym.out" "$TMP/$job.sym.chk" "$TMP/$job.nosym.chk"
    fi
done

[ $fail -eq 0 ] && echo "hipcheck: passed" || echo "hipcheck: FAILED"
exit $fail
