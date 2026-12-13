#!/bin/sh
# calibcheck.sh -- the startup slab calibration (slabcal.cuh) on this card.
#
#   make calibcheck              (from bench/, after make)
#   BENCH=./bench NQ=12 sh calibcheck.sh
#
# Which plan calibration picks depends on the card -- that is the point of it
# -- so this gate asserts what must hold on EVERY card, never a slab count:
#
#   1. a calibrated run says what it measured, exactly once, and the band then
#      runs the plan it reported ("slab-calib: N rows/slab" against the
#      j-slabbing line and the tuned-plan line);
#   2. the probe bands are silent on stdout -- one "=== pipeline:" banner and
#      one band summary, the real band's -- because scripts grep this output
#      and a probe's lines describe a plan the band does not run (tune.sh
#      decides --slab-fill-ahead eligibility from one of them);
#   3. --no-slab-calib and --slab-j each turn it off completely;
#   4. --slab-j at the calibrated plan runs the identical plan;
#   5. all four runs emit the SAME relation file, byte for byte: the slab plan
#      moves work, never results.
#
# Measured control for 2: the build before the probes' stdout was muted
# printed every probe's banner (a T4 calibrated run's log was 251 lines
# against 129 with --no-slab-calib), which assertion 2 fails.
set -u
BENCH=${BENCH:-./bench}
NQ=${NQ:-12}
[ -x "$BENCH" ] || { echo "calibcheck: no $BENCH -- run make first"; exit 2; }
"$BENCH" --help 2>/dev/null | grep -q -- '--no-slab-calib' ||
    { echo "calibcheck: $BENCH has no --no-slab-calib, so no calibration to check"; exit 2; }
[ -s ../oracle/c183.fb1 ] || { echo "calibcheck: no ../oracle/c183.fb1 (see the oracle manifest)"; exit 2; }
O=${OUT:-$(mktemp -d)}; mkdir -p "$O"
JOB="--pipeline --cofactor --poly ../oracle/input.job --fb1 ../oracle/c183.fb1 --logI 15 --qrange 120000000: --nq $NQ"
checks=0; fails=0
ok()  { checks=$((checks + 1)); echo "  ok   $*"; }
bad() { checks=$((checks + 1)); fails=$((fails + 1)); echo "  FAIL $*"; }
cnt() { grep -c -- "$2" "$O/$1.out"; }
run() {
  nm=$1; shift
  # shellcheck disable=SC2086
  "$BENCH" $JOB "$@" --relations "$O/$nm.rel" > "$O/$nm.out" 2>&1; rc=$?
  [ $rc -eq 0 ] && ok "$nm: exit 0, $(wc -l < "$O/$nm.rel") relations" ||
      bad "$nm: bench exited $rc (see $O/$nm.out)"
}

echo "== calibrated (the default)"
run calib
n=$(cnt calib '^  slab calibration: walking down'); [ "$n" = 1 ] && ok "calib: one walk" || bad "calib: $n walks, want 1"
n=$(grep -cE '^  slab calibration: (keeping|[0-9]+ rows/slab)' "$O/calib.out")
[ "$n" = 1 ] && ok "calib: one result line" || bad "calib: $n result lines, want 1"
N=$(sed -n 's/^slab-calib: \([0-9][0-9]*\) rows\/slab$/\1/p' "$O/calib.out")
[ "$(echo "$N" | grep -c .)" = 1 ] && ok "calib: one slab-calib line, $N rows/slab" ||
    bad "calib: slab-calib lines: '$N', want exactly one"
n=$(cnt calib '^=== pipeline:'); [ "$n" = 1 ] && ok "calib: one pipeline banner (probes silent)" ||
    bad "calib: $n pipeline banners, want 1 -- a probe band is printing on stdout"
n=$(cnt calib '^ *--- band of'); [ "$n" = 1 ] && ok "calib: one band summary" ||
    bad "calib: $n band summaries, want 1"
NS=$(sed -n 's/^tuned-plan: \([0-9][0-9]*\) slab.*/\1/p' "$O/calib.out" | head -1)
JR=$(sed -n 's/^  j-slabbing: [0-9]* slabs*, up to \([0-9][0-9]*\) rows\/slab.*/\1/p' "$O/calib.out" | head -1)
if grep -q '^  slab calibration: keeping' "$O/calib.out"; then
  # The default kept: a one-slab plan prints no j-slabbing line at all, and
  # a multi-slab default must not claim to have been measured.
  hasm=$(cnt calib 'measured on this card at startup')
  [ "$hasm" = 0 ] && ok "calib: default kept, and not reported as measured" ||
      bad "calib: default kept, but the j-slabbing line says measured"
else
  [ "$JR" = "$N" ] && ok "calib: the band runs the reported plan ($JR rows/slab)" ||
      bad "calib: slab-calib says $N rows/slab, the band ran ${JR:-?}"
  grep -q 'measured on this card at startup' "$O/calib.out" &&
      ok "calib: the j-slabbing line says the plan was measured" ||
      bad "calib: the j-slabbing line does not say the plan was measured"
fi

echo "== --no-slab-calib"
run nocal --no-slab-calib
n=$(cnt nocal 'slab calibration\|^slab-calib:'); [ "$n" = 0 ] && ok "nocal: no calibration" ||
    bad "nocal: $n calibration lines, want 0"

echo "== --slab-j at the calibrated plan"
if [ -n "$N" ]; then
  run pinned --slab-j "$N"
  n=$(cnt pinned 'slab calibration\|^slab-calib:'); [ "$n" = 0 ] && ok "pinned: no calibration" ||
      bad "pinned: $n calibration lines, want 0"
  NP=$(sed -n 's/^tuned-plan: \([0-9][0-9]*\) slab.*/\1/p' "$O/pinned.out" | head -1)
  [ -n "$NS" ] && [ "$NP" = "$NS" ] && ok "pinned: the same plan as calib ($NS slabs per q)" ||
      bad "pinned: ${NP:-?} slabs per q, calib ran ${NS:-?}"
else
  bad "pinned: no calibrated plan to pin"
fi

echo "== --slab-j off the calibrated plan"
run other --slab-j 2048
n=$(cnt other 'slab calibration\|^slab-calib:'); [ "$n" = 0 ] && ok "other: no calibration" ||
    bad "other: $n calibration lines, want 0"

echo "== relations"
for nm in nocal pinned other; do
  [ -f "$O/$nm.rel" ] || continue
  cmp -s "$O/calib.rel" "$O/$nm.rel" && ok "$nm: relations identical to calib's" ||
      bad "$nm: relations DIFFER from calib's"
done

echo "calibcheck: $((checks - fails)) of $checks checks passed${OUT:+ (runs in $O)}"
[ -n "${OUT:-}" ] || rm -rf "$O"
[ $fails -eq 0 ]
